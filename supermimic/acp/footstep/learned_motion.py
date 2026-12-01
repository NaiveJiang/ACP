"""Train and run the zero-lookup Projector, Stepper and decoder for RoBan."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mm_trajectory import MMTrajectory, initial_root
from .motion_codec import Q, load_codec
from .motion_matching import (Database, LOOKAHEAD, POSTURE_WEIGHT, Robot, STANCE_WEIGHT,
                              clip_sampling_weights, command_trajectory, intent_mode, planar_heading, rotate)
from .motion_stepper import load_latents, load_stepper


FORMAT = "roban_learned_motion_v1"


class LatentProjector(nn.Sequential):
    def __init__(self, input_dim, state_dim):
        super().__init__(nn.Linear(input_dim, 512), nn.ELU(), nn.Linear(512, 512),
                         nn.ELU(), nn.Linear(512, state_dim))


@dataclass
class PlaybackState:
    motion: torch.Tensor
    xy: np.ndarray
    yaw: float
    previous_command: np.ndarray
    ticks_to_project: int = 0
    outgoing: torch.Tensor | None = None
    blend_tick: int = 0
    target_heading: float | None = None
    history: torch.Tensor | None = None
    neutral_ticks: int = 0
    virtual_root: torch.Tensor | None = None


@dataclass(frozen=True)
class HeadingCommand:
    drive: tuple[float, float]
    heading: float | None
    turn_speed: float
    half_turn_sign: float = 1.

    def resolve(self, facing):
        error = 0. if self.heading is None else math.remainder(self.heading - facing, math.tau)
        if abs(abs(error) - math.pi) < 1e-6:
            error = math.copysign(math.pi, self.half_turn_sign)
        turn = np.clip(5. * error, -self.turn_speed, self.turn_speed)
        return np.array([*self.drive, turn]), error

    def trajectory(self, error, velocity, yaw_rate):
        """Build the three LMM query points with the C++ player's heading/travel springs."""
        rate = 2. * math.log(2.) / .27
        if self.heading is None:
            error, yaw_rate = 0., 0.
        yaw = error + (-error + (yaw_rate - error * rate) * LOOKAHEAD) * np.exp(-rate * LOOKAHEAD)
        position, acceleration = np.zeros(2), np.zeros(2)
        result = []
        for dt, goal in zip(np.diff(np.r_[0., LOOKAHEAD]), rotate(self.drive, yaw), strict=True):
            start = velocity - goal
            slope = acceleration + rate * start
            decay = math.exp(-rate * dt)
            position = position + goal * dt + start / rate + slope / rate**2 - decay * (
                slope / rate**2 + (start + slope * dt) / rate)
            velocity = goal + decay * (start + slope * dt)
            acceleration = decay * (acceleration - slope * rate * dt)
            result.append(position)
        return np.stack(result), planar_heading(yaw)


@dataclass(frozen=True)
class BoundedHeadingCommand(HeadingCommand):
    """A finite turn relative to the continuous heading shared at reset."""

    def resolve(self, facing):
        error = self.heading - facing
        turn = np.clip(5. * error, -self.turn_speed, self.turn_speed)
        return np.array([*self.drive, turn]), error

    def trajectory(self, error, velocity, yaw_rate):
        turn = np.clip(5. * error, -self.turn_speed, self.turn_speed)
        duration = np.minimum(LOOKAHEAD, abs(error) / max(abs(turn), 1e-9))
        angles = turn * duration
        arc, direction = command_trajectory((*self.drive, turn), times=duration)
        position = arc + (LOOKAHEAD - duration)[:, None] * rotate(self.drive, angles)
        return position, direction


def exit_query(velocity, exit_velocity, angle):
    """Finite goal in the entry heading frame; integrate a smooth change of travel velocity."""
    t = LOOKAHEAD
    response = .20
    start_weight = response * (-np.expm1(-t / response))
    displacement = (np.asarray(exit_velocity)[..., None, :] * t[:, None] +
                    (np.asarray(velocity) - exit_velocity)[..., None, :] * start_weight[:, None])
    direction = planar_heading(np.asarray(angle)[..., None] * (1 - np.exp(-t / response)))
    return displacement, direction


class LearnedPlayback:
    """The three networks and a standing seed are sufficient at runtime."""

    def __init__(self, directory, robot):
        self.robot = robot
        self.platform_floor = True
        self.codec, codec_data = load_codec(directory/"model.pt")
        self.stepper, stepper_data = load_stepper(directory/"stepper.pt")
        saved = torch.load(directory/"projector.pt", map_location="cpu", weights_only=True)
        if (saved.get("format") != FORMAT or saved["joints"] != list(robot.joints)
                or saved["codec_sha256"] != checksum(directory/"model.pt")
                or saved["stepper_sha256"] != checksum(directory/"stepper.pt")
                or codec_data["fps"] != stepper_data["fps"] or saved["fps"] != codec_data["fps"]):
            raise ValueError("The RoBan LMM weights are incompatible")
        self.mm_trajectory = bool(saved.get("mm_trajectory", False))
        self.root_generator = MMTrajectory()
        self.exit_intent = saved.get("exit_intent", False)
        self.fps = int(saved["fps"])
        self.feature_dim = len(self.codec.feature_mean)
        self.feature_scale = saved["feature_scale"]
        self.input_mean, self.input_std = saved["input_mean"], saved["input_std"]
        self.projector = LatentProjector(len(self.input_mean), len(self.stepper.mean)).eval()
        self.projector.load_state_dict(saved["projector"])
        seed = (saved["standing_seed"]-self.stepper.mean)/self.stepper.std
        self.state = self.seed_state = PlaybackState(seed, np.zeros(2), 0., np.zeros(3), neutral_ticks=self.fps)
        self.blend_ticks = round(.22*self.fps)
        self.project_interval = round(.25*self.fps)
        self.on_committed_projection = None

    def correct_from_measurement(self, measured_state):
        state = self.state
        # During a projection blend the decoded pose has two sources. Wait
        # until the new branch owns the pose before estimating its phase.
        if state.outgoing is not None:
            self.state = replace(state, history=None)
            return
        pose, _ = self.decode(state.motion)
        fraction, history = self.phase_feedback.fraction(state, measured_state, pose)
        tangent = self.stepper(state.motion) - state.motion
        self.state = replace(state, motion=state.motion + fraction*tangent, history=history)

    def decode(self, motion):
        state = motion*self.stepper.std+self.stepper.mean
        return self.codec.decode(state[:self.feature_dim], state[self.feature_dim:])

    def pose_and_velocity(self, state):
        pose, _ = self.decode(state.motion)
        if state.outgoing is not None:
            old, _ = self.decode(state.outgoing)
            phase = state.blend_tick / self.blend_ticks
            if torch.dot(old[1:5], pose[1:5]) < 0:
                pose[1:5] *= -1
            pose = old.lerp(pose, phase * phase * (3. - 2. * phase))
        pose = pose.numpy()
        w, x, y, z = (float(value) for value in pose[1:5])
        scale = 1. / math.sqrt(w*w + x*x + y*y + z*z)
        w, x, y, z = w*scale, x*scale, y*scale, z*scale
        fx, fy, fz = 1. - 2.*(y*y + z*z), 2.*(x*y + w*z), 2.*(x*z - w*y)
        u, v, r = (float(value) for value in pose[8:11])
        ax = fx*u + 2.*(x*y - w*z)*v + 2.*(x*z + w*y)*r
        ay = fy*u + (1. - 2.*(x*x + z*z))*v + 2.*(y*z - w*x)*r
        az = fz*u + 2.*(y*z + w*x)*v + (1. - 2.*(x*x + y*y))*r
        yaw_rate = (az*(fx*fx + fy*fy) - fz*(fx*ax + fy*ay)) / max(fx*fx + fy*fy, 1e-6)
        half = .5 * (state.yaw - math.atan2(fy, fx))
        c, s = math.cos(half), math.sin(half)
        q = self.robot.model.qpos0.copy()
        root = self.robot.root
        q[root:root+2] = state.xy
        q[root+2:root+7] = pose[0], c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w
        q[self.robot.joint_qpos] = pose[Q]
        return q, pose[5:7], yaw_rate

    def projection_input(self, motion, command, trajectory=None):
        state = motion*self.stepper.std+self.stepper.mean
        current = state[:self.feature_dim]
        displacement, direction = command_trajectory(command) if trajectory is None else trajectory
        desired = torch.as_tensor(np.r_[displacement.ravel(), direction.ravel()], dtype=current.dtype)
        desired *= self.feature_scale[-len(desired):]
        pose, contact = self.decode(motion)
        if getattr(self, "exit_intent", False) and len(command) == 3:
            command = np.r_[command, 0.]
        query = torch.cat((current[:-len(desired)], desired, torch.as_tensor(command, dtype=current.dtype),
                           pose[Q]*POSTURE_WEIGHT, contact.sigmoid()*STANCE_WEIGHT))
        return (query-self.input_mean)/self.input_std, desired, current[-len(desired):]

    def projection(self, motion, command, trajectory=None, on_commit=None, force=False):
        query, desired, current = self.projection_input(motion, command, trajectory)
        projected = self.projector(query)
        predicted = projected*self.stepper.std+self.stepper.mean
        error = (current-desired).square().sum()
        improved = (predicted[self.feature_dim-len(desired):self.feature_dim]-desired).square().sum()
        accept = improved < error
        if on_commit is not None and (force or accept):
            projected = on_commit(query, projected)
        return projected, accept

    def step(self, state, command, root_velocity=None, *, on_commit=None):
        intent = command if isinstance(command, HeadingCommand) else None
        target_heading = None if intent is None else intent.heading
        if intent is not None:
            command, error = intent.resolve(state.yaw)
        quiet = np.max(np.abs(command)) < 1e-5
        if isinstance(intent, BoundedHeadingCommand):
            quiet = np.max(np.abs(intent.drive)) < 1e-5 and abs(error) < math.radians(1.)
        neutral_ticks = state.neutral_ticks + 1 if quiet else 0
        virtual_root = state.virtual_root
        mm_query = None
        if getattr(self,"mm_trajectory",False):
            xy=state.motion.new_tensor(state.xy)[None]
            yaw=state.motion.new_tensor([state.yaw])
            if virtual_root is None:
                if root_velocity is None:
                    _,v,w = self.pose_and_velocity(state)
                else:
                    v,w = root_velocity
                virtual_root=initial_root(xy,yaw,state.motion.new_tensor(v)[None],yaw.new_tensor([w]))
            bounded=isinstance(intent,BoundedHeadingCommand)
            virtual_root, mm_query=self.root_generator(virtual_root,xy,yaw,state.motion.new_tensor(command[:2])[None],
                yaw.new_tensor([command[2]]),torch.tensor([bounded]),yaw.new_tensor([error if bounded else 0.]),state.outgoing is None)
        if getattr(self, "platform_floor", False) and neutral_ticks >= round(.3*self.fps) and state.outgoing is None:
            # Let the learned stop play first, then settle on its recorded standing seed.
            # A held nonzero heading error or sustained drive continues through the normal planner.
            remaining = max(1, round(.7*self.fps) - neutral_ticks + 1)
            fraction = 1. / remaining
            motion = state.motion.lerp(self.seed_state.motion, fraction) if remaining > 1 else self.seed_state.motion
            if root_velocity is None:
                _, velocity, rate = self.pose_and_velocity(state)
            else:
                velocity, rate = root_velocity
            gain = min(1., (remaining-1)/max(1, round(.4*self.fps)))
            xy = state.xy + rotate(velocity, state.yaw) * gain/self.fps
            settled_yaw = (state.yaw + fraction*error if isinstance(intent, BoundedHeadingCommand)
                           else state.yaw + rate*gain/self.fps)
            return replace(state, motion=motion, xy=xy, yaw=settled_yaw,
                           previous_command=command.copy(), ticks_to_project=0,
                           neutral_ticks=neutral_ticks, target_heading=target_heading,virtual_root=virtual_root)
        changed = np.any(np.abs(command-state.previous_command) > [.075, .075, .12])
        if target_heading is not None and state.target_heading is not None:
            changed |= abs(math.remainder(target_heading - state.target_heading, math.tau)) > .12
        else:
            changed |= (target_heading is None) != (state.target_heading is None)
        if state.outgoing is None and (state.ticks_to_project <= 0 or changed):
            trajectory = None
            if intent is not None:
                if root_velocity is None:
                    _, velocity, yaw_rate = self.pose_and_velocity(state)
                    root_velocity = velocity, yaw_rate
                trajectory = intent.trajectory(error, *root_velocity)
            projection_command = command
            if getattr(self, "exit_intent", False) and isinstance(intent, BoundedHeadingCommand):
                angle = np.clip(error, -np.pi, np.pi)
                exit_velocity = rotate(intent.drive, angle)
                trajectory = exit_query(root_velocity[0], exit_velocity, angle)
                projection_command = np.r_[exit_velocity, angle, 1.]
            if mm_query is not None and (intent is None or isinstance(intent,BoundedHeadingCommand)):
                q=mm_query[0].numpy()
                trajectory=(q[:6].reshape(3,2),q[6:].reshape(3,2))
            target, improves = self.projection(state.motion, projection_command, trajectory, on_commit, force=changed)
            if changed or improves:
                state = replace(state, motion=target, outgoing=state.motion, blend_tick=0)
            state = replace(state, previous_command=command.copy(), ticks_to_project=self.project_interval,
                            target_heading=target_heading)

        if root_velocity is None:
            _, local_velocity, rate = self.pose_and_velocity(state)
        else:
            local_velocity, rate = root_velocity
        angle = rate / self.fps
        if isinstance(intent, BoundedHeadingCommand):
            angle = float(np.clip(angle, min(0., error), max(0., error)))
        next_yaw = state.yaw + angle
        xy = state.xy + rotate(local_velocity, .5*(state.yaw+next_yaw))/self.fps
        outgoing = state.outgoing
        blend_tick = state.blend_tick+1 if outgoing is not None else 0
        outgoing = self.stepper(outgoing) if outgoing is not None and blend_tick < self.blend_ticks else None
        return PlaybackState(self.stepper(state.motion), xy, next_yaw, state.previous_command,
                             state.ticks_to_project-1, outgoing, blend_tick, state.target_heading, state.history, neutral_ticks, virtual_root)

    @torch.inference_mode()
    def advance_reference(self, command, steps):
        for _ in range(steps):
            self.state = self.step(self.state, command, on_commit=self.on_committed_projection)

    @torch.inference_mode()
    def forecast_reference(self, command, steps):
        state = self.state
        pose, velocity, rate = self.pose_and_velocity(state)
        poses = [pose]
        for _ in range(steps):
            state = self.step(state, command, (velocity, rate))
            pose, velocity, rate = self.pose_and_velocity(state)
            poses.append(pose)
        return np.stack(poses)


def load_playback(directory, robot):
    from .continuous_motion import ContinuousPlayback, WEIGHTS

    if (directory / WEIGHTS).is_file():
        return ContinuousPlayback(directory, robot)
    return LearnedPlayback(directory, robot)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_pairs(db, state, rows, candidate_frames, bank_mask, rng, count, device):
    from .motion_projector import teach

    clip_ids = db.clip[candidate_frames]
    groups = np.asarray(db.source_groups)[clip_ids] if db.source_groups is not None else clip_ids
    sampling = clip_sampling_weights(groups) if db.preserve_ground else None
    frames = rng.choice(candidate_frames, size=count, replace=True, p=sampling)
    reference_intent = db.intent if db.requested_intent is None else db.requested_intent
    command = reference_intent[frames].copy()
    command += rng.normal(size=command.shape)*[.18, .13, .25]
    change = rng.random(count)
    command[change < .1] = 0.
    jump = (change >= .1) & (change < .5)
    bank_frames = db.candidates[bank_mask]
    bounds = np.quantile(reference_intent[bank_frames], [.005, .995], axis=0)
    command[jump] = rng.uniform(*bounds, size=(jump.sum(), 3))
    query = db.features[frames].copy()
    displacement, direction = command_trajectory(command)
    query[:, 15:21] = displacement.reshape(-1, 6)
    query[:, 21:27] = direction.reshape(-1, 6)
    inputs = db.projection_inputs(query, command, db.pose_features[frames])
    keys = torch.as_tensor(db.projection_keys()[bank_mask], device=device)
    labels = teach(db, keys, (inputs, frames, intent_mode(command)), device, bank_frames)
    target = bank_frames[labels]
    # Keep explicit startup, stationary and unmodified continuations in the training set.
    identity = frames[:max(1, count//7)]
    idle = (change < .1) & db.idle[frames]
    target[idle] = frames[idle]
    current = db.projection_inputs(db.features[identity], db.intent[identity], db.pose_features[identity])
    queries, labels = [inputs, current], [target, identity]
    backward = getattr(db, "backward_sources", {})
    eligible = candidate_frames[np.isin(db.clip[candidate_frames], list(backward))]
    if len(eligible):
        ids = rng.choice(eligible, size=max(1, count//10))
        # Supervise the ordinary body-frame stick command with its actual continuation.
        # Estimate forward speed over the query horizon, averaging out step oscillations.
        speed = db.features[ids, 19] / LOOKAHEAD[-1]
        reverse = np.column_stack((speed, np.zeros((len(ids), 2))))
        x = db.features[ids].copy()
        position, facing = command_trajectory(reverse)
        x[:, 15:21], x[:, 21:27] = position.reshape(-1, 6), facing.reshape(-1, 6)
        queries.append(db.projection_inputs(x, reverse, db.pose_features[ids]))
        labels.append(ids)
    teacher_commands = getattr(db, "teacher_commands", {})
    eligible = candidate_frames[np.isin(db.clip[candidate_frames], list(teacher_commands))]
    if len(eligible):
        ids = rng.choice(eligible, size=max(1, count//10))
        drive = np.array([teacher_commands[i] for i in db.clip[ids]])
        position, facing = command_trajectory(drive)
        query = db.features[ids].copy()
        query[:, 15:21], query[:, 21:27] = position.reshape(-1, 6), facing.reshape(-1, 6)
        queries.append(db.projection_inputs(query, drive, db.pose_features[ids]))
        labels.append(ids)
    return torch.as_tensor(np.concatenate(queries), device=device), state[rows[np.concatenate(labels)]]


def add_exit_examples(db, frames, state, rows, rng, pairs):
    """Label finite goals by the recorded continuation that actually reaches them."""
    inputs, targets = pairs
    # Existing velocity-mode queries have three command fields after the 27 MM features.
    cut = db.features.shape[1] + 3
    ordinary = F.pad(inputs[:, :cut], (0, 1))
    ordinary = torch.cat((ordinary, inputs[:, cut:]), dim=1)
    horizon = round(db.fps)
    tail = frames + horizon
    # Direction features encode relative heading at each lookahead; unwrap from entry.
    directions = db.features[frames, 21:27].reshape(-1, 3, 2)
    angles = np.arctan2(directions[..., 1], directions[..., 0])
    angle = np.unwrap(np.column_stack((np.zeros(len(frames)), angles)), axis=1)[:, -1]
    usable = np.abs(angle) <= np.pi
    frames, tail, angle = frames[usable], tail[usable], angle[usable]
    if not len(frames):
        raise ValueError("No finite-heading examples in this split")
    # Give large turns enough representation alongside straight travel.
    weight = .15 + (np.abs(angle) / np.pi)**2
    idx = rng.choice(len(frames), size=len(inputs)//2, p=weight/weight.sum())
    ids, end, angle = frames[idx], tail[idx], angle[idx]
    exit_velocity = rotate(db.features[end, 12:14], angle)
    displacement, direction = exit_query(db.features[ids, 12:14], exit_velocity, angle)
    query = db.features[ids].copy()
    query[:, 15:21] = displacement.reshape(-1, 6)
    query[:, 21:27] = direction.reshape(-1, 6)
    finite = db.projection_inputs(query, np.column_stack((exit_velocity, angle, np.ones(len(ids)))),
                                  db.pose_features[ids])
    return torch.cat((ordinary, inputs.new_tensor(finite))), torch.cat((targets, state[rows[ids]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--stepper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--exit-intent", action="store_true", help="Supervise finite heading and exit velocity from recorded continuations")
    parser.add_argument("--pivot-annotations", type=Path, nargs="+", help="Frax annotated one- or two-step pivot JSONs for zero-travel supervision")
    parser.add_argument("--samples", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.samples, args.batch) < 1 or args.out.exists():
        parser.error("Use positive training counts and a new output directory")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    codec_path = args.codec/"model.pt"
    codec, saved = load_codec(codec_path, args.device)
    stepper, stepper_data = load_stepper(args.stepper, args.device)
    robot = Robot()
    db = Database.from_upstream_preview(robot, args.upstream_roban, 60.)
    if (db.projection_signature() != saved["database"] or saved["joints"] != robot.joints
            or stepper_data["codec_sha256"] != checksum(codec_path) or stepper_data["fps"] != db.fps):
        parser.error("Train the codec and Stepper on this mapped 60 Hz library first")
    state, frames, _, train, _ = load_latents(args.codec/"latent.npz", saved,
                                             len(codec.feature_mean), args.device)
    rows = np.full(len(db.pose), -1)
    rows[frames] = np.arange(len(frames))
    if np.any(rows[db.candidates] < 0) or rows[db.start] < 0:
        parser.error("The codec archive is missing playable motion frames")
    candidate_train = train[rows[db.candidates]]
    normalized = (state-stepper.mean)/stepper.std
    inputs, targets = training_pairs(db, normalized, rows, db.candidates[candidate_train], candidate_train,
                                    rng, args.samples, args.device)
    held, held_targets = training_pairs(db, normalized, rows, db.candidates[~candidate_train], candidate_train,
                                       rng, min(args.samples, 2048), args.device)
    if args.exit_intent:
        inputs, targets = add_exit_examples(db, db.candidates[candidate_train], normalized, rows, rng, (inputs, targets))
        held, held_targets = add_exit_examples(db, db.candidates[~candidate_train], normalized, rows, rng, (held, held_targets))
    if args.pivot_annotations:
        if not args.exit_intent:
            parser.error("--pivot-annotations requires --exit-intent")
        from .pivot_examples import pivot_examples
        (px, py), (hx, hy) = pivot_examples(robot, db, codec, stepper, args.pivot_annotations, args.device)
        picks = torch.randint(len(px), (max(1, len(inputs)//5),), device=args.device)
        inputs, targets = torch.cat((inputs, px[picks])), torch.cat((targets, py[picks]))
    mean = inputs.mean(0)
    std = inputs.std(0, unbiased=False).clamp_min(.03)
    inputs, held = (inputs-mean)/std, (held-mean)/std
    model = LatentProjector(inputs.shape[1], targets.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for _ in range(args.steps):
        batch = torch.randint(len(inputs), (args.batch,), device=args.device)
        loss = F.smooth_l1_loss(model(inputs[batch]), targets[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        validation = float(F.smooth_l1_loss(model(held), held_targets))
        if args.pivot_annotations:
            print("Held pivot latent loss:", float(F.smooth_l1_loss(model((hx-mean)/std), hy)))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"model.pt").write_bytes(codec_path.read_bytes())
    (args.out/"stepper.pt").write_bytes(args.stepper.read_bytes())
    torch.save(dict(format=FORMAT, exit_intent=args.exit_intent, projector=model.state_dict(), fps=db.fps, joints=list(robot.joints),
                    standing_seed=state[rows[db.start]].cpu(), feature_scale=torch.tensor(db.scale).float(),
                    input_mean=mean.cpu(), input_std=std.cpu(),
                    codec_sha256=checksum(codec_path), stepper_sha256=checksum(args.stepper)),
               args.out/"projector.pt")
    print(f"Projector held-out loss {validation:.4f}; runtime weights: {args.out}")


if __name__ == "__main__":
    main()
