"""Distil a recorded native S17 player into the existing zero-lookup LMM Projector."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from supermimic.rotations import quat_to_mat
from supermimic.acp.footstep.fast.models import FastKinematics
from supermimic.acp.footstep.learned_motion import LearnedPlayback, exit_query
from supermimic.acp.footstep.motion_codec import Q, pose_data
from supermimic.acp.footstep.motion_matching import (
    LOOKAHEAD,
    POSTURE_WEIGHT,
    STANCE_WEIGHT,
    Robot,
    command_trajectory,
    heading,
    local,
    planar_heading,
    planted,
    rotate,
)

HORIZON = 15


@torch.no_grad()
def episode(robot, player, data, *, include_seed=False):
    pose, intent, block = (data[key] for key in ("qpos", "intent", "block"))
    if (
        pose.shape != (len(block), robot.model.nq)
        or intent.shape != (len(block), 5)
        or not (np.isfinite(pose).all() and np.isfinite(intent).all())
    ):
        raise ValueError("Invalid C++ teacher recording")
    fps = player.fps
    root = pose[:, robot.root : robot.root + 7]
    yaw = heading(root[:, 3:7])
    feet = []
    for q in pose:
        robot.data.qpos[:] = q
        mujoco.mj_kinematics(robot.model, robot.data)
        feet.append(robot.foot_positions())
    feet = np.asarray(feet)
    positions = local(feet - root[:, None, :3], yaw[:, None]).reshape(len(pose), 6)

    def features(causal):
        def derivative(x):
            if causal:
                return np.diff(x, axis=0, prepend=x[:1]) * fps
            return np.gradient(x, axis=0) * fps

        foot_speed = derivative(feet)
        velocity = local(derivative(root[:, :3]), yaw)
        prefix = np.column_stack(
            (positions, local(foot_speed, yaw[:, None]).reshape(-1, 6), velocity)
        )
        # The platform teacher uses physical ground z=0.
        return prefix, planted(feet, foot_speed)

    current, stance = features(True)
    recorded, labels = features(False)
    ii = np.arange(len(pose))
    future = np.minimum(
        ii[:, None] + np.rint(fps * LOOKAHEAD).astype(int), len(pose) - 1
    )
    trajectory = rotate(root[future, :2] - root[:, None, :2], -yaw[:, None])
    direction = planar_heading(yaw[future] - yaw[:, None])
    full = np.column_stack(
        (recorded, trajectory.reshape(-1, 6), direction.reshape(-1, 6))
    )
    db = SimpleNamespace(
        pose=pose,
        fps=fps,
        clip=np.zeros(len(pose), dtype=int),
        measured_qvel=None,
        features=full,
        scale=player.feature_scale.cpu().numpy(),
        stance=labels,
    )
    device = player.stepper.mean.device
    physical, feat, contact = pose_data(robot, db, device)[:3]
    encoded = player.codec.encode(physical, contact)
    target = (torch.cat((feat, encoded), -1) - player.stepper.mean) / player.stepper.std

    command = intent[:, :3]
    pos, face = command_trajectory(command)
    key = np.column_stack((command, np.zeros(len(command))))
    finite = intent[:, 3] == 1
    angle = intent[finite, 4].clip(-np.pi, np.pi)
    exit_velocity = rotate(command[finite, :2], angle)
    pos[finite], face[finite] = exit_query(current[finite, 12:14], exit_velocity, angle)
    key[finite] = np.column_stack((exit_velocity, angle, np.ones(len(angle))))
    query = np.column_stack(
        (
            np.column_stack((current, pos.reshape(-1, 6), face.reshape(-1, 6)))
            * db.scale,
            key,
            pose[:, robot.joint_qpos] * POSTURE_WEIGHT,
            stance * STANCE_WEIGHT,
        )
    )
    starts = ii[(ii > 0) & (ii + fps + HORIZON + 1 < len(pose))]
    # All target lookaheads and the central velocity derivative must belong to
    # this command. Keep onsets, for which the input uses only backward differences.
    starts = starts[block[starts] == block[starts + fps + HORIZON + 1]]
    result = (
        torch.as_tensor(query, dtype=torch.float32, device=device),
        target,
        physical,
        starts,
    )
    if include_seed:
        # Initialize the student from information available at this frame.
        vel = np.zeros((len(pose), robot.model.nv))
        for i in range(1, len(pose)):
            mujoco.mj_differentiatePos(robot.model, vel[i], 1/fps, pose[i-1], pose[i])
        dof = int(robot.model.jnt_dofadr[robot.free])
        joints = [robot.model.joint(name).dofadr.item() for name in robot.joints]
        db.measured_qvel = vel[:, [*range(dof,dof+6), *joints]]
        db.stance = stance
        causal, _, contact = pose_data(robot, db, device)[:3]
        raw = torch.cat((result[0][:,:player.feature_dim], player.codec.encode(causal,contact)),1)
        return (*result, (raw-player.stepper.mean)/player.stepper.std)
    return result


def yaw_rate(physical):
    rotation = quat_to_mat(physical[..., 1:5])
    omega = (rotation @ physical[..., 8:11, None]).squeeze(-1)
    forward = rotation[..., :, 0]
    derivative = torch.cross(omega, forward, dim=-1)
    rate = (
        forward[..., 0] * derivative[..., 1] - forward[..., 1] * derivative[..., 0]
    ) / forward[..., :2].square().sum(-1).clamp_min(1e-6)
    return rate


def rates_and_foot_pitch(physical, kin, feet):
    rotation = quat_to_mat(physical[..., 1:5])
    _, orient = kin.pose(torch.zeros_like(physical[..., 5:8]), rotation, physical[..., Q])
    # The forward separation of S17 heel and toe cylinders is 13 cm.
    return yaw_rate(physical), -0.13 * orient[..., feet, 2, 0]


def objective(player, kin, feet, data, starts):
    x, latent, physical = data
    projected = player.projector((x[starts] - player.input_mean) / player.input_std)
    rollout = player.stepper.rollout(projected, HORIZON)
    ticks = torch.arange(HORIZON + 1, device=starts.device)
    rows = starts[:, None] + ticks
    target = latent[rows]
    loss = F.smooth_l1_loss(rollout, target)
    # Position the supervision across a projection interval, including the
    # landing phase. The teacher values here are the actual published poses.
    offsets = ticks[::5]
    state = rollout[:, offsets] * player.stepper.std + player.stepper.mean
    decoded, _ = player.codec.decode(
        state[..., : player.feature_dim], state[..., player.feature_dim :]
    )
    actual = physical[rows[:, offsets]]
    rate, pitch = rates_and_foot_pitch(decoded, kin, feet)
    with torch.no_grad():
        ref_rate, ref_pitch = rates_and_foot_pitch(actual, kin, feet)
    return (
        loss
        + 0.25 * F.smooth_l1_loss(pitch / 0.025, ref_pitch / 0.025)
        + 0.25 * F.smooth_l1_loss(rate / 0.5, ref_rate / 0.5)
    )


def heading_rollout(player, data, ids):
    """Two seconds of held lateral drive, re-querying from generated motion as in playback."""
    queries, latent, _ = data
    motion = latent[ids]
    dim = player.feature_dim
    # Same command throughout this window; trajectory and intent occupy 12+4 columns.
    intent = queries[ids, dim-12:dim+4]
    angles, _ = project_held_command(player, motion, intent, seconds=2)
    return angles


def project_held_command(player, motion, intent, seconds):
    dim = player.feature_dim
    desired = intent[:, :12]
    period = player.project_interval
    tick = torch.arange(period, device=motion.device) / player.blend_ticks
    tick = tick.clamp_max(1.)
    blend = (tick.square() * (3. - 2. * tick))[None, :, None]
    cumulative = motion.new_zeros(len(motion))
    velocities = []
    angles = []
    for interval in range(seconds * player.fps // period):
        current = motion * player.stepper.std + player.stepper.mean
        pose, logits = player.codec.decode(current[:, :dim], current[:, dim:])
        query = torch.cat((current[:, :dim-12], intent, pose[:, Q] * POSTURE_WEIGHT,
                           logits.sigmoid() * STANCE_WEIGHT), dim=-1)
        proposal = player.projector((query - player.input_mean) / player.input_std)
        future = proposal[:, dim-12:dim] * player.stepper.std[dim-12:dim] + player.stepper.mean[dim-12:dim]
        accepted = (future - desired).square().sum(-1) < (current[:, dim-12:dim] - desired).square().sum(-1)
        # Start the test as a fresh command, then use normal runtime acceptance.
        if interval == 0:
            accepted = torch.ones_like(accepted)
        branches = player.stepper.rollout(torch.cat((motion, proposal)), period)
        old, new = branches.chunk(2)
        motion = torch.where(accepted[:, None], new[:, -1], old[:, -1])
        raw = branches[:, :-1] * player.stepper.std + player.stepper.mean
        decoded, _ = player.codec.decode(raw[..., :dim], raw[..., dim:])
        before, after = decoded.chunk(2)
        sign = torch.where((before[..., 1:5]*after[..., 1:5]).sum(-1, keepdim=True)<0, -1., 1.)
        aligned = torch.cat((after[..., :1], after[..., 1:5]*sign, after[..., 5:]), dim=-1)
        mixed = torch.lerp(before, aligned, blend)
        published = torch.where(accepted[:, None, None], mixed, before)
        rate = yaw_rate(published)
        velocities.append(published[..., 5:7].mean(1))
        cumulative = cumulative + rate.sum(-1) / player.fps
        angles.append(cumulative)
    return torch.stack(angles, dim=-1), torch.stack(velocities, dim=1)


def heading_loss(angles):
    # Ignore individual step oscillations. Measure accumulated yaw at one and two seconds.
    checkpoints = angles[:, [angles.shape[1] // 2 - 1, -1]]
    return F.smooth_l1_loss(checkpoints / np.deg2rad(15.), torch.zeros_like(checkpoints))


def reverse_rollout(player, motion, commands, seconds):
    pos, face = command_trajectory(commands)
    desired = np.column_stack((pos.reshape(-1, 6), face.reshape(-1, 6)))
    scaled = torch.as_tensor(desired, device=motion.device, dtype=motion.dtype) * player.feature_scale[-12:].to(motion.device)
    drive = torch.as_tensor(commands, device=motion.device, dtype=motion.dtype)
    intent = torch.cat((scaled, drive, torch.zeros_like(drive[:, :1])), dim=-1)
    angles, velocity = project_held_command(player, motion, intent, seconds)
    return angles, velocity, drive


def reverse_cost(angles, velocity, drive):
    speed_error = velocity.mean(1) - drive[:, :2]
    return heading_loss(angles) + F.smooth_l1_loss(speed_error / .2, torch.zeros_like(speed_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heading-rollout-weight", type=float, default=0.,
                        help="Weight for two-second zero-yaw lateral/diagonal rollout supervision")
    parser.add_argument("--reverse-rollout-weight", type=float, default=0.,
                        help="Adapt the Projector to its Stepper during sustained, zero-yaw reverse drive")
    parser.add_argument("--maneuver-weight", type=float, default=0., help="One-second native root path and foot tracking on finite turns and strafes")
    args = parser.parse_args()
    if not np.isfinite(args.maneuver_weight) or args.maneuver_weight < 0:
        parser.error("maneuver weight must be finite and nonnegative")
    if not np.isfinite(args.reverse_rollout_weight) or args.reverse_rollout_weight < 0:
        parser.error("reverse rollout weight must be finite and nonnegative")
    rng = np.random.default_rng(args.seed)
    if not np.isfinite(args.heading_rollout_weight) or args.heading_rollout_weight < 0:
        parser.error("heading rollout weight must be finite and nonnegative")
    if not args.check_only and (not args.out or args.out.exists()):
        parser.error("Choose a new output model directory")
    if min(args.steps, args.batch) < 1:
        parser.error("steps and batch must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    robot = Robot()
    player = LearnedPlayback(args.base, robot)
    if not player.exit_intent:
        parser.error("Use a base model with finite heading support")
    player.stepper.to(args.device).requires_grad_(False)
    player.codec.to(args.device).requires_grad_(False)
    player.projector.to(args.device)
    player.input_mean = player.input_mean.to(args.device)
    player.input_std = player.input_std.to(args.device)
    manifest = json.loads((args.teacher / "manifest.json").read_text())
    if (
        manifest["format"] != "s17_native_projector_v1"
        or manifest["fps"] != player.fps
        or manifest["joints"] != robot.joints
    ):
        parser.error("Incompatible teacher corpus")
    components = [[], [], []]
    train, held = [], []
    long_train, long_held = [], []
    reverse_train = []
    maneuver_labels = []
    pools = [dict(turn=[], strafe=[]) for _ in range(2)]
    offset = 0
    for entry in manifest["episodes"]:
        with np.load(args.teacher / entry["file"]) as archive:
            x, z, p, starts = episode(robot, player, archive)
            if args.maneuver_weight:
                pose, drive, block = (archive[k] for k in ("qpos", "intent", "block"))
                label = np.column_stack((pose[:, :2], np.unwrap(heading(pose[:, 3:7])), drive[:, :2], drive[:, 3:]))
                maneuver_labels.append(torch.as_tensor(label, device=args.device, dtype=torch.float32))
                subset = pools[int(entry["validation"])]
                # Avoid target windows crossing the next command, including encoded lookahead.
                idx = starts[starts + 2*player.fps < len(block)]
                idx = idx[block[idx] == block[idx + 2*player.fps]]
                turning = (drive[idx, 3] == 1) & (np.abs(drive[idx, 4]) > np.pi/4) & (drive[idx, 0] > .1)
                lateral = (drive[idx, 3] == 0) & (abs(drive[idx, 2]) < .01) & (abs(drive[idx, 1]) > .25)
                subset["turn"].extend(idx[turning]+offset)
                subset["strafe"].extend(idx[lateral]+offset)
            if args.reverse_rollout_weight and not entry["validation"]:
                drive = archive["intent"][starts]
                eligible = (drive[:, 0] < -.1) & (np.abs(drive[:, 1]) < .15) & (drive[:, 2] == 0) & (drive[:, 3] == 0)
                reverse_train.extend(offset + starts[eligible])
            if args.heading_rollout_weight:
                intent, block = archive["intent"], archive["block"]
                candidates = starts[starts + 2 * player.fps < len(block)]
                drive = intent[candidates]
                eligible = ((block[candidates] == block[candidates + 2 * player.fps])
                            & (drive[:, 2] == 0) & (drive[:, 3] == 0) & (abs(drive[:, 1]) > .1))
                (long_held if entry["validation"] else long_train).extend(offset + candidates[eligible])
        for group, value in zip(components, (x, z, p), strict=True):
            group.append(value)
        (held if entry["validation"] else train).extend(offset + starts)
        offset += len(x)
    data = [torch.cat(column) for column in components]
    train, held = [torch.as_tensor(ids, device=args.device) for ids in (train, held)]
    if min(len(train), len(held)) == 0:
        raise ValueError("Need usable windows in both episode splits")
    kin = FastKinematics(args.device)
    feet = [kin.body_names.index(f"leg_{s}6_link") for s in "lr"]

    if args.heading_rollout_weight:
        if not long_train or not long_held:
            parser.error("No two-second lateral windows in training or validation split")
        long_train, long_held = [torch.as_tensor(a, device=args.device) for a in (long_train, long_held)]
        long_held = long_held[torch.randperm(len(long_held), device=args.device)[:128]]
        print(f"Heading windows: {len(long_train)} train, {len(long_held)} fixed validation", flush=True)

    if args.reverse_rollout_weight:
        if not reverse_train:
            parser.error("No straight reverse teacher states in the training split")
        reverse_train = torch.as_tensor(reverse_train, device=args.device)
        standing = player.seed_state.motion.to(args.device)

    def reverse_training_loss():
        count = max(2, min(16, args.batch))
        ids = reverse_train[torch.randint(len(reverse_train), (count,), device=args.device)]
        seeds = data[1][ids].clone()
        seeds[:count//2] = standing
        side = rng.uniform(-.10, .10, count)
        side[::3] = 0.
        commands = np.column_stack((rng.uniform(-.8, -.55, count), side, np.zeros(count)))
        return reverse_cost(*reverse_rollout(player, seeds, commands, 2))

    @torch.no_grad()
    def reverse_validation():
        sides = np.array([0., -.07, .07])
        commands = np.column_stack((np.full(3, -.8), sides, np.zeros(3)))
        angles, velocity, drive = reverse_rollout(player, standing.expand(3, -1), commands, 7)
        start = player.fps // player.project_interval
        # Discard startup; match the six-second playback measurement.
        drift = angles[:, start:] - angles[:, start-1:start]
        velocity = velocity[:, start:]
        print("  reverse 6s yaw deg (straight / right / left):", drift[:, -1].rad2deg().cpu().numpy().round(1),
              "mean body vx:", velocity[..., 0].mean(1).cpu().numpy().round(2), flush=True)
        return reverse_cost(drift, velocity, drive).item()

    if args.maneuver_weight:
        from tools.s17_maneuver_loss import objective as maneuver_objective

        maneuver_labels = torch.cat(maneuver_labels)
        for split in pools:
            for name, values in split.items():
                if not values:
                    parser.error(f"No {name} maneuver windows in split")
                split[name] = torch.tensor(values, device=args.device)
        print("Turn/strafe training windows:", {k: len(v) for k,v in pools[0].items()}, flush=True)
        for key, ids in pools[1].items():
            pools[1][key] = ids[torch.randperm(len(ids), device=args.device)[:64]]

    def maneuver_batch_loss():
        count = min(8, args.batch)
        ids = torch.cat([v[torch.randint(len(v), (count,), device=args.device)] for v in pools[0].values()])
        return maneuver_objective(player, kin, feet, data, maneuver_labels, ids, yaw_rate)[0]

    @torch.no_grad()
    def maneuver_validation():
        total = 0.
        for key, ids in pools[1].items():
            rows = []
            for batch in ids.split(16):
                cost, metrics = maneuver_objective(player, kin, feet, data, maneuver_labels, batch, yaw_rate)
                rows.append(torch.stack((cost, *metrics))*len(batch))
            cost, path, angle, foot = (sum(rows)/len(ids)).tolist()
            print(f"  {key}: 1s rollout mean path error {100*path:.1f} cm, yaw {angle:.1f} deg, foot {100*foot:.1f} cm")
            total += cost/2
        return total

    def heading_batch():
        return long_train[torch.randint(len(long_train), (min(args.batch, 16),), device=args.device)]

    def loss(ids):
        return objective(player, kin, feet, data, ids)

    print(f"Teacher windows: {len(train)} train, {len(held)} validation", flush=True)
    if args.check_only:
        # Include moving and heading-goal windows as well as idle startup.
        sample = train[torch.randperm(len(train), device=args.device)[:128]]
        score = loss(sample)
        if args.heading_rollout_weight:
            angle = heading_rollout(player, data, heading_batch())
            drift_loss = heading_loss(angle)
            drift_grad = torch.autograd.grad(drift_loss, tuple(player.projector.parameters()), retain_graph=True)
            if not all(torch.isfinite(g).all() for g in drift_grad) or not any(g.abs().max() > 0 for g in drift_grad):
                raise RuntimeError("Invalid heading gradient")
            print(f"Heading check: two-second mean absolute drift {angle[:, -1].abs().mean().rad2deg().item():.2f} deg")
            score = score + args.heading_rollout_weight * drift_loss
        if args.reverse_rollout_weight:
            reverse_validation()
            reverse = reverse_training_loss()
            grad = torch.autograd.grad(reverse, tuple(player.projector.parameters()), retain_graph=True)
            if not all(g.isfinite().all() for g in grad) or not any(g.abs().max() > 0 for g in grad):
                raise RuntimeError("Invalid reverse rollout gradients")
            score = score + args.reverse_rollout_weight * reverse
        if args.maneuver_weight:
            maneuver_validation()
            term = maneuver_batch_loss()
            grad = torch.autograd.grad(term, tuple(player.projector.parameters()), retain_graph=True)
            if not all(g.isfinite().all() for g in grad) or not any(g.abs().max() > 0 for g in grad):
                raise RuntimeError("Invalid maneuver gradients")
            score = score + args.maneuver_weight * term
        grads = torch.autograd.grad(score, tuple(player.projector.parameters()))
        if not torch.isfinite(score) or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Nonfinite objective or gradients")
        print(f"Forward/backward check: {score.item():.4f}, no optimizer step")
        return
    optimizer = torch.optim.AdamW(player.projector.parameters(), lr=1e-4)
    held = held[torch.randperm(len(held), device=args.device)[:2048]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "model"
        out.mkdir()
        for name in ("model.pt", "stepper.pt"):
            shutil.copyfile(args.base / name, out / name)
        saved = torch.load(
            args.base / "projector.pt", map_location="cpu", weights_only=True
        )
        best = float("inf")
        first_step = 0 if args.heading_rollout_weight or args.reverse_rollout_weight or args.maneuver_weight else 1
        for step in range(first_step, args.steps + 1):
            if step > 0:
                ids = train[torch.randint(len(train), (args.batch,), device=args.device)]
                optimizer.zero_grad(set_to_none=True)
                score = loss(ids)
                if args.heading_rollout_weight:
                    score = score + args.heading_rollout_weight * heading_loss(heading_rollout(player, data, heading_batch()))
                if args.reverse_rollout_weight:
                    score = score + args.reverse_rollout_weight * reverse_training_loss()
                if args.maneuver_weight:
                    score = score + args.maneuver_weight * maneuver_batch_loss()
                score.backward()
                torch.nn.utils.clip_grad_norm_(
                    player.projector.parameters(), 3.0, error_if_nonfinite=True
                )
                optimizer.step()
            if step % 250 == 0 or step == args.steps:
                with torch.no_grad():
                    score = sum(
                        float(loss(ids)) * len(ids) for ids in held.split(args.batch)
                    ) / len(held)
                print(f"{step}: held-out native teacher loss {score:.4f}", flush=True)
                teacher_score = score
                if args.heading_rollout_weight:
                    with torch.no_grad():
                        angles = torch.cat([heading_rollout(player, data, batch) for batch in long_held.split(16)])
                    score += args.heading_rollout_weight * heading_loss(angles).item()
                    print(f"  heading drift MAE at 2s: {angles[:, -1].abs().mean().rad2deg().item():.2f} deg; "
                          f"combined validation: {score:.4f}", flush=True)
                if args.reverse_rollout_weight:
                    score += args.reverse_rollout_weight * reverse_validation()
                    print(f"  selection loss: {score:.4f}", flush=True)
                if args.maneuver_weight:
                    score += args.maneuver_weight * maneuver_validation()
                    print(f"  final selection loss: {score:.4f}", flush=True)
                if score < best:
                    best = score
                    torch.save(
                        dict(
                            saved,
                            projector={
                                k: v.detach().cpu()
                                for k, v in player.projector.state_dict().items()
                            },
                            teacher_format=manifest["format"],
                            validation_loss=teacher_score,
                            selection_loss=score,
                            selection_step=step,
                            maneuver_weight=args.maneuver_weight,
                            heading_rollout_weight=args.heading_rollout_weight,
                            reverse_rollout_weight=args.reverse_rollout_weight,
                        ),
                        out / "projector.pt",
                    )
        if not (out / "projector.pt").is_file():
            raise RuntimeError("No finite validation checkpoint")
        out.rename(args.out)


if __name__ == "__main__":
    main()
