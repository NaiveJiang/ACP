"""Fine-tune a continuous LMM on causally aligned upstream motion windows."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from ...rotations import quat_to_mat, yaw_mat
from ..kinematics import RobotKinematics
from .continuous_motion import ContinuousMotion, FORMAT, HISTORY, WEIGHTS, command_features
from .learned_motion import LearnedPlayback, checksum
from .motion_codec import Q, load_codec, pose_data
from .motion_matching import Database, FOOT_OFFSET, Robot, clip_sampling_weights, heading, rotate
from .motion_stepper import load_latents, load_stepper, windows
from .sole_clearance import SoleClearance


@torch.no_grad()
def extend_lafan(robot, db, codec, archive, source, takes, device):
    """Encode complete new takes with the original codec's feature scale."""
    from tools.find_lafan_pivots import poses_for
    from tools.motion_matching_reference import interpolate
    from .s17_alignment import Mirror

    manifest = json.loads((source/"manifest.json").read_text())
    if manifest.get("schema") != "roban_lafan1_frax_reference" or manifest.get("robot") != "biped_s17_ver":
        raise ValueError("Expected Frax S17 LaFAN1 motion data")
    catalogue = {Path(row["clip"]).name.removesuffix("_motion.npz"): row["clip"]
                 for row in manifest["clips"]}
    known = {name.removesuffix(" mirrored") for name in db.names}
    if not set(takes).issubset(catalogue) or set(takes) & known or len(set(takes)) != len(takes):
        raise ValueError("Choose unique LaFAN1 takes outside the original upstream library")
    mirror = Mirror(robot)

    def tracks():
        for name in takes:
            poses, fps = poses_for(source/catalogue[name], robot)
            positions = np.arange(round((len(poses)-1)*db.fps/fps)+1)*fps/db.fps
            positions = positions.clip(0, len(poses)-1)
            poses = interpolate(poses, positions, robot.root)
            yield name, poses
            yield name+" mirrored", mirror.poses(poses)

    extra = Database.__new__(Database)
    extra._build(robot, db.fps, tracks(), smooth=False, preserve_ground=True)
    extra.scale = db.scale
    physical, features, stance, *_ = pose_data(robot, extra, device)
    frame = np.flatnonzero(extra.end > np.arange(len(extra.pose)))
    if not len(frame):
        raise ValueError("No playable frames in the supplemental takes")
    indices = torch.as_tensor(frame, device=device)
    latent = torch.cat([codec.encode(physical[part], stance[part]) for part in indices.split(4096)])
    new_state = torch.cat((features[indices], latent), dim=-1)

    # Keep the original archive, codec and playback checkpoints intact.
    base_state, base_frame, base_clip, base_train, fps = archive
    pose_offset, clip_offset = len(db.pose), len(db.names)
    extra.clip += clip_offset
    for field in ("pose", "features", "stance", "clip"):
        setattr(db, field, np.concatenate((getattr(db, field), getattr(extra, field)), axis=0))
    db.names.extend(extra.names)
    print(f"Supplemented {len(extra.names)} LaFAN1 takes including mirrors, {len(frame)} playable frames",
          flush=True)
    return (torch.cat((base_state, new_state)), np.r_[base_frame, frame+pose_offset],
            np.r_[base_clip, extra.clip[frame]], np.r_[base_train, np.ones(len(frame), dtype=bool)], fps)


def body_rotate(vector, angle):
    x, y = vector.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x-s*y, s*x+c*y), dim=-1)


def yaw_rate(pose):
    tilt = quat_to_mat(pose[..., 1:5])
    forward = tilt[..., :, 0]
    omega = (tilt @ pose[..., 8:11, None]).squeeze(-1)
    derivative = torch.cross(omega, forward, dim=-1)
    return ((forward[..., 0]*derivative[..., 1]-forward[..., 1]*derivative[..., 0])
            / forward[..., :2].square().sum(-1).clamp_min(1e-6))


class MotionWindows:
    def __init__(self, db, robot, state, frame, clip, base_train, model, width, standing_pose, device,
                 pivot_foot_weight=0., train_idle=False):
        indices = np.arange(len(db.pose))
        clip_first = np.r_[0, np.flatnonzero(np.diff(db.clip))+1]
        block = (indices[frame]-clip_first[clip]) // round(12*db.fps)
        # Mirrored takes use the same temporal holdout. Reject windows crossing a block boundary.
        holdout = (block % 5 == 1) | ~base_train
        group = clip*int(block.max()+1) + block
        starts = windows(frame, group, ~holdout, width+HISTORY-1) + HISTORY-1
        self.train = starts[~holdout[starts]]
        self.held = starts[holdout[starts]]
        if not len(self.train) or not len(self.held):
            raise ValueError("Need continuous training and validation windows")
        root = db.pose[:, robot.root:robot.root+7]
        yaw = np.unwrap(heading(root[:, 3:7]))
        local_foot = db.features[:, :6].reshape(-1, 2, 3)
        feet = local_foot.copy()
        feet[..., :2] = rotate(feet[..., :2], yaw[:, None])
        feet += root[:, None, :3]
        as_tensor = lambda value: torch.as_tensor(value, device=device, dtype=torch.float32)
        self.state = (state-model.stepper.mean)/model.stepper.std
        self.position = as_tensor(root[frame, :3])
        self.yaw = as_tensor(yaw[frame])
        self.velocity = as_tensor(db.features[frame, 12:15])
        self.joints = as_tensor(db.pose[frame][:, robot.joint_qpos])
        self.stance = as_tensor(db.stance[frame])
        self.feet = as_tensor(feet[frame])
        self.future = torch.arange(width, device=device)
        self.history = torch.arange(1-HISTORY, 1, device=device)
        self.fps = db.fps
        self.train_idle = train_idle
        end = self.train + width-1
        turn = np.abs(yaw[frame[end]] - yaw[frame[self.train]])
        velocity_change = np.linalg.norm(db.features[frame[end], 12:14] -
                                         db.features[frame[self.train], 12:14], axis=-1)
        sampling = clip_sampling_weights(clip[self.train])
        weights = sampling * (1. + 2.*np.minimum(turn, math.pi) + np.minimum(velocity_change, 2.))
        self.weights = as_tensor(weights)
        first = frame[self.train]
        pre = frame[self.train-HISTORY+1]
        initial_speed = np.linalg.norm(db.features[first, 12:14], axis=-1)
        initial_rate = np.abs(yaw[first]-yaw[pre])*db.fps/(HISTORY-1)
        joint_gap = np.square(db.pose[first][:, robot.joint_qpos]-standing_pose).mean(axis=-1)**.5
        near_standing = (initial_speed < .35) & (initial_rate < .55) & (joint_gap < .23)
        change = np.minimum(turn, math.pi) + .7*np.minimum(velocity_change, 2.)
        compatible = near_standing & (change > .35)
        self.stand_starts = self.train[compatible]
        terminal = np.maximum(self.train, end-round(.20*db.fps))
        tail_turn = np.abs(yaw[frame[end]]-yaw[frame[terminal]])
        # Balance near-stationary starts toward demonstrations that actually finish the turn.
        settled_weight = 1. + 2.*np.exp(-np.square(tail_turn/.20))
        standing_weight = np.exp(-initial_speed**2/.35**2 - joint_gap**2/.20**2) * change * settled_weight
        if pivot_foot_weight:
            final_speed = np.linalg.norm(db.features[frame[end], 12:14], axis=-1)
            displacement = np.linalg.norm(root[frame[end], :2]-root[first, :2], axis=-1)
            compact = np.exp(-np.square(final_speed/.40)-np.square(displacement/.25))
            standing_weight *= 1. + 5.*np.minimum(turn, 1.)*compact
        self.stand_weights = as_tensor(standing_weight[compatible])

    def batch(self, starts, finite, standing_state=None, standing_count=0):
        ids = starts[:, None] + self.future
        orientation = self.yaw[ids]
        yaw = orientation - orientation[:, :1]
        p = self.position[ids] - self.position[starts, None]
        position = body_rotate(p[..., :2], -orientation[:, :1])
        tail_frames = min(len(self.future), max(3, round(.15*self.fps)))
        tail = self.velocity[ids[:, -tail_frames:], :2]
        drive = tail.mean(1)
        if self.train_idle:
            stationary = (tail.norm(dim=-1).amax(dim=1) <= .08) & (
                (yaw[:, -1]-yaw[:, -tail_frames]).abs() <= .04
            )
            drive = torch.where(stationary[:, None], 0., drive)
        goal = yaw[:, -1]
        rate = goal * self.fps / (len(self.future)-1) * (1.-finite)
        feet = self.feet[ids]
        foot_xy = body_rotate(feet[..., :2] - self.position[starts, None, None, :2],
                              -orientation[:, :1, None])
        feet = torch.cat((foot_xy, feet[..., 2:]), dim=-1)
        history = self.state[starts[:, None] + self.history]
        if standing_count:
            history[-standing_count:] = standing_state
        return (history, self.state[ids], yaw, position,
                self.velocity[ids], self.joints[ids], self.stance[ids], feet, drive, goal, rate, finite)


class FootGeometry:
    def __init__(self, robot, device):
        self.kin = RobotKinematics(device, tracked=["leg_l6_link", "leg_r6_link"])
        soles = SoleClearance(robot)
        points = []
        for sole in soles.meshes:
            points.append(np.concatenate([
                Rotation.from_quat(robot.model.geom_quat[geom], scalar_first=True).apply(vertices)
                + robot.model.geom_pos[geom] for geom, vertices in sole
            ]))
        width = max(map(len, points))
        self.vertices = torch.as_tensor(np.stack([np.pad(p, ((0, width-len(p)), (0, 0)), mode="edge")
                                                 for p in points]), device=device, dtype=torch.float32)
        self.center = torch.as_tensor(FOOT_OFFSET, device=device, dtype=torch.float32)

    def __call__(self, pose, yaw, position):
        tilt = quat_to_mat(pose[..., 1:5])
        tilt = yaw_mat(tilt).transpose(-1, -2) @ tilt
        base = torch.cat((torch.zeros_like(position), pose[..., :1]), dim=-1)
        zero = torch.zeros_like(base)
        feet, rotation, *_ = self.kin.forward(base, tilt, zero, zero, pose[..., Q], torch.zeros_like(pose[..., Q]))
        center = feet + (rotation @ self.center).squeeze(-1)
        xy = body_rotate(center[..., :2], yaw[..., None]) + position[..., None, :]
        vertices = torch.einsum("btfi,fvi->btfv", rotation[..., 2, :], self.vertices)
        floor = feet[..., 2] + vertices.amin(-1)
        return torch.cat((xy, center[..., 2:]), dim=-1), floor


def rollout(model, codec, history, drive, goal, rate, finite, steps, fps):
    dim = len(codec.feature_mean)

    def decode(state):
        restored = state*model.stepper.std + model.stepper.mean
        return codec.decode(restored[..., :dim], restored[..., dim:])

    yaw = torch.zeros_like(goal)
    position = torch.zeros_like(drive)
    states, poses, contacts, yaws, positions = [], [], [], [], []
    for tick in range(steps+1):
        current = history[:, -1]
        pose, contact = decode(current)
        states.append(current)
        poses.append(pose)
        contacts.append(contact)
        yaws.append(yaw)
        positions.append(position)
        if tick < steps:
            command = command_features(drive, rate, (goal-yaw)*finite, finite)
            following = model(history, command)
            angle = yaw_rate(pose)/fps
            position = position + body_rotate(pose[:, 5:7], yaw + .5*angle)/fps
            yaw = yaw + angle
            history = torch.cat((history[:, 1:], following[:, None]), dim=1)
    return tuple(torch.stack(rows, dim=1) for rows in (states, poses, contacts, yaws, positions))


def standing_stability_loss(model, codec, seed, fps):
    """Train a quiet attractor under a sustained neutral command."""
    batch = 3
    history = seed.expand(batch, HISTORY, -1).clone()
    history[1:] += torch.randn_like(history[1:])*.06
    zero = seed.new_zeros(batch)
    states, pose, _, angles, xy = rollout(model, codec, history, seed.new_zeros(batch, 2),
                                          zero, zero, zero, int(2*fps), fps)
    speed = F.smooth_l1_loss(pose[..., 5:7]/.15, torch.zeros_like(pose[..., 5:7]))
    rate = yaw_rate(pose)
    turn = F.smooth_l1_loss(rate/.35, torch.zeros_like(rate))
    drift = xy.square().sum(-1).mean()/.12**2 + angles.square().mean()/.30**2
    stance = F.smooth_l1_loss(states[:, 1:], seed.expand_as(states[:, 1:]))
    return speed + turn + .20*drift + .3*stance


def pivot_foot_loss(predicted, reference, floor, target_stance, drive, goal, finite):
    """Tie stance paths to stance onset and retain the recorded swing clearance."""
    focus = finite * (goal.abs()/.8).clamp(max=1.) * torch.exp(-drive.square().sum(-1)/.45**2)
    focus = focus[:, None, None]
    support = target_stance >= .5
    previous = F.pad(support[:, :-1], (0, 0, 1, 0), value=False)
    timeline = torch.arange(support.shape[1], device=support.device)[None, :, None]
    anchors = torch.where(support & ~previous, timeline, 0).cummax(dim=1).values
    index = anchors[..., None].expand_as(predicted[..., :2])
    actual_path = predicted[..., :2] - predicted[..., :2].gather(1, index)
    target_path = reference[..., :2] - reference[..., :2].gather(1, index)
    excess = (actual_path.norm(dim=-1) - target_path.norm(dim=-1) - .005).clamp_min(0.)
    support_weight = focus * support
    anchor = (excess * support_weight).mean()/.025

    # Use the opposite foot as the height reference so the model cannot
    # improve this term by lifting the robot's entire root.
    target_rise = (reference[..., 2] - reference[..., 2].flip(-1)).clamp_min(0.)
    actual_rise = (predicted[..., 2] - predicted[..., 2].flip(-1)).clamp_min(0.)
    swing_weight = focus * (1.-target_stance) * target_stance.flip(-1)
    swing = ((target_rise-actual_rise).clamp_min(0.) * swing_weight).mean()/.02

    xy_step = predicted[..., :2].diff(dim=1).norm(dim=-1)
    ref_step = reference[..., :2].diff(dim=1).norm(dim=-1)
    grounded = (1.- floor.clamp_min(0.)/.015).clamp_min(0.)
    rolling = grounded[:, 1:] * grounded[:, :-1]
    slide = ((xy_step-ref_step).clamp_min(0.) * rolling * focus).mean()/.006
    return anchor + swing + .35*slide


def metrics(model, codec, geometry, batch, fps, pivot_foot_weight=0.):
    history, target, target_yaw, target_xy, velocity, joints, stance, feet, drive, goal, rate, finite = batch
    state, pose, contact, yaw, xy = rollout(model, codec, history, drive, goal, rate, finite, target.shape[1]-1, fps)
    predicted_feet, floor = geometry(pose[:, 1:], yaw[:, 1:], xy[:, 1:])
    predicted = pose[:, 1:]
    target_stance = stance[:, 1:]
    planted = target_stance[:, 1:]*target_stance[:, :-1]
    penetration = (-floor).clamp_min(0.)
    path_loss = F.smooth_l1_loss(xy[:, 1:] / .15, target_xy[:, 1:] / .15)
    heading_loss = F.smooth_l1_loss(yaw[:, 1:] / .35, target_yaw[:, 1:] / .35)
    angular_loss = F.smooth_l1_loss(yaw_rate(pose[:, :-1]) / 1.5, target_yaw.diff(dim=1)*fps / 1.5)
    end_heading = F.smooth_l1_loss(yaw[:, -1] / .35, goal / .35, reduction="none")
    end_heading = (end_heading * finite).mean()
    joint_loss = F.smooth_l1_loss(predicted[..., Q] / .20, joints[:, 1:] / .20)
    speed_loss = F.smooth_l1_loss(predicted[..., 5:7] / .50, velocity[:, 1:, :2] / .50)
    contact_loss = F.binary_cross_entropy_with_logits(contact[:, 1:], target_stance, reduction="none")
    contact_loss = (contact_loss * (1.+2.*(1.-target_stance))).mean()
    foot_loss = F.smooth_l1_loss(predicted_feet / .035, feet[:, 1:] / .035)
    slip = predicted_feet.diff(dim=1)[..., :2] - feet[:, 1:].diff(dim=1)[..., :2]
    slip_loss = (slip.norm(dim=-1) * planted).sum()/planted.sum().clamp_min(1.)
    loss = (F.smooth_l1_loss(state[:, 1:], target[:, 1:]) + .6*joint_loss + .35*speed_loss +
            .25*path_loss + .35*heading_loss + .20*angular_loss + .15*end_heading + .20*contact_loss +
            .30*foot_loss + .30*(penetration / .015).mean() + .15*slip_loss/.01)
    if pivot_foot_weight:
        loss = loss + pivot_foot_weight*pivot_foot_loss(
            predicted_feet, feet[:, 1:], floor, target_stance, drive, goal, finite
        )
    actual_contact = target_stance >= .5
    decoded_contact = contact[:, 1:] >= 0.
    actual_lands = (~actual_contact[:, :-1] & actual_contact[:, 1:]).sum(dim=(1, 2))
    decoded_lands = (~decoded_contact[:, :-1] & decoded_contact[:, 1:]).sum(dim=(1, 2))
    angle_error = (yaw[:, -1]-goal).abs()*180./math.pi
    large_turn = goal.abs() >= math.pi/4
    return loss, torch.stack((
        loss.detach(), angle_error.mean(),
        (xy[:, -1]-target_xy[:, -1]).norm(dim=-1).mean(),
        (predicted[..., Q]-joints[:, 1:]).abs().mean()*180./math.pi,
        penetration.mean()*100., (penetration > .01).float().mean(),
        (decoded_lands-actual_lands).abs().float().mean(),
        (angle_error*large_turn).mean(), large_turn.float().mean(),
    )).detach()


@torch.no_grad()
def validate(model, codec, geometry, data, held, batch_size, pivot_foot_weight=0.):
    totals = torch.zeros(9, device=held.device)
    for start in held.split(batch_size):
        # Fixed and paired commands keep the iteration-zero comparison repeatable.
        for mode in (0., 1.):
            finite = torch.full_like(start, mode, dtype=torch.float32)
            _, values = metrics(model, codec, geometry, data.batch(start, finite), data.fps, pivot_foot_weight)
            totals += values*len(start)
    keys = ("loss", "terminal_heading_mae_deg", "terminal_position_mae_m", "joint_mae_deg",
            "mean_penetration_cm", "penetration_over_1cm_fraction", "touchdown_count_mae")
    result = dict(zip(keys, (totals[:7]/(2*len(held))).tolist(), strict=True))
    result["held_out_turn_windows_ge_45_deg"] = round(float(totals[8]/2))
    result["large_turn_heading_mae_deg"] = float(totals[7]/totals[8]) if totals[8] > 0 else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-lmm", "codec", "upstream", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--init", type=Path, help="Optional continuous.pt initialization")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--window", type=int, default=61)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-windows", type=int, default=128)
    parser.add_argument("--lafan-data", type=Path, help="Optional full-length Frax S17 LaFAN1 archive")
    parser.add_argument("--lafan-takes", nargs="+", default=(), help="Original take names to add with mirrors")
    parser.add_argument("--pivot-foot-weight", type=float, default=0.,
                        help="Add stance anchoring and swing-lift supervision to compact turns")
    parser.add_argument("--idle-stability-weight", type=float, default=0.,
                        help="Add long, self-fed neutral-command and standing recovery supervision")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if bool(args.lafan_data) != bool(args.lafan_takes):
        parser.error("Provide both --lafan-data and --lafan-takes")
    if any(not math.isfinite(w) or w < 0. for w in (args.pivot_foot_weight, args.idle_stability_weight)):
        parser.error("Use finite nonnegative auxiliary loss weights")
    if min(args.steps, args.batch, args.eval_every, args.eval_windows) < 1 or args.window < 5 or args.out.exists():
        parser.error("Use positive training settings, a window of at least five frames, and a new output directory")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    robot = Robot()
    base = LearnedPlayback(args.base_lmm, robot)
    codec_path = args.codec/"model.pt"
    if checksum(codec_path) != checksum(args.base_lmm/"model.pt"):
        parser.error("The latent archive must belong to the base LMM's codec")
    codec, saved = load_codec(codec_path, args.device)
    codec.requires_grad_(False)
    data_db = Database.from_upstream_preview(robot, args.upstream, base.fps)
    if data_db.projection_signature() != saved["database"]:
        parser.error("Select the upstream source used to generate the latent archive")
    stepper, _ = load_stepper(args.base_lmm/"stepper.pt", args.device)
    model = ContinuousMotion(stepper).to(args.device)
    if args.init:
        initial = torch.load(args.init, map_location=args.device, weights_only=True)
        if initial["format"] != FORMAT or initial["codec_sha256"] != checksum(codec_path):
            parser.error("Continuous initialization must use the same codec")
        model.load_state_dict(initial["model"])
    archive = load_latents(args.codec/"latent.npz", saved, base.feature_dim, args.device)
    if args.lafan_data:
        archive = extend_lafan(robot, data_db, codec, archive, args.lafan_data, args.lafan_takes, args.device)
    state, frame, clip, train_mask, _ = archive
    with torch.no_grad():
        standing_pose = base.decode(base.seed_state.motion)[0][Q].numpy()
    data = MotionWindows(data_db, robot, state, frame, clip, train_mask, model, args.window,
                         standing_pose, args.device, args.pivot_foot_weight, bool(args.idle_stability_weight))
    geometry = FootGeometry(robot, args.device)
    train = torch.as_tensor(data.train, device=args.device)
    standing_start = torch.as_tensor(data.stand_starts, device=args.device)
    standing = base.seed_state.motion.to(args.device)
    held_ids = torch.as_tensor(data.held, device=args.device)
    held_count = min(len(held_ids), args.eval_windows)
    turn = (data.yaw[held_ids + args.window-1] - data.yaw[held_ids]).abs().cpu().numpy()
    sampling = 1. + 4.*np.minimum(turn, math.pi)
    held = held_ids[rng.choice(len(held_ids), held_count, replace=False, p=sampling/sampling.sum())]
    optimizer = torch.optim.AdamW([{"params": model.projector.parameters(), "lr": 3e-4},
                                  {"params": model.stepper.parameters(), "lr": 6e-5}], weight_decay=1e-4)
    args.out.mkdir(parents=True)
    (args.out/"args.json").write_text(json.dumps(vars(args), default=str, indent=2)+"\n")
    output = args.out/"model"
    output.mkdir()
    shutil.copyfile(codec_path, output/"model.pt")
    print(f"{len(train)} training, {len(data.held)} held-out windows, {len(standing_start)} near-standing transitions; "
          f"{(args.window-1)/data.fps:.2f} s rollout",
          flush=True)
    best = math.inf
    with (args.out/"train.jsonl").open("w") as log:
        for step in range(args.steps+1):
            if step:
                standing_count = args.batch//4 if len(standing_start) else 0
                selected = train[torch.multinomial(data.weights, args.batch-standing_count, replacement=True)]
                finite = (torch.rand(args.batch, device=args.device) < .75).float()
                if standing_count:
                    warm = standing_start[torch.multinomial(data.stand_weights, standing_count, replacement=True)]
                    selected = torch.cat((selected, warm))
                    finite[-standing_count:] = 1.
                batch = data.batch(selected, finite, standing, standing_count)
                loss, _ = metrics(model, codec, geometry, batch, data.fps, args.pivot_foot_weight)
                if args.idle_stability_weight:
                    loss = loss + args.idle_stability_weight*standing_stability_loss(
                        model, codec, standing, data.fps)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
            if step % args.eval_every == 0 or step == args.steps:
                scores = validate(model, codec, geometry, data, held, args.batch, args.pivot_foot_weight)
                scores["step"] = step
                text = json.dumps(scores)
                print(text, flush=True)
                log.write(text+"\n")
                log.flush()
                if step and scores["loss"] < best:
                    best = scores["loss"]
                    temporary = output/"continuous.tmp"
                    torch.save(dict(format=FORMAT, model=model.state_dict(), fps=base.fps, joints=list(robot.joints),
                                    codec_sha256=checksum(codec_path), standing_state=base.seed_state.motion.detach().cpu(),
                                    feature_scale=base.feature_scale.cpu(),
                                    metrics=scores), temporary)
                    temporary.replace(output/WEIGHTS)
    print(output, flush=True)


if __name__ == "__main__":
    main()
