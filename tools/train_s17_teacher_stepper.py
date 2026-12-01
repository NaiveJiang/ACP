"""Fine-tune the S17 Stepper on native teacher continuations from recorded motion states."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.acp.footstep.learned_motion import LearnedPlayback, checksum
from supermimic.acp.footstep.motion_codec import Q
from supermimic.acp.footstep.motion_matching import FOOT_OFFSET, Robot, heading
from supermimic.acp.footstep.motion_stepper import rollout_loss
from supermimic.acp.footstep.sole_clearance import PlatformSoleClearance, SwingClearanceCost
from supermimic.rotations import quat_to_mat, yaw_mat
from tools.train_s17_teacher_projector import FastKinematics, episode, yaw_rate


def rotate_xy(xy, angle):
    x, y = xy.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c*x - s*y, s*x + c*y), dim=-1)


def load_teacher(directory, robot, player, kin, feet, window, device):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["format"] != "s17_native_projector_v1" or manifest["fps"] != player.fps
            or manifest["joints"] != robot.joints):
        raise ValueError("Incompatible teacher corpus")
    geometry = PlatformSoleClearance()
    columns = [[] for _ in range(5)]
    splits = [{key: [] for key in ("reverse", "turn", "other")} for _ in range(2)]
    offset = 0
    for record in manifest["episodes"]:
        split = splits[int(record["validation"])]
        with np.load(directory / record["file"]) as archive:
            _, latent, physical, _ = episode(robot, player, archive)
            poses, intent, block = (archive[key] for key in ("qpos", "intent", "block"))
        heights, centers = geometry.measure(poses)
        rotation = quat_to_mat(physical[:, 1:5])
        _, orient = kin.pose(torch.zeros_like(physical[:, 5:8]), rotation, physical[:, Q])
        pitch = -.13 * orient[:, feet, 2, 0]
        for column, value in zip(columns, (latent, heights, pitch, centers, heading(poses[:, 3:7])), strict=True):
            column.append(torch.as_tensor(value, dtype=torch.float32, device=device))
        # Target states carry one second of trajectory lookahead and a central derivative.
        ids = np.arange(1, len(block) - window - player.fps)
        ids = ids[block[ids] == block[ids + window + player.fps]]
        drive = intent[ids]
        reverse = (drive[:, 0] < -.1) & (abs(drive[:, 1]) < .15) & (abs(drive[:, 2]) < .01) & (drive[:, 3] == 0)
        turn = (np.linalg.norm(drive[:, :2], axis=1) < .05) & (abs(drive[:, 2]) > .25) & (drive[:, 3] == 0)
        for key, mask in (("reverse", reverse), ("turn", turn), ("other", ~(reverse | turn))):
            split[key].extend(ids[mask] + offset)
        offset += len(poses)
    for split in splits:
        for key, items in split.items():
            if not items:
                raise ValueError(f"No {key} teacher windows in split")
            split[key] = torch.tensor(items, device=device)
    return [torch.cat(column) for column in columns], *splits


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def objective(player, kin, sole, feet, foot_offset, data, rows):
    latent, height, pitch, centers, yaw = data
    state_loss, state = rollout_loss(player.stepper, latent[rows], player.feature_dim)
    raw = state * player.stepper.std + player.stepper.mean
    pose, _ = player.codec.decode(raw[..., :player.feature_dim], raw[..., player.feature_dim:])
    rot = quat_to_mat(pose[..., 1:5])
    tilt = yaw_mat(rot).transpose(-1, -2) @ rot
    root = torch.cat((torch.zeros_like(pose[..., 5:7]), pose[..., :1]), -1)
    pos, orient = kin.pose(root, tilt, pose[..., Q])
    z = sole.heights(pos[..., kin.tracked_idx, :], orient[..., kin.tracked_idx, :, :])
    pitch_error = -.13 * orient[..., feet, 2, 0] - pitch[rows]
    center = (pos[..., feet, :] + (orient[..., feet, :, :] @ foot_offset))[..., :2]
    # Integrate the published heading-frame velocity using playback's midpoint heading.
    angle_step = yaw_rate(pose)[:, :-1] / player.fps
    angle = F.pad(angle_step.cumsum(1), (1, 0))
    travel = rotate_xy(pose[:, :-1, 5:7], angle[:, :-1] + .5 * angle_step) / player.fps
    delta = rotate_xy(center, angle[..., None]).diff(dim=1) + travel.unsqueeze(-2)
    ref_delta = rotate_xy(centers[rows].diff(dim=1), -yaw[rows[:, :1], None])
    dist_error = torch.linalg.vector_norm(delta - ref_delta, dim=-1)
    reference_z = height[rows]
    swing = reference_z[:, 1:] > .02
    stance = (reference_z < .012) & (reference_z <= reference_z.amin(-1, keepdim=True) + .003)
    planted = stance[:, 1:] & stance[:, :-1]
    errors = (z[:, 1:] - reference_z[:, 1:], pitch_error[:, 1:], dist_error)
    masks = (swing, stance[:, 1:], planted)
    loss = state_loss
    stats = []
    for error, mask, scale in zip(errors, masks, (.02, .02, .005), strict=True):
        cost = F.smooth_l1_loss(error / scale, torch.zeros_like(error), reduction="none")
        loss = loss + .25 * masked_mean(cost, mask)
        stats.extend(((error.abs() * mask).sum().detach(), mask.sum()))
    return loss, torch.stack(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 3 or args.window < 3:
        parser.error("Require positive steps and at least three samples and frames")
    if not args.check_only and (not args.out or args.out.exists()):
        parser.error("Use a new output model directory")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    robot = Robot()
    player = LearnedPlayback(args.base, robot)
    player.codec.to(args.device).requires_grad_(False)
    player.projector.requires_grad_(False)
    player.stepper.to(args.device)
    kin = FastKinematics(args.device)
    feet = [kin.body_names.index(f"leg_{s}6_link") for s in "lr"]
    sole = SwingClearanceCost(kin)
    foot_offset = torch.tensor(FOOT_OFFSET, dtype=torch.float32, device=args.device)
    data, train, held = load_teacher(args.teacher, robot, player, kin, feet, args.window, args.device)
    print("Train / validation windows:", {k: (len(v), len(held[k])) for k, v in train.items()}, flush=True)
    offsets = torch.arange(args.window, device=args.device)
    held = {k: v[torch.randperm(len(v), device=args.device)[:256]] for k, v in held.items()}

    def batch_loss(ids):
        return objective(player, kin, sole, feet, foot_offset, data, ids[:, None] + offsets)

    @torch.no_grad()
    def validate():
        scores = []
        for key, ids in held.items():
            stats = torch.zeros(6, device=args.device)
            score = 0.
            for batch in ids.split(args.batch):
                loss, counts = batch_loss(batch)
                stats += counts
                score += float(loss) * len(batch)
            mae = stats[::2] / stats[1::2].clamp_min(1)
            print(f"  {key}: swing height / stance heel-toe MAE (cm) {mae[0]*100:.2f} / {mae[1]*100:.2f}; "
                  f"stance horizontal displacement MAE (mm/frame) {mae[2]*1000:.2f}", flush=True)
            scores.append(score / len(ids))
        return sum(scores) / len(scores)

    def sample():
        n = args.batch // 3
        return torch.cat([v[torch.randint(len(v), (n if k != "other" else args.batch-2*n,), device=args.device)]
                          for k, v in train.items()])

    best = validate()
    if not math.isfinite(best):
        raise ValueError("Nonfinite baseline")
    print(f"Baseline validation loss {best:.4f}", flush=True)
    if args.check_only:
        batch_loss(sample())[0].backward()
        grads = [p.grad for p in player.stepper.parameters()]
        if not all(g is not None and g.isfinite().all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
            raise ValueError("Invalid Stepper gradients")
        print("Backward check passed; no optimizer step")
        return

    optimizer = torch.optim.AdamW(player.stepper.parameters(), lr=3e-5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "model"
        out.mkdir()
        for name in ("stepper.pt", "model.pt", "projector.pt"):
            shutil.copyfile(args.base / name, out / name)
        saved = torch.load(out / "stepper.pt", map_location="cpu", weights_only=True)
        projector = torch.load(out / "projector.pt", map_location="cpu", weights_only=True)
        best_step = 0
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            batch_loss(sample())[0].backward()
            torch.nn.utils.clip_grad_norm_(player.stepper.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            if step % 250 == 0 or step == args.steps:
                score = validate()
                print(f"{step}: validation loss {score:.4f}", flush=True)
                if score < best:
                    best, best_step = score, step
                    torch.save(dict(saved, stepper=player.stepper.state_dict(), window=args.window,
                                    teacher_validation_loss=best, teacher_step=step), out / "stepper.pt")
                    torch.save(dict(projector, stepper_sha256=checksum(out / "stepper.pt")), out / "projector.pt")
        LearnedPlayback(out, robot)
        out.rename(args.out)
    print(f"Selected step {best_step}; playback weights in {args.out}")


if __name__ == "__main__":
    main()
