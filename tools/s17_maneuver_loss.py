"""Track the published C++ turn/strafe path and both feet through repeated projections."""

import torch
from torch.nn import functional as F

from supermimic.acp.footstep.mm_trajectory import initial_root
from supermimic.rotations import quat_to_mat, yaw_mat
from supermimic.acp.footstep.motion_codec import Q
from supermimic.acp.footstep.motion_matching import (
    FOOT_OFFSET,
    LOOKAHEAD,
    POSTURE_WEIGHT,
    STANCE_WEIGHT,
)


def rotate(vector, angle):
    x, y = vector.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def forecast(
    player,
    motion,
    drive,
    finite,
    goal,
    steps,
    stride,
    rate_from_pose,
    *,
    schedule=None,
    root_state=None,
):
    outgoing = motion
    angle = torch.zeros_like(goal)
    xy = torch.zeros_like(drive)
    phase = torch.full_like(goal, player.blend_ticks, dtype=torch.long)
    timer = torch.zeros_like(phase)
    previous = motion.new_zeros(len(goal), 3)
    previous_goal = torch.zeros_like(goal)
    previous_finite = torch.zeros_like(finite)
    neutral = torch.zeros_like(phase)
    seed = player.seed_state.motion.to(motion)

    times = motion.new_tensor(LOOKAHEAD)
    start_weight = -0.20 * torch.expm1(-times / 0.20)
    scale = player.feature_scale.to(motion.device)
    dim = player.feature_dim

    def decode(state):
        raw = state * player.stepper.std + player.stepper.mean
        pose, contact = player.codec.decode(raw[:, :dim], raw[:, dim:])
        return raw, pose, contact

    virtual_root = root_state
    poses, paths, angles = [], [], []
    for tick in range(steps + 1):
        raw, pose, logits = decode(motion)
        if tick < steps:
            if schedule is not None:
                drive = schedule[:, tick, :2]
                rate = schedule[:, tick, 2]
                finite = schedule[:, tick, 3].bool()
                if schedule.shape[-1] == 6:
                    # A D-pad/trigger press is relative to this player's own
                    # facing. Between presses keep its destination latched.
                    if tick == 0:
                        goal = schedule[:, 0, 4]
                    else:
                        goal = torch.where(
                            schedule[:, tick, 5].bool() & finite,
                            angle + schedule[:, tick, 4],
                            goal,
                        )
                else:
                    goal = schedule[:, tick, 4]
            else:
                rate = torch.zeros_like(angle)
            error = goal - angle
            turn_rate = torch.where(finite, (5 * error).clamp(-2.8, 2.8), rate)
            command = torch.cat((drive, turn_rate[:, None]), 1)
            quiet = torch.where(
                finite,
                (drive.abs().amax(1) < 1e-5) & (error.abs() < torch.pi / 180),
                command.abs().amax(1) < 1e-5,
            )
            neutral = torch.where(quiet, neutral + 1, 0)
            settle = (
                (neutral >= round(0.3 * player.fps))
                & (phase >= player.blend_ticks)
                & player.platform_floor
            )
            changed = (
                (command - previous).abs() > motion.new_tensor([0.075, 0.075, 0.12])
            ).any(1)
            change_angle = (goal - previous_goal + torch.pi).remainder(
                2 * torch.pi
            ) - torch.pi
            changed |= (finite != previous_finite) | (
                finite & (change_angle.abs() > 0.12)
            )
            due = (phase >= player.blend_ticks) & ((timer <= 0) | changed) & ~settle
            mm_query = None
            if getattr(player, "mm_trajectory", False):
                if virtual_root is None:
                    virtual_root = initial_root(
                        xy, angle, pose[:, 5:7], rate_from_pose(pose)
                    )
                virtual_root, mm_query = player.root_generator(
                    virtual_root, xy, angle, drive, rate, finite, error, bool(due.any())
                )
            if due.any():
                bounded = error.clamp(-torch.pi, torch.pi)
                vel = torch.where(finite[:, None], rotate(drive, bounded), drive)
                face_arc = rate[:, None] * times
                along = times * torch.sinc(face_arc / torch.pi)
                across = (
                    0.5
                    * times
                    * face_arc
                    * torch.sinc(face_arc / (2 * torch.pi)).square()
                )
                vx, vy = drive[:, :1], drive[:, 1:]
                arc = torch.stack(
                    (along * vx - across * vy, across * vx + along * vy), -1
                )
                exit_path = times[:, None] * vel[:, None] + start_weight[:, None] * (
                    pose[:, None, 5:7] - vel[:, None]
                )
                path = torch.where(finite[:, None, None], exit_path, arc)
                face = torch.where(
                    finite[:, None],
                    bounded[:, None] * (1 - torch.exp(-times / 0.20)),
                    face_arc,
                )
                desired = (
                    torch.cat(
                        (
                            path.flatten(1),
                            torch.stack((face.cos(), face.sin()), -1).flatten(1),
                        ),
                        1,
                    )
                    * scale[-12:]
                )
                if mm_query is not None:
                    desired = mm_query * scale[-12:]
                key = torch.cat(
                    (vel, torch.where(finite, bounded, rate)[:, None], finite[:, None]),
                    1,
                )
                query = torch.cat(
                    (
                        raw[:, : dim - 12],
                        desired,
                        key,
                        pose[:, Q] * POSTURE_WEIGHT,
                        logits.sigmoid() * STANCE_WEIGHT,
                    ),
                    1,
                )
                proposal = player.projector(
                    (query - player.input_mean) / player.input_std
                )
                projected = (
                    proposal[:, dim - 12 : dim] * player.stepper.std[dim - 12 : dim]
                    + player.stepper.mean[dim - 12 : dim]
                )
                accept = due & (
                    changed
                    | (
                        (projected - desired).square().sum(1)
                        < (raw[:, dim - 12 : dim] - desired).square().sum(1)
                    )
                )
                outgoing = torch.where(accept[:, None], motion, outgoing)
                motion = torch.where(accept[:, None], proposal, motion)
                phase = torch.where(accept, 0, phase)
                timer = torch.where(due, player.project_interval, timer)
            previous = torch.where((due | settle)[:, None], command, previous)
            previous_goal = torch.where(due | settle, goal, previous_goal)
            previous_finite = torch.where(due | settle, finite, previous_finite)
            if due.any():
                _, pose, _ = decode(motion)
        _, old, _ = decode(outgoing)
        sign = torch.where(
            (old[:, 1:5] * pose[:, 1:5]).sum(1, keepdim=True) < 0, -1.0, 1.0
        )
        aligned = torch.cat((pose[:, :1], pose[:, 1:5] * sign, pose[:, 5:]), 1)
        fraction = (phase / player.blend_ticks).clamp_max(1.0)[:, None]
        published = torch.lerp(old, aligned, fraction.square() * (3 - 2 * fraction))
        if tick % stride == 0 or tick == steps:
            poses.append(published)
            paths.append(xy)
            angles.append(angle)
        if tick < steps:
            delta = rate_from_pose(published) / player.fps
            error = goal - angle
            bounded_delta = delta.clamp(
                min=error.clamp_max(0.0), max=error.clamp_min(0.0)
            )
            delta = torch.where(finite, bounded_delta, delta)
            remaining = (round(0.7 * player.fps) - neutral + 1).clamp_min(1)
            gain = ((remaining - 1) / max(1, round(0.4 * player.fps))).clamp_max(1.0)
            heading = torch.where(settle, angle, angle + 0.5 * delta)
            xy = (
                xy
                + rotate(published[:, 5:7], heading)
                * torch.where(settle, gain, 1.0)[:, None]
                / player.fps
            )
            delta = torch.where(
                settle, torch.where(finite, error / remaining, delta * gain), delta
            )
            settled = torch.lerp(
                motion, seed.expand_as(motion), remaining.reciprocal()[:, None]
            )
            angle = angle + delta
            outgoing = torch.where(
                (phase < player.blend_ticks)[:, None], outgoing, motion
            )
            outgoing, motion = player.stepper(torch.cat((outgoing, motion))).chunk(2)
            motion = torch.where(settle[:, None], settled, motion)
            phase, timer = phase + 1, torch.where(settle, 0, timer - 1)

    return poses, paths, angles


def objective(player, kin, feet, data, labels, ids, rate_from_pose):
    x, latent, _ = data
    # Labels: recorded planar root, continuous yaw, drive, finite flag, remaining angle.
    target = labels[ids[:, None] + torch.arange(player.fps + 1, device=ids.device)]
    xy0, yaw0 = target[:, 0, :2], target[:, 0, 2]
    drive, finite, goal = target[:, 0, 3:5], target[:, 0, 5] > 0.5, target[:, 0, 6]
    motion = latent[ids]
    poses, paths, angles = forecast(
        player, motion, drive, finite, goal, player.fps, 3, rate_from_pose
    )
    sampled = torch.arange(0, player.fps + 1, 3, device=ids.device)
    if player.fps % 3:
        sampled = torch.cat((sampled, sampled.new_tensor([player.fps])))
    reference = target[:, sampled]
    path_error = torch.stack(paths, 1) - rotate(
        reference[..., :2] - xy0[:, None], -yaw0[:, None]
    )
    angle_error = torch.stack(angles, 1) - (reference[..., 2] - yaw0[:, None])
    physical = torch.stack(poses, 1)
    rotation = quat_to_mat(physical[..., 1:5])
    tilt = yaw_mat(rotation).transpose(-1, -2) @ rotation
    pos, orient = kin.pose(torch.zeros_like(physical[..., 5:8]), tilt, physical[..., Q])
    foot = pos[..., feet, :] + orient[..., feet, :, :] @ motion.new_tensor(FOOT_OFFSET)
    ref_foot = (
        x[ids[:, None] + sampled, :6] / player.feature_scale.to(motion.device)[:6]
    ).reshape_as(foot)
    # Teacher query foot coordinates are relative to the pelvis in its heading frame.
    foot_error = foot - ref_foot

    def huber(error, unit):
        scaled = error / unit
        return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))

    loss = huber(path_error, 0.15) + huber(angle_error, 0.35) + huber(foot_error, 0.05)
    return loss, (
        path_error.norm(dim=-1).mean(),
        angle_error.abs().mean().rad2deg(),
        foot_error.norm(dim=-1).mean(),
    )
