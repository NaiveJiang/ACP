"""Fine-tune the native-teacher LMM through the frozen S17 tracker and its Blink dynamics."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.rotations import quat_to_mat, so3_exp, so3_log, yaw_mat
from supermimic.acp.checkpoint import load_checkpoint
from supermimic.acp.env import RESET_ROT, RESET_LIN_VEL, RESET_ANG_VEL, RESET_JOINT_POS
from supermimic.acp.mdp import normalize_xi
from supermimic.acp.reference_mimic import ReferenceCfg, check_interface
from supermimic.acp.roban import get_spec
from supermimic.acp.self_collision import SelfCollisionPenalty
from supermimic.acp.footstep.imagined_reference import FILE, ReferenceFeedback
from supermimic.acp.footstep.learned_motion import LearnedPlayback, checksum
from supermimic.acp.footstep.motion_codec import Q, QD
from supermimic.acp.footstep.motion_matching import FOOT_OFFSET, Robot, heading
from supermimic.acp.footstep.sole_clearance import (
    SwingClearanceCost,
    PlatformSoleClearance,
)
from supermimic.acp.footstep.train_feedback_lmm import Imagination
from tools.train_s17_teacher_projector import (
    FastKinematics,
    episode,
    objective,
    yaw_rate,
)
from tools.s17_maneuver_loss import forecast, rotate


def heading_rotation(angle):
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(
        *c.shape, 3, 3
    )


def penalty(error, unit):
    scaled = error / unit
    return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))


def load_examples(args, robot, player, rollout_ticks):
    manifest = json.loads((args.teacher / "manifest.json").read_text())
    if (
        manifest["format"] != "s17_native_projector_v1"
        or manifest["fps"] != player.fps
        or manifest["joints"] != robot.joints
    ):
        raise ValueError("Incompatible teacher library")
    columns = [[] for _ in range(7)]
    paired = [{k: [] for k in ("switch", "steady")} for _ in range(2)]
    all_ids = [[], []]
    platform = PlatformSoleClearance()
    offset = 0
    for entry in manifest["episodes"]:
        split = int(entry["validation"])
        with np.load(args.teacher / entry["file"]) as archive:
            x, z, physical, starts, seed = episode(
                robot, player, archive, include_seed=True
            )
            drive, block, poses = (archive[k] for k in ("intent", "block", "qpos"))
        all_ids[split].extend(offset + starts)
        labels = np.column_stack(
            (np.unwrap(heading(poses[:, 3:7])), drive[:, :2], drive[:, 3:])
        )
        # One second of live commands up to the forecast anchor. Beyond that
        # anchor only use MM labels produced while the external input was held.
        fps = player.fps
        anchors = np.arange(fps + 1, len(block) - max(fps, rollout_ticks) - 1)
        anchors = anchors[block[anchors] == block[anchors + max(fps, rollout_ticks)]]
        block_start = np.r_[True, np.diff(block) != 0]
        changed = np.r_[True, np.any(np.diff(drive[:, :4], axis=0) != 0, axis=1)]
        command_number = np.cumsum(changed | (block_start & (drive[:, 3] != 0)))
        transition = command_number[anchors - fps] != command_number[anchors]
        for key, mask in (("switch", transition), ("steady", ~transition)):
            paired[split][key].extend(offset + anchors[mask] - fps)
        signals = np.column_stack(
            (poses[:, robot.root : robot.root + 2], drive, block_start)
        )
        for col, values in zip(
            columns,
            (x, z, physical, labels, platform.heights(poses), seed, signals),
            strict=True,
        ):
            col.append(torch.as_tensor(values, device=args.device, dtype=torch.float32))
        offset += len(block)
    return (
        [torch.cat(col) for col in columns],
        [torch.tensor(i, device=args.device) for i in all_ids],
        [
            {
                k: torch.tensor(v, device=args.device, dtype=torch.long)
                for k, v in pool.items()
            }
            for pool in paired
        ],
    )


class Experiment:
    def __init__(self, args):
        self.args = args
        self.robot = Robot()
        self.player = LearnedPlayback(args.base, self.robot)
        ck = load_checkpoint(
            str(args.controller), map_location="cpu", weights_only=True
        )
        check_interface(ck)
        cfg = ReferenceCfg(**ck["reference_cfg"])
        if not (
            cfg.body_reference
            and ck["args"].get("lejulab_physics")
            and ck["args"].get("learner") == "blink"
        ):
            raise ValueError(
                "Use a LejuLab S17 body-heading Blink reference controller"
            )
        self.physics = Imagination(ck, cfg, args.device)
        self.feedback = ReferenceFeedback(self.physics.actor.hist).to(args.device)
        self.controller_hash = checksum(args.controller)
        if (args.base / FILE).exists():
            saved = torch.load(
                args.base / FILE, map_location=args.device, weights_only=True
            )
            if saved["controller_sha256"] != self.controller_hash or saved[
                "projector_sha256"
            ] != checksum(args.base / "projector.pt"):
                raise ValueError("Base feedback is paired with different weights")
            self.feedback.load_state_dict(saved["model"])
        p = self.player
        p.mm_trajectory |= args.mm_trajectory
        p.root_generator.to(args.device)
        if p.mm_trajectory and not args.s17_search_library:
            raise ValueError(
                "MM trajectory training requires the native online teacher"
            )
        p.codec.to(args.device).requires_grad_(False)
        p.stepper.to(args.device).requires_grad_(args.train_stepper)
        p.projector.to(args.device)
        p.input_mean, p.input_std = (
            p.input_mean.to(args.device),
            p.input_std.to(args.device),
        )
        self.kin = FastKinematics(args.device)
        self.feet = [self.kin.body_names.index(f"leg_{side}6_link") for side in "lr"]
        self.sole = SwingClearanceCost(self.kin)
        self.collision = SelfCollisionPenalty(
            get_spec(self_collision=True, primitive_soles=True).compile(), self.kin
        )
        self.reference_collision = SelfCollisionPenalty(
            get_spec(self_collision=True).compile(), self.kin
        )
        self.offsets = torch.tensor(cfg.offsets, device=args.device)
        samples = args.horizon + max(cfg.offsets) + 1
        self.time = torch.arange(samples + 1, device=args.device) * (0.02 * p.fps)
        self.ticks = math.ceil(samples * 0.02 * p.fps) + 1
        self.foot_offset = self.time.new_tensor(FOOT_OFFSET)
        if args.s17_search_library:
            if not p.exit_intent or p.fps != 60 or self.offsets.max().item() * 0.02 > 1:
                raise ValueError(
                    "Online teacher requires the 60 Hz exit-intent S17 LMM"
                )
            return
        self.data, self.all_ids, self.paired = load_examples(
            args, self.robot, p, self.ticks
        )
        if (
            not p.exit_intent
            or self.offsets.max().item() * 0.02 > 1
            or any(not len(v) for pool in self.paired for v in pool.values())
        ):
            raise ValueError(
                "Expected exit-intent LMM, <=1s tracker lookahead and steady/transition pairs in both splits"
            )
        self.reverse_ids = []
        for pool in self.paired:
            candidates = torch.cat(list(pool.values()))
            drive = self.data[6][candidates + p.fps, 2:6]
            reverse = (
                (drive[:, 0] < -0.2) & (drive[:, 1].abs() < 0.15) & (drive[:, 3] == 0)
            )
            self.reverse_ids.append(candidates[reverse])
        self.foot_offset = self.time.new_tensor(FOOT_OFFSET)

    def geometry(self, pos, rot, q):
        bp, br = self.kin.pose(pos, rot, q)
        ids = self.kin.tracked_idx
        height = self.sole.heights(bp[..., ids, :], br[..., ids, :, :])
        center = (bp[..., self.feet, :] + br[..., self.feet, :, :] @ self.foot_offset)[
            ..., :2
        ]
        return height, center, bp, br

    def paired_loss(self, ids, *, report=False):
        x, _, physical, labels, clearance, seed, signals = self.data[:7]
        fps = self.player.fps
        rows = ids[:, None] + torch.arange(2 * fps + 1, device=ids.device)
        inputs = signals[rows]
        yaw0 = labels[ids, 0]
        schedule = inputs[..., 2:]
        pose, xy, yaw = forecast(
            self.player,
            seed[ids],
            schedule[:, 0, :2],
            schedule[:, 0, 3].bool(),
            schedule[:, 0, 4],
            2 * fps,
            1,
            yaw_rate,
            schedule=schedule,
            root_state=self.data[8][ids] if len(self.data) > 8 else None,
        )
        pose, xy, yaw = (torch.stack(a, 1) for a in (pose, xy, yaw))
        target_xy = rotate(inputs[..., :2] - inputs[:, :1, :2], -yaw0[:, None])
        target_yaw = labels[rows, 0] - yaw0[:, None]
        rotation = quat_to_mat(pose[..., 1:5])
        tilt = yaw_mat(rotation).transpose(-1, -2) @ rotation
        local_root = F.pad(pose[..., :1], (2, 0))
        heights, _, bp, br = self.geometry(local_root, tilt, pose[..., Q])
        foot = (
            bp[..., self.feet, :]
            + br[..., self.feet, :, :] @ self.foot_offset
            - local_root[..., None, :]
        )
        target_foot = (x[rows, :6] / self.player.feature_scale[:6].to(x)).reshape_as(
            foot
        )
        errors = (
            xy - target_xy,
            yaw[..., None] - target_yaw[..., None],
            pose[..., Q] - physical[rows][..., Q],
            foot - target_foot,
            heights - clearance[rows],
            tilt - quat_to_mat(physical[rows][..., 1:5]),
            pose[..., :1] - physical[rows][..., :1],
            pose[..., 5:8] - physical[rows][..., 5:8],
        )

        weights = self.data[7][rows] if len(self.data) > 7 else None

        def score(times):
            lo, hi = times.floor().long(), times.ceil().long()

            def at(v):
                weight = (times - lo).reshape(1, -1, *([1] * (v.ndim - 2)))
                return torch.lerp(v[:, lo], v[:, hi], weight)

            path, angle, joint, feet, sole, root_rot, height, velocity = map(at, errors)
            joint_cost = penalty(joint, 0.25)
            foot_cost = penalty(feet, 0.05)
            if weights is not None:
                w = at(weights)
                joint_cost = (
                    F.smooth_l1_loss(
                        joint / 0.25, torch.zeros_like(joint), reduction="none"
                    )
                    * w[..., :-2]
                ).mean()
                foot_cost = (
                    F.smooth_l1_loss(
                        feet / 0.05, torch.zeros_like(feet), reduction="none"
                    )
                    * w[..., -2:, None]
                ).mean()
            loss = (
                penalty(path, 0.15)
                + penalty(angle, 0.35)
                + joint_cost
                + foot_cost
                + penalty(sole, 0.035)
                + penalty(root_rot, 0.25)
                + penalty(height, 0.05)
                + penalty(velocity, 0.4)
            )
            return loss, torch.stack(
                (
                    path.norm(dim=-1).mean() * 100,
                    angle.abs().mean().rad2deg(),
                    joint.abs().mean().rad2deg(),
                    feet.norm(dim=-1).mean() * 100,
                )
            ).detach()

        current, now_metrics = score(
            torch.arange(1, fps + 1, device=ids.device, dtype=xy.dtype)
        )
        future, future_metrics = score(fps + self.offsets * (0.02 * fps))
        support = torch.sigmoid((0.012 - heights) / 0.005)
        target_support = torch.sigmoid((0.012 - clearance[rows]) / 0.005)
        contact = F.smooth_l1_loss(support, target_support) + penalty(
            support.diff(dim=1) - target_support.diff(dim=1), 0.15
        )
        # Relative-foot pose errors alone allow the support foot to skate with
        # the pelvis. Evaluate displacement in the fixed rollout-start frame.
        world_feet = xy[:, :, None] + rotate(foot[..., :2], yaw[:, :, None])
        ref_world_feet = target_xy[:, :, None] + rotate(
            target_foot[..., :2], target_yaw[:, :, None]
        )
        ref_speed = ref_world_feet.diff(dim=1).norm(dim=-1) * fps
        # The sole center can move during a natural heel/toe roll. Only anchor
        # intervals where the native teacher actually kept that center planted.
        stance = (
            (clearance[rows][:, 1:] < 0.012)
            & (clearance[rows][:, :-1] < 0.012)
            & (ref_speed < 0.20)
        )
        speed = world_feet.diff(dim=1).norm(dim=-1) * fps
        skate = F.smooth_l1_loss(
            speed / 0.25, torch.zeros_like(speed), reduction="none"
        )
        slide_loss = (skate * stance).sum() / stance.sum().clamp_min(1)
        # Weight true swing separately: many low support frames would otherwise
        # dilute clearance errors on the short swing of a backwards step.
        teacher_height = clearance[rows]
        swing = teacher_height > 0.015
        shortfall = (teacher_height - heights).clamp_min(0)
        swing_loss = F.smooth_l1_loss(
            shortfall / 0.02, torch.zeros_like(shortfall), reduction="none"
        )
        swing_loss = (swing_loss * swing).sum() / swing.sum().clamp_min(1)
        # Score the published poses through transitions, including the worst
        # frames of each window so a brief shin/foot overlap is not averaged away.
        depth = self.reference_collision.depth(bp, br)
        overlap = (depth - 0.001).clamp_min(0)
        if weights is not None:
            clean = weights.amin(-1) == 1
            overlap = overlap * (1 + clean.to(overlap))
        tail = overlap.topk(max(1, fps // 10), dim=1).values
        loss = (
            current + future + contact + slide_loss + swing_loss + penalty(tail, 0.01)
        )
        if self.args.gait_distill:
            # Signed separations preserve which foot crosses in front and which lifts.
            foot_error = (
                foot[..., 0, :2]
                - foot[..., 1, :2]
                - (target_foot[..., 0, :2] - target_foot[..., 1, :2])
            )
            lift_error = (heights - teacher_height).diff(dim=-1)
            valid = weights[..., -2:].amin(-1, keepdim=True)
            for error, unit in ((foot_error, 0.05), (lift_error, 0.025)):
                loss = (
                    loss
                    + 0.5
                    * (
                        valid
                        * F.smooth_l1_loss(
                            error / unit, torch.zeros_like(error), reduction="none"
                        )
                    ).mean()
                )
            # Score the first second from the verified native clip commitment.
            # Express each path in its own facing at the instant of the command.
            onsets = self.data[9][rows[:, : fps + 1]].bool().nonzero()
            if len(onsets):
                b, t = onsets.unbind(1)
                ticks = t[:, None] + torch.arange(fps + 1, device=ids.device)
                batch = b[:, None]

                def relative(path, facing):
                    return rotate(
                        path[batch, ticks] - path[b, t][:, None], -facing[b, t][:, None]
                    )

                path = relative(xy, yaw)
                truth = relative(target_xy, target_yaw)
                stride = 6
                velocity_delta = (
                    (path[:, stride:, 0] - path[:, :-stride, 0])
                    - (truth[:, stride:, 0] - truth[:, :-stride, 0])
                ) * (fps / stride)
                loss = (
                    loss
                    + penalty(path[..., 1] - truth[..., 1], 0.06)
                    + penalty(velocity_delta, 0.35)
                )
                foot_delta = rotate(
                    world_feet[batch, ticks] - xy[b, t][:, None, None],
                    -yaw[b, t][:, None, None],
                ) - rotate(
                    ref_world_feet[batch, ticks] - target_xy[b, t][:, None, None],
                    -target_yaw[b, t][:, None, None],
                )
                loss = (
                    loss
                    + (
                        weights[batch, ticks, -2:, None]
                        * F.smooth_l1_loss(
                            foot_delta / 0.06,
                            torch.zeros_like(foot_delta),
                            reduction="none",
                        )
                    ).mean()
                )
        if self.args.robust:
            # The held part begins at fps. Allow half a second to respond, then
            # score signed body speed and uncommanded rotation over the last half.
            start = fps + fps // 2
            wanted = schedule[:, start, :2]
            straight = (schedule[:, start, 3] == 0) & (
                schedule[:, start, 2].abs() < 1e-5
            )
            velocity = rotate(xy[:, start:].diff(dim=1) * fps, -yaw[:, start:-1]).mean(
                1
            )
            error = F.smooth_l1_loss(
                (velocity - wanted) / 0.4, torch.zeros_like(wanted), reduction="none"
            ).mean(-1)
            drift = (yaw[:, -1] - yaw[:, start]) / ((2 * fps - start) / fps)
            drift_cost = F.smooth_l1_loss(
                drift / 0.35, torch.zeros_like(drift), reduction="none"
            )
            loss = loss + 0.5 * (
                (error + drift_cost) * straight
            ).sum() / straight.sum().clamp_min(1)
            joints = pose[..., Q]
            violation = (self.physics.mdp.soft_lo - joints).clamp_min(0) + (
                joints - self.physics.mdp.soft_hi
            ).clamp_min(0)
            loss = loss + 0.25 * penalty(violation.amax(-1), 0.10)
            if report:
                planted_speed = (speed * stance).sum() / stance.sum().clamp_min(1)
                missed_height = (shortfall * swing).sum() / swing.sum().clamp_min(1)
                return torch.stack(
                    (
                        (velocity - wanted).norm(dim=-1).mean(),
                        drift.abs().mean().rad2deg(),
                        planted_speed,
                        missed_height * 100,
                        depth.max() * 100,
                    )
                )
        return loss, torch.stack((now_metrics, future_metrics))

    def reset_noise(self, count):
        # Perturb only the imagined robot. Keep the MM demonstration and its
        # joystick inputs paired. Half the draws retain the nominal state.
        width = 9 + len(self.robot.joints)
        noise = torch.empty(count, width, device=self.args.device).uniform_(-1, 1)
        return noise * (torch.rand(count, 1, device=noise.device) < 0.5) * 0.5

    def reference(self, ids):
        _, _, _, label, _, z, _ = self.data[:7]
        goal = label[ids]
        fixed = torch.cat((self.data[6][ids, 2:5], goal[:, 3:]), 1)
        poses, path, angle = forecast(
            self.player,
            z[ids],
            goal[:, 1:3],
            goal[:, 3].bool(),
            goal[:, 4],
            self.ticks,
            1,
            yaw_rate,
            schedule=fixed[:, None, :].expand(-1, self.ticks, -1),
            root_state=self.data[8][ids] if len(self.data) > 8 else None,
        )
        pose, xy, yaw = (
            torch.stack(poses, 1),
            torch.stack(path, 1),
            torch.stack(angle, 1),
        )
        lo = self.time.long()
        weight = (self.time - lo)[None, :, None]

        def interpolate(x):
            return torch.lerp(x[:, lo], x[:, lo + 1], weight)

        joints = interpolate(pose[..., Q])
        xyz = interpolate(torch.cat((xy, pose[..., :1]), -1))
        yaw = interpolate(yaw[..., None]).squeeze(-1)
        qa, qb = pose[:, lo, 1:5], pose[:, lo + 1, 1:5]
        quat = torch.lerp(
            qa, torch.where((qa * qb).sum(-1, keepdim=True) < 0, -qb, qb), weight
        )
        rot = quat_to_mat(quat)
        rot = heading_rotation(yaw) @ yaw_mat(rot).transpose(-1, -2) @ rot
        h, center, bp, br = self.geometry(xyz, rot, joints)
        # Score the LMM pose itself before the preview's floor-height adjustment.
        teacher_h = self.data[4][ids[:, None] + self.time.round().long()]
        stance = (teacher_h[:, 1:] < 0.012) & (teacher_h[:, :-1] < 0.012)
        foot_speed = center.diff(dim=1).norm(dim=-1) / 0.02
        slide = (foot_speed * stance).sum() / stance.sum().clamp_min(1)
        reference_cost = (
            penalty(h - teacher_h, 0.04)
            + 0.4 * slide
            + penalty((-h).clamp_min(0), 0.01)
            + penalty((self.collision.depth(bp, br) - 0.001).clamp_min(0), 0.01)
        )
        # Match the flat-floor preview's clearance and contact translation before differentiating.
        lift = (-h.amin(-1)).clamp_min(0)
        support = (1 - (h + lift[..., None]) / 0.012).clamp(0, 1)
        w = torch.minimum(support[:, 1:], support[:, :-1])
        shift = -(w[..., None] * center.diff(dim=1)).sum(-2) / w.sum(
            -1, keepdim=True
        ).clamp_min(1)
        shift = shift * (
            0.007 / shift.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ).clamp_max(1)
        direction = F.normalize(xyz[:, 1:, :2] - xyz[:, :-1, :2], dim=-1, eps=1e-8)
        shift = (
            shift
            + (
                -(shift * direction).sum(-1, keepdim=True)
                - 0.001 * goal[:, None, 1:3].norm(dim=-1, keepdim=True)
            ).clamp_min(0)
            * direction
        )
        xyz = torch.cat(
            (
                xyz[..., :2] + F.pad(shift.cumsum(1), (0, 0, 1, 0)),
                xyz[..., 2:] + lift[..., None],
            ),
            -1,
        )
        return xyz, rot, joints, reference_cost

    def physics_loss(self, ids, noise=None):
        _, _, physical, labels, teacher_h = self.data[:5]
        ref_p, ref_R, ref_q, nominal_cost = self.reference(ids)
        velocity = (ref_p[:, 2:] - ref_p[:, :-2]) * 25
        omega = so3_log(ref_R[:, 2:] @ ref_R[:, :-2].transpose(-1, -2)) * 25
        qd = (ref_q[:, 2:] - ref_q[:, :-2]) * 25
        seed = physical[ids]

        def mv(r, v):
            return (r @ v[..., None]).squeeze(-1)

        R = quat_to_mat(seed[:, 1:5])
        R = yaw_mat(R).transpose(-1, -2) @ R
        state = (
            torch.cat((torch.zeros_like(seed[:, 5:7]), seed[:, :1]), 1),
            R,
            seed[:, 5:8],
            mv(R, seed[:, 8:11]),
            seed[:, Q],
            seed[:, QD],
        )
        if noise is not None:
            pos, rot, vel, omega0, joints, rates = state
            rot = so3_exp(noise[:, :3] * seed.new_tensor(RESET_ROT)) @ rot
            vel = vel + noise[:, 3:6] * seed.new_tensor(RESET_LIN_VEL)
            omega0 = omega0 + noise[:, 6:9] * seed.new_tensor(RESET_ANG_VEL)
            kin = self.physics.mdp.kin
            joints = (joints + noise[:, 9:] * RESET_JOINT_POS).clamp(kin.q_lo, kin.q_hi)
            height = self.geometry(pos, rot, joints)[0].amin(-1)
            lift = torch.where(noise.any(1), (-height).clamp_min(0), 0.0)
            state = (
                pos + F.pad(lift[:, None], (2, 0)),
                rot,
                vel,
                omega0,
                joints,
                rates,
            )
        wm = self.physics
        ctx = seed.new_zeros(len(ids), wm.mdp.context_dim)
        ctx[:, 0] = 1.0
        if wm.mdp.context_dim > len(self.robot.joints) + 4:
            ctx[:, -1] = 1.0
        boxes = seed.new_empty(len(ids), 0, 8)
        previous = wm.actor.project_action(
            (state[4] - wm.actor.reference_default) / wm.actor.reference_scale
        )
        history = wm.mdp.obs(state, previous, ctx)[:, None].expand(
            -1, wm.actor.hist, -1
        )
        _, center, _, _ = self.geometry(state[0], state[1], state[4])
        metrics = []
        loss = seed.new_zeros(())
        for t in range(self.args.horizon):
            idx = self.offsets + t
            window = (
                ref_p[:, idx],
                ref_R[:, idx],
                velocity[:, idx - 1],
                omega[:, idx - 1],
                ref_q[:, idx],
                qd[:, idx - 1],
            )
            adjusted = self.feedback(wm.actor.obs_norm(history), window)
            command = wm.task.command_from_reference(state, adjusted, boxes)
            act = wm.actor(history, command)
            state = wm.world.step(
                state, act, normalize_xi(ctx), wm.mdp.scan(state, boxes)
            )
            history = torch.cat(
                (history[:, 1:], wm.mdp.obs(state, act, ctx)[:, None]), 1
            )
            p, r, v, _, q, _ = state
            h, next_center, bp, br = self.geometry(p, r, q)
            overlap = self.collision.depth(bp, br)
            row = ids + round((t + 1) * 0.02 * self.player.fps)
            gt = physical[row]
            target_h = teacher_h[row]
            support = (target_h < 0.012) & (
                teacher_h[ids + round(t * 0.02 * self.player.fps)] < 0.012
            )
            speed = (next_center - center).norm(dim=-1) / 0.02
            slip = (speed * support).sum() / support.sum().clamp_min(1)
            center = next_center
            local_v = mv(yaw_mat(r).transpose(-1, -2), v)[:, :2]
            target_v = torch.where(
                labels[ids, 3:4].bool(), gt[:, 5:7], labels[ids, 1:3]
            )
            goal_R = heading_rotation(labels[row, 0] - labels[ids, 0]) @ quat_to_mat(
                gt[:, 1:5]
            )
            ground = (-h).clamp_min(0)
            joint_cost = penalty(q - gt[:, Q], 0.30)
            if len(self.data) > 7:
                joint_cost = (
                    F.smooth_l1_loss(
                        (q - gt[:, Q]) / 0.30, torch.zeros_like(q), reduction="none"
                    )
                    * self.data[7][row, :-2]
                ).mean()
            loss = (
                loss
                + penalty(local_v - target_v, 0.4)
                + penalty(r - goal_R, 0.3)
                + joint_cost
                + penalty(h - target_h, 0.04)
                + 0.4 * slip
                + penalty(ground, 0.01)
                + penalty((overlap - 0.001).clamp_min(0), 0.01)
                + penalty(adjusted[4] - window[4], 0.10)
            )
            metrics.append(
                torch.stack(
                    (
                        (local_v - target_v).abs().mean(),
                        slip,
                        ground.max(),
                        overlap.max(),
                    )
                ).detach()
            )
        return loss / self.args.horizon + 0.5 * nominal_cost, torch.stack(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "controller"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--upstream-roban", type=Path)
    parser.add_argument("--s17-search-library", nargs=3, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--train-stepper",
        action="store_true",
        help="Also fine-tune the autoregressive dynamics at a lower learning rate",
    )
    parser.add_argument(
        "--robust",
        action="store_true",
        help="Randomize imagined initial states and constrain settled command tracking and joint limits",
    )
    parser.add_argument(
        "--mm-trajectory",
        action="store_true",
        help="Use native-style virtual root queries and collision-aware online demonstrations",
    )
    parser.add_argument(
        "--gait-distill",
        action="store_true",
        help="Distil verified native pivots and relative foot trajectories",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.steps, args.horizon) < 1 or args.batch < 3 or args.horizon > 32:
        parser.error(
            "Use positive steps, a horizon of 1–32 control ticks and batch >=3"
        )
    if not args.check_only and (not args.out or args.out.exists()):
        parser.error("Choose a new output directory")
    online = bool(args.s17_search_library)
    if args.gait_distill and not (online and args.mm_trajectory):
        parser.error("--gait-distill requires the online teacher and --mm-trajectory")
    if online != bool(args.upstream_roban) or online == bool(args.teacher):
        parser.error(
            "Choose a recorded teacher OR the native online teacher with a motion library"
        )
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    exp = Experiment(args)
    if not online:
        print(
            "Train / held-out paired windows:",
            {k: (len(v), len(exp.paired[1][k])) for k, v in exp.paired[0].items()},
            flush=True,
        )

    def pair(split):
        pool = exp.paired[split]
        ids = torch.cat(
            [
                v[
                    torch.randint(
                        len(v),
                        (
                            args.batch // 2
                            if k == "switch"
                            else args.batch - args.batch // 2,
                        ),
                        device=args.device,
                    )
                ]
                for k, v in pool.items()
            ]
        )

        reverse = exp.reverse_ids[split]
        if len(reverse):
            n = max(1, args.batch // 6)
            # Replace some steady draws; keep the transition half of each batch.
            ids[-n:] = reverse[torch.randint(len(reverse), (n,), device=args.device)]
        return ids

    def score(pair_ids, teacher_ids, noise=None):
        physics, metrics = exp.physics_loss(pair_ids + exp.player.fps, noise)
        if len(exp.data) > 7:
            from tools.train_s17_teacher_projector import HORIZON

            # This auxiliary latent target mixes all joints and cannot mask one limb.
            clean = (
                exp.data[7][
                    teacher_ids[:, None]
                    + torch.arange(HORIZON + 1, device=teacher_ids.device)
                ].amin((1, 2))
                == 1
            )
            teacher_ids = teacher_ids[clean]
        teacher = (
            objective(exp.player, exp.kin, exp.feet, exp.data[:3], teacher_ids)
            if len(teacher_ids)
            else physics.new_zeros(())
        )
        paired, errors = exp.paired_loss(pair_ids)
        return paired + 0.25 * (teacher + physics), metrics, errors

    if online:
        from tools.s17_online_teacher import OnlineTeacher
        import atexit

        validation = OnlineTeacher(args, args.seed + 1)
        try:
            exp.data, validation_ids, validation_aux, switches = validation.batch(
                exp, 4 * args.batch
            )
        finally:
            validation.native.close()
        if args.gait_distill:
            count = int(exp.data[9].sum().item())
            print(
                f"Verified native moving pivots in validation: {count}/{len(validation_ids)}",
                flush=True,
            )
            if not count:
                raise ValueError(
                    "No verified native pivot in validation; increase --batch or change --seed"
                )
        held = list(
            zip(
                validation_ids.split(args.batch),
                validation_aux.split(args.batch),
                strict=True,
            )
        )
        teacher_stream = OnlineTeacher(args, args.seed)
        atexit.register(teacher_stream.native.close)
        print(
            f"Online C++ MM; {len(validation_ids)} fixed validation windows, {switches} matched-frame transitions",
            flush=True,
        )
    else:
        held = [
            (
                pair(1),
                exp.all_ids[1][
                    torch.randint(
                        len(exp.all_ids[1]), (args.batch,), device=args.device
                    )
                ],
            )
            for _ in range(4)
        ]
    if args.robust:
        held = [(*batch, exp.reset_noise(args.batch)) for batch in held]

    def training_score():
        noise = exp.reset_noise(args.batch) if args.robust else None
        if online:
            validation_data = exp.data
            try:
                exp.data, ids, aux, switches = teacher_stream.batch(exp, args.batch)
                if args.check_only:
                    print(
                        f"Fresh online batch: {len(ids)} windows, {(len(ids) + 1) // 2} student anchors, {switches} matched-frame transitions",
                        flush=True,
                    )
                return score(ids, aux, noise)[0]
            finally:
                exp.data = validation_data
        ids = exp.all_ids[0][
            torch.randint(len(exp.all_ids[0]), (args.batch,), device=args.device)
        ]
        return score(pair(0), ids, noise)[0]

    probes = {}
    if args.robust:
        candidates = (
            validation_ids if online else torch.cat(list(exp.paired[1].values()))
        )
        cmd = exp.data[6][candidates + exp.player.fps, 2:6]
        vx, vy, wz, finite = cmd.unbind(-1)
        ordinary = (wz == 0) & (finite == 0)
        fraction = (
            (vx / torch.where(vx < 0, 0.8, 2.2)).square() + (vy / 1.15).square()
        ).sqrt()
        for name, direction in (
            ("reverse", (vx < 0) & (vy == 0)),
            ("lateral", (vx.abs() < 0.02) & (vy.abs() > 0.05)),
            ("diagonal", (vx.abs() > 0.02) & (vy.abs() > 0.05)),
        ):
            samples = []
            for band in range(4):
                in_band = (fraction >= band / 4) & (
                    (fraction < (band + 1) / 4) if band < 3 else True
                )
                ids = candidates[ordinary & direction & in_band]
                if len(ids):
                    samples.append(ids[torch.randperm(len(ids), device=ids.device)[:3]])
            if samples:
                probes[name] = torch.cat(samples)

    @torch.no_grad()
    def validate():
        values = [score(*batch) for batch in held]
        loss = torch.stack([v[0] for v in values]).mean().item()
        for name, row in zip(
            ("Live", "Future"), torch.stack([v[2] for v in values]).mean(0)
        ):
            print(
                f"{name} MM errors: path {row[0]:.1f} cm, heading {row[1]:.1f} deg, joint {row[2]:.1f} deg, foot {row[3]:.1f} cm",
                flush=True,
            )
        m = torch.cat([v[1] for v in values])
        print(
            f"Held-out {loss:.4f}; imagined planar velocity MAE {m[:, 0].mean():.3f} m/s, stance foot speed {m[:, 1].mean():.3f} m/s, "
            f"peak ground/self overlap {100 * m[:, 2].max():.2f}/{100 * m[:, 3].max():.2f} cm",
            flush=True,
        )
        for name, ids in probes.items():
            v = exp.paired_loss(ids, report=True)
            print(
                f"{name} ({len(ids)} fixed holdout windows): speed error {v[0]:.3f} m/s, yaw drift {v[1]:.1f} deg/s, "
                f"teacher-stance foot speed {v[2]:.3f} m/s, swing shortfall {v[3]:.2f} cm, peak self overlap {v[4]:.2f} cm",
                flush=True,
            )
        return loss

    best = validate()
    if not math.isfinite(best):
        raise ValueError("Nonfinite baseline")
    params = list(exp.player.projector.parameters()) + list(exp.feedback.parameters())
    step_params = list(exp.player.stepper.parameters()) if args.train_stepper else []
    if args.check_only:
        if online:
            probe_loss = training_score()
            if not probe_loss.isfinite():
                raise RuntimeError("Nonfinite online loss")
            probe_loss.backward()
        else:
            exp.paired_loss(held[0][0])[0].backward()
        grads = [p.grad for p in [*exp.player.projector.parameters(), *step_params]]
        if not all(g is not None and g.isfinite().all() for g in grads) or not any(
            g.abs().max() > 0 for g in grads
        ):
            raise RuntimeError("Invalid MM imitation gradient")
        exp.player.projector.zero_grad(set_to_none=True)
        exp.physics_loss(
            held[0][0] + exp.player.fps, held[0][2] if args.robust else None
        )[0].backward()
        for module in (exp.player.projector, exp.feedback):
            grad = [p.grad for p in module.parameters()]
            if not all(g is not None and g.isfinite().all() for g in grad) or not any(
                g.abs().max() > 0 for g in grad
            ):
                raise RuntimeError("Invalid imagination gradient")
        print(
            "MM imitation and physics backward checks passed for Projector and reference feedback; no optimizer step"
        )
        return
    opt = torch.optim.AdamW(
        [{"params": params}, {"params": step_params, "lr": 3e-6}], lr=2e-5
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "model"
        shutil.copytree(args.base, out)
        saved = torch.load(
            args.base / "projector.pt", map_location="cpu", weights_only=True
        )

        stepper_ck = torch.load(
            out / "stepper.pt", map_location="cpu", weights_only=True
        )

        def save(step):
            if args.train_stepper:
                torch.save(
                    dict(stepper_ck, stepper=exp.player.stepper.state_dict()),
                    out / "stepper.pt",
                )
            torch.save(
                dict(
                    saved,
                    projector=exp.player.projector.state_dict(),
                    stepper_sha256=checksum(out / "stepper.pt"),
                    mm_trajectory=exp.player.mm_trajectory,
                    imagination_step=step,
                    imagination_score=best,
                ),
                out / "projector.pt",
            )
            torch.save(
                dict(
                    model=exp.feedback.state_dict(),
                    controller_sha256=exp.controller_hash,
                    projector_sha256=checksum(out / "projector.pt"),
                ),
                out / FILE,
            )

        save(0)
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            loss = training_score()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                params + step_params, 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 100 == 0 or step == args.steps:
                val = validate()
                if val < best:
                    best = val
                    save(step)
        out.rename(args.out)
    print(f"Saved best imagination model to {args.out}")


if __name__ == "__main__":
    main()
