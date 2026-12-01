"""Live native MM demonstrations and corrective labels from the current LMM."""

import mujoco
import numpy as np
from supermimic.acp.roban import get_spec
import torch

from supermimic.acp.footstep.learned_motion import LearnedPlayback
from supermimic.acp.footstep.motion_matching import (
    Robot,
    heading,
    rotate,
    upstream_clip_name,
    upstream_clips,
)
from supermimic.acp.footstep.native_search import NativePlayback
from supermimic.acp.footstep.play_lmm_tracker import OmnidirectionalSteering
from supermimic.acp.footstep.sole_clearance import PlatformSoleClearance
from tools.train_s17_teacher_projector import episode, HORIZON


class OnlineTeacher:
    def __init__(self, args, seed):
        self.rng = np.random.default_rng(seed)
        self.robot = Robot()
        clips = [
            (upstream_clip_name(c), c["frames"])
            for c in upstream_clips(args.upstream_roban)
        ]
        self.native = NativePlayback(*args.s17_search_library, self.robot, clips)
        self.student = LearnedPlayback(args.base, self.robot)
        self.floor = PlatformSoleClearance()

        self.gait_distill = args.gait_distill
        self.aligned = args.mm_trajectory or self.student.mm_trajectory
        self.student.mm_trajectory = self.aligned
        if self.aligned:
            self.stick = OmnidirectionalSteering(0.72, 2.2, 2.8, 0.20)
            self.mesh = get_spec(self_collision=True).compile()
            self.mesh_data = mujoco.MjData(self.mesh)
            # Mark only the hinge chains and feet involved in each contact.
            self.body_mask = np.zeros(
                (self.mesh.nbody, len(self.robot.joints) + 2), dtype=bool
            )
            for body in range(1, self.mesh.nbody):
                ancestor = body
                while ancestor:
                    for j, name in enumerate(self.robot.joints):
                        if self.mesh.jnt_bodyid[self.mesh.joint(name).id] == ancestor:
                            self.body_mask[body, j] = True
                    ancestor = int(self.mesh.body_parentid[ancestor])
                for j, side in enumerate("lr"):
                    self.body_mask[body, len(self.robot.joints) + j] = self.mesh.body(
                        body
                    ).name.startswith("leg_" + side)

    def pose_weights(self, poses):
        weights = np.ones((len(poses), len(self.robot.joints) + 2), np.float32)
        for i, q in enumerate(poses):
            self.mesh_data.qpos[:] = q
            mujoco.mj_forward(self.mesh, self.mesh_data)
            for contact in self.mesh_data.contact:
                a, b = self.mesh.geom_bodyid[[contact.geom1, contact.geom2]]
                if a and b and contact.dist < -0.001:
                    # Shared ancestors move both bodies rigidly; retain their labels.
                    weights[i, self.body_mask[a] ^ self.body_mask[b]] = 0.2
        return weights

    def drive(self, kind):
        rng = self.rng
        speed = rng.uniform(0.12, 1.0)
        side = rng.choice([-1, 1])
        if self.aligned and kind in (0, 1, 2, 3):
            if kind == 2:
                angle = rng.uniform(0.22, 1.34)
                direction = (rng.choice([-1, 1]) * np.cos(angle), side * np.sin(angle))
            else:
                direction = {0: (-1, 0), 1: (0, side), 3: (1, 0)}[kind]
            radius = 1.0 if rng.random() < 0.15 else np.sqrt(speed)
            walk = rng.random() < 0.20
            self.stick.reset(0.0)
            self.stick.walk = float(walk)
            cmd = self.stick.update_omnidirectional(
                (radius * direction[0], radius * direction[1], 0.0),
                walk=walk,
                robot_yaw=0.0,
                dpad=(False,) * 3,
                triggers=(0.0, 0.0),
                preserve_drive_angle=True,
            )
            return (*cmd, 0.0)
        if kind == 0:
            return (-0.8 * speed, 0.0, 0.0, 0.0)
        if kind == 1:
            return (0.0, side * 1.15 * speed, 0.0, 0.0)
        if kind == 2:
            theta = rng.uniform(0.22, 1.34)
            return (
                rng.choice([2.2, -0.8]) * speed * np.cos(theta),
                side * 1.15 * speed * np.sin(theta),
                0.0,
                0.0,
            )
        if kind == 3:
            return (2.2 * speed, 0.0, 0.0, 0.0)
        if kind == 4:
            return (
                rng.choice([0.0, 1.5]) * speed,
                0.0,
                side * rng.uniform(0.3, 1.7),
                0.0,
            )
        if kind == 5:
            return (
                rng.choice([0.0, 0.8, 1.5]),
                0.0,
                0.0,
                side * rng.choice([np.pi, rng.uniform(0.5, 2.9)]),
            )
        return (0.0, 0.0, 0.0, 0.0)

    @torch.no_grad()
    def batch(self, exp, size):
        native, rng, fps = self.native, self.rng, exp.player.fps
        self.student.projector.load_state_dict(exp.player.projector.state_dict())
        self.student.stepper.load_state_dict(exp.player.stepper.state_dict())
        length = 1 + fps + max(exp.ticks, fps + HORIZON + 2) + 3
        columns = [
            [] for _ in range(10 if self.gait_distill else 9 if self.aligned else 7)
        ]
        starts = []
        order = rng.permutation(np.arange(size) + rng.integers(7)) % 7
        switches = 0
        for i, kind in enumerate(order):
            first = self.drive(rng.integers(5))
            final = self.drive(kind)
            change = (
                int(rng.integers(6, fps + 2)) if rng.random() < 0.65 or final[3] else 1
            )
            ramp = (
                int(rng.integers(3, change))
                if change > 4 and not final[3] and rng.random() < 0.4
                else 0
            )
            if self.aligned and i % 4 == 0:
                final = self.drive(rng.choice([1, 2]))
                first = (0.0, -np.sign(final[1]) * rng.uniform(0.4, 1.75), 0.0, 0.0)
                change = int(rng.integers(8, fps + 1))
                ramp = 0
            pivot_trial = self.gait_distill and i % 4 == (1 if (i // 4) % 2 == 0 else 2)
            if pivot_trial:
                speed = rng.uniform(0.8, 2.2)
                first = (speed, 0.0, 0.0, 0.0)
                final = (speed, 0.0, 0.0, rng.choice([-np.pi, np.pi]))
                change = int(rng.integers(8, fps // 2 + 1))
                ramp = 0
            # Previous pose is required for a causal velocity on the first query.
            state = self.student.seed_state
            warm = np.asarray(
                first[:3] if pivot_trial else self.drive(rng.integers(5))[:3]
            )
            if i % 2 == 0:
                for _ in range(int(rng.integers(18, 90))):
                    prev = self.student.pose_and_velocity(state)[0]
                    state = self.student.step(state, warm)
                while state.outgoing is not None:
                    prev = self.student.pose_and_velocity(state)[0]
                    state = self.student.step(state, warm)
                current = self.student.pose_and_velocity(state)[0]
                native.anchor(prev, current)
            else:
                # Free MM rollout, warmed up under a distinct preceding stick input.
                for _ in range(int(rng.integers(20, 80))):
                    prev = native.pose.copy()
                    native.step(warm, body_yaw=float(heading(prev[3:7])))
            plans = []
            roots = []
            poses = [prev.copy()]
            intent = [(*warm, 0.0, 0.0)]
            blocks = [0]
            facing = last = float(heading(native.pose[3:7]))
            pad_turn = self.aligned and final[0] > 0 and abs(final[3]) == np.pi
            turn_completed = None
            pivot_onset = None
            for t in range(1, length):
                cmd = final if t >= change else first
                if ramp and change - ramp < t < change:
                    alpha = (t - change + ramp) / ramp
                    cmd = tuple(
                        np.asarray(first) * (1 - alpha) + np.asarray(final) * alpha
                    )
                raw = float(heading(native.pose[3:7]))
                facing += np.arctan2(np.sin(raw - last), np.cos(raw - last))
                last = raw
                if t == change:
                    goal = facing + cmd[3]
                remaining = goal - facing if cmd[3] else 0.0
                finite = bool(cmd[3])
                if pad_turn and t >= change:
                    if t == change:
                        self.stick.reset(raw)
                    drive, target = self.stick.replay_half_turn(
                        final[0], final[3], t == change, raw
                    )
                    cmd = (*drive, final[3])
                    finite = target is not None
                    remaining = target[1] if finite else 0.0
                    if not finite and turn_completed is None:
                        turn_completed = t
                if self.aligned:
                    roots.append(native.virtual_root())
                poses.append(native.pose.copy())
                intent.append((*cmd[:3], float(finite), remaining))
                blocks.append(
                    turn_completed + 1
                    if turn_completed is not None
                    else change + 1
                    if t >= change
                    else t + 1
                    if ramp and t > change - ramp
                    else 1
                )
                before = native.switches
                native.step(
                    cmd[:3],
                    **(
                        dict(heading_goal=(raw, remaining))
                        if finite
                        else dict(body_yaw=raw)
                    ),
                )
                if self.aligned:
                    plans.append(native.local_plan())
                if (
                    self.gait_distill
                    and pad_turn
                    and t == change
                    and native.turnaround_active()
                ):
                    pivot_onset = t
                switches += native.switches > before
            poses, drive, block = map(np.asarray, (poses, intent, blocks))
            x, z, physical, _, seed = episode(
                exp.robot,
                exp.player,
                dict(qpos=poses, intent=drive, block=block),
                include_seed=True,
            )
            if self.aligned:
                plan = x.new_tensor(np.asarray(plans)) * exp.player.feature_scale[
                    -12:
                ].to(x)
                x[1:, 15:27] = plan
                # The causal seed uses the same normalized trajectory channels.
                seed[1:, 15:27] = (
                    plan - exp.player.stepper.mean[15:27]
                ) / exp.player.stepper.std[15:27]
            if i % 2 == 0:
                seed[1] = state.motion.to(seed)
            labels = np.column_stack(
                (np.unwrap(heading(poses[:, 3:7])), drive[:, :2], drive[:, 3:])
            )
            signals = np.column_stack(
                (poses[:, :2], drive, np.r_[True, np.diff(block) != 0])
            )
            values = (x, z, physical, labels, self.floor.heights(poses), seed, signals)
            if self.aligned:
                if i % 2 == 0 and state.virtual_root is not None:
                    roots[0] = state.virtual_root.detach().cpu().numpy()[0]
                roots = np.vstack((roots[0], roots))
                origin_yaw = labels[:, 0]
                roots[:, :2] = rotate(roots[:, :2] - poses[:, :2], -origin_yaw)
                roots[:, 2:4] = rotate(roots[:, 2:4], -origin_yaw)
                roots[:, 4:6] = rotate(roots[:, 4:6], -origin_yaw)
                roots[:, [6, 8]] -= origin_yaw[:, None]
                values += (self.pose_weights(poses), roots)
            if self.gait_distill:
                values += (
                    np.arange(length) == (-1 if pivot_onset is None else pivot_onset),
                )
            for col, v in zip(
                columns,
                values,
                strict=True,
            ):
                col.append(torch.as_tensor(v, device=seed.device, dtype=seed.dtype))
            starts.append(i * length + 1)
        ids = torch.tensor(starts, device=seed.device)
        return [torch.cat(col) for col in columns], ids, ids + fps, switches
