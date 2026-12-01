"""Export the S17 body-heading LMM and EMA tracker as one stateful ONNX graph."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List

import numpy as np
import onnx
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from supermimic.acp.checkpoint import load_checkpoint
from supermimic.acp.footstep.learned_motion import (
    BoundedHeadingCommand,
    LearnedPlayback,
    checksum,
)
from supermimic.acp.footstep.mm_trajectory import initial_root
from supermimic.acp.footstep.imagined_reference import ReferenceFeedback, FILE
from supermimic.acp.footstep.motion_matching import (
    Robot,
    LOOKAHEAD,
    FOOT_OFFSET,
    POSTURE_WEIGHT,
    STANCE_WEIGHT,
)
from supermimic.acp.footstep.reference_planner import ReferencePlanner
from supermimic.acp.footstep.sole_clearance import PlatformSoleClearance
from supermimic.acp.kinematics import RobotKinematics
from supermimic.acp.mdp import MDP, RewardCfg
from supermimic.acp.reference_mimic import (
    ReferenceCfg,
    ReferenceTask,
    build_policy,
    check_interface,
)
from supermimic.acp.robot import default_joint_pos_list
from supermimic.rotations import quat_to_mat, quat_slerp


def cat(parts: List[Tensor]):
    return torch.cat([p.reshape(-1) for p in parts])


def rotate(x: Tensor, a: Tensor):
    c, s = a.cos(), a.sin()
    return torch.stack((c * x[0] - s * x[1], s * x[0] + c * x[1]), -1)


def product(a: Tensor, b: Tensor):
    scalar = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    vector = (
        a[..., :1] * b[..., 1:]
        + b[..., :1] * a[..., 1:]
        + torch.cross(a[..., 1:], b[..., 1:], dim=-1)
    )
    return torch.cat((scalar, vector), -1)


class Planner(nn.Module):
    """60 Hz playback, including the speculative branch used for future samples."""

    def __init__(self, p):
        super().__init__()
        self.d = p.stepper.mean.numel()
        self.f = p.feature_dim
        self.projector = p.projector
        self.stepper = p.stepper
        self.decoder = p.codec.decompressor
        self.mm_trajectory = p.mm_trajectory
        self.root_generator = p.root_generator
        self.exit_intent = p.exit_intent
        self.posture_weight = float(POSTURE_WEIGHT)
        self.stance_weight = float(STANCE_WEIGHT)
        for name, value in dict(
            seed=p.seed_state.motion,
            mean=p.input_mean,
            std=p.input_std,
            scale=p.feature_scale[-12:],
            fm=p.codec.feature_mean,
            fs=p.codec.feature_std,
            pm=p.codec.pose_mean,
            ps=p.codec.pose_std,
            times=torch.tensor(LOOKAHEAD).float(),
            threshold=torch.tensor([0.075, 0.075, 0.12]),
        ).items():
            self.register_buffer(name, value)

    def decode(self, motion: Tensor):
        z = motion * self.stepper.std + self.stepper.mean
        raw = self.decoder(torch.cat(((z[: self.f] - self.fm) / self.fs, z[self.f :])))
        return raw[:53] * self.ps + self.pm, raw[53:]

    def pose(self, state: Tensor):
        m = state[: self.d]
        tail = state[2 * self.d :]
        xy, yaw, blend = tail[:2], tail[2], tail[7]
        pose, contact = self.decode(m)
        if bool(blend > 0):
            old, _ = self.decode(state[self.d : 2 * self.d])
            sign = torch.where((old[1:5] * pose[1:5]).sum() < 0, -1.0, 1.0)
            new = torch.cat((pose[:1], pose[1:5] * sign, pose[5:]))
            t = blend / 13.0
            pose = old + t * t * (3.0 - 2.0 * t) * (new - old)
        q = F.normalize(pose[1:5], dim=0)
        w, x, y, z = q.unbind()
        fx, fy, fz = (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        )
        u, v, r = pose[8:11].unbind()
        ax = fx * u + 2.0 * (x * y - w * z) * v + 2.0 * (x * z + w * y) * r
        ay = fy * u + (1.0 - 2.0 * (x * x + z * z)) * v + 2.0 * (y * z - w * x) * r
        az = fz * u + 2.0 * (y * z + w * x) * v + (1.0 - 2.0 * (x * x + y * y)) * r
        rate = az - fz * (fx * ax + fy * ay) / (fx * fx + fy * fy).clamp_min(1e-6)
        half = 0.5 * (yaw - torch.atan2(fy, fx))
        hquat = torch.stack((half.cos(), half * 0.0, half * 0.0, half.sin()))
        return cat([xy, pose[0], product(hquat, q), pose[11:32]]), pose[5:7], rate

    def advance(self, state: Tensor, intent: Tensor, velocity: Tensor, rate: Tensor):
        m, old = state[: self.d], state[self.d : 2 * self.d]
        tail = state[2 * self.d :]
        xy, yaw, prev, wait, blend, quiet_ticks, prev_mode, prev_goal = (
            tail[:2],
            tail[2],
            tail[3:6],
            tail[6],
            tail[7],
            tail[8],
            tail[9],
            tail[10],
        )
        drive, mode, goal = intent[:2], intent[3], intent[4]
        error = goal - yaw
        wz = torch.where(mode > 0, (5.0 * error).clamp(-2.8, 2.8), intent[2])
        cmd = cat([drive, wz])
        virtual = tail[11:]
        mm_query = state.new_zeros(12)
        if self.mm_trajectory:
            virtual, features = self.root_generator(
                virtual.reshape(1, 9),
                xy[None],
                yaw[None],
                drive[None],
                intent[2:3],
                mode[None] > 0,
                error[None],
                bool(blend == 0),
            )
            virtual = virtual.reshape(9)
            mm_query = features[0]
        quiet = (
            (mode > 0) & (drive.abs().max() < 1e-5) & (error.abs() < 0.017453293)
        ) | ((mode == 0) & (cmd.abs().max() < 1e-5))
        neutral = torch.where(quiet, quiet_ticks + 1.0, 0.0)
        if bool((neutral >= 18) & (blend == 0)):
            remaining = (43.0 - neutral).clamp_min(1.0)
            gain = ((remaining - 1.0) / 24.0).clamp(0, 1)
            xy = xy + rotate(velocity, yaw) * gain / 60.0
            yaw = yaw + torch.where(mode > 0, error / remaining, rate * gain / 60.0)
            return cat(
                [
                    m + (self.seed - m) / remaining,
                    old,
                    xy,
                    yaw,
                    cmd,
                    wait * 0.0,
                    blend,
                    neutral,
                    mode,
                    goal,
                    virtual,
                ]
            )
        changed = (
            ((cmd - prev).abs() > self.threshold).any()
            | (mode != prev_mode)
            | ((mode > 0) & ((goal - prev_goal).abs() > 0.12))
        )
        switched = False
        if bool((blend == 0) & ((wait <= 0) | changed)):
            t = self.times
            if bool(mode > 0) and self.exit_intent:
                angle = error.clamp(-3.14159265, 3.14159265)
                exit_v = rotate(drive, angle)
                pos = t[:, None] * exit_v + (0.2 * (1.0 - (-t / 0.2).exp()))[
                    :, None
                ] * (velocity - exit_v)
                angles = angle * (1.0 - (-t / 0.2).exp())
                key = cat([exit_v, angle, mode])
            else:
                duration = torch.where(
                    mode > 0,
                    torch.minimum(t, error.abs() / wz.abs().clamp_min(1e-9)),
                    t,
                )
                angles = wz * duration
                safe = torch.where(wz.abs() > 1e-5, wz, torch.ones_like(wz))
                along = torch.where(wz.abs() > 1e-5, angles.sin() / safe, duration)
                across = torch.where(
                    wz.abs() > 1e-5,
                    (1.0 - angles.cos()) / safe,
                    0.5 * wz * duration.square(),
                )
                pos = torch.stack(
                    (
                        along * drive[0] - across * drive[1],
                        across * drive[0] + along * drive[1],
                    ),
                    -1,
                )
                pos = pos + (t - duration)[:, None] * rotate(drive, angles)
                key = cat([cmd, mode * 0.0]) if self.exit_intent else cmd
            desired = (
                cat([pos, torch.stack((angles.cos(), angles.sin()), -1)]) * self.scale
            )
            if self.mm_trajectory:
                desired = mm_query * self.scale
            prev_mode, prev_goal = mode, goal
            current = m * self.stepper.std + self.stepper.mean
            pose, contact = self.decode(m)
            query = cat(
                [
                    current[: self.f - 12],
                    desired,
                    key,
                    pose[11:32] * self.posture_weight,
                    contact.sigmoid() * self.stance_weight,
                ]
            )
            target = self.projector((query - self.mean) / self.std)
            predicted = target * self.stepper.std + self.stepper.mean
            if bool(
                changed
                | (
                    (predicted[self.f - 12 : self.f] - desired).square().sum()
                    < (current[self.f - 12 : self.f] - desired).square().sum()
                )
            ):
                old, m = m, target
                switched = True
            prev, wait = cmd, torch.ones_like(wait) * 15.0
        delta = rate / 60.0
        if bool(mode > 0):
            delta = torch.maximum(
                torch.minimum(delta, error.clamp_min(0.0)), error.clamp_max(0.0)
            )
        xy = xy + rotate(velocity, yaw + 0.5 * delta) / 60.0
        if switched or bool(blend > 0):
            blend = blend + 1.0
            if bool(blend < 13):
                old = self.stepper(old)
            else:
                blend = blend * 0.0
        return cat(
            [
                self.stepper(m),
                old,
                xy,
                yaw + delta,
                prev,
                wait - 1,
                blend,
                neutral,
                prev_mode,
                prev_goal,
                virtual,
            ]
        )

    def forward(
        self,
        state: Tensor,
        prev: Tensor,
        cmd: Tensor,
        phase: Tensor,
        reset: Tensor,
        yaw: Tensor,
    ):
        # phase is the fraction of a 60 Hz tick at the current 50 Hz sample.
        if bool(reset > 0):
            zero = yaw * 0.0
            state = cat(
                [
                    self.seed,
                    self.seed,
                    state[:2] * 0.0,
                    yaw,
                    state[:3] * 0.0,
                    zero,
                    zero,
                    zero + 60.0,
                    zero,
                    zero,
                ]
            )
            if self.mm_trajectory:
                _, v, w = self.pose(state)
                state = cat(
                    [
                        state,
                        initial_root(
                            state.new_zeros((1, 2)), yaw[None], v[None], w[None]
                        ),
                    ]
                )
        commit = state
        poses = torch.jit.annotate(List[Tensor], [])
        for i in range(int(torch.ceil(phase + 61.2 - 1e-5).long()) + 1):
            pose, v, w = self.pose(state)
            poses.append(pose)
            intent = prev if i == 0 and bool(phase > 0) else cmd
            state = self.advance(state, intent, v, w)
            if i + 1 == int(torch.floor(phase + 1.2 + 1e-5)):
                commit = state
        return torch.stack(poses), commit


class OmniPolicy(nn.Module):
    def __init__(self, playback, checkpoint, feedback=None):
        super().__init__()
        cfg = ReferenceCfg(**checkpoint["reference_cfg"])
        if (
            not cfg.body_reference
            or checkpoint["args"].get("s17_actuators")
            or playback.fps != 60
        ):
            raise ValueError("Expected S17 body-heading, explicit PD and a 60 Hz LMM")
        self.mdp = MDP(
            RobotKinematics("cpu"),
            None,
            torch.tensor(default_joint_pos_list()),
            RewardCfg(body_reference=True),
        )
        self.task = ReferenceTask(cfg, self.mdp)
        self.hist = int(checkpoint["args"]["hist"])
        self.policy = build_policy(self.mdp, self.task, self.hist).eval()
        self.policy.load_state_dict(checkpoint["pi_ema"])
        self.planner = torch.jit.script(Planner(playback))
        self.feedback = feedback
        self.state_size = 2 * self.planner.d + 11 + 9 * int(playback.mm_trajectory)
        self.register_buffer("offsets", torch.tensor(cfg.offsets))
        sole = PlatformSoleClearance()
        kin = self.mdp.kin
        self.feet = [kin.body_names.index(f"leg_{side}6_link") for side in "lr"]
        self.register_buffer(
            "geom_pos", torch.tensor(sole.model.geom_pos[sole.geoms]).float()
        )
        self.register_buffer(
            "geom_rot",
            quat_to_mat(torch.tensor(sole.model.geom_quat[sole.geoms]).float()),
        )
        self.register_buffer("sizes", torch.tensor(sole.size).float())
        self.register_buffer("cylinders", torch.tensor(sole.cylinders))
        self.register_buffer("foot_offset", torch.tensor(FOOT_OFFSET).float())

    def grounded(self, p, q, r, previous, reset, drive):
        zeros = torch.zeros_like(p)
        bp, br, _, _ = self.mdp.kin.forward(
            p, r, zeros, zeros, q, torch.zeros_like(q), all_bodies=True
        )
        foot, rot = bp[:, self.feet], br[:, self.feet]
        centers = (foot + (rot @ self.foot_offset))[..., :2]
        gz = (
            foot[:, :, None] + (rot[:, :, None] @ self.geom_pos[..., None]).squeeze(-1)
        )[..., 2]
        up = (rot[:, :, None] @ self.geom_rot)[..., 2, :]
        extent = torch.where(
            self.cylinders,
            self.sizes[..., 0] * up[..., :2].norm(dim=-1)
            + self.sizes[..., 1] * up[..., 2].abs(),
            (self.sizes * up.abs()).sum(-1),
        )
        heights = (gz - extent).amin(-1)
        lift = (-heights.amin(-1, keepdim=True)).clamp_min(0.0)
        support = (1.0 - (heights + lift) / 0.012).clamp(0.0, 1.0)
        prior = torch.where(reset > 0, centers[0], previous[:4].reshape(2, 2))
        weight = torch.minimum(
            support,
            torch.cat(
                (torch.where(reset > 0, support[0], previous[4:])[None], support[:-1])
            ),
        )
        travel = centers - torch.cat((prior[None], centers[:-1]))
        shift = -(travel * weight[..., None]).sum(1) / weight.sum(
            1, keepdim=True
        ).clamp_min(1.0)
        shift = shift * (
            0.007 / shift.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ).clamp_max(1.0)
        delta = p[1:, :2] - p[:-1, :2]
        direction = F.normalize(torch.cat((delta[:1], delta)), dim=-1)
        speed = drive.norm()
        shift = shift + torch.where(
            speed > 0,
            (-(shift * direction).sum(-1, keepdim=True) - 0.001 * speed).clamp_min(0.0)
            * direction,
            0.0,
        )
        return torch.cat((p[:, :2] + shift.cumsum(0), p[:, 2:] + lift), -1), cat(
            [centers[0], support[0]]
        )

    def forward(self, history, intent, memory, phase, reset):
        raw = history
        rot = quat_to_mat(raw[:, 1:5])
        yaw = torch.atan2(rot[-1, 1, 0], rot[-1, 0, 0])
        poses, next_state = self.planner(
            memory[: self.state_size], memory[-11:-6], intent, phase, reset, yaw
        )
        poses = poses.reshape(63, 28)
        t = phase + torch.arange(52, dtype=raw.dtype) * 1.2
        lo = t.floor().long()
        hi = (lo + 1).clamp_max(62)
        weight = t - lo
        sample = poses[lo] + (poses[hi] - poses[lo]) * weight[:, None]
        quat = quat_slerp(poses[lo, 3:7], poses[hi, 3:7], weight)
        r = quat_to_mat(quat)
        p, feet = self.grounded(
            sample[:, :3], sample[:, 7:], r, memory[-6:], reset, intent[:2]
        )
        idx = self.offsets
        delta = product(
            quat[idx + 1], torch.cat((quat[idx - 1, :1], -quat[idx - 1, 1:]), -1)
        )
        delta = delta * torch.where(delta[:, :1] < 0, -1.0, 1.0)
        v = delta[:, 1:]
        norm = v.norm(dim=-1, keepdim=True)
        ang = v * (50.0 * torch.atan2(norm, delta[:, :1]) / norm.clamp_min(1e-9))
        window = tuple(
            a[None]
            for a in (
                p[idx],
                r[idx],
                (p[idx + 1] - p[idx - 1]) * 25.0,
                ang,
                sample[idx, 7:],
                (sample[idx + 1, 7:] - sample[idx - 1, 7:]) * 25.0,
            )
        )
        pos = torch.cat((torch.zeros_like(raw[:, :2]), raw[:, :1]), 1)
        state = (
            pos,
            rot,
            torch.zeros_like(pos),
            (rot @ raw[:, 5:8, None]).squeeze(-1),
            raw[:, 8:29],
            raw[:, 29:50],
        )
        obs = self.mdp.obs(
            state, raw[:, 50:71], torch.zeros((self.hist, self.mdp.context_dim))
        )
        if self.feedback is not None:
            window = self.feedback(self.policy.obs_norm(obs[None]), window)
        goal = self.task.command_from_reference(
            tuple(x[-1:] for x in state), window, torch.zeros((1, 0, 8))
        )
        return self.policy(obs[None], goal)[0], cat([next_state, intent, feet])


def verify_export(session, model, playback, raw):
    """Exercise actual deployment memory against the original 50/60 Hz Python planner."""
    memory = np.zeros(model.state_size + 11, np.float32)
    previous_actions = torch.zeros(21)
    max_error = 0.0
    for frame in range(100):
        reset = frame in (0, 80)
        tick = frame if frame < 80 else frame - 80
        yaw = 0.35 if frame < 80 else -0.2
        sample = raw[-1].clone()
        sample[1:5] = torch.tensor([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        sample[29] = 0.05 * np.sin(frame * 0.1)
        sample[50:71] = previous_actions if not reset else 0.0
        raw = sample.expand_as(raw) if reset else torch.cat((raw[1:], sample[None]))
        if reset:
            playback.state = replace(playback.seed_state, yaw=yaw)
            planner = ReferencePlanner(playback, offsets=model.task.cfg.offsets)
        finite_turn = 38 <= frame < 66
        drive = [0.7, 0.1] if 5 <= frame < 74 else [0.0, 0.0]
        yaw_rate = 0.4 if 22 <= frame < 38 else 0.0
        goal = yaw + 2.6 if finite_turn else 0.0
        intent = np.array([*drive, yaw_rate, float(finite_turn), goal], np.float32)
        cmd = (
            BoundedHeadingCommand(tuple(drive), goal, 2.8)
            if finite_turn
            else intent[:3].astype(float)
        )
        fields = planner.plan(cmd)
        window = tuple(
            torch.as_tensor(v, dtype=torch.float32)[None] for v in fields.components()
        )
        rot = quat_to_mat(raw[:, 1:5])
        pos = torch.cat((torch.zeros_like(raw[:, :2]), raw[:, :1]), 1)
        state = (
            pos,
            rot,
            torch.zeros_like(pos),
            (rot @ raw[:, 5:8, None]).squeeze(-1),
            raw[:, 8:29],
            raw[:, 29:50],
        )
        obs = model.mdp.obs(
            state, raw[:, 50:71], torch.zeros((model.hist, model.mdp.context_dim))
        )
        if model.feedback is not None:
            window = model.feedback(model.policy.obs_norm(obs[None]), window)
        command = model.task.command_from_reference(
            tuple(v[-1:] for v in state), window, torch.zeros((1, 0, 8))
        )
        previous_actions = model.policy(obs[None], command)[0]
        result, memory = session.run(
            None,
            dict(
                history=raw.numpy(),
                intent=intent,
                memory=memory,
                phase=np.array((tick % 5) / 5, np.float32),
                reset=np.array(reset, np.float32),
            ),
        )
        np.testing.assert_allclose(
            result, previous_actions.numpy(), rtol=3e-4, atol=3e-4
        )
        max_error = max(
            max_error, float(np.abs(result - previous_actions.numpy()).max())
        )
    print(
        f"100-frame reference runtime comparison: max action difference {max_error:.6g}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--lmm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ck = load_checkpoint(args.controller, map_location="cpu", weights_only=True)
    check_interface(ck)
    if ck.get("lmm_projector_sha256") and ck["lmm_projector_sha256"] != checksum(
        args.lmm / "projector.pt"
    ):
        parser.error("This joint controller requires its matching Projector")
    playback = LearnedPlayback(args.lmm, Robot())
    feedback = None
    if (args.lmm / FILE).is_file():
        payload = torch.load(args.lmm / FILE, map_location="cpu", weights_only=True)
        if payload["controller_sha256"] != checksum(args.controller) or payload[
            "projector_sha256"
        ] != checksum(args.lmm / "projector.pt"):
            parser.error("Reference feedback and planner/controller checksum mismatch")
        feedback = ReferenceFeedback(ck["args"]["hist"]).eval()
        feedback.load_state_dict(payload["model"])
    model = OmniPolicy(playback, ck, feedback).eval()
    raw = torch.zeros((model.hist, 71))
    raw[:, 0] = 0.58
    raw[:, 1] = 1
    raw[:, 8:29] = torch.tensor(default_joint_pos_list())
    inputs = (
        raw,
        torch.zeros(5),
        torch.zeros(model.state_size + 11),
        torch.tensor(0.0),
        torch.tensor(1.0),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp, torch.no_grad():
        path = Path(temp) / "policy.onnx"
        traced = torch.jit.trace(model, inputs, check_trace=False)
        torch.onnx.export(
            traced,
            inputs,
            str(path),
            dynamo=False,
            opset_version=18,
            input_names=["history", "intent", "memory", "phase", "reset"],
            output_names=["actions", "next_memory"],
        )
        onnx.checker.check_model(str(path))
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), opt, providers=["CPUExecutionProvider"]
        )
        verify_export(session, model, playback, raw)
        path.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
