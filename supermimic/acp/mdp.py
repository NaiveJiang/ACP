"""Analytic MDP heads of the contact pipeline, shared by the simulator and the world model.

As :mod:`supermimic.mdp`, with three changes for the contact interface:

* the policy observes no reference: the last 6 observation dims are the root attitude relative to an upright frame
  at the robot's own heading (6D of R^T yaw(R)), redundant with gravity but keeping the layout;
* the world model and the critic see the height scan of the episode's terrain (:data:`terrain.CRITIC_SCAN`);
* the reference-anchored termination can accept any reference frame within ``term_window`` of the current one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .robot import JOINT_NAMES, NUM_J, SOFT_JOINT_LIMIT_FACTOR
from .kinematics import RobotKinematics
from .motion import CONTROL_DT, MotionLib
from .terrain import CRITIC_SCAN, grid_offsets, height_scan
from ..rotations import mat_to_6d, mat_to_quat, quat_to_mat, rot_angle_sq, yaw_mat

OBS_DIM = NUM_J + NUM_J + 3 + 3 + NUM_J + 6
REF_ORI_DIMS = 6
"""The last observation dims (the attitude term), which the contact planner does not see."""
XI_DIM = 1 + NUM_J + 3  # friction, joint offsets, torso CoM offset
STATE_DIM = 3 + 4 + 3 + 3 + NUM_J + NUM_J

# Table A.1 sensor noise (uniform half-widths), plus the attitude term
OBS_NOISE = torch.cat((torch.full((NUM_J,), 0.01), torch.full((NUM_J,), 0.5), torch.full((3,), 0.2), torch.full((3,), 0.05),
                       torch.zeros(NUM_J), torch.full((6,), 0.05)))  # fmt: skip
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    w_knee_tracking: float = 0.0
    w_swing_clearance: float = 0.0
    w_self_collision: float = 0.0
    local_reference_root: bool = False
    body_reference: bool = False
    body_reference_min_height: float = 0.10
    soft_limit_factor: float = SOFT_JOINT_LIMIT_FACTOR
    term_height: float = 0.25
    term_tilt: float = 0.8
    term_window: int = 0
    """Frames either side of f (within its clip) whose reference root a state may match instead of frame f's: 0 =
    frame f only. Tolerates being late or early (stepping off a box after the reference) but still ends falls."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(H.transpose(-1, -2) @ R), (Rt @ v.unsqueeze(-1)).squeeze(-1),
                      (Rt @ w.unsqueeze(-1)).squeeze(-1), q, qd), -1)  # fmt: skip


INV_DIM = 1 + 6 + 3 + 3 + NUM_J + NUM_J


def root_frame_vectors(rotation, vectors):
    return (rotation.transpose(-1, -2).unsqueeze(-3) @ vectors.unsqueeze(-1)).squeeze(-1)


def normalize_xi(xi: torch.Tensor, delay_steps: int = 0) -> torch.Tensor:
    surface_dim = xi.shape[-1] - delay_steps * NUM_J
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1 : 1 + NUM_J] / 0.01,
                      xi[..., 1 + NUM_J : XI_DIM] / 0.05,
                      (xi[..., XI_DIM:surface_dim] - 0.75) / 0.45, xi[..., surface_dim:]), -1)


class MDP:
    def __init__(self, kin: RobotKinematics, motion: MotionLib, default_q: torch.Tensor,
                 cfg: RewardCfg = RewardCfg(), *, independent_surface_friction: bool = False,
                 delay_steps: int = 0):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        self.self_collision_penalty = None
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.swing_clearance = None
        if cfg.w_swing_clearance:
            from .footstep.sole_clearance import SwingClearanceCost

            self.swing_clearance = SwingClearanceCost(kin)
        self.knee_ids = None
        if cfg.w_knee_tracking:
            names = ("leg_l4_joint", "leg_r4_joint")
            if any(name not in JOINT_NAMES for name in names):
                raise ValueError("Knee tracking cost requires RoBan joints")
            self.knee_ids = torch.tensor([JOINT_NAMES.index(name) for name in names], device=dev)
        self.obs_noise = OBS_NOISE.to(dev)
        self.scan_offsets = grid_offsets(*CRITIC_SCAN, device=dev)
        self.scan_dim = self.scan_offsets.shape[0]
        self.surface_context_dim = XI_DIM + int(independent_surface_friction)
        self.delay_steps = delay_steps
        self.context_dim = self.surface_context_dim + delay_steps * NUM_J
        root_position_dims = 0 if cfg.body_reference else 3
        self.critic_extra = NUM_J + len(kin.tracked_idx) * 3 + root_position_dims + 6 + self.context_dim + self.scan_dim

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi) -> torch.Tensor:
        """Noise-free proprioceptive observation (attitude relative to the robot's own heading)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + NUM_J]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        att = mat_to_6d(Rt @ yaw_mat(R))
        return torch.cat((q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, att), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def scan(self, S, boxes: torch.Tensor) -> torch.Tensor:
        """Root height above the terrain ``boxes`` (B, K, 8) at the world model's and critic's scan points."""
        return height_scan(S[0], S[1], boxes, self.scan_offsets)

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, *, return_self_overlap=False):
        """SuperMimic's tracking reward (already multiplied by dt) of S on reference frame f: the simulator's
        reward, which drives the start-bin sampling and the logs (the contact policy learns from its own)."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        penalty = self.self_collision_penalty
        if penalty is None:
            bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
            overlap = None
        else:
            bp_all, bR_all, bv_all, bw_all = self.kin.forward(
                p, R, v, w, q, qd, all_bodies=True
            )
            overlap = penalty.depth(bp_all, bR_all)
            ids = self.kin.tracked_idx
            bp, bR = bp_all[..., ids, :], bR_all[..., ids, :, :]
            bv, bw = bv_all[..., ids, :], bw_all[..., ids, :]
        rp, rR = m.root_p[f], m.root_R[f]
        if c.body_reference:
            e_pos = (root_frame_vectors(rR, m.body_p[f] - rp.unsqueeze(-2))
                     - root_frame_vectors(R, bp - p.unsqueeze(-2))).square().sum(-1).mean(-1)
            e_ori = rot_angle_sq(rR.transpose(-1, -2).unsqueeze(-3) @ m.body_R[f],
                                 R.transpose(-1, -2).unsqueeze(-3) @ bR).mean(-1)
            e_lv = (root_frame_vectors(rR, m.body_v[f]) - root_frame_vectors(R, bv)).square().sum(-1).mean(-1)
            e_av = (root_frame_vectors(rR, m.body_w[f]) - root_frame_vectors(R, bw)).square().sum(-1).mean(-1)
            yaw, ref_yaw = yaw_mat(R), yaw_mat(rR)
            heading_cosine = (yaw[..., :2, 0] * ref_yaw[..., :2, 0]).sum(-1).clamp(-1., 1.)
            tilt_error = rot_angle_sq(ref_yaw.transpose(-1, -2) @ rR, yaw.transpose(-1, -2) @ R)
            root_track = 0.5 * (1. + heading_cosine) * torch.exp(-tilt_error / c.root_ori_std**2)
        else:
            # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
            local_root = c.local_reference_root
            dR = (yaw_mat(R) @ yaw_mat(rR).transpose(-1, -2) if local_root
                  else yaw_mat(R @ rR.transpose(-1, -2)))
            anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
            ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
            e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
            e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
            ref_v, ref_w = m.body_v[f], m.body_w[f]
            if local_root:
                ref_v = (dR.unsqueeze(-3) @ ref_v.unsqueeze(-1)).squeeze(-1)
                ref_w = (dR.unsqueeze(-3) @ ref_w.unsqueeze(-1)).squeeze(-1)
            e_lv = ((ref_v - bv) ** 2).sum(-1).mean(-1)
            e_av = ((ref_w - bw) ** 2).sum(-1).mean(-1)
            e_rp = ((anchor - p if local_root else rp - p) ** 2).sum(-1)
            e_ro = rot_angle_sq(dR @ rR if local_root else rR, R)
            root_track = 0.5 * torch.exp(-e_rp / c.root_pos_std**2) + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        r_track = (torch.exp(-e_pos / c.body_pos_std**2) + torch.exp(-e_ori / c.body_ori_std**2)
                   + torch.exp(-e_lv / c.body_linvel_std**2) + torch.exp(-e_av / c.body_angvel_std**2)
                   + root_track)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        if self.knee_ids is not None:
            knee_cost = torch.nn.functional.smooth_l1_loss(
                q[..., self.knee_ids], m.q[f][..., self.knee_ids], beta=0.25, reduction="none",
            ).sum(-1)
            r_track = r_track - c.w_knee_tracking * knee_cost
        reward = r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim
        if self.swing_clearance is not None:
            reward = reward - c.w_swing_clearance * self.swing_clearance(bp, bR, m.body_p[f], m.body_R[f])
        if overlap is not None:
            depth = (overlap - penalty.tolerance).clamp_min(0)
            reward = reward - c.w_self_collision * (depth / penalty.normalization).square()
        reward = reward * CONTROL_DT
        return (reward, overlap) if return_self_overlap else reward

    def best_frame(self, p: torch.Tensor, R: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """The reference frame within ``term_window`` of f (inside f's clip) whose root height and tilt the root
        (p, R) violates least; a state is terminated iff it violates every frame of the window."""
        m, W = self.motion, self.cfg.term_window
        c = m.clip_id[f]
        g = (f.unsqueeze(-1) + torch.arange(-W, W + 1, device=f.device)).clamp(m.clip_start[c].unsqueeze(-1), m.clip_end[c].unsqueeze(-1))
        e_tilt = (m.root_R[:, 2, 2][g] - R[..., 2, 2:3].detach()).abs() / self.cfg.term_tilt
        if self.cfg.body_reference:
            return g.gather(-1, e_tilt.argmin(-1, keepdim=True)).squeeze(-1)
        e_z = (m.root_p[:, 2][g] - p[..., 2:3].detach()).abs() / self.cfg.term_height
        return g.gather(-1, torch.maximum(e_z, e_tilt).argmin(-1, keepdim=True)).squeeze(-1)

    def fall_height_margin(self, p, f):
        if self.cfg.body_reference:
            # Flat ground: use a measured pelvis-height floor independently of reference translation.
            return self.cfg.body_reference_min_height - p[..., 2]
        return (self.motion.root_p[f][..., 2] - p[..., 2]).abs() - self.cfg.term_height

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        if self.cfg.term_window:
            f = self.best_frame(p, R, f)
        rR = self.motion.root_R[f]
        e_z = self.fall_height_margin(p, f)
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > 0.) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts (at the best frame of the window)."""
        p, R = S[0], S[1]
        if self.cfg.term_window:
            f = self.best_frame(p, R, f)
        rR = self.motion.root_R[f]
        e_z = self.fall_height_margin(p, f)
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid(e_z / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi_n, boxes) -> torch.Tensor:
        """Critic input: invariant state, robot-vs-reference errors, sim context and the height scan."""
        m = self.motion
        p, R, v, w, q, qd = S
        Ht = yaw_mat(R).transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        if self.cfg.body_reference:
            e_body = (root_frame_vectors(rR, m.body_p[f] - rp.unsqueeze(-2))
                      - root_frame_vectors(R, bp - p.unsqueeze(-2))).flatten(-2)
            rel = mat_to_6d(R.transpose(-1, -2) @ rR)
            return torch.cat((invariant_features(S), m.q[f] - q, e_body, rel, xi_n, self.scan(S, boxes)), -1)
        local_root = self.cfg.local_reference_root
        dR = (yaw_mat(R) @ yaw_mat(rR).transpose(-1, -2) if local_root
              else yaw_mat(R @ rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ ((anchor - p) if local_root else (rp - p)).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ (dR @ rR if local_root else rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi_n, self.scan(S, boxes)), -1)
