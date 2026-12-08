"""Retarget the local 30 Hz SEED SOMA position index to biped_s17_ver with FRaX."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.linalg import solveh_banded

FPS = 30
ROOT = Path(__file__).resolve().parents[1]
# The SEED web index stores the hierarchy in this order (tools.play_seed_mm.NAMES).
BONES = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd"] + [
    s + b
    for s in ("Left", "Right")
    for b in (
        "Shoulder",
        "Arm",
        "ForeArm",
        "Hand",
        "Leg",
        "Shin",
        "Foot",
        "ToeBase",
        "ToeEnd",
    )
]


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm < 1e-7):
        raise ValueError("Degenerate skeleton axis")
    return v / norm


def basis(left, up):
    z = unit(up)
    x = unit(np.cross(left, z))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def apply(rot, v):
    return (rot @ v[..., None])[..., 0]


def swing(frame, rest, direction):
    """Shortest swing from the robot's neutral bone direction, in its parent frame."""
    a = unit(rest)
    b = unit(apply(frame.swapaxes(-1, -2), direction))
    xyz = np.cross(a, b)
    w = 1 + b @ a
    opposite = w < 1e-8
    if opposite.any():
        xyz[opposite] = unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
        w[opposite] = 0.0
    return frame @ Rotation.from_quat(np.column_stack((xyz, w))).as_matrix()


def foot_frame(forward, pelvis):
    """Estimate heading where observable, carrying it relative to the turning pelvis."""
    forward = unit(forward)
    horizontal = np.linalg.norm(forward[:, :2], axis=1)
    pelvis_yaw = np.unwrap(np.arctan2(pelvis[:, 1, 0], pelvis[:, 0, 0]))
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    observable = horizontal >= 0.60
    if observable.any():
        relative = np.unwrap(
            (yaw[observable] - pelvis_yaw[observable] + np.pi) % (2 * np.pi) - np.pi
        )
        yaw = pelvis_yaw + np.interp(
            np.arange(len(yaw)), np.flatnonzero(observable), relative
        )
    else:
        yaw = pelvis_yaw
    lateral = np.column_stack((-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))))
    up = unit(np.cross(forward, lateral))
    return np.stack((forward, np.cross(up, forward), up), axis=-1)


def read_end_frames(path, foot_orientation, hand_orientation, count):
    from tools.seed_bvh_frames import read_frames

    if not (foot_orientation or hand_orientation):
        return None, None
    sides = ("Left", "Right")
    knuckles = [s + "Hand" + f for s in sides for f in ("Index1", "Pinky1")]
    nodes, _, positions, rotations = read_frames(path, BONES + (knuckles if hand_orientation else []), FPS)
    feet, palms = {}, []
    for side in sides:
        if foot_orientation:
            # Uniform SOMA: signed local X points from ankle to ball, and
            # local +Z points laterally left on both feet.
            forward = np.array([1.0 if side == "Left" else -1.0, 0., 0.])
            left = np.array([0., 0., 1.])
            sole = np.column_stack((forward, left, np.cross(forward, left)))
            sole = sole @ Rotation.from_euler("y", -20.3, degrees=True).as_matrix()
            feet[side] = rotations[nodes.index(side + "Foot")][:, [2, 0, 1], :] @ sole
        if hand_orientation:
            wrist = positions[nodes.index(side + "Hand")]
            index = positions[nodes.index(side + "HandIndex1")] - wrist
            pinky = positions[nodes.index(side + "HandPinky1")] - wrist
            sign = -1 if side == "Left" else 1
            palms.append(sign * unit(np.cross(index, pinky))[:, [2, 0, 1]])
    if len(rotations[nodes.index("Hips")]) != count:
        raise ValueError(f"BVH and SEED index lengths differ: {path}")
    return feet or None, np.stack(palms, axis=1) if palms else None


class Targets:
    def __init__(self, geom, cfg):
        self.geom = geom
        self.cfg = cfg
        cfg.mujoco.mj_forward(geom.model, geom.data)
        self.rest = {
            geom.model.body(i).name: geom.data.xpos[i].copy()
            for i in range(geom.model.nbody)
        }

    def __call__(self, p, clip_name="", foot_rotations=None):
        # SOMA +Z forward, +X left, +Y up -> robot +X forward, +Y left, +Z up.
        p = np.asarray(p, dtype=float)[..., [2, 0, 1]]
        # Centered offline filter at 30 Hz, before IK and support detection.
        # Filter residuals around the end-to-end line to preserve uniform travel.
        trend = np.linspace(p[0], p[-1], len(p))
        filtered = trend + gaussian_filter1d(
            p - trend, sigma=0.7, axis=0, mode="nearest", radius=2
        )
        filtered[[0, -1]] = p[[0, -1]]
        p = filtered
        b = {name: p[:, i] for i, name in enumerate(BONES)}
        hips = (b["LeftLeg"] + b["RightLeg"]) / 2
        shoulders = (b["LeftArm"] + b["RightArm"]) / 2
        up = shoulders - hips
        # SOMA hip-to-shoulder axis leans back ~3.7 degrees in the upright
        # calibration pose. Apply one rig offset, preserving motion-dependent lean.
        neutral_spine = Rotation.from_euler("y", 3.7, degrees=True).as_matrix()
        pelvis = basis(b["LeftLeg"] - b["RightLeg"], up) @ neutral_spine
        torso = basis(b["LeftArm"] - b["RightArm"], up) @ neutral_spine
        r = self.rest
        mid = (r["leg_l3_link"] + r["leg_r3_link"]) / 2
        rest_leg = sum(
            np.linalg.norm(r[a] - r[c])
            for a, c in [("leg_l3_link", "leg_l4_link"), ("leg_l4_link", "leg_l6_link")]
        )
        src_leg = np.median(
            np.linalg.norm(b["LeftLeg"] - b["LeftShin"], axis=1)
            + np.linalg.norm(b["LeftShin"] - b["LeftFoot"], axis=1)
        )
        root = hips * (rest_leg / src_leg) + apply(pelvis, r["base_link"] - mid)
        root[:, :2] -= root[0, :2].copy()
        pos = [root, root]
        rot = [torso, pelvis]
        for side, s in (("Left", "l"), ("Right", "r")):
            hip, knee, ankle = (b[side + x] for x in ("Leg", "Shin", "Foot"))
            ref = [r[f"leg_{s}{i}_link"] for i in (3, 4, 6)]
            pt = root + apply(pelvis, ref[0] - r["base_link"])
            for j, d in enumerate((knee - hip, ankle - knee)):
                pos.append(pt)
                rot.append(swing(pelvis, ref[j + 1] - ref[j], d))
                pt = pt + unit(d) * np.linalg.norm(ref[j + 1] - ref[j])
            # The proximal foot follows the heel during push-off. Its SOMA
            # ankle-to-ball axis slopes down ~20.3 degrees even on a flat foot.
            if foot_rotations is None:
                forward = unit(b[side + "ToeBase"] - ankle)
                foot = foot_frame(forward, pelvis)
                foot = foot @ Rotation.from_euler("y", -20.3, degrees=True).as_matrix()
            else:
                foot = foot_rotations[side]
            rot.append(foot)
            pos.append(pt)
        for side, s in (("Left", "l"), ("Right", "r")):
            ref = [r[f"zarm_{s}3_link"], r[f"zarm_{s}4_link"], r[s + "_handball"]]
            pt = root + apply(torso, ref[0] - r["base_link"])
            for j, (a, c) in enumerate((("Arm", "ForeArm"), ("ForeArm", "Hand"))):
                d = b[side + c] - b[side + a]
                pos.append(pt)
                rot.append(swing(torso, ref[j + 1] - ref[j], d))
                pt = pt + unit(d) * np.linalg.norm(ref[j + 1] - ref[j])
            pos.append(pt)
            rot.append(torso)
        pos = np.stack(pos, axis=1)
        rot = np.stack(rot, axis=1)
        feet = self.cfg.FOOT_ROWS
        offset = np.stack(
            [
                np.min(rot[:, j, 2] @ v.T, axis=1)
                for j, v in zip(feet, self.geom.vertices)
            ],
            axis=1,
        )
        floor = np.quantile((pos[:, feet, 2] + offset).min(axis=1), 0.25)
        pos[:, :, 2] -= floor
        center = apply(rot[:, feet], self.geom.centers)
        anchor, support = self.cfg.stance_anchors(
            pos[:, feet] + center, pos[:, feet, 2] + offset, lock=True
        )
        # Keep the stationary anchor through stance. Fade its position correction
        # into the neighbouring swing frames so releasing it cannot move the
        # ankle by the whole accumulated correction in a single frame.
        correction = np.zeros_like(center)
        correction[..., :2] = anchor[..., :2] - center[..., :2] - pos[:, feet, :2]
        correction[..., 2] = 0.002 - offset - pos[:, feet, 2]
        for side, foot in enumerate(feet):
            stance = np.flatnonzero(support[:, side])
            if not stance.size:
                continue
            index = np.arange(len(pos))
            right = np.searchsorted(stance, index)
            prev = stance[np.maximum(0, right - 1)]
            nxt = stance[np.minimum(right, len(stance) - 1)]
            width = np.where(prev == nxt, 4, np.minimum(nxt - prev, 4))
            delta = np.where(support[:, side, None], correction[:, side], 0.0)
            for endpoint, valid in ((prev, index > prev), (nxt, index < nxt)):
                u = np.minimum(abs(index - endpoint) / width, 1.0)
                weight = (1 - u) ** 2 * (1 + 2 * u)
                active = valid & ~support[:, side]
                delta[active] += (
                    weight[active, None] * correction[endpoint[active], side]
                )
            pos[:, foot] += delta
        crouch_seed = np.zeros((len(pos), 12))
        if clip_name.lower().startswith("idle_crouch"):
            self.grounded_crouch(b, pos, rot)
            torso = rot[:, 0]
            # Start on the bent-knee branch. S17 has oblique first hip axes,
            # hence the opposite left/right pitch, roll and yaw seed signs.
            for side, j in enumerate((2, 5)):
                thigh = unit(pos[:, j + 1] - pos[:, j])
                shin = unit(pos[:, j + 2] - pos[:, j + 1])
                bend = np.arccos(np.clip((thigh * shin).sum(1), -1, 1))
                sign = 1 if side else -1
                crouch_seed[:, 6 * side : 6 * side + 6] = bend[:, None] * np.array(
                    [sign * 0.75, sign * 0.3, sign * 0.3, 1, -0.38, 0]
                )

        return dict(
            crouch_seed=crouch_seed,
            frame_pos=pos,
            frame_rmat=rot,
            root_quat=Rotation.from_matrix(torso).as_quat(scalar_first=True),
        )

    def grounded_crouch(self, b, pos, rot):
        # Adapt a deep, stationary human squat to the S17 ankle/hip workspace.
        # A moving or raised foot retains its original swing target.
        confidence = crouch_support(b)
        weight = np.minimum(*confidence)
        old = pos.copy()

        def flatten(r, w):
            flat = Rotation.from_euler(
                "z", np.arctan2(r[:, 1, 0], r[:, 0, 0])[:, None]
            ).as_matrix()
            delta = Rotation.from_matrix(flat.swapaxes(1, 2) @ r).as_rotvec()
            return flat @ Rotation.from_rotvec((1 - w[:, None]) * delta).as_matrix()

        for j in (0, 1):
            rot[:, j] = flatten(rot[:, j], 0.7 * weight)
        ankles = pos[:, [4, 7]].mean(axis=1)
        root = pos[:, 0].copy()
        root[:, :2] += 0.72 * weight[:, None] * (ankles[:, :2] - root[:, :2])
        root[:, 2] += weight * np.maximum(0, 0.56 - root[:, 2])
        pos[:, :2] = root[:, None]
        pos[:, 8:] += (root - old[:, 0])[:, None]
        for side, j, c, vertices in zip("lr", (2, 5), confidence, self.geom.vertices):
            r = self.rest
            foot = j + 2
            rot[:, foot] = flatten(rot[:, foot], c)
            ground = -np.min(rot[:, foot, 2] @ vertices.T, axis=1) + 0.001
            pos[:, foot, 2] += c * (ground - pos[:, foot, 2])
            refs = [r[f"leg_{side}{k}_link"] for k in (3, 4, 6)]
            hip = root + apply(rot[:, 1], refs[0] - r["base_link"])
            axis = unit(pos[:, foot] - hip)
            reach = np.linalg.norm(pos[:, foot] - hip, axis=1)
            l1, l2 = np.linalg.norm(np.diff(refs, axis=0), axis=1)
            along = np.clip((l1 * l1 - l2 * l2 + reach**2) / (2 * reach), -l1, l1)
            pole = rot[:, 1, :, 0]
            perp = unit(pole - axis * (pole * axis).sum(axis=1, keepdims=True))
            knee = (
                hip
                + along[:, None] * axis
                + np.sqrt(np.maximum(l1 * l1 - along**2, 0))[:, None] * perp
            )
            pos[:, j] = hip
            pos[:, j + 1] += weight[:, None] * (knee - pos[:, j + 1])
            for k in (0, 1):
                rot[:, j + k] = swing(
                    rot[:, 1], refs[k + 1] - refs[k], pos[:, j + k + 1] - pos[:, j + k]
                )


def crouch_support(b):
    confidence = []
    floor = min(np.quantile(b[s + "ToeBase"][:, 2], 0.1) for s in ("Left", "Right"))
    for side in ("Left", "Right"):
        toe = b[side + "ToeBase"]
        speed = np.linalg.norm(np.gradient(toe, 1 / FPS, axis=0), axis=1)
        c = np.clip((0.25 - speed) / 0.15, 0, 1) * np.clip(
            (0.07 - (toe[:, 2] - floor)) / 0.04, 0, 1
        )
        confidence.append(gaussian_filter1d(c, 1, mode="nearest"))
    return confidence


def seed_solver(cfg, robot, geom):
    from frax.ik import JointTask

    base = cfg.make_solver(robot, geom)
    solver = base.solver
    # The existing S17 tasks give knees rotation targets only. Also constrain
    # their locations, so a rotated hip cannot compensate just at the ankle.
    landmarks = np.array([0, 3, 6, 4, 7])  # torso, knees, ankles in FRAMES
    position = cfg.FrameTask(
        robot,
        solver.tasks[0].joints[landmarks],
        pos_key="seed_landmarks",
        rot_key=None,
        gain_pos=30.0,
        weight_pos=[170.0, 190.0, 190.0, 145.0, 145.0],
    )
    # Use weak neutral roll/yaw preferences to resolve redundant IK solutions.
    q_to_v = {q: v for v, q in robot.velocity_to_configuration_index.items()}
    joints = [
        q_to_v[7 + cfg.JOINT_NAMES.index(f"leg_{side}{axis}_joint")]
        for side in "lr"
        for axis in (3, 2)
    ]
    posture = JointTask(
        robot, joints, ref_key="hip_neutral", gain=30.0, weight=[12.0, 8.0, 12.0, 8.0]
    )
    ik = cfg.DiffIKSolver(
        robot,
        [*solver.tasks, position, posture],
        solver.constraints,
        regularization=solver.regularization,
    )

    def reference(frame):
        return {
            **base.preprocess(frame),
            "seed_landmarks": frame["frame_pos"][landmarks],
            "hip_neutral": cfg.jnp.zeros(len(joints)),
        }

    def initialize(frame):
        q = base.initial_q(frame)
        return q.at[8:20].add(frame["crouch_seed"])

    return cfg.Retargeter(
        ik, reference, initialize, converge_max_iters=base.converge_max_iters
    )


def smooth_solution(q, geom):
    """Suppress alternating IK residuals while retaining slow curvature and stance."""
    if len(q) < 5:
        return q
    original = q
    q = q.copy()
    # Quaternion signs are arbitrary. Align consecutive frames before filtering.
    quat = q[:, 3:7]
    flips = np.sum(quat[1:] * quat[:-1], axis=1) < 0
    quat[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    bounds = geom.model.jnt_range[geom.joint_ids]
    for _ in range(2):
        # Fourth differences vanish for constant speed and constant acceleration.
        q[2:-2] -= np.diff(q, n=4, axis=0) / 16
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        q[:, 7:] = np.clip(q[:, 7:], bounds[:, 0], bounds[:, 1])
    feet, height = geom.measure(original)
    filtered_feet, filtered_height = geom.measure(q)
    speed = np.linalg.norm(np.gradient(feet, 1 / FPS, axis=0), axis=-1)
    # Continuous weights avoid inserting a step when the estimated support changes.
    weight = np.clip(1 - np.maximum(height, 0) / 0.04, 0, 1) * np.clip(
        1 - speed / 0.35, 0, 1
    )
    shift = ((feet - filtered_feet) * weight[..., None]).sum(axis=1) / np.maximum(
        1, weight.sum(axis=1, keepdims=True)
    )
    # Optimize a small horizontal root correction over the whole clip. During
    # likely support it cancels sole-centre velocity. Magnitude and curvature
    # costs keep the correction local and keep it smooth across toe-off.
    sole_xy = filtered_feet[:, :, :2] + shift[:, None, :2]
    speed_xy = np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=-1) * FPS
    near_floor = np.maximum(height[1:], height[:-1])
    support = np.clip((0.04 - near_floor) / 0.02, 0, 1) * np.clip(
        (0.45 - speed_xy) / 0.15, 0, 1
    )
    w = support.sum(axis=1)
    displacement = (support[..., None] * np.diff(sole_xy, axis=0)).sum(axis=1)
    # Normal equations for weighted first differences, position regularization
    # and second differences. Only the main and first two off-diagonals are nonzero.
    bands = np.zeros((3, len(q)))
    bands[0] = 0.08
    bands[0, :-1] += w
    bands[0, 1:] += w
    bands[1, :-1] = -w
    curvature = 2.0
    bands[0, :-2] += curvature
    bands[0, 1:-1] += 4 * curvature
    bands[0, 2:] += curvature
    bands[1, :-2] -= 2 * curvature
    bands[1, 1:-1] -= 2 * curvature
    bands[2, :-2] = curvature
    rhs = np.zeros((len(q), 2))
    rhs[:-1] += displacement
    rhs[1:] -= displacement
    shift[:, :2] += solveh_banded(bands, rhs, lower=True)
    # Anticipate isolated floor violations over +/- two frames. The envelope
    # covers the required clearance without a one-frame upward correction.
    lift = np.maximum(0, -filtered_height.min(axis=1) - shift[:, 2])
    envelope = lift.copy()
    for delay, fraction in ((1, 0.75), (2, 0.25)):
        envelope[delay:] = np.maximum(envelope[delay:], fraction * lift[:-delay])
        envelope[:-delay] = np.maximum(envelope[:-delay], fraction * lift[delay:])
    shift[:, 2] += envelope
    q[:, :3] += shift
    return q


class FullBodyFloor:
    """Check the displayed and collision meshes against the playback ground plane."""

    def __init__(self, geom):
        import mujoco

        self.geom = geom
        m = geom.model
        selected = (m.geom_group == 1) | (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self.ids = np.flatnonzero(selected & (m.geom_bodyid != 0) &
                                  (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
        self.vertices = []
        for g in self.ids:
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            self.vertices.append(m.mesh_vert[start:start + m.mesh_vertnum[mesh]])
        self.boxes = m.geom_aabb[self.ids]

    def correct(self, q):
        import mujoco

        m, d = self.geom.model, self.geom.data
        lift = np.zeros(len(q))
        for i, pose in enumerate(q):
            d.qpos[self.geom.addresses] = pose
            mujoco.mj_kinematics(m, d)
            z = d.geom_xpos[self.ids, 2]
            axes = d.geom_xmat[self.ids, 6:9]
            lower = z + (self.boxes[:, :3] * axes - self.boxes[:, 3:] * abs(axes)).sum(axis=1)
            for j in np.flatnonzero(lower < 0):
                lowest = z[j] + np.min(self.vertices[j] @ axes[j])
                lift[i] = max(lift[i], -lowest)
        if lift.max() > 1e-6:
            # Round transitions into and out of contact without averaging a
            # penetrating frame back below the ground.
            q[:, 2] += np.maximum(lift, gaussian_filter1d(lift, 1., mode="nearest"))


def finish_crouch_support(q, geom, source):
    """Refine ground contact on measured stationary feet after joint-space filtering."""
    body = {name: source[:, j, [2, 0, 1]] for j, name in enumerate(BONES)}
    return fit_support_planes(q, geom, np.stack(crouch_support(body), axis=1))


def settle_roll_recovery(q, geom, source):
    """Lower the heel of a planted S17 foot during upright recovery from a roll."""
    b = {name: source[:, j, [2, 0, 1]] for j, name in enumerate(BONES)}
    spine = unit(b["LeftArm"] + b["RightArm"] - b["LeftLeg"] - b["RightLeg"])
    inverted = np.flatnonzero(spine[:, 2] < 0.)
    if not len(inverted):
        return
    start = inverted[-1] + 1
    upright = np.clip((spine[:, 2] - .65) / .25, 0, 1)
    upright[:start] = 0.
    weights = []
    for side in ("Left", "Right"):
        toe = b[side + "ToeBase"]
        speed = np.linalg.norm(np.gradient(toe, axis=0), axis=1) * FPS
        floor = np.quantile(toe[start:, 2], .1) if start < len(q) else 0.
        still = np.clip((.45 - speed) / .25, 0, 1)
        low = np.clip((floor + .05 - toe[:, 2]) / .025, 0, 1)
        weights.append(gaussian_filter1d(still * low * upright, 1.2, mode="nearest"))
    blend = np.stack(weights, axis=1)
    if blend.max() < .5:
        return
    original = q.copy()
    fit_support_planes(q, geom, (blend > .01).astype(float))
    for j in range(2):
        leg = slice(8 + j * 6, 14 + j * 6)
        q[:, leg] = original[:, leg] + blend[:, j, None] * (q[:, leg] - original[:, leg])
    q[:, 2] = original[:, 2] + blend.max(axis=1) * (q[:, 2] - original[:, 2])


def fit_support_planes(q, geom, weights):
    import mujoco

    m, d = geom.model, geom.data
    jpos, jrot = np.empty((3, m.nv)), np.empty((3, m.nv))
    cols = np.r_[2, 8:20]
    dofs = np.r_[
        m.jnt_dofadr[np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]] + 2,
        m.jnt_dofadr[geom.joint_ids[1:13]],
    ]
    bounds = m.jnt_range[geom.joint_ids[1:13]]
    for pose, w in zip(q, weights):
        if max(w) < 0.01:
            continue
        for iteration in range(8):
            d.qpos[geom.addresses] = pose
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            if iteration == 0:
                target_xy = d.xpos[geom.foot_ids, :2].copy()
            rows = []
            errors = []
            for j, foot in enumerate(geom.foot_ids):
                mujoco.mj_jacBody(m, d, jpos, jrot, foot)
                normal = d.xmat[foot].reshape(3, 3)[:, 2]
                pos_error = np.r_[
                    target_xy[j] - d.xpos[foot, :2],
                    0.001 - geom.vertices[j][:, 2].min() - d.xpos[foot, 2],
                ]
                gain = np.array([0.8, 0.8, 1]) * w[j]
                rows.extend(gain[:, None] * jpos[:, dofs])
                errors.extend(gain * pos_error)
                tilt = np.cross(normal, [0, 0, 1])[:2]
                rows.extend(0.15 * w[j] * jrot[:2, dofs])
                errors.extend(0.15 * w[j] * tilt)
            J = np.array(rows)
            if np.max(np.abs(errors)) < 0.0002:
                break
            update = np.linalg.solve(J.T @ J + 0.0005 * np.eye(len(cols)), J.T @ errors)
            pose[cols] += np.clip(update, -0.09, 0.09)
            pose[8:20] = np.clip(pose[8:20], *bounds.T)
    _, h = geom.measure(q)
    lowest = h.min(axis=1)
    q[:, 2] += np.maximum(-lowest, weights.max(axis=1) * (0.001 - lowest))
    return q


def fit_moving_crouch_feet(q, geom, source):
    """Fit sole tilt and clearance together with inter-leg clearance after separation."""
    import mujoco

    m, d = geom.model, geom.data
    src = gaussian_filter1d(source[..., [2, 0, 1]], 0.8, axis=0, mode="nearest")
    b = {name: src[:, j] for j, name in enumerate(BONES)}
    stance = np.stack(crouch_support(b), axis=1)
    scale = np.median([
        (np.linalg.norm(m.body_pos[m.body(f"leg_{side}4_link").id])
         + np.linalg.norm(m.body_pos[m.body(f"leg_{side}5_link").id]))
        / np.median(np.linalg.norm(b[prefix+"Leg"] - b[prefix+"Shin"], axis=1)
                    + np.linalg.norm(b[prefix+"Shin"] - b[prefix+"Foot"], axis=1))
        for side, prefix in (("l", "Left"), ("r", "Right"))
    ])
    tilt, clearance = [], []
    meshes = []
    for j, (side, prefix) in enumerate((("l", "Left"), ("r", "Right"))):
        toe = b[prefix + "ToeBase"]
        direction = unit(toe - b[prefix + "Foot"])
        tilt.append((np.arcsin(direction[:, 2].clip(-1, 1)) + np.deg2rad(20.3)) * (1 - stance[:, j]))
        clearance.append(.001 + (1 - stance[:, j]) * scale * np.maximum(
            0., toe[:, 2] - np.quantile(toe[:, 2], .1)))
        bodies = [m.body(f"leg_{side}{axis}_link").id for axis in (4, 5, 6)]
        meshes.append(np.flatnonzero(np.isin(m.geom_bodyid, bodies) & (m.geom_group == 1)))
    ids = geom.joint_ids[1:13]
    cols = np.r_[2, 8:20]
    dofs = np.r_[m.jnt_dofadr[np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]] + 2,
                 m.jnt_dofadr[ids]]
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    line = np.empty(6)
    # With deeply flexed knees the ankle targets can lie almost on top of
    # one another. Make space in the horizontal plane before lowering the soles.
    ankle_xy = []
    lateral = []
    for pose in q:
        d.qpos[geom.addresses] = pose
        mujoco.mj_kinematics(m, d)
        ankle_xy.append(d.xpos[geom.foot_ids, :2].copy())
        lateral.append(unit(d.xmat[m.body("base_link").id].reshape(3, 3)[:2, 1]))
    ankle_xy, lateral = np.array(ankle_xy), np.array(lateral)
    width = np.sum((ankle_xy[:, 0] - ankle_xy[:, 1]) * lateral, axis=1)
    forward_gap = abs(np.sum((ankle_xy[:, 0] - ankle_xy[:, 1]) * lateral[:, ::-1] * [1, -1], axis=1))
    extra = np.maximum(0., .11 - width) * np.clip((.20 - forward_gap)/.08, 0., 1.)
    extra = gaussian_filter1d(extra, 2., mode="nearest")
    ankle_xy += np.array([1, -1])[None, :, None] * (extra[:, None] * lateral)[:, None, :] / 2
    prev = np.zeros(len(cols))
    for i, pose in enumerate(q):
        initial = pose[cols].copy()
        for it in range(20):
            d.qpos[geom.addresses] = pose
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            if it == 0:
                xy = ankle_xy[i]
                yaw = np.arctan2(d.xmat[geom.foot_ids, 3], d.xmat[geom.foot_ids, 0])
                goal = Rotation.from_euler("ZY", np.column_stack((yaw, [-a[i] for a in tilt]))).as_matrix()
            rows, errors = [], []
            for j, foot in enumerate(geom.foot_ids):
                mujoco.mj_jacBody(m, d, jp, jr, foot)
                z = clearance[j][i] - np.min(geom.vertices[j] @ goal[j, 2])
                rows.extend(jp[:, dofs])
                errors.extend(np.r_[xy[j], z] - d.xpos[foot])
                rows.extend(.16 * jr[:, dofs])
                errors.extend(.16 * Rotation.from_matrix(goal[j] @ d.xmat[foot].reshape(3, 3).T).as_rotvec())
            for a in meshes[0]:
                for c in meshes[1]:
                    gap = mujoco.mj_geomDistance(m, d, a, c, .01, line)
                    if gap >= .005 or abs(gap) < 1e-10:
                        continue
                    normal = (line[:3] - line[3:]) / gap
                    mujoco.mj_jac(m, d, jp, None, line[:3], m.geom_bodyid[a])
                    grad = normal @ jp[:, dofs]
                    mujoco.mj_jac(m, d, jp, None, line[3:], m.geom_bodyid[c])
                    rows.append(5 * (grad - normal @ jp[:, dofs]))
                    errors.append(5 * (.006 - gap))
            J = np.array(rows)
            delta = pose[cols] - initial
            step = np.linalg.solve(J.T @ J + .0015 * np.eye(len(cols)),
                                   J.T @ errors + .0008 * (prev - delta) - .00015 * delta)
            pose[cols] += np.clip(step, -.08, .08)
            pose[8:20] = np.clip(pose[8:20], *m.jnt_range[ids].T)
            if abs(step).max() < .0002:
                break
        prev = pose[cols] - initial
    # Suppress frame-wise IK transients as support transfers between feet.
    # Filter root height with the leg angles to retain their coordinated motion.
    q[:, cols] = gaussian_filter1d(q[:, cols], 1.6, axis=0, mode="nearest")
    _, h = geom.measure(q)
    q[:, 2] += np.maximum(0., -h.min(axis=1))


def fit_back_arms(q, geom, source):
    """Fit the two wrists in a common torso frame for SEED hands-on-back clips."""
    import mujoco

    m, d = geom.model, geom.data
    src = gaussian_filter1d(source[..., [2, 0, 1]], 1, axis=0, mode="nearest")
    b = {name: src[:, i] for i, name in enumerate(BONES)}
    hips = (b["LeftLeg"] + b["RightLeg"]) / 2
    shoulders = (b["LeftArm"] + b["RightArm"]) / 2
    local = basis(b["LeftArm"] - b["RightArm"], shoulders - hips).transpose(0, 2, 1)
    torso = m.body("base_link").id
    jac = np.empty((3, m.nv))
    for side, prefix, sign in (("l", "Left", 1), ("r", "Right", -1)):
        ids = [m.joint(f"zarm_{side}{i}_joint").id for i in range(1, 5)]
        cols = [np.flatnonzero(geom.addresses == m.jnt_qposadr[j]).item() for j in ids]
        hand, elbow, shoulder = (m.body(n).id for n in
            (f"{side}_handball", f"zarm_{side}4_link", f"zarm_{side}3_link"))
        # Map wrist position relative to the spine. Independent scaling of the
        # short S17 forearms leaves the wrists on opposite sides of the hips.
        wrist = apply(local, b[prefix + "Hand"] - hips)
        wrist *= (geom.model.body_pos[m.body(f"zarm_{side}1_link").id, 2] / np.median(np.linalg.norm(shoulders - hips, axis=1)))
        # Keep the handballs behind the pelvis and above the hip housings.
        wrist[:, 0] = np.minimum(wrist[:, 0], -0.145)
        wrist[:, 2] += 0.055
        wrist[:, 1] = sign * np.maximum(sign * wrist[:, 1], 0.037)
        upper = apply(local, unit(b[prefix + "ForeArm"] - b[prefix + "Arm"]))
        # Start on the flexed-elbow branch, with flexion pointing medially.
        # A straight initial elbow can instead converge to its extension limit.
        prev = q[0, cols].copy()
        prev[2:] = [-sign * np.deg2rad(75), -np.deg2rad(70)]
        for i, pose in enumerate(q):
            d.qpos[geom.addresses] = pose
            angles = prev.copy()
            for _ in range(30 if i == 0 else 6):
                d.qpos[m.jnt_qposadr[ids]] = angles
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                rot = d.xmat[torso].reshape(3, 3)
                hand_goal = d.xpos[torso] + rot @ wrist[i]
                elbow_goal = d.xpos[shoulder] + rot @ upper[i] * np.linalg.norm(m.body_pos[elbow])
                errors = []
                rows = []
                for body, target, weight in ((hand, hand_goal, 1.), (elbow, elbow_goal, 0.22)):
                    mujoco.mj_jac(m, d, jac, None, d.xpos[body], body)
                    rows.append(weight * jac[:, m.jnt_dofadr[ids]])
                    errors.extend(weight * (target - d.xpos[body]))
                J = np.vstack(rows)
                step = np.linalg.solve(J.T @ J + 0.0004 * np.eye(4), J.T @ errors)
                angles = np.clip(angles + np.clip(step, -.18, .18), *m.jnt_range[ids].T)
                if abs(step).max() < 0.0001:
                    break
            pose[cols] = angles
            prev = angles


def separate_lower_legs(q, geom):
    """Ease the higher foot outward during close passes of the shins and feet."""
    import mujoco

    m, d = geom.model, geom.data
    joints = [m.joint(f"leg_{side}2_joint").id for side in "lr"]
    cols = [np.flatnonzero(geom.addresses == m.jnt_qposadr[j]).item() for j in joints]
    reference = q[:, cols].copy()
    meshes = []
    for side in "lr":
        bodies = [m.body(f"leg_{side}{i}_link").id for i in (4, 5, 6)]
        meshes.append(np.flatnonzero((m.geom_group == 1) & np.isin(m.geom_bodyid, bodies)))
    heights = geom.measure(q)[1]
    left_share = np.clip(.5 + (heights[:, 0] - heights[:, 1]) / .04, 0., 1.)
    directions = np.column_stack((left_share, left_share - 1.))
    bounds = m.jnt_range[joints]

    def adjust(i, angle):
        angles = np.clip(reference[i] + angle * directions[i], *bounds.T)
        d.qpos[geom.addresses] = q[i]
        d.qpos[m.jnt_qposadr[joints]] = angles
        mujoco.mj_kinematics(m, d)
        gap = min(mujoco.mj_geomDistance(m, d, a, b, .01, None)
                  for a in meshes[0] for b in meshes[1])
        return angles, gap

    close_pass = False
    offsets = np.zeros(len(q))
    for i in range(len(q)):
        _, best = adjust(i, 0.)
        if best >= .004:
            continue
        close_pass = True
        for degrees in range(1, 16):
            angle = np.deg2rad(degrees)
            _, gap = adjust(i, angle)
            if gap > best:
                offsets[i], best = angle, gap
            if best >= .006:
                break
    if close_pass:
        # Smooth the two joint corrections together, including the transfer
        # between feet. A per-frame fallback to a smaller angle can make a
        # planted foot jump when the closest pair of meshes changes.
        spread = maximum_filter1d(offsets, 5)[:, None] * directions
        delta = gaussian_filter1d(spread, 3., axis=0, mode="nearest")
        q[:, cols] = np.clip(reference + delta, *bounds.T)
        resolve_crossed_legs(q, geom, meshes)
        floor = geom.measure(q)[1].min(axis=1)
        q[:, 2] += np.maximum(0., -floor)


def resolve_crossed_legs(q, geom, meshes):
    """Resolve residual crossed-leg overlap along the actual mesh separation normal."""
    import mujoco

    m, d = geom.model, geom.data
    ids = [m.joint(f"leg_{side}{axis}_joint").id for side in "lr" for axis in range(1, 7)]
    cols = [np.flatnonzero(geom.addresses == m.jnt_qposadr[j]).item() for j in ids]
    reference = q[:, cols].copy()
    dofs = m.jnt_dofadr[ids]
    line = np.empty(6)
    jac = np.empty((3, m.nv))
    foot, height = geom.measure(q)
    speed = np.linalg.norm(np.gradient(foot, axis=0), axis=2) * FPS
    support = np.clip((.035 - height) / .03, 0., 1.) * np.clip(1 - speed / .5, 0., 1.)
    # Prefer the more firmly planted foot even when both are near the floor.
    mobility = np.repeat(np.exp(-10 * (support - support.min(axis=1, keepdims=True))), 6, axis=1)

    def project(i, delta):
        pose = reference[i] + delta
        best = pose.copy()
        best_gap = -np.inf
        d.qpos[geom.addresses] = q[i]
        for _ in range(18):
            d.qpos[m.jnt_qposadr[ids]] = pose
            mujoco.mj_kinematics(m, d)
            gap = .01
            for a in meshes[0]:
                for b in meshes[1]:
                    dist = mujoco.mj_geomDistance(m, d, a, b, .01, line)
                    if dist < gap:
                        gap, first, second, points = dist, a, b, line.copy()
            if gap > best_gap:
                best_gap, best = gap, pose.copy()
            if gap >= .003 or abs(gap) < 1e-10:
                break
            normal = (points[:3] - points[3:]) / gap
            mujoco.mj_comPos(m, d)
            mujoco.mj_jac(m, d, jac, None, points[:3], m.geom_bodyid[first])
            grad = normal @ jac[:, dofs]
            mujoco.mj_jac(m, d, jac, None, points[3:], m.geom_bodyid[second])
            grad -= normal @ jac[:, dofs]
            weighted = grad * mobility[i]
            step = weighted * ((.005 - gap) / (grad @ weighted + .00001))
            pose = np.clip(pose + np.clip(step, -.09, .09), *m.jnt_range[ids].T)
        return best - reference[i]

    correction = np.zeros_like(reference)
    for i in range(len(q)):
        correction[i] = project(i, correction[i])
    if not np.any(correction):
        return
    # Spread each adjustment into the approach and release, then recheck the
    # interpolated joint poses against the meshes before committing them.
    for sigma in (2., 1.):
        smooth = gaussian_filter1d(correction, sigma, axis=0, mode="nearest")
        for i in np.flatnonzero(np.any(smooth != 0, axis=1)):
            correction[i] = project(i, smooth[i])
    q[:, cols] = reference + correction


def fit_arm_directions(q, geom, source, palm_axes=None):
    """Track the upper-arm and forearm directions independently in the torso frame."""
    import mujoco

    m, d = geom.model, geom.data
    source = gaussian_filter1d(source[..., [2, 0, 1]], 1, axis=0, mode="nearest")
    b = {name: source[:, i] for i, name in enumerate(BONES)}
    spine = (b["LeftArm"] + b["RightArm"] - b["LeftLeg"] - b["RightLeg"]) / 2
    local = basis(b["LeftArm"] - b["RightArm"], spine).transpose(0, 2, 1)
    torso = m.body("base_link").id
    jac = np.empty((3, m.nv))
    for side, prefix in (("l", "Left"), ("r", "Right")):
        ids = [m.joint(f"zarm_{side}{k}_joint").id for k in range(1, 5)]
        cols = [np.flatnonzero(geom.addresses == m.jnt_qposadr[j]).item() for j in ids]
        upper = apply(local, unit(b[prefix+"ForeArm"] - b[prefix+"Arm"]))
        lower = apply(local, unit(b[prefix+"Hand"] - b[prefix+"ForeArm"]))
        bodies = [m.body(name).id for name in
                  (f"zarm_{side}3_link", f"zarm_{side}4_link", f"{side}_handball")]
        lengths = np.linalg.norm(m.body_pos[bodies[1:]], axis=1)
        if palm_axes is not None:
            palm = apply(local, palm_axes[:, 0 if side == "l" else 1])
            # Match twist about the forearm only. Wrist flexion has no S17 DOF.
            palm -= lower * (lower * palm).sum(axis=1, keepdims=True)
            confidence = np.linalg.norm(palm, axis=1)
            palm /= np.maximum(confidence[:, None], 1e-8)
            angular_jac = np.empty_like(jac)
        bounds = m.jnt_range[ids]
        # Axial twist becomes poorly observable as the elbow straightens.
        # Keep the anatomical branch feasible before a new bend defines it.
        rest = np.zeros(4)

        def arm_task(i, angles):
            d.qpos[m.jnt_qposadr[ids]] = angles
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rotation = d.xmat[torso].reshape(3, 3)
            directions = np.diff(d.xpos[bodies], axis=0) / lengths[:, None]
            error = (np.stack((upper[i], lower[i])) @ rotation.T - directions).ravel()
            rows = []
            for body in bodies:
                mujoco.mj_jac(m, d, jac, None, d.xpos[body], body)
                rows.append(jac[:, m.jnt_dofadr[ids]])
            J = (np.diff(rows, axis=0) / lengths[:, None, None]).reshape(6, 4)
            return J, error, rotation, directions

        def palm_twist(i, rotation, directions):
            axis = directions[1]
            # Virtual palm normal: palms face medially in the S17 neutral pose.
            normal = d.xmat[bodies[2]].reshape(3, 3)[:, 1] * (-1 if side == "l" else 1)
            goal = rotation @ palm[i]
            twist = np.arctan2(axis @ np.cross(normal, goal), normal @ goal)
            mujoco.mj_jacBody(m, d, None, angular_jac, bodies[2])
            return axis @ angular_jac[:, m.jnt_dofadr[ids]], np.clip(twist, -.7, .7)

        def fit_order(order, independent=False):
            prev = rest.copy()
            prev[-1] = -np.arccos(np.clip(upper[order[0]] @ lower[order[0]], -1., 1.))
            trajectory = np.empty((len(q), 4))
            cost = 0.0
            for t, i in enumerate(order):
                pose = q[i]
                if independent:
                    prev = rest.copy()
                    prev[-1] = -np.arccos(np.clip(upper[i] @ lower[i], -1., 1.))
                angles = prev.copy()
                d.qpos[geom.addresses] = pose
                for _ in range(35 if t == 0 or independent else 8):
                    J, error, rotation, directions = arm_task(i, angles)
                    if palm_axes is not None:
                        row, twist = palm_twist(i, rotation, directions)
                        weight = .18 * confidence[i]
                        J = np.vstack((J, weight * row))
                        error = np.r_[error, weight * twist]
                    flex = np.linalg.norm(np.cross(upper[i], lower[i]))
                    axial = .004 + .06 * (1. - flex) ** 4
                    posture = np.array([.003, .001, axial, .001])
                    system = J.T @ J + np.diag(.02 + posture)
                    rhs = J.T @ error + .018 * (prev - angles) + posture * (rest - angles)
                    step = np.linalg.solve(system, rhs)
                    updated = np.clip(angles + np.clip(step, -.22, .22), *bounds.T)
                    if t and not independent:
                        updated = np.clip(updated, prev - .24, prev + .24)
                    change = np.max(abs(updated - angles))
                    angles = updated
                    if change < 1e-4:
                        break
                trajectory[i] = angles
                d.qpos[m.jnt_qposadr[ids]] = angles
                mujoco.mj_kinematics(m, d)
                fitted = np.diff(d.xpos[bodies], axis=0) / lengths[:, None]
                cost += np.sum((fitted - np.stack((upper[i], lower[i])) @ rotation.T) ** 2)
                cost += .003 * np.sum((angles - prev) ** 2)
                prev = angles
            return trajectory, cost

        angles, cost = fit_order(range(len(q)))
        near_limit = np.minimum(angles - bounds[:, 0], bounds[:, 1] - angles) < np.deg2rad(2)
        # A constrained forward solve may stay on an infeasible shoulder
        # branch after a turn. Try the other temporal boundary and compare
        # complete trajectories so there is no discontinuity at a splice.
        if np.any(near_limit.sum(axis=0) >= 5):
            backward, backward_cost = fit_order(range(len(q) - 1, -1, -1))
            if backward_cost < cost:
                angles, cost = backward, backward_cost
            if cost / len(q) > .025:
                alternate, _ = fit_order(range(len(q)), independent=True)
                # Independent seeds recover the ordinary shoulder branch on
                # both sides of an overhead reach. Ease any branch transition.
                alternate = gaussian_filter1d(alternate, 1., axis=0, mode="nearest")
                for order in (range(1, len(q)), range(len(q) - 2, -1, -1)):
                    for i in order:
                        neighbor = alternate[i - order.step]
                        alternate[i] = np.clip(alternate[i], neighbor - .24, neighbor + .24)
                score = 0.
                for i, a in enumerate(alternate):
                    d.qpos[geom.addresses] = q[i]
                    d.qpos[m.jnt_qposadr[ids]] = a
                    mujoco.mj_kinematics(m, d)
                    rot = d.xmat[torso].reshape(3, 3)
                    fitted = np.diff(d.xpos[bodies], axis=0) / lengths[:, None]
                    score += np.sum((fitted - np.stack((upper[i], lower[i])) @ rot.T) ** 2)
                score += .003 * np.sum(np.diff(alternate, axis=0) ** 2)
                if score < cost:
                    angles = alternate
        # Near a shoulder-axis alignment, refine the entire risky interval
        # with fixed neighboring poses. Alternating sweeps propagate the
        # incoming and outgoing motion without splicing two IK solutions.
        alignment = np.abs(np.sin(angles[:, 1]))
        margin = np.minimum(angles - bounds[:, 0], bounds[:, 1] - angles)
        risk = (alignment > .90) | (margin[:, [0, 2]].min(axis=1) < np.deg2rad(8))
        active = np.flatnonzero(maximum_filter1d(risk, size=17))
        for sweep in range(8 if len(active) else 0):
            for i in active[::1 if sweep % 2 == 0 else -1]:
                a = angles[i]
                d.qpos[geom.addresses] = q[i]
                J, residual, rot, fitted = arm_task(i, a)
                _, sigmas, vectors = np.linalg.svd(J, full_matrices=False)
                damping = np.maximum(.12 ** 2 - sigmas ** 2, 0.)
                system = J.T @ J + vectors.T @ (damping[:, None] * vectors)
                rhs = J.T @ residual
                if palm_axes is not None:
                    row, twist = palm_twist(i, rot, fitted)
                    w = (.09 * confidence[i]) ** 2
                    system += w * np.outer(row, row)
                    rhs += w * row * twist
                neutral = np.clip(a, bounds[:, 0] + .12, bounds[:, 1] - .12)
                rhs += .04 * (neutral - a)
                lo, hi = bounds.T.copy()
                for j in (i - 1, i + 1):
                    if 0 <= j < len(angles):
                        rhs += .12 * (angles[j] - a)
                        system += .12 * np.eye(4)
                        lo = np.maximum(lo, angles[j] - .24)
                        hi = np.minimum(hi, angles[j] + .24)
                delta = np.linalg.solve(system + .045 * np.eye(4), rhs)
                angles[i] = np.clip(a + np.clip(delta, -.12, .12), lo, hi)
        q[:, cols] = angles


def separate_hands(q, geom):
    """Open the shoulders and ease elbow flexion where the two distal arms meet."""
    import mujoco

    m, d = geom.model, geom.data
    arms = []
    cols = []
    for side in "lr":
        bodies = [m.body(name).id for name in (f"zarm_{side}4_link", f"{side}_handball")]
        arms.append(np.flatnonzero(np.isin(m.geom_bodyid, bodies) & (m.geom_contype != 0)))
        for axis in (2, 4):
            addr = m.joint(f"zarm_{side}{axis}_joint").qposadr.item()
            cols.append(np.flatnonzero(geom.addresses == addr).item())
    bounds = m.jnt_range[geom.joint_ids[np.asarray(cols) - 7]]
    direction = np.array([1., 0.65, -1., 0.65])
    reference = q[:, cols].copy()

    def adjust(i, amount):
        angles = np.clip(reference[i] + amount * direction, *bounds.T)
        d.qpos[geom.addresses] = q[i]
        d.qpos[geom.addresses[cols]] = angles
        mujoco.mj_kinematics(m, d)
        gap = min(mujoco.mj_geomDistance(m, d, a, b, 0.02, None)
                  for a in arms[0] for b in arms[1])
        return angles, gap

    offsets = np.zeros(len(q))
    for i in range(len(q)):
        for deg in range(0, 31):
            _, gap = adjust(i, np.deg2rad(deg))
            if gap >= 0.012:
                break
        offsets[i] = np.deg2rad(deg)
    # Anticipate close passes and keep at least the verified per-frame offset.
    offsets = np.maximum(offsets, gaussian_filter1d(maximum_filter1d(offsets, 7), 2))
    for i, offset in enumerate(offsets):
        q[i, cols], gap = adjust(i, offset)
        if gap < 0.005:
            raise ValueError(f"Hand clearance below 5 mm at frame {i + 1}")


def clear_arm_contacts(q, geom):
    """Project hand/forearm poses outside the S17 trunk, head and lower-limb collision meshes."""
    import mujoco

    m, d = geom.model, geom.data

    def meshes(body):
        return np.flatnonzero(
            (m.geom_bodyid == m.body(body).id)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )

    obstacles = np.concatenate(
        [
            meshes(name)
            for name in (
                "base_link",
                "waist_yaw_link",
                "head_yaw",
                "head_pitch",
                *(f"leg_{s}{i}_link" for s in "lr" for i in range(1, 7)),
            )
        ]
    )
    line = np.empty(6)
    jac = np.empty((3, m.nv))
    for side in "lr":
        arms = np.r_[meshes(f"zarm_{side}4_link"), meshes(f"{side}_handball")]
        joints = [m.joint(f"zarm_{side}{k}_joint").id for k in range(1, 5)]
        cols = np.array(
            [np.flatnonzero(geom.addresses == m.jnt_qposadr[j]).item() for j in joints]
        )
        dofs = m.jnt_dofadr[joints]
        bounds = m.jnt_range[joints]
        reference = q[:, cols].copy()

        def project(pose, angles, clearance=0.005, measure_outward=False):
            angles = np.clip(angles, *bounds.T)
            for _ in range(12):
                d.qpos[geom.addresses] = pose
                d.qpos[m.jnt_qposadr[joints]] = angles
                mujoco.mj_kinematics(m, d)
                gradients = []
                deficits = []
                for arm in arms:
                    # Only query mesh distances for intersecting expanded bounding spheres.
                    delta = d.geom_xpos[obstacles] - d.geom_xpos[arm]
                    nearby = (
                        np.sum(delta**2, axis=1)
                        <= (m.geom_rbound[arm] + m.geom_rbound[obstacles] + 0.012) ** 2
                    )
                    for body in obstacles[nearby]:
                        dist = mujoco.mj_geomDistance(m, d, arm, body, 0.012, line)
                        if dist >= clearance or abs(dist) < 1e-10:
                            continue
                        if measure_outward:
                            return False
                        normal = (line[:3] - line[3:]) / dist
                        if not gradients:
                            mujoco.mj_comPos(m, d)
                        mujoco.mj_jac(m, d, jac, None, line[:3], m.geom_bodyid[arm])
                        gradients.append(normal @ jac[:, dofs])
                        deficits.append(clearance + 0.001 - dist)
                if not gradients:
                    break
                J = np.array(gradients)
                step = np.linalg.solve(J.T @ J + 0.0003 * np.eye(4), J.T @ deficits)
                angles = np.clip(angles + np.clip(step, -0.18, 0.18), *bounds.T)
            return True if measure_outward else angles

        # Prefer opening the shoulder slightly over changing swing direction
        # when the captured hand passes the hip. Estimate the clearance angle
        # over the full clip so the shoulder can open before the closest frame.
        outward = 1 if side == "l" else -1
        offsets = np.zeros(len(q))
        for i, pose in enumerate(q):
            angles = reference[i].copy()
            if project(pose, angles, measure_outward=True):
                continue
            for degrees in range(3, 31, 3):
                angles[1] = reference[i, 1] + outward * np.deg2rad(degrees)
                if project(pose, angles, measure_outward=True):
                    offsets[i] = np.deg2rad(degrees)
                    break
        offsets = gaussian_filter1d(maximum_filter1d(offsets, 7), 2, mode="nearest")
        reference[:, 1] = np.clip(reference[:, 1] + outward * offsets, *bounds[1])
        previous = np.zeros(4)
        for i, pose in enumerate(q):
            pose[cols] = project(pose, reference[i] + 0.75 * previous)
            previous = pose[cols] - reference[i]
        # Spread avoidance into the approach and release. Smooth only the IK
        # correction so that freely swinging arms keep their captured timing.
        correction = q[:, cols] - reference
        if not np.any(correction):
            continue
        for sigma, clearance in ((3.0, 0.005), (2.5, 0.001)):
            spread = gaussian_filter1d(correction, sigma, axis=0, mode="nearest")
            for i, pose in enumerate(q):
                if np.any(spread[i]) or np.any(correction[i]):
                    pose[cols] = project(pose, reference[i] + spread[i], clearance)
            correction = q[:, cols] - reference
    return q


def labels(events, n):
    def boundary(t):
        return max(0, min(n, math.ceil(float(t) * FPS - 1e-8)))

    return [
        dict(
            e,
            start_frame=boundary(e["start_time"]),
            end_frame_exclusive=boundary(e["end_time"]),
        )
        for e in events
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--robot-dir",
        type=Path,
        default=Path.home()
        / "kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver",
    )
    p.add_argument("--frax", type=Path, default=Path.home() / "frax")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--clip-index", type=Path, help="Export a dataset for the filenames in this JSONL catalog")
    selection.add_argument(
        "--clip",
        action="append",
        help="Only convert the named clip; repeat for several clips",
    )
    p.add_argument(
        "--hand-orientation", action=argparse.BooleanOptionalAction, default=True,
        help="Fit BVH palm twist on ordinary arm trajectories (default: enabled)",
    )
    p.add_argument("--foot-orientation", action=argparse.BooleanOptionalAction, default=True,
                   help="Track calibrated SOMA Foot world rotations on the rigid S17 feet")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    os.environ.setdefault("JAX_NUM_CPU_DEVICES", str(args.workers))
    sys.path.insert(0, str(args.frax / "examples/ik/lafan1"))
    import retarget_s17 as cfg

    csvfile = args.data / "motions.csv"
    eventfile = args.data / "events.jsonl"
    digest = hashlib.sha256(csvfile.read_bytes()).hexdigest()
    index = ROOT / "logs/seed_web" / ("seed-bridge-v1-" + digest[:16])
    with csvfile.open() as f:
        rows = {r["filename"]: r for r in csv.DictReader(f)}
    with eventfile.open() as f:
        events = {r["filename"]: r for r in map(json.loads, f)}
    clips = json.loads((index / "clips.json").read_text())
    if (
        len(clips) != len(rows)
        or {k for k, n in clips} != rows.keys()
        or rows.keys() != events.keys()
    ):
        raise ValueError("Index, metadata and event IDs must agree")
    if args.clip and set(args.clip) - rows.keys():
        p.error(f"Unknown clip IDs: {sorted(set(args.clip) - rows.keys())}")
    ranges = {}
    offset = 0
    for name, n in clips:
        if n < 2 or Path(name).name != name:
            raise ValueError(name)
        ranges[name] = slice(offset, offset + n)
        offset += n
        labels(events[name]["events"], n)
    poses = np.memmap(index / "poses", dtype=np.float32, mode="r").reshape(
        offset, len(BONES), 3
    )
    if args.clip_index:
        with args.clip_index.open() as stream:
            names = [entry["filename"] for entry in map(json.loads, stream)]
        chosen = set(names)
        if not chosen or len(chosen) != len(names) or not chosen.issubset(rows):
            p.error("--clip-index must contain unique, known clip IDs and cannot be empty")
        clips = [(k, n) for k, n in clips if k in chosen]
    geom = cfg.S17Geometry(args.robot_dir)
    target = Targets(geom, cfg)
    body_floor = FullBodyFloor(geom)
    robot = cfg.Robot(
        str(args.robot_dir / "urdf" / cfg.URDF),
        joint_ordering=list(cfg.JOINT_NAMES),
        floating_base="quaternion",
    )
    devices = cfg.jax.devices("cpu")[: args.workers]
    solve = cfg.OfflineRetargeter(
        seed_solver(cfg, robot, geom), 1 / FPS, bucket=128, devices=devices
    )
    print(
        f"{len(clips)} clips, {sum(n for _, n in clips)} frames, {sum(len(events[k]['events']) for k, _ in clips)} temporal labels; {len(devices)} devices",
        flush=True,
    )
    def end_frames(name):
        return read_end_frames(args.data / rows[name]["move_soma_uniform_path"],
                               args.foot_orientation, args.hand_orientation and "hands_on_back" not in name.lower(),
                               ranges[name].stop - ranges[name].start)

    if args.check_only:
        # Validate targets without solving any dataset motion.
        for name, n in clips[:: max(1, len(clips) // 50)]:
            t = target(poses[ranges[name]], name, end_frames(name)[0])
            if not all(np.isfinite(v).all() and len(v) == n for v in t.values()):
                raise ValueError(name)
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = dict(
            schema="seed_s17_frax_v23",
            robot="biped_s17_ver",
            fps=FPS,
            motions_sha256=digest,
            events_sha256=hashlib.sha256(eventfile.read_bytes()).hexdigest(),
            frame_interval="[start_frame,end_frame_exclusive)",
        )
        if args.foot_orientation:
            spec["foot_orientation"] = "soma_foot_world_v1"
        if args.clip_index:
            spec["selection_sha256"] = hashlib.sha256(json.dumps(sorted(chosen)).encode()).hexdigest()
        if args.hand_orientation:
            spec["hand_orientation"] = "palm_twist_v1"
        meta = out / "dataset.json"
        if meta.exists() and json.loads(meta.read_text()) != spec:
            raise ValueError("Output belongs to another dataset")
        if not meta.exists() and any(x.name != ".lock" for x in out.iterdir()):
            raise ValueError("Use a new output directory")
        tmp = out / ".dataset.tmp"
        tmp.write_text(json.dumps(spec, indent=2))
        tmp.replace(meta)
        for f in (csvfile, eventfile):
            tmp = out / ("." + f.name + ".tmp")
            if args.clip_index and f == csvfile:
                with tmp.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=next(iter(rows.values())).keys())
                    writer.writeheader()
                    writer.writerows(rows[k] for k, _ in clips)
            elif args.clip_index:
                with tmp.open("w") as stream:
                    for k, _ in clips:
                        print(json.dumps(events[k], ensure_ascii=False), file=stream)
            else:
                shutil.copyfile(f, tmp)
            tmp.replace(out / f.name)

        def dest(name):
            return out / "clips" / hashlib.sha256(name.encode()).hexdigest()[:2] / name

        pending = sorted(
            (
                k
                for k in (dict.fromkeys(args.clip) if args.clip else (k for k, _ in clips))
                if not dest(k).is_dir()
            ),
            key=lambda k: ranges[k].stop - ranges[k].start,
        )
        size = len(devices)
        for i in range(0, len(pending), size):
            group = pending[i : i + size]
            frames = {k: end_frames(k) for k in group}
            results = solve([target(poses[ranges[k]], k, frames[k][0]) for k in group])
            for name, q in zip(group, results, strict=True):
                q = np.asarray(q).copy()
                n = ranges[name].stop - ranges[name].start
                if (
                    q.shape != (n, 28)
                    or not np.isfinite(q).all()
                    or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-5)
                ):
                    raise ValueError(name)
                bounds = geom.model.jnt_range[geom.joint_ids]
                if np.any(
                    (q[:, 7:] < bounds[:, 0] - 0.0001)
                    | (q[:, 7:] > bounds[:, 1] + 0.0001)
                ):
                    raise ValueError(f"{name}: joint limit violation")
                q = smooth_solution(q, geom)
                if name.lower().startswith("idle_crouch"):
                    q = finish_crouch_support(q, geom, poses[ranges[name]])
                if "roll" in name.lower():
                    settle_roll_recovery(q, geom, poses[ranges[name]])
                separate_lower_legs(q, geom)
                if name.lower().startswith("crouch_"):
                    fit_moving_crouch_feet(q, geom, poses[ranges[name]])
                if "hands_on_back" in name.lower():
                    fit_back_arms(q, geom, poses[ranges[name]])
                else:
                    fit_arm_directions(q, geom, poses[ranges[name]], frames[name][1])
                q = clear_arm_contacts(q, geom)
                separate_hands(q, geom)
                body_floor.correct(q)
                q[:, :2] -= q[0, :2].copy()
                folder = dest(name)
                folder.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    d = Path(temp) / "clip"
                    d.mkdir()
                    np.savez_compressed(
                        d / (name + "_motion.npz"),
                        joint_pos=q.astype("f4"),
                        joint_names=cfg.JOINT_NAMES,
                        robot_id="roban",
                        fps=np.float32(FPS),
                    )
                    np.save(
                        d / (name + "_terrain.npy"), np.empty((0, 1, 10), dtype="f4")
                    )
                    record = dict(
                        filename=name,
                        frames=n,
                        metadata=rows[name],
                        events=labels(events[name]["events"], n),
                    )
                    (d / "labels.json").write_text(
                        json.dumps(record, ensure_ascii=False)
                    )
                    d.rename(folder)
            print(
                f"{min(i + size, len(pending))}/{len(pending)} remaining at launch",
                flush=True,
            )
        if args.clip:
            for name in dict.fromkeys(args.clip):
                print(dest(name), flush=True)
            return
        tmp = out / ".index.tmp"
        with tmp.open("w") as f:
            for name, n in clips:
                folder = dest(name).relative_to(out)
                print(
                    json.dumps(
                        dict(
                            filename=name,
                            frames=n,
                            motion=str(folder / (name + "_motion.npz")),
                            labels=str(folder / "labels.json"),
                        )
                    ),
                    file=f,
                )
        tmp.replace(out / "index.jsonl")


if __name__ == "__main__":
    main()
