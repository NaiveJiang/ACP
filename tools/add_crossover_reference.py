"""Add the verified walking crossover and its mirror to a Frax S17 preview library."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.acp.footstep.motion_matching import Robot, upstream_manifest
from supermimic.acp.footstep.s17_alignment import Mirror
from tools.motion_matching_reference import interpolate


def lateral_root_shift(points, target_lift):
    """Raise the pelvis within both legs' reach, allowing a small horizontal weight shift."""
    thigh = points[:, 0] - points[:, 1]
    shin = points[:, 2] - points[:, 1]
    reach = np.linalg.norm(thigh, axis=1) + np.linalg.norm(shin, axis=1) - .002
    span = points[:, 0] - points[:, 2]
    best = np.zeros(3)
    low, high = 0., max(0., target_lift)
    for _ in range(10):
        lift = .5 * (low + high)
        radius_squared = reach**2 - (span[:, 2] + lift)**2
        if np.min(radius_squared) < 0:
            high = lift
            continue
        radius = np.sqrt(radius_squared)
        shift = np.zeros(2)
        for _ in range(5):
            for offset, limit in zip(span[:, :2], radius):
                delta = offset + shift
                shift -= delta * max(0., 1. - limit/max(np.linalg.norm(delta), 1e-9))
        feasible = np.all(np.linalg.norm(span[:, :2] + shift, axis=1) <= radius + .0001)
        if feasible and np.linalg.norm(shift) <= .035:
            low = lift
            best = np.r_[shift, lift]
        else:
            high = lift
    return best


def refit_posture(robot, poses, *, lateral_height=None, max_lift=.04):
    """Pivot the chest near the hips and refit the legs to the original world foot poses."""
    model, data = robot.model, robot.data
    hips = [model.body(f"leg_{side}1_link").id for side in "lr"]
    joints = np.array([[model.joint(f"leg_{side}{i}_joint").id for i in range(1, 7)] for side in "lr"])
    cols, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    jp, jr = np.empty((3, model.nv)), np.empty((3, model.nv))
    chain = [[model.body(f"leg_{side}{i}_link").id for i in (3, 4, 5)] for side in "lr"]
    for q in poses:
        rot = Rotation.from_quat(q[[4, 5, 6, 3]])
        forward = rot.as_matrix()[:, 0]
        pitch = np.arcsin(np.clip(-forward[2], -1, 1))
        if lateral_height is None and pitch <= np.deg2rad(7):
            continue
        limit = np.deg2rad(6)
        excess = pitch - np.deg2rad(7)
        correction = limit * np.tanh(excess / limit) - excess
        lateral = np.array([-forward[1], forward[0], 0.])
        tilt = Rotation.from_rotvec(lateral / np.linalg.norm(lateral) * correction)
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        targets = data.xpos[robot.feet].copy()
        orientations = Rotation.from_matrix(data.xmat[robot.feet].reshape(2, 3, 3))
        pivot = data.xpos[hips].mean(axis=0)
        if lateral_height is None:
            data.qpos[:3] = pivot + tilt.apply(q[:3] - pivot)
            data.qpos[[4, 5, 6, 3]] = (tilt * rot).as_quat()
        else:
            data.qpos[:3] += lateral_root_shift(data.xpos[chain], min(max_lift, lateral_height - pivot[2]))
        for _ in range(30):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            current = Rotation.from_matrix(data.xmat[robot.feet].reshape(2, 3, 3))
            errors = np.column_stack((targets - data.xpos[robot.feet], .18 * (orientations * current.inv()).as_rotvec()))
            if np.max(np.abs(errors)) < .0001:
                break
            for j, body in enumerate(robot.feet):
                mujoco.mj_jacBody(model, data, jp, jr, body)
                jac = np.vstack((jp[:, dofs[j]], .18 * jr[:, dofs[j]]))
                dq = np.linalg.solve(jac.T @ jac + .00002*np.eye(6), jac.T @ errors[j])
                limits = model.jnt_range[joints[j]]
                data.qpos[cols[j]] = np.clip(data.qpos[cols[j]] + np.clip(dq, -.18, .18),
                                              limits[:, 0], limits[:, 1])
        q[:] = data.qpos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.upstream_roban.resolve() in args.out.resolve().parents:
        parser.error("Choose a new directory outside the source library")
    manifest = upstream_manifest(args.upstream_roban)
    if any(c.get("purpose") == "crossover" for c in manifest["clips"]):
        parser.error("Source library already contains crossover clips")
    robot = Robot()
    if json.loads((args.upstream_roban/"metadata.json").read_text())["sample_hz"] != 60:
        raise ValueError("Expected a 60 Hz preview library")
    # Use a symmetric relaxed rest pose so changing sides does not change arm posture.
    idle = next(c for c in manifest["clips"] if c["category"] == "idle" and not c["mirrored"])
    with np.load(args.upstream_roban/"reference"/(idle["case"]+"_labels.npz")) as labels:
        rest = np.median(labels["qpos"], axis=0, keepdims=True)
    robot.data.qpos[:] = rest[0]
    mujoco.mj_kinematics(robot.model, robot.data)
    standing_hips = np.mean([robot.data.body(f"leg_{s}1_link").xpos[2] for s in "lr"])
    mirror = Mirror(robot)
    arms = robot.joint_qpos[[name.startswith("zarm_") for name in robot.joints]]
    if len(arms) != 8:
        raise ValueError("Expected eight S17 arm joints")
    neutral = .5 * (rest[:, arms] + mirror.poses(rest)[:, arms])
    # Keep a small continuous motion from the take, without its arm lift or deep elbow bend.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        library = Path(temp)/"library"
        shutil.copytree(args.upstream_roban, library)
        ref = library/"reference"
        takes = [("", "walk1_subject1", 6630, 6804),
                 ("forward_", "walk1_subject1", 7538, 7673),
                 ("backward_", "walk3_subject2", 5855, 5937),
                 ("fast_forward_", "walk2_subject3", 5496, 5561),
                 ("fast_", "walk1_subject1", 6630, 6804)]
        for prefix, source, start, end in takes:
            with np.load(args.data/"walk"/(source+"_motion.npz")) as raw:
                if raw["joint_names"].tolist() != robot.joints or raw["fps"].item() != 30:
                    raise ValueError("Expected the 30 Hz S17 Frax take")
                # Play the proven crossover at a brisker cadence in the fast range.
                step = .85 if prefix == "fast_" else .5
                rows = np.arange(start, end-.5, step)
                pose = interpolate(raw["joint_pos"], rows, robot.root)
            if prefix in ("forward_", "fast_forward_"):
                refit_posture(robot, pose)
                refit_posture(robot, pose, lateral_height=standing_hips-.006, max_lift=.13)
            elif prefix in ("", "fast_"):
                refit_posture(robot, pose, lateral_height=standing_hips-.006)
            residual = pose[:, arms] - np.median(pose[:, arms], axis=0)
            amplitude = np.deg2rad(5.)
            pose[:, arms] = neutral + amplitude * np.tanh(.20 * residual / amplitude)
            for side, q in (("left", pose), ("right", mirror.poses(pose))):
                direction = prefix + side
                case = "walk_crossover_" + direction
                np.savez_compressed(ref/(case+"_labels.npz"), qpos=q, source_row=rows)
                manifest["clips"].append(dict(case=case, category="walk", purpose="crossover",
                    direction=direction, raw_motion=source, mirrored=side=="right", frames=len(q),
                    source_row_start=start, source_row_stop=end))
        (ref/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        library.rename(args.out)


if __name__ == "__main__":
    main()
