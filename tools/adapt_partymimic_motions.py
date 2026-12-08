"""Convert the planner and tracker S17 data to named PartyMimic pose clips."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from partymimic.kinematics import Kinematics
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat


# Verified against the stored left and right foot link positions in the
# 28-body Ominisoma exports. The source walks the joint tree by depth.
OMINISOMA_JOINTS = ("waist_yaw_joint",) + tuple(
    f"{group}_{side}{index}_joint"
    for group, index in (
        ("zarm", 1), ("leg", 1), ("zarm", 2), ("leg", 2), ("zarm", 3),
        ("leg", 3), ("zarm", 4), ("leg", 4), ("leg", 5), ("leg", 6)
    )
    for side in ("l", "r")
)
OMINISOMA_FEET = [26, 27]


def read_clip(path, robot, kin, foot_indices):
    with np.load(path, allow_pickle=False) as clip:
        if "clip_lengths" in clip and clip["clip_lengths"].size != 1:
            raise ValueError("expected one motion per NPZ")
        joints = clip["joint_pos"]
        if joints.ndim != 2 or len(joints) < 2:
            raise ValueError("joint_pos must have at least two frames")
        fps = float(clip["fps"].item())
        if "joint_names" in clip:
            names = tuple(clip["joint_names"].astype(str).tolist())
            if len(names) != 21 or set(names) != set(robot.joint_names):
                raise ValueError("joint_names must contain the 21 S17 joints exactly once")
            if joints.shape[1] == 28:
                pos, quat, joints = joints[:, :3], joints[:, 3:7], joints[:, 7:]
                kind = "frax"
            elif joints.shape[1] == 21 and "root_pos_w" in clip and "root_quat_w" in clip:
                pos, quat = clip["root_pos_w"], clip["root_quat_w"]
                kind = "named_root_pose"
            elif joints.shape[1] == 21 and "body_names" in clip:
                base = clip["body_names"].astype(str).tolist().index("base_link")
                pos, quat = clip["body_pos_w"][:, base], clip["body_quat_w"][:, base]
                kind = "named_body_pose"
            else:
                raise ValueError("missing named S17 root pose")
        else:
            names = OMINISOMA_JOINTS
            body_pos, body_quat = clip["body_pos_w"], clip["body_quat_w"]
            if (joints.shape[1] != 21 or body_pos.shape != (len(joints), 28, 3)
                    or body_quat.shape != (len(joints), 28, 4)):
                raise ValueError("unnamed clip does not match the 28-body Ominisoma export")
            pos, quat = body_pos[:, 0], body_quat[:, 0]
            kind = "ominisoma"

        if pos.shape != (len(joints), 3) or quat.shape != (len(joints), 4):
            raise ValueError("root pose shape does not match joint_pos")
        pose = np.column_stack((pos, quat, joints[:, [names.index(n) for n in robot.joint_names]])).astype(np.float32)
        if (not np.isfinite(fps) or fps <= 0 or not np.isfinite(pose).all()
                or np.max(np.abs(np.linalg.norm(pose[:, 3:7], axis=1) - 1)) > 1e-3):
            raise ValueError("invalid fps, pose value or wxyz quaternion")

        if kind == "ominisoma":
            # Test every unnamed clip at several times before accepting its order.
            frames = np.linspace(0, len(pose) - 1, num=min(8, len(pose)), dtype=np.int64)
            sample = torch.from_numpy(pose[frames])
            feet, _ = kin.pose(quat_to_mat(sample[:, 3:7]), sample[:, 7:], foot_indices)
            feet_w = feet.numpy() + pose[frames, None, :3]
            error = np.linalg.norm(feet_w - body_pos[frames][:, OMINISOMA_FEET], axis=-1).max()
            if error > 0.001:
                raise ValueError(f"unnamed joint order failed foot FK check ({error:.4f} m)")
        return pose, fps, kind


def convert(source, output):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("source and output must be separate directories")
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    clips = {
        role: sorted((source / role).rglob("*.npz"))
        for role in ("planner", "tracker")
    }
    if not all(clips.values()):
        raise ValueError("expected NPZ files under both planner/ and tracker/")

    torch.set_num_threads(2)
    robot = get_robot("roban")
    kin = Kinematics(robot, "cpu")
    foot_indices = [robot.tracked_bodies.index(name) for name in robot.foot_bodies]
    joint_names = np.asarray(robot.joint_names)
    manifest = {"source": str(source), "format": "s17_root_xyz_wxyz_and_named_joints", "roles": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".partymimic-motions-", dir=output.parent) as stage:
        library = Path(stage) / output.name
        for directory in sorted(p for p in source.rglob("*") if p.is_dir()):
            (library / directory.relative_to(source)).mkdir(parents=True, exist_ok=True)
        for role, files in clips.items():
            rates, formats = Counter(), Counter()
            duration = 0.0
            for path in files:
                relative = path.relative_to(source)
                try:
                    pose, fps, kind = read_clip(path, robot, kin, foot_indices)
                    dest = library / relative
                    np.savez_compressed(dest, joint_pos=pose, joint_names=joint_names,
                                        fps=np.float64(fps), robot_id=np.asarray("roban"))
                    pos, quat, joints, rate = robot.load_motion(str(dest))
                    if rate != fps or not np.array_equal(np.column_stack((pos, quat, joints)), pose):
                        raise ValueError("PartyMimic loader did not round-trip the canonical pose")
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise ValueError(f"{relative}: {exc}") from exc
                formats[kind] += 1
                rates[str(fps)] += 1
                duration += (len(pose) - 1) / fps
            manifest["roles"][role] = {
                "clips": len(files), "source_formats": dict(formats), "fps_counts": dict(rates),
                "duration_seconds": round(duration, 3),
            }
            print(f"{role}: validated {len(files)} clips, {duration / 60:.2f} min", flush=True)
        (library / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"output appeared during conversion: {output}")
        library.rename(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/motion_matching_data"))
    parser.add_argument("--out", type=Path, default=Path("data/motion_matching_data_partymimic_001"))
    args = parser.parse_args()
    convert(args.source, args.out)


if __name__ == "__main__":
    main()
