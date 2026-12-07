"""Make an S17 AMP reference set with standing endpoints and a mirrored curve."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from supermimic.acp.footstep.motion_matching import Robot
from supermimic.acp.footstep.s17_alignment import Mirror
from supermimic.acp.kinematics import RobotKinematics
from supermimic.acp.robot import JOINT_NAMES
from supermimic.rotations import mat_to_quat
from tools.amp_tracking_rollout import FPS, read_amp

DT = 1 / FPS
HOLD = 13        # About 0.25 s of standing at each boundary.
OVERLAP = 12     # Blend the two recorded jogging clips over 0.22 s.


def rotation(poses):
    return Rotation.from_quat(poses[..., 3:7], scalar_first=True)


def yaw(poses):
    forward = rotation(poses).as_matrix()[..., :, 0]
    return np.arctan2(forward[..., 1], forward[..., 0])


def smoothstep(t):
    return t**3 * (10 + t * (-15 + 6 * t))


def load(path, kin):
    dofs, bodies, fields = read_amp(path, kin)
    root = bodies.index("base_link")
    joints = [dofs.index(name) for name in JOINT_NAMES]
    return np.column_stack((fields["body_positions"][:, root], fields["body_rotations"][:, root],
                            fields["dof_positions"][:, joints])).astype(np.float64)


def transform(poses, angle, translation=None):
    result = poses.copy()
    heading = Rotation.from_euler("z", angle)
    result[:, :3] = heading.apply(poses[:, :3])
    if translation is not None:
        result[:, :2] += translation
    result[:, 3:7] = (heading * rotation(poses)).as_quat(scalar_first=True)
    return result


def blend(a, b, weight):
    result = a + weight[:, None] * (b - a)
    orient = rotation(b) * rotation(a).inv()
    result[:, 3:7] = (Rotation.from_rotvec(weight[:, None] * orient.as_rotvec())
                     * rotation(a)).as_quat(scalar_first=True)
    return result


def join_jog(start, stop):
    h = OVERLAP
    best = None
    for left in range(len(start) // 2, len(start) - h + 1):
        a = start[left:left+h]
        for right in range(len(stop) // 2 - h + 1):
            b = stop[right:right+h]
            angle = np.angle(np.exp(1j * (yaw(a) - yaw(b))).mean())
            root = transform(b, angle)
            shift = (a[:, :2] - root[:, :2]).mean(axis=0)
            root[:, :2] += shift
            pose_error = np.mean(np.square(a[:, 7:20] - b[:, 7:20]))
            arm_error = np.mean(np.square(a[:, 20:] - b[:, 20:]))
            qd_error = np.mean(np.square(np.diff(a[:, 7:20], axis=0) - np.diff(b[:, 7:20], axis=0)))
            velocity_error = np.mean(np.square(np.diff(a[:, :2] - root[:, :2], axis=0) / DT))
            path_error = np.mean(np.square(a[:, :2] - root[:, :2]))
            score = pose_error + .2 * arm_error + 20 * qd_error + .10 * velocity_error + path_error
            if best is None or score < best[0]:
                best = score, left, right, angle, shift
    score, left, right, angle, shift = best
    following = transform(stop[right:], angle, shift)
    transition = blend(start[left:left+h], following[:h], smoothstep(np.linspace(0., 1., h)))
    poses = np.concatenate((start[:left], transition, following[h:]))
    return poses, {"start_overlap_frame": left, "stop_overlap_frame": right, "overlap_frames": h,
                   "root_alignment_deg": float(np.rad2deg(angle)), "match_cost": float(score)}


def standing_pose(poses, stance):
    # Preserve the horizontal position and facing of this endpoint.
    neutral = Rotation.from_euler("z", -yaw(stance)) * rotation(stance)
    heading = Rotation.from_euler("z", yaw(poses))
    return np.r_[poses[:2], stance[2], (heading * neutral).as_quat(scalar_first=True), stance[7:]]


def settle_edge(poses, stance):
    # Zero endpoint speed, with the source timestep recovered at the inner seam.
    speed = np.linalg.norm(np.diff(poses[:4, :2], axis=0), axis=1).mean() / DT
    qd = np.abs(np.diff(poses[:4, 7:], axis=0)).mean() / DT
    moving = speed > .10 or qd > .25
    count = 26 if moving else 14
    edge = poses[:count]
    t = np.linspace(0., 1., count)
    sample = (count - 1) * t**2 * (2 - t)
    frame = np.arange(count)
    warped = np.stack([np.interp(sample, frame, channel) for channel in edge.T], axis=1)
    warped[:, 3:7] = Slerp(frame, rotation(edge))(sample).as_quat(scalar_first=True)
    target = np.repeat(standing_pose(edge[0], stance)[None], count, axis=0)
    target[:, :2] = warped[:, :2]
    transition = blend(target, warped, smoothstep(t))
    return np.concatenate((np.repeat(transition[:1], HOLD, axis=0), transition, poses[count:])), moving


def settle(poses, stance):
    poses, start_moving = settle_edge(poses, stance)
    poses, end_moving = settle_edge(poses[::-1], stance)
    return poses[::-1].copy(), {"moving_at_original_start": bool(start_moving),
                               "moving_at_original_end": bool(end_moving),
                               "standing_hold_frames": HOLD}


def mirror_about_start(poses, robot):
    angle = yaw(poses[0])
    origin = poses[0, :2]
    local = poses.copy()
    local[:, :2] -= origin
    local = transform(local, -angle)
    packed = np.repeat(robot.model.qpos0[None], len(local), axis=0)
    packed[:, robot.root:robot.root+7] = local[:, :7]
    addresses = [robot.joint_qpos[robot.joints.index(name)] for name in JOINT_NAMES]
    packed[:, addresses] = local[:, 7:]
    reflected = Mirror(robot).poses(packed)
    return transform(np.column_stack((reflected[:, robot.root:robot.root+7], reflected[:, addresses])), angle, origin)


def save(path, poses, kin, bodies):
    path.parent.mkdir(parents=True, exist_ok=True)
    q = poses[:, 7:]
    r = rotation(poses)
    omega = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * DT)
    root_angular = np.vstack((np.zeros(3), omega, np.zeros(3)))
    as_tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    state = tuple(map(as_tensor, (poses[:, :3], r.as_matrix(), np.gradient(poses[:, :3], DT, axis=0),
                                  root_angular, q, np.gradient(q, DT, axis=0))))
    columns = [kin.body_names.index(name) for name in bodies]
    p, orient, v, w = kin.forward(*state, all_bodies=True)
    np.savez_compressed(path, fps=FPS, dof_names=JOINT_NAMES, body_names=bodies,
                        dof_positions=state[4].numpy(), dof_velocities=state[5].numpy(),
                        body_positions=p[:, columns].numpy(), body_rotations=mat_to_quat(orient[:, columns]).numpy(),
                        body_linear_velocities=v[:, columns].numpy(), body_angular_velocities=w[:, columns].numpy())
    read_amp(path, kin)
    if torch.count_nonzero(state[2][[0, -1]]) or torch.count_nonzero(state[5][[0, -1]]):
        raise ValueError(f"{path}: expected resting endpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arc", required=True, type=Path, help="Arc clip relative to source")
    parser.add_argument("--jog-start", required=True, type=Path, help="Standing-to-running clip relative to source")
    parser.add_argument("--jog-stop", required=True, type=Path, help="Running-to-standing clip relative to source")
    parser.add_argument("--stand", required=True, type=Path, help="Clip ending at a standing pose, relative to source")
    parser.add_argument("--relax-arms", action="append", type=Path, default=[],
                        help="Clip relative to source whose arms should stay close to the reference standing pose")
    parser.add_argument("--arm-motion-scale", type=float, default=0.,
                        help="Fraction of original arm motion retained in --relax-arms clips")
    args = parser.parse_args()
    if not 0 <= args.arm_motion_scale <= 1:
        parser.error("--arm-motion-scale must be in [0, 1]")
    torch.set_num_threads(1)
    kin = RobotKinematics("cpu")
    bodies = read_amp(args.source / args.stand, kin)[1]
    standing = load(args.source / args.stand, kin)[-1]
    robot = Robot()
    arms = [i for i, joint in enumerate(JOINT_NAMES) if joint.startswith("zarm_")]
    neutral_arms = standing[np.asarray(arms) + 7]
    joined, seam = join_jog(load(args.source / args.jog_start, kin), load(args.source / args.jog_stop, kin))
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}

    def write(relative, poses, detail):
        save(args.output / relative, poses, kin, bodies)
        report[relative.as_posix()] = dict(detail, frames=len(poses))
        print(f"{relative}: {len(poses)} frames")

    for source in sorted(args.source.rglob("*.npz")):
        relative = source.relative_to(args.source)
        if relative in (args.jog_start, args.jog_stop):
            continue
        poses, details = settle(load(source, kin), standing)
        if relative in args.relax_arms:
            columns = np.asarray(arms) + 7
            poses[:, columns] = neutral_arms + args.arm_motion_scale * (poses[:, columns] - neutral_arms)
            details["arm_motion_scale"] = args.arm_motion_scale
        write(relative, poses, dict(details, sources=[str(relative)]))
        if relative == args.arc:
            write(relative.with_name(relative.stem + "_mirror.npz"), mirror_about_start(poses, robot),
                  dict(details, sources=[str(relative)], mirrored=True))

    jog, details = settle(joined, standing)
    write(Path("小跑摆手_站立起跑与减速停稳_amp.npz"), jog,
          dict(details, sources=[str(args.jog_start), str(args.jog_stop)], splice=seam))
    (args.output / "processing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
