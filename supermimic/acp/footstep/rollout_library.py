"""Build a 60 Hz RoBan LMM library from accepted, force-labelled Frax rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .motion_matching import ROLLOUT_SOURCE, Robot, heading, rotate, upstream_clips
from .reference_planner import MATCH_HZ
from ..task import debounce


def interpolate(values, frames):
    values = np.asarray(values)
    return np.column_stack([np.interp(frames, np.arange(len(values)), axis) for axis in values.T])


def quality(data, force_threshold):
    pose, reference = data["qpos"], data["reference_qpos"]
    yaw = np.unwrap(heading(pose[:, 3:7]))
    expected_yaw = np.unwrap(heading(reference[:, 3:7]))
    yaw_error = np.degrees((yaw - expected_yaw) - (yaw[0] - expected_yaw[0]))
    actual = rotate(data["qvel"][:, :2], -yaw)
    expected = rotate(data["reference_qvel"][:, :2], -expected_yaw)
    fps = float(data["fps"])
    straight = (abs(expected[:, 1]) < .20) & (abs(np.gradient(expected_yaw) * fps) < .25)
    loaded = data["foot_normal_force_n"] >= max(force_threshold, 20.)
    sustained = loaded[:-2] & loaded[1:-1] & loaded[2:]
    soles = data["sole_pos_w"][..., :2]
    slip = np.linalg.norm((soles[2:] - soles[:-2]) * (fps / 2), axis=-1)[sustained]
    return dict(heading_rms_deg=float(np.sqrt(np.mean(yaw_error**2))),
                straight_frames=int(straight.sum()),
                straight_lateral_mae_mps=float(abs(actual[straight, 1] - expected[straight, 1]).mean())
                if straight.any() else None,
                stance_slip_p90_mps=float(np.quantile(slip, .9)) if len(slip) else None)


def resample(data, robot):
    qpos, qvel, reference = (data[key] for key in ("qpos", "qvel", "reference_qpos"))
    fps = float(data["fps"])
    frames = np.arange(int(np.floor((len(qpos)-1)*MATCH_HZ/fps)) + 1)*fps/MATCH_HZ
    indices = np.rint(frames).astype(int)
    pose = np.repeat(robot.model.qpos0[None], len(frames), axis=0)
    pose[:, robot.root:robot.root+3] = interpolate(qpos[:, :3], frames)
    pose[:, robot.root+3:robot.root+7] = Slerp(
        np.arange(len(qpos)), Rotation.from_quat(qpos[:, 3:7], scalar_first=True)
    )(frames).as_quat(scalar_first=True)
    pose[:, robot.joint_qpos] = interpolate(qpos[:, 7:], frames)
    look = min(round(fps * .2), len(qpos)-1)
    now = np.arange(len(qpos))
    future = np.minimum(now + look, len(qpos)-1)
    yaw = np.unwrap(heading(reference[:, 3:7]))
    delta = rotate(reference[future, :2] - reference[:, :2], -yaw)
    intent = np.column_stack((delta, yaw[future] - yaw)) * fps / np.maximum(1, future-now)[:, None]
    intent[-1] = intent[-2]
    soles = interpolate(data["sole_pos_w"].reshape(len(qpos), 6), frames).reshape(-1, 2, 3)
    stance = debounce(data["foot_contact_raw"], 2)[indices]
    return dict(qpos=pose, qvel=interpolate(qvel, frames), sole_pos_w=soles, stance=stance,
                desired_command=interpolate(intent, frames),
                source_row=np.interp(frames, now, data["source_row"]))


def attempt_segments(file, manifest, robot, report):
    """Return contiguous measured transitions, keeping the pre-termination prefix."""
    if manifest["robot"]["joint_names"] != list(robot.joints) or manifest["control_dt"] != .02:
        raise ValueError(f"Unexpected rollout skeleton or control rate: {file}")
    keys = ("qpos", "qvel", "reference_qpos", "reference_qvel", "sole_pos_w",
            "foot_normal_force_n", "foot_contact_raw", "source_row")
    with np.load(file, allow_pickle=False) as raw:
        arrays = {key: raw[key] for key in keys}
        valid = raw["force_measured"].copy()
        valid[0] = False
        valid[1:] &= raw["transition_valid"] & ~raw["transition_terminated"]
    for values in arrays.values():
        valid &= np.isfinite(values.reshape(len(valid), -1)).all(axis=1)
    # A termination ends this episode; never reconnect motion across it or an invalid frame.
    for key in ("qpos", "reference_qpos"):
        valid &= np.isclose(np.linalg.norm(arrays[key][:, 3:7], axis=1), 1., atol=1e-3)
    bounds = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    report["valid_measured_frames"] = int(valid.sum())
    report["spans"] = []
    for lo, hi in bounds:
        span = {"start": int(lo), "stop_exclusive": int(hi)}
        report["spans"].append(span)
        # The bundled native reader requires more than 80 frames at 60 Hz.
        if (hi - lo - 1) * MATCH_HZ // 50 + 1 <= 80:
            span["excluded"] = "too_short_for_native_mm"
            continue
        sample = {key: values[lo:hi] for key, values in arrays.items()}
        sample.update(fps=50., force_threshold_n=manifest["args"]["force_threshold"],
                      joint_names=robot.joints, force_measured=valid[lo:hi])
        yield sample, span


def root_body_quality(sample, robot):
    import mujoco
    from ..roban import TRACKED_BODIES

    ids = [robot.model.body(name).id for name in TRACKED_BODIES]
    def local_positions(poses):
        result = np.empty((len(poses), len(ids), 3))
        for i, pose in enumerate(poses):
            robot.data.qpos[robot.root:robot.root+7] = (0., 0., 0., 1., 0., 0., 0.)
            robot.data.qpos[robot.joint_qpos] = pose[7:]
            mujoco.mj_kinematics(robot.model, robot.data)
            result[i] = robot.data.xpos[ids]
        return result
    actual, ref = sample["qpos"], sample["reference_qpos"]
    angle = (Rotation.from_quat(actual[:, 3:7], scalar_first=True).inv() *
             Rotation.from_quat(ref[:, 3:7], scalar_first=True)).magnitude()
    error = np.linalg.norm(local_positions(actual) - local_positions(ref), axis=-1)
    return dict(root_rotation_mean_deg=float(np.rad2deg(angle).mean()),
                body_local_mean_cm=float(100 * error.mean()),
                per_body_mean_cm=dict(zip(TRACKED_BODIES, (100 * error.mean(axis=0)).tolist(), strict=True)))


def build(args):
    robot = Robot()
    originals = {clip["case"]: clip for clip in upstream_clips(args.upstream_roban)}
    selections, reports = [], []
    for capture in args.capture:
        manifest = json.loads((capture / "manifest.json").read_text())
        if not manifest["completed"]:
            raise ValueError(f"Capture is incomplete: {capture}")
        for entry in manifest["attempts"]:
            item = dict(capture=str(capture), clip=entry["source_clip"], attempt=entry["attempt"])
            reports.append(item)
            retain = args.retain_valid_segments
            if not retain and not entry["successful"]:
                item["rejected"] = entry["rejection_reasons"]
                continue
            file = capture / entry["raw" if retain else "samples"]
            source = entry["upstream"]
            if Path(source["upstream_file"]).resolve() != (
                args.upstream_roban / "reference" / (source["case"] + "_labels.npz")
            ).resolve():
                raise ValueError(f"Capture source does not match --upstream-roban: {file}")
            if retain:
                item["original_rejection_reasons"] = entry["rejection_reasons"]
                segments = attempt_segments(file, manifest, robot, item)
            else:
                with np.load(file, allow_pickle=False) as archive:
                    segments = [({key: archive[key] for key in ("joint_names", "fps", "force_measured", "qpos",
                                 "qvel", "reference_qpos", "reference_qvel", "sole_pos_w", "foot_normal_force_n",
                                 "foot_contact_raw", "source_row", "force_threshold_n")}, item)]
            for sample, span in segments:
                if (tuple(sample["joint_names"]) != tuple(robot.joints) or float(sample["fps"]) != 50.
                        or not sample["force_measured"].all()):
                    raise ValueError(f"Expected aligned 50 Hz S17 samples with measured contact: {file}")
                if any(not np.isfinite(sample[key]).all() for key in (
                    "qpos", "qvel", "reference_qpos", "reference_qvel", "sole_pos_w", "foot_normal_force_n"
                )):
                    raise ValueError(f"Nonfinite state or force measurement in {file}")
                stats = quality(sample, float(sample["force_threshold_n"]))
                span.update(stats)
                if retain:
                    span.update(root_body_quality(sample, robot))
                rejected = []
                if stats["heading_rms_deg"] > args.max_heading_rms:
                    rejected.append("heading_rms")
                lateral = stats["straight_lateral_mae_mps"]
                if stats["straight_frames"] >= 25 and lateral > args.max_lateral_mae:
                    rejected.append("straight_lateral_velocity")
                slip = stats["stance_slip_p90_mps"]
                if slip is None or slip > args.max_stance_slip:
                    rejected.append("stance_slip")
                if len(sample["qpos"]) < 100:
                    rejected.append("short_rollout")
                span["quality_flags" if retain else "rejected"] = rejected
                if retain or not rejected:
                    clip = dict(originals[source["case"]])
                    clip.update(case=f'{source["case"]}_rollout_{len(selections):04d}',
                                source_group=source["raw_motion"],
                                source_clip=entry["source_clip"], capture=str(capture),
                                checkpoint_sha256=manifest["checkpoint_sha256"])
                    data = resample(sample, robot)
                    clip.pop("database_start", None)
                    clip.pop("database_stop", None)
                    clip.update(frames=len(data["qpos"]), source_row_start=float(data["source_row"][0]),
                                source_row_stop=float(data["source_row"][-1]))
                    if retain:
                        clip.update(attempt_frame_start=span["start"], attempt_frame_stop=span["stop_exclusive"])
                        span["library_case"] = clip["case"]
                    selections.append((clip, data))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "quality.json").write_text(json.dumps(reports, indent=2) + "\n")
    if not selections:
        raise ValueError(f"No rollouts passed quality filtering. See {args.out / 'quality.json'}")
    reference = args.out / "reference"
    reference.mkdir()
    (args.out / "metadata.json").write_text(json.dumps(dict(sample_hz=MATCH_HZ, source_hz=50)) + "\n")
    for clip, data in selections:
        np.savez_compressed(reference / f'{clip["case"]}_labels.npz', **data)
    (reference / "manifest.json").write_text(json.dumps(dict(
        schema="roban_motion_matching_preview", retargeter="frax", robot="biped_s17_ver",
        trajectory_source=ROLLOUT_SOURCE, clips=[clip for clip, _ in selections]), indent=2) + "\n")
    print(f"Exported {len(selections)} clips from {len(reports)} attempts at {MATCH_HZ} Hz: {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-heading-rms", type=float, default=12.)
    parser.add_argument("--max-lateral-mae", type=float, default=.22)
    parser.add_argument("--max-stance-slip", type=float, default=.40)
    parser.add_argument("--retain-valid-segments", action="store_true",
                        help="Read all attempts; annotate tracking quality and export contiguous usable spans")
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0. for x in (args.max_heading_rms, args.max_lateral_mae, args.max_stance_slip)):
        parser.error("Quality limits must be positive and finite")
    build(args)


if __name__ == "__main__":
    main()
