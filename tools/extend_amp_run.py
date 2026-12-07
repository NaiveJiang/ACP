"""Extend a standing-to-standing S17 run by repeating a phase-matched cycle."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Slerp
import torch

from supermimic.acp.kinematics import RobotKinematics
from tools.amp_tracking_rollout import FPS, read_amp
from tools.prepare_amp_standing_clips import DT, blend, load, rotation, save, smoothstep, yaw

OVERLAP = 10


def choose_cycle(poses, duration):
    velocity = np.gradient(poses[:, :2], DT, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    joints = poses[:, 7:]
    qd = np.gradient(joints, DT, axis=0)
    heading = np.unwrap(yaw(poses))
    fast = np.flatnonzero(speed >= 0.78 * speed.max())
    best = None
    for begin in fast:
        for length in range(round(FPS * duration[0]), round(FPS * duration[1]) + 1):
            end = begin + length
            if end + OVERLAP > fast[-1] + 3:
                continue
            a, b = slice(begin, begin + OVERLAP), slice(end, end + OVERLAP)
            if np.mean(speed[begin:end]) < .80 * speed.max():
                continue
            weight = np.r_[np.ones(13), np.full(8, .25)]
            error = (
                np.mean(np.square(joints[a] - joints[b]) * weight)
                + .01 * np.mean(np.square(qd[a] - qd[b]) * weight)
                + .1 * np.mean(np.square(velocity[a] - velocity[b]))
                + np.mean(np.square(heading[a] - heading[b]))
                + 2 * np.mean(np.square(poses[a, 2] - poses[b, 2]))
            )
            if best is None or error < best[0]:
                best = float(error), int(begin), int(end)
    if best is None:
        raise ValueError("No complete repeatable cycle found within the fast part of the clip")
    return best


def extend(poses, begin, end, copies):
    result = poses[:end + OVERLAP].copy()
    weights = smoothstep(np.linspace(0., 1., OVERLAP))
    for i in range(copies):
        incoming = poses[begin:] if i == copies - 1 else poses[begin:end + OVERLAP]
        incoming = incoming.copy()
        incoming[:, :2] += (result[-OVERLAP:, :2] - incoming[:OVERLAP, :2]).mean(axis=0)
        seam = blend(result[-OVERLAP:], incoming[:OVERLAP], weights)
        result = np.concatenate((result[:-OVERLAP], seam, incoming[OVERLAP:]))
    return result


def retime(poses, begin, end, scale):
    # Smooth cadence changes either side of the steady stretch, including several
    # running steps before and after the repeated cycles.
    timeline = np.arange(len(poses), dtype=float)
    ramp_on = smoothstep(np.clip((timeline - begin + .65 * FPS) / (.65 * FPS), 0., 1.))
    ramp_off = smoothstep(np.clip((end + .65 * FPS - timeline) / (.65 * FPS), 0., 1.))
    rate = 1 + (scale - 1) * ramp_on * ramp_off
    dt = 2 / (rate[:-1] + rate[1:])
    output_time = np.r_[0., np.cumsum(dt)]
    target = np.arange(math.floor(output_time[-1]) + 1)
    source = np.interp(target, output_time, timeline)
    result = np.stack([np.interp(source, timeline, channel) for channel in poses.T], axis=1)
    result[:, 3:7] = Slerp(timeline, rotation(poses))(source).as_quat(scalar_first=True)
    return result, output_time[[begin, end]] / FPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=8., help="Minimum total clip duration")
    parser.add_argument("--speed-scale", type=float, default=1.20, help="Playback-rate multiplier in the fast stretch")
    parser.add_argument("--cycle-seconds", type=float, nargs=2, default=(.48, .82),
                        metavar=("MIN", "MAX"), help="Allowed duration of the repeated source segment")
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds > 0 and 1 <= args.speed_scale <= 1.5):
        parser.error("Expected positive seconds and a speed scale from 1 to 1.5")
    if not (OVERLAP / FPS < args.cycle_seconds[0] <= args.cycle_seconds[1] < math.inf):
        parser.error("Expected ascending cycle durations longer than the overlap")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    kin = RobotKinematics("cpu")
    bodies = read_amp(args.source, kin)[1]
    poses = load(args.source, kin)
    match_error, begin, end = choose_cycle(poses, args.cycle_seconds)
    copies = 1
    while True:
        extended = extend(poses, begin, end, copies)
        result, steady = retime(extended, begin, end + copies * (end - begin), args.speed_scale)
        if (len(result) - 1) / FPS >= args.seconds:
            break
        copies += 1
    save(args.output, result, kin, bodies)
    speed = np.linalg.norm(np.gradient(result[:, :2], DT, axis=0), axis=1)
    report = {
        "source": str(args.source.resolve()),
        "cycle_source_frames": [begin, end],
        "cycle_match_cost": match_error,
        "added_cycles": copies,
        "speed_scale": args.speed_scale,
        "duration_s": (len(result) - 1) / FPS,
        "cruise_window_s": steady.tolist(),
        "cruise_mean_mps": float(speed[round(steady[0] * FPS):round(steady[1] * FPS)].mean()),
        "peak_mps": float(speed.max()),
        "fps": FPS,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
