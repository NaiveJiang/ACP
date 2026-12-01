"""Find recorded pivots and direct motion reversals around one swing-foot event."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from supermimic.acp.footstep.motion_matching import Database, Robot, heading, rotate


def swing_intervals(stance):
    for foot in (0, 1):
        flight = ~stance[:, foot]
        change = np.diff(np.r_[False, flight, False].astype(np.int8))
        for lift, land in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1), strict=True):
            yield foot, lift, land


def mine(db, robot, contact_threshold):
    result = []
    targets = np.array([45., 90., 135., 180.])
    hz = db.fps
    hold, search, velocity_window = round(.05*hz), round(.22*hz), round(.16*hz)
    for clip, name in enumerate(db.names):
        ids = np.flatnonzero(db.clip == clip)
        root = db.pose[ids, robot.root:robot.root+7]
        xy = root[:, :2]
        yaw = np.unwrap(heading(root[:, 3:7]))
        path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        feet = rotate(db.features[ids, :6].reshape(-1, 2, 3)[..., :2], yaw[:, None]) + xy[:, None]
        stance = db.stance[ids] >= contact_threshold
        stance[1:-1] = np.where(stance[:-2] == stance[2:], stance[:-2], stance[1:-1])
        double = stance.all(axis=1)
        for foot, lift, land in swing_intervals(stance):
            if lift < velocity_window + hold or land + velocity_window + hold >= len(ids):
                continue
            if not .10 <= (land-lift)/hz <= .60 or not stance[lift:land, 1-foot].all():
                continue
            if not double[lift-hold:lift].all() or not double[land:land+hold].all():
                continue
            support = feet[lift-1:land+1, 1-foot]
            slip = float(np.linalg.norm(support-support[0], axis=1).max())
            if slip > .12:
                continue
            earliest = lift-hold
            latest = land+hold-1
            while earliest > max(velocity_window, lift-search) and double[earliest-1]:
                earliest -= 1
            while latest < min(len(ids)-velocity_window-1, land+search) and double[latest+1]:
                latest += 1
            start, end = np.meshgrid(np.arange(earliest, lift-hold+1), np.arange(land+hold-1, latest+1))
            duration = (end-start)/hz
            distance = path[end]-path[start]
            turn = np.rad2deg(yaw[end]-yaw[start])
            near = np.abs(np.abs(turn)[..., None] - targets)
            error = near.min(-1)
            in_swing = np.rad2deg(yaw[land]-yaw[lift])
            allowed = db.end[ids[start]] >= ids[end]
            settled = np.abs(np.rad2deg(yaw[end]-yaw[end-hold+1])) <= 10.
            pivot = allowed & settled & (duration <= .85) & (distance <= .25) & (error <= 15.)
            pivot &= (in_swing*turn > 0.) & (abs(in_swing) >= .5*np.abs(turn))

            before = (xy[start]-xy[start-velocity_window]) * hz/velocity_window
            after = (xy[end+velocity_window]-xy[end]) * hz/velocity_window
            speed_before = np.linalg.norm(before, axis=-1)
            speed_after = np.linalg.norm(after, axis=-1)
            along = before / np.maximum(speed_before[..., None], 1e-6)
            opposite = (along*after).sum(axis=-1) / np.maximum(speed_after, 1e-6)
            reversal = allowed & (duration <= .85) & (speed_before >= .25) & (speed_after >= .25)
            reversal &= opposite <= np.cos(np.deg2rad(140.))
            for kind, mask, score in (
                ("pivot", pivot, error + 25.*distance + 12.*duration),
                ("direct_reverse", reversal & (np.abs(turn) <= 35.), 20.*(1.+opposite) + 12.*duration),
                ("moving_turnback", reversal & (np.abs(turn) >= 135.), 20.*(1.+opposite) + 12.*duration),
            ):
                selected = np.flatnonzero(mask)
                # Reject broad U-shaped travel even when its endpoint velocities are opposite.
                if kind != "pivot":
                    kept = []
                    for k in selected:
                        i, j = start.flat[k], end.flat[k]
                        dx = xy[i:j+1] - xy[i]
                        axis = along.reshape(-1, 2)[k]
                        cross = dx[:, 0]*axis[1] - dx[:, 1]*axis[0]
                        if np.abs(cross).max() <= .12:
                            kept.append(k)
                    selected = np.asarray(kept, dtype=int)
                if not len(selected):
                    continue
                k = selected[np.argmin(score.flat[selected])]
                i, j = int(start.flat[k]), int(end.flat[k])
                angle = float(turn.flat[k])
                target = float(targets[near.reshape(-1, len(targets))[k].argmin()]) if kind == "pivot" else None
                result.append(dict(
                    clip=name, kind=kind, direction=("left" if angle > 0. else "right") if target else None,
                    nominal_angle_deg=target, heading_change_deg=round(angle, 1),
                    start=i, lift=int(lift), land=int(land), end=j, frames=j-i+1,
                    swing_foot=("left", "right")[foot], duration_s=round(float(duration.flat[k]), 3),
                    root_path_m=round(float(distance.flat[k]), 3), support_drift_m=round(slip, 3),
                    travel_direction_change_deg=round(float(np.rad2deg(np.arccos(np.clip(opposite.flat[k], -1, 1)))), 1),
                    pre_speed_mps=round(float(speed_before.flat[k]), 3),
                    post_speed_mps=round(float(speed_after.flat[k]), 3),
                    score=round(float(score.flat[k] + 35.*slip), 3),
                ))
    return sorted(result, key=lambda row: row["score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contact-threshold", type=float, default=.5)
    args = parser.parse_args()
    if not 0. < args.contact_threshold < 1. or args.out.exists():
        parser.error("Use a contact threshold between 0 and 1 and a new output path")
    robot = Robot()
    db = Database.from_upstream_preview(robot, args.upstream, 60)
    rows = mine(db, robot, args.contact_threshold)
    counts = Counter(
        f"{r['direction']}_{r['nominal_angle_deg']:g}" if r["kind"] == "pivot" else r["kind"] for r in rows
    )
    payload = dict(source=str(args.upstream), fps=db.fps, contact_threshold=args.contact_threshold,
                   counts=dict(counts), candidates=rows)
    serialized = json.dumps(payload, indent=2)
    with args.out.open("x") as file:
        file.write(serialized + "\n")
    print(json.dumps(dict(counts), sort_keys=True))
    print(args.out)


if __name__ == "__main__":
    main()
