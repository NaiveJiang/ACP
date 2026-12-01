"""Find alternating-foot, low-travel pivots in the complete Frax S17 LaFAN1 set."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from supermimic.acp.footstep.motion_matching import FOOT_OFFSET, Robot, heading
from supermimic.acp.footstep.sole_clearance import SoleClearance


def poses_for(path, robot):
    with np.load(path, allow_pickle=False) as data:
        pose, names, fps = data["joint_pos"], data["joint_names"].tolist(), float(data["fps"])
    if (pose.shape != (len(pose), len(names)+7) or set(names) != set(robot.joints)
            or not np.isfinite(pose).all() or fps <= 0.):
        raise ValueError(f"Invalid Frax motion {path}")
    out = np.repeat(robot.model.qpos0[None], len(pose), axis=0)
    out[:, robot.root:robot.root+7] = pose[:, :7]
    out[:, robot.joint_qpos] = pose[:, [7+names.index(name) for name in robot.joints]]
    return out, fps


def turning_region(xy, yaw, fps, *, moving=False):
    path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=-1))]
    active = np.zeros(len(yaw)+1, dtype=int)
    padding = round(.5*fps)
    for seconds in (.45, .8, 1.2, 1.65):
        width = round(seconds*fps)
        if len(yaw) <= width:
            continue
        yaw_change = np.abs(yaw[width:]-yaw[:-width]) >= np.deg2rad(30.)
        if not moving:
            yaw_change &= (path[width:]-path[:-width] <= .40)
        ids = np.flatnonzero(yaw_change)
        np.add.at(active, np.maximum(0, ids-padding), 1)
        np.add.at(active, np.minimum(len(yaw), ids+width+padding+1), -1)
    return path, np.flatnonzero(active[:-1].cumsum() > 0)


def swing_events(floor, fps):
    events = []
    enough = max(2, round(.07*fps))
    for foot in (0, 1):
        airborne = floor[:, foot] >= .012
        # A single noisy sample should not split a visibly continuous swing.
        airborne[1:-1] |= airborne[:-2] & airborne[2:] & np.isfinite(floor[1:-1, foot])
        boundaries = np.diff(np.r_[False, airborne, False].astype(int))
        for start, end in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1), strict=True):
            if enough <= end-start <= round(.75*fps) and floor[start:end, foot].max() >= .022:
                events.append((int(start), int(end), foot))
    return sorted(events)


def measure_turn_region(poses, fps, robot, clearance, *, moving=False):
    columns = poses[:, robot.root:robot.root+7]
    xy = columns[:, :2]
    yaw = np.unwrap(heading(columns[:, 3:7]))
    path, candidates = turning_region(xy, yaw, fps, moving=moving)
    floor = np.full((len(poses), 2), np.nan)
    centers = np.full((len(poses), 2, 2), np.nan)
    for i in candidates:
        floor[i] = clearance.heights(poses[i])
        data, ids = clearance.data, robot.feet
        feet = data.xpos[ids] + data.xmat[ids].reshape(2, 3, 3) @ FOOT_OFFSET
        centers[i] = feet[:, :2]
    return columns, xy, yaw, path, floor, centers


def search_clip(poses, fps, robot, clearance):
    columns, xy, yaw, path, floor, centers = measure_turn_region(poses, fps, robot, clearance)
    events = swing_events(floor, fps)
    margin = max(2, round(.10*fps))
    speed_window = max(2, round(.16*fps))
    rows = []
    for first, second in zip(events, events[1:]):
        a, b, foot = first
        c, d, other = second
        if other == foot or not 0 <= c-b <= round(.35*fps):
            continue
        start, end = a-margin, d+margin
        if start < speed_window or end+speed_window >= len(poses) or (end-start)/fps > 1.65:
            continue
        z = floor[start:end+1]
        if not np.isfinite(z).all() or z.min() < -.018:
            continue
        if (z[:margin] > .018).any() or (z[-margin:] > .018).any():
            continue
        upright = 1.-2.*np.square(columns[start:end+1, 4:6]).sum(axis=-1)
        if upright.min() < .89 or columns[start:end+1, 2].min() < .68:
            continue
        turn = float(np.rad2deg(yaw[end]-yaw[start]))
        part = float(np.rad2deg(yaw[b]-yaw[a-1]))
        if abs(turn) < 32. or abs(turn) > 185. or part*np.sign(turn) < 16.:
            continue
        distance = float(path[end]-path[start])
        if distance > .33:
            continue
        incoming = float(np.linalg.norm(xy[start]-xy[start-speed_window])*fps/speed_window)
        outgoing = float(np.linalg.norm(xy[end+speed_window]-xy[end])*fps/speed_window)
        if max(incoming, outgoing) > .42:
            continue
        lift = []
        slip = []
        for s, e, f in (first, second):
            support = floor[s:e, 1-f]
            if (support <= .018).mean() < .85:
                break
            lift.append(float(floor[s:e, f].max()))
            base = centers[s-1:e+1, 1-f]
            slip.append(float(np.linalg.norm(base-base[0], axis=-1).max()))
        if len(slip) < 2 or max(slip) > .070:
            continue
        score = .8*distance + 1.5*sum(slip) + .12*(incoming+outgoing) - .9*min(lift)
        rows.append(dict(
            start=start, end=end, duration_s=round((end-start)/fps, 3),
            yaw_deg=round(turn, 1), first_step_yaw_deg=round(part, 1),
            feet=[("left", "right")[f] for f in (foot, other)],
            takeoff_frames=[a, c], touchdown_frames=[b, d],
            lift_cm=[round(100*h, 2) for h in lift], support_drift_cm=[round(100*h, 2) for h in slip],
            root_path_cm=round(100*distance, 2), start_speed_mps=round(incoming, 3),
            end_speed_mps=round(outgoing, 3), max_penetration_cm=round(100*max(0., -z.min()), 2),
            score=round(score, 5),
        ))
    return rows


def single_step_turns(poses, fps, robot, clearance):
    columns, xy, yaw, path, floor, centers = measure_turn_region(poses, fps, robot, clearance, moving=True)
    events = swing_events(floor, fps)
    landed = sorted(events, key=lambda event: event[1])
    landings = np.array([event[1] for event in landed], dtype=int)
    margin = max(2, round(.10*fps))
    speed_window = max(2, round(.16*fps))
    rows = []
    for takeoff, land, foot in events:
        previous = np.searchsorted(landings, land, side="left")-1
        # For a moving turn, measure between two consecutive opposite-foot
        # contacts. The final contact is the single new landing in the turn.
        prior_contact = landed[previous] if previous >= 0 else None
        intervals = [("pivot", takeoff-margin, land+margin)]
        if prior_contact is not None and prior_contact[2] != foot:
            intervals.append(("moving_turn", prior_contact[1], land))
        for kind, start, end in intervals:
            if start < speed_window or end+speed_window >= len(poses) or not 0 < (end-start)/fps <= 1.:
                continue
            z = floor[start:end+1]
            upright = 1.-2.*np.square(columns[start:end+1, 4:6]).sum(axis=-1)
            if not np.isfinite(z).all() or z.min() < -.018 or upright.min() < .87:
                continue
            direction = float(np.rad2deg(yaw[end]-yaw[start]))
            if abs(direction) < 32.:
                continue
            distance = float(path[end]-path[start])
            before = (xy[start]-xy[start-speed_window])*fps/speed_window
            after = (xy[end+speed_window]-xy[end])*fps/speed_window
            incoming, outgoing = map(float, (np.linalg.norm(before), np.linalg.norm(after)))
            support = z[:, 1-foot] <= .018
            support_xy = centers[start:end+1, 1-foot][support]
            if not len(support_xy):
                continue
            drift = float(np.linalg.norm(support_xy-support_xy[0], axis=-1).max())
            travel_angle = None
            if kind == "pivot":
                exact_stance = floor[takeoff:land, 1-foot] <= .018
                swing_angle = float(np.rad2deg(yaw[land]-yaw[takeoff-1]))
                # Double support before and after the swing and no support-foot flight.
                if (not exact_stance.all() or (z[:margin] > .018).any() or (z[-margin:] > .018).any()
                        or max(incoming, outgoing) > .42 or distance > .25 or drift > .065
                        or swing_angle*np.sign(direction) < .65*abs(direction)):
                    continue
            else:
                if min(incoming, outgoing) < .35 or support.mean() < .32 or drift > .11:
                    continue
                cross = before[0]*after[1] - before[1]*after[0]
                travel_angle = float(np.rad2deg(np.arctan2(cross, before@after)))
                if (abs(travel_angle) < max(24., .55*abs(direction))
                        or (travel_angle*direction < 0. and abs(travel_angle) < 155.)):
                    continue
                flight = ((z > .018).all(axis=1)).any()
                kind = "run_turn" if flight and (incoming+outgoing)/2. >= 1.35 else "walk_turn"
            rows.append(dict(
                kind=kind, start=start, end=end, duration_s=round((end-start)/fps, 3),
                yaw_deg=round(direction, 1), takeoff_frames=[takeoff], touchdown_frames=[land],
                feet=[("left", "right")[foot]], lift_cm=[round(100*float(floor[takeoff:land, foot].max()), 2)],
                support_drift_cm=[round(100*drift, 2)], root_path_cm=round(100*distance, 2),
                start_speed_mps=round(incoming, 3), end_speed_mps=round(outgoing, 3),
                travel_heading_change_deg=None if travel_angle is None else round(travel_angle, 1),
            ))
    return rows


def view(dataset, robot, candidate):
    from supermimic.acp.reference_viewer import ReferenceViewer

    poses, fps = poses_for(dataset/candidate["clip"], robot)
    first = max(0, candidate["start"]-round(.35*fps))
    last = min(len(poses), candidate["end"]+round(.45*fps)+1)
    motion = poses[first:last]
    target = motion[0].copy()
    target[robot.root:robot.root+2] = 0.
    target[robot.root+3:robot.root+7] = [1., 0., 0., 0.]
    yaw, shift = robot.align(motion[0], target)
    with ReferenceViewer(None, np.empty((0, 8)), reference_only=True) as viewer:
        viewer.viewer.set_texts((None, None, Path(candidate["clip"]).name,
                                 f"{candidate['yaw_deg']:+g} deg | half speed | Space: pause"))
        while viewer.viewer.is_running():
            for index, pose in enumerate(motion):
                if not viewer.show_pose(robot.apply_alignment(pose, yaw, shift), index/fps):
                    return
                time.sleep(max(0., 2./fps-.02))
            time.sleep(.28)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", choices=(1, 2), type=int, default=2)
    parser.add_argument("--view", type=int, metavar="RANK", help="Loop a saved candidate (rank starts at 1)")
    args = parser.parse_args()
    robot = Robot()
    if args.view is not None:
        results = json.loads(args.out.read_text())["candidates"]
        if not 1 <= args.view <= len(results):
            parser.error(f"Choose a rank between 1 and {len(results)}")
        print(json.dumps(results[args.view-1]), flush=True)
        view(args.data, robot, results[args.view-1])
        return
    if args.out.exists():
        parser.error("Use a new output path")
    manifest = json.loads((args.data/"manifest.json").read_text())
    clearance = SoleClearance(robot)
    search = single_step_turns if args.steps == 1 else search_clip
    gathered = []
    frames = 0
    for entry in manifest["clips"]:
        poses, fps = poses_for(args.data/entry["clip"], robot)
        frames += len(poses)
        rows = search(poses, fps, robot, clearance)
        gathered.extend(dict(clip=entry["clip"], fps=fps, **row) for row in rows)
    if args.steps == 1:
        gathered.sort(key=lambda row: -abs(row["yaw_deg"]))
    else:
        gathered.sort(key=lambda row: row["score"])
    payload = dict(data=str(args.data), steps=args.steps, clips=len(manifest["clips"]),
                   frames=frames, candidates=gathered)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")
    print(f"{len(gathered)} matches in {payload['clips']} clips and {frames} frames", flush=True)
    print(args.out)


if __name__ == "__main__":
    main()
