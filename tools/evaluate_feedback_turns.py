"""Evaluate learned feedback LMM turns with measured S17 feet in MuJoCo."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from supermimic.acp.frax_rollout import pose_velocity
from supermimic.acp.footstep.continuous_motion import ContinuousPlayback
from supermimic.acp.footstep.learned_motion import BoundedHeadingCommand
from supermimic.acp.footstep.motion_matching import FOOT_OFFSET, Robot
from supermimic.acp.footstep.play_lmm_tracker import body_yaw, load_tracker
from supermimic.acp.footstep.sole_clearance import SoleClearance
from supermimic.acp.mdp import unflatten_state
from supermimic.acp.motion import CONTROL_DT


def swing_landings(height):
    events = []
    for foot, column in enumerate(height.T):
        high = column >= .012
        high[1:-1] |= high[:-2] & high[2:]
        change = np.diff(np.r_[False, high, False].astype(int))
        for start, end in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1), strict=True):
            if end < len(high)-2 and end-start >= 4 and column[start:end].max() >= .022:
                if (~high[end:end+3]).all():
                    events.append((int(start), int(end), foot, float(column[start:end].max())))
    return sorted(events)


@torch.inference_mode()
def test(tracker, clearance, degrees, seconds):
    planner = tracker.reset()
    history = None
    yaw, xy, foot, heights = [], [], [], []
    failure = None
    bodies = [clearance.model.body(f"leg_{side}6_link").id for side in "lr"]
    turn_start = round(.5/CONTROL_DT)
    command = np.zeros(3)
    for frame in range(round(seconds/CONTROL_DT)):
        state = tracker.env.state()
        if degrees and frame == turn_start:
            facing = planner.yaw if planner.yaw is not None else body_yaw(state)
            command = BoundedHeadingCommand((0., 0.), facing+math.radians(degrees), 2.8)
        try:
            window = planner.plan(command, measured_state=state)
            ContinuousPlayback.check_window(window)
        except (RuntimeError, ValueError) as exc:
            failure = str(exc)
            break
        proprio = tracker.env.observe()[:, None]
        history = (proprio.expand(-1, tracker.policy.hist, -1) if history is None
                   else torch.cat((history[:, 1:], proprio), dim=1))
        goal, target = tracker.command(state, window)
        result = tracker.step(tracker.policy(history, goal), target)
        measured = unflatten_state(result["s1"])
        pose, _ = pose_velocity(measured)
        heights.append(clearance.heights(pose[0]))
        yaw.append(body_yaw(measured))
        xy.append(pose[0, :2].copy())
        model = clearance.data
        feet = model.xpos[bodies] + model.xmat[bodies].reshape(2, 3, 3) @ FOOT_OFFSET
        foot.append(feet[:, :2])
        if bool(result["term"][0]):
            failure = "tracker terminated"
            break
    n = len(yaw)
    begin = min(turn_start, n-1) if degrees else 0
    if n < 2:
        return dict(degrees=degrees, frames=n, failure=failure)
    yaw = np.unwrap(yaw)
    yaw = np.rad2deg(yaw - yaw[begin])
    relative = yaw[begin:]
    within = np.flatnonzero(abs(relative-degrees) <= 8.)
    reached = begin+int(within[0]) if len(within) else None
    touchdown = swing_landings(np.asarray(heights)[begin:])
    points = np.asarray(foot)[begin:]
    low = np.asarray(heights)[begin:] <= .012
    slides = (np.linalg.norm(np.diff(points,axis=0),axis=-1)*(low[1:]&low[:-1])).sum(0)
    landed = [dict(foot=("left","right")[side], time_s=round(end*CONTROL_DT, 2), clearance_cm=round(peak*100,1))
              for start, end, side, peak in touchdown]
    first_only = False
    support_drift = None
    if len(touchdown) == 1:
        start, end, side, _ = touchdown[0]
        support = points[max(0, start-1):end+1, 1-side]
        support_drift = float(np.linalg.norm(support-support[0], axis=-1).max())
        first_only = bool(reached is not None and reached-begin <= end+round(.20/CONTROL_DT)
                          and low[start:end, 1-side].mean() >= .85 and support_drift <= .06)
    displacement = float(np.linalg.norm(np.asarray(xy)[-1]-np.asarray(xy)[begin]))
    return dict(degrees=degrees, frames=n, failure=failure, actual_yaw_deg=round(float(relative[-1]),1),
                final_heading_error_deg=round(float(abs(relative[-1]-degrees)),1),
                touchdown=landed, within_8_deg_s=None if reached is None else round((reached-begin)*CONTROL_DT,2),
                supported_single_step=bool(failure is None and first_only and degrees != 0
                                           and abs(relative[-1]-degrees) <= 8. and displacement <= .25),
                support_drift_cm=None if support_drift is None else round(support_drift*100., 1),
                root_displacement_cm=round(displacement*100,1),
                cumulative_low_foot_travel_cm=np.round(slides*100,1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmm", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--angles", type=float, nargs="+", default=[0., 60., 90., -90., 180.])
    parser.add_argument("--seconds", type=float, default=3.5)
    parser.add_argument("--imagined", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.seconds <= .5:
        parser.error("The test must be longer than the standing lead-in")
    torch.set_num_threads(2)
    tracker = load_tracker(args.controller, args.lmm, args.device, True, root_reference="body-heading",
                           imagined_lmm=args.imagined)
    clearance = SoleClearance(Robot())
    for angle in args.angles:
        print(json.dumps(test(tracker, clearance, angle, args.seconds)), flush=True)


if __name__ == "__main__":
    main()
