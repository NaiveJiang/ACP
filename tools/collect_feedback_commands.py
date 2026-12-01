"""Collect measured-state and command-aligned supervision from a fixed S17 tracker."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from supermimic.acp.frax_rollout import pose_velocity
from supermimic.acp.footstep.feedback_lmm import encode_window
from supermimic.acp.footstep.learned_motion import BoundedHeadingCommand, checksum
from supermimic.acp.footstep.motion_matching import Robot, heading
from supermimic.acp.footstep.play_lmm_tracker import body_yaw, load_tracker
from supermimic.acp.footstep.reference_planner import ReferencePlanner
from supermimic.acp.motion import CONTROL_DT


SCHEDULES = (
    ("idle_train", 6., ((0., 0.),)),
    ("walk_slow", 6., ((0., 0.), (.8, .35), (3., 0.))),
    ("walk_medium", 6., ((0., 0.), (.8, .65), (3.5, 0.))),
    ("backward", 6., ((0., 0.), (.8, -.30), (3.5, 0.))),
    ("held_idle", 5., ((0., 0.),)),
    ("held_walk", 6., ((0., 0.), (1., .48), (3.9, 0.))),
)
PIVOTS = (
    ("pivot_left_60", 4., ((0., 0.), (.5, 0., 60.), (2.7, 0.))),
    ("pivot_right_90", 4., ((0., 0.), (.5, 0., -90.), (2.7, 0.))),
    ("pivot_left_105", 4., ((0., 0.), (.5, 0., 105.), (2.9, 0.))),
    ("pivot_right_150", 4., ((0., 0.), (.5, 0., -150.), (3.1, 0.))),
    ("held_pivot_left_75", 4., ((0., 0.), (.5, 0., 75.), (3., 0.))),
    ("held_pivot_right_120", 4., ((0., 0.), (.5, 0., -120.), (3., 0.))),
)


@torch.inference_mode()
def record(tracker, seconds, schedule, guide=None):
    planner = tracker.reset()
    if guide is not None:
        planner = ReferencePlanner(guide, offsets=tracker.task.cfg.offsets)
    history = None
    current_yaw = None
    capture = []
    flags = {round(t/CONTROL_DT): (vx, angle) for t, vx, *angle in schedule}
    for tick in range(round(seconds/CONTROL_DT)):
        state = tracker.env.state()
        measured = body_yaw(state)
        current_yaw = (measured if current_yaw is None
                       else current_yaw + math.remainder(measured-current_yaw, math.tau))
        if tick in flags:
            vx, angle = flags[tick]
            command = (BoundedHeadingCommand((vx, 0.), current_yaw+math.radians(angle[0]), 2.8)
                       if angle else np.array([vx, 0., 0.]))
        if isinstance(command, BoundedHeadingCommand):
            _, error = command.resolve(current_yaw)
            requested = np.array([*command.drive, 0., error/math.pi, 1.])
        else:
            requested = np.r_[command, 0., 0.]
        fields = planner.plan(command)
        obs = tracker.env.observe()
        history = obs[:, None].expand(-1, tracker.policy.hist, -1) if history is None else torch.cat(
            (history[:, 1:], obs[:, None]), dim=1
        )
        goal, window = tracker.command(state, fields)
        # The planner uses a zeroed root position in the body-heading tracker buffer.
        # Encode the absolute planned position from the original window instead.
        reference = tuple(torch.as_tensor(a, device=obs.device, dtype=obs.dtype)[None] for a in fields.components())
        target = encode_window(state, reference)[0].cpu().numpy()
        qpos, qvel = pose_velocity(state)
        matrix = reference[1][0, 0]
        w_local = matrix.T @ reference[3][0, 0]
        ref_vel = torch.cat((reference[2][0, 0], w_local, reference[5][0, 0])).cpu().numpy()
        capture.append((qpos[0], qvel[0], fields.current_pose, ref_vel,
                        obs[0].cpu().numpy(), tracker.env.a_prev[0].cpu().numpy().copy(),
                        target, requested))
        result = tracker.step(tracker.policy(history, goal), window)
        if bool(result["term"][0] | ~result["valid"][0]):
            break
    if len(capture) < 60:
        raise RuntimeError("Teacher failed before producing a usable command-aligned sequence")
    names = ("qpos", "qvel", "reference_qpos", "reference_qvel",
             "observation", "previous_action", "target", "command")
    return {name: np.stack(values).astype(np.float32) for name, values in zip(names, zip(*capture), strict=True)}


class RecordedGuide:
    """Supply real retargeted frames at their original time scale."""
    fps = round(1/CONTROL_DT)

    def __init__(self, robot, poses):
        self.robot, self.poses, self.tick = robot, poses, 0

    def advance_reference(self, command, steps):
        self.tick += steps

    def forecast_reference(self, command, steps):
        rows = np.minimum(self.tick+np.arange(steps+1), len(self.poses)-1)
        return self.poses[rows]


def lafan_options(source, candidates, ranks):
    from tools.find_lafan_pivots import poses_for
    from tools.motion_matching_reference import interpolate

    information = json.loads(candidates.read_text())["candidates"]
    robot = Robot()
    for rank in ranks:
        if not 1 <= rank <= len(information):
            raise ValueError(f"Invalid candidate rank {rank}")
        entry = information[rank-1]
        if entry.get("kind") != "pivot":
            raise ValueError("This collector expects a low-speed single-step pivot")
        poses, fps = poses_for(source/entry["clip"], robot)
        start, end = entry["start"], entry["end"]
        first = max(0, start-round(.40*fps))
        before = (start-first)/fps
        clip = poses[first:end+1]
        source_yaw = heading(clip[..., robot.root+3:robot.root+7])
        achieved = math.degrees(float(np.unwrap(source_yaw)[-1]-np.unwrap(source_yaw)[start-first]))
        origin = clip[0].copy()
        origin[robot.root:robot.root+2] = 0.
        origin[robot.root+3:robot.root+7] = [1., 0., 0., 0.]
        yaw, shift = robot.align(clip[0], origin)
        clip = np.stack([robot.apply_alignment(pose, yaw, shift) for pose in clip])
        grid = np.arange(round((len(clip)-1)*RecordedGuide.fps/fps)+1)*fps/RecordedGuide.fps
        guide = RecordedGuide(robot, interpolate(clip, grid.clip(0, len(clip)-1), robot.root))
        settled = len(guide.poses)/guide.fps
        schedule = ((0., 0.), (max(CONTROL_DT, before), 0., achieved), (settled+.25, 0.))
        yield f"lafan_single_step_{rank}", settled+2., schedule, guide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmm", "controller", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pivots-only", action="store_true")
    mode.add_argument("--lafan-pivots", type=Path)
    parser.add_argument("--lafan-data", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+", default=(15, 37, 40, 119))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    if args.lafan_pivots and not args.lafan_data:
        parser.error("--lafan-pivots requires --lafan-data")
    torch.set_num_threads(2)
    teacher = load_tracker(args.controller, args.lmm, "cuda:0", True, root_reference="body-heading")
    args.out.mkdir(parents=True)
    episodes = []
    if args.lafan_pivots:
        programs = lafan_options(args.lafan_data, args.lafan_pivots, args.ranks)
    else:
        programs = ((*program, None) for program in (PIVOTS if args.pivots_only else SCHEDULES))
    for name, duration, schedule, guide in programs:
        arrays = record(teacher, duration, schedule, guide)
        np.savez_compressed(args.out/(name+".npz"), **arrays)
        episodes.append(dict(file=name+".npz", held=name.startswith("held_"),
                             single_step=guide is not None, frames=len(arrays["qpos"])))
        print(name, episodes[-1]["frames"], flush=True)
    (args.out/"manifest.json").write_text(json.dumps(dict(controller_sha256=checksum(args.controller),
                                                        offsets=teacher.task.cfg.offsets,
                                                        episodes=episodes), indent=2)+"\n")


if __name__ == "__main__":
    main()
