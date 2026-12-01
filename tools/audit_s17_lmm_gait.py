"""Isolate S17 gait loss on matched native motion, at 60 Hz and without a tracker."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from supermimic.acp.footstep.learned_motion import (
    BoundedHeadingCommand,
    LearnedPlayback,
)
from supermimic.acp.footstep.motion_codec import apply_decoded_pose
from supermimic.acp.footstep.motion_matching import (
    Robot,
    heading,
    rotate,
    upstream_clip_name,
    upstream_clips,
)
from supermimic.acp.footstep.native_search import NativePlayback
from supermimic.acp.footstep.play_lmm_tracker import OmnidirectionalSteering
from supermimic.acp.footstep.sole_clearance import PlatformSoleClearance
from tools.train_s17_teacher_projector import episode


def bouts(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int(np.sum(edges[:, 1] - edges[:, 0] >= 3))


def metrics(sole, poses):
    height, center = sole.measure(poses)
    yaw = heading(poses[:, 3:7])
    width = rotate(center[:, 0] - center[:, 1], -yaw)[:, 1]
    lift = height[:, 0] - height[:, 1]
    return (
        bouts(width < -0.02),
        bouts(lift > 0.03),
        bouts(lift < -0.03),
        round(100 * float(np.quantile(abs(lift), 0.95)), 1),
    )


def turn_metrics(sole, poses, sign):
    """Kinematic proxies over the first second of the turn, including the command frame."""
    poses = poses[:61]
    height, _ = sole.measure(poses)
    yaw = np.unwrap(heading(poses[:, 3:7]))
    progress = sign * np.rad2deg(yaw - yaw[0])
    local = rotate(poses[:, :2] - poses[0, :2], -yaw[0])
    # Find the first run of six intervals with motion back along the approach axis.
    backward = np.diff(local[:, 0]) * 60 < -0.1
    runs = np.flatnonzero(np.convolve(backward.astype(int), np.ones(6), "valid") == 6)
    result = {
        "yaw_half_deg": round(progress[30], 1),
        "yaw_one_deg": round(progress[60], 1),
        "lateral_cm": round(100 * np.max(abs(local[:, 1])), 1),
        "reverse_s": round(float(runs[0]) / 60, 2) if len(runs) else None,
        "forward_excursion_cm": round(100 * local[:, 0].max(), 1),
        "lift_cm": round(100 * np.max(abs(height[:, 0] - height[:, 1])), 1),
    }
    # A raised foot can already be in swing at command onset. Require three
    # high frames followed by three low frames to count its return.
    landings = []
    for foot in (0, 1):
        gap = height[:, foot] - height[:, 1 - foot]
        raised = False
        for t in range(2, len(gap)):
            if min(gap[t - 2 : t + 1]) > 0.03:
                raised = True
            if raised and max(gap[t - 2 : t + 1]) < 0.01:
                landings.append((t - 2, foot))
                break
    if landings:
        tick, foot = min(landings)
        result.update(
            first_return="LR"[foot],
            support_proxy="RL"[foot],
            return_s=round(tick / 60, 2),
            return_yaw_deg=round(progress[tick], 1),
        )
    else:
        result.update(first_return=None)
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in result.items()}


@torch.inference_mode()
def audit(args):
    torch.set_num_threads(1)
    robot = Robot()
    player = LearnedPlayback(args.lmm, robot)
    if player.fps != 60:
        raise ValueError("Native playback requires a 60 Hz codec")
    sole = PlatformSoleClearance()
    clips = [
        (upstream_clip_name(c), c["frames"])
        for c in upstream_clips(args.upstream_roban)
    ]
    cases = (
        ("forward", 1.5, 0.0),
        ("reverse", -0.8, 0.0),
        ("left", 0.0, 0.8),
        ("right", 0.0, -0.8),
        ("diagonal-L", 1.73, 1.73),
        ("diagonal-R", 1.73, -1.73),
        ("turn-L", 1.5, 0.0),
        ("turn-R", 1.5, 0.0),
    )
    cases = [(label, vx, vy, 120) for label, vx, vy in cases]
    if args.turns_only:
        cases = [
            (label, speed, 0.0, start)
            for speed in (0.8, 1.5)
            for start in (120, 132, 144)
            for label in ("turn-L", "turn-R")
        ]
    for label, vx, vy, start in cases:
        native = NativePlayback(*args.s17_search_library, robot, clips)
        drive = np.array([vx, vy, 0.0])
        # Two seconds to establish gait, four to score, a further second for
        # complete teacher lookaheads when encoding the end of the scored window.
        stop = start + 240
        angle = {"turn-L": np.pi, "turn-R": -np.pi}.get(label, 0.0)
        roots, teacher, plans, intents = [], [], [], []
        stick = OmnidirectionalSteering(0.72, 2.2, 2.8, 0.20)
        stick.reset(float(heading(native.pose[3:7])))
        try:
            for tick in range(stop + 61):
                roots.append(native.virtual_root())
                teacher.append(native.pose.copy())
                raw = float(heading(native.pose[3:7]))
                command, target = (
                    stick.replay_half_turn(vx, angle, tick == start, raw)
                    if angle
                    else (drive, None)
                )
                intents.append(
                    [*command, float(target is not None), target[1] if target else 0.0]
                )
                native.step(
                    command,
                    **({"heading_goal": target} if target else {"body_yaw": raw}),
                )
                plans.append(native.local_plan())
        finally:
            native.close()
        teacher = np.stack(teacher)
        intent = np.asarray(intents)
        queries, latent, _, _ = episode(
            robot,
            player,
            {"qpos": teacher, "intent": intent, "block": np.zeros(len(teacher))},
        )
        idx = torch.arange(start, stop)

        def decoded(states, reference=teacher[start:stop]):
            raw = states * player.stepper.std + player.stepper.mean
            pose, _ = player.codec.decode(
                raw[:, : player.feature_dim], raw[:, player.feature_dim :]
            )
            return apply_decoded_pose(robot, reference, pose)

        tracks = {"MM": teacher[start:stop], "codec": decoded(latent[idx])}
        for interval in (player.project_interval, len(idx)):
            blocks = []
            for offset in range(0, len(idx), interval):
                length = min(interval, len(idx) - offset)
                blocks.append(
                    player.stepper.rollout(latent[start + offset][None], length - 1)[0]
                )
            tracks[f"stepper/{interval}"] = decoded(torch.cat(blocks))

        # Give the Projector exact causal teacher observations and native future
        # query every 15 frames. This isolates proposals from rollout feedback.
        queries[:, 15:27] = (
            torch.as_tensor(np.stack(plans)).to(queries) * player.feature_scale[-12:]
        )
        period = player.project_interval
        proposals = player.projector(
            (queries[idx[::period]] - player.input_mean) / player.input_std
        )
        tracks["projector/MM-obs"] = decoded(
            player.stepper.rollout(proposals, period - 1).flatten(0, 1)[: len(idx)]
        )

        q = teacher[start]
        state = replace(
            player.seed_state,
            motion=latent[start],
            xy=q[:2].copy(),
            yaw=float(heading(q[3:7])),
            previous_command=drive.copy(),
            neutral_ticks=0,
            ticks_to_project=player.project_interval,
            virtual_root=torch.tensor(roots[start]).float()[None],
        )
        for name in ("LMM/MM-seed", "LMM/standing"):
            if name == "LMM/standing":
                player.state = player.seed_state
                player.advance_reference(drive, start)
                state = player.state
            stick.reset(state.yaw)
            poses = []
            for tick in idx.tolist():
                command = drive
                if angle:
                    command, target = stick.replay_half_turn(
                        vx, angle, tick == start, state.yaw
                    )
                    if target is not None:
                        command = BoundedHeadingCommand(
                            tuple(command[:2]), state.yaw + target[1], 2.8
                        )
                poses.append(player.pose_and_velocity(state)[0])
                state = player.step(state, command)
            tracks[name] = np.stack(poses)
        print(
            label,
            vx,
            start,
            "(crossings, left/right lifts, p95 sole height difference cm)",
            flush=True,
        )
        for name, poses in tracks.items():
            print(f"  {name:16s} {metrics(sole, poses)}", flush=True)
            if angle and name in ("MM", "LMM/standing", "LMM/MM-seed"):
                print("    turn", turn_metrics(sole, poses, np.sign(angle)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", required=True, type=Path)
    parser.add_argument("--s17-search-library", nargs=3, required=True, type=Path)
    parser.add_argument("--lmm", required=True, type=Path)
    parser.add_argument(
        "--turns-only",
        action="store_true",
        help="Sweep both half turns at two entry speeds and three command times",
    )
    audit(parser.parse_args())
