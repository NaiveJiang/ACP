"""Record the displayed C++ S17 teacher poses, paired with the commands that produced them."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from supermimic.acp.footstep.motion_matching import (
    Robot,
    heading,
    upstream_clip_name,
    upstream_clips,
)
from supermimic.acp.footstep.native_search import NativePlayback


def record(player, rng, maneuvers=False, stick_sweeps=False, speed_coverage=False):
    # Every episode covers both stick modes. Shuffle their order and durations
    # so held-out sequences approach each command from different gait phases.
    drives = [(0, 0, 0, 0), (0.7, 0, 0, 0), (2.2, 0, 0, 0), (-0.8, 0, 0, 0)]
    for sign in (-1, 1):
        drives.extend(
            (vx, sign * vy, sign * wz, sign * angle)
            for vx, vy, wz, angle in (
                (0, 0.48, 0, 0),
                (-0.01, 1.15, 0, 0),
                (1.56, 0.81, 0, 0),
                (1.73, 1.73, 0, 0),
                (-0.45, 0.58, 0, 0),
                (0.7, 0, 0.8, 0),
                (0, 0, 1.2, 0),
                (0.8, 0, 0, 180),
                (0, 0, 0, 90),
            )
        )
        radius = rng.uniform(0.5, 1.0)
        angle = rng.uniform(0.1, 1.45)
        drives.append(
            (
                2.2 * radius**2 * np.cos(angle),
                sign * 1.15 * radius**2 * np.sin(angle),
                0,
                0,
            )
        )
    rng.shuffle(drives)
    if maneuvers:
        # Keep the approach immediately before the finite turn. Shuffling single
        # commands would replace a running entry with an arbitrary stance.
        pairs = []
        for speed in (0.8, 1.5, 2.2):
            for sign in (-1, 1):
                for degrees in (rng.uniform(70.0, 140.0), 180.0):
                    pairs.append([(speed, 0, 0, 0), (speed, 0, 0, sign * degrees)])
        for sign in (-1, 1):
            for speed in (0.6, 1.15):
                pairs.append(
                    [(0.0, sign * speed, 0.0, 0.0), (1.56, sign * 0.81, 0.0, 0.0)]
                )
                pairs.append(
                    [(1.56, sign * 0.81, 0.0, 0.0), (0.0, sign * speed, 0.0, 0.0)]
                )
        rng.shuffle(pairs)
        drives.extend(command for pair in pairs for command in pair)
    if speed_coverage:
        # Sample each speed band and each body-frame direction in every episode.
        # Random holds and approaches vary the support phase at a stick change.
        sequences = []
        for band in range(4):

            def magnitude(limit):
                return limit * rng.uniform(0.1 + 0.225 * band, 0.325 + 0.225 * band)

            reverse = (-magnitude(0.8), 0, 0, 0)
            forward = (magnitude(2.2), 0, 0, 0)
            sequences.append([forward, reverse, (0, 0, 0, 0), reverse])
            for side in (-1, 1):
                lateral = (0, side * magnitude(1.15), 0, 0)
                theta = rng.uniform(np.pi / 12, 5 * np.pi / 12)
                radius = magnitude(1.0)
                for sign, limit in ((1, 2.2), (-1, 0.8)):
                    diagonal = (
                        sign * limit * radius * np.cos(theta),
                        side * 1.15 * radius * np.sin(theta),
                        0,
                        0,
                    )
                    sequences.append(
                        [diagonal, lateral, (0, -lateral[1], 0, 0), reverse]
                    )
        rng.shuffle(sequences)
        drives.extend(command for sequence in sequences for command in sequence)
    records = []
    facing = previous = float(heading(player.pose[3:7]))
    for block, (vx, vy, wz, degrees) in enumerate([(0, 0, 0, 0), *drives]):
        goal = None
        for _ in range(rng.integers(170, 265)):
            raw = float(heading(player.pose[3:7]))
            facing += math.remainder(raw - previous, math.tau)
            previous = raw
            if goal is None:
                goal = facing + math.radians(degrees)
            error = goal - facing if degrees else 0.0
            # The query at t sees the pose before the command is applied.
            records.append(
                (player.pose.copy(), (vx, vy, wz, bool(degrees), error), block)
            )
            kwargs = dict(heading_goal=(raw, error)) if degrees else dict(body_yaw=raw)
            player.step((vx, vy, wz), **kwargs)
    if stick_sweeps:
        # Include gradual and abrupt changes at arbitrary phases, then hold
        # the final stick position so it has a full future prediction label.
        previous_cmd = np.array((vx, vy, wz))
        for cycle in range(24):
            theta = rng.uniform(-np.pi, np.pi)
            radius = rng.uniform(0.25, 1.0)
            forward = np.cos(theta)
            target = np.array(
                (
                    (2.2 if forward >= 0 else 0.8) * forward * radius,
                    1.15 * np.sin(theta) * radius,
                    rng.uniform(-1.2, 1.2),
                )
            )
            ramp = rng.integers(8, 45) if cycle % 2 else 0
            for command in np.linspace(previous_cmd, target, ramp + 1)[1:]:
                block += 1
                raw = float(heading(player.pose[3:7]))
                records.append((player.pose.copy(), (*command, False, 0.0), block))
                player.step(command, body_yaw=raw)
            block += 1
            for _ in range(rng.integers(145, 235)):
                raw = float(heading(player.pose[3:7]))
                records.append((player.pose.copy(), (*target, False, 0.0), block))
                player.step(target, body_yaw=raw)
            previous_cmd = target
    return dict(zip(("qpos", "intent", "block"), map(np.asarray, zip(*records))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--s17-search-library", nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--maneuvers",
        action="store_true",
        help="Add paired approach, reversal and strafe commands",
    )
    parser.add_argument(
        "--stick-sweeps",
        action="store_true",
        help="Append randomized stick velocities with ramps and abrupt changes",
    )
    parser.add_argument(
        "--speed-coverage",
        action="store_true",
        help="Stratify straight, lateral and diagonal speeds and reversal approaches",
    )
    args = parser.parse_args()
    if args.out.exists() or args.episodes < 3:
        parser.error("Use a new output directory and at least three episodes")
    robot = Robot()
    clips = [
        (upstream_clip_name(c), c["frames"])
        for c in upstream_clips(args.upstream_roban)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "data"
        out.mkdir()
        episodes = []
        for index, seed in enumerate(
            np.random.SeedSequence(args.seed).spawn(args.episodes)
        ):
            player = NativePlayback(*args.s17_search_library, robot, clips)
            try:
                data = record(
                    player,
                    np.random.default_rng(seed),
                    args.maneuvers,
                    args.stick_sweeps,
                    args.speed_coverage,
                )
            finally:
                player.close()
            name = f"episode_{index:03d}.npz"
            np.savez_compressed(out / name, **data)
            episodes.append(
                dict(
                    file=name,
                    frames=len(data["qpos"]),
                    validation=index >= args.episodes - max(1, args.episodes // 5),
                )
            )
        (out / "manifest.json").write_text(
            json.dumps(
                dict(
                    format="s17_native_projector_v1",
                    fps=60,
                    joints=robot.joints,
                    library=str(args.upstream_roban),
                    seed=args.seed,
                    maneuvers=args.maneuvers,
                    stick_sweeps=args.stick_sweeps,
                    speed_coverage=args.speed_coverage,
                    episodes=episodes,
                ),
                indent=2,
            )
            + "\n"
        )
        out.rename(args.out)
    print(
        f"Recorded {len(episodes)} episodes, {sum(e['frames'] for e in episodes)} frames in {args.out}"
    )


if __name__ == "__main__":
    main()
