"""Add upstream rapid turns and planted pivots to a Frax full-body training library."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from supermimic.acp.footstep.motion_matching import Database, Robot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    files = sorted(base.glob("*/*_motion.npz"))
    if out.exists() or not files or base in out.parents:
        parser.error("Use an existing base library and a new, separate output directory")
    robot = Robot()
    fps = float(json.loads((args.upstream_roban / "metadata.json").read_text())["sample_hz"])
    columns = np.r_[np.arange(robot.root, robot.root + 7), robot.joint_qpos]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        library = Path(tmp) / "library"
        target = library / "upstream_turns"
        target.mkdir(parents=True)
        for group in sorted({path.parent for path in files}):
            (library / group.name).symlink_to(os.path.relpath(group, out), target_is_directory=True)
        for case in ("walk", "walk_mirror", "pivot_6663", "pivot_6663_mirror",
                     "pivot_6713", "pivot_6713_mirror"):
            database = Database.from_upstream_preview(robot, args.upstream_roban, fps,
                                                      case=case, high_step_running=False)
            poses = database.pose[:, columns]
            # Enter the same reversal from different gait phases and with different lead-ins.
            windows = [(138, 153), (143, 153), (146, 153)] if case.startswith("walk") else [(0, None)]
            for start, stop in windows:
                if stop is not None and stop * fps >= len(poses):
                    raise ValueError(f"{case} does not contain the requested turn")
                frames = poses[round(start * fps):None if stop is None else round(stop * fps) + 1]
                key = case if stop is None else f"{case}_{start}_{stop}"
                np.savez(target / f"{key}_motion.npz", joint_pos=frames.astype(np.float32),
                         joint_names=np.array(robot.joints), fps=np.float32(fps), robot_id=np.array("roban"))
                np.save(target / f"{key}_terrain.npy", np.empty((0, 1, 10), dtype=np.float32))
        added = len(list(target.glob("*_motion.npz")))
        library.rename(out)
    print(f"{out}: {len(files)} base clips + {added} turn clips")


if __name__ == "__main__":
    main()
