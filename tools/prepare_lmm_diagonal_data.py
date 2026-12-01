"""Record steady diagonal motion from the S17 matcher for LMM supervision."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from supermimic.acp.footstep.motion_matching import Robot, heading, upstream_clip_name, upstream_manifest
from supermimic.acp.footstep.native_search import NativePlayback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--s17-search-library", nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-lateral", action="store_true",
                        help="Also record normal and fast pure crossover walking on both sides")
    args = parser.parse_args()
    if args.out.exists() or args.upstream_roban.resolve() in args.out.resolve().parents:
        parser.error("Choose a new directory outside the input library")
    manifest = upstream_manifest(args.upstream_roban)
    clips = manifest["clips"]
    catalogue = [(upstream_clip_name(c), c["frames"]) for c in clips]
    targets = {c.get("direction"): c for c in clips if c.get("purpose") == "crossover"}
    robot = Robot()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        library = Path(temp)/"library"
        shutil.copytree(args.upstream_roban, library)
        drives = [("fast_forward_", 1.73, 1.73)]
        if args.include_lateral:
            drives.extend([("", 0., .48), ("fast_", 0., 1.15)])
        for prefix, vx, vy in drives:
            for side, sign in (("left", 1), ("right", -1)):
                clip = targets[prefix + side]
                expected = upstream_clip_name(clip)
                player = NativePlayback(*args.s17_search_library, robot, catalogue)
                poses, frames = [], []
                command = [vx, sign * vy, 0.]
                offset = sum(count for name, count in catalogue[:catalogue.index((expected, clip["frames"]))])
                try:
                    for tick in range(1020):
                        player.step(command, body_yaw=float(heading(player.pose[3:7])))
                        if tick >= 120:
                            if player.clip_name != expected:
                                raise ValueError(f"Unexpected crossover match: {player.clip_name}")
                            poses.append(player.pose.copy())
                            frames.append(player.frame - offset)
                finally:
                    player.close()
                labels = library/"reference"/(clip["case"] + "_labels.npz")
                with np.load(labels) as original:
                    rows = original["source_row"][frames]
                np.savez_compressed(labels, qpos=np.array(poses), source_row=rows)
                clip.update(frames=len(poses), teacher_body_command=command, teacher="s17_body_velocity")
        (library/"reference"/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        library.rename(args.out)


if __name__ == "__main__":
    main()
