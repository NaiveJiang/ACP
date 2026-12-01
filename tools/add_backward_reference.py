"""Add measured straight backpedals from Frax locomotion takes to a new LMM library."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from supermimic.acp.footstep.motion_matching import Robot, heading, rotate, upstream_manifest
from supermimic.acp.footstep.s17_alignment import Mirror
from tools.motion_matching_reference import interpolate


def segments(q, fps):
    width = 2 * round(.2 * fps)
    half = width // 2
    yaw = np.unwrap(heading(q[:, 3:7]))
    velocity = rotate((q[width:, :2]-q[:-width, :2])*fps/width, -yaw[half:-half])
    rate = (yaw[width:]-yaw[:-width])*fps/width
    straight = (velocity[:, 0] < -.2) & (abs(velocity[:, 1]) < .2) & (abs(rate) < .35)
    edges = np.diff(np.r_[False, straight, False].astype(int))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if b-a >= fps:
            # Include the two half-windows used to measure the first and last speeds.
            yield a, b+width, float(np.median(velocity[a:b, 0])), (b-a)/fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('upstream-roban', 'data', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    manifest = upstream_manifest(args.upstream_roban)
    robot = Robot()
    mirror = Mirror(robot)
    meta = json.loads((args.upstream_roban/'metadata.json').read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp)/'library'
        reference = out/'reference'
        shutil.copytree(args.upstream_roban/'reference', reference)
        shutil.copy2(args.upstream_roban/'metadata.json', out/'metadata.json')
        total = 0
        for path in sorted(args.data.rglob('*_motion.npz')):
            source = path.name.removesuffix('_motion.npz')
            if not source.startswith(('walk', 'run')):
                continue
            with np.load(path) as f:
                if f['joint_names'].tolist() != robot.joints or f['robot_id'].item() != 'roban':
                    raise ValueError(f"Incompatible robot in {path}")
                q, fps = f['joint_pos'], float(f['fps'])
            for start, end, speed, duration in segments(q, fps):
                frames = round((end-start-1)*meta['sample_hz']/fps)+1
                times = np.linspace(start, end-1, frames)
                original = interpolate(q, times, robot.root)
                for mirrored in (False, True):
                    case = f'backward_{source}_{start}' + ('_mirror' if mirrored else '')
                    poses = mirror.poses(original) if mirrored else original
                    np.savez_compressed(reference/(case+'_labels.npz'), qpos=poses, source_row=times)
                    manifest['clips'].append(dict(case=case, category='walk', purpose='straight_backward',
                        raw_motion=source, mirrored=mirrored, frames=len(poses), source_row_start=int(start),
                        source_row_stop=int(end), diagnostics=dict(median_vx_mps=speed, straight_seconds=duration)))
                total += 1
                print(f"{source} [{start}, {end}): {speed:.2f} m/s for {duration:.2f} s")
        if not total:
            raise ValueError("No qualifying backpedals")
        (reference/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        out.rename(args.out)


if __name__ == '__main__':
    main()
