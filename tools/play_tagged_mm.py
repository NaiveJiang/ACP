"""Classic MM experiment: walk 2s, turn left 90 degrees, run 5s, stop."""

import argparse
import ctypes as C
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from supermimic.acp.footstep.motion_matching import (
    Robot,
    heading,
    rotate,
    upstream_clips,
    read_upstream_tracks,
)
from supermimic.acp.footstep.native_search import NativePlayback


class TaggedDemo:
    def __init__(self, args):
        self.robot = Robot()
        clips = upstream_clips(args.upstream_roban)
        tracks = list(
            read_upstream_tracks(self.robot, args.upstream_roban / "reference", clips)
        )
        self.native = NativePlayback(
            *args.s17_search_library, self.robot, [(n, len(q)) for n, q in tracks]
        )
        self.names = [c["case"] for c in clips]
        self.starts = np.r_[0, np.cumsum([len(q) for _, q in tracks])[:-1]]
        self.ids = np.repeat(np.arange(len(clips)), [len(q) for _, q in tracks])
        self.ends = np.array(self.native.ends)[self.ids]
        poses = np.concatenate([q for _, q in tracks])
        self.xy = poses[:, :2]
        self.yaw = np.concatenate([np.unwrap(heading(q[:, 3:7])) for _, q in tracks])
        self.tags = np.array([c["category"] for c in clips])[self.ids]
        self.features = np.empty((len(poses), 15), np.float32)
        lib = self.native.library
        lib.s17_pose_features.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.POINTER(C.c_float),
        ]
        lib.s17_play_span.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.POINTER(C.c_double),
            C.c_int,
        ]
        if not lib.s17_pose_features(
            self.native.handle,
            *self.features.shape,
            self.features.ctypes.data_as(C.POINTER(C.c_float)),
        ):
            raise ValueError("Incompatible native catalogue features")

    def describe(self, f):
        k = self.ids[f]
        return f"{self.names[k]}[{f - self.starts[k]}]"

    def choose(self, tag, ticks, goal):
        cur = self.native.frame
        yaw0 = float(heading(self.native.pose[3:7]))
        desired = np.angle(np.exp(1j * (goal - yaw0)))
        distance = np.mean((self.features - self.features[cur]) ** 2, axis=1)
        best = None
        for n in (0, 12, 24, 36):
            length = ticks - n
            candidates = np.flatnonzero(np.arange(len(self.ids)) + length < self.ends)
            if tag != "left90":
                candidates = candidates[self.tags[candidates] == tag]
            # Only allow non-reversing turns or forward travel in the corresponding label.
            f = candidates
            dy = self.yaw[f + length] - self.yaw[f]
            delta = rotate(self.xy[f + length] - self.xy[f], -self.yaw[f]) * 60 / length
            if tag == "left90":
                keep = (dy > np.radians(55)) & (dy < np.radians(120))
            elif tag == "idle":
                keep = (np.linalg.norm(delta, axis=1) < 0.12) & (abs(dy) < 0.2)
            else:
                lo, hi = (0.45, 1.3) if tag == "walk" else (1.55, 3.3)
                keep = (
                    (delta[:, 0] > lo)
                    & (delta[:, 0] < hi)
                    & (abs(delta[:, 1]) < 0.25 * delta[:, 0])
                )
                for offset in np.linspace(0, length, 9).astype(int):
                    keep &= abs(self.yaw[f + offset] - self.yaw[f]) < 0.4
            f = f[keep]
            dy = dy[keep]
            if not len(f):
                continue
            # Include the desired heading change in the nearest-neighbour space
            # so a good seam cannot hide a turn in the wrong direction.
            scale = 1 / np.sqrt(self.features.shape[1])
            tree = cKDTree(np.column_stack((self.features[f] * scale, dy * 5)))
            if n:
                b = np.flatnonzero(np.arange(len(self.ids)) + n < self.ends)
                # All source clips participate; a bridge may come from any label.
                bridge_yaw = self.yaw[b + n] - self.yaw[b]
                dest_cost, j = tree.query(
                    np.column_stack(
                        (self.features[b + n] * scale, (desired - bridge_yaw) * 5)
                    )
                )
                costs = distance[b] + dest_cost**2 + 0.06
                if tag != "left90":
                    costs += 4 * bridge_yaw**2
                k = np.argmin(costs)
                choice = (float(costs[k]), int(b[k]), n, int(f[j[k]]), length)
            else:
                cost, j = tree.query(np.r_[self.features[cur] * scale, desired * 5])
                choice = (float(cost**2), cur, 0, int(f[j]), length)
            if best is None or choice[0] < best[0]:
                best = choice
        if best is None:
            raise ValueError(f"No qualifying {tag} span of {ticks} ticks")
        return best[1:]

    def span(self, f, ticks, preview=False):
        poses = np.empty((ticks, self.robot.model.nq))
        if not self.native.library.s17_play_span(
            self.native.handle,
            f,
            ticks,
            poses.ctypes.data_as(C.POINTER(C.c_double)),
            preview,
        ):
            raise RuntimeError("Chosen span crosses a source boundary")
        if not preview:
            self.native._read_state()
        return poses

    def sequence(self, wait):
        yaw0 = float(heading(self.native.pose[3:7]))
        parts = [("idle", self.span(self.native.frame, wait))]
        for tag, ticks in (
            ("walk", 120),
            ("left90", 60),
            *[("run", 60)] * 5,
            ("idle", 120),
        ):
            before = float(heading(self.native.pose[3:7]))
            goal = before + np.pi / 2 if tag == "left90" else yaw0
            bridge, n, target, length = self.choose(tag, ticks, goal)
            if n:
                parts.append(
                    (f"{tag}: bridge {self.describe(bridge)}", self.span(bridge, n))
                )
            if tag == "left90":
                # Check the actual blended heading from the committed bridge exit.
                def turn_cost(frame):
                    pose = self.span(frame, length, preview=True)[-1]
                    error = np.angle(np.exp(1j * (heading(pose[3:7]) - goal)))
                    seam = np.mean(
                        (self.features[frame] - self.features[self.native.frame]) ** 2
                    )
                    return 40 * error**2 + 0.05 * seam

                start = self.starts[self.ids[target]]
                end = self.ends[target]
                nearby = [
                    i
                    for i in range(
                        max(start, target - 24), min(end - length, target + 25)
                    )
                    if np.radians(55)
                    < self.yaw[i + length] - self.yaw[i]
                    < np.radians(120)
                ]
                target = min(nearby, key=turn_cost)
            parts.append((f"{tag}: {self.describe(target)}", self.span(target, length)))
            after = float(heading(self.native.pose[3:7]))
            print(
                f"{tag}: {ticks / 60:.2f}s | bridge {self.describe(bridge) if n else 'direct'} ({n} frames)"
                f" -> {self.describe(target)} | heading change {np.degrees(np.angle(np.exp(1j * (after - before)))):.1f} deg",
                flush=True,
            )
            if tag == "left90":
                yaw0 = goal
        return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", type=Path, required=True)
    parser.add_argument("--s17-search-library", nargs=3, required=True, type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--idle-frames", type=int, default=60)
    args = parser.parse_args()
    if args.idle_frames < 1:
        parser.error("Use a positive initial idle duration")
    demo = TaggedDemo(args)
    try:
        parts = demo.sequence(args.idle_frames)
    finally:
        demo.native.close()
    if args.headless:
        return
    import mujoco.viewer as viewer

    robot = demo.robot
    with viewer.launch_passive(robot.model, robot.data) as ui:
        ui.cam.distance = 2.8
        ui.cam.elevation = -19
        for stage, poses in parts:
            ui.set_texts(
                (mujoco.mjtFontScale.mjFONTSCALE_100, None, "Classic MM", stage)
            )
            for q in poses:
                if not ui.is_running():
                    return
                start = time.monotonic()
                with ui.lock():
                    robot.data.qpos[:] = q
                    mujoco.mj_forward(robot.model, robot.data)
                    ui.cam.lookat[:] = [*q[:2], 0.65]
                ui.sync()
                time.sleep(max(0.0, 1 / 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
