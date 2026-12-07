"""Browse retargeted SEED clips in one MuJoCo viewer."""

import argparse
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import threading
import textwrap
import time
import tkinter as tk
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np

from supermimic.acp.footstep.motion_matching import add_motion_floor
from tools.play_seed_mm import FPS, NAMES, load as load_bvh

DEFAULT_CLIP = "walk_forward_professional_impro_003__A002"


def catalog(directory):
    index = directory / "index.jsonl"
    if index.is_file():
        with index.open() as stream:
            return {
                r["filename"]: directory / r["motion"] for r in map(json.loads, stream)
            }
    return {
        p.name.removesuffix("_motion.npz"): p
        for p in directory.glob("clips/*/*/*_motion.npz")
    }


class Browser:
    def __init__(self, window, ui, model, data, keys, paths, initial, source_dir=None):
        self.window, self.ui, self.model, self.data = window, ui, model, data
        self.keys, self.paths = keys, paths
        self.source_dir = source_dir
        self.skeleton_mode = tk.StringVar(value="并排")
        self.bvh = None
        self.hip_ids = [model.body(f"leg_{side}3_link").id for side in "lr"]
        rest = mujoco.MjData(model)
        mujoco.mj_forward(model, rest)
        leg = rest.xpos[[model.body(f"leg_l{i}_link").id for i in (3, 4, 6)]]
        self.leg_length = np.linalg.norm(np.diff(leg, axis=0), axis=1).sum()

        self.paused = self.dragging = False
        self.frame = 0
        self.time_origin = time.monotonic()
        window.title("SEED · S17 动作片段")
        window.geometry("560x520")
        pane = ttk.Frame(window, padding=12)
        pane.pack(fill="both", expand=True)
        ttk.Label(pane, text="按片段名搜索").pack(anchor="w")
        self.query = tk.StringVar()
        entry = ttk.Entry(pane, textvariable=self.query)
        entry.pack(fill="x", pady=(2, 6))
        self.count = ttk.Label(pane)
        self.count.pack(anchor="w")
        box = ttk.Frame(pane)
        box.pack(fill="both", expand=True)
        self.items = tk.StringVar()
        self.listing = tk.Listbox(box, listvariable=self.items, exportselection=False)
        scroll = ttk.Scrollbar(box, command=self.listing.yview)
        self.listing.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.listing.pack(side="left", fill="both", expand=True)
        self.listing.bind("<<ListboxSelect>>", self.selected)
        self.query.trace_add("write", self.filter)
        self.status = ttk.Label(pane, wraplength=520)
        self.status.pack(anchor="w", pady=(8, 0))
        self.slider = tk.Scale(
            pane,
            from_=0,
            to=1,
            resolution=1,
            orient="horizontal",
            showvalue=False,
            highlightthickness=0,
        )
        self.slider.pack(fill="x")
        for event, callback in [
            ("<Button-1>", self.scrub),
            ("<B1-Motion>", self.scrub),
            ("<ButtonRelease-1>", self.release),
        ]:
            self.slider.bind(event, callback)
        self.slider.bind("<Left>", lambda _: self.step(-1))
        self.slider.bind("<Right>", lambda _: self.step(1))
        controls = ttk.Frame(pane)
        controls.pack(fill="x")
        self.button = ttk.Button(controls, command=self.toggle)
        self.button.pack(side="left")
        for label, direction in [("上一帧", -1), ("下一帧", 1)]:
            ttk.Button(
                controls, text=label, command=lambda d=direction: self.step(d)
            ).pack(side="left")
        self.clock = ttk.Label(controls)
        self.clock.pack(side="right")
        self.event = ttk.Label(pane, wraplength=520)
        self.event.pack(anchor="w", pady=(8, 0))
        modes = ttk.Frame(pane)
        modes.pack(fill="x", pady=4)
        ttk.Label(modes, text="BVH 骨架").pack(side="left")
        for mode in ("并排", "叠加", "隐藏"):
            ttk.Radiobutton(
                modes,
                text=mode,
                value=mode,
                variable=self.skeleton_mode,
                command=self.draw,
            ).pack(side="left")
        self.names = sorted(paths)
        self.filter()
        self.load(initial)
        i = self.visible.index(initial)
        self.listing.selection_set(i)
        self.listing.see(i)
        window.protocol("WM_DELETE_WINDOW", window.quit)
        window.after(0, self.tick)

    def filter(self, *_):
        terms = self.query.get().lower().split()
        self.visible = [
            n for n in self.names if all(term in n.lower() for term in terms)
        ]
        self.listing.selection_clear(0, "end")
        self.items.set(self.visible)
        self.count.configure(text=f"{len(self.visible):,} / {len(self.paths):,} 段")
        if getattr(self, "name", None) in self.visible:
            self.listing.selection_set(self.visible.index(self.name))

    def selected(self, _):
        ix = self.listing.curselection()
        if ix and self.visible[ix[0]] != self.name:
            try:
                self.load(self.visible[ix[0]])
            except (ValueError, OSError, KeyError) as exc:
                self.status.configure(text=f"加载失败：{exc}")

    def load(self, name):
        path = self.paths[name]
        labels = json.loads(path.with_name("labels.json").read_text())
        with np.load(path, allow_pickle=False) as archive:
            q = archive["joint_pos"]
            names = archive["joint_names"].tolist()
            fps = float(archive["fps"])
        if (
            not len(q)
            or q.shape != (labels["frames"], 7 + len(names))
            or not np.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError(f"{name} 轨迹帧数或帧率无效")
        root = self.model.jnt_qposadr[
            np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).item()
        ]
        columns = np.r_[
            np.arange(root, root + 7),
            [self.model.jnt_qposadr[self.model.joint(n).id] for n in names],
        ]
        self.name, self.q, self.fps, self.columns, self.events = (
            name,
            q,
            fps,
            columns,
            labels["events"],
        )
        self.frame = 0
        self.dragging = False
        self.slider.configure(to=len(q) - 1)
        self.bvh = None
        dataset = next((d for d in path.resolve().parents if (d / "dataset.json").is_file()), None)
        self.playback_source = dataset.name if dataset else path.parent.name
        status = f"{name} · {self.playback_source}"
        try:
            rel = Path(labels["metadata"]["move_soma_uniform_path"])
            if self.source_dir is None:
                raise ValueError("请用 --source 指定原始 walk_run 目录")
            raw = load_bvh(self.source_dir / rel)
            if len(raw.p) != len(q) or not np.isclose(fps, FPS):
                raise ValueError("人体与机器人帧数或帧率不一致")
            thigh, shin, foot = [
                NAMES.index("Left" + bone) for bone in ("Leg", "Shin", "Foot")
            ]
            leg_length = np.median(
                np.linalg.norm(raw.p[:, thigh] - raw.p[:, shin], axis=1)
                + np.linalg.norm(raw.p[:, shin] - raw.p[:, foot], axis=1)
            )
            scaled = raw.p[..., [2, 0, 1]] * (self.leg_length / leg_length)
            # Register only the horizontal pelvis position. Preserve floor height,
            # source heading and all body-relative offsets.
            hips = scaled[:, [NAMES.index("LeftLeg"), NAMES.index("RightLeg")]].mean(
                axis=1
            )
            scaled[:, :, :2] -= hips[:, None, :2]
            self.bvh = scaled
            self.parents = raw.parents
        except (OSError, KeyError, ValueError) as exc:
            status += f" · BVH 不可用：{exc}"
        self.status.configure(text=status)
        self.button.configure(text="播放" if self.paused else "暂停")
        self.time_origin = time.monotonic()
        self.draw()

    def toggle(self):
        self.paused = not self.paused
        self.time_origin = time.monotonic() - self.frame / self.fps
        self.button.configure(text="播放" if self.paused else "暂停")

    def step(self, direction):
        if not self.paused:
            self.toggle()
        self.frame = max(0, min(len(self.q) - 1, self.frame + direction))
        self.draw()
        return "break"

    def scrub(self, event):
        self.dragging = True
        self.frame = int(self.slider.tk.call(str(self.slider), "get", event.x, event.y))
        self.draw()
        return "break"

    def release(self, event):
        self.scrub(event)
        self.time_origin = time.monotonic() - self.frame / self.fps
        self.dragging = False
        return "break"

    def draw(self):
        i = self.frame
        label = "\n".join(
            e["description"]
            for e in self.events
            if e["start_frame"] <= i < e["end_frame_exclusive"]
        )
        stamp = f"{i / self.fps:.2f} / {len(self.q) / self.fps:.2f} s · 帧 {i + 1}/{len(self.q)}"
        self.clock.configure(text=stamp)
        self.event.configure(text=label or "当前帧无事件标签")
        self.slider.set(i)
        self.ui.set_texts(
            (
                None,
                None,
                f"{self.name}  |  {i / self.fps:.2f} s  |  {self.playback_source}",
                textwrap.fill(label, 80),
            )
        )
        with self.ui.lock():
            self.data.qpos[self.columns] = self.q[i]
            mujoco.mj_forward(self.model, self.data)
            center = np.array([*self.q[i, :2], 0.65])
            scene = self.ui.user_scn
            scene.ngeom = 0
            if self.bvh is not None and self.skeleton_mode.get() != "隐藏":
                origin = self.data.xpos[self.hip_ids].mean(axis=0)
                origin[2] = 0
                if self.skeleton_mode.get() == "并排":
                    az = np.deg2rad(self.ui.cam.azimuth)
                    side = 0.9 * np.array([np.sin(az), -np.cos(az), 0])
                    origin += side
                    center += side / 2
                points = self.bvh[i] + origin
                for child, parent in enumerate(self.parents):
                    if (
                        parent < 0
                        or np.linalg.norm(points[child] - points[parent]) < 1e-6
                    ):
                        continue
                    g = scene.geoms[scene.ngeom]
                    color = (
                        [0.12, 0.77, 1.0, 0.9]
                        if NAMES[child].startswith("Left")
                        else [1.0, 0.63, 0.2, 0.9]
                        if NAMES[child].startswith("Right")
                        else [0.75, 0.95, 0.75, 0.9]
                    )
                    mujoco.mjv_initGeom(
                        g,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).ravel(),
                        np.array(color, dtype="f4"),
                    )
                    mujoco.mjv_connector(
                        g,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        0.013,
                        points[parent],
                        points[child],
                    )
                    scene.ngeom += 1
            self.ui.cam.lookat[:] = center
        self.ui.sync()

    def tick(self):
        if not self.ui.is_running():
            self.window.quit()
            return
        try:
            while True:
                key = self.keys.get_nowait()
                if key == ord("P"):
                    self.toggle()
                if key in (ord(","), ord(".")):
                    self.step(1 if key == ord(".") else -1)
        except Empty:
            pass
        if not self.paused and not self.dragging:
            frame = int((time.monotonic() - self.time_origin) * self.fps) % len(self.q)
            if frame != self.frame:
                self.frame = frame
                self.draw()
        self.window.after(12, self.tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", help="SEED filename or path to *_motion.npz")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--source", type=Path, help="Original SEED walk_run directory")
    parser.add_argument(
        "--robot-dir",
        type=Path,
        default=Path.home()
        / "kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver",
    )
    args = parser.parse_args()
    path = (
        Path(args.clip).resolve() if args.clip and Path(args.clip).is_file() else None
    )
    directory = args.data or (
        next((p for p in path.parents if (p / "dataset.json").is_file()), None)
        if path
        else next(
            iter(
                sorted(
                    Path("/media/waao").glob(
                        "*/datasets/bones-seed/walk_run_s17_frax_*"
                    ),
                    key=lambda p: p.name,
                    reverse=True,
                )
            ),
            None,
        )
    )
    paths = catalog(directory) if directory else {}
    if path:
        initial = path.name.removesuffix("_motion.npz")
        paths[initial] = path
    else:
        if not paths:
            parser.error("找不到动作，请用 --data 指定数据集目录")
        initial = args.clip or (
            DEFAULT_CLIP if DEFAULT_CLIP in paths else next(iter(paths))
        )
    if initial not in paths:
        parser.error(f"找不到片段 {initial}")
    spec = mujoco.MjSpec.from_file(
        str(args.robot_dir / "xml/biped_s17_verified_handball_fixedhead.xml")
    )
    add_motion_floor(spec, "ground")
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    model = spec.compile()
    data = mujoco.MjData(model)
    keys = SimpleQueue()
    window = tk.Tk()
    existing_threads = set(threading.enumerate())
    render_threads = set()
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as ui:
            render_threads = set(threading.enumerate()) - existing_threads
            ui.cam.distance = 2.5
            ui.cam.elevation = -15
            source = args.source
            if source is None:
                sibling = directory.parent / "walk_run" if directory else None
                source = (
                    sibling
                    if sibling and (sibling / "soma_uniform").is_dir()
                    else next(
                        Path("/media/waao").glob("*/datasets/bones-seed/walk_run"), None
                    )
                )
            Browser(window, ui, model, data, keys, paths, initial, source)
            window.mainloop()
    finally:
        # The passive viewer closes asynchronously. Finish GL teardown before Tk exits.
        for thread in render_threads:
            thread.join(timeout=3)
        window.destroy()


if __name__ == "__main__":
    main()
