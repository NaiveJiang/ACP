"""Browse reference motions and play policy rollouts in MuJoCo's viewer."""

from __future__ import annotations

import time
import tkinter as tk
from queue import SimpleQueue
from tkinter import ttk
from typing import TYPE_CHECKING

import glfw
import mujoco
import mujoco.viewer
import torch

from .motion import CONTROL_DT

if TYPE_CHECKING:
    from .env import TrackingSim
    from .networks import Policy


class MotionMenu:
    page_size = 10
    navigation = {
        glfw.KEY_UP: -1, glfw.KEY_DOWN: 1,
        glfw.KEY_PAGE_UP: -page_size, glfw.KEY_PAGE_DOWN: page_size,
    }

    def __init__(self, names: list[str]):
        self.names = names
        self.labels = [f"{index:04d}  {name}" for index, name in enumerate(names, 1)]
        self.search_text = [label.casefold() for label in self.labels]
        self.query = ""
        self.matches = list(range(len(names)))
        self.cursor = 0

    def handle_key(self, key: int) -> bool:
        if key in self.navigation:
            self.cursor = max(0, min(self.cursor + self.navigation[key], len(self.matches) - 1))
            return True
        if key in (glfw.KEY_ESCAPE, glfw.KEY_DELETE):
            self.set_query("")
        elif key == glfw.KEY_BACKSPACE:
            self.set_query(self.query[:-1])
        elif glfw.KEY_A <= key <= glfw.KEY_Z or glfw.KEY_0 <= key <= glfw.KEY_9 or key == glfw.KEY_MINUS:
            self.set_query(self.query + chr(key).lower())
        else:
            return False
        return True

    def set_query(self, query: str) -> None:
        if query == self.query:
            return
        self.query = query
        needle = query.strip().casefold()
        self.matches = [index for index, label in enumerate(self.search_text) if needle in label]
        self.cursor = 0

    def selected(self) -> int | None:
        return self.matches[self.cursor] if self.matches else None

    def overlay(self, status: str) -> tuple[None, None, str, str]:
        start = self.cursor // self.page_size * self.page_size
        page = self.matches[start:start + self.page_size]
        labels = ["Filter", "Keys", "Playback", f"Motions {len(self.matches)} / {len(self.names)}"]
        values = [self.query or "(type a name or number)",
                  "Up/Down, PgUp/PgDn: select | Enter: play | Space: pause | Esc: clear",
                  status, ""]
        for position, index in enumerate(page, start):
            labels.append(">" if position == self.cursor else " ")
            values.append(self.labels[index][:86].encode("ascii", errors="replace").decode())
        if not page:
            labels.append(" ")
            values.append("No matching motions")
        return None, None, "\n".join(labels), "\n".join(values)


class MotionSelector:
    def __init__(self, menu: MotionMenu, keys: SimpleQueue[int]):
        self.menu = menu
        self.keys = keys
        self.running = True
        self.displayed_query: str | None = None
        self.window = tk.Tk()
        self.window.title("PartyMimic 轨迹选择")
        self.window.geometry("640x530+20+55")
        self.window.minsize(440, 320)
        self.window.protocol("WM_DELETE_WINDOW", self._request_close)
        panel = ttk.Frame(self.window, padding=12)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)

        ttk.Label(panel, text="搜索名称或编号").grid(row=0, column=0, sticky="w")
        self.query = tk.StringVar(master=self.window)
        search = ttk.Entry(panel, textvariable=self.query)
        search.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(3, 8))
        self.query.trace_add("write", lambda *_: self.menu.set_query(self.query.get()))

        self.tracks = tk.Listbox(panel, exportselection=False, activestyle="none")
        self.tracks.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(panel, orient="vertical", command=self.tracks.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        self.tracks.configure(yscrollcommand=scroll.set)
        self.tracks.bind("<<ListboxSelect>>", self._select_row)
        self.tracks.bind("<ButtonRelease-1>", self._play_row)
        search.bind("<Return>", lambda _: self.keys.put(glfw.KEY_ENTER))
        self.tracks.bind("<Return>", lambda _: self.keys.put(glfw.KEY_ENTER))

        self.position = tk.DoubleVar(master=self.window, value=1)
        self.slider = ttk.Scale(panel, orient="horizontal", from_=1, to=1,
                                variable=self.position, command=self._seek_track)
        self.slider.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 4))
        self.count = ttk.Label(panel)
        self.count.grid(row=4, column=0, sticky="w")
        controls = ttk.Frame(panel)
        controls.grid(row=5, column=0, sticky="w", pady=6)
        self.play = ttk.Button(controls, text="播放 / 重播", command=lambda: keys.put(glfw.KEY_ENTER))
        self.play.pack(side="left")
        self.pause = ttk.Button(controls, text="暂停", command=lambda: keys.put(glfw.KEY_SPACE))
        self.pause.pack(side="left", padx=8)
        self.status = ttk.Label(panel)
        self.status.grid(row=6, column=0, sticky="w")
        search.focus_set()

    def _request_close(self) -> None:
        self.running = False

    def _select_row(self, _event) -> None:
        selection = self.tracks.curselection()
        if selection:
            self.menu.cursor = selection[0]

    def _play_row(self, event) -> None:
        index = self.tracks.nearest(event.y)
        bounds = self.tracks.bbox(index)
        if bounds and bounds[1] <= event.y < bounds[1] + bounds[3]:
            self.menu.cursor = index
            self.keys.put(glfw.KEY_ENTER)

    def _seek_track(self, value: str) -> None:
        if self.menu.matches:
            self.menu.cursor = max(0, min(round(float(value)) - 1, len(self.menu.matches) - 1))

    def refresh(self, status: str, playing: bool, started: bool) -> None:
        if self.displayed_query != self.menu.query:
            self.displayed_query = self.menu.query
            self.query.set(self.menu.query)
            self.tracks.delete(0, tk.END)
            self.tracks.insert(tk.END, *(self.menu.labels[index] for index in self.menu.matches))
            self.slider.configure(to=max(1, len(self.menu.matches)))
        count = len(self.menu.matches)
        self.tracks.selection_clear(0, tk.END)
        if count:
            self.tracks.selection_set(self.menu.cursor)
            self.tracks.see(self.menu.cursor)
        self.position.set(self.menu.cursor + 1)
        self.count.configure(text=f"匹配 {count} / {len(self.menu.names)} 条")
        self.play.configure(state="normal" if count else "disabled")
        self.pause.configure(text="暂停" if playing else "继续", state="normal" if started else "disabled")
        self.status.configure(text=status)

    def poll(self) -> bool:
        self.window.update()
        return self.running

    def close(self) -> None:
        self.window.destroy()


@torch.no_grad()
def play_library(env: TrackingSim, pi: Policy, goal_frames: int, hist_frames: int) -> None:
    motion = env.motion
    menu = MotionMenu(motion.names)
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    root = model.body(f"robot/{env.spec.tracked_bodies[0]}").id
    env_id = torch.zeros(1, device=env.device, dtype=torch.long)
    keys: SimpleQueue[int] = SimpleQueue()
    active, history = 0, None
    playing = len(motion.names) == 1
    started = playing
    status = f"Playing {menu.labels[0][:72]}" if playing else "Select a motion and press Enter"
    display_state = None

    env.reset(env_id, motion.clip_start[:1])
    data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(model, data)
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
                                          show_left_ui=False, show_right_ui=False)
    selector = None
    try:
        selector = MotionSelector(menu, keys)
        with viewer.lock():
            viewer.cam.lookat[:] = data.xpos[root]
            viewer.cam.distance = 2.5
        while viewer.is_running() and selector.poll():
            tick = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                    selected = menu.selected()
                    if selected is not None:
                        active, history = selected, None
                        env.done_eval.zero_()
                        env.failed_eval.zero_()
                        env.reset(env_id, motion.clip_start[active:active + 1])
                        playing = started = True
                        status = f"Playing {menu.labels[active][:72]}"
                elif key == glfw.KEY_SPACE and started:
                    playing = not playing
                    status = f"{'Playing' if playing else 'Paused'} {menu.labels[active][:72]}"
                else:
                    menu.handle_key(key)
            if playing:
                obs = env.observe().unsqueeze(1)
                history = obs.repeat(1, hist_frames, 1) if history is None else torch.cat((history[:, 1:], obs), 1)
                env.step(pi(history, motion.goal(env.f, goal_frames)))
                pose = env.sim.data.qpos[0].cpu().numpy()
                with viewer.lock():
                    data.qpos[:] = pose
                    mujoco.mj_forward(model, data)
                    viewer.cam.lookat[:2] = data.xpos[root, :2]
                if bool(env.done_eval.item()):
                    playing = started = False
                    status = "Tracking terminated" if bool(env.failed_eval.item()) else "Finished"
                    status = f"{status}: {menu.labels[active][:72]}"
            new_state = menu.query, menu.cursor, status, playing, started
            if display_state != new_state:
                display_state = new_state
                selector.refresh(status, playing, started)
                viewer.set_texts(menu.overlay(status))
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - tick)))
    finally:
        if selector is not None:
            selector.close()
        viewer.close()
        # The passive viewer shuts down asynchronously and still holds the model.
        while viewer._sim() is not None:
            time.sleep(0.01)
