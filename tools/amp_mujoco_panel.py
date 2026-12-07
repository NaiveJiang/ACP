"""Companion controls for live MuJoCo preview and headless S17 AMP capture."""

import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, ttk

from supermimic.acp.robot import MOTION_GLOB


class Panel:
    def __init__(self, root, args):
        self.root = root
        root.title("S17 MuJoCo · AMP 动作采集")
        root.geometry("960x590")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.checkpoint = tk.StringVar(value=str(args.checkpoint))
        self.references = tk.StringVar(value=str(args.references))
        self.output = tk.StringVar(value=str(args.output))
        self.status = tk.StringVar()
        self.process = None
        self.commands = deque()
        self.log = None
        self.on_success = None
        self.cancelled = False
        self.buttons = []

        paths = ttk.Frame(root, padding=10)
        paths.grid(sticky="ew")
        paths.columnconfigure(1, weight=1)
        for row, (title, variable, chooser) in enumerate((
            ("Checkpoint", self.checkpoint, self.choose_checkpoint),
            ("跟踪参考目录", self.references, self.choose_references),
            ("输出目录", self.output, self.choose_output),
        )):
            ttk.Label(paths, text=title).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(paths, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
            self.button(paths, "浏览", chooser).grid(row=row, column=2, padx=(8, 0))
        sources = ttk.Frame(paths)
        sources.grid(row=3, column=1, sticky="w", pady=(5, 0))
        self.button(sources, "打开 NPZ 并播放", self.open_npz).pack(side="left", padx=(0, 8))
        self.button(sources, "导入原始 AMP 动作目录", self.prepare).pack(side="left")

        clips = ttk.Frame(root, padding=(10, 0))
        clips.grid(sticky="nsew")
        clips.rowconfigure(0, weight=1)
        clips.columnconfigure(0, weight=1)
        self.listbox = tk.Listbox(clips, selectmode="extended", exportselection=False)
        self.listbox.grid(sticky="nsew")
        self.listbox.bind("<Double-Button-1>", lambda _: self.play() if self.process is None else None)
        scrollbar = ttk.Scrollbar(clips, command=self.listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.listbox.configure(yscrollcommand=scrollbar.set)

        controls = ttk.Frame(root, padding=10)
        controls.grid(sticky="ew")
        self.button(controls, "刷新动作", self.load_clips).pack(side="left", padx=(0, 8))
        self.button(controls, "MuJoCo 播放", self.play).pack(side="left", padx=4)
        self.button(controls, "Rollout 采集选中", partial(self.capture, False)).pack(side="left", padx=4)
        self.button(controls, "Rollout 采集全部", partial(self.capture, True)).pack(side="left", padx=4)
        self.stop_button = ttk.Button(controls, text="停止", command=self.stop, state="disabled")
        self.stop_button.pack(side="right")
        ttk.Label(root, textvariable=self.status, padding=(12, 0, 12, 4), wraplength=920).grid(sticky="ew")
        self.console = tk.Text(root, height=8, state="disabled", wrap="word")
        self.console.grid(sticky="ew", padx=10, pady=(0, 10))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_clips()

    def button(self, parent, label, command):
        button = ttk.Button(parent, text=label, command=command)
        self.buttons.append(button)
        return button

    def choose_checkpoint(self):
        if path := filedialog.askopenfilename(filetypes=[("Checkpoint", "*.pt")]):
            self.checkpoint.set(path)

    def choose_references(self):
        if path := filedialog.askdirectory():
            self.references.set(path)
            self.load_clips()

    def choose_output(self):
        if path := filedialog.askdirectory():
            self.output.set(path)

    def load_clips(self):
        directory = Path(self.references.get()).expanduser().resolve()
        self.names = [path.relative_to(directory).as_posix().removesuffix("_motion.npz")
                      for path in sorted(directory.glob(MOTION_GLOB))]
        self.loaded_directory = directory
        self.listbox.delete(0, "end")
        if self.names:
            self.listbox.insert("end", *self.names)
            self.listbox.selection_set(0)
        self.status.set(f"{len(self.names)} 条动作  ·  LejuLab S17 物理配置  ·  AMP 50 Hz")

    def inputs(self):
        checkpoint = Path(self.checkpoint.get()).expanduser().resolve()
        references = Path(self.references.get()).expanduser().resolve()
        if references != self.loaded_directory:
            self.load_clips()
        if not checkpoint.is_file() or not self.names:
            self.status.set("请选择可用的 checkpoint 和参考动作目录。")
            return None
        return ["--ckpt", str(checkpoint), "--motion-dir", str(references), "--require-lejulab-physics"]

    def new_run(self, prefix):
        output = Path(self.output.get()).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=output))

    def prepare(self):
        if not (source := filedialog.askdirectory()):
            return
        try:
            folder = self.new_run("prepare-")
        except OSError as exc:
            self.status.set(str(exc))
            return
        references = folder / "references"

        def show_references():
            self.references.set(str(references))
            self.load_clips()
            return f"已导入 {len(self.names)} 条动作。"

        self.run([("tools.amp_tracking_rollout", "egl", ["prepare", source, str(references)])],
                 folder / "prepare.log", show_references)

    def open_npz(self):
        if not (path := filedialog.askopenfilename(filetypes=[("动作 NPZ", "*.npz")])):
            return
        path = Path(path)
        # Prepared motions already have a clip key and terrain alongside them.
        references = path.parent.parent
        if path.name.endswith("_motion.npz") and (references / "amp_sources.json").is_file():
            self.references.set(str(references))
            self.load_clips()
            clip = path.relative_to(references).as_posix().removesuffix("_motion.npz")
            if clip in self.names:
                index = self.names.index(clip)
                self.listbox.selection_clear(0, "end")
                self.listbox.selection_set(index)
                self.listbox.see(index)
                self.play()
                return
        try:
            folder = self.new_run("prepare-")
        except OSError as exc:
            self.status.set(str(exc))
            return
        references = folder / "references"

        def play_imported():
            self.references.set(str(references))
            self.load_clips()
            self.play()

        self.run([("tools.amp_tracking_rollout", "egl", ["prepare", str(path), str(references)])],
                 folder / "prepare.log", play_imported)

    def play(self):
        if not (base := self.inputs()):
            return
        indices = self.listbox.curselection()
        if len(indices) != 1:
            self.status.set("播放时请选择一条动作。")
            return
        log = Path(tempfile.mkdtemp(prefix="s17-amp-preview-")) / "preview.log"
        self.run([("supermimic.acp.evaluate", "glfw",
                   [*base, "--clip", self.names[indices[0]], "--viewer", "--ema", "--playback-only"])],
                 log, lambda: "播放窗口已关闭。")

    def capture(self, all_clips):
        if not (base := self.inputs()):
            return
        if not (self.loaded_directory / "amp_sources.json").is_file():
            self.status.set("采集需要带 amp_sources.json 的参考目录，请用“导入原始 AMP 动作目录”生成。")
            return
        names = self.names if all_clips else [self.names[i] for i in self.listbox.curselection()]
        if not names:
            self.status.set("请选择至少一条动作。")
            return
        try:
            folder = self.new_run("rollout-")
        except OSError as exc:
            self.status.set(str(exc))
            return
        clips = [item for name in names for item in ("--clip", name)]
        self.run([
            ("supermimic.acp.collect_mimic", "egl",
             [*base, "--amp-only", "--output", str(folder / "capture"), *clips]),
            ("tools.amp_tracking_rollout", "egl",
             ["export", str(self.loaded_directory), str(folder / "capture"), str(folder / "amp"), *clips]),
        ], folder / "rollout.log", partial(self.capture_result, folder))

    def capture_result(self, folder):
        rows = json.loads((folder / "amp_manifest.json").read_text())
        complete = sum(row.get("full_length", False) for row in rows)
        passed = sum(row["successful"] for row in rows)
        return f"已导出 {len(rows)} 条，完整 {complete} 条，跟踪检查通过 {passed} 条。 {folder / 'amp'}"

    def run(self, commands, log, on_success):
        self.commands = deque(commands)
        self.log = log
        self.log.touch()
        self.log_offset = 0
        self.on_success = on_success
        self.cancelled = False
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")
        self.set_busy(True)
        self.start_next()

    def start_next(self):
        module, backend, arguments = self.commands.popleft()
        env = dict(os.environ, MUJOCO_GL=backend, PYTHONUNBUFFERED="1")
        try:
            with self.log.open("ab") as output:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", module, *arguments], env=env,
                    stdout=output, stderr=subprocess.STDOUT,
                )
        except OSError as exc:
            self.set_busy(False)
            self.status.set(str(exc))
            return
        self.status.set(f"运行中  ·  {self.log}")
        self.root.after(250, self.poll)

    def set_busy(self, busy):
        for button in self.buttons:
            button.state(["disabled"] if busy else ["!disabled"])
        self.stop_button.configure(state="normal" if busy else "disabled")

    def poll(self):
        with self.log.open(encoding="utf-8", errors="replace") as stream:
            stream.seek(self.log_offset)
            lines = stream.read()
            self.log_offset = stream.tell()
        if lines:
            self.console.configure(state="normal")
            self.console.insert("end", lines)
            self.console.see("end")
            self.console.configure(state="disabled")
        result = self.process.poll()
        if result is None:
            self.root.after(250, self.poll)
            return
        self.process = None
        if result == 0 and self.commands and not self.cancelled:
            self.start_next()
            return
        self.set_busy(False)
        if self.cancelled:
            self.status.set(f"已停止  ·  {self.log}")
        elif result:
            self.status.set(f"任务失败（{result}）  ·  {self.log}")
        else:
            message = self.on_success()
            if message is not None:
                self.status.set(message)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.cancelled = True
            self.process.terminate()

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("logs/roban_fast_amp_tracker_003/ckpt_003000.pt"))
    parser.add_argument("--references", type=Path, default=Path("data/roban_fast_amp_reference_002"))
    parser.add_argument("--output", type=Path, default=Path("logs/amp_mujoco"))
    args = parser.parse_args()
    root = tk.Tk()
    Panel(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
