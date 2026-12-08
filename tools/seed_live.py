"""Small, cached SOMA motion windows for the browser's online matcher."""

import csv
import hashlib
import tempfile
from pathlib import Path
import json
import re

import numpy as np

from tools.play_seed_mm import FPS, HIPS, LANDMARKS, NAMES, load, select, yaw_rotate


def pack(clip, start, length):
    p = clip.p[start : start + length].copy()
    origin = p[0, HIPS].copy()
    origin[1] = 0
    p = yaw_rotate(p - origin, -clip.yaw[start])
    return np.rint(p * 1000).astype(int).reshape(length, -1).tolist()


class LiveLibrary:
    def __init__(self, data, cache_dir=None, allowed=None, loader=load, catalog_file=None):
        self.loader = loader
        self.templates = {}
        self.turns = {}
        files = [
            data / "motions.csv",
            data / "events.jsonl",
            Path(__file__),
            Path(__file__).with_name("play_seed_mm.py"),
            Path(__file__).with_name("seed_language_plan.py"),
        ]
        if catalog_file:
            files.append(catalog_file)
        signature = hashlib.sha256(
            str(
                [
                    (str(f.resolve()), f.stat().st_mtime_ns, f.stat().st_size)
                    for f in files
                ]
            ).encode()
        ).hexdigest()[:16]
        cache = (cache_dir or data) / f"live-motion-{signature}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                self.templates = json.loads(saved["templates"].item())
                self.turns = json.loads(saved["turns"].item())
                self.ready_setup = saved["setup"].tobytes()
            self.index_turns()
            return
        with (data / "motions.csv").open() as f:
            self.paths = {
                r["filename"]: data / r["move_soma_uniform_path"]
                for r in csv.DictReader(f) if allowed is None or r["filename"] in allowed
            }
        with (data / "events.jsonl").open() as f:
            self.records = [
                (r["filename"], e) for r in map(json.loads, f) if r["filename"] in self.paths for e in r["events"]
            ]

        for action in (
            "idle",
            "walk_forward",
            "walk_backward",
            "run_forward",
            "reversal",
        ):
            for gait in (None, "walk", "run") if action == "reversal" else (None,):
                pick = self.pick(action, gait=gait)
                self.templates[self.key(action, gait)] = self.from_pick(action, pick)
        for action in ("turn_left", "turn_right"):
            clips = []
            for angle in (30, 45, 90, 135, 180, 225, 270, 360):
                try:
                    pick = self.pick(action, angle=angle)
                except ValueError:
                    continue
                clips.append(self.from_pick(action, pick))
            # Longer measured turns also supply shallow and intermediate-angle subwindows.
            for degrees in (180, 360):
                names = set()
                candidates = []
                for name, event in self.records:
                    if not re.search(rf"_0?{degrees}(?:_|$)", name):
                        continue
                    desc = event["description"].lower()
                    duration = event["end_time"] - event["start_time"]
                    if 1 <= duration <= 5 and re.search("turn|pivot|spin|rotat", desc):
                        candidates.append(
                            (
                                abs(duration - 2.8),
                                name,
                                event["start_time"],
                                event["end_time"],
                            )
                        )
                for _, name, start, end in sorted(candidates):
                    if name in names:
                        continue
                    names.add(name)
                    clip = self.loader(self.paths[name])
                    i = max(0, round(start * FPS))
                    n = min(len(clip.p) - i, round(end * FPS) - i)
                    if n >= 12:
                        clips.append(
                            {"name": name, "action": action, "start": i, "frames": pack(clip, i, n)}
                        )
                    if len(names) >= 16:
                        break
            self.turns[action] = clips
        self.ready_setup = json.dumps(
            self.build_setup(), separators=(",", ":")
        ).encode()
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache.parent, suffix=".npz", delete=False
        ) as tmp:
            np.savez_compressed(
                tmp,
                templates=json.dumps(self.templates),
                turns=json.dumps(self.turns),
                setup=np.frombuffer(self.ready_setup, dtype=np.uint8),
            )
        Path(tmp.name).replace(cache)
        self.index_turns()
        self.records.clear()
        load.cache_clear()

    @staticmethod
    def key(action, gait):
        return action + ":" + (gait or "")

    def pick(self, action, angle=None, gait=None):
        query = {"action": action}
        if angle is not None:
            query["angle_deg"] = angle
        if gait:
            query["gait"] = gait
        return select(query, self.records, self.paths, 32, loader=self.loader)

    def from_pick(self, action, pick):
        clip = self.loader(self.paths[pick["clip"]])
        return {
            "name": pick["clip"],
            "action": action,
            "start": pick["start"],
            "frames": pack(clip, pick["start"], pick["frames"]),
        }

    def index_turns(self):
        from tools.play_seed_mm import heading

        self.indices = {}
        for action, clips in self.turns.items():
            rows = []
            for j, m in enumerate(clips):
                p = (
                    np.asarray(m["frames"], dtype=float).reshape(
                        len(m["frames"]), -1, 3
                    )
                    / 1000
                )
                y = heading(p)
                arc = np.r_[0, np.cumsum(abs(np.diff(y)))]
                for n in range(12, min(90, len(y)) + 1, 2):
                    dy = y[n - 1 :] - y[: len(y) - n + 1]
                    travel = np.linalg.norm(
                        (p[n - 1 :, HIPS] - p[: len(y) - n + 1, HIPS])[:, [0, 2]],
                        axis=1,
                    )
                    penalty = 0.3 * travel + 0.25 * (
                        arc[n - 1 :] - arc[: len(y) - n + 1] - abs(dy)
                    )
                    rows.extend(
                        zip(
                            np.degrees(dy),
                            penalty,
                            [j] * len(dy),
                            range(len(dy)),
                            [n] * len(dy),
                        )
                    )
            self.indices[action] = np.asarray(rows, dtype=float).reshape(-1, 5)

    def motion(self, action, angle=None, gait=None):
        if angle is None:
            return self.templates[self.key(action, gait)]
        idx = self.indices[action]
        target = angle if action == "turn_left" else -angle
        error = np.abs(idx[:, 0] - target)
        valid = (idx[:, 0] * target > 0) & (error <= max(8, 0.12 * angle))
        if not valid.any():
            raise ValueError(f"实时动作库没有与 {angle:g} 度相符的转身片段。")
        k = np.argmin(np.where(valid, error / 10 + idx[:, 1], np.inf))
        j, i, n = map(int, idx[k, 2:])
        m = self.turns[action][j]
        return {**m, "start": m["start"] + i, "frames": m["frames"][i : i + n]}

    def setup(self):
        return self.ready_setup

    def build_setup(self):
        rest = self.motion("idle")
        c = self.loader(self.paths[rest["name"]])
        return dict(
            rest=rest,
            parents=getattr(c, "parents", []),
            names=NAMES,
            landmarks=LANDMARKS,
            fps=FPS,
        )
