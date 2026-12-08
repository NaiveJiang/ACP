"""Compare qualitative and metric speed requests against measured SEED windows."""

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from tools.seed_feasible import build_windows
from pathlib import Path

import numpy as np

from tools.eval_seed_e5 import Kinematics, make_dense
from tools.seed_bridge_index import index_dir
from tools.seed_language_plan import NUMBER, number, parse

VALUE = rf"(?:{NUMBER})(?:点[零一二两三四五六七八九]+)?"
METRIC = re.compile(
    rf"(?:以|按)?(?:每秒(?P<before>{VALUE})米|(?P<after>{VALUE})(?:米每秒|米/秒|m/s))(?:的速度)?",
    re.I,
)
STYLE = re.compile(r"(?:慢慢|缓慢|慢速|快速|快点|急忙)(?:地)?")
KEEP = re.compile(r"^(?:保持朝向|别转身|不要转身)[,， ]*")
LINEAR = {
    "walk_forward",
    "walk_backward",
    "sidestep_left",
    "sidestep_right",
    "run_forward",
}


def parse_segment(text, parse_action=parse):
    text = unicodedata.normalize("NFKC", text).strip()
    if re.fullmatch(r"(?:别|不要)(?:倒着走|后退)[, ]+原地转过去(?:面朝身后)?", text):
        return {"action": "turn_any", "angle_deg": 180, "in_place": True}
    keep = KEEP.match(text)
    body = text[keep.end() :] if keep else text
    speeds = list(METRIC.finditer(body))
    styles = STYLE.findall(body)
    if len(speeds) + len(styles) > 1:
        raise ValueError("请为每一段动作指定一种速度")
    body = STYLE.sub("", METRIC.sub("", body)).replace("倒着走", "后退")
    if re.search(r"别|不要|不许|禁止", body):
        raise ValueError("请说明要执行的动作")
    stages = parse_action(body)
    if len(stages) != 1 or stages[0]["action"] not in LINEAR:
        raise ValueError("此实验每次接受一段平移指令或原地向后转")
    stage = stages[0]
    stage["hold_heading"] = bool(keep)
    if speeds:
        value = speeds[0]["before"] or speeds[0]["after"]
        whole, _, fraction = value.partition("点")
        speed = number(whole) + (
            float("0." + "".join(str(number(c)) for c in fraction)) if fraction else 0
        )
        if speed <= 0 or not np.isfinite(speed):
            raise ValueError("平移速度必须为正数，方向由动作指定")
        stage["speed_mps"] = speed
    elif styles:
        stage["speed_style"] = "slow" if styles[0].startswith(("慢", "缓")) else "fast"
    return stage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--index", type=Path, default=Path("logs/seed_e5_constraints_001"))
    p.add_argument("--model", type=Path, default=Path("logs/seed_e5_backbone"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("logs/seed_e5_pilot_001"),
        help="E5 description cache",
    )
    p.add_argument("commands", nargs="+")
    args = p.parse_args()
    selector = SpeedLibrary(args.data, args.index, args.model, args.out)
    for text in args.commands:
        stage = parse_segment(text)
        print(json.dumps(selector.pick(text, stage), ensure_ascii=False))


class SpeedLibrary:
    def __init__(self, data, index, model, cache, allowed=None):
        self.allowed = allowed
        self.kin = Kinematics(index_dir(data, Path("logs/seed_web")))
        groups = defaultdict(list)
        self.events = []
        with (data / "events.jsonl").open() as stream:
            for line in stream:
                rec = json.loads(line)
                for event in rec["events"]:
                    item = (rec["filename"], event)
                    groups[event["description"]].append(item)
                    self.events.append(item)
        self.words = {s: i for i, s in enumerate(sorted(groups))}
        _, _, self.rank = make_dense(argparse.Namespace(model=model, out=cache), groups)
        self.stored = {}
        if (index / "profiles.json").is_file() and (
            index / "eligible_windows.npz"
        ).is_file():
            with np.load(index / "eligible_windows.npz") as arrays:
                for i, (_, a, d, _) in enumerate(
                    json.loads((index / "profiles.json").read_text())
                ):
                    w = arrays[str(i)]
                    if len(w) == len(self.events):
                        self.stored[a, d] = w

    @lru_cache(maxsize=32)
    def profile(self, a, duration):
        kin = self.kin
        w = self.stored.get((a, duration))
        if w is None:
            from tools.eval_seed_constraints import GENERIC

            w = build_windows(kin, self.events, ("", a, duration, GENERIC[a][1]))
        ids = np.flatnonzero(w[:, 0] >= 0)
        if self.allowed is not None:
            ids = np.asarray([i for i in ids if self.events[i][0] in self.allowed], dtype=int)
        if a in LINEAR:
            ids = np.array(
                [
                    i
                    for i in ids
                    if not re.search(
                        r"crouch|bump|stumble|fall|trip_|stagger|limp",
                        self.events[i][0],
                        re.I,
                    )
                ],
                dtype=int,
            )
        start = (
            np.array([kin.bounds[self.events[i][0]][0] for i in ids], dtype=int)
            + w[ids, 0]
        )
        n = w[ids, 1]
        h = kin.p[:, 0]
        delta = h[start + n - 1] - h[start]
        y = kin.y[start]
        component = (
            (np.cos(y) * delta[:, 0] - np.sin(y) * delta[:, 2])
            if a.startswith("sidestep")
            else (np.sin(y) * delta[:, 0] + np.cos(y) * delta[:, 2])
        )
        speed = abs(component) * 30 / (n - 1)
        steady = np.array(
            [np.ptp(kin.y[s : s + k]) <= np.deg2rad(10) for s, k in zip(start, n)],
            dtype=bool,
        )
        return w, ids, speed, steady

    def pick(self, text, stage):
        a = stage["action"]
        duration = stage.get("duration_s", 0.5 if a == "turn_any" else 1)
        if "steps" in stage or not 0.1 <= duration <= 30:
            raise ValueError("速度选段支持 0.1 至 30 秒的时间窗口")
        w, ids, speed, steady = self.profile(a, duration)
        mask = steady.copy() if stage.get("hold_heading") else np.ones(len(ids), bool)
        if mask.any() and "speed_style" in stage:
            slow = stage["speed_style"] == "slow"
            q = np.quantile(speed[mask], 0.25 if slow else 0.75)
            mask &= speed <= q if slow else speed >= q
        if "speed_mps" in stage:
            mask &= abs(speed - stage["speed_mps"]) <= 0.05
        eligible = {}
        for j in np.flatnonzero(mask):
            eligible.setdefault(self.words[self.events[ids[j]][1]["description"]], j)
        j = next(self.rank(text, duration, eligible), None) if eligible else None
        if j is None:
            raise ValueError(
                "动作库没有满足方向、速度和时长要求的片段，可调整速度或缩短时长"
            )
        idx = ids[j]
        pick = dict(
            action=a,
            clip=self.events[idx][0],
            start=int(w[idx, 0]),
            frames=int(w[idx, 1]),
        )
        if a in LINEAR:
            pick["measured_speed_mps"] = round(float(speed[j]), 3)
        if a == "turn_any":
            k = self.kin.bounds[pick["clip"]][0] + pick["start"]
            pick["action"] = (
                "turn_left"
                if self.kin.y[k + pick["frames"] - 1] > self.kin.y[k]
                else "turn_right"
            )
        return pick


if __name__ == "__main__":
    main()
