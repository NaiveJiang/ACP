"""Compare frozen multilingual E5 with SEED's keyword shortlist on local mocap."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from tools.play_seed_mm import FPS, HIPS, NAMES, shortlist
from tools.seed_bridge_index import index_dir

# Written before examining retrieval results. Intervals are experimental proxies.
# Text, intent, minimum duration, signed angle or signed motion speed band.
CASES = [
    ("面朝前，慢慢地向后挪两秒", "walk_backward", 2, (-0.75, -0.18)),
    ("急忙往后倒退一秒", "walk_backward", 1, (-1.8, -0.9)),
    ("身子别转过去，倒着走一小段", "walk_backward", 1, (-1.5, -0.25)),
    ("别倒着走，原地转过去面朝身后", "turn_any", 0.5, 180),
    ("慢悠悠向前散步两秒", "walk_forward", 2, (0.35, 1.05)),
    ("加快脚步朝前赶路", "walk_forward", 1, (1.25, 1.9)),
    ("径直往前迈步三秒钟", "walk_forward", 3, (0.6, 1.8)),
    ("放轻松，向前慢跑两秒", "run_forward", 2, (1.55, 2.5)),
    ("加速向前飞奔", "run_forward", 1, (2.6, 5.5)),
    ("朝前跑足五秒", "run_forward", 5, (1.7, 4.5)),
    ("往左手边一拐，转个直角", "turn_left", 0.5, 90),
    ("把身子向右转四十五度", "turn_right", 0.5, -45),
    ("面向正前方，朝左边横着挪", "sidestep_left", 1, (0.35, 2.5)),
    ("别向右转，保持朝向向右横移", "sidestep_right", 1, (-2.5, -0.35)),
    ("走到这儿，调头沿来路折回去", "reversal", 0.5, 180),
    ("正跑着，突然折回去朝反方向跑", "reversal", 0.5, 180),
    ("就站在这儿别动", "idle", 1, (0, 0.12)),
    ("收住脚，最后站稳", "idle", 1, (0, 0.12)),
]


def elapsed(t):
    return (time.perf_counter() - t) * 1000


class Kinematics:
    def __init__(self, folder):
        clips = json.loads((folder / "clips.json").read_text())
        ends = np.cumsum([n for _, n in clips])
        self.bounds = {name: (int(e - n), int(e)) for (name, n), e in zip(clips, ends)}
        self.p = np.memmap(folder / "poses", dtype="float32", mode="r").reshape(
            -1, len(NAMES), 3
        )
        self.y = np.memmap(folder / "yaw", dtype="float32", mode="r")

    def check(self, case, name, e):
        _, action, secs, target = case
        start, stop = self.bounds[name]
        lo = start + max(0, int(np.ceil(e["start_time"] * FPS - 1e-4)))
        hi = min(stop, start + round(e["end_time"] * FPS))
        y = self.y[lo:hi]
        h = self.p[lo:hi, HIPS][:, [0, 2]]
        turn = action.startswith("turn_") or action == "reversal"
        lengths = range(12, min(90, len(y)) + 1, 3) if turn else [round(secs * FPS)]
        best = None
        for n in lengths:
            i = np.arange(0, len(y) - n + 1, 3)
            if not len(i):
                continue
            j = i + n - 1
            delta = h[j] - h[i]
            v = delta * FPS / (n - 1)
            c, s = np.cos(y[i]), np.sin(y[i])
            vx = c * v[:, 0] - s * v[:, 1]
            vz = s * v[:, 0] + c * v[:, 1]
            ang = np.degrees(y[j] - y[i])
            spread = np.degrees(
                np.ptp(np.lib.stride_tricks.sliding_window_view(y, n)[::3], axis=1)
            )
            if turn:
                err = np.abs(
                    (abs(ang) if action in ("turn_any", "reversal") else ang) - target
                )
                ok = err <= 12
                cost = err / 12
                if action == "reversal":
                    k = min(6, (n - 1) // 3)
                    a, b = h[i + k] - h[i], h[j] - h[j - k]
                    va, vb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
                    change = np.degrees(
                        np.arccos(
                            np.clip((a * b).sum(1) / np.maximum(va * vb, 1e-9), -1, 1)
                        )
                    )
                    cutoff = 0.8 if "跑" in case[0] else 0.35
                    ok &= (change >= 155) & (np.minimum(va, vb) * FPS / k >= cutoff)
                    cost += np.maximum(0, 155 - change) / 20
                if action == "turn_any":
                    radius = np.linalg.norm(delta, axis=1)
                    ok &= radius < 0.4
                    cost += radius
            elif action == "idle":
                speeds = np.linalg.norm(np.diff(h, axis=0), axis=1) * FPS
                mean = np.lib.stride_tricks.sliding_window_view(speeds, n - 1)[
                    ::3
                ].mean(1)
                ok = (mean <= target[1]) & (spread < 15)
                cost = mean + spread / 100
            else:
                side = action.startswith("sidestep")
                primary, other = (vx, vz) if side else (vz, vx)
                low, high = target
                ok = (
                    (primary >= low)
                    & (primary <= high)
                    & (abs(other) <= 0.45 * abs(primary))
                    & (spread <= 30)
                )
                cost = (
                    abs(primary - (low + high) / 2) / (high - low)
                    + abs(other)
                    + spread / 45
                )
            k = int(np.argmin(cost + 1000 * (~ok)))
            result = {
                "ok": bool(ok[k]),
                "cost": float(cost[k]),
                "start": int(lo - start + i[k]),
                "frames": n,
                "forward": round(float(vz[k]), 3),
                "left": round(float(vx[k]), 3),
                "yaw": round(float(ang[k]), 1),
            }
            if best is None or (not result["ok"], result["cost"]) < (
                not best["ok"],
                best["cost"],
            ):
                best = result
        return best


def make_dense(args, groups):
    texts = sorted(groups)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval().to(dev)
    if dev == "cuda":
        model.half()

    @torch.inference_mode()
    def encode(strings):
        tokens = tok(
            strings, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(dev)
        hidden = model(**tokens).last_hidden_state.float()
        mask = tokens.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize(
            (hidden * mask).sum(1) / mask.sum(1), dim=1
        )

    digest = hashlib.sha256(
        (
            "\n".join(texts)
            + str(args.model.resolve())
            + str((args.model / "model.safetensors").stat().st_mtime_ns)
        ).encode()
    ).hexdigest()[:16]
    cache = args.out / f"index-{digest}.npy"
    if cache.exists():
        vec = torch.from_numpy(np.load(cache)).to(dev)
    else:
        vec = torch.cat(
            [
                encode(["passage: " + s for s in texts[i : i + 96]])
                for i in range(0, len(texts), 96)
            ]
        )
        np.save(cache, vec.cpu().numpy())

    def ranked_events(text, secs, eligible=None):
        ids = (
            (vec @ encode(["query: " + text])[0])
            .argsort(descending=True, stable=True)
            .tolist()
        )
        for idx in ids:
            if eligible is not None:
                if idx in eligible:
                    yield eligible[idx]
                continue
            for name, event in groups[texts[idx]]:
                if event["end_time"] - event["start_time"] >= secs:
                    yield name, event

    def dense(text, secs):
        candidates = []
        seen = set()
        for name, e in ranked_events(text, secs):
            key = name.removesuffix("_M")
            if key not in seen:
                seen.add(key)
                candidates.append((name, e))
                if len(candidates) == 10:
                    return candidates
        return candidates

    dense("向前走", 1)
    return dense, dev, ranked_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bridge-dir", type=Path, default=Path("logs/seed_web"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    kin = Kinematics(index_dir(args.data, args.bridge_dir))
    records = []
    groups = defaultdict(list)
    for line in (args.data / "events.jsonl").open():
        r = json.loads(line)
        for e in r["events"]:
            if e["end_time"] <= e["start_time"]:
                continue
            item = (r["filename"], e)
            records.append(item)
            groups[e["description"]].append(item)
    dense, dev, _ = make_dense(args, groups)
    rows = []
    for case in CASES:
        text, action, secs, target = case
        t = time.perf_counter()
        d = dense(text, secs)
        dt = elapsed(t)
        stage = {"action": action, "duration_s": secs}
        if action.startswith("turn_"):
            stage["angle_deg"] = abs(target)
        t = time.perf_counter()
        if action == "turn_any":
            left = shortlist(dict(stage, action="turn_left"), records, 5)
            right = shortlist(dict(stage, action="turn_right"), records, 5)
            kw = [v for pair in zip(left, right) for v in pair]
        else:
            kw = shortlist(stage, records, 10)
        kt = elapsed(t)
        # Equal-budget round robin; keep first occurrence of each source clip.
        mixed = []
        seen = set()
        for pair in zip(d, kw):
            for item in pair:
                key = item[0].removesuffix("_M")
                if key not in seen:
                    mixed.append(item)
                    seen.add(key)
        row = {
            "query": text,
            "intent": action,
            "target": target,
            "duration_s": secs,
            "e5_ms": dt,
            "mixed_ms": dt + kt,
            "keyword_ms": kt,
        }
        for label, candidates in [("e5", d), ("keyword", kw), ("mixed", mixed[:10])]:
            t = time.perf_counter()
            assessed = [
                {
                    "clip": name,
                    "description": e["description"],
                    "source_event": e,
                    "window": kin.check(case, name, e),
                }
                for name, e in candidates
            ]
            ok = [
                j for j, r in enumerate(assessed) if r["window"] and r["window"]["ok"]
            ]
            row[label] = {
                "top1": 0 in ok,
                "hit10": bool(ok),
                "first_valid_rank": ok[0] + 1 if ok else None,
                "rerank_ms": elapsed(t),
                "candidates": assessed,
            }
        rows.append(row)
    summary = {}
    for label in ("keyword", "e5", "mixed"):
        summary[label] = {k: sum(r[label][k] for r in rows) for k in ("top1", "hit10")}
        for key, arr in [
            ("retrieve", [r[label + "_ms"] for r in rows]),
            ("with_rerank", [r[label + "_ms"] + r[label]["rerank_ms"] for r in rows]),
        ]:
            summary[label][key + "_ms_p50_p95"] = np.round(
                np.percentile(arr, [50, 95]), 2
            ).tolist()
    path = args.out / "results.json"
    path.write_text(
        json.dumps(
            {
                "cases": len(rows),
                "events": len(records),
                "unique_descriptions": len(groups),
                "device": dev,
                "summary": summary,
                "queries": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(summary, path)


if __name__ == "__main__":
    main()
