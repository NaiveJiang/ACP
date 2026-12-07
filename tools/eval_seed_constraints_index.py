from tools.eval_seed_constraints import (
    CASES,
    GENERIC,
    Kinematics,
    elapsed,
    make_dense,
    index_dir,
)
from pathlib import Path
from collections import defaultdict
import argparse
import time
import json
import numpy as np
from tools.seed_feasible import build_windows
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(
        description="Index feasible SEED windows and replay the fixed retrieval evaluation"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--report-dir", type=Path, default=Path("logs/seed_e5_constraints_001")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/seed_e5_pilot_001"),
        help="E5 embedding cache",
    )
    parser.add_argument("--model", type=Path, default=Path("logs/seed_e5_backbone"))
    args = parser.parse_args()
    out = args.report_dir
    data = args.data
    kin = Kinematics(index_dir(data, Path("logs/seed_web")))
    events = []
    groups = defaultdict(list)
    for l in (data / "events.jsonl").open():
        r = json.loads(l)
        for e in r["events"]:
            events.append((r["filename"], e))
            groups[e["description"]].append(events[-1])
    di = {s: i for i, s in enumerate(sorted(groups))}

    def spec(case):
        text, a, d, t = case
        return (
            "跑" if a == "reversal" and "跑" in text else "",
            a,
            d,
            GENERIC[a][1] if a.startswith(("walk_", "run_")) else t,
        )

    profiles = list(dict.fromkeys(map(spec, CASES)))

    def process(k):
        start = time.perf_counter()
        w = build_windows(kin, events, k)
        available = {}
        for j in np.flatnonzero(w[:, 0] >= 0):
            col = di[events[j][1]["description"]]
            if col not in available:
                available[col] = int(j)
        print(k, len(available), round(time.perf_counter() - start, 1), flush=True)
        return w, available

    with ThreadPoolExecutor(4) as ex:
        bank = dict(zip(profiles, ex.map(process, profiles)))
    _, _, rank = make_dense(args, groups)
    r = json.loads((out / "results.json").read_text())
    for row, case in zip(r["rows"], CASES):
        w, available = bank[spec(case)]
        times = []
        for _ in range(5):
            st = time.perf_counter()
            idx = next(rank(case[0], case[2], available))
            clip, event = events[idx]
            i, n = w[idx].tolist()
            times.append(elapsed(st))
        raw = row["raw"]
        row["hard_first"] = {
            "clip": clip,
            "start": i,
            "frames": n,
            "ms": times,
            "agrees_with_lazy": raw["clip"] == clip and raw["window"]["start"] == i,
            "eligible_events": int((w[:, 0] >= 0).sum()),
            "eligible_descriptions": len(available),
        }
    print("agreement", sum(q["hard_first"]["agrees_with_lazy"] for q in r["rows"]))
    print(
        "p50/p95",
        np.percentile([t for q in r["rows"] for t in q["hard_first"]["ms"]], [50, 95]),
    )
    pair = []
    for q in ("保持朝向，慢慢后退两秒", "保持朝向，快速后退两秒"):
        case = (q, "walk_backward", 2, GENERIC["walk_backward"][1])
        w, available = bank[spec(case)]
        idx = next(rank(q, 2, available))
        clip, event = events[idx]
        window = kin.check(case, clip, event)
        pair.append(dict(text=q, clip=clip, event=event, window=window))
    r["matched_duration_pair"] = pair
    print([(p["text"], p["window"]["forward"]) for p in pair])
    (out / "indexed.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
    np.savez_compressed(
        out / "eligible_windows.npz",
        **{str(i): bank[k][0] for i, k in enumerate(profiles)},
    )
    (out / "profiles.json").write_text(json.dumps(profiles, ensure_ascii=False))


if __name__ == "__main__":
    main()
