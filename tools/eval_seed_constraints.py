"""Exact top-1 semantic retrieval within a kinematically feasible set, evaluated lazily."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from tools.eval_seed_e5 import CASES, Kinematics, elapsed, make_dense
from tools.seed_bridge_index import index_dir
from tools.seed_mm_web import WebCommandParser, ROOT

GENERIC = {
    "walk_backward": ("保持身体朝向往后走", (-3.0, -0.18)),
    "walk_forward": ("往前走", (0.35, 2.0)),
    "run_forward": ("向前跑", (1.55, 6.0)),
    "sidestep_left": ("往左横移", (0.35, 2.5)),
    "sidestep_right": ("往右横移", (-2.5, -0.35)),
    "turn_any": ("原地向后转", 180),
    "turn_left": ("向左转", 90),
    "turn_right": ("向右转", -45),
    "idle": ("站稳不动", (0, 0.12)),
    "reversal": ("掉头沿原路折返", 180),
}


def retrieve(rank, kin, case, text):
    _, action, secs, goal = case
    target = GENERIC[action][1] if action.startswith(("walk_", "run_")) else goal
    broad = (case[0], action, secs, target)
    start = time.perf_counter()
    checked = 0
    for name, e in rank(text, secs):
        checked += 1
        window = kin.check(broad, name, e)
        if window and window["ok"]:
            ok = True
            if action.startswith(("walk_", "run_")):
                ok = goal[0] <= window["forward"] <= goal[1]
            return dict(
                clip=name,
                event=e,
                window=window,
                checked=checked,
                passed=bool(ok),
                ms=elapsed(start),
            )
    return dict(checked=checked, passed=False, ms=elapsed(start))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("logs/seed_e5_backbone"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("logs/seed_e5_pilot_001"),
        help="Directory containing the E5 description index",
    )
    p.add_argument(
        "--report", type=Path, default=Path("logs/seed_e5_constraints_001/results.json")
    )
    args = p.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    kin = Kinematics(index_dir(args.data, Path("logs/seed_web")))
    groups = defaultdict(list)
    for line in (args.data / "events.jsonl").open():
        record = json.loads(line)
        for event in record["events"]:
            groups[event["description"]].append((record["filename"], event))
    _, _, rank = make_dense(args, groups)
    parser = WebCommandParser(ROOT / "logs/seed_nlu_001/model")
    rows = []
    for case in CASES:
        text, action, secs, target = case
        try:
            plan = parser(text)
        except ValueError as exc:
            plan = str(exc)
        match = isinstance(plan, list) and len(plan) == 1
        if match:
            s = plan[0]
            match = (
                (
                    s["action"] == action
                    or (
                        action == "turn_any"
                        and s["action"] in ("turn_left", "turn_right")
                    )
                )
                and ("duration_s" not in s or s["duration_s"] == secs)
                and (
                    not action.startswith("turn_") or s.get("angle_deg") == abs(target)
                )
            )
            if action.startswith(("walk_", "run_")) and secs > 1:
                match = match and s.get("duration_s") == secs
        raw = retrieve(rank, kin, case, text)
        generic = retrieve(rank, kin, case, GENERIC[action][0])
        rows.append(
            dict(
                text=text,
                intent=action,
                plan=plan,
                intent_match=match,
                raw=raw,
                generic=generic,
            )
        )
        print(text, raw["passed"], raw["checked"], round(raw["ms"]), flush=True)
    summary = {
        k: dict(
            pass_count=sum(r[k]["passed"] for r in rows),
            p50_p95_ms=np.percentile([r[k]["ms"] for r in rows], [50, 95])
            .round(2)
            .tolist(),
        )
        for k in ("raw", "generic")
    }
    summary["parser_agreement"] = sum(r["intent_match"] for r in rows)
    args.report.write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2)
    )
    print(summary)


if __name__ == "__main__":
    main()
