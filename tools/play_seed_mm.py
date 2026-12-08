"""Retrieve SOMA motion windows by language and measured motion. Render a human preview."""

import argparse
import csv
import itertools
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.seed_bvh_frames import read_frames
from tools.seed_language_plan import parse, score_event

FPS = 30
NAMES = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd"]
for side in ("Left", "Right"):
    NAMES.extend(
        side + bone
        for bone in (
            "Shoulder",
            "Arm",
            "ForeArm",
            "Hand",
            "Leg",
            "Shin",
            "Foot",
            "ToeBase",
            "ToeEnd",
        )
    )
HIPS, CHEST = NAMES.index("Hips"), NAMES.index("Chest")
LANDMARKS = [
    NAMES.index(x)
    for x in (
        "LeftFoot",
        "RightFoot",
        "LeftHand",
        "RightHand",
        "LeftShin",
        "RightShin",
        "Chest",
    )
]


def yaw_rotate(points, angle):
    result = points.copy()
    x, z = points[..., 0], points[..., 2]
    result[..., 0] = np.cos(angle) * x + np.sin(angle) * z
    result[..., 2] = -np.sin(angle) * x + np.cos(angle) * z
    return result


def heading(p):
    side = p[:, NAMES.index("LeftLeg")] - p[:, NAMES.index("RightLeg")]
    return np.unwrap(np.arctan2(-side[:, 2], side[:, 0]))


@dataclass
class Clip:
    p: np.ndarray
    parents: list
    yaw: np.ndarray
    features: np.ndarray


@lru_cache(maxsize=24)
def load(path):
    nodes, parents, positions, _ = read_frames(path, NAMES, FPS)
    ids = [nodes.index(name) for name in NAMES]
    links = [ids.index(parents[i]) if parents[i] in ids else -1 for i in ids]
    p = np.stack([positions[i] for i in ids], axis=1) / 100
    if len(p) < 2:
        raise ValueError(f"Clip too short {path}")
    yaw = heading(p)
    local = yaw_rotate(p[:, LANDMARKS] - p[:, HIPS, None], -yaw[:, None])
    vel = yaw_rotate(np.gradient(p[:, LANDMARKS], axis=0) * FPS, -yaw[:, None])
    feat = np.concatenate(
        (local.reshape(len(p), -1), 0.13 * vel.reshape(len(p), -1)), axis=1
    )
    return Clip(p, links, yaw, feat)


def shortlist(stage, records, count):
    action = stage["action"]
    ranked = []
    for name, event in records:
        desc = event["description"].lower()
        s = score_event(action, desc)
        if not s:
            continue
        duration = event["end_time"] - event["start_time"]
        need = stage.get(
            "duration_s",
            1.5
            if action == "idle"
            else (0.5 if action.startswith("turn_") or action == "reversal" else 2),
        )
        if duration < need:
            continue
        penalty = bool(re.search(r"\b(?:stop\w*|arms?|sideways|backward\w*)\b", desc))
        target = stage.get("angle_deg")
        hint = target and re.search(rf"(?:^|_)0*{int(target)}(?:_|$)", name)
        rank = (-s, penalty, -int(bool(hint)), abs(duration - need * 1.3), name)
        if action == "reversal":
            gait = stage.get("gait")
            preferred = (
                re.search(r"run|jog|sprint", name, re.I)
                if gait == "run"
                else re.search("walk", name, re.I)
            )
            rank = (
                -s,
                not bool(preferred) if gait else False,
                not bool(re.search(r"_0?180_", name)),
                "stand" in desc,
                abs(duration - 2),
                name,
            )
        ranked.append((rank, name, event))
    result = []
    seen = set()
    for _, name, event in sorted(ranked, key=lambda row: row[0]):
        key = name.removesuffix("_M")
        if key not in seen:
            result.append((name, event))
            seen.add(key)
        if len(result) == count:
            break
    return result


def reversal_metrics(seg):
    # Compare mean displacement at entry and exit in the horizontal plane.
    hip = seg[:, HIPS][:, [0, 2]]
    k = min(6, (len(seg) - 1) // 3)
    a, b = hip[k] - hip[0], hip[-1] - hip[-1 - k]
    sa, sb = np.linalg.norm(a), np.linalg.norm(b)
    angle = np.degrees(np.arccos(np.clip(np.dot(a, b) / max(sa * sb, 1e-12), -1, 1)))
    lateral = abs(
        (hip[:, 0] - hip[0, 0]) * a[1] - (hip[:, 1] - hip[0, 1]) * a[0]
    ) / max(sa, 1e-9)
    return float(angle), float(min(sa, sb) * FPS / k), float(lateral.max())


def select(stage, records, paths, count, loader=load):
    action = stage["action"]
    turning = action.startswith("turn_")
    if "steps" in stage or action not in (
        "walk_forward",
        "walk_backward",
        "reversal",
        "run_forward",
        "turn_left",
        "turn_right",
        "idle",
    ):
        raise ValueError(f"Unsupported human preview stage: {stage}")
    if turning and "angle_deg" not in stage:
        raise ValueError("Specify the turn angle in degrees")
    candidates = shortlist(stage, records, count)
    best = None
    for name, event in candidates:
        clip = loader(paths[name])
        start = max(0, int(np.ceil(event["start_time"] * FPS - 1e-5)))
        end = min(len(clip.p), round(event["end_time"] * FPS))
        lengths = (
            range(12, min(end - start, 90) + 1, 2)
            if turning or action == "reversal"
            else [round(stage.get("duration_s", 1.5 if action == "idle" else 2) * FPS)]
        )
        for n in lengths:
            for i in range(start, end - n + 1, 3):
                if n < 2:
                    continue
                seg = clip.p[i : i + n]
                y = clip.yaw[i : i + n]
                travel = yaw_rotate(seg[-1, HIPS] - seg[0, HIPS], -y[0])
                seconds = (n - 1) / FPS
                speed = travel[2] / seconds
                turn = np.degrees(y[-1] - y[0])
                if action == "reversal":
                    if abs(abs(turn) - 180) > 15 or n < 20:
                        continue
                    delta, speed_min, width = reversal_metrics(seg)
                    threshold = 0.8 if stage.get("gait") == "run" else 0.35
                    if delta < 155 or speed_min < threshold or width > 0.8:
                        continue
                    loss = (
                        (180 - delta) / 12
                        + abs(abs(turn) - 180) / 15
                        + 2 * width
                        + 0.3 * seconds
                    )
                elif turning:
                    wanted = stage["angle_deg"] * (1 if action == "turn_left" else -1)
                    if turn * wanted <= 0 or abs(turn - wanted) > max(
                        8, 0.12 * abs(wanted)
                    ):
                        continue
                    loss = (
                        abs(turn - wanted) / 10
                        + 0.3 * np.linalg.norm(travel[[0, 2]])
                        + 0.25 * (np.sum(abs(np.diff(y))) - abs(y[-1] - y[0]))
                    )
                elif action == "idle":
                    loss = np.linalg.norm(np.diff(seg, axis=0), axis=2).mean() * FPS
                else:
                    direction = -1 if action == "walk_backward" else 1
                    if speed * direction <= 0 or abs(travel[0]) > 0.45 * abs(travel[2]):
                        continue
                    nominal = {
                        "walk_forward": 1.2,
                        "walk_backward": -0.65,
                        "run_forward": 2.5,
                    }[action]
                    loss = (
                        abs(speed - nominal) / abs(nominal)
                        + abs(travel[0]) / seconds
                        + np.ptp(y)
                        + np.std(
                            np.linalg.norm(
                                np.diff(seg[:, HIPS][:, [0, 2]], axis=0), axis=1
                            )
                            * FPS
                        )
                        * 0.1
                    )
                if best is None or loss < best[0]:
                    best = (loss, name, i, n, event, speed, turn)
    if best is None:
        raise ValueError(f"No valid BVH window for {stage}; increase --candidates")
    _, name, i, n, event, speed, turn = best
    return {
        "action": action,
        "clip": name,
        "start": i,
        "frames": n,
        "source_event": event,
        "forward_mps": round(float(speed), 3),
        "yaw_deg": round(float(turn), 2),
    }


def search_batch(batch, seams):
    best = [(float("inf"), None) for _ in seams]
    for name, path in batch:
        clip = load(path)
        f = clip.features
        for n in (9, 15, 21):
            if len(f) < n:
                continue
            entry = f[: len(f) - n + 1 : 3]
            exit_features = f[n - 1 :: 3]
            drift = clip.yaw[n - 1 :: 3] - clip.yaw[: len(f) - n + 1 : 3]
            for j, (a, b) in enumerate(seams):
                score = (
                    ((entry - a) ** 2).mean(axis=1)
                    + ((exit_features - b) ** 2).mean(axis=1)
                    + 0.08 * drift**2
                    + 0.0005
                )
                k = int(score.argmin())
                if score[k] < best[j][0]:
                    best[j] = (
                        float(score[k]),
                        {"action": "bridge", "clip": name, "start": k * 3, "frames": n},
                    )
    return best


def bridges(picks, paths, pool, workers):
    seams = [
        (
            load(paths[a["clip"]]).features[a["start"] + a["frames"] - 1],
            load(paths[b["clip"]]).features[b["start"]],
        )
        for a, b in itertools.pairwise(picks)
    ]
    if not seams:
        return []
    best = [(float(((a - b) ** 2).mean()), None) for a, b in seams]
    batches = [
        [(name, paths[name]) for name in pool[i : i + 64]]
        for i in range(0, len(pool), 64)
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for idx, result in enumerate(
            executor.map(search_batch, batches, itertools.repeat(seams))
        ):
            best = [new if new[0] < old[0] else old for new, old in zip(result, best)]
            if (idx + 1) % 50 == 0:
                print(f"Bridge search: {64 * (idx + 1)}/{len(pool)} clips", flush=True)
    return [part for _, part in best]


def compose(parts, paths):
    sequence = []
    for part in parts:
        clip = load(paths[part["clip"]])
        i, n = part["start"], part["frames"]
        p = clip.p[i : i + n].copy()
        origin = p[0, HIPS].copy()
        origin[1] = 0
        p -= origin
        prior = sequence[-1] if sequence else None
        yaw0 = heading(prior)[-1] if prior is not None else 0
        p = yaw_rotate(p, yaw0 - clip.yaw[i])
        if prior is not None:
            align = prior[-1, HIPS].copy()
            align[1] = 0
            p += align
            # Decay the pose mismatch at the cut over 0.2 seconds.
            diff = prior[-1] - p[0]
            t = np.clip(np.arange(n) / 6, 0, 1)
            p += diff * (1 - 3 * t * t + 2 * t * t * t)[:, None, None]
        sequence.append(p)
    return sequence


def render(output, sequence, parts, parents):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    writer = imageio_ffmpeg.write_frames(
        str(output), (800, 500), fps=FPS, codec="libx264", macro_block_size=1
    )
    writer.send(None)
    # Fixed world-space overhead map; character-follow camera below uses the same axes.
    path = np.concatenate(sequence)[:, HIPS][:, [0, 2]]
    scale = 125 / max(2, np.ptp(path, axis=0).max())
    track = (
        np.array([702.0, 168.0])
        - (path - (path.min(axis=0) + path.max(axis=0)) / 2) * scale
    )
    track = [tuple(x) for x in track.round().astype(int)]
    tick = 0
    try:
        for p, part in zip(sequence, parts):
            yaw = heading(p)
            for i, pose in enumerate(p):
                center = pose[HIPS].copy()

                def project(point, center=center):
                    x, y, z = point
                    x -= center[0]
                    z -= center[2]
                    return (
                        round(400 + 125 * (0.8 * x + 0.6 * z)),
                        round(400 - 125 * (y + 0.22 * z - 0.165 * x)),
                    )

                im = Image.new("RGB", (800, 500), "#edf2f6")
                draw = ImageDraw.Draw(im)
                x0, z0 = np.floor(center[[0, 2]]).astype(int)
                for k in range(-7, 8):
                    draw.line(
                        [project((x0 + k, 0, z0 - 7)), project((x0 + k, 0, z0 + 7))],
                        fill="#b6c7ce",
                    )
                    draw.line(
                        [project((x0 - 7, 0, z0 + k)), project((x0 + 7, 0, z0 + k))],
                        fill="#b6c7ce",
                    )
                for j, parent in enumerate(parents):
                    if parent < 0:
                        continue
                    color = "#d57a25" if NAMES[j].startswith("Left") else "#245275"
                    draw.line(
                        [project(pose[parent]), project(pose[j])], fill=color, width=6
                    )
                hx, hy = project(
                    (pose[NAMES.index("Head")] + pose[NAMES.index("HeadEnd")]) / 2
                )
                draw.ellipse((hx - 9, hy - 11, hx + 9, hy + 11), fill="#245275")
                draw.rectangle((620, 79, 785, 249), fill="#f7fafb", outline="#99aab2")
                draw.text((628, 85), "Overhead / heading", fill="#245275")
                draw.line(track, fill="#cad4da", width=2)
                if tick:
                    draw.line(track[: tick + 1], fill="#245275", width=3)
                tx, ty = track[tick]
                draw.line(
                    [(tx, ty), (tx - 12 * np.sin(yaw[i]), ty - 12 * np.cos(yaw[i]))],
                    fill="#d57a25",
                    width=3,
                )
                draw.ellipse((tx - 3, ty - 3, tx + 3, ty + 3), fill="#d57a25")
                tick += 1
                draw.rectangle((0, 0, 800, 70), fill="#1b303a")
                draw.text(
                    (12, 9), f"{part['action']}   |   {part['clip']}", fill="white"
                )
                draw.text(
                    (12, 32),
                    f"source {(part['start'] + i) / FPS:.2f} s   |   stage yaw {np.degrees(yaw[i] - yaw[0]):+.1f} deg   |   grid 1 m",
                    fill="white",
                )
                writer.send(np.asarray(im).tobytes())
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--plan-json", help="Pre-parsed actions from the web server")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument(
        "--bridge-clips",
        type=int,
        default=0,
        help="Independent whole-catalog sample; 0 scans every clip",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.candidates < 1 or args.bridge_clips < 0:
        parser.error("Invalid search budget")
    stages = parse(args.text) if args.plan_json is None else json.loads(args.plan_json)
    with (args.data / "motions.csv").open() as f:
        paths = {
            r["filename"]: args.data / r["move_soma_uniform_path"]
            for r in csv.DictReader(f)
        }
    with (args.data / "events.jsonl").open() as f:
        records = [(r["filename"], e) for r in map(json.loads, f) for e in r["events"]]
    picks = []
    gait = None
    for stage in stages:
        if stage["action"] == "reversal" and gait:
            stage["gait"] = gait
        picks.append(stage.get("selected_window") or select(stage, records, paths, args.candidates))
        if stage["action"] in ("walk_forward", "run_forward", "idle"):
            gait = {"walk_forward": "walk", "run_forward": "run", "idle": None}[
                stage["action"]
            ]
    names = sorted(paths)
    pool = (
        random.Random(42).sample(names, min(len(names), args.bridge_clips))
        if args.bridge_clips
        else names
    )
    pool = list(dict.fromkeys(pool + [p["clip"] for p in picks]))
    if picks[0]["action"] != "idle":
        idle = select(
            {"action": "idle", "duration_s": 1}, records, paths, args.candidates
        )
        picks.insert(0, dict(idle, action="initial_idle"))
    mids = bridges(picks, paths, pool, args.workers)
    parts = []
    for idx, pick in enumerate(picks):
        if parts:
            mid = mids[idx - 1]
            if mid:
                parts.append(mid)
        parts.append(pick)
    sequence = compose(parts, paths)
    for part, p in zip(parts, sequence):
        y = heading(p)
        if part["action"] == "reversal":
            delta, speed_min, width = reversal_metrics(p)
            part.update(
                travel_change_deg=round(delta, 2),
                min_endpoint_mps=round(speed_min, 2),
                lateral_width_m=round(width, 2),
            )
        part["played_yaw_deg"] = round(float(np.degrees(y[-1] - y[0])), 2)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    print("Render preview", flush=True)
    render(args.out, sequence, parts, load(paths[picks[0]["clip"]]).parents)
    manifest = {
        "instruction": args.text,
        "fps": FPS,
        "bridge_pool": len(pool),
        "stages": stages,
        "parts": parts,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(args.out)
    for part in parts:
        print(
            part["action"], part["clip"], part["frames"] / FPS, part["played_yaw_deg"]
        )


if __name__ == "__main__":
    main()
