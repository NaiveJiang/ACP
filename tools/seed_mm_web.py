"""Local web interface for the SEED motion matcher."""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tools.seed_language_plan import parse
from tools.seed_live import LiveLibrary, pack
from types import SimpleNamespace
from tools.seed_speed_pilot import SpeedLibrary, METRIC, STYLE, KEEP, parse_segment
from tools.seed_bridge_index import BridgeIndex, build

ROOT = Path(__file__).resolve().parents[1]
HTML = Path(__file__).with_suffix(".html")
jobs = {}
lock = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)


def update(key, **fields):
    with lock:
        jobs[key].update(fields)


class WebCommandParser:
    """Known grammar stays fast. Load the published tagger on the first novel command."""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.model = None
        self.lock = threading.Lock()

    def __call__(self, text):
        if (
            METRIC.search(text)
            or STYLE.search(text)
            or re.search(r"保持朝向|别转身|不要转身|(?:别|不要)(?:倒着走|后退)", text)
        ):
            stages = []
            # A comma after a heading constraint belongs to the same motion.
            text = re.sub(
                r"(保持朝向|别转身|不要转身|(?:别|不要)(?:倒着走|后退))[,，]\s*",
                r"\1 ",
                text,
            )
            for clause in re.split(
                r"[,，;；]|然后|接着|随后|再(?=(?:以|按|快|慢|向|往|停))", text
            ):
                clause = clause.strip().removeprefix("先").strip()
                if not clause:
                    continue
                if (
                    METRIC.search(clause)
                    or STYLE.search(clause)
                    or KEEP.match(clause)
                    or re.match(r"(别|不要)", clause)
                ):
                    stages.append({**parse_segment(clause, self.plain), "query_text": clause})
                else:
                    stages.extend(self.plain(clause))
            return stages
        return self.plain(text)

    def plain(self, text):
        try:
            return parse(text)
        except ValueError:
            if not (self.model_dir / "tagger.safetensors").is_file():
                raise
        with self.lock:
            if self.model is None:
                from tools.seed_nlu import Predictor

                self.model = Predictor(self.model_dir)
            return self.model.parse(text)


def generate(key, text, data, folder, full, stages):
    try:
        update(key, status="running", message="正在检索语言标签并测量候选轨迹")
        command = [
            sys.executable,
            "-u",
            "-m",
            "tools.play_seed_mm",
            text,
            "--plan-json",
            json.dumps(stages),
            "--data",
            str(data),
            "--out",
            str(folder / (key + ".mp4")),
            "--bridge-clips",
            "0" if full else "256",
        ]
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc:
            last = ""
            for line in proc.stdout:
                last = line.strip()
                if last.startswith("Bridge search:"):
                    update(
                        key, message="正在匹配衔接片段 · " + last.split(":")[1].strip()
                    )
                elif last == "Render preview":
                    update(key, message="正在生成回放视频")
            if proc.wait():
                raise RuntimeError(last or "选段或视频生成失败")
        manifest = json.loads((folder / (key + ".json")).read_text())
        update(key, status="done", message="回放已就绪", manifest=manifest)
    except (OSError, ValueError, RuntimeError) as exc:
        update(key, status="error", message=str(exc))


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json; charset=utf-8"):
        raw = (
            body
            if isinstance(body, bytes)
            else json.dumps(body, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if (
            self.path not in ("/api/jobs", "/api/live/plan", "/api/live/bridge")
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(400, {"error": "请求格式错误"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("指令长度无效")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/live/bridge":
                match = self.server.bridges.query(
                    payload["entry"], payload["exit"], bool(payload.get("interrupt"))
                )
                return self.reply(
                    200, {"match": match, "clips": len(self.server.bridges.names)}
                )
            text = payload["text"].strip()
            stages = self.server.parse_command(text)
            for stage in stages:
                if "query_text" in stage:
                    with self.server.speed_lock:
                        pick = self.server.speed.pick(stage.pop("query_text"), stage)
                    stage["selected_window"] = pick
                    stage["action"] = pick["action"]
                action = stage["action"]
                if (
                    action
                    not in {
                        "walk_forward",
                        "walk_backward",
                        "run_forward",
                        "idle",
                        "reversal",
                        "turn_left",
                        "turn_right",
                        "sidestep_left",
                        "sidestep_right",
                    }
                    or (
                        action.startswith("sidestep") and "selected_window" not in stage
                    )
                    or "steps" in stage
                ):
                    raise ValueError(
                        "当前播放器支持前走、后退、前跑、按角度左右转、折返和停下。"
                    )
                if action.startswith("turn_") and "angle_deg" not in stage:
                    raise ValueError("请写明转角，例如「向左转90度」。")
            full = payload.get("full", True)
            if not isinstance(full, bool):
                raise TypeError("选择的检索范围无效")
        except (KeyError, ValueError, AttributeError, TypeError) as exc:
            return self.reply(400, {"error": str(exc)})
        if self.path == "/api/live/plan":
            try:
                plan = []
                gait = payload.get("gait")
                for stage in stages:
                    action = stage["action"]
                    pick = stage.get("selected_window")
                    if pick:
                        kin = self.server.speed.kin
                        i = kin.bounds[pick["clip"]][0] + pick["start"]
                        segment = slice(i, i + pick["frames"])
                        motion = {
                            "name": pick["clip"],
                            "action": action,
                            "frames": pack(
                                SimpleNamespace(p=kin.p[segment], yaw=kin.y[segment]),
                                0,
                                pick["frames"],
                            ),
                        }
                    else:
                        motion = self.server.live.motion(
                            action,
                            stage.get("angle_deg"),
                            gait
                            if action == "reversal" and gait in ("walk", "run")
                            else None,
                        )
                    plan.append({"stage": stage, "motion": motion})
                    gait = {
                        "walk_forward": "walk",
                        "walk_backward": "walk",
                        "run_forward": "run",
                    }.get(action)
            except ValueError as exc:
                return self.reply(422, {"error": str(exc)})
            return self.reply(200, plan)
        key = uuid.uuid4().hex
        with lock:
            jobs[key] = {"status": "queued", "message": "已加入生成队列"}
        worker.submit(
            generate, key, text, self.server.data, self.server.output, full, stages
        )
        self.reply(202, {"id": key})

    def do_GET(self):
        if self.path == "/api/live/setup":
            return self.reply(200, self.server.live.setup())
        if self.path == "/live.js":
            return self.reply(
                200,
                HTML.with_name("seed_live.js").read_bytes(),
                "text/javascript; charset=utf-8",
            )
        if self.path == "/":
            return self.reply(200, HTML.read_bytes(), "text/html; charset=utf-8")
        match = re.fullmatch(r"/(api/jobs|video)/(example|[0-9a-f]{32})", self.path)
        if not match:
            return self.reply(404, {})
        route, key = match.groups()
        with lock:
            info = jobs.get(key, {}).copy()
        example = ROOT / "logs/seed_language_demo/full_library"
        base = example if key == "example" else self.server.output / key
        if (
            not info
            and base.with_suffix(".json").is_file()
            and base.with_suffix(".mp4").is_file()
        ):
            info = {
                "status": "done",
                "message": "回放已就绪",
                "manifest": json.loads(base.with_suffix(".json").read_text()),
            }
        if not info:
            return self.reply(404, {})
        if route == "api/jobs":
            return self.reply(200, info)
        if info["status"] != "done":
            return self.reply(404, {})
        with base.with_suffix(".mp4").open("rb") as video:
            size = os.fstat(video.fileno()).st_size
            start, end = 0, size - 1
            chunk = self.headers.get("Range")
            if chunk:
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", chunk)
                if not m or int(m[1]) >= size or (m[2] and int(m[2]) < int(m[1])):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                start = int(m[1])
                end = min(end, int(m[2])) if m[2] else end
            self.send_response(206 if chunk else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if chunk:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            video.seek(start)
            remaining = end - start + 1
            try:
                while remaining:
                    block = video.read(min(262144, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (ConnectionResetError, BrokenPipeError):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    data = args.data or next(
        Path("/media/waao").glob("*/datasets/bones-seed/walk_run"), None
    )
    if not data or not all(
        (data / f).exists() for f in ("events.jsonl", "motions.csv", "soma_uniform")
    ):
        parser.error("找不到 SEED 子集，请用 --data 指定 walk_run 目录")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.parse_command = WebCommandParser(ROOT / "logs/seed_nlu_001/model")
    server.data = data.resolve()
    server.output = ROOT / "logs/seed_web"
    server.live = LiveLibrary(server.data, server.output)
    server.output.mkdir(parents=True, exist_ok=True)
    server.bridges = BridgeIndex(build(server.data, server.output))
    server.bridges.query([0.0] * 42, [0.0] * 42, False)
    server.speed_lock = threading.Lock()
    server.speed = SpeedLibrary(
        server.data,
        ROOT / "logs/seed_e5_constraints_001",
        ROOT / "logs/seed_e5_backbone",
        ROOT / "logs/seed_e5_pilot_001",
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
