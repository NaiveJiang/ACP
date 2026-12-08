"""Local web interface for the SEED motion matcher."""

import argparse
import json
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from tools.seed_s17_web_render import RobotLibrary, Camera, aligned
from tools.play_seed_mm import select, FPS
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


def generate(key, text, server, full, stages):
    import imageio_ffmpeg

    try:
        update(key, status="running", message="正在匹配动作与衔接片段")
        picks = []
        gait = None
        for stage in stages:
            query = dict(stage)
            if query["action"] == "reversal" and gait:
                query["gait"] = gait
            pick = stage.get("selected_window") or select(
                query, server.records, server.robots.paths, 32,
                loader=lambda path: server.source_clip(path.name.removesuffix("_motion.npz")))
            picks.append(pick)
            gait = {"walk_forward": "walk", "run_forward": "run", "idle": None}.get(stage["action"], gait)
        if picks[0]["action"] != "idle":
            idle = server.live.motion("idle")
            picks.insert(0, dict(action="initial_idle", clip=idle["name"], start=idle["start"],
                                 frames=min(FPS, len(idle["frames"]))))
        parts = []
        idx = server.bridges
        for pick in picks:
            if parts:
                prior = parts[-1]
                a = server.speed.kin.bounds[prior["clip"]][0] + prior["start"] + prior["frames"] - 1
                b = server.speed.kin.bounds[pick["clip"]][0] + pick["start"] + 1
                seam = idx.query(idx.f[a].cpu().numpy(), idx.f[b].cpu().numpy(), False, quick=not full)
                if seam:
                    parts.append(dict(action="bridge", clip=seam["name"], start=seam["start"], frames=len(seam["frames"])))
            parts.append(pick)
        update(key, message="正在渲染 S17 回放")
        camera = Camera(server.robots)
        target = server.output / key
        writer = imageio_ffmpeg.write_frames(str(target.with_suffix(".mp4")), (640, 400), fps=FPS,
                                             codec="libx264", macro_block_size=1)
        previous = None
        try:
            writer.send(None)
            for part in parts:
                q = aligned(server.robots.window(part["clip"], part["start"], part["frames"]), previous)
                for pose in q:
                    writer.send(camera.rgb(pose).tobytes())
                previous = q[-1]
        finally:
            writer.close()
            camera.renderer.close()
        manifest = dict(instruction=text, fps=FPS, parts=parts, stages=stages, robot="biped_s17_ver",
                        bridge_pool=idx.pool_size if full else min(256, idx.pool_size))
        target.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False))
        update(key, status="done", message="S17 回放已就绪", manifest=manifest)
    except Exception as exc:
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
            self.path not in ("/api/jobs", "/api/live/plan", "/api/live/bridge", "/api/live/frame")
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(400, {"error": "请求格式错误"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("指令长度无效")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/live/frame":
                pose = np.asarray(payload["pose"], dtype=float)
                if pose.shape != (28,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:7]) - 1) > .001:
                    raise ValueError("无效的 S17 姿态")
                return self.reply(200, self.server.render_worker.submit(self.server.frame, pose).result(), "image/jpeg")
            if self.path == "/api/live/bridge":
                match = self.server.bridges.query(
                    payload["entry"], payload["exit"], bool(payload.get("interrupt"))
                )
                return self.reply(
                    200, {"match": self.server.robots.attach(match) if match else None, "clips": self.server.bridges.pool_size}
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
                            "start": pick["start"],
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
                    plan.append({"stage": stage, "motion": self.server.robots.attach(motion)})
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
            generate, key, text, self.server, full, stages
        )
        self.reply(202, {"id": key})

    def do_GET(self):
        if self.path == "/api/live/setup":
            return self.reply(200, self.server.setup)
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
        base = self.server.output / key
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
    parser.add_argument("--s17-data", type=Path, help="S17 平地重映射目录")
    parser.add_argument("--robot-dir", type=Path, default=Path.home() / "kuavo_amp_mjlab/src/mjlab/asset_zoo/robots/biped_s17_ver")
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
    cache = ROOT / "logs/seed_web"
    directory = args.s17_data or data.parent / "walk_run_s17_frax_023_flat"
    server.robots = RobotLibrary(directory, args.robot_dir)
    allowed = set(server.robots.paths)
    server.output = cache / ("s17_" + directory.name)
    server.output.mkdir(parents=True, exist_ok=True)
    server.bridges = BridgeIndex(build(server.data, cache), allowed)
    server.speed_lock = threading.Lock()
    server.speed = SpeedLibrary(server.data, ROOT / "logs/seed_e5_constraints_001",
                                ROOT / "logs/seed_e5_backbone", ROOT / "logs/seed_e5_pilot_001", allowed)
    server.records = [(k, e) for k, e in server.speed.events if k in allowed]
    def source_clip(name):
        start, end = server.speed.kin.bounds[name]
        return SimpleNamespace(p=server.speed.kin.p[start:end], yaw=server.speed.kin.y[start:end])
    server.source_clip = source_clip
    server.live = LiveLibrary(server.data, cache, allowed, lambda path: source_clip(path.stem), directory / "index.jsonl")
    setup = json.loads(server.live.setup())
    setup["rest"] = server.robots.attach(setup["rest"])
    server.setup = json.dumps(setup, separators=(",", ":")).encode()
    server.render_worker = ThreadPoolExecutor(max_workers=1)
    camera = server.render_worker.submit(Camera, server.robots).result()
    server.frame = camera.jpeg
    if not all((server.output / ("example" + ext)).is_file() for ext in (".json", ".mp4")):
        text = "向前走2秒，然后向左转90度，再向前跑5秒，最后停下"
        jobs["example"] = {"status": "queued", "message": "正在准备 S17 示例"}
        worker.submit(generate, "example", text, server, True, server.parse_command(text))
    server.serve_forever()


if __name__ == "__main__":
    main()
