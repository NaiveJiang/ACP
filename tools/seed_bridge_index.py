"""Build and query an all-clip frame index for live SOMA transitions."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.play_seed_mm import FPS, HIPS, LANDMARKS, NAMES, load, yaw_rotate

WIDTH = 6 * len(LANDMARKS)
WINDOWS = (6, 8, 16)


def index_dir(data, output):
    manifest = data / "motions.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    return output / f"seed-bridge-v1-{digest}"


def shard(args):
    root, number, items = args
    files = [Path(root) / f"{number}.{kind}" for kind in ("features", "yaw", "poses")]
    counts = []
    with (
        files[0].open("wb") as ff,
        files[1].open("wb") as yf,
        files[2].open("wb") as pf,
    ):
        for name, path in items:
            clip = load(path)
            p, y = clip.p, clip.yaw
            local = yaw_rotate(p[:, LANDMARKS] - p[:, HIPS, None], -y[:, None])
            velocity = np.diff(p[:, LANDMARKS], axis=0, prepend=p[:1, LANDMARKS]) * FPS
            v = yaw_rotate(velocity, -y[:, None])
            np.concatenate((local, 0.13 * v), axis=-1).astype("float32").tofile(ff)
            y.astype("float32").tofile(yf)
            p.astype("float32").tofile(pf)
            counts.append((name, len(y)))
        load.cache_clear()
    return counts, files


def build(data, output, workers=12):
    dest = index_dir(data, output)
    if (dest / "clips.json").exists():
        return dest
    output.mkdir(exist_ok=True, parents=True)
    with (data / "motions.csv").open() as f:
        items = [
            (r["filename"], data / r["move_soma_uniform_path"])
            for r in csv.DictReader(f)
        ]
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp)
        store = temp / "complete"
        store.mkdir()
        counts = []
        batches = [(temp, i, items[i : i + 64]) for i in range(0, len(items), 64)]
        with (
            (store / "features").open("wb") as ff,
            (store / "yaw").open("wb") as yf,
            (store / "poses").open("wb") as pf,
            ProcessPoolExecutor(workers) as pool,
        ):
            for info, files in pool.map(shard, batches):
                counts.extend(info)
                for path, out in zip(files, (ff, yf, pf), strict=True):
                    with path.open("rb") as stream:
                        shutil.copyfileobj(stream, out, 1024 * 1024)
                    path.unlink()
                if len(counts) % 3200 == 0:
                    print(len(counts), "/", len(items), flush=True)
        (store / "clips.json").write_text(json.dumps(counts))
        try:
            store.rename(dest)
        except OSError:
            if not (dest / "clips.json").exists():
                raise
    return dest


class BridgeIndex:
    def __init__(self, folder, allowed=None):
        import torch

        self.torch = torch
        self.lock = threading.Lock()
        rows = json.loads((folder / "clips.json").read_text())
        self.names = [r[0] for r in rows]
        lengths = np.array([r[1] for r in rows])
        self.ends = np.cumsum(lengths)
        self.frames = int(self.ends[-1])
        self.windows = sum(int(np.maximum(0, lengths - n + 1).sum()) for n in WINDOWS)

        def mapped(name, shape):
            return np.memmap(folder / name, dtype="float32", mode="c", shape=shape)

        self.poses = mapped("poses", (self.frames, len(NAMES), 3))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.f = torch.from_numpy(mapped("features", (self.frames, WIDTH))).to(dev)
        self.y = torch.from_numpy(mapped("yaw", (self.frames,))).to(dev)
        self.norm = torch.empty(self.frames, device=dev)
        for i in range(0, self.frames, 131072):
            x = self.f[i : i + 131072]
            self.norm[i : i + len(x)] = (x * x).sum(1)
        self.allowed = np.ones(len(rows), dtype=bool) if allowed is None else np.array([name in allowed for name in self.names])
        self.pool_size = int(self.allowed.sum())
        self.excluded = torch.as_tensor(np.repeat(~self.allowed, lengths), device=dev)
        rng = np.random.default_rng(42)
        subset = np.zeros(len(rows), dtype=bool)
        subset[rng.choice(np.flatnonzero(self.allowed), min(256, self.pool_size), replace=False)] = True
        self.quick_excluded = torch.as_tensor(np.repeat(~subset, lengths), device=dev)
        self.invalid = {}
        for n in WINDOWS:
            ix = self.ends[:, None] - np.arange(1, n)
            self.invalid[n] = torch.as_tensor(
                ix[(ix >= 0) & (ix <= self.frames - n)], device=dev
            )

    def query(self, a, b, interrupt, quick=False):
        torch = self.torch
        pair = np.asarray([a, b], dtype=np.float32)
        if pair.shape != (2, WIDTH) or not np.isfinite(pair).all():
            raise ValueError("无效的衔接查询特征")
        with self.lock, torch.inference_mode():
            ab = torch.as_tensor(pair, device=self.f.device)
            # Each entry uses frames 0 and 1; each exit uses frames n-2 and n-1.
            costs = (
                self.norm[:, None] - 2 * (self.f @ ab.T) + (ab * ab).sum(1)
            ) / WIDTH
            best = float(np.mean((pair[0] - pair[1]) ** 2))
            winner = None
            for n in WINDOWS[:2] if interrupt else WINDOWS:
                count = self.frames - n + 1
                angle = (
                    torch.remainder(self.y[n - 1 :] - self.y[:count] + np.pi, 2 * np.pi)
                    - np.pi
                )
                score = (
                    costs[1 : count + 1, 0]
                    + costs[n - 1 :, 1]
                    + 0.08 * angle.square()
                    + 0.0005
                )
                score.masked_fill_((self.quick_excluded if quick else self.excluded)[:count], torch.inf)
                score[self.invalid[n]] = torch.inf
                val, idx = torch.min(score, dim=0)
                if val.item() < best:
                    best = val.item()
                    winner = (idx.item(), n)
        if winner is None:
            return None
        i, n = winner
        clip = int(self.ends.searchsorted(i, side="right"))
        p = self.poses[i : i + n].copy()
        origin = p[0, HIPS].copy()
        origin[1] = 0
        from tools.play_seed_mm import heading

        p = yaw_rotate(p - origin, -heading(p)[0])
        return {
            "action": "bridge",
            "name": self.names[clip],
            "start": i - (int(self.ends[clip - 1]) if clip else 0),
            "frames": np.rint(p.reshape(n, -1) * 1000).astype(int).tolist(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.data, args.output), flush=True)
