"""EMA rollouts in separate worlds for finding reset segments."""

import random
from copy import deepcopy
from contextlib import contextmanager

import numpy as np
import torch

from .env import TrackingSim
from .motion import BIN_FRAMES
from .reference_mimic import ReferenceTask


@contextmanager
def isolated_probe_rng(device):
    device = torch.device(device)
    devices = [device] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class BlinkProbe:
    def __init__(self, count, mdp, reference_cfg, env_options):
        self.task = ReferenceTask(reference_cfg, mdp)
        options = dict(env_options)
        for key in ("ground_friction_range", "box_friction_range"):
            bounds = options[key]
            if bounds is not None:
                options[key] = (sum(bounds) / 2.0,) * 2
        self.env = TrackingSim(
            count, mdp.motion, mdp, str(mdp.default_q.device), eval_mode=True, **options
        )

    @torch.no_grad()
    def run(self, policy):
        env = self.env
        motion = env.motion
        ids = torch.arange(env.N, device=env.device)
        order = torch.randperm(len(motion.names), device=env.device)
        clips = order[ids % len(order)]
        lo, hi = motion.clip_start[clips], motion.clip_end[clips]
        sampled = lo + (torch.rand(env.N, device=env.device) * (hi - lo)).long()
        earlier = torch.maximum(sampled - 2 * BIN_FRAMES, lo)
        frames = torch.where(ids % 2 == 0, lo, earlier)
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(ids, frames)
        history = env.observe()[:, None].expand(-1, policy.hist, -1)
        failures = []
        while not bool(env.done_eval.all()):
            command = self.task.command(env.state(), env.f, env.v)
            alive = ~env.done_eval
            transition = env.step(policy(history, command))
            failures.append(
                transition["f"][alive & transition["term"] & transition["valid"]]
            )
            env.f = torch.minimum(env.f, hi - 1)
            env.park_finished_terrains((alive & env.done_eval).nonzero().flatten())
            history = torch.cat((history[:, 1:], env.observe()[:, None]), dim=1)
        return torch.cat(failures)


class TiledBlinkProbe(BlinkProbe):
    """Bounded EMA rollouts on an independent stream, advanced between learner updates."""

    def __init__(self, count, mdp, reference_cfg, env_options, seed, tile_frames):
        import warp as wp

        self.device = mdp.default_q.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        wp.init()
        self.warp_stream = wp.stream_from_torch(self.stream)
        with self.on_stream():
            super().__init__(count, mdp, reference_cfg, env_options)
            self.delay_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.policy = None
        self.remaining = 0
        self.pending = None
        self.tile_frames = tile_frames
        # Cover all clips before repeating one. Visit their tiles in independently
        # shuffled cycles, deterministic from the sweep index even after resume.
        motion = self.env.motion
        self.first = motion.clip_start.tolist()
        self.last = motion.clip_end.tolist()
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(len(self.first))
        self.tiles = [
            rng.permutation(max(1, (b - a + tile_frames - 1) // tile_frames))
            for a, b in zip(self.first, self.last, strict=True)
        ]

    @contextmanager
    def on_stream(self):
        import warp as wp

        with (
            torch.cuda.stream(self.stream),
            wp.ScopedStream(self.warp_stream, sync_enter=False, sync_exit=False),
        ):
            yield

    def segments(self, sweep):
        frames, stops = [], []
        for j in range(sweep * self.env.N, (sweep + 1) * self.env.N):
            cycle, i = divmod(j, len(self.order))
            clip = self.order[i]
            tiles = self.tiles[clip]
            tile = self.first[clip] + self.tile_frames * int(tiles[cycle % len(tiles)])
            frames.append(max(self.first[clip], tile - 2 * BIN_FRAMES))
            stops.append(min(self.last[clip], tile + self.tile_frames))
        return frames, stops

    @torch.no_grad()
    def start(self, policy, sweep):
        if self.remaining or self.pending is not None:
            raise RuntimeError("A probe sweep is still active")
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        with self.on_stream():
            if self.policy is None:
                self.policy = deepcopy(policy).eval().requires_grad_(False)
            else:
                self.policy.load_state_dict(policy.state_dict())
            # Only the snapshot must finish before the learner next mutates EMA.
            main.wait_event(self.stream.record_event())
            frames, stops = self.segments(sweep)
            env = self.env
            env.reset(
                torch.arange(env.N, device=self.device),
                torch.tensor(frames, device=self.device),
            )
            self.stop = torch.tensor(stops, device=self.device)
            self.history = env.observe()[:, None].expand(-1, policy.hist, -1)
            self.alive = env.f < self.stop
            self.failed = torch.full_like(env.f, -1)
            self.remaining = max(b - a for a, b in zip(frames, stops, strict=True))

    @torch.no_grad()
    def collect(self, *, wait=False):
        """Transfer just the finished label buffer, not the live simulator."""
        if self.pending is None or (not wait and not self.pending.query()):
            return None
        main = torch.cuda.current_stream(self.device)
        main.wait_event(self.pending)
        self.failed.record_stream(main)
        self.pending = None
        return self.failed[self.failed >= 0]

    @torch.no_grad()
    def advance(self, budget):
        if self.pending is not None:
            return self.collect()
        if self.remaining == 0:
            return None
        env = self.env
        with self.on_stream():
            for _ in range(min(self.remaining, budget)):
                state = env.state()
                command = self.task.command(state, env.f, env.v)
                action = self.policy(self.history, command)
                env.advance_physics(action, generator=self.delay_rng)
                safe, valid, _ = env.state_guard(state, env.state())
                f1 = env.f + 1
                term = self.task.mdp.termination(safe, f1)
                self.failed = torch.where(self.alive & valid & term, env.f, self.failed)
                self.alive &= valid & ~term & (f1 < self.stop)
                env.f = torch.minimum(f1, self.stop - 1)
                env.a_prev = action
                self.history = torch.cat(
                    (self.history[:, 1:], env.observe()[:, None]), 1
                )
                self.remaining -= 1
            if not self.remaining:
                self.pending = self.stream.record_event()
        return None
