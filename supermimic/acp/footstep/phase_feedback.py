"""Learn a bounded timing correction for the original RoBan LMM from tracker rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .learned_motion import checksum
from .motion_codec import Q, QD
from ..robot import JOINT_NAMES

HISTORY = 4
MAX_SHIFT = 3  # measured at the 50 Hz controller rate


def observation(q, qd, reference, reference_rate):
    return torch.cat((q-reference, (qd-reference_rate)*.1, reference_rate*.1), dim=-1)


class PhaseFeedback(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Flatten(1), nn.Linear(HISTORY*63, 96), nn.SiLU(),
                         nn.Linear(96, 1), nn.Tanh())

    def fraction(self, state, measured, pose):
        obs = observation(measured[4][0].cpu(), measured[5][0].cpu(), pose[Q], pose[QD])
        history = (obs.expand(HISTORY, -1) if state.history is None
                   else torch.cat((state.history[1:], obs[None])))
        return float(self(history[None]).item())*.20, history


def signature(directory):
    return [checksum(directory/name) for name in ('model.pt', 'stepper.pt', 'projector.pt')]


def load(path, directory):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['lmm'] != signature(directory):
        raise ValueError("Phase feedback was trained for different LMM weights")
    net = PhaseFeedback().eval()
    net.load_state_dict(saved['model'])
    return net


def dataset(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    if not manifest['completed']:
        raise ValueError("Expected a completed rollout")
    values, indices = [], [[], []]
    count = 0
    for episode in manifest['attempts']:
        if not episode.get('successful') or 'samples' not in episode:
            continue
        with np.load(directory/episode['samples']) as sample:
            if tuple(sample['joint_names']) != tuple(JOINT_NAMES) or not np.isclose(sample['fps'], 50):
                raise ValueError("Unexpected rollout joints or sample rate")
            rows = np.concatenate([sample[k][:, -21:] for k in
                                   ('qpos', 'qvel', 'reference_qpos', 'reference_qvel')], axis=1)
        # Static windows cannot identify a timing shift.
        moving = np.sqrt(np.mean(rows[:, -21:]**2, axis=1)) > .2
        centers = np.arange(HISTORY-1+MAX_SHIFT, len(rows)-MAX_SHIFT)
        held = episode['upstream']['reference_start_frame_50hz']//300 % 7 == 2
        indices[int(held)].extend(count+centers[moving[centers]])
        values.append(rows)
        count += len(rows)
    if not all(indices):
        raise ValueError("Need moving windows in training and validation episodes")
    return torch.from_numpy(np.concatenate(values)).float(), [torch.tensor(i) for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('capture', 'lmm', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()
    if args.out.exists() or args.steps < 1:
        parser.error("Use a new output directory and a positive step count")
    hashes = signature(args.lmm)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows, (train, held) = dataset(args.capture)
    def batch(ids, shifts):
        ref = ids[:, None]+torch.arange(1-HISTORY, 1)
        measured = ref+shifts[:, None]
        return observation(rows[measured, :21], rows[measured, 21:42],
                           rows[ref, 42:63], rows[ref, 63:])
    ids = held[torch.randint(len(held), (2048,))]
    shifts = torch.randint(-MAX_SHIFT, MAX_SHIFT+1, ids.shape)
    val = batch(ids, shifts)
    net = PhaseFeedback()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0005)
    args.out.mkdir(parents=True)
    best = float('inf')
    for step in range(1, args.steps+1):
        ids = train[torch.randint(len(train), (256,))]
        delta = torch.randint(-MAX_SHIFT, MAX_SHIFT+1, ids.shape)
        loss = nn.functional.smooth_l1_loss(net(batch(ids, delta)).flatten(), delta/MAX_SHIFT)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                mae = (net(val).flatten()*MAX_SHIFT-shifts).abs().mean().item()
            print(f"step {step} held-out timing MAE {mae*20:.1f} ms", flush=True)
            if mae < best:
                best = mae
                torch.save(dict(lmm=hashes, model=net.state_dict()), args.out/'phase.pt')


if __name__ == '__main__':
    main()
