"""Precompute admissible SOMA windows per labelled event and motion constraint."""

import numpy as np


def build_windows(kin, events, spec):
    _, action, secs, target = spec
    result = np.full((len(events), 2), -1, dtype=np.int32)
    turning = action.startswith("turn_") or action == "reversal"
    lengths = range(12, 91, 3) if turning else [round(secs * 30)]
    # Contiguous arrays keep scanning the 30 Hz skeleton index CPU-cache friendly.
    h = np.ascontiguousarray(kin.p[:, 0][:, [0, 2]])
    y = kin.y
    for base in range(0, len(events), 1024):
        chunk = events[base : base + 1024]
        bounds = np.asarray([kin.bounds[n] for n, _ in chunk])
        lo = bounds[:, 0] + np.maximum(
            0,
            np.ceil(np.array([e["start_time"] for _, e in chunk]) * 30 - 1e-4).astype(
                int
            ),
        )
        hi = np.minimum(
            bounds[:, 1],
            bounds[:, 0]
            + np.rint(np.array([e["end_time"] for _, e in chunk]) * 30).astype(int),
        )
        counts = np.maximum(0, (hi - lo - 1) // 3 + 1)
        counts[np.array([e["end_time"] - e["start_time"] < secs for _, e in chunk])] = 0
        offsets = np.cumsum(counts) - counts
        event = np.repeat(np.arange(len(chunk)), counts)
        starts = lo[event] + 3 * (np.arange(len(event)) - offsets[event])
        best = np.full(len(chunk), np.inf)
        for n in lengths:
            valid = starts + n <= hi[event]
            i = starts[valid]
            ids = event[valid]
            if not len(i):
                continue
            j = i + n - 1
            diff = h[j] - h[i]
            angle = np.degrees(y[j] - y[i])
            if turning:
                error = abs(
                    (abs(angle) if action in ("turn_any", "reversal") else angle)
                    - target
                )
                keep = error <= 12
                if not keep.any():
                    continue
                i, j, ids, error, diff = (
                    i[keep],
                    j[keep],
                    ids[keep],
                    error[keep],
                    diff[keep],
                )
                cost = error / 12
                ok = np.ones(len(i), dtype=bool)
                if action == "turn_any":
                    travel = np.linalg.norm(diff, axis=1)
                    ok = travel < 0.4
                    cost += travel
                if action == "reversal":
                    k = min(6, (n - 1) // 3)
                    a, b = h[i + k] - h[i], h[j] - h[j - k]
                    va, vb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
                    cosine = (a * b).sum(1) / np.maximum(va * vb, 1e-9)
                    ok = (cosine <= np.cos(np.radians(155))) & (
                        np.minimum(va, vb) * 30 / k
                        >= (0.8 if "跑" in spec[0] else 0.35)
                    )
            else:
                c, s = np.cos(y[i]), np.sin(y[i])
                vx = (c * diff[:, 0] - s * diff[:, 1]) * 30 / (n - 1)
                vz = (s * diff[:, 0] + c * diff[:, 1]) * 30 / (n - 1)
                if action == "idle":
                    speeds = np.linalg.norm(h[i + 1] - h[i], axis=1)
                    for k in range(1, n - 1):
                        speeds += np.linalg.norm(h[i + k + 1] - h[i + k], axis=1)
                    mean = speeds * 30 / (n - 1)
                    ok = mean <= target[1]
                    cost = mean
                else:
                    primary, other = (
                        (vx, vz) if action.startswith("sidestep") else (vz, vx)
                    )
                    low, high = target
                    ok = (
                        (primary >= low)
                        & (primary <= high)
                        & (abs(other) <= 0.45 * abs(primary))
                    )
                    cost = abs(primary - (low + high) / 2) / (high - low) + abs(other)
                if not ok.any():
                    continue
                i, ids, cost = i[ok], ids[ok], cost[ok]
                angles = np.lib.stride_tricks.sliding_window_view(y, n)[i]
                spread = np.degrees(np.ptp(angles, axis=1))
                ok = (spread < 15) if action == "idle" else (spread <= 30)
                cost += spread / (100 if action == "idle" else 45)
            i, ids, cost = i[ok], ids[ok], cost[ok]
            if not len(i):
                continue
            # One minimum per event, earliest window for ties.
            group = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
            group_ids = ids[group]
            mins = np.minimum.reduceat(cost, group)
            lookup = np.full(len(chunk), np.inf)
            lookup[group_ids] = mins
            winners = np.flatnonzero(cost == lookup[ids])
            ws = winners[np.r_[True, np.diff(ids[winners]) != 0]]
            ws = ws[cost[ws] < best[ids[ws]]]
            g = ids[ws]
            best[g] = cost[ws]
            result[base + g, 0] = i[ws] - bounds[g, 0]
            result[base + g, 1] = n
    return result
