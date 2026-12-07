"""Rank clips by abrupt changes of direction of individual arm joints at 30 Hz."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    with (args.data / "index.jsonl").open() as index:
        for clip in map(json.loads, index):
            with np.load(args.data / clip["motion"]) as data:
                names = data["joint_names"].tolist()
                ids = [i for i, n in enumerate(names) if n.startswith("zarm_")]
                delta = np.rad2deg(np.diff(data["joint_pos"][:, np.array(ids) + 7], axis=0))
            # Both sides of the reversal must move appreciably.
            reversal = np.where(delta[1:] * delta[:-1] < 0,
                                np.minimum(abs(delta[1:]), abs(delta[:-1])), 0)
            f, j = np.unravel_index(reversal.argmax(), reversal.shape) if reversal.size else (0, 0)
            peak = float(reversal[f, j]) if reversal.size else 0.
            count = np.count_nonzero((reversal >= 2).any(axis=1))
            rows.append((clip["filename"], round(peak, 4), count, f + 2 if peak else "", names[ids[j]] if peak else ""))
    rows.sort(key=lambda row: -row[1])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("clip", "peak_reversal_deg", "frames_reversing_2deg", "peak_frame_1based", "joint"))
        writer.writerows(rows)
    print(len(rows), "clips scanned")


if __name__ == "__main__":
    main()
