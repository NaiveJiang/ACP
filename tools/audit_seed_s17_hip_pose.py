"""Screen for sustained extreme hip angles in exported S17 reference motions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with (args.data / "index.jsonl").open() as stream:
        for entry in map(json.loads, stream):
            with np.load(args.data / entry["motion"], allow_pickle=False) as motion:
                names = motion["joint_names"].tolist()
                cols = [
                    7 + names.index(f"leg_{s}{i}_joint") for s in "lr" for i in (2, 3)
                ]
                angles = np.abs(np.rad2deg(motion["joint_pos"][:, cols]))
                fps = float(motion["fps"])
            extreme = np.any(angles >= [60, 90, 60, 90], axis=1)
            edges = np.flatnonzero(np.diff(np.r_[False, extreme, False])).reshape(-1, 2)
            if len(edges):
                start, end = max(edges, key=lambda pair: pair[1] - pair[0])
                rows.append(
                    (
                        entry["filename"],
                        int(start + 1),
                        int(end),
                        round((end - start) / fps, 3),
                        round(extreme.mean(), 4),
                    )
                )
    rows.sort(key=lambda row: row[3], reverse=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "clip",
                "start_frame_1based",
                "end_frame_inclusive",
                "longest_seconds",
                "fraction",
            )
        )
        writer.writerows(rows)
    print(
        f"{sum(row[3] >= 0.5 for row in rows)} clips with at least 0.5 s of extreme hip angles"
    )


if __name__ == "__main__":
    main()
