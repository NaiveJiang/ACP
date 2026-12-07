"""Rank S17 clips by their largest lower-body joint change between adjacent frames."""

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
    with (args.data / "index.jsonl").open() as stream:
        for entry in map(json.loads, stream):
            with np.load(args.data / entry["motion"], allow_pickle=False) as archive:
                names = archive["joint_names"].tolist()
                legs = [j for j, name in enumerate(names) if name.startswith("leg_")]
                q = archive["joint_pos"][:, np.array(legs) + 7]
            velocity = np.rad2deg(np.diff(q, axis=0))
            f, j = np.unravel_index(np.argmax(abs(velocity)), velocity.shape)
            accel = np.diff(velocity, axis=0)
            rows.append(
                (
                    entry["filename"],
                    int(f + 2),
                    names[legs[j]],
                    round(float(abs(velocity[f, j])), 3),
                    round(float(np.sqrt(np.mean(accel**2))), 3) if len(accel) else None,
                )
            )
    rows.sort(key=lambda r: r[3], reverse=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "clip",
                "frame_1based",
                "joint",
                "max_deg_per_frame",
                "leg_accel_rms_deg_per_frame2",
            )
        )
        writer.writerows(rows)
    print(
        f"{len(rows)} clips; {sum(row[3] >= 25 for row in rows)} at or above 25 deg/frame; {args.out}"
    )


if __name__ == "__main__":
    main()
