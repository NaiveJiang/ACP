"""Trim a mapped source and its mirror at a raw source-row boundary."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from supermimic.acp.footstep.motion_matching import upstream_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-roban", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--first-row", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.upstream_roban.resolve() in args.out.resolve().parents:
        parser.error("Use a new destination outside the source library")
    manifest = upstream_manifest(args.upstream_roban)
    affected = [c for c in manifest["clips"] if c["raw_motion"] == args.source
                and c["source_row_start"] < args.first_row]
    if not affected:
        parser.error("No matching clip starts before the requested row")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "library"
        shutil.copytree(args.upstream_roban, out)
        for c in affected:
            path = out / "reference" / (c["case"] + "_labels.npz")
            with np.load(path) as data:
                rows = data["source_row"]
                if len(rows) != c["frames"] or np.any(np.diff(rows) < 0):
                    raise ValueError(f"Unexpected source row order in {path}")
                start = int(np.searchsorted(rows, args.first_row))
                if not 0 < start < len(rows) - 60:
                    raise ValueError(f"Trim would leave an unusable clip in {path}")
                if any(data[k].ndim == 0 or len(data[k]) != len(rows) for k in data.files):
                    raise ValueError(f"Expected frame-aligned labels in {path}")
                retained = {k: data[k][start:] for k in data.files}
            np.savez_compressed(path, **retained)
            c["frames"] -= start
            c["source_row_start"] = args.first_row
            if "database_start" in c:
                c["database_start"] += start
            print(f"{c['case']}: removed {start} frames, retained {c['frames']}")
        (out / "reference" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(args.out)


if __name__ == "__main__":
    main()
