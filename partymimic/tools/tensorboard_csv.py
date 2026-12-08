"""Stream PartyMimic's training CSV into TensorBoard."""

import argparse
import csv
import math
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--once", action="store_true", help="export existing rows and exit")
    args = parser.parse_args()
    csv_path = args.run_dir / "train_log.csv"
    if not csv_path.is_file():
        parser.error(f"training log not found at {csv_path}")

    last_step = -1
    with SummaryWriter(str(args.run_dir / "tensorboard"), purge_step=0) as writer:
        try:
            while True:
                with csv_path.open(newline="") as source:
                    for row in csv.DictReader(source):
                        if None in row or None in row.values() or row.get("iteration") == "iteration":
                            continue
                        step = int(row.pop("iteration"))
                        if step <= last_step:
                            continue
                        for name, value in row.items():
                            scalar = float(value) if value else math.nan
                            if math.isfinite(scalar):
                                writer.add_scalar(name, scalar, step)
                        last_step = step
                writer.flush()
                if args.once:
                    break
                time.sleep(2)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
