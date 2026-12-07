"""Make non-destructive SEED clip catalogs for locomotion review."""
import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path


CROUCH = re.compile(r"\b(?:crouch(?:es|ed|ing)?|squat(?:s|ted|ting)?)\b", re.I)
ROLL = re.compile(r"\b(?:roll(?:s|ed|ing)?|somersault(?:s|ed|ing)?|tumbl(?:e|es|ed|ing))\b", re.I)
SHOULDER_ROLL = re.compile(r"\broll(?:s|ed|ing)?\s+(?:(?:their|his|her|both|the)\s+)*shoulders?\b", re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Complete retarget with index.jsonl")
    parser.add_argument("--preview", action="append", type=Path, default=[],
                        help="Override matching playback paths, in increasing version order")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with (args.source / "motions.csv").open() as stream:
        meta = {r["filename"]: r for r in csv.DictReader(stream)}
    with (args.source / "events.jsonl").open() as stream:
        events = {r["filename"]: r["events"] for r in map(json.loads, stream)}
    with (args.data / "index.jsonl").open() as stream:
        catalog = {r["filename"]: r for r in map(json.loads, stream)}
    if meta.keys() != catalog.keys() or events.keys() != catalog.keys():
        raise ValueError("Source and retarget clip IDs differ")

    previews = {}
    for directory in args.preview:
        for file in directory.glob("clips/*/*/*_motion.npz"):
            previews[file.parent.name] = file
    groups = {k: [] for k in ("crouch", "roll", "remaining")}
    counts = Counter()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "screen.csv").open("w") as stream:
        report = csv.writer(stream)
        report.writerow(("filename", "group", "crouch_evidence", "roll_evidence", "playback_source"))
        for name, row in catalog.items():
            fields = [("filename", name), *((k,v) for k,v in meta[name].items() if k.startswith("content_"))]
            fields.extend((f"event {e['start_time']}-{e['end_time']}s", e["description"]) for e in events[name])
            reasons = {}
            for key, value in fields:
                value = value.replace("_", " ")
                if CROUCH.search(value):
                    reasons.setdefault("crouch", f"{key}: {value}")
                if ROLL.search(SHOULDER_ROLL.sub("", value)):
                    reasons.setdefault("roll", f"{key}: {value}")
            # A mixed clip is shown in both review catalogs and counted once in the report.
            tags = list(reasons) or ["remaining"]
            motion = previews.get(name, args.data / row["motion"])
            labels = motion.with_name("labels.json")
            if not motion.is_file() or not labels.is_file():
                raise FileNotFoundError(motion if not motion.is_file() else labels)
            for tag in tags:
                folder = args.out / tag
                groups[tag].append(dict(row, motion=os.path.relpath(motion, folder),
                                        labels=os.path.relpath(labels, folder)))
            counts["+".join(sorted(tags))] += 1
            report.writerow((name, "+".join(sorted(tags)), reasons.get("crouch",""),
                             reasons.get("roll",""), motion.parents[3].name))
    for tag, rows in groups.items():
        folder = args.out / tag
        folder.mkdir(exist_ok=True)
        (folder / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(dict(counts), "total",len(catalog))


if __name__ == "__main__":
    main()
