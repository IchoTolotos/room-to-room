"""Evaluate an entire missing pass against an interleaved control from the same model."""

import json
from pathlib import Path

from .metrics import summarize

PASSES = ("high", "middle", "low")
GROUPS = ("on_path", "off_path")


def grouped(data, expected):
    if not isinstance(data, dict) or set(data) != set(expected):
        raise ValueError(f"Provide exactly these groups: {', '.join(expected)}")
    labels = {}
    for key in expected:
        names = data[key]
        if not isinstance(names, list) or not names:
            raise ValueError(f"Group {key} needs a nonempty array of filenames")
        for name in names:
            if not isinstance(name, str) or not name or name in labels:
                raise ValueError("Each image must appear exactly once")
            labels[name] = key
    return labels


def folds(passes: Path, out: Path, every: int):
    if every < 2:
        raise ValueError("The control interval must be at least two")
    data = json.loads(passes.read_text())
    labels = grouped(data, PASSES)
    if any(len(frames) < 3 for frames in data.values()):
        raise ValueError("Each capture pass needs at least three photos")
    out.mkdir(parents=True, exist_ok=False)
    for missing in PASSES:
        control = [name for key in PASSES if key != missing for name in data[key][::every]]
        spec = dict(on_path=control, off_path=data[missing])
        split = dict(groups=spec, photos=sorted(labels))
        (out / f"{missing}.json").write_text(json.dumps(split, indent=2) + "\n")


def read_fold(path, photos):
    data = json.loads(path.read_text())
    labels = grouped(data["groups"], GROUPS)
    if data["photos"] != sorted(photos) or not set(labels).issubset(photos):
        raise ValueError("The fold must match this complete capture by filename")
    if len(photos) - len(labels) < 2:
        raise ValueError("Too few training photographs remain")
    return labels


def compare_groups(rows):
    if not any("group" in row for row in rows):
        return {}
    if {r.get("group") for r in rows} != set(GROUPS):
        raise ValueError("Grouped evaluation needs both on-path and off-path views")
    results = {}
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        results[group] = dict(count=len(subset), **summarize(subset))
    gap = results["on_path"]["psnr"] - results["off_path"]["psnr"]
    return dict(groups=results, psnr_gap_db=gap)


def add_parser(commands):
    p = commands.add_parser("folds", help="Plan high, middle and low leave-one-pass-out evaluations")
    p.add_argument("passes", type=Path, help="JSON of high, middle and low filename arrays")
    p.add_argument("out", type=Path)
    p.add_argument("--every", type=int, default=10, help="On-path control interval in each remaining pass")
    p.set_defaults(handler=folds)
