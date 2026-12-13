"""Replay the LiteGS room split and recover the original SPZ from the static viewer."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "results/rooms"
ASSETS = HERE.parents[1] / "viewer/public/berlin"
ROOMS = ("bathroom", "living", "kitchen", "bedroom", "hall", "study")


def classify(x, z):
    """Door and wall positions in the levelled Berlin floor plan, in scene units."""
    return np.select(
        [
            x >= 2.325,
            (x > -0.945) & (z >= -1.55),
            (x <= -0.945) & (z >= 1.13),
            (x < -2.40) & (z < -0.963),
            (x < -2.561) & (z >= -0.963),
        ],
        ["living", "bedroom", "study", "bathroom", "kitchen"],
        default="hall",
    )


def assignments(frames):
    train = [frame for frame in frames if not frame["holdout"]]
    positions = np.array([frame["c2w"] for frame in train])[:, :3, 3]
    angle = np.deg2rad(-4.45)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
    x, _, z = (positions @ rotation.T).T
    # A camera near a doorway can teach both rooms. Count it once per room.
    neighbours = [classify(x + dx, z + dz) for dx, dz in product((-0.165, 0, 0.165), repeat=2)]
    ids = np.array([frame["id"] for frame in train])
    return {room: ids[np.any(np.array(neighbours) == room, axis=0)].tolist() for room in ROOMS}


def replay():
    frames = json.loads((RECORDS / "scene.json").read_text())["frames"]
    groups = assignments(frames)
    reference = json.loads((RECORDS / "rooms.json").read_text())
    run = json.loads((RECORDS / "run.json").read_text())
    recipe = json.loads((RECORDS / "recipe.json").read_text())
    steps = 0
    for room, ids in groups.items():
        epochs = recipe["EPOCHS"]
        count = len(ids) * epochs
        if ids != reference[room]["input_ids"] or count != reference[room]["steps"]:
            raise ValueError(f"{room} differs from the recorded training split")
        steps += count
        print(f"{room:10}  {len(ids):3} photos  {count:6} steps")
    unique = set().union(*groups.values())
    if unique != {f["id"] for f in frames if not f["holdout"]}:
        raise ValueError("Incomplete training split")
    steps += len(unique) * (run["joint"]["epochs"] + run["bounded"]["epochs"])
    if steps != run["steps"]:
        raise ValueError("Inconsistent joint training schedule")
    print(f"{len(unique)} unique photos, {steps:,} steps including joint refinement")


def export(destination):
    """Concatenate compressed bytes without re-encoding or overwriting an existing file."""
    manifest = json.loads((ASSETS / "index.json").read_text())
    expected = json.loads((RECORDS / "run.json").read_text())["export"]
    digest = hashlib.sha256()
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("xb") as out:
        try:
            for name in manifest["files"]["full"]:
                with (ASSETS / name).open("rb") as part:
                    while block := part.read(1024 * 1024):
                        digest.update(block)
                        out.write(block)
            if out.tell() != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError("Assembled SPZ does not match the recorded export")
        except Exception:
            destination.unlink()
            raise
    print(f"{digest.hexdigest()}  {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="also save the full six-room model as one SPZ")
    args = parser.parse_args()
    replay()
    if args.export:
        export(args.export)
