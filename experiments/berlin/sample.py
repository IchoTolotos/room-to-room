"""Recreate the bundled 48-photo example from the public quarter-size frames."""

import argparse
from pathlib import Path

from PIL import Image

from room_to_room.colmap import read_views


def sample(source, out):
    views = read_views(source / "sparse" / "0")
    out.mkdir(parents=True, exist_ok=False)
    for i, frame in enumerate(views[156:204], start=156):
        with Image.open(source / "images_4" / frame.name) as src:
            image = src.convert("RGB").resize((640, 365), Image.Resampling.LANCZOS)
            image.info.clear()
            image.save(out / f"view-{i:04d}.jpg", quality=92, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    sample(**vars(p.parse_args()))
