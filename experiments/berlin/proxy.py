"""Exercise the RGB-D solver with public photos and sparse proxy depth, without a phone.

Use only as a wiring check. Camera priors and depth both come from the same
reconstruction. We treat a scene unit as a metre for this fixture only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from room_to_room.colmap import level_world, read_points, read_views

HELD = 191
IDS = {173, 194, 172, 179, HELD, 183, 176, 178, 169, 174, 175}


def depth_proxy(xyz, view, k):
    camera = (xyz - view.c2w[:3, 3]) @ view.c2w[:3, :3]
    projected = camera @ k.T
    projected = projected[(projected[:, 2] > 0.5) & (projected[:, 2] < 5)]
    pixels = projected[:, :2] / projected[:, 2:] / (4032 / 256)
    inside = ((pixels >= 0) & (pixels < [256, 192])).all(axis=1)
    yy, xx = np.mgrid[:192, :256]
    # The nearest projected feature is just a stand-in for a co-timed depth sample.
    distance, idx = cKDTree(pixels[inside]).query(np.stack([xx + 0.5, yy + 0.5], axis=2))
    return np.where(distance < 1.6, projected[inside, 2][idx], 0).astype(np.float32)


def create(source, out):
    sparse = source / "sparse/0"
    views = read_views(sparse)
    transform = level_world(views, 1.0)
    xyz, _ = read_points(sparse / "points3D.bin", {HELD})
    chosen = [v for v in views if v.id in IDS]
    if len(chosen) != len(IDS) or any((v.width, v.height) != (4000, 2280) for v in chosen):
        raise ValueError("This exercise expects the original undistorted Berlin calibration")
    out.mkdir(exist_ok=False, parents=True)
    (out / "images").mkdir()
    (out / "depth").mkdir()
    frames = []
    for view in chosen:
        # Centre crop 4000 × 2280 to 4:3 and resample to the solver's sensor grid.
        k = view.k.copy()
        k[0, 2] -= 480
        k[:2] *= 4032 / 3040
        k[0, 0] = k[1, 1] = (k[0, 0] + k[1, 1]) / 2
        key = str(view.id)
        with Image.open(source / "images" / view.name) as im:
            if im.size != (4000, 2280):
                raise ValueError("Use the full-resolution photos in images/")
            photo = (
                im.convert("RGB").crop((480, 0, 3520, 2280)).resize((4032, 3024), Image.Resampling.LANCZOS)
            )
            photo.info.clear()
            photo.save(out / "images" / (key + ".jpg"), quality=96, subsampling=0)
        z = depth_proxy(xyz, view, k)
        np.savez(out / "depth" / (key + ".npz"), depth=z, confidence=np.where(z > 0, 2, 0).astype(np.uint8))
        pose = transform @ view.c2w @ np.diag([1, -1, -1, 1])
        frames.append(dict(id=key, k=k.tolist(), camera_to_world=pose.tolist(), holdout=view.id == HELD))
    (out / "frames.json").write_text(json.dumps(dict(version=1, frames=frames), indent=2) + "\n")
    print(f"Made {len(frames)} posed views with proxy depth. No sensor measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    create(**vars(parser.parse_args()))
