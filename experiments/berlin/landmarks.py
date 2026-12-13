"""Check packed models at sparse COLMAP observations excluded from training."""

import argparse
import json
from pathlib import Path

import numpy as np

from room_to_room.colmap import read_points
from room_to_room.scene import read_frames
from room_to_room.spz import read_spz


def reference(scene, sparse):
    frames = read_frames(scene)
    tracks = {f["id"]: [] for f in frames}
    points, _ = read_points(sparse, set(), tracks=tracks)
    transform = np.asarray(json.loads((scene / "scene.json").read_text())["world_from_colmap"])
    world = points @ transform[:3, :3].T + transform[:3, 3]
    for f in frames:
        if not f["holdout"]:
            continue
        pose = np.asarray(f["c2w"])
        xyz = (world[tracks[f["id"]]] - pose[:3, 3]) @ pose[:3, :3]
        u, v, z = (xyz[xyz[:, 2] > 0] @ np.asarray(f["k"]).T).T
        x, y = np.floor(u / z).astype(int), np.floor(v / z).astype(int)
        inside = (x >= 0) & (x < f["width"]) & (y >= 0) & (y < f["height"])
        yield f, x[inside], y[inside], z[inside]


def check(scene, sparse, model, out):
    import torch

    from room_to_room.model import cameras, render

    params = {name: torch.as_tensor(x, device="cuda") for name, x in read_spz(model).items()}
    degree = round((params["shN"].shape[1] + 1) ** 0.5) - 1
    ratios, opacity = [], []
    with torch.inference_mode():
        for f, x, y, z in reference(scene, sparse):
            view, k = cameras([f])
            rgbd, alpha, _ = render(params, view[0], k[0], f["width"], f["height"], degree, True)
            ratios.append(rgbd[0, y, x, 3].cpu().numpy() / z)
            opacity.append(alpha[0, y, x, 0].cpu().numpy())
    ratio, alpha = np.concatenate(ratios), np.concatenate(opacity)
    if not len(ratio) or not np.isfinite(ratio).all():
        raise ValueError("No valid landmark comparison")
    result = {
        "views": len(ratios),
        "observations": len(ratio),
        "low_opacity": int((alpha < 0.5).sum()),
        "median_absolute_relative_error": float(np.median(np.abs(ratio - 1))),
        "more_than_15_percent_near": int((ratio < 0.85).sum()),
        "more_than_15_percent_far": int((ratio > 1.15).sum()),
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "sparse", "model", "out"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
