"""Build the viewer data from the three local runs, without any service calls."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from scipy.special import expit

from experiments.berlin.mask import build as build_masks
from room_to_room.render import browser_pose
from room_to_room.scene import read_frames
from room_to_room.spz import read_spz

HERE = Path(__file__).parent
# Review notes and normalized centres for the paired detail view.
MATCHES = {
    191: (
        "Living room",
        0.53,
        0.47,
        "Look at the necks of the instruments against the wall. Thin edges soften even when the shape of the room holds up.",
    ),
    445: (
        "Doorway",
        0.47,
        0.47,
        "The shelves give you a grid to check. Follow the vertical dividers, then look for the small objects between them.",
    ),
    514: (
        "Hallway",
        0.55,
        0.43,
        "Watch the top of the door frame. The compact models leave a haze across the opening into the next room.",
    ),
    863: (
        "Bedroom",
        0.77,
        0.67,
        "The window is almost white in the photo. The folds in the dark red bedding make a better test of fine detail.",
    ),
    1314: (
        "Reading corner",
        0.47,
        0.31,
        "The large blocks of colour in the posters survive. The lettering and narrow borders are harder to recover.",
    ),
    1142: (
        "Leaves",
        0.63,
        0.59,
        "The plant is close to the camera. Look between the leaves. Some of the shelf behind them has blended into the foreground.",
    ),
    1172: (
        "Behind the door",
        0.53,
        0.69,
        "Follow the white cupboard down to the floor. The dark bag beside it blurs into the door frame, especially in the compact models.",
    ),
}
NAMES = {
    "living": "Living room",
    "dining": "Dining table",
    "doorway": "Doorway",
    "hall": "Hallway",
    "bedroom": "Bedroom",
    "study": "Study",
    "library": "Reading corner",
}
# X right, Z down in the levelled scene. Bounds in scene units.
LEFT, TOP, WIDTH, HEIGHT = -6.5, -3.75, 14, 9
TILES = 8


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def miniature(a, output):
    """One opaque sample per occupied voxel, as xyz and RGB bytes for the article."""
    # Keep a section just above the floor, leaving enough of each wall to read the plan.
    low = np.array([-5.5, -1.23, -3.1], dtype=np.float32)
    high = np.array([6.46, 0.34, 4.93], dtype=np.float32)
    xyz = a["means"]
    alpha = expit(a["opacities"])
    keep = (alpha > 0.29) & ((xyz >= low) & (xyz <= high)).all(axis=1)
    cells = ((xyz[keep] - low) / 0.047).astype(np.int32)
    ids = cells @ np.array([65536, 256, 1])
    keys, inverse = np.unique(ids, return_inverse=True)
    total = np.bincount(inverse, alpha[keep])
    colors = (0.5 + 0.28209479 * a["sh0"][keep, 0]).clip(0, 1)
    rgb = [np.bincount(inverse, channel * alpha[keep]) / total for channel in colors.T]
    coords = [(keys >> shift) & 255 for shift in (16, 8, 0)]
    samples = np.stack([*coords, *(np.rint(c * 255) for c in rgb)], axis=-1)
    samples.astype(np.uint8).tofile(output)


def cutaway(model, output):
    """Opacity-weighted projection of SH-DC colours, with the ceiling and floor clipped."""
    a = read_spz(model)
    miniature(a, output.with_name("cutaway.bin"))
    x, y, z = a["means"].T
    alpha = expit(a["opacities"])
    rgb = (0.5 + 0.28209479 * a["sh0"][:, 0]).clip(0, 1)
    density = 110
    width, height = WIDTH * density, HEIGHT * density
    rows = np.floor((z - TOP) * density).astype(int)
    cols = np.floor((x - LEFT) * density).astype(int)
    keep = (
        (rows >= 0)
        & (rows < height)
        & (cols >= 0)
        & (cols < width)
        & (y > -1.02)
        & (y < 0.19)
        & (alpha > 0.15)
    )
    idx = rows[keep] * width + cols[keep]

    def project(values):
        grid = np.bincount(idx, values, minlength=height * width).reshape(height, width)
        return gaussian_filter(grid, 0.76)

    total = project(alpha[keep])
    weighted = [project(alpha[keep] * c[keep]) for c in rgb.T]
    colour = np.stack(weighted, axis=-1) / np.maximum(total[:, :, None], 1e-4)
    layer = np.dstack((colour * 0.75 + 0.23, 1 - np.exp(-2.2 * total)))
    Image.fromarray(np.rint(layer * 255).clip(0, 255).astype(np.uint8)).save(output, quality=91)


def match_photos(out, bundle, models):
    target = out / "matches"
    target.mkdir()
    rows = []
    summaries = {}
    scores = {}
    for label, root in models.items():
        report = read(root / "held-out" / "scores.json")
        summaries[label] = report["mean"]
        scores[label] = {int(Path(r["name"]).stem): r for r in report["views"]}
    for key, (name, x, y, note) in MATCHES.items():
        file = f"{key:08d}.jpg"
        shutil.copyfile(bundle / "images" / file, target / f"{key}-photo.jpg")
        with Image.open(bundle / "images" / file) as photo:
            photo.thumbnail((280, 160), Image.Resampling.LANCZOS)
            photo.save(target / f"{key}.webp", quality=86)
        values = {}
        for label, root in models.items():
            shutil.copyfile(root / "held-out" / file, target / f"{key}-{label}.jpg")
            row = scores[label][key]
            values[label] = dict(psnr=row["psnr"], ssim=row["ssim"])
        rows.append(dict(id=key, label=name, scores=values, detail=[x, y], note=note))
    return dict(matches=rows, means=summaries)


def gallery(out, posters):
    target = out / "rooms"
    target.mkdir()
    views = []
    for shot in read(HERE / "route.json"):
        key = shot["id"]
        image = posters / "images" / f"{key}-0000.jpg"
        shutil.copyfile(image, target / f"{key}.jpg")
        with Image.open(image) as jpg:
            jpg.thumbnail((280, 158), Image.Resampling.LANCZOS)
            jpg.save(target / f"{key}.webp", quality=86)
        views.append(dict(id=key, label=NAMES[key], fov=shot["fov"], pose=browser_pose(shot)))
    return views


def camera_info(f):
    m = np.asarray(f["c2w"])
    q = Rotation.from_matrix(m[:3, :3]).as_quat()
    fov = np.degrees(2 * np.arctan(0.5 * f["height"] / f["k"][1][1]))
    return dict(
        id=f["id"],
        position=m[:3, 3].round(5).tolist(),
        quaternion=q.round(7).tolist(),
        fov=round(fov, 4),
        holdout=f["holdout"],
    )


def map_data(bundle, results, out):
    frames = read_frames(bundle)
    plans = read(results / "alignment-incremental.json")
    filters = {name: list(map(int, plans[name]["ids"])) for name in ("linked", "backbone")}
    for label in ("uniform", "selected"):
        filters[label] = list(map(int, read(results / f"{label}.json")["ids"]))
    if any(set(ids) - {f["id"] for f in frames if not f["holdout"]} for ids in filters.values()):
        raise ValueError("Camera plans must only reference training images")
    target = out / "cameras"
    target.mkdir()
    # Read a single 8×8 sheet for any selected viewpoint, without preloading 1,511 photos.
    w, h = 240, 137
    for start in range(0, len(frames), TILES**2):
        grid = Image.new("RGB", (w * TILES, h * TILES))
        for i, f in enumerate(frames[start : start + TILES**2]):
            with Image.open(bundle / "images" / f["name"]) as im:
                im.draft("RGB", (w, h))
                tile = im.resize((w, h), Image.Resampling.LANCZOS)
                grid.paste(tile, ((i % TILES) * w, (i // TILES) * h))
        grid.save(target / f"{start // TILES**2}.webp", quality=79)
    cutaway(out / "apartment.spz", target / "section.webp")
    save(
        target / "index.json",
        dict(
            photos=list(map(camera_info, frames)),
            filters=filters,
            tiles=TILES,
            bounds=dict(left=LEFT, top=TOP, width=WIDTH, height=HEIGHT),
        ),
    )


def showcase(bundle, full, uniform, selected, posters, sequence, film, results, out):
    models = dict(full=full, uniform=uniform, selected=selected)
    out.mkdir(exist_ok=False, parents=True)
    stats = {}
    for key, folder in models.items():
        meta = read(folder / "run.json")
        data = folder / "scene.spz"
        if hashlib.sha256(data.read_bytes()).hexdigest() != meta["export"]["sha256"]:
            raise ValueError(f"{key} does not match the recorded export")
        stats[key] = {**meta["export"], "training": meta["training"], "steps": meta["steps"]}
    shutil.copyfile(full / "scene.spz", out / "apartment.spz")
    shutil.copyfile(uniform / "scene.spz", out / "light.spz")
    shutil.copyfile(film, out / "walkthrough.mp4")
    save(
        out / "index.json",
        dict(
            rooms=gallery(out, posters),
            models=stats,
            walk=dict(
                light={**stats["uniform"], "file": "light.spz"},
                detail={**stats["full"], "file": "apartment.spz"},
            ),
            **match_photos(out, bundle, models),
        ),
    )
    map_data(bundle, results, out)
    build_masks(sequence, out / "completion")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "full", "uniform", "selected", "posters", "sequence", "film", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--results", type=Path, default=HERE / "results")
    showcase(**vars(p.parse_args()))
