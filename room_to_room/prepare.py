"""Prepare one portable scene from undistorted images and a COLMAP sparse reconstruction."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .colmap import View, level_world, read_points, read_views
from .folds import read_fold


def split(views: list[View], every: int) -> set[int]:
    """Systematic holdout in filename order, including the first image."""
    if every < 2 or len(views) < 4:
        raise ValueError("Need at least four views and a holdout interval of two or more")
    return {v.id for v in views[::every]}


def make_frame(view: View, source: Path, out: Path, transform: np.ndarray, width: int, held: bool) -> dict:
    filename = f"{view.id:08d}.jpg"
    path = (source / view.name).resolve()
    if not path.is_relative_to(source.resolve()):
        raise ValueError(f"{view.name} escapes the image directory")
    with Image.open(path) as image:
        if abs(image.height / image.width * view.width - view.height) > max(1, view.width / image.width):
            raise ValueError(f"Aspect ratio of {view.name} differs from its calibrated camera")
        w = width or image.width
        if w > image.width:
            raise ValueError(f"Requested width exceeds the input resolution of {view.name}")
        h = round(view.height * w / view.width)
        if min(w, h) < 11:
            raise ValueError("The image must be at least 11 pixels on both axes to score SSIM")
        # Re-encode without EXIF, profiles, comments or camera metadata.
        pixels = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        pixels.info.clear()
        pixels.save(out / "images" / filename, quality=97, subsampling=0)
    k = np.diag([w / view.width, h / view.height, 1]) @ view.k
    c2w = transform @ view.c2w
    c2w[:3, :3] /= np.linalg.norm(transform[0, :3])
    return dict(
        name=filename,
        source=view.name,
        id=view.id,
        width=w,
        height=h,
        k=k.tolist(),
        c2w=c2w.tolist(),
        holdout=held,
    )


def prepare(
    scene: Path,
    out: Path,
    images: str,
    width: int,
    every: int,
    units_per_metre: float,
    jobs: int,
    holdout: Path | None = None,
):
    if width < 0 or not 1 <= jobs <= 32:
        raise ValueError("Width must be non-negative and jobs between 1 and 32")
    sparse = scene / "sparse" / "0"
    views = read_views(sparse)
    groups = read_fold(holdout, [v.name for v in views]) if holdout is not None else {}
    excluded = {v.id for v in views if v.name in groups} if groups else split(views, every)
    world = level_world(views, units_per_metre)
    xyz, rgb = read_points(sparse / "points3D.bin", excluded)
    xyz = xyz @ world[:3, :3].T + world[:3, 3]
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    np.savez(out / "seeds.npz", xyz=xyz.astype(np.float32), rgb=rgb)
    print(f"Preparing {len(views)} images and {len(xyz)} points", flush=True)

    def convert(view):
        f = make_frame(view, scene / images, out, world, width, view.id in excluded)
        if view.name in groups:
            f["group"] = groups[view.name]
        return f

    with ThreadPoolExecutor(jobs) as pool:
        frames = list(pool.map(convert, views))
    manifest = dict(version=1, world_from_colmap=world.tolist(), frames=frames)
    (out / "scene.json").write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Ready. {len(views) - len(excluded)} training views, {len(excluded)} held out.")


def add_parser(commands):
    p = commands.add_parser("prepare", help="Prepare undistorted COLMAP photographs for training")
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--images", default="images")
    p.add_argument("--width", type=int, default=0, help="Target width, default keeps original size")
    role = p.add_mutually_exclusive_group()
    role.add_argument("--holdout", type=Path, help="Use one JSON split from the folds command")
    role.add_argument("--every", type=int, default=16, help="Hold out every Nth frame in filename order")
    p.add_argument("--units-per-metre", type=float, default=1.0)
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(handler=prepare)
