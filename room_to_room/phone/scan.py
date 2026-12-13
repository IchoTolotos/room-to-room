"""Local input contract for phone poses and co-timed, registered depth."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..folds import read_fold
from ..scene import validate_frames

PHOTO_W, PHOTO_H = 4032, 3024
SAME_SURFACE = 1.03


@dataclass(frozen=True)
class Frame:
    id: str
    c2w_cv: np.ndarray
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    doorway: bool
    holdout: bool
    image: Path
    depth: Path
    group: str | None = None


@dataclass(frozen=True)
class Scan:
    frames: list[Frame]


def read_depth(path: Path):
    with np.load(path, allow_pickle=False) as data:
        depth, confidence = data["depth"], data["confidence"]
    if (
        depth.ndim != 2
        or min(depth.shape) < 2
        or depth.shape != confidence.shape
        or not np.issubdtype(depth.dtype, np.floating)
        or np.isinf(depth).any()
        or (depth < 0).any()
        or confidence.dtype != np.uint8
        or (confidence > 2).any()
    ):
        raise ValueError(f"{path.name} needs a positive Z map and uint8 confidence 0, 1 or 2")
    return depth.astype(np.float32), confidence


def load_scan(root: Path, *, refine: bool = False, holdout: Path | None = None):
    manifest = json.loads((root / "frames.json").read_text())
    if manifest["version"] != 1:
        raise ValueError("Unsupported phone format")
    groups = read_fold(holdout, [f["id"] + ".jpg" for f in manifest["frames"]]) if holdout else {}
    frames, validation = [], []
    for item in manifest["frames"]:
        key = item["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key):
            raise ValueError("Expected a simple frame ID")
        image, depth = root / "images" / (key + ".jpg"), root / "depth" / (key + ".npz")
        if not image.resolve().is_relative_to(root.resolve()) or not depth.resolve().is_relative_to(
            root.resolve()
        ):
            raise ValueError(f"Input {key} escapes scan directory")
        with Image.open(image) as photo:
            w, h = photo.size
        raw, _ = read_depth(depth)
        if raw.shape[0] * w != raw.shape[1] * h:
            raise ValueError(f"Depth of {key} must cover the same field of view as its photo")
        k = np.asarray(item["k"], dtype=float)
        camera = np.asarray(item["camera_to_world"], dtype=float)
        if k.shape != (3, 3) or camera.shape != (4, 4) or k[0, 1] or k[1, 0]:
            raise ValueError("Expected a zero-skew 3x3 matrix and a 4x4 camera pose")
        if refine and ((w, h) != (PHOTO_W, PHOTO_H) or not np.isclose(k[0, 0], k[1, 1])):
            raise ValueError("Refinement requires 4032 × 3024 images and square pixels")
        # ARKit's native camera is RUB. OpenCV and gsplat are RDF.
        pose = camera @ np.diag([1, -1, -1, 1])
        doorway = item.get("doorway", False)
        held = image.name in groups if groups else item["holdout"]
        if type(doorway) is not bool or type(held) is not bool:
            raise ValueError("doorway and holdout are booleans")
        frames.append(
            Frame(
                key,
                pose,
                w,
                h,
                k[0, 0],
                k[1, 1],
                k[0, 2],
                k[1, 2],
                doorway,
                held,
                image,
                depth,
                groups.get(image.name),
            )
        )
        validation.append(dict(name=image.name, c2w=pose, k=k, width=w, height=h))
    validate_frames(validation)
    if sum(not f.holdout for f in frames) < 3 or not any(f.holdout for f in frames):
        raise ValueError("Provide at least three training photos and one held-out photo")
    return Scan(frames)


def depth_at_pixels(depth, conf, W, H, px, py):
    """Bilinear depth only within a single surface and at the highest confidence. Unknown is NaN."""
    h, w = depth.shape
    u = (np.asarray(px) + 0.5) * w / W - 0.5
    v = (np.asarray(py) + 0.5) * h / H - 0.5
    x = np.clip(np.floor(u).astype(int), 0, w - 2)
    y = np.clip(np.floor(v).astype(int), 0, h - 2)
    fx = np.clip(u - x, 0, 1)
    fy = np.clip(v - y, 0, 1)
    good = np.isfinite(depth) & (depth > 0) & (conf == 2)
    d = np.where(good, depth, 0)
    a, b, c, e = d[y, x], d[y, x + 1], d[y + 1, x], d[y + 1, x + 1]
    near = np.minimum(np.minimum(a, b), np.minimum(c, e))
    far = np.maximum(np.maximum(a, b), np.maximum(c, e))
    valid = (
        (near > 0)
        & (far <= near * SAME_SURFACE)
        & (u >= -0.5)
        & (u <= w - 0.5)
        & (v >= -0.5)
        & (v <= h - 0.5)
    )
    z = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy
    return np.where(valid, z, np.nan)
