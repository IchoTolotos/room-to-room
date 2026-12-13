"""Exchange novel views with an external completion model through local files."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .scene import validate_frames


def load_teachers(root: Path, real: list[dict]):
    """Accept an RGB prediction only where an explicit, aligned confidence mask is nonzero."""
    manifest = json.loads((root / "views.json").read_text())
    if manifest["version"] != 1 or not manifest["views"]:
        raise ValueError("Expected at least one masked novel view")
    views = manifest["views"]
    validate_frames(views)
    names = {f["name"] for f in real}
    poses = np.asarray([f["c2w"] for f in real])
    samples = []
    for frame in views:
        name = frame["name"]
        if name in names or np.any(np.max(abs(poses - frame["c2w"]), axis=(1, 2)) < 1e-5):
            raise ValueError(f"{name} overlaps an existing camera. Supply novel viewpoints only.")
        mask_path = root / "masks" / (Path(name).stem + ".png")
        with Image.open(root / "images" / name) as photo, Image.open(mask_path) as mask:
            if (
                photo.size != (frame["width"], frame["height"])
                or mask.size != photo.size
                or mask.mode != "L"
            ):
                raise ValueError(f"{name} needs a calibrated RGB photo and an aligned 8-bit grey mask")
            weight = np.array(mask)
            if not weight.any() or weight.min() > 0:
                raise ValueError(f"{name} must mark both observed and missing pixels")
            samples.append((np.array(photo.convert("RGB")), weight))
    return views, samples
