"""Render a reproducible camera path through a packed model, independent of the browser."""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .evaluate import save_rgb
from .spz import read_spz


def look_at(eye, focus):
    """Y-up world, right/down/forward camera axes, level horizon."""
    eye = np.asarray(eye, dtype=float)
    focus = np.asarray(focus, dtype=float)
    if eye.shape != (3,) or focus.shape != (3,):
        raise ValueError("Expected three coordinates each for eye and focus")
    forward = focus - eye
    right = np.cross(forward, [0, 1, 0])
    if not np.isfinite([eye, forward]).all() or np.linalg.norm(right) < 1e-8:
        raise ValueError("Camera and focus need distinct finite horizontal coordinates")
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = eye
    return pose


def path_frame(shot, step, steps, width, height):
    """Travel around a fixed point with sinusoidal easing. The last sample wraps to the first."""
    if steps < 1 or min(width, height) < 11 or not 5 <= shot["fov"] < 160:
        raise ValueError("Expected positive frame count, usable image size and vertical FOV in [5,160)")
    start = look_at(shot["eye"], shot["focus"])
    fraction = 0.5 - 0.5 * np.cos(2 * np.pi * step / steps)
    travel = np.array(shot.get("travel", [0, 0, 0]), dtype=float)
    if travel.shape != (3,) or not np.isfinite(travel).all():
        raise ValueError("Travel must be a finite XYZ vector")
    eye = start[:3, 3] + start[:3, :3] @ travel * fraction
    matrix = look_at(eye, shot["focus"])
    f = height / (2 * np.tan(np.deg2rad(shot["fov"]) / 2))
    k = [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]
    return dict(name=f"{shot['id']}-{step:04d}.jpg", width=width, height=height, k=k, c2w=matrix.tolist())


def browser_pose(shot):
    matrix = look_at(shot["eye"], shot["focus"])
    return dict(
        position=matrix[:3, 3].tolist(),
        quaternion=Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
        coordinate_system="rdf",
    )


def render_path(
    model: Path, route: Path, out: Path, width: int, height: int, frames: int, shot: str | None, mask: bool
):
    import torch

    from .model import cameras, render

    shots = json.loads(route.read_text())
    ids = {s["id"] for s in shots}
    if not ids or len(ids) != len(shots) or any(not re.fullmatch(r"[a-z0-9-]+", key) for key in ids):
        raise ValueError("Use unique lowercase shot IDs with letters, digits or hyphens")
    if shot is not None and shot not in ids:
        raise ValueError(f"No shot named {shot}")
    if not 1 <= frames <= 10000:
        raise ValueError("Choose 1 to 10000 frames per shot")
    views = [
        path_frame(s, i, frames, width, height)
        for s in shots
        if shot in (None, s["id"])
        for i in range(frames)
    ]
    arrays = read_spz(model)
    params = {name: torch.as_tensor(x, device="cuda") for name, x in arrays.items()}
    degree = round((arrays["shN"].shape[1] + 1) ** 0.5) - 1
    view, k = cameras(views)
    (out / "images").mkdir(parents=True, exist_ok=False)
    if mask:
        (out / "masks").mkdir()
    with torch.inference_mode():
        for i, frame in enumerate(views):
            rgb, alpha, _ = render(params, view[i], k[i], width, height, degree)
            save_rgb(out / "images" / frame["name"], rgb[0].clamp(0, 1).cpu().numpy())
            if mask:
                # A starting mask for manual review. Low opacity alone does not establish a blind spot.
                weights = (1 - 2 * alpha[0, ..., 0]).clamp(0, 1).cpu().numpy()
                name = Path(frame["name"]).stem + ".png"
                Image.fromarray(np.rint(weights * 255).astype(np.uint8)).save(out / "masks" / name)
    (out / "views.json").write_text(json.dumps(dict(version=1, views=views), allow_nan=False) + "\n")
    print(f"Rendered {len(views)} images to {out}")


def add_parser(commands):
    p = commands.add_parser(
        "render", help="Render stills or frame sequences from a JSON camera path on CUDA"
    )
    p.add_argument("model", type=Path)
    p.add_argument("route", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shot")
    p.add_argument("--width", default=1600, type=int)
    p.add_argument("--height", default=900, type=int)
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--mask", action="store_true", help="Write provisional low-opacity masks to review")
    p.set_defaults(handler=render_path)
