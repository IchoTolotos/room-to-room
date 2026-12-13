"""Portable scene bundles. Only explicit image, depth and camera data cross the training boundary."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def read_frames(root: Path) -> list[dict]:
    scene = json.loads((root / "scene.json").read_text())
    if scene["version"] != 1:
        raise ValueError("Unsupported scene format")
    validate_frames(scene["frames"])
    ids = [f["id"] for f in scene["frames"]]
    if not all(type(value) is int and value >= 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Use distinct non-negative integer frame IDs")
    if not all(type(f.get("holdout")) is bool for f in scene["frames"]):
        raise ValueError("Expected a boolean holdout field")
    if {f["holdout"] for f in scene["frames"]} != {False, True}:
        raise ValueError("Scene needs both training and held-out images")
    if any("group" in f for f in scene["frames"]):
        groups = {f.get("group") for f in scene["frames"] if f["holdout"]}
        if groups != {"on_path", "off_path"} or any(
            "group" in f for f in scene["frames"] if not f["holdout"]
        ):
            raise ValueError("Group labels must cover only the held-out cameras in both evaluation groups")
    return scene["frames"]


def restrict_training(frames: list[dict], selection: Path | None) -> list[dict]:
    """Restrict the RGB training budget while holding initialization and evaluation fixed."""
    if selection is None:
        return frames
    ids = json.loads(selection.read_text())["ids"]
    if not isinstance(ids, list) or not all(isinstance(name, str) for name in ids):
        raise ValueError("Selection requires a list of string IDs")
    chosen = set(ids)
    available = {str(f["id"]) for f in frames if not f["holdout"]}
    if len(chosen) != len(ids) or len(chosen) < 2 or not chosen.issubset(available):
        raise ValueError("Select distinct training IDs only. Need at least two.")
    return [f for f in frames if f["holdout"] or str(f["id"]) in chosen]


def add_selection(parser):
    parser.add_argument(
        "--selection",
        type=Path,
        help="JSON of training IDs for a fixed-initialization photo budget experiment",
    )


def validate_frames(frames):
    names = set()
    for frame in frames:
        name = frame["name"]
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or "\0" in name
            or Path(name).name != name
            or name in names
            or not name.endswith(".jpg")
        ):
            raise ValueError("Image names must be distinct JPEG basenames")
        names.add(name)
        k, pose = np.asarray(frame["k"]), np.asarray(frame["c2w"])
        if (
            k.shape != (3, 3)
            or pose.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(pose).all()
        ):
            raise ValueError(f"Bad camera matrix for {name}")
        r = pose[:3, :3]
        if (
            min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or np.linalg.det(r) < 0
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or type(frame["width"]) is not int
            or type(frame["height"]) is not int
            or min(frame["width"], frame["height"]) < 11
        ):
            raise ValueError(f"Invalid intrinsics, pose or split for {name}")


def load_photo(root: Path, frame: dict) -> np.ndarray:
    with Image.open(root / "images" / frame["name"]) as photo:
        if photo.size != (frame["width"], frame["height"]):
            raise ValueError(f"Image and calibration disagree for {frame['name']}")
        return np.array(photo.convert("RGB"))


def load_depth(root: Path, frame: dict) -> np.ndarray:
    path = root / "depth" / (Path(frame["name"]).stem + ".npy")
    depth = np.load(path, allow_pickle=False)
    if (
        depth.shape != (frame["height"], frame["width"])
        or (depth < 0).any()
        or (depth > np.finfo(np.float16).max).any()
        or not np.isfinite(depth).all()
    ):
        raise ValueError(f"Expected registered, non-negative Z depth with 0 for invalid pixels in {path}")
    return depth.astype(np.float16)


def cache(root: Path, training: list[dict], pin: bool):
    import torch

    def load(frame):
        def tensor(pixels):
            t = torch.from_numpy(pixels)
            return t.pin_memory() if pin else t

        photo = tensor(load_photo(root, frame))
        depth = tensor(load_depth(root, frame)) if (root / "depth").is_dir() else None
        return photo, depth

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(load, training))
