"""Read the binary PINHOLE subset of COLMAP. Camera matrices use OpenCV's right/down/forward convention."""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class View:
    id: int
    name: str
    width: int
    height: int
    k: np.ndarray
    c2w: np.ndarray


def read(f: BinaryIO, fmt: str):
    record = struct.Struct("<" + fmt)
    data = f.read(record.size)
    if len(data) != record.size:
        raise ValueError(f"Truncated {f.name} at byte {f.tell()}")
    return record.unpack(data)


def _name(f: BinaryIO) -> str:
    name = bytearray()
    for _ in range(4096):
        ch = f.read(1)
        if ch == b"\0":
            text = name.decode("utf8")
            if not text or Path(text).is_absolute() or ".." in Path(text).parts or "\\" in text:
                raise ValueError("Unsafe image path in COLMAP model")
            return text
        if not ch:
            break
        name.extend(ch)
    raise ValueError("Missing or unterminated image name")


def read_views(folder: Path) -> list[View]:
    cameras = {}
    with (folder / "cameras.bin").open("rb") as f:
        for _ in range(read(f, "Q")[0]):
            cid, model, width, height = read(f, "iiQQ")
            if model == 0:
                fx, cx, cy = read(f, "3d")
                fy = fx
            elif model == 1:
                fx, fy, cx, cy = read(f, "4d")
            else:
                raise ValueError(f"Camera {cid} requires undistortion. Export a COLMAP PINHOLE model.")
            k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            if cid < 0 or min(fx, fy, width, height) <= 0 or not np.isfinite(k).all() or cid in cameras:
                raise ValueError(f"Invalid intrinsics or duplicate camera {cid}")
            cameras[cid] = (width, height, k)

    views, names, ids = [], set(), set()
    path = folder / "images.bin"
    size = path.stat().st_size
    with path.open("rb") as f:
        for _ in range(read(f, "Q")[0]):
            iid, *pose, cid = read(f, "i7di")
            name = _name(f)
            if (
                iid < 0
                or name in names
                or iid in ids
                or cid not in cameras
                or not np.isfinite(pose).all()
                or abs(np.linalg.norm(pose[:4]) - 1) > 1e-4
            ):
                raise ValueError(f"Invalid or duplicate image record {name}")
            ids.add(iid)
            names.add(name)
            n = read(f, "Q")[0]
            if n * 24 > size - f.tell():
                raise ValueError(f"Truncated point observations for {name}")
            f.seek(24 * n, 1)
            camera = np.eye(4)
            camera[:3, :3] = Rotation.from_quat(np.roll(pose[:4], -1)).as_matrix().T
            camera[:3, 3] = -camera[:3, :3] @ pose[4:]
            views.append(View(iid, name, *cameras[cid], camera))
    if not views:
        raise ValueError("No registered images")
    return sorted(views, key=lambda v: v.name)


def read_points(
    path: Path, excluded: set[int], *, tracks: dict[int, list[int]] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Discard points whose colour or position used any held-out image observation."""
    xyz, rgb = [], []
    with path.open("rb") as f:
        for _ in range(read(f, "Q")[0]):
            _, x, y, z, r, g, b, _, count = read(f, "Q3d3BdQ")
            if count > 1_000_000:
                raise ValueError("Invalid COLMAP track length")
            track = read(f, f"{2 * count}i")[::2]
            if not excluded.isdisjoint(track):
                continue
            if tracks is not None:
                for camera in track:
                    tracks[camera].append(len(xyz))
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    if len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError("Need at least four finite seed points after filtering")
    return np.asarray(xyz), np.asarray(rgb, dtype=np.uint8)


def level_world(views: list[View], units_per_metre: float) -> np.ndarray:
    """Centre the walk, put average camera up on +Y and orient the long horizontal axis along X."""
    if not np.isfinite(units_per_metre) or units_per_metre <= 0:
        raise ValueError("Scale must be finite and positive")
    poses = np.stack([view.c2w for view in views])
    up = -poses[:, :3, 1].mean(axis=0)
    if np.linalg.norm(up) < 0.25:
        raise ValueError("Inconsistent camera up directions. Check orientation and image order.")
    up /= np.linalg.norm(up)
    origin = np.median(poses[:, :3, 3], axis=0)
    positions = poses[:, :3, 3] - origin
    horizontal = positions - np.outer(positions @ up, up)
    _, values, axes = np.linalg.svd(horizontal, full_matrices=False)
    if values[0] < 1e-6:
        raise ValueError("A horizontal camera baseline is required")
    right = axes[0]
    # The sign of a principal axis is arbitrary. Keep the start of the walk on the right.
    if positions[0] @ right < 0:
        right = -right
    out = np.eye(4)
    out[:3, :3] = np.stack([right, up, np.cross(right, up)]) / units_per_metre
    out[:3, 3] = -out[:3, :3] @ origin
    return out
