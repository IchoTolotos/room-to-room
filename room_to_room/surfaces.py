"""Depth-based surface constraints for metric RGB-D scenes.

Track real-camera support separately from point count. Anchor only the cells whose
local covariance supports a plane. Reclassify after each MCMC relocation.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

CELL = 0.08
BIAS = 1 << 19
RADIX = 2 * BIAS


def keys(indices):
    shifted = indices + BIAS
    return (shifted[:, 0] * RADIX + shifted[:, 1]) * RADIX + shifted[:, 2]


@dataclass(frozen=True)
class SurfaceGrid:
    key: np.ndarray
    centre: np.ndarray
    normal: np.ndarray
    views: np.ndarray


def fit_surfaces(points, cameras):
    """Fit planes to the covariance of depth hits within 8 cm cells."""
    p = np.asarray(points, dtype=np.float64)
    ids = np.asarray(cameras, dtype=np.int64)
    if p.shape != (len(ids), 3) or not len(ids) or not np.isfinite(p).all():
        raise ValueError("Surface fitting needs finite metric points with one camera ID apiece")
    indices = np.floor(p / CELL).astype(np.int64)
    if np.any(indices >= BIAS) or np.any(indices < -BIAS):
        raise ValueError("Depth coordinates exceed the voxel grid range")
    unique, group, count = np.unique(keys(indices), return_inverse=True, return_counts=True)
    order = np.lexsort((ids, group))
    new_view = np.r_[True, (np.diff(ids[order]) != 0) | (np.diff(group[order]) != 0)]
    views = np.bincount(group[order[new_view]], minlength=len(count))
    centre = np.column_stack([np.bincount(group, weights=a) / count for a in p.T])
    residual = p - centre[group]
    cov = np.empty((len(unique), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = (
                np.bincount(group, weights=residual[:, i] * residual[:, j]) / count
            )
    values, axes = np.linalg.eigh(cov)
    # Reject line segments, thick clusters and surfaces seen from one viewpoint only.
    valid = (views >= 3) & (count >= 16) & (values[:, 0] < 0.003**2) & (values[:, 1] > 0.012**2)
    normals = np.where(valid[:, None], axes[:, :, 0], 0)
    return SurfaceGrid(unique, centre.astype(np.float32), normals.astype(np.float32), views)


def from_depth_cache(frames, samples):
    """Use training depths only. Bound the total candidate set for large sequences."""
    points, cameras = [], []
    for i, (frame, (_, raw)) in enumerate(zip(frames, samples, strict=True)):
        if raw is None:
            raise ValueError("Surface constraints require metric depth for every training camera")
        w, h = frame["width"], frame["height"]
        stride = max(2, round(np.sqrt(w * h * len(frames) / 3_000_000)))
        depth = raw.numpy()
        y, x = np.nonzero(depth[::stride, ::stride] > 0)
        x, y = x * stride, y * stride
        pixels = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))])
        rays = pixels @ np.linalg.inv(frame["k"]).T
        pose = np.asarray(frame["c2w"])
        xyz = (rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        points.append(xyz)
        cameras.append(np.full(len(xyz), i, dtype=np.int32))
    return fit_surfaces(np.concatenate(points), np.concatenate(cameras))


def align_thin_axis(quats, normal):
    """Compose the shortest rotation from the local Z axis to either sign of the surface normal."""
    q = F.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    axis = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)
    dot = (axis * normal).sum(-1, keepdim=True)
    target = normal * torch.where(dot < 0, -1.0, 1.0)
    cross = torch.linalg.cross(axis, target)
    delta = F.normalize(torch.cat((1 + dot.abs(), cross), dim=-1), dim=-1)
    r, v = delta[:, :1], delta[:, 1:]
    u = q[:, 1:]
    scalar = r * q[:, :1] - (v * u).sum(-1, keepdim=True)
    vector = r * u + q[:, :1] * v + torch.linalg.cross(v, u)
    return F.normalize(torch.cat([scalar, vector], dim=-1), dim=-1)


class SurfaceLock:
    """Constrain measured surfaces and limit unsupported needles away from them."""

    def __init__(self, grid: SurfaceGrid, device):
        self.keys = torch.as_tensor(grid.key, device=device)
        self.centre = torch.as_tensor(grid.centre, device=device)
        self.normal = torch.as_tensor(grid.normal, device=device)
        self.support = torch.as_tensor(grid.views >= 6, device=device)

    @torch.no_grad()
    def apply(self, params, optimizer=None):
        xyz = params["means"]
        cell = (xyz / CELL).floor().long()
        key = keys(cell)
        index = torch.searchsorted(self.keys, key).clamp_max(len(self.keys) - 1)
        hit = (self.keys[index] == key) & ((cell >= -BIAS) & (cell < BIAS)).all(dim=1)
        supported = hit & self.support[index]
        n = self.normal[index]
        locked = hit & ((n * n).sum(dim=1) > 0.5)
        height = ((xyz - self.centre[index]) * n).sum(dim=1)
        correction = height - height.clamp(-0.003, 0.003)
        xyz.sub_(torch.where(locked, correction, 0)[:, None] * n)
        if optimizer is not None:
            # Adam subtracts its moving average. Drop momentum that pushes out of the band.
            momentum = optimizer.state.get(xyz, {}).get("exp_avg")
            if momentum is not None:
                dot = (momentum * n).sum(-1)
                outward = locked & (height.abs() >= 0.003) & (dot * height < 0)
                momentum.sub_(torch.where(outward, dot, 0)[:, None] * n)
        q = params["quats"]
        q.copy_(torch.where(locked[:, None], align_thin_axis(q, n), q))
        s = params["scales"]
        # Limit the in-plane aspect while preserving area until a hard metric bound is reached.
        middle = s[:, :2].mean(1)
        half = (s[:, 0] - s[:, 1]) / 2
        limit = torch.where(supported, math.log(12.0) / 2, math.log(3.0) / 2)
        half = torch.minimum(torch.maximum(half, -limit), limit)
        flat = torch.stack([middle + half, middle - half, torch.full_like(half, math.log(0.001))], dim=1)
        flat = flat.clamp(math.log(0.0005), math.log(0.08))
        # Free space with sparse evidence gets compact blobs. Preserve thin, well-seen surfels.
        lo, mid, _ = s.sort(dim=-1).values.unbind(dim=-1)
        cap = torch.where(supported, mid + math.log(12.0), lo + math.log(3.0))
        free = torch.minimum(s, cap[:, None]).clamp(math.log(0.0002), math.log(0.015))
        s.copy_(torch.where(locked[:, None], flat, free))
