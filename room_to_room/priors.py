"""Training constraints for estimated Z in arbitrary scene units. No metric sensor assumptions."""

import json
from pathlib import Path

import numpy as np
import torch

from .estimated import neighbours
from .surfaces import CELL, fit_surfaces, keys


def samples(frames, depth, images):
    """Back-project a bounded subset of supported pixels and sample the matching RGB."""
    _, h, w = depth.shape
    stride = max(1, round(np.sqrt(depth.size / 3_000_000)))
    points, colours, cameras = [], [], []
    for i, frame in enumerate(frames):
        field = depth[i]
        y, x = np.nonzero(field[::stride, ::stride] > 0)
        x, y = x * stride, y * stride
        u = (x + 0.5) * frame["width"] / w
        v = (y + 0.5) * frame["height"] / h
        rays = np.column_stack([u, v, np.ones(len(x))]) @ np.linalg.inv(frame["k"]).T
        pose = np.asarray(frame["c2w"])
        xyz = (rays * field[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        points.append(xyz.astype(np.float32))
        colours.append(images[i][0].numpy()[v.astype(int), u.astype(int)])
        cameras.append(np.full(len(x), i, dtype=np.int32))
    return np.concatenate(points), np.concatenate(colours), np.concatenate(cameras)


def carve_mask(xyz, projections, depth):
    """Only carve if multiple cameras see empty space and none support a surface here."""
    h, w = depth.shape[1:]
    votes = torch.zeros_like(xyz[:, 0], dtype=torch.int32)
    supported = torch.zeros_like(votes, dtype=torch.bool)
    for camera, field in zip(projections, depth, strict=True):
        u, v, z = (xyz @ camera[:, :3].T + camera[:, 3]).unbind(1)
        x, y = u / z.clamp_min(1e-6), v / z.clamp_min(1e-6)
        inside = (z > 0) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        observed = field[y.long().clamp(0, h - 1), x.long().clamp(0, w - 1)]
        known = inside & (observed > 0)
        votes += known & (z < 0.82 * observed)
        supported |= known & ((z - observed).abs() <= 0.09 * observed)
    return (votes >= 3) & ~supported


@torch.no_grad()
def attract(xyz, grid_keys, centres, normals, cell):
    """Gently reduce distance to local planes. Do not orient or resize unmeasured splats."""
    code = keys((xyz / cell).floor().long())
    idx = torch.searchsorted(grid_keys, code).clamp_max(len(grid_keys) - 1)
    n = normals[idx]
    height = ((xyz - centres[idx]) * n).sum(-1)
    residual = height - height.clamp(-0.08 * cell, 0.08 * cell)
    xyz.sub_(0.15 * torch.where(code == grid_keys[idx], residual, 0)[:, None] * n)


class EstimatedPriors:
    def __init__(self, path: Path, frames, images, spec, views, intrinsics):
        meta = json.loads((path / "depth.json").read_text())
        if meta["scene_sha256"] != spec["scene_sha256"] or meta.pop("ids") != [f["id"] for f in frames]:
            raise ValueError("Depth estimates must match exactly the training cameras in this bundle")
        fields = np.load(path / "z.npy", allow_pickle=False)
        if (
            fields.shape != (len(frames), frames[0]["height"] // 4, frames[0]["width"] // 4)
            or len({(f["height"], f["width"]) for f in frames}) != 1
            or fields.dtype != np.float16
            or not np.isfinite(fields).all()
            or fields.min() < 0
            or fields.max() == 0
        ):
            raise ValueError("Expected finite non-negative float16 estimated Z, one map per camera")
        self.depth = torch.as_tensor(fields, device=views.device).float()
        _, h, w = fields.shape
        k = intrinsics.clone()
        k[:, 0] *= w / frames[0]["width"]
        k[:, 1] *= h / frames[0]["height"]
        self.proj = k @ views[:, :3]
        self.y = ((torch.arange(h, device=views.device) + 0.5) * frames[0]["height"] / h).long()
        self.x = ((torch.arange(w, device=views.device) + 0.5) * frames[0]["width"] / w).long()
        self.adjacent = neighbours(np.asarray([f["c2w"] for f in frames]))
        xyz, rgb, ids = samples(frames, fields, images)
        # Normalize the grid fit to the camera baseline, preserving the planar support tests.
        self.cell = 0.02 * spec["extent"]
        grid = fit_surfaces(xyz * (CELL / self.cell), ids)
        valid = np.linalg.norm(grid.normal, axis=1) > 0.5
        if not valid.any():
            raise ValueError("No multi-camera planes found for estimated depth")
        self.plane = tuple(
            torch.as_tensor(item, device=views.device)
            for item in (grid.key[valid], grid.centre[valid] * (self.cell / CELL), grid.normal[valid])
        )
        self.seeds = (xyz, rgb)
        self.carved = torch.zeros((), dtype=torch.int64, device=views.device)
        spec["estimated"] = dict(**meta, plane_cells=int(valid.sum()), samples=len(xyz))

    def loss(self, idx, rgbd, alpha):
        from .losses import geometry_loss

        # Sample at the depth pixel centres so invalid zeroes do not bleed across the mask.
        return geometry_loss(
            rgbd[0, self.y[:, None], self.x, 3], alpha[0, self.y[:, None], self.x, 0], self.depth[idx]
        )

    @torch.no_grad()
    def apply(self, params, step, steps):
        if not 500 <= step < 0.8 * steps or step % 25:
            return
        xyz = params["means"]
        if step % 100 == 0:
            attract(xyz, *self.plane, self.cell)
        i = (step // 25) % len(self.adjacent)
        ids = torch.as_tensor([i, *self.adjacent[i]], device=xyz.device)
        remove = carve_mask(xyz, self.proj[ids], self.depth[ids])
        # Suppress opacity. MCMC can recycle the point at the next refinement.
        params["opacities"].sub_(remove.float() * 1.5)
        self.carved.add_(remove.sum())
