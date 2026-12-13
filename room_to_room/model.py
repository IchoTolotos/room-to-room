"""Gaussian parameters in a Y-up world. Keep scale and opacity in the optimizer's unconstrained space."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

SH_DC = 0.28209479177387814


def initialize(scene: Path, degree: int, cap: int, rng: np.random.Generator, *, extra=None):
    with np.load(scene / "seeds.npz", allow_pickle=False) as seeds:
        xyz = seeds["xyz"].astype(np.float32)
        rgb = seeds["rgb"].astype(np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != rgb.shape or len(xyz) < 4:
        raise ValueError("Expected at least four XYZ / RGB seed pairs")
    if not np.isfinite(xyz).all() or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("Seed cloud must be finite with RGB in [0,255]")
    if extra is not None:
        points, colours = extra
        count = min(max(0, cap // 3 - len(xyz)), len(points))
        idx = rng.choice(len(points), size=count, replace=False)
        xyz = np.concatenate([xyz, points[idx]])
        rgb = np.concatenate([rgb, colours[idx]])
    if len(xyz) > cap:
        chosen = rng.choice(len(xyz), size=cap, replace=False)
        xyz, rgb = xyz[chosen], rgb[chosen]
    n = len(xyz)
    distance = cKDTree(xyz).query(xyz, k=4, workers=4)[0][:, 1:]
    radius = np.sqrt((distance**2).mean(axis=1)).clip(1e-4, 0.25)
    scales = np.log(0.35 * radius).astype(np.float32)
    return {
        "means": xyz,
        "scales": np.repeat(scales[:, None], 3, axis=1),
        "opacities": np.zeros(n, dtype=np.float32),
        "quats": rng.normal(size=(n, 4)).astype(np.float32),
        "sh0": ((rgb / 255 - 0.5) / SH_DC)[:, None, :],
        "shN": np.zeros((n, (degree + 1) ** 2 - 1, 3), dtype=np.float32),
    }


def optimizers(params, extent):
    rates = {
        "means": 6e-5 * extent,
        "scales": 5e-3,
        "opacities": 2.5e-2,
        "quats": 1e-3,
        "sh0": 2.5e-3,
        "shN": 1.25e-4,
    }
    return {k: torch.optim.Adam([p], lr=rates[k], eps=1e-15, fused=True) for k, p in params.items()}


def cameras(frames):
    matrices = np.linalg.inv(np.asarray([f["c2w"] for f in frames]))
    intrinsics = np.asarray([f["k"] for f in frames])
    return (
        torch.tensor(matrices, dtype=torch.float32, device="cuda"),
        torch.tensor(intrinsics, dtype=torch.float32, device="cuda"),
    )


def render(params, view, k, width, height, degree, depth=False):
    from gsplat import rasterization

    return rasterization(
        params["means"],
        params["quats"],
        params["scales"].exp(),
        params["opacities"].sigmoid(),
        torch.cat((params["sh0"], params["shN"]), dim=1),
        view[None],
        k[None],
        width,
        height,
        sh_degree=degree,
        packed=False,
        near_plane=0.03,
        rasterize_mode="classic",
        render_mode="RGB+ED" if depth else "RGB",
    )
