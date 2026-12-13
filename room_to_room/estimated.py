"""Infer scene-relative depth from training photos and filter it across calibrated cameras."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .colmap import read_points
from .scene import load_photo, read_frames

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def anchors(scene, sparse, training):
    """Match the prepared seeds to their original tracks, excluding every non-training track."""
    tracks = {f["id"]: [] for f in training}
    excluded = {f["id"] for f in read_frames(scene) if f["holdout"]}
    xyz, _ = read_points(sparse, excluded, tracks=tracks)
    world = np.asarray(json.loads((scene / "scene.json").read_text())["world_from_colmap"])
    xyz = xyz @ world[:3, :3].T + world[:3, 3]
    with np.load(scene / "seeds.npz", allow_pickle=False) as seeds:
        if not np.allclose(xyz, seeds["xyz"], atol=1e-5):
            raise ValueError("The track file does not match the scene seeds")
    result = []
    for frame in training:
        pose = np.asarray(frame["c2w"])
        p = (xyz[tracks[frame["id"]]] - pose[:3, 3]) @ pose[:3, :3]
        result.append(p[p[:, 2] > 0] @ np.asarray(frame["k"]).T)
    return result


def align(raw, frame, points):
    """Robustly fit inverse Z = a * relative disparity + b. Leave unreliable cameras blank."""
    h, w = raw.shape
    x, y, z = points.T
    u, v = (
        np.floor(x / z * w / frame["width"]).astype(int),
        np.floor(y / z * h / frame["height"]).astype(int),
    )
    ok = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    d, inv = raw[v[ok], u[ok]], 1 / z[ok]
    keep = np.isfinite(d) & (d > 0)
    for _ in range(5):
        if keep.sum() < max(12, 0.4 * len(d)) or np.std(d[keep]) < 1e-5:
            return np.zeros_like(raw)
        a, b = np.polyfit(d[keep], inv[keep], 1, w=1 / inv[keep])
        err = np.abs((a * d + b) / inv - 1)
        keep = err <= max(0.025, np.median(err) * 2.5)
    if a <= 0 or np.median(err) > 0.12:
        return np.zeros_like(raw)
    predicted = a * raw + b
    valid = (predicted > 0.5 * np.quantile(inv, 0.02)) & (predicted < 2 * np.quantile(inv, 0.98))
    return np.divide(1, predicted, out=np.zeros_like(raw), where=valid)


def neighbours(poses, count=8):
    """Prefer nearby, similarly oriented views with enough parallax to test the predicted Z."""
    centres = poses[:, :3, 3]
    radius = np.linalg.norm(centres - centres.mean(0), axis=1).max()
    if radius <= 1e-5:
        raise ValueError("Depth verification requires a camera baseline")
    distances = np.linalg.norm(centres[:, None] - centres[None], axis=-1) / radius
    cosine = poses[:, :3, 2] @ poses[:, :3, 2].T
    cost = np.abs(distances - 0.065) + 0.4 * (1 - cosine)
    cost[(distances < 0.018) | (cosine < 0.45) | (distances > 0.24)] = np.inf
    adjacent = []
    for row in cost:
        idx = row.argsort()[:count]
        adjacent.append(idx[np.isfinite(row[idx])])
    return adjacent


def consensus(depth, poses, k, adjacent):
    """Keep only depths confirmed by at least two other training cameras, away from edges."""
    n, h, w = depth.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij"
    )
    pixels = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=0).view(3, -1)
    rays = torch.linalg.inv(k)
    projection = k @ torch.linalg.inv(poses)[:, :3]
    high = F.max_pool2d(depth, 3, 1, 1)
    low = -F.max_pool2d(-depth, 3, 1, 1)
    smooth = torch.where(high < 1.05 * low, depth, 0)
    result = torch.zeros_like(depth)
    for i in range(n):
        if len(adjacent[i]) < 2:
            continue
        ids = torch.as_tensor(adjacent[i], device=depth.device)
        local = (rays[i] @ pixels) * smooth[i].reshape(1, -1)
        world = poses[i, :3, :3] @ local + poses[i, :3, 3:]
        proj = projection[ids]
        u, v, z = (proj[:, :, :3] @ world + proj[:, :, 3:]).unbind(1)
        uv = torch.stack([u * (2 / w), v * (2 / h)], dim=-1) / z.clamp_min(1e-6)[..., None] - 1
        other = F.grid_sample(smooth[ids, None], uv[:, None], mode="nearest", align_corners=False)[:, 0, 0]
        agree = (z > 0) & ((other - z).abs() < 0.05 * z)
        result[i] = torch.where(agree.sum(0).view(h, w) >= 2, smooth[i], 0)
    return result


def predict(scene, frames, landmarks, weights, shape, batch):
    from transformers import AutoModelForDepthEstimation

    model = (
        AutoModelForDepthEstimation.from_pretrained(
            weights or MODEL, revision=REVISION if not weights else None, use_safetensors=True
        )
        .eval()
        .cuda()
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
    size = [round(37 * dim / min(shape)) * 14 for dim in shape]
    maps = []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(frames), batch):
            group = frames[i : i + batch]
            photos = np.stack(list(pool.map(lambda f: load_photo(scene, f), group)))
            rgb = torch.as_tensor(photos, device="cuda") / 255
            pixels = ((rgb - mean) / std).permute(0, 3, 1, 2)
            resized = F.interpolate(pixels, size, mode="bicubic", align_corners=False, antialias=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                disp = model(pixel_values=resized).predicted_depth
            raw = F.interpolate(disp[:, None].float(), shape, mode="bilinear", align_corners=False)
            for j, field in enumerate(raw[:, 0].cpu().numpy()):
                maps.append(align(field, group[j], landmarks[i + j]))
            if i % (batch * 20) == 0:
                print(f"Aligned {len(maps)} of {len(frames)} training depths", flush=True)
    return torch.as_tensor(np.stack(maps), device="cuda")


@torch.inference_mode()
def estimate(scene, sparse, out, weights=None, batch=6):
    training = [f for f in read_frames(scene) if not f["holdout"]]
    shapes = {(f["height"], f["width"]) for f in training}
    if len(shapes) != 1 or batch < 1:
        raise ValueError("Use one camera resolution and a positive batch size")
    height, width = shapes.pop()
    h, w = height // 4, width // 4
    landmarks = anchors(scene, sparse, training)
    depth = predict(scene, training, landmarks, weights, (h, w), batch)
    poses = np.asarray([f["c2w"] for f in training])
    adjacent = neighbours(poses)
    k = np.diag([w / width, h / height, 1]) @ np.asarray([f["k"] for f in training])
    checked = consensus(depth, depth.new_tensor(poses), depth.new_tensor(k), adjacent)
    coverage = (checked > 0).float().mean((1, 2)).cpu().numpy()
    if not coverage.any():
        raise ValueError("No depths passed the cross-view check")
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "z.npy", checked.half().cpu().numpy())
    summary = dict(
        scene_sha256=hashlib.sha256((scene / "scene.json").read_bytes()).hexdigest(),
        model=MODEL,
        revision=REVISION,
        ids=[f["id"] for f in training],
        coverage=float(coverage.mean()),
        supported_views=int((coverage > 0).sum()),
    )
    (out / "depth.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Retained {coverage.mean():.1%} of training pixels across {(coverage > 0).sum()} views", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "sparse", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--weights", type=Path, help="Local snapshot of the pinned Depth Anything checkpoint"
    )
    parser.add_argument("--batch", type=int, default=6)
    estimate(**vars(parser.parse_args()))
