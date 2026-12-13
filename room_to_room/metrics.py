"""Evaluation in sRGB. No per-image colour fit is applied to the primary scores."""

import numpy as np


def psnr(prediction, reference):
    error = np.mean(np.square(prediction.astype(np.float64) - reference))
    return float(-10 * np.log10(max(error, 1e-12)))


def nearest_train(frames):
    """Find the closest real camera with similar heading for each held-out view."""
    poses = np.asarray([f["c2w"] for f in frames])
    train = np.array([not f["holdout"] for f in frames])
    forward = poses[:, :3, 2]
    result = {}
    for i in np.flatnonzero(~train):
        distances = np.linalg.norm(poses[train, :3, 3] - poses[i, :3, 3], axis=1)
        angles = np.arccos((forward[train] @ forward[i]).clip(-1, 1))
        # One radian of yaw costs one scene unit in this joint nearest-neighbour search.
        j = np.argmin(np.hypot(distances, angles))
        result[frames[i]["name"]] = {
            "nearest_distance": float(distances[j]),
            "nearest_angle_deg": float(np.degrees(angles[j])),
        }
    return result


def floater_fraction(rendered_z, opacity, measured_z):
    """Share of valid depth pixels where opaque geometry appears >15% too close."""
    valid = np.isfinite(measured_z) & (measured_z > 0)
    if not valid.any():
        return None
    floating = (opacity > 0.5) & (rendered_z < measured_z * 0.85)
    return float(floating[valid].mean())


def summarize(rows):
    result = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim")}
    with_depth = [r["floaters"] for r in rows if r.get("floaters") is not None]
    if with_depth:
        result.update(floaters=float(np.mean(with_depth)), depth_views=len(with_depth))
    return result
