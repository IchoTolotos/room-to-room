"""Convert RGB-D keyframes into the same bundle as the COLMAP importer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .scan import Frame, Scan, depth_at_pixels, load_scan, read_depth


def refine_training(scan: Scan, out: Path, device: str):
    import pycolmap
    import torch

    from .pipeline import run, trimmed_umeyama
    from .weights import verified_weights

    verified_weights()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for CPU refinement.")
    training = Scan([f for f in scan.frames if not f.holdout])
    if len(training.frames) < 8:
        raise ValueError("Pose refinement needs at least eight training frames")
    with TemporaryDirectory(dir=out) as tmp:
        result = run(training, Path(tmp), device)
        rec = pycolmap.Reconstruction(result.model_dir)
        stats = result.stats
        scale = stats["room_scale"]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("No valid metric scale from the depth constraints")
        poses = {}
        for image in rec.images.values():
            camera = np.eye(4)
            camera[:3] = image.cam_from_world().inverse().matrix()
            camera[:3, 3] /= scale
            poses[Path(image.name).stem] = camera

    # Return to the recorded gravity frame, preserving LiDAR scale. Held-out images never
    # participate in matching, the shared radial lens fit, bundle adjustment or seed colour.
    solved = np.stack([poses[f.id][:3, 3] for f in training.frames])
    tracked = np.stack([f.c2w_cv[:3, 3] for f in training.frames])
    _, rotation, _ = trimmed_umeyama(solved, tracked)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.median(tracked - solved @ rotation.T, axis=0)
    poses = {i: transform @ c for i, c in poses.items()}
    (out / "refinement.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return poses, (stats["lens_k1"], stats["lens_k2"])


def registered_pixels(frame: Frame, width: int, lens):
    """Undistort colour and Z with one sampling grid. Unknown depth stays unknown."""
    w = width or frame.width
    if w > frame.width or w < 11:
        raise ValueError("Choose a width between 11 and the original photo width")
    h = round(frame.height * w / frame.width)
    if h < 11:
        raise ValueError("Height is too small to evaluate SSIM")
    k = np.diag([w / frame.width, h / frame.height, 1]) @ np.array(
        [[frame.fx, 0, frame.cx], [0, frame.fy, frame.cy], [0, 0, 1]]
    )
    with Image.open(frame.image) as original:
        color = np.array(original.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    depth, conf = read_depth(frame.depth)
    if lens is None:
        x, y = np.arange(w)[None, :], np.arange(h)[:, None]
    else:
        import cv2

        distortion = np.array([*lens, 0, 0, 0], float)
        new, _ = cv2.getOptimalNewCameraMatrix(k, distortion, (w, h), alpha=0, newImgSize=(w, h))
        mx, my = cv2.initUndistortRectifyMap(k, distortion, None, new, (w, h), cv2.CV_32FC1)
        color = cv2.remap(color, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        k, x, y = new, mx, my
    z = depth_at_pixels(depth, conf, w, h, x, y)
    return color, np.where(np.isfinite(z), z, 0).astype(np.float32), k


def unproject(color, z, k, c2w, stride):
    rows, cols = np.nonzero(z[::stride, ::stride] > 0)
    y, x = rows * stride, cols * stride
    points = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))]) @ np.linalg.inv(k).T
    xyz = (points * z[y, x, None]) @ c2w[:3, :3].T + c2w[:3, 3]
    return xyz.astype(np.float32), color[y, x]


def phone(source: Path, out: Path, width: int, refine: bool, device: str, holdout: Path | None = None):
    scan = load_scan(source, refine=refine, holdout=holdout)
    out.mkdir(parents=True, exist_ok=False)
    poses, lens = refine_training(scan, out, device) if refine else ({}, None)
    (out / "images").mkdir()
    (out / "depth").mkdir()
    frames, points, colors = [], [], []
    for i, frame in enumerate(scan.frames):
        color, z, k = registered_pixels(frame, width, lens)
        h, w = z.shape
        pose = poses.get(frame.id, frame.c2w_cv)
        stem = f"{i:08d}"
        name = stem + ".jpg"
        Image.fromarray(color).save(out / "images" / name, quality=97, subsampling=0)
        np.save(out / "depth" / (stem + ".npy"), z, allow_pickle=False)
        frames.append(
            dict(id=i, name=name, width=w, height=h, holdout=frame.holdout, k=k.tolist(), c2w=pose.tolist())
        )
        if frame.group:
            frames[-1]["group"] = frame.group
        if frame.holdout:
            continue
        stride = max(2, round(np.sqrt(w * h * len(scan.frames) / 3_000_000)))
        xyz, rgb = unproject(color, z, k, pose, stride)
        points.append(xyz)
        colors.append(rgb)
    xyz = np.concatenate(points)
    if len(xyz) < 4:
        raise ValueError("Too few reliable depth samples in the training photos")
    # Keep one sample per centimetre. Randomize the tie-break to avoid favouring the first view.
    perm = np.random.default_rng(42).permutation(len(xyz))
    _, keep = np.unique(np.floor(xyz[perm] * 100).astype(np.int32), axis=0, return_index=True)
    choice = perm[keep]
    np.savez(out / "seeds.npz", xyz=xyz[choice], rgb=np.concatenate(colors)[choice])
    (out / "scene.json").write_text(json.dumps(dict(version=1, frames=frames), allow_nan=False) + "\n")
    print(f"Prepared {len(frames)} RGB-D frames and {len(choice)} surface points.")


def add_parser(commands):
    p = commands.add_parser("phone", help="Prepare a calibrated phone capture with aligned depth")
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=0, help="Output width, default keeps sensor resolution")
    p.add_argument("--holdout", type=Path, help="Use a pass fold instead of the capture holdout flags")
    p.add_argument("--refine", action="store_true", help="Refine poses from RootSIFT, ALIKED and LiDAR")
    p.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda", help="Device for optional refinement"
    )
    p.set_defaults(handler=phone)
