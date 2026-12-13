"""Score camera-aligned renders, including quantization and view-dependent colour."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .folds import compare_groups
from .metrics import floater_fraction, nearest_train, psnr, summarize
from .scene import add_selection, load_depth, load_photo, read_frames, restrict_training
from .spz import read_spz


def save_rgb(path: Path, rgb: np.ndarray):
    Image.fromarray(np.rint(rgb * 255).clip(0, 255).astype(np.uint8)).save(path, quality=96, subsampling=0)


def score(root, out, frames, params, degree, *, subset=False):
    import torch

    from .losses import patch_ssim
    from .model import cameras, render

    held = [f for f in frames if f["holdout"]]
    if subset:
        held = held[:: max(1, len(held) // 12)]
    out.mkdir(parents=True, exist_ok=True)
    view, k = cameras(held)
    distances = nearest_train(frames)
    depth = (root / "depth").is_dir()
    results = []
    with torch.inference_mode():
        for i, frame in enumerate(held):
            rgbd, alpha, _ = render(params, view[i], k[i], frame["width"], frame["height"], degree, depth)
            rgb = rgbd[..., :3].clamp(0, 1)
            raw = load_photo(root, frame)
            target = torch.as_tensor(raw, device="cuda")[None].float() / 255
            ssim = patch_ssim(rgb, target, window=11, stride=1)
            image = rgb[0].cpu().numpy()
            name = frame["name"]
            save_rgb(out / name, image)
            row = dict(name=name, psnr=psnr(image, raw / 255), ssim=float(ssim), **distances[name])
            if frame.get("group"):
                row["group"] = frame["group"]
            if depth:
                row["floaters"] = floater_fraction(
                    rgbd[0, ..., 3].cpu().numpy(), alpha[0, ..., 0].cpu().numpy(), load_depth(root, frame)
                )
            results.append(row)
    summary = summarize(results)
    comparison = {} if subset else compare_groups(results)
    (out / "scores.json").write_text(
        json.dumps({"mean": summary, **comparison, "views": results}, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Scored {len(held)} views. PSNR {summary['psnr']:.2f} dB, SSIM {summary['ssim']:.4f}", flush=True
    )
    if comparison:
        print(f"On-path minus off-path PSNR {comparison['psnr_gap_db']:.2f} dB")
    return summary


def evaluate(scene: Path, model: Path, out: Path, selection: Path | None = None):
    import torch

    arrays = read_spz(model)
    params = {name: torch.as_tensor(x, device="cuda") for name, x in arrays.items()}
    degree = round((arrays["shN"].shape[1] + 1) ** 0.5) - 1
    return score(scene, out, restrict_training(read_frames(scene), selection), params, degree)


def add_parser(commands):
    p = commands.add_parser("evaluate", help="Render and score a v3 SPZ against held-out photos on CUDA")
    p.add_argument("scene", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    add_selection(p)
    p.set_defaults(handler=evaluate)
