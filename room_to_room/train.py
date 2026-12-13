"""Single-GPU gsplat training with optional depth and masked novel-view supervision."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .evaluate import evaluate, score
from .scene import add_selection, cache, read_frames, restrict_training
from .spz import write_spz


def shuffled_indices(n, rng):
    while True:
        yield from rng.permutation(n).tolist()


def export(params, out, degree, extent, centre, save_master):
    arrays = {key: value.detach().cpu().numpy() for key, value in params.items()}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("Non-finite model parameters")
    if save_master:
        np.savez(out / "master.npz", **arrays)
    # Noise during relocation can leave a few near-transparent Gaussians far outside the room.
    inside = np.linalg.norm(arrays["means"] - centre, axis=1) < extent * 10
    visible = arrays["opacities"] > np.log(0.005 / 0.995)
    keep = inside & visible
    path = out / "scene.spz"
    write_spz(path, {key: value[keep] for key, value in arrays.items()}, degree)
    return {
        "gaussians": int(keep.sum()),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def train(
    scene: Path,
    out: Path,
    steps: int,
    cap: int,
    degree: int,
    seed: int,
    report_every: int,
    teachers: Path | None,
    pin: bool,
    save_master: bool,
    selection: Path | None,
    surface_lock: bool,
    estimated: Path | None = None,
):
    import gsplat
    import torch

    from .completion import load_teachers
    from .losses import completion_loss, geometry_loss, rgb_loss
    from .model import cameras, initialize, optimizers, render

    if steps < 1 or cap < 4 or report_every < 0:
        raise ValueError("Need positive steps, cap >= 4 and a non-negative report interval")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an NVIDIA GPU and a CUDA build of PyTorch")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    all_frames = read_frames(scene)
    frames = restrict_training(all_frames, selection)
    training = [frame for frame in frames if not frame["holdout"]]
    positions = np.asarray([f["c2w"] for f in training])[:, :3, 3]
    centre = positions.mean(axis=0)
    extent = 1.1 * np.linalg.norm(positions - centre, axis=1).max()
    if extent < 1e-5:
        raise ValueError("Training cameras need a non-zero spatial baseline")
    out.mkdir(exist_ok=False, parents=True)
    spec = {
        "steps": steps,
        "cap": cap,
        "degree": degree,
        "seed": seed,
        "training": len(training),
        "holdout": len(frames) - len(training),
        "depth": (scene / "depth").is_dir(),
        "teachers": 0,
        "extent": float(extent),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "gsplat": gsplat.__version__,
        "cuda": torch.version.cuda,
        "scene_sha256": hashlib.sha256((scene / "scene.json").read_bytes()).hexdigest(),
    }

    if surface_lock:
        if not spec["depth"]:
            raise ValueError("--surface-lock requires a metric RGB-D bundle")
        spec["surface_lock"] = True
    if selection is not None:
        spec["selection_sha256"] = hashlib.sha256(selection.read_bytes()).hexdigest()
    if teachers is not None:
        novel, predictions = load_teachers(teachers, all_frames)
        novel_view, novel_k = cameras(novel)
        next_novel = shuffled_indices(len(novel), rng)
        spec["teachers"] = len(novel)

    if estimated is not None and (spec["depth"] or selection is not None or teachers is not None):
        raise ValueError("Use --estimated only on the complete photogrammetry training split")
    print(json.dumps(spec), flush=True)
    start = time.monotonic()
    views, ks = cameras(training)
    print(f"Caching {len(training)} training frames on CPU", flush=True)
    images = cache(scene, training, pin)
    prior = None
    if estimated is not None:
        from .priors import EstimatedPriors

        prior = EstimatedPriors(estimated, training, images, spec, views, ks)
        print(json.dumps(spec["estimated"]), flush=True)
    arrays = initialize(scene, degree, cap, rng, extra=prior.seeds if prior else None)
    params = torch.nn.ParameterDict(
        {key: torch.nn.Parameter(torch.as_tensor(value, device="cuda")) for key, value in arrays.items()}
    )
    opts = optimizers(params, extent)
    # gsplat's position jitter is proportional to covariance times the position LR.
    # Convert the coefficient from a unit-radius scene into this scene's coordinates.
    strategy = gsplat.MCMCStrategy(
        cap_max=cap,
        noise_lr=5e5 / extent**2,
        refine_start_iter=500,
        refine_stop_iter=int(steps * 0.8),
        refine_every=100,
        min_opacity=0.005,
    )
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state()
    next_real = shuffled_indices(len(training), rng)
    constraint = None
    if surface_lock:
        from .surfaces import SurfaceLock, from_depth_cache

        grid = from_depth_cache(training, images)
        constraint = SurfaceLock(grid, device="cuda")
        constraint.apply(params)
        spec["surface_cells"] = int(np.count_nonzero(np.linalg.norm(grid.normal, axis=1)))
        print(f"Locked {spec['surface_cells']} measured surface cells", flush=True)
    print(
        f"Starting with {len(params['means'])} Gaussians after {time.monotonic() - start:.1f}s", flush=True
    )
    cumulative = torch.zeros((), device="cuda")
    last = 0

    for step in range(1, steps + 1):
        lr = 6e-5 * extent * 0.01 ** (step / steps)
        opts["means"].param_groups[0]["lr"] = lr
        active = min(step // 1000, degree)
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        # One synthetic view in four at most. Finish on real photographs only.
        synthetic = teachers is not None and step % 4 == 0 and 0.1 <= step / steps < 0.75
        if synthetic:
            idx = next(next_novel)
            f = novel[idx]
            pred, mask = predictions[idx]
            target = torch.as_tensor(pred, device="cuda").float()[None] / 255
            weight = torch.as_tensor(mask, device="cuda").float()[None, ..., None] / 255
            rgb, _, info = render(params, novel_view[idx], novel_k[idx], f["width"], f["height"], active)
            loss = completion_loss(rgb, target, weight)
        else:
            idx = next(next_real)
            f = training[idx]
            photo, depth = images[idx]
            target = photo.to("cuda", non_blocking=pin).float()[None] / 255
            rgbd, alpha, info = render(
                params,
                views[idx],
                ks[idx],
                f["width"],
                f["height"],
                active,
                depth is not None or prior is not None,
            )
            loss = rgb_loss(rgbd[..., :3], target)
            if prior is not None:
                weight = 0.06 * max(0, 1 - step / (0.9 * steps))
                loss = loss + weight * prior.loss(idx, rgbd, alpha)
            if depth is not None:
                z = depth.to("cuda", non_blocking=pin).float()[None]
                loss = loss + 0.1 * geometry_loss(rgbd[..., 3], alpha[..., 0], z)

        loss = loss + 0.002 * params["opacities"].sigmoid().mean()
        loss.backward()
        for opt in opts.values():
            opt.step()
        # Large projected ellipses can block an entire room when the camera passes very close.
        # Limit the support of a primitive to a small fraction of the camera baseline.
        with torch.no_grad():
            params["scales"].clamp_(min=-10, max=np.log(0.012 * extent))
        strategy.step_post_backward(params, opts, state, step, info, lr=lr)
        if constraint is not None:
            constraint.apply(params, opts["means"])
        if prior is not None:
            prior.apply(params, step, steps)
        cumulative += loss.detach()

        if step in (1, 100, steps) or step % 500 == 0:
            avg = cumulative.item() / (step - last)
            if not np.isfinite(avg):
                raise FloatingPointError(f"Non-finite loss by step {step}")
            elapsed = time.monotonic() - start
            print(
                f"{step:6d} / {steps}   {len(params['means']):8d} splats   loss {avg:.5f}   {elapsed:.1f}s",
                flush=True,
            )
            last = step
            cumulative.zero_()
        if report_every and step % report_every == 0 and step != steps:
            score(scene, out / f"step-{step}", frames, params, active, subset=True)

    torch.cuda.synchronize()
    spec["elapsed_seconds"] = round(time.monotonic() - start, 2)
    spec["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    if prior is not None:
        spec["estimated"]["opacity_reductions"] = prior.carved.item()
    spec["export"] = export(params, out, degree, extent, centre, save_master)
    (out / "run.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    print(json.dumps(spec["export"]), flush=True)
    evaluate(scene, out / "scene.spz", out / "held-out", selection)


def add_parser(commands):
    p = commands.add_parser("train", help="Fit Gaussians and score the packed model on CUDA")
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--cap", type=int, default=2_000_000)
    p.add_argument("--degree", type=int, choices=range(4), default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--report-every", type=int, default=0, help="Preview a subset of held-out renders every N steps"
    )
    p.add_argument("--teachers", type=Path, help="Opt in to locally supplied masked, synthetic views")
    p.add_argument("--pin", action="store_true", help="Pin the entire host image cache for faster uploads")
    p.add_argument(
        "--save-master", action="store_true", help="Also write unquantized parameters as master.npz"
    )
    p.add_argument(
        "--surface-lock",
        action="store_true",
        help="Constrain splats to measured planes in a metric RGB-D bundle",
    )
    p.add_argument(
        "--estimated", type=Path, help="Cross-checked training depths from room_to_room.estimated"
    )
    add_selection(p)
    p.set_defaults(handler=train)
