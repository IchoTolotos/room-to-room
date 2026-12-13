"""Offline adapter for World Labs Atlas Chisel. No uploads, credentials or billable calls."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .completion import load_teachers
from .scene import load_photo, read_frames


def pinhole(frame):
    k, pose = np.asarray(frame["k"], dtype=float), np.asarray(frame["c2w"], dtype=float)
    if k[0, 1] or k[1, 0]:
        raise ValueError("Chisel cameras require zero skew")
    return dict(
        intrinsics=dict(
            fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2], width=frame["width"], height=frame["height"]
        ),
        extrinsics=dict(
            position=pose[:3, 3].tolist(),
            quaternion=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
            coordinateSystem="rdf",
        ),
    )


def context_frames(real, targets, count):
    """Round-robin nearest training cameras across targets, without duplicate context images."""
    train = [f for f in real if not f["holdout"]]
    if not 0 <= count <= len(train):
        raise ValueError("Invalid number of context images")
    poses = np.stack([f["c2w"] for f in train])
    order = []
    for target in targets:
        p = np.asarray(target["c2w"])
        distance = np.linalg.norm(poses[:, :3, 3] - p[:3, 3], axis=1)
        angle = np.arccos((poses[:, :3, 2] @ p[:3, 2]).clip(-1, 1))
        order.append(np.argsort(distance + 0.5 * angle, kind="stable"))
    unique = dict.fromkeys(np.stack(order, axis=1).ravel())
    return [train[i] for i in list(unique)[:count]]


def pack(scene: Path, views: Path, out: Path, prompt: str, context: int):
    if not prompt.strip():
        raise ValueError("Describe the scene in the prompt")
    real = read_frames(scene)
    metadata = json.loads((views / "views.json").read_text())
    # One masked view uses four slots in a 128-view rollout. Each reference costs one.
    slots = 4 * len(metadata["views"]) + context
    if context < 0 or slots > 128:
        raise ValueError("Target and context cameras exceed the Chisel rollout budget")
    novel, samples = load_teachers(views, real)
    if any((v["width"], v["height"]) != (1280, 720) for v in novel):
        raise ValueError("Render 1280 × 720 pinhole targets for Chisel")
    selected = context_frames(real, novel, context)
    out.mkdir(parents=True, exist_ok=False)
    files = {}

    def asset(name, pixels):
        Image.fromarray(pixels).save(out / name)
        files[name] = None
        return {"assetId": "{{" + name + "}}"}

    targets = []
    for i, (frame, (rgb, weight)) in enumerate(zip(novel, samples, strict=True)):
        # Our trainer uses white for missing pixels. The Atlas API uses white for kept pixels.
        keep = np.where(weight > 0, 0, 255).astype(np.uint8)
        targets.append(
            dict(
                camera=pinhole(frame),
                imageAsset=asset(f"target-{i:02d}.png", rgb),
                maskAsset=asset(f"keep-{i:02d}.png", keep),
            )
        )
    references = [
        dict(camera=pinhole(frame), imageAsset=asset(f"reference-{i:02d}.png", load_photo(scene, frame)))
        for i, frame in enumerate(selected)
    ]
    request = dict(prompt=prompt, enhancePrompt=False, targetFrames=targets, contextFrames=references)
    (out / "request.template.json").write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
    (out / "assets.json").write_text(json.dumps(files, indent=2) + "\n")
    (out / "order.json").write_text(json.dumps([v["name"] for v in novel], indent=2) + "\n")
    print(f"Prepared {len(novel)} targets, {context} references, {slots}/128 slots locally. No upload.")


def resolve(root: Path):
    """Fill asset IDs from a local map. Never interpolate placeholders into user-authored text."""
    request = json.loads((root / "request.template.json").read_text())
    files = json.loads((root / "assets.json").read_text())
    for frame in request["targetFrames"] + request["contextFrames"]:
        for key in ("imageAsset", "maskAsset"):
            if key not in frame:
                continue
            placeholder = frame[key]["assetId"]
            value = files.get(placeholder[2:-2])
            if not isinstance(value, str) or not value.startswith("assets/") or len(value) <= 7:
                raise ValueError(f"Missing asset ID for {placeholder} in assets.json")
            frame[key]["assetId"] = value
    with (root / "request.json").open("x") as stream:
        json.dump(request, stream, indent=2, allow_nan=False)
        stream.write("\n")


def add_parser(commands):
    p = commands.add_parser("chisel", help="Prepare a local Chisel inpainting request without sending data")
    p.add_argument("scene", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--context", type=int, default=4)
    p.add_argument("--prompt", required=True)
    p.set_defaults(handler=pack)
    p = commands.add_parser(
        "chisel-resolve", help="Fill local Chisel request template with supplied asset IDs"
    )
    p.add_argument("root", type=Path)
    p.set_defaults(handler=resolve)
