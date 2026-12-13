"""Reproduce the local, three-view masked completion exercise without an API account."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from room_to_room.chisel import pack
from room_to_room.render import path_frame

HERE = Path(__file__).parent
SITE = HERE.parents[1] / "viewer/public/berlin"
STEPS = (0, 45, 90)
PROMPT = (
    "A living room with a black electric guitar hanging on the wall. "
    "Reconstruct the masked area consistently with the reference photographs."
)
# A conservative planar patch around the instrument and its strap. The front sits at
# x ≈ 6.11 in the levelled Berlin frame, estimated from two end views (see the guide).
PATCH = np.array([[6.11, y, z, 1] for y, z in ((0.63, 0.19), (0.63, 0.60), (-0.57, 0.60), (-0.57, 0.19))])


def project(frame):
    camera = np.linalg.inv(frame["c2w"])[:3]
    projected = PATCH @ camera.T @ np.asarray(frame["k"]).T
    if np.min(projected[:, 2]) <= 0:
        raise ValueError("The patch must be visible from every selected target")
    vertices = projected[:, :2] / projected[:, 2:]
    if np.min(vertices) < 0 or not np.all(vertices < [frame["width"], frame["height"]]):
        raise ValueError("The patch falls outside the target")
    return vertices.round(4).tolist()


def targets():
    shot = next(s for s in json.loads((HERE / "route.json").read_text()) if s["id"] == "living")
    return [path_frame(shot, i, 180, 1280, 720) for i in STEPS]


def build(frames, output):
    """Resize the three exact training-run renders used as targets in the exercise."""
    source = json.loads((frames / "views.json").read_text())
    poses = {f["name"]: f for f in source["views"]}
    output.mkdir(exist_ok=False, parents=True)
    layout = []
    for f in targets():
        src = poses[f["name"]]
        scale = np.diag([f["width"] / src["width"], f["height"] / src["height"], 1])
        if not (np.allclose(src["c2w"], f["c2w"]) and np.allclose(scale @ src["k"], f["k"])):
            raise ValueError("Input views must use the 180-frame living room path")
        with Image.open(frames / "images" / f["name"]) as im:
            if im.size != (src["width"], src["height"]):
                raise ValueError("Mismatched render resolution")
            im = im.convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
            im.info.clear()
            im.save(output / f["name"], quality=95, subsampling=0)
        layout.append({"name": f["name"], "polygon": project(f)})
    (output / "patch.json").write_text(json.dumps(layout, indent=2) + "\n")


def sample_scene(output):
    """Register the bundled 48 small photos with the calibration used for the splat."""
    records = json.loads((SITE / "cameras/index.json").read_text())["photos"]
    reference = json.loads((HERE / "replay/reference.json").read_text())
    cameras = list(reference.values())
    lens = cameras[0]["intrinsics"]
    if any(c["intrinsics"] != lens for c in cameras):
        raise ValueError("Expected the Berlin single camera calibration")
    pixels = output / "images"
    pixels.mkdir(parents=True)
    frames = []
    for photo in sorted((HERE / "sample").glob("view-*.jpg")):
        rec = records[int(photo.stem.split("-")[1])]
        with Image.open(photo) as image:
            w, h = image.size
        sx, sy = w / lens["width"], h / lens["height"]
        k = [[sx * lens["fx"], 0, sx * lens["cx"]], [0, sy * lens["fy"], sy * lens["cy"]], [0, 0, 1]]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(rec["quaternion"]).as_matrix()
        pose[:3, 3] = rec["position"]
        frames.append(
            dict(
                id=rec["id"],
                name=photo.name,
                holdout=rec["holdout"],
                width=w,
                height=h,
                k=k,
                c2w=pose.tolist(),
            )
        )
        shutil.copyfile(photo, pixels / photo.name)
    (output / "scene.json").write_text(json.dumps(dict(version=1, frames=frames)) + "\n")


def exercise(out):
    out.mkdir(exist_ok=False, parents=True)
    scene, views = out / "scene", out / "targets"
    sample_scene(scene)
    (views / "images").mkdir(parents=True)
    (views / "masks").mkdir()
    frames = targets()
    for f in frames:
        shutil.copyfile(SITE / "completion" / f["name"], views / "images" / f["name"])
        mask = Image.new("L", (f["width"], f["height"]))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in project(f)], fill=255)
        mask.save(views / "masks" / Path(f["name"]).with_suffix(".png"))
    (views / "views.json").write_text(json.dumps(dict(version=1, views=frames), indent=2) + "\n")
    pack(scene, views, out / "packet", prompt=PROMPT, context=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--rebuild-from",
        type=Path,
        help="Rebuild the public targets from a full camera path instead of preparing a packet",
    )
    args = parser.parse_args()
    if args.rebuild_from:
        build(args.rebuild_from, args.out)
    else:
        exercise(args.out)
