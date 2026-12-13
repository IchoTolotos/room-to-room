"""Make room plans from thumbnails, then isolate pixel correspondences for the local solves."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from room_to_room.colmap import _name, level_world, read, read_views
from room_to_room.prepare import split


def tracks(sparse: Path, excluded: set[int]):
    """Group 2D observations by landmark. Strip test observations and all tracks touching them."""
    features = {}
    rejected = set()
    with (sparse / "images.bin").open("rb") as stream:
        for _ in range(read(stream, "Q")[0]):
            iid = read(stream, "i7di")[0]
            _name(stream)
            n = read(stream, "Q")[0]
            data = np.fromfile(stream, [("xy", "<f8", (2,)), ("id", "<i8")], count=n)
            if len(data) != n:
                raise ValueError(f"Truncated observations in camera {iid}")
            valid = data[data["id"] >= 0]
            if iid in excluded:
                rejected.update(valid["id"].tolist())
            else:
                features[iid] = valid
    remove_ids = np.array(sorted(rejected), dtype=np.int64)
    return {i: feat[~np.isin(feat["id"], remove_ids)] for i, feat in features.items()}


def centres_and_tracks(sparse, excluded):
    with (sparse / "points3D.bin").open("rb") as f:
        for _ in range(read(f, "Q")[0]):
            point_id, x, y, z, _, _, _, _, count = read(f, "Q3d3BdQ")
            track = read(f, f"{2 * count}i")[::2]
            if excluded.isdisjoint(track):
                yield point_id, (x, y, z)


def camera(pose, view):
    fx, fy = view.k[0, 0], view.k[1, 1]
    return dict(
        extrinsics=dict(
            position=pose[:3, 3].tolist(),
            quaternion=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
            coordinateSystem="rdf",
        ),
        intrinsics=dict(
            fx=fx, fy=fy, cx=view.k[0, 2], cy=view.k[1, 2], width=view.width, height=view.height
        ),
    )


def prepare(source, work):
    groups = json.loads(Path(__file__).with_name("groups.json").read_text())
    labels = [str(room + 1) for room, count in groups for _ in range(count)]
    sparse = source / "sparse" / "0"
    views = read_views(sparse)
    if len(views) != len(labels) or views[0].name != "indoor_DSC00040.JPG":
        raise ValueError("This experiment expects the 1,511-image undistorted Berlin dataset")
    excluded = split(views, 16)
    transform = level_world(views, 1)
    features = tracks(sparse, excluded)
    points = dict(centres_and_tracks(sparse, excluded))
    maps = {}
    root = work / "inputs"
    root.mkdir(exist_ok=False, parents=True)
    (work / "pixels").mkdir()
    (root / "colors").mkdir()
    # Geometry is used for evaluating alignment and selecting surfaces, never fed to the mapper.
    refs = {str(v.id): camera(transform @ v.c2w, v) for v in views if v.id not in excluded}
    (work / "reference.json").write_text(json.dumps(refs))

    def export(pair):
        view, label = pair
        if view.id in excluded:
            return None
        name = str(view.id)
        feat = features[view.id]
        np.savez(root / f"{name}.npz", xy=feat["xy"], track=feat["id"])
        xyz = np.array([points[t] for t in feat["id"]]).reshape(-1, 3)
        visible = xyz @ transform[:3, :3].T + transform[:3, 3]
        visible.astype("<f4").tofile(work / "pixels" / f"{name}.xyz")
        source_photo = (source / "images_4" / view.name).resolve()
        (root / "colors" / f"{name}.png").symlink_to(source_photo)
        with Image.open(source_photo) as im:
            if im.size != (view.width // 4, view.height // 4):
                raise ValueError(f"Expected quarter-resolution image {view.name}")
            small = im.convert("RGB").resize((400, 228), Image.Resampling.LANCZOS)
            (work / "pixels" / f"{name}.rgb").write_bytes(small.tobytes())
            luma = small.convert("L").resize((32, 24), Image.Resampling.BOX)
            return dict(id=name, roomId=label, thumbnail=list(luma.tobytes()))

    with ThreadPoolExecutor(5) as pool:
        result = [row for row in pool.map(export, zip(views, labels, strict=True)) if row is not None]
    for name in refs:
        maps[name] = refs[name]["intrinsics"]
    (root / "cameras.json").write_text(json.dumps(maps))
    (work / "photos.json").write_text(json.dumps(result))
    print(
        f"{len(result)} candidate views. {len(points)} landmarks kept after holdout filtering.", flush=True
    )
