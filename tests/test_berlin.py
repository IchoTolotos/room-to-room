"""Check the published scene against the raw run records and the explicit file inventory."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest
from PIL import Image

from experiments.berlin import mask, rooms
from room_to_room.render import browser_pose
from room_to_room.scene import read_frames
from room_to_room.spz import HEADER

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "viewer/public/berlin"
LAB = ROOT / "experiments/berlin"
RUNS = LAB / "results"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def test_filters_are_disjoint_from_test_cameras_and_trace_back_to_the_plans():
    data = read(ASSETS / "cameras/index.json")
    photos = data["photos"]
    assert len({p["id"] for p in photos}) == len(photos) == 1511
    assert [r for r in photos if r["holdout"]] == photos[::16]
    train = {row["id"] for row in photos if not row["holdout"]}
    assert len(train) == 1416
    for key in ("uniform", "selected"):
        ids = data["filters"][key]
        assert list(map(str, ids)) == read(RUNS / f"{key}.json")["ids"]
        assert len(set(ids)) == len(ids) == 512 and set(ids) <= train
    summary = read(RUNS / "alignment-incremental.json")
    for key in ("linked", "backbone"):
        ids = data["filters"][key]
        assert list(map(str, ids)) == summary[key]["ids"]
        assert len(set(ids)) == len(ids) == summary[key]["registered"] and set(ids) <= train


@pytest.mark.parametrize("run", ["full", "uniform", "selected"])
def test_every_displayed_score_is_from_the_matching_exported_run(run):
    index = read(ASSETS / "index.json")
    record_dir = RUNS / ("rooms" if run == "full" else run)
    info = read(record_dir / "run.json")
    report = read(record_dir / "scores.json")
    held = [r["id"] for r in read(ASSETS / "cameras/index.json")["photos"] if r["holdout"]]
    assert [v["name"] for v in report["views"]] == [f"{i:08d}.jpg" for i in held]
    assert len(held) == info["holdout"] == 95
    if run == "full":
        assert info["recipe"] == "planes-da3-rooms-bounded"
        assert read(record_dir / "schedule.json")["generated_photos"] == 0
    else:
        assert info["teachers"] == 0 and info["depth"] is False
        assert info["scene_sha256"] == read(RUNS / "full/run.json")["scene_sha256"]
    assert {**info["export"], "training": info["training"], "steps": info["steps"]} == index["models"][run]
    if run != "full":
        assert digest(RUNS / f"{run}.json") == info["selection_sha256"]
    for field in ("psnr", "ssim"):
        value = mean(r[field] for r in report["views"])
        assert value == pytest.approx(report["mean"][field], abs=1e-10)
        assert value == pytest.approx(index["means"][run][field], abs=1e-10)
    assert len({m["id"] for m in index["matches"]}) == 7
    for match in index["matches"]:
        record = report["views"][held.index(match["id"])]
        assert match["scores"][run] == {k: record[k] for k in ("psnr", "ssim")}


def test_six_room_training_uses_every_training_camera_and_no_validation_cameras():
    rooms.replay()
    frames = read(RUNS / "rooms/scene.json")["frames"]
    assert {f["id"] for f in frames if f["holdout"]} == {
        p["id"] for p in read(ASSETS / "cameras/index.json")["photos"] if p["holdout"]
    }
    groups = rooms.assignments(frames)
    assert len(groups) == 6 and sum(map(len, groups.values())) == 1467
    assert len(set().union(*groups.values())) == 1416


def test_walkthrough_download_budget():
    files = read(ASSETS / "index.json")["walk"]
    assert set(files) == {"core", "west", "living", "bedroom"}
    assert sum(part["gaussians"] for part in files.values()) == 3_400_000
    assert sum(part["bytes"] for part in files.values()) < 53_000_000
    assert files["core"]["bytes"] + files["living"]["bytes"] < 30_000_000
    assert all(files["core"]["bytes"] + files[key]["bytes"] < 33_000_000 for key in files if key != "core")


@pytest.mark.parametrize("part", ["core", "living", "west", "bedroom"])
def test_walkthrough_preserves_directional_colour_and_matches_manifest(part):
    info = read(ASSETS / "index.json")["walk"][part]
    model = ASSETS / info["file"]
    assert model.stat().st_size == info["bytes"]
    assert digest(model) == info["sha256"]
    assert model.name == f"{part}-{info['sha256'][:8]}.spz"
    count = info["gaussians"]
    with gzip.open(model, "rb") as stream:
        assert HEADER.unpack(stream.read(HEADER.size)) == (b"NGSP", 3, count, 1, 12, 0, 0)
        # SPZ stores three 24-bit coordinates per splat before the opacity plane.
        stream.seek(HEADER.size + count * 9)
        opacity = stream.read(count)
        assert len(opacity) == count and 0 not in opacity


def test_the_static_site_contains_exactly_the_intended_assets():
    guide = read(ASSETS / "index.json")
    photos = read(ASSETS / "cameras/index.json")
    inventory = {
        "index.json",
        *(item["file"] for item in guide["walk"].values()),
        "walkthrough.mp4",
        "cameras/index.json",
        "cameras/cutaway.bin",
        "cameras/section.webp",
        "completion/patch.json",
    }
    for room, shot in zip(guide["rooms"], read(LAB / "route.json"), strict=True):
        assert room["id"] == shot["id"] and room["fov"] == shot["fov"]
        expected = browser_pose(shot)
        assert room["pose"]["coordinate_system"] == "rdf"
        for field in ("position", "quaternion"):
            np.testing.assert_allclose(room["pose"][field], expected[field], atol=1e-7)
        inventory.update(f"rooms/{room['id']}.{ext}" for ext in ("jpg", "webp"))
    for m in guide["matches"]:
        inventory.add(f"matches/{m['id']}.webp")
        inventory.update(f"matches/{m['id']}-{suffix}.jpg" for suffix in ["photo", *guide["models"]])
    for start in range(0, len(photos["photos"]), photos["tiles"] ** 2):
        inventory.add(f"cameras/{start // photos['tiles'] ** 2}.webp")
    for view in mask.targets():
        inventory.add("completion/" + view["name"])
    assert (ASSETS / "cameras/cutaway.bin").stat().st_size % 6 == 0
    assert {p.relative_to(ASSETS).as_posix() for p in ASSETS.rglob("*") if p.is_file()} == inventory
    assert {p.name for p in ASSETS.parent.iterdir()} == {"berlin", "mark.svg", "licenses.txt"}
    sample = LAB / "sample"
    assert {p.name for p in sample.iterdir()} == {f"view-{i:04d}.jpg" for i in range(156, 204)}
    for directory in (ASSETS, sample, ROOT / "docs"):
        for path in directory.rglob("*"):
            if path.suffix not in (".jpg", ".webp", ".png"):
                continue
            with Image.open(path) as im:
                assert not im.getexif() and not ({"xmp", "exif", "comment"} & set(im.info)), path
                im.verify()


def test_mask_exercise_projects_the_same_patch_and_excludes_all_test_cameras(tmp_path):
    out = tmp_path / "example"
    mask.exercise(out)
    real = read_frames(out / "scene")
    training = [f["c2w"] for f in real if not f["holdout"]]
    assert len(real) == 48 and len(training) == 45
    packet = read(out / "packet/request.template.json")
    assert len(packet["targetFrames"]) == 3 and len(packet["contextFrames"]) == 4
    for ref in packet["contextFrames"]:
        pose = ref["camera"]["extrinsics"]["position"]
        assert any(np.allclose(pose, np.asarray(c)[:3, 3]) for c in training)
    patches = read(ASSETS / "completion/patch.json")
    for i, (entry, frame) in enumerate(zip(patches, mask.targets(), strict=True)):
        assert entry["name"] == frame["name"]
        np.testing.assert_allclose(entry["polygon"], mask.project(frame), atol=1e-4)
        with Image.open(out / f"packet/keep-{i:02d}.png") as keep:
            assert keep.size == (1280, 720)
            centre = np.mean(entry["polygon"], axis=0).astype(int)
            assert keep.getpixel(tuple(centre)) == 0 and keep.getpixel((0, 0)) == 255


def test_depth_experiment_matches_the_full_run_and_checks_the_same_held_out_cameras():
    original = read(RUNS / "full/run.json")
    depth = read(RUNS / "depth/run.json")
    for key in ("scene_sha256", "training", "holdout", "steps", "cap", "degree", "seed"):
        assert depth[key] == original[key]
    assert depth["estimated"]["scene_sha256"] == original["scene_sha256"]
    assert depth["estimated"]["plane_cells"] > 0
    assert depth["estimated"]["opacity_reductions"] > 0
    assert 0 < depth["estimated"]["supported_views"] <= depth["training"]
    reference = read(RUNS / "full/scores.json")["views"]
    measured = read(RUNS / "depth/scores.json")
    assert [v["name"] for v in reference] == [v["name"] for v in measured["views"]]
    for key in ("psnr", "ssim"):
        assert mean(r[key] for r in measured["views"]) == pytest.approx(measured["mean"][key], abs=1e-10)
    data = [read(RUNS / model / "landmarks.json") for model in ("full", "depth")]
    assert data[0]["observations"] == data[1]["observations"] > 0
    assert data[0]["views"] == data[1]["views"] == len(reference)
