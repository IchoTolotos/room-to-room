"""Metric camera convention, sample support and the real training/holdout boundary."""

import json

import numpy as np
import pytest
from PIL import Image

from room_to_room.folds import folds
from room_to_room.phone.prepare import phone
from room_to_room.phone.scan import depth_at_pixels, load_scan, read_depth
from room_to_room.scene import load_depth, load_photo, read_frames


@pytest.fixture
def capture(tmp_path):
    root = tmp_path / "capture"
    (root / "images").mkdir(parents=True)
    (root / "depth").mkdir()
    frames = []
    for i in range(9):
        key = f"photo-{i}"
        pose = np.eye(4)
        pose[0, 3] = i * 0.1
        held = i == 8
        frames.append(
            dict(
                id=key,
                k=[[36, 0, 24], [0, 36, 18], [0, 0, 1]],
                camera_to_world=pose.tolist(),
                doorway=i == 1,
                holdout=held,
            )
        )
        image = Image.new("RGB", (48, 36), (230, 0, 0) if held else (0, 190, 80))
        image.save(root / "images" / f"{key}.jpg", quality=98)
        depth = np.full((6, 8), 5 if held else 2, dtype=np.float32)
        np.savez(
            root / "depth" / f"{key}.npz", depth=depth, confidence=np.full_like(depth, 2, dtype=np.uint8)
        )
    (root / "frames.json").write_text(json.dumps(dict(version=1, frames=frames)))
    return root


def test_prepared_images_depth_and_seeds_share_one_coordinate_system(capture, tmp_path):
    out = tmp_path / "scene"
    phone(capture, out, 24, False, "cpu")
    frames = read_frames(out)
    assert len(frames) == 9 and [f["id"] for f in frames if f["holdout"]] == [8]
    assert load_scan(capture).frames[1].doorway
    frame = frames[1]
    assert load_photo(out, frame).shape == (18, 24, 3)
    np.testing.assert_allclose(frame["k"], [[18, 0, 12], [0, 18, 9], [0, 0, 1]])
    np.testing.assert_allclose(frame["c2w"], [[1, 0, 0, 0.1], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    z = load_depth(out, frame)
    assert z.shape == (18, 24) and np.all(z == 2)
    assert np.all(load_depth(out, frames[-1]) == 5)
    with np.load(out / "seeds.npz", allow_pickle=False) as data:
        xyz, rgb = data["xyz"], data["rgb"]
        assert len(xyz) > 60 and xyz.shape == rgb.shape
        np.testing.assert_allclose(xyz[:, 2], -2)
        assert np.all(rgb[:, 1] > 175)
        # Pixel (0,0) is half a pixel inside the frame. The first camera looks down -Z.
        np.testing.assert_allclose(xyz[np.argmin(xyz[:, 0]), 0], -11.5 / 9, rtol=1e-6)
        np.testing.assert_allclose(xyz[:, 1].max(), 8.5 / 9, rtol=1e-6)


def test_split_overrides_flags_by_input_filename(capture, tmp_path):
    passes = tmp_path / "passes.json"
    passes.write_text(
        json.dumps(
            {
                height: [f"photo-{i}.jpg" for i in range(3 * j, 3 * j + 3)]
                for j, height in enumerate(("high", "middle", "low"))
            }
        )
    )
    folds(passes, tmp_path / "folds", 10)
    out = tmp_path / "scene"
    phone(capture, out, 24, False, "cpu", tmp_path / "folds/high.json")
    frames = read_frames(out)
    assert [(f["id"], f["group"]) for f in frames if f["holdout"]] == [
        (0, "off_path"),
        (1, "off_path"),
        (2, "off_path"),
        (3, "on_path"),
        (6, "on_path"),
    ]
    assert "group" not in frames[8] and not frames[8]["holdout"]


def test_depth_bilinear_interpolation_requires_four_samples_on_one_surface():
    depth = np.array([[2, 2.01], [2.02, 2.03]], dtype=float)
    conf = np.full((2, 2), 2, dtype=np.uint8)

    def sample():
        return depth_at_pixels(depth, conf, 4, 4, 1.5, 1.5)

    assert sample() == pytest.approx(2.015)
    assert np.isnan(depth_at_pixels(depth, conf, 4, 4, -1, 0))
    conf[0, 1] = 1
    assert np.isnan(sample())
    conf[0, 1] = 2
    for invalid in [np.nan, 0, 2.2]:
        depth[1, 1] = invalid
        assert np.isnan(sample())


@pytest.mark.parametrize("key,bad", [("depth", np.inf), ("depth", -1), ("confidence", 3)])
def test_bad_depth_records_fail_before_preparation(tmp_path, key, bad):
    path = tmp_path / "bad.npz"
    data = dict(depth=np.ones((4, 4), dtype=np.float32), confidence=np.ones((4, 4), dtype=np.uint8))
    data[key][1, 0] = bad
    np.savez(path, **data)
    with pytest.raises(ValueError, match="confidence"):
        read_depth(path)


def test_refinement_rejects_an_unsupported_sensor_before_loading_any_weights(capture, tmp_path):
    with pytest.raises(ValueError, match="4032"):
        phone(capture, tmp_path / "out", 24, True, "cpu")
    assert not (tmp_path / "out").exists()


def test_refuse_misaligned_depth_or_unsafe_names(capture):
    np.savez(
        capture / "depth/photo-0.npz",
        depth=np.ones((4, 4), dtype=np.float32),
        confidence=np.ones((4, 4), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="same field of view"):
        load_scan(capture)
    manifest = capture / "frames.json"
    doc = json.loads(manifest.read_text())
    doc["frames"][0]["id"] = "../outside"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="simple frame ID"):
        load_scan(capture)
