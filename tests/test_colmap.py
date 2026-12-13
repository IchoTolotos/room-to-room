"""A small, literal binary COLMAP model and the corresponding real image files."""

import json
import struct

import numpy as np
import pytest
from PIL import Image

from room_to_room.colmap import read_points, read_views
from room_to_room.folds import compare_groups, folds, read_fold
from room_to_room.prepare import prepare
from room_to_room.reconstruct import inputs
from room_to_room.scene import read_frames, restrict_training


@pytest.fixture
def capture(tmp_path):
    root = tmp_path / "source"
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    photos = root / "images"
    photos.mkdir()
    with (sparse / "cameras.bin").open("wb") as stream:
        stream.write(struct.pack("<QiiQQ4d", 1, 7, 1, 64, 48, 40, 41, 31, 24))
    with (sparse / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", 12))
        # Deliberately write the images in reverse order. X advances with filename.
        for i in reversed(range(12)):
            name = f"walk-{i:02d}.jpg"
            stream.write(struct.pack("<i7di", 101 + i, 1, 0, 0, 0, -i, 0, 0, 7))
            stream.write(name.encode() + bytes(1))
            stream.write(struct.pack("<Qddq", 1, 31, 24, -1))
            exif = Image.Exif()
            exif[315] = "Remove this sample metadata"
            Image.new("RGB", (64, 48), (i * 4, 45, 33)).save(photos / name, exif=exif)
    with (sparse / "points3D.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", 10))
        for i in range(10):
            stream.write(struct.pack("<Q3d3BdQ", i, i, -1, 4, 10 + i, 20, 30, 0.0, 2))
            stream.write(struct.pack("<iiii", i + 101, 0, 102, 0))
    return root


def test_prepare_holds_out_in_filename_order_and_excludes_all_touching_tracks(tmp_path, capture):
    out = tmp_path / "bundle"
    prepare(capture, out, "images", 32, 4, 2.0, 2)
    frames = read_frames(out)
    assert [f["id"] for f in frames if f["holdout"]] == [101, 105, 109]
    assert frames[1]["source"] == "walk-01.jpg"
    np.testing.assert_array_equal(frames[0]["k"], [[20, 0, 15.5], [0, 20.5, 12], [0, 0, 1]])
    with Image.open(out / "images" / frames[0]["name"]) as im:
        assert im.size == (32, 24)
        assert not im.getexif()
    with np.load(out / "seeds.npz") as data:
        assert data["rgb"][:, 0].tolist() == [11, 12, 13, 15, 16, 17, 19]
        # The first surviving point is one unit above and four units ahead of camera 1.
        pose = np.array(frames[1]["c2w"])
        local = pose[:3, :3].T @ (data["xyz"][0] - pose[:3, 3])
        np.testing.assert_allclose(local, [0, -0.5, 2])
    np.testing.assert_allclose(pose[:3, 1], [0, -1, 0])
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    with pytest.raises(FileExistsError):
        prepare(capture, out, "images", 32, 4, 2.0, 1)


def test_explicit_control_and_pass_splits_cover_capture_exactly_once(tmp_path, capture):
    names = sorted(p.name for p in (capture / "images").iterdir())
    passes = tmp_path / "passes.json"
    passes.write_text(json.dumps(dict(high=names[:4], middle=names[4:8], low=names[8:])))
    root = tmp_path / "plans"
    folds(passes, root, 3)
    for key in ["high", "middle", "low"]:
        labels = read_fold(root / f"{key}.json", names)
        assert sum(v == "off_path" for v in labels.values()) == 4
        assert sum(v == "on_path" for v in labels.values()) == 4
    with pytest.raises(ValueError, match="complete capture"):
        read_fold(root / "low.json", names[:-1])
    out = tmp_path / "bundle"
    prepare(capture, out, "images", 32, 16, 1, 2, holdout=root / "low.json")
    frames = read_frames(out)
    assert [f["source"] for f in frames if f.get("group") == "off_path"] == names[8:]
    assert [f["source"] for f in frames if f.get("group") == "on_path"] == [names[i] for i in [0, 3, 4, 7]]
    assert len([f for f in frames if not f["holdout"]]) == 4


def test_folds_reject_overlaps_and_report_separate_means(tmp_path):
    src = tmp_path / "passes.json"
    src.write_text(json.dumps(dict(high=["a", "b", "c"], middle=["a", "e", "f"], low=["g", "h", "i"])))
    with pytest.raises(ValueError, match="exactly once"):
        folds(src, tmp_path / "bad", 2)
    rows = [
        dict(group="on_path", psnr=30, ssim=0.9, floaters=None),
        dict(group="off_path", psnr=21, ssim=0.7, floaters=0.02),
        dict(group="off_path", psnr=25, ssim=0.8, floaters=None),
    ]
    report = compare_groups(rows)
    assert report["psnr_gap_db"] == pytest.approx(7)
    assert report["groups"]["off_path"]["depth_views"] == 1
    assert report["groups"]["off_path"]["floaters"] == 0.02
    with pytest.raises(ValueError):
        compare_groups(rows[:1])


def test_rgb_selection_cannot_consume_a_test_view(tmp_path):
    frames = [dict(id=i, holdout=i == 2) for i in [1, 2, 3, 4]]
    selection = tmp_path / "ids.json"
    for ids in (["1", "2"], ["1", "1"], ["1", "9"], [1, 3], ["4"]):
        selection.write_text(json.dumps({"ids": ids}))
        with pytest.raises(ValueError):
            restrict_training(frames, selection)
    selection.write_text(json.dumps({"ids": ["4", "1"]}))
    assert [f["id"] for f in restrict_training(frames, selection)] == [1, 2, 4]


@pytest.mark.parametrize("case", ["distortion", "truncated", "escape", "rotation"])
def test_invalid_calibration_is_rejected(capture, case):
    s = capture / "sparse" / "0"
    images = s / "images.bin"
    if case == "distortion":
        (s / "cameras.bin").write_bytes(struct.pack("<QiiQQ", 1, 7, 2, 64, 48))
    elif case == "escape":
        images.write_bytes(images.read_bytes().replace(b"walk-11.jpg", b"../test.jpg"))
    elif case == "rotation":
        raw = bytearray(images.read_bytes())
        raw[12:44] = bytes(32)
        images.write_bytes(raw)
    else:
        images.write_bytes(images.read_bytes()[:-3])
    with pytest.raises(ValueError):
        read_views(s)


def test_raw_inputs_are_oriented_renamed_and_stripped(capture, tmp_path):
    dest = tmp_path / "inputs"
    names = inputs(capture / "images", dest)
    assert names["000011.png"] == "walk-11.jpg"
    with Image.open(dest / "000000.png") as im:
        assert im.size == (64, 48)
        assert not im.getexif()
    Image.new("RGB", (60, 30)).save(capture / "images" / "mixed.png")
    with pytest.raises(ValueError, match="one camera"):
        inputs(capture / "images", tmp_path / "wrong")


def test_depth_anchors_reindex_only_tracks_disjoint_from_test_cameras(capture):
    tracks = {i: [] for i in range(101, 113)}
    points, _ = read_points(capture / "sparse/0/points3D.bin", {101, 105, 109}, tracks=tracks)
    assert tracks[101] == tracks[105] == tracks[109] == []
    np.testing.assert_array_equal(points[tracks[106]], [[5, -1, 4]])
    assert set(tracks[102]) == set(range(7))
