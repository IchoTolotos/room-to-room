"""Check the model exchange on generated fixtures. No account, upload or inference required."""

import json

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from room_to_room.chisel import pack, resolve
from room_to_room.completion import load_teachers
from room_to_room.render import browser_pose, path_frame
from room_to_room.scene import read_frames


def write_json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def job(tmp_path):
    real = tmp_path / "real"
    novel = tmp_path / "novel"
    for r in real, novel:
        (r / "images").mkdir(parents=True)
    (novel / "masks").mkdir()
    frames = []
    for i, x in enumerate([0.2, -4.0, 0.0]):
        pose = np.eye(4)
        pose[0, 3] = x
        f = dict(
            name=f"real-{i}.jpg",
            id=i,
            width=48,
            height=36,
            k=[[25, 0, 24], [0, 25, 18], [0, 0, 1]],
            c2w=pose.tolist(),
            holdout=i == 2,
        )
        frames.append(f)
        # The nearest real camera is held out and has no image on disk.
        if not f["holdout"]:
            Image.new("RGB", (48, 36), (i * 120, 80, 40)).save(real / "images" / f["name"])
    write_json(real / "scene.json", dict(version=1, frames=frames))
    shot = dict(id="window", eye=[0.01, 0, 0], focus=[0, 0, 1], travel=[0.3, 0, 0], fov=62)
    f = path_frame(shot, 0, 1, 1280, 720)
    Image.new("RGB", (1280, 720), (80, 111, 135)).save(novel / "images" / f["name"])
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[20:40, 30:126] = 255
    mask[40, 50] = 64
    Image.fromarray(mask).save(novel / "masks/window-0000.png")
    write_json(novel / "views.json", dict(version=1, views=[f]))
    return real, novel, tmp_path / "packet"


def test_placeholder_request_inverts_hole_mask_and_never_uses_a_held_out_reference(job):
    real, novel, out = job
    prompt = "A window and {{reference-00.png}} in a room."
    pack(real, novel, out, prompt, context=1)
    template = json.loads((out / "request.template.json").read_text())
    assert template["prompt"] == prompt and not template["enhancePrompt"]
    assert template["contextFrames"][0]["camera"]["extrinsics"]["position"] == [0.2, 0.0, 0.0]
    assert len(template["contextFrames"]) == 1
    (target,) = template["targetFrames"]
    camera = target["camera"]
    assert camera["extrinsics"]["coordinateSystem"] == "rdf"
    assert camera["intrinsics"]["cx"] == 640 and camera["intrinsics"]["cy"] == 360
    assert target["imageAsset"] == {"assetId": "{{target-00.png}}"}
    assert target["maskAsset"] == {"assetId": "{{keep-00.png}}"}
    with Image.open(out / "keep-00.png") as keep:
        assert keep.mode == "L" and keep.size == (1280, 720)
        assert keep.getpixel((0, 0)) == 255 and keep.getpixel((33, 27)) == 0
        assert keep.getpixel((50, 40)) == 0
    assert json.loads((out / "order.json").read_text()) == ["window-0000.jpg"]
    assert not (out / "request.json").exists()
    with pytest.raises(ValueError, match="Missing asset ID"):
        resolve(out)
    ids = out / "assets.json"
    files = json.loads(ids.read_text())
    assert files == {"target-00.png": None, "keep-00.png": None, "reference-00.png": None}
    write_json(ids, {k: "assets/" + str(i) for i, k in enumerate(sorted(files))})
    resolve(out)
    request = json.loads((out / "request.json").read_text())
    assert request["targetFrames"][0]["maskAsset"]["assetId"] == "assets/0"
    assert request["prompt"] == prompt
    with pytest.raises(FileExistsError):
        resolve(out)


@pytest.mark.parametrize("value", [0, 255])
def test_masks_must_contain_observed_pixels_and_missing_pixels(job, value):
    real, novel, out = job
    Image.new("L", (1280, 720), value).save(novel / "masks/window-0000.png")
    with pytest.raises(ValueError, match="observed and missing"):
        pack(real, novel, out, "A window", context=1)
    assert not out.exists()


def test_reject_oversized_packets_and_conflicting_poses(job):
    real, novel, out = job
    with pytest.raises(ValueError, match="rollout budget"):
        pack(real, novel, out, "A window", context=125)
    with pytest.raises(ValueError, match="context images"):
        pack(real, novel, out, "A window", context=3)
    path = novel / "views.json"
    novel_data = json.loads(path.read_text())
    frames = read_frames(real)
    for f in (frames[0], frames[-1]):
        novel_data["views"][0]["c2w"] = f["c2w"]
        write_json(path, novel_data)
        with pytest.raises(ValueError, match="overlaps"):
            load_teachers(novel, frames)
    assert not out.exists()


@pytest.mark.parametrize("case", ["color", "size", "escape", "resolution"])
def test_validate_paired_assets_and_target_calibration(job, case):
    real, novel, out = job
    spec = novel / "views.json"
    data = json.loads(spec.read_text())
    size = (1280, 720)
    if case == "resolution":
        size = (640, 360)
        data["views"][0].update(width=640, height=360)
        Image.new("RGB", size).save(novel / "images/window-0000.jpg")
    if case == "escape":
        data["views"][0]["name"] = "../real.jpg"
    mask = Image.new("RGB" if case == "color" else "L", (64, 64) if case == "size" else size)
    mask.paste(255, (0, 0, 5, 5))
    mask.save(novel / "masks/window-0000.png")
    write_json(spec, data)
    with pytest.raises(ValueError, match="grey mask|JPEG basenames|1280"):
        pack(real, novel, out, "A window", context=0)
    assert not out.exists()


def test_path_is_a_closed_rigid_move_and_the_viewer_starts_at_the_first_frame():
    shot = dict(id="window", eye=[3, 0, 1], focus=[0, 1, 0], travel=[0.3, 0, 0], fov=60)
    start, mid, end = (path_frame(shot, i, 180, 1600, 900) for i in [0, 90, 180])
    p = browser_pose(shot)
    np.testing.assert_allclose(p["position"], shot["eye"])
    np.testing.assert_allclose(
        Rotation.from_quat(p["quaternion"]).as_matrix(), np.array(start["c2w"])[:3, :3], atol=1e-10
    )
    np.testing.assert_allclose(start["c2w"], end["c2w"])
    m = np.asarray(mid["c2w"])
    assert np.linalg.norm(m[:3, 3] - shot["eye"]) == pytest.approx(0.3)
    ray = shot["focus"] - m[:3, 3]
    np.testing.assert_allclose(m[:3, 2], ray / np.linalg.norm(ray))
    assert m[1, 1] < 0
    with pytest.raises(ValueError, match="horizontal"):
        path_frame({**shot, "focus": [3, 1, 1]}, 1, 10, 1600, 900)
