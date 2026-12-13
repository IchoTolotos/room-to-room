"""Exercise the scene-relative path without a GPU, network or checkpoint."""

from importlib import import_module

import numpy as np
import pytest

torch = pytest.importorskip("torch")
estimated = import_module("room_to_room.estimated")
priors = import_module("room_to_room.priors")


def test_inverse_depth_fit_rejects_bad_tracks_and_blank_frames():
    raw = np.linspace(1, 4, 100, dtype=np.float32).reshape(10, 10)
    y, x = np.indices(raw.shape)
    z = 1 / (raw * 0.4 + 0.65)
    anchors = (np.stack([x + 0.5, y + 0.5, np.ones_like(y)], axis=-1) * z[..., None]).reshape(-1, 3)
    anchors[::10] *= 3
    frame = {"width": 10, "height": 10}
    np.testing.assert_allclose(estimated.align(raw, frame, anchors), z, atol=1e-5)
    assert not estimated.align(np.ones_like(raw), frame, anchors).any()
    assert not estimated.align(raw, frame, anchors[:10]).any()


def test_reprojection_needs_two_other_views_and_avoids_edges():
    depth = torch.full((3, 10, 10), 2.0)
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, 0, 3] = torch.tensor([0.0, -0.5, 0.5])
    k = torch.diag(torch.tensor([4.0, 4.0, 1.0])).repeat(3, 1, 1)
    adjacent = [[1, 2], [0, 2], [0, 1]]
    checked = estimated.consensus(depth, poses, k, adjacent)
    assert checked[0, 5, 5] == 2
    assert checked[0, 5, 0] == checked[0, 5, 9] == 0
    depth[1, 5, 7] = 4
    assert estimated.consensus(depth, poses, k, adjacent)[0, 5, 5] == 0
    depth[2] = 0
    assert not estimated.consensus(depth, poses, k, adjacent).any()


def test_carving_protects_supported_occluded_and_out_of_frame_points():
    xyz = torch.tensor([[1.0, 1, 1], [1.0, 1, 2], [1.0, 1, 3], [1.0, 1, -1], [50.0, 1, 1], [-0.1, 1, 1]])
    proj = torch.eye(4)[:3].repeat(4, 1, 1)
    depth = torch.full((4, 8, 8), 2.0)
    assert priors.carve_mask(xyz, proj, depth).tolist() == [True, False, False, False, False, False]
    depth[0, 1, 1] = 1
    assert not priors.carve_mask(xyz, proj, depth).any()
    depth[:2].zero_()
    assert not priors.carve_mask(xyz, proj, depth).any()


def test_soft_plane_moves_only_out_of_band_points_in_supported_cells():
    xyz = torch.tensor([[0.2, 0.6, 0.2], [0.2, 0.21, 0.2], [1.2, 0.6, 0.2]])
    old = xyz.clone()
    code = priors.keys(torch.zeros(1, 3, dtype=torch.int64))
    priors.attract(xyz, code, torch.full((1, 3), 0.2), torch.tensor([[0.0, 1.0, 0.0]]), 1.0)
    assert 0.2 < xyz[0, 1] < old[0, 1]
    torch.testing.assert_close(xyz[1:], old[1:])
    torch.testing.assert_close(xyz[:, [0, 2]], old[:, [0, 2]])


def test_different_camera_split_is_rejected_before_loading_depth(tmp_path):
    (tmp_path / "depth.json").write_text('{"scene_sha256":"same","ids":[1,2,3]}')
    with pytest.raises(ValueError, match="training cameras"):
        priors.EstimatedPriors(tmp_path, [{"id": 1}, {"id": 2}], [], {"scene_sha256": "same"}, None, None)


def test_estimated_planes_and_depth_gradient_use_the_training_grid(tmp_path):
    (tmp_path / "depth.json").write_text('{"scene_sha256":"same","ids":[0,1,2,3]}')
    z = np.full((4, 32, 32), 1.0, dtype=np.float16)
    z[0, 0, 0] = 0
    np.save(tmp_path / "z.npy", z)
    pose = torch.eye(4).repeat(4, 1, 1)
    pose[:, 0, 3] = torch.tensor([0.0, 0.03, 0.06, 1.0])
    k = torch.tensor([[256.0, 0, 64], [0, 256, 64], [0, 0, 1]]).repeat(4, 1, 1)
    frames = [dict(id=i, c2w=pose[i].tolist(), k=k[i].tolist(), width=128, height=128) for i in range(4)]
    images = [(torch.full((128, 128, 3), i, dtype=torch.uint8), None) for i in range(4)]
    spec = {"scene_sha256": "same", "extent": 6.0}
    prior = priors.EstimatedPriors(tmp_path, frames, images, spec, torch.linalg.inv(pose), k)
    assert spec["estimated"]["plane_cells"] > 0
    assert len(prior.seeds[0]) == z.size - 1
    assert (prior.seeds[0][:, 2] == 1).all()
    rgbd = torch.full((1, 128, 128, 4), 0.5, requires_grad=True)
    prior.loss(0, rgbd, torch.ones((1, 128, 128, 1))).backward()
    assert rgbd.grad[0, 2, 2, 3] == 0
    assert rgbd.grad[0, 2, 6, 3] < 0
    params = {"means": torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 1.0]]), "opacities": torch.zeros(2)}
    prior.apply(params, 500, 1000)
    assert params["opacities"][0] < 0
    assert params["opacities"][1] == 0
