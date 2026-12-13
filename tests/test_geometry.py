"""Check the optional GPU objectives and surface constraints against small CPU tensors."""

from importlib import import_module

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")
losses = import_module("room_to_room.losses")
model = import_module("room_to_room.model")
surfaces = import_module("room_to_room.surfaces")


def test_completion_never_moves_the_observed_pixels_even_at_a_window_boundary():
    pred = torch.full((1, 13, 17, 3), 0.2, requires_grad=True)
    target = torch.full_like(pred, 0.75)
    mask = torch.zeros(1, 13, 17, 1)
    mask[:, 4:8, 5:12] = 1
    mask[:, 6, 9] = 0.4
    first = losses.completion_loss(pred, target, mask)
    first.backward()
    keep = (mask == 0).expand_as(pred)
    assert torch.all(pred.grad[keep] == 0)
    assert torch.all(pred.grad[~keep] < 0)
    target[keep] = 0
    assert torch.equal(losses.completion_loss(pred, target, mask), first)
    assert float(losses.completion_loss(pred.detach(), target, torch.zeros_like(mask))) == pytest.approx(
        0, abs=1e-6
    )


def test_ssim_and_depth_loss_use_calibrated_values():
    image = torch.linspace(0, 1, 13 * 13 * 3).reshape(1, 13, 13, 3)
    assert losses.patch_ssim(image, image, window=11, stride=1).item() == pytest.approx(1, abs=1e-6)
    assert losses.patch_ssim(image, 1 - image, window=11, stride=1).item() < 0
    z = torch.tensor([1.0, 2.0, 4.0, 0.25, 0.25], requires_grad=True)
    alpha = torch.tensor([1.0, 1.0, 1.0, 0.1, 1.0])
    measured = torch.tensor([2.0, 2.0, 2.0, 2.0, 0.0])
    loss = losses.geometry_loss(z, alpha, measured)
    # Half and twice the depth have the same log error. Only foreground incurs the extra term.
    assert loss.item() == pytest.approx((2 * np.log(2) + 0.8) / 3)
    loss.backward()
    assert z.grad[0] < 0 and z.grad[2] > 0 and torch.all(z.grad[[1, 3, 4]] == 0)
    assert losses.geometry_loss(z, alpha, torch.zeros_like(z)).item() == 0


def patch(views=4):
    a, b = np.meshgrid(np.linspace(0.006, 0.074, 5), np.linspace(0.006, 0.074, 5))
    points = np.column_stack([np.full(a.size, 0.04), a.ravel(), b.ravel()])
    return points, np.arange(len(points)) % views


def test_fitting_counts_distinct_cameras_and_rejects_nonplanar_cells():
    p, ids = patch()
    good = surfaces.fit_surfaces(p, ids)
    np.testing.assert_array_equal(good.views, [4])
    np.testing.assert_allclose(np.abs(good.normal), [[1, 0, 0]], atol=1e-7)
    assert not surfaces.fit_surfaces(p, np.zeros_like(ids)).normal.any()
    assert not surfaces.fit_surfaces(p[:8], ids[:8]).normal.any()
    line = p.copy()
    line[:, 2] = 0
    assert not surfaces.fit_surfaces(line, ids).normal.any()
    solid = p.copy()
    solid[::2, 0] += 0.025
    assert not surfaces.fit_surfaces(solid, ids).normal.any()
    with pytest.raises(ValueError, match="range"):
        surfaces.fit_surfaces(p + 100_000, ids)


def test_lock_aligns_the_thin_axis_and_preserves_in_plane_momentum():
    p, ids = patch()
    lock = surfaces.SurfaceLock(surfaces.fit_surfaces(p, ids), device="cpu")
    xyz = torch.nn.Parameter(
        torch.tensor([[0.065, 0.017, 0.031], [0.01, 0.01, 0.01], [0.50, 0.50, 0.50], [-0.50, -0.50, -0.50]])
    )
    opt = torch.optim.Adam([xyz], lr=0)
    xyz.grad = torch.tensor([[-2.0, 3.0, 1.0], [-1.0, 2.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    opt.step()
    momentum = opt.state[xyz]["exp_avg"]
    before = momentum.clone()
    params = {
        "means": xyz,
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4),
        "scales": torch.tensor([[0.06, 0.002, 0.001]] * 4).log(),
    }
    lock.apply(params, opt)
    np.testing.assert_allclose(
        xyz.detach().numpy(),
        [[0.043, 0.017, 0.031], [0.037, 0.01, 0.01], [0.50, 0.50, 0.50], [-0.50, -0.50, -0.50]],
        atol=1e-6,
    )
    assert momentum[0, 0] == 0
    assert torch.equal(momentum[0, 1:], before[0, 1:])
    assert torch.equal(momentum[1:], before[1:])
    radius = params["scales"].exp().numpy()
    np.testing.assert_allclose(radius[:2, 2], 0.001, rtol=1e-5)
    assert np.max(radius[:, 0] / radius[:, 1]) <= 3.00001
    assert radius[2:].max() <= 0.015
    rot = Rotation.from_quat(params["quats"].numpy(), scalar_first=True).as_matrix()
    np.testing.assert_allclose(np.abs(rot[:2, :, 2]), [[1, 0, 0], [1, 0, 0]], atol=1e-6)
    np.testing.assert_allclose(rot[2], np.eye(3))


def test_lock_handles_arbitrary_initial_quaternions_and_unoriented_normals():
    rng = np.random.default_rng(42)
    q = torch.tensor(rng.normal(size=(100, 4)))
    n = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(100, 3))), dim=-1)
    result = surfaces.align_thin_axis(q, n)
    np.testing.assert_allclose(result, surfaces.align_thin_axis(q, -n))
    rot = Rotation.from_quat(result.numpy(), scalar_first=True).as_matrix()
    dots = np.einsum("ni,ni->n", rot[:, :, 2], n.numpy())
    np.testing.assert_allclose(np.abs(dots), 1, atol=1e-6)


def test_depth_cache_backprojection_and_missing_depth():
    frame = dict(width=24, height=24, k=[[500, 0, 0], [0, 500, 0], [0, 0, 1]], c2w=np.eye(4))
    with pytest.raises(ValueError, match="metric depth"):
        surfaces.from_depth_cache([frame], [(None, None)])
    depth = torch.full((24, 24), 1.0, dtype=torch.float16)
    grid = surfaces.from_depth_cache([frame] * 3, [(None, depth)] * 3)
    np.testing.assert_array_equal(grid.views, [3])
    np.testing.assert_allclose(grid.centre, [[0.023, 0.023, 1.0]], atol=1e-7)
    np.testing.assert_allclose(np.abs(grid.normal), [[0, 0, 1]], atol=1e-7)


def test_initialization_keeps_seed_pairs_together_and_caps_the_cloud(tmp_path):
    xyz = np.arange(36, dtype=np.float32).reshape(-1, 3)
    np.savez(tmp_path / "seeds.npz", xyz=xyz, rgb=xyz)
    params = model.initialize(tmp_path, degree=1, cap=7, rng=np.random.default_rng(2))
    assert params["means"].shape == (7, 3)
    assert params["shN"].shape == (7, 3, 3) and np.all(params["shN"] == 0)
    reconstructed = (params["sh0"][:, 0] * 0.28209479 + 0.5) * 255
    np.testing.assert_array_equal(np.rint(reconstructed), params["means"])
    assert np.isfinite(params["scales"]).all()
    np.savez(tmp_path / "seeds.npz", xyz=xyz, rgb=xyz + 256)
    with pytest.raises(ValueError, match="finite"):
        model.initialize(tmp_path, degree=1, cap=7, rng=np.random.default_rng(2))
