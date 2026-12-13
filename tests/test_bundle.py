"""The GPU bundle adjuster on a small synthetic room, on the CPU: exact Jacobians and recovery of a perturbed solve."""

from importlib import import_module

import numpy as np
import pytest

torch = pytest.importorskip("torch")

bundle = import_module("room_to_room.phone.bundle")
Problem, _expso3 = bundle.Problem, bundle._expso3


def scene(seed=0):
    rng = np.random.default_rng(seed)
    n, m = 10, 300
    R = _expso3(torch.tensor(rng.normal(0, 0.2, (n, 3)))).numpy()
    C = rng.normal(0, 0.5, (n, 3))
    t = -np.einsum("nij,nj->ni", R, C)
    X = rng.normal(0, 1, (m, 3)) + np.array([0, 0, 5.0])
    oi, op = [], []
    for j in range(m):
        for i in rng.choice(n, rng.integers(2, 7), replace=False):
            oi.append(i)
            op.append(j)
    oi, op = np.array(oi), np.array(op)
    f, cx, cy = np.full(n, 1400.0), np.full(n, 1000.0), np.full(n, 760.0)
    k = (0.05, -0.08)
    p = np.einsum("nij,nj->ni", R[oi], X[op]) + t[oi]
    x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    r2 = x * x + y * y
    dd = 1 + k[0] * r2 + k[1] * r2 * r2
    xy = np.stack([f[oi] * x * dd + cx[oi], f[oi] * y * dd + cy[oi]], 1)
    D = p[:, 2] / 0.99
    return dict(R=R, t=t, C=C, X=X, oi=oi, op=op, f=f, cx=cx, cy=cy, k=k, xy=xy, D=D)


def problem(s, R, t, X, k0):
    return Problem(
        R,
        t,
        s["f"],
        s["cx"],
        s["cy"],
        X,
        s["oi"],
        s["op"],
        s["xy"],
        device="cpu",
        px_scale=1.0,
        k0=k0,
        depth=s["D"],
        s0=1.0,
        pose_prior_C=s["C"],
        pose_prior_sigma=0.15,
    )


def test_jacobians_match_finite_differences():
    s = scene()
    pr = problem(s, s["R"], s["t"], s["X"] + 0.01, (0.04, -0.07))
    res = pr.residuals()
    eps = 1e-6
    X0 = pr.X.clone()
    for j in range(3):
        pr.X = X0.clone()
        pr.X[:, j] += eps
        num = (
            torch.cat([pr.residuals(jac=False)["r_uv"], pr.residuals(jac=False)["r_d"][:, None]], 1)
            - torch.cat([res["r_uv"], res["r_d"][:, None]], 1)
        ) / eps
        np.testing.assert_allclose(num.numpy(), res["Jx"][:, :, j].numpy(), rtol=1e-3, atol=1e-3)


def test_lm_recovers_the_solve():
    s = scene()
    rng = np.random.default_rng(1)
    R0 = _expso3(torch.tensor(rng.normal(0, 0.005, (10, 3)))).numpy() @ s["R"]
    pr = problem(
        s,
        R0,
        s["t"] + rng.normal(0, 0.01, s["t"].shape),
        s["X"] + rng.normal(0, 0.01, s["X"].shape),
        (0, 0),
    )
    out = pr.lm(max_iter=100, ftol=1e-12)
    assert out.median_px1600 < 1e-3
    np.testing.assert_allclose(pr.kg.numpy(), s["k"], atol=1e-4)
    assert abs(float(pr.s) - 0.99) < 1e-4
