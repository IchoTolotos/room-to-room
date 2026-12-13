"""Robust bundle adjustment on the GPU: Levenberg-Marquardt with a Schur complement, in float64 torch.

Camera intrinsics stay fixed except for a shared two-coefficient radial lens. Optional terms
constrain camera centres and couple LiDAR depths to a single fitted metric scale.

Units: reprojection residuals are divided by `px_scale * obs_sigma` (px_scale = width / 1600), so the robust loss
scale is in 1600-px units at any solve resolution; depth residuals are in units of `depth_sigma_m`; the pose prior is
in units of `pose_prior_sigma` (solve units).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

PAIR_CHUNK = 4_000_000


def _skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([z, -v[..., 2], v[..., 1]], -1),
            torch.stack([v[..., 2], z, -v[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def _expso3(w: torch.Tensor) -> torch.Tensor:
    th = torch.linalg.norm(w, dim=-1)[..., None, None]
    K = _skew(w)
    small = th < 1e-12
    th_safe = torch.where(small, torch.ones_like(th), th)
    A = torch.where(small, torch.ones_like(th), torch.sin(th_safe) / th_safe)
    B = torch.where(small, torch.full_like(th, 0.5), (1.0 - torch.cos(th_safe)) / th_safe**2)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + A * K + B * (K @ K)


def _cauchy(s: torch.Tensor, c: float) -> tuple[torch.Tensor, torch.Tensor]:
    c2 = c * c
    return c2 * torch.log1p(s / c2), 1.0 / (1.0 + s / c2)


def _scatter(idx: torch.Tensor, vals: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros((n,) + tuple(vals.shape[1:]), dtype=vals.dtype, device=vals.device)
    out.index_add_(0, idx, vals)
    return out


@dataclass
class LmResult:
    status: str
    iterations: int
    cost: float
    mean_px1600: float
    median_px1600: float
    seconds: float
    globals: dict

    def as_dict(self) -> dict:
        return dict(
            status=self.status,
            iterations=self.iterations,
            cost=self.cost,
            mean_px1600=self.mean_px1600,
            median_px1600=self.median_px1600,
            seconds=round(self.seconds, 2),
            globals=self.globals,
        )


class Problem:
    """State on `device`: R (n,3,3), t (n,3) world-to-camera; f, cx, cy (n,) fixed; X (m,3); observations oi, op, xy;
    depth D (N,) LiDAR metres or nan."""

    def __init__(
        self,
        R,
        t,
        f,
        cx,
        cy,
        X,
        obs_img,
        obs_pt,
        obs_xy,
        *,
        device,
        px_scale,
        k0,
        fixed_lens=False,
        obs_sigma=None,
        depth=None,
        depth_sigma_m=0.015,
        s0=1.0,
        loss_scale=1.5,
        pose_prior_C=None,
        pose_prior_sigma=0.15,
        pose_prior_loss_scale=2.0,
    ):
        dt = torch.float64
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        self.dev = device
        self.R, self.t, self.X = T(R).clone(), T(t).clone(), T(X).clone()
        self.f, self.cx, self.cy = T(f), T(cx), T(cy)
        self.oi = torch.as_tensor(np.asarray(obs_img), dtype=torch.int64, device=device)
        self.op = torch.as_tensor(np.asarray(obs_pt), dtype=torch.int64, device=device)
        self.xy = T(obs_xy)
        self.n, self.m, self.N = len(self.R), len(self.X), len(self.oi)
        self.obs_sigma = torch.ones(self.N, dtype=dt, device=device) if obs_sigma is None else T(obs_sigma)
        self.px_scale = float(px_scale)
        self.kg = T(k0).clone()
        self.fixed_lens = fixed_lens
        self.use_depth = depth is not None
        self.D = (
            T(depth) if depth is not None else torch.full((self.N,), float("nan"), dtype=dt, device=device)
        )
        self.sig = float(depth_sigma_m)
        self.s = torch.tensor(float(s0), dtype=dt, device=device)
        self.c = float(loss_scale)
        self.prior_C = T(pose_prior_C) if pose_prior_C is not None else None
        self.prior_sigma = float(pose_prior_sigma)
        self.prior_c = float(pose_prior_loss_scale)
        self.g = (0 if fixed_lens else 2) + (1 if self.use_depth else 0)
        self._pairs = None

    # ---------------------------------------------------------------- residuals and Jacobians (ba_v2, term for term)
    def residuals(self, jac=True):
        oi, op = self.oi, self.op
        R, t = self.R[oi], self.t[oi]
        RX = torch.einsum("nij,nj->ni", R, self.X[op])
        p = RX + t
        pz = p[:, 2]
        x, y = p[:, 0] / pz, p[:, 1] / pz
        r2 = x * x + y * y
        k1, k2 = self.kg[0], self.kg[1]
        dd = 1.0 + k1 * r2 + k2 * r2 * r2
        f = self.f[oi]
        u = f * x * dd + self.cx[oi]
        v = f * y * dd + self.cy[oi]
        inv_s = 1.0 / (self.px_scale * self.obs_sigma)
        r_uv_raw = torch.stack([u - self.xy[:, 0], v - self.xy[:, 1]], 1)
        r_uv = r_uv_raw * inv_s[:, None]
        hasd = torch.isfinite(self.D) if self.use_depth else torch.zeros_like(pz, dtype=torch.bool)
        Dv = torch.where(hasd, self.D, torch.zeros_like(self.D))
        r_d = torch.where(hasd, (pz / self.s - Dv) / self.sig, torch.zeros_like(pz))
        out = dict(r_uv=r_uv, r_uv_raw=r_uv_raw, r_d=r_d, hasd=hasd, pz=pz)
        if self.prior_C is not None:
            C = -torch.einsum("nji,nj->ni", self.R, self.t)
            out["r_p"] = (C - self.prior_C) / self.prior_sigma
        if not jac:
            return out

        a = k1 + 2.0 * k2 * r2
        M = torch.empty((self.N, 2, 2), dtype=x.dtype, device=x.device)
        M[:, 0, 0] = f * (dd + 2.0 * a * x * x)
        M[:, 0, 1] = f * 2.0 * a * x * y
        M[:, 1, 0] = M[:, 0, 1]
        M[:, 1, 1] = f * (dd + 2.0 * a * y * y)
        dxy = torch.zeros((self.N, 2, 3), dtype=x.dtype, device=x.device)
        dxy[:, 0, 0] = 1.0 / pz
        dxy[:, 0, 2] = -x / pz
        dxy[:, 1, 1] = 1.0 / pz
        dxy[:, 1, 2] = -y / pz
        Jp_uv = (M @ dxy) * inv_s[:, None, None]
        dp_dw = -_skew(RX)
        Jc = torch.zeros((self.N, 3, 6), dtype=x.dtype, device=x.device)
        Jg = torch.zeros((self.N, 3, self.g), dtype=x.dtype, device=x.device)
        Jx = torch.zeros((self.N, 3, 3), dtype=x.dtype, device=x.device)
        Jc[:, :2, 0:3] = Jp_uv @ dp_dw
        Jc[:, :2, 3:6] = Jp_uv
        Jx[:, :2] = Jp_uv @ R
        col = 0
        if not self.fixed_lens:
            Jg[:, 0, 0] = f * x * r2 * inv_s
            Jg[:, 1, 0] = f * y * r2 * inv_s
            Jg[:, 0, 1] = f * x * r2 * r2 * inv_s
            Jg[:, 1, 1] = f * y * r2 * r2 * inv_s
            col = 2
        if self.use_depth:
            hd = hasd.to(x.dtype) / (self.sig * self.s)
            Jc[:, 2, 0:3] = dp_dw[:, 2] * hd[:, None]
            Jc[:, 2, 5] = hd
            Jx[:, 2] = R[:, 2] * hd[:, None]
            Jg[:, 2, col] = -pz / self.s * hd
        out.update(Jc=Jc, Jg=Jg, Jx=Jx)
        if self.prior_C is not None:
            Jp = torch.zeros((self.n, 3, 6), dtype=x.dtype, device=x.device)
            RT = self.R.transpose(1, 2)
            Jp[:, :, 0:3] = -(RT @ _skew(self.t)) / self.prior_sigma
            Jp[:, :, 3:6] = -RT / self.prior_sigma
            out["Jp"] = Jp
        return out

    def cost(self, res) -> float:
        s_uv = (res["r_uv"] ** 2).sum(1)
        c = _cauchy(s_uv, self.c)[0].sum()
        if self.use_depth:
            c = c + _cauchy(res["r_d"] ** 2, 1.0)[0][res["hasd"]].sum()
        if self.prior_C is not None:
            c = c + _cauchy((res["r_p"] ** 2).sum(1), self.prior_c)[0].sum()
        return float(0.5 * c)

    # ---------------------------------------------------------------- normal equations with the Schur complement
    def _track_pairs(self):
        """All ordered (observation a, observation b) pairs that share a 3D point (a == b included)."""
        if self._pairs is not None:
            return self._pairs
        order = torch.argsort(self.op, stable=True)
        pts = self.op[order]
        counts = torch.bincount(pts, minlength=self.m)
        starts = torch.cumsum(counts, 0) - counts
        L = counts[pts]  # track length of each sorted observation
        reps = L  # each observation pairs with every member of its track
        A = torch.repeat_interleave(order, reps)
        base = torch.repeat_interleave(starts[pts], reps)
        within = torch.arange(int(reps.sum()), device=self.dev) - torch.repeat_interleave(
            torch.cumsum(reps, 0) - reps, reps
        )
        B = order[base + within]
        key = self.oi[A] * self.n + self.oi[B]
        self._pairs = (A, B, key)
        return self._pairs

    def normal(self, res):
        w_uv = _cauchy((res["r_uv"] ** 2).sum(1), self.c)[1]
        w_d = _cauchy(res["r_d"] ** 2, 1.0)[1] * res["hasd"] if self.use_depth else torch.zeros_like(w_uv)
        sw = torch.sqrt(torch.stack([w_uv, w_uv, w_d], 1))
        r = torch.cat([res["r_uv"], res["r_d"][:, None]], 1) * sw
        Jc, Jg, Jx = res["Jc"] * sw[..., None], res["Jg"] * sw[..., None], res["Jx"] * sw[..., None]
        n, m = self.n, self.m
        NE = dict(
            U=_scatter(self.oi, torch.einsum("nri,nrj->nij", Jc, Jc), n),
            Ucg=_scatter(self.oi, torch.einsum("nri,nrj->nij", Jc, Jg), n),
            Ugg=torch.einsum("nri,nrj->ij", Jg, Jg),
            V=_scatter(self.op, torch.einsum("nri,nrj->nij", Jx, Jx), m),
            W=torch.einsum("nri,nrj->nij", Jc, Jx),
            gc=_scatter(self.oi, torch.einsum("nri,nr->ni", Jc, r), n),
            gg=torch.einsum("nri,nr->i", Jg, r),
            gx=_scatter(self.op, torch.einsum("nri,nr->ni", Jx, r), m),
            Hg=_scatter(self.op, torch.einsum("nri,nrj->nij", Jg, Jx), m),
        )
        if self.prior_C is not None:
            w_p = _cauchy((res["r_p"] ** 2).sum(1), self.prior_c)[1]
            swp = torch.sqrt(w_p)[:, None]
            rp = res["r_p"] * swp
            Jp = res["Jp"] * swp[:, :, None]
            NE["U"] = NE["U"] + torch.einsum("nri,nrj->nij", Jp, Jp)
            NE["gc"] = NE["gc"] + torch.einsum("nri,nr->ni", Jp, rp)
        return NE

    def solve_step(self, NE, lam):
        n, m, b, g = self.n, self.m, 6, self.g
        diag = lambda M: torch.clamp(torch.diagonal(M, dim1=-2, dim2=-1), 1e-6, 1e32)  # noqa: E731
        U = NE["U"] + torch.diag_embed(lam * diag(NE["U"]))
        V = NE["V"] + torch.diag_embed(lam * diag(NE["V"]))
        Ugg = NE["Ugg"] + torch.diag_embed(lam * diag(NE["Ugg"])) if g else NE["Ugg"]
        Vi = torch.linalg.inv(V)
        W, Hg = NE["W"], NE["Hg"]
        WV = torch.einsum("nij,njk->nik", W, Vi[self.op])
        A, B, key = self._track_pairs()
        Sb = torch.zeros((n * n, b, b), dtype=W.dtype, device=self.dev)
        for s0 in range(0, len(A), PAIR_CHUNK):
            a_, b_ = A[s0 : s0 + PAIR_CHUNK], B[s0 : s0 + PAIR_CHUNK]
            Sb.index_add_(0, key[s0 : s0 + PAIR_CHUNK], torch.matmul(WV[a_], W[b_].transpose(1, 2)))
        cam = -Sb.reshape(n, n, b, b).transpose(1, 2).contiguous()  # (n, b, n, b)
        del Sb
        idx = torch.arange(n, device=self.dev)
        cam[idx, :, idx, :] += U
        C = n * b + g
        S = torch.zeros((C, C), dtype=W.dtype, device=self.dev)
        S[: n * b, : n * b] = cam.reshape(n * b, n * b)
        del cam
        rhs = torch.zeros(C, dtype=W.dtype, device=self.dev)
        rhs[: n * b] = -(
            NE["gc"] - _scatter(self.oi, torch.einsum("nij,nj->ni", WV, NE["gx"][self.op]), n)
        ).reshape(-1)
        if g:
            HgV = torch.einsum("mij,mjk->mik", Hg, Vi)
            Scg = NE["Ucg"] - _scatter(self.oi, torch.einsum("nij,nkj->nik", WV, Hg[self.op]), n)
            S[: n * b, n * b :] = Scg.reshape(n * b, g)
            S[n * b :, : n * b] = Scg.reshape(n * b, g).T
            S[n * b :, n * b :] = Ugg - torch.einsum("mij,mkj->ik", HgV, Hg)
            rhs[n * b :] = -(NE["gg"] - torch.einsum("mij,mj->i", HgV, NE["gx"]))
        Lc, info = torch.linalg.cholesky_ex(S)
        if int(info) != 0:
            return None
        dc = torch.cholesky_solve(rhs[:, None], Lc)[:, 0]
        dcam = dc[: n * b].reshape(n, b)
        dglob = dc[n * b :]
        t_ = NE["gx"] + _scatter(self.op, torch.einsum("nji,nj->ni", W, dcam[self.oi]), m)
        if g:
            t_ = t_ + torch.einsum("mji,j->mi", Hg, dglob)
        dx = -torch.einsum("mij,mj->mi", Vi, t_)
        return dcam, dglob, dx

    def apply(self, dcam, dglob, dx):
        st = (self.R.clone(), self.t.clone(), self.X.clone(), self.kg.clone(), self.s.clone())
        self.R = _expso3(dcam[:, 0:3]) @ self.R
        self.t = self.t + dcam[:, 3:6]
        col = 0
        if not self.fixed_lens:
            self.kg = self.kg + dglob[0:2]
            col = 2
        if self.use_depth:
            self.s = self.s + dglob[col]
        self.X = self.X + dx
        return st

    def restore(self, st):
        self.R, self.t, self.X, self.kg, self.s = st

    # ---------------------------------------------------------------- LM loop (ba_v2.lm, same damping schedule)
    def lm(self, max_iter, ftol, log=None, lam0=1e-4) -> LmResult:
        res = self.residuals()
        cost = self.cost(res)
        lam, nu = lam0, 2.0
        t0 = time.time()
        status, it = "NO_CONVERGENCE", 0
        while it < max_iter:
            it += 1
            step = self.solve_step(self.normal(res), lam)
            if step is None:
                lam *= nu
                nu *= 2.0
                if lam > 1e16:
                    status = "STALLED"
                    break
                continue
            st = self.apply(*step)
            new_res = self.residuals()
            new_cost = self.cost(new_res)
            if np.isfinite(new_cost) and new_cost < cost:
                rel = (cost - new_cost) / max(cost, 1e-12)
                cost, res = new_cost, new_res
                lam = max(lam / 3.0, 1e-9)
                nu = 2.0
                if log and (it % 10 == 0 or it < 5):
                    log(
                        f"lm it {it} cost {cost:.6g} mean1600 {self.err1600(res).mean():.4f} px lam {lam:.2g} "
                        f"{self.globals()} {time.time() - t0:.1f}s"
                    )
                if rel < ftol:
                    status = "CONVERGENCE"
                    break
            else:
                self.restore(st)
                lam *= nu
                nu *= 2.0
                if lam > 1e16:
                    status = "STALLED"
                    break
        res = self.residuals(jac=False)
        e = self.err1600(res)
        return LmResult(
            status,
            it,
            self.cost(res),
            float(e.mean()),
            float(np.median(e)),
            time.time() - t0,
            self.globals(),
        )

    def err1600(self, res) -> np.ndarray:
        return (torch.linalg.norm(res["r_uv_raw"], dim=1) / self.px_scale).cpu().numpy()

    def globals(self) -> dict:
        out = {"k1": float(self.kg[0]), "k2": float(self.kg[1])}
        if self.use_depth:
            out["s"] = float(self.s)
        return out

    def numpy_state(self) -> dict:
        return dict(
            R=self.R.cpu().numpy(),
            t=self.t.cpu().numpy(),
            X=self.X.cpu().numpy(),
            k=self.kg.cpu().numpy(),
            s=float(self.s),
        )
