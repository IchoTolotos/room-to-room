"""Hybrid pose refinement for calibrated 4032 × 3024 ARKit and depth sequences.

Triangulate separately with RootSIFT and ALIKED / LightGlue, estimate a shared radial lens,
then solve both sets of tracks together with depth and position priors.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as p
import torch
from PIL import Image

from .bundle import Problem
from .cpus import pool_size, usable_cpus
from .scan import PHOTO_H, PHOTO_W, Scan, depth_at_pixels, read_depth


def log(event, **details):
    print(json.dumps({"event": event, **details}, allow_nan=False), flush=True)


SEED = 42
SIFT_FEATURES = 8192
SIFT_GIB_PER_WORKER = 4.0  # OpenCV SIFT on a 4032 x 3024 photo peaks at 3.3 GB per process
ALIKED_KEYPOINTS = 4096
ALIKED_THRESHOLD = 0.01
ALIKED_SIGMA = 1.67  # ALIKED observations count with 1/1.67 the weight of SIFT ones
LOSS_SCALE = 1.5  # Cauchy scale, px at 1600
DEPTH_SIGMA_M = 0.015
POSE_PRIOR_SIGMA = 0.15
STAGE1_PRIOR_SIGMA = 0.10
PRUNE_PX = 3.5  # px at 1600 (stage 1) / sigmas (hybrid)
MIN_RAW_MATCHES = 15
MIN_OBS_PER_PHOTO = 20  # fewer solve observations than this: the photo is not registered
MAX_UNREGISTERED_SHARE = 0.05
MAX_DRIFT_MEDIAN_M = 0.10  # solved camera centres vs ARKit after a similarity fit


@dataclass
class SolveResult:
    model_dir: Path
    stats: dict
    seconds: dict = field(default_factory=dict)


# pairs
def make_pairs(scan: Scan) -> list[tuple[int, int]]:
    """Pair each view with the next 10 photos in capture order, the 20 nearest ARKit cameras within
    5 m not facing away, and the 60 nearest photos of a doorway photo."""
    C = np.array([f.c2w_cv[:3, 3] for f in scan.frames])
    fwd = np.array([f.c2w_cv[:3, 2] for f in scan.frames])  # = -z of the ARKit (RUB) camera
    n = len(C)
    pairs = set()
    for i in range(n):
        for j in range(i + 1, min(n, i + 11)):
            pairs.add((i, j))
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    cosang = fwd @ fwd.T
    for i in range(n):
        cand = [j for j in np.argsort(D[i]) if j != i and D[i, j] < 5 and cosang[i, j] > -0.2][:20]
        pairs.update((min(i, int(j)), max(i, int(j))) for j in cand)
    for i, f in enumerate(scan.frames):
        if f.doorway:
            cand = [j for j in np.argsort(D[i]) if j != i and D[i, j] < 6][:60]
            pairs.update((min(i, int(j)), max(i, int(j))) for j in cand)
    return sorted(pairs)


# databases
def _radial_cameras(db_path: Path, scan: Scan, width: int) -> None:
    s = width / PHOTO_W
    by_name = {f.id + ".jpg": f for f in scan.frames}
    db = p.Database.open(db_path)
    for im in db.read_all_images():
        f = by_name[im.name]
        cam = db.read_camera(im.camera_id)
        cam.model = p.CameraModelId.RADIAL
        cam.width, cam.height = width, width * 3 // 4
        cam.params = [f.fx * s, f.cx * s, f.cy * s, 0.0, 0.0]
        cam.has_prior_focal_length = True
        db.update_camera(cam)
    db.close()


def _tvg(res_scale: float) -> p.TwoViewGeometryOptions:
    o = p.TwoViewGeometryOptions()
    o.ransac.max_error = 6.0 * res_scale
    o.ransac.random_seed = SEED
    o.ransac.num_threads = 1
    return o


def _write_db(
    db_path: Path,
    scan: Scan,
    image_dir: Path,
    width: int,
    names: list[str],
    kps: list[np.ndarray],
    matches: dict,
    work: Path,
    res_scale: float,
) -> None:
    """One RADIAL ARKit camera per photo, keypoints in COLMAP pixel convention
    (cv2 + 0.5), raw matches of pairs with >= 15 matches, then seeded two-view verification."""
    p.Database.open(db_path).close()  # import_images needs an existing database
    p.import_images(db_path, image_dir, camera_mode=p.CameraMode.PER_IMAGE, image_names=names)
    _radial_cameras(db_path, scan, width)
    db = p.Database.open(db_path)
    ids = {im.name: im.image_id for im in db.read_all_images()}
    for i, n in enumerate(names):
        db.write_keypoints(ids[n], (kps[i] + 0.5).astype(np.float32))
    for (i, j), m in matches.items():
        db.write_matches(ids[names[i]], ids[names[j]], m)
    db.close()
    (work / "pairs.txt").write_text("\n".join(f"{names[i]} {names[j]}" for i, j in matches))
    p.verify_matches(db_path, work / "pairs.txt", _tvg(res_scale))


def _sift(path: Path):
    """OpenCV SIFT on the grayscale original, RootSIFT descriptors."""
    import cv2

    cv2.setNumThreads(1)
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape != (PHOTO_H, PHOTO_W):
        raise ValueError(f"{path.name}: cannot read a {PHOTO_W}x{PHOTO_H} photo")
    k, d = cv2.SIFT_create(nfeatures=SIFT_FEATURES).detectAndCompute(g, None)
    if d is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-8)
    return np.array([q.pt for q in k], np.float32).reshape(-1, 2), np.sqrt(d).astype(np.float32)


def _mutual_ratio(di: torch.Tensor, dj: torch.Tensor) -> np.ndarray:
    """cv2 BFMatcher L2 knn(2) with ratio 0.8, kept when j's nearest neighbour is i."""
    dist = torch.cdist(di, dj, compute_mode="use_mm_for_euclid_dist")  # full fp32: TF32 is checked off
    two = dist.topk(2, dim=1, largest=False)
    back = dist.argmin(dim=0)
    q = torch.arange(di.shape[0], device=di.device)
    nn = two.indices[:, 0]
    keep = (two.values[:, 0] < 0.8 * two.values[:, 1]) & (back[nn] == q)
    return torch.stack([q[keep], nn[keep]], 1).cpu().numpy().astype(np.uint32)


def sift_database(scan: Scan, work: Path, pairs, device) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    names = [f.id + ".jpg" for f in scan.frames]
    with ProcessPoolExecutor(
        pool_size(SIFT_GIB_PER_WORKER), mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        feats = list(ex.map(_sift, [f.image for f in scan.frames], chunksize=2))
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("TF32 matmul is on; SIFT distances need full fp32")
    kps = [k for k, _ in feats]
    desc = [torch.from_numpy(d).to(device) for _, d in feats]
    del feats
    matches = {}
    with torch.no_grad():
        for i, j in pairs:
            if len(desc[i]) < 2 or len(desc[j]) < 2:
                continue
            m = _mutual_ratio(desc[i], desc[j])
            if len(m) >= MIN_RAW_MATCHES:
                matches[(i, j)] = m
    del desc
    db_path = work / "database.db"
    _write_db(
        db_path, scan, scan.frames[0].image.parent, PHOTO_W, names, kps, matches, work, PHOTO_W / 1600.0
    )
    return db_path


def _resize_1600(job):
    src, dst = job
    Image.open(src).resize((1600, 1200), Image.LANCZOS).save(dst, quality=92)


def aliked_database(scan: Scan, work: Path, pairs, device) -> tuple[Path, Path]:
    """ALIKED + LightGlue on 1600 x 1200 photos (PIL LANCZOS, JPEG q92)."""
    from lightglue import ALIKED, LightGlue
    from lightglue.utils import load_image

    work.mkdir(parents=True, exist_ok=True)
    img_dir = work / "images1600"
    img_dir.mkdir(exist_ok=True)
    names = [f.id + ".jpg" for f in scan.frames]
    # Spawn fresh processes. this runs beside the SIFT solve's threads, and forking a process that has other threads running
    # can leave the child holding a lock no one will release
    with ProcessPoolExecutor(pool_size(1.0), mp_context=multiprocessing.get_context("spawn")) as ex:
        list(
            ex.map(
                _resize_1600,
                [(f.image, img_dir / n) for f, n in zip(scan.frames, names, strict=True)],
                chunksize=8,
            )
        )
    torch.manual_seed(SEED)
    ext = ALIKED(max_num_keypoints=ALIKED_KEYPOINTS, detection_threshold=ALIKED_THRESHOLD).eval().to(device)
    lg = LightGlue(features="aliked", depth_confidence=-1, width_confidence=-1).eval().to(device)
    feats, kps = [], []
    with torch.no_grad():
        for n in names:
            f = ext.extract(load_image(img_dir / n).to(device))
            feats.append(f)
            kps.append(f["keypoints"][0].cpu().numpy())
        matches = {}
        for i, j in pairs:
            m = lg({"image0": feats[i], "image1": feats[j]})["matches"][0].cpu().numpy().astype(np.uint32)
            if len(m) >= MIN_RAW_MATCHES:
                matches[(i, j)] = m.reshape(-1, 2)
    del feats
    db_path = work / "database.db"
    _write_db(db_path, scan, img_dir, 1600, names, kps, matches, work, 1.0)
    return db_path, img_dir


# arrays
def _load(rec: p.Reconstruction) -> dict:
    """bautil.load: image order = image id order (= frames.json order, the import order)."""
    imgs = sorted(rec.images.values(), key=lambda im: im.image_id)
    pids = np.array(sorted(rec.points3D), np.int64)
    pidx = {int(q): i for i, q in enumerate(pids)}
    oi, op, xy = [], [], []
    for i, im in enumerate(imgs):
        for pt in im.points2D:
            if pt.has_point3D():
                oi.append(i)
                op.append(pidx[pt.point3D_id])
                xy.append(pt.xy)
    cam0 = rec.cameras[imgs[0].camera_id]
    return dict(
        ids=[im.image_id for im in imgs],
        names=[im.name for im in imgs],
        R=np.array([im.cam_from_world().rotation.matrix() for im in imgs]),
        t=np.array([im.cam_from_world().translation for im in imgs]),
        X=np.array([rec.points3D[int(q)].xyz for q in pids]).reshape(-1, 3),
        oi=np.array(oi, np.int64),
        op=np.array(op, np.int64),
        xy=np.array(xy).reshape(-1, 2),
        width=cam0.width,
        height=cam0.height,
    )


def _intrinsics(scan: Scan, names: list[str], width: int):
    s = width / PHOTO_W
    by = {f.id + ".jpg": f for f in scan.frames}
    return (
        np.array([by[n].fx * s for n in names]),
        np.array([by[n].cx * s for n in names]),
        np.array([by[n].cy * s for n in names]),
    )


def _store(rec: p.Reconstruction, d: dict, pr: Problem, f, cx, cy, out_dir: Path | None = None) -> None:
    st = pr.numpy_state()
    for i, iid in enumerate(d["ids"]):
        im = rec.images[iid]
        rec.cameras[im.camera_id] = p.Camera(
            model="RADIAL",
            width=d["width"],
            height=d["height"],
            params=[f[i], cx[i], cy[i], st["k"][0], st["k"][1]],
            camera_id=im.camera_id,
        )
        rec.frame(im.frame_id).set_cam_from_world(iid, p.Rigid3d(p.Rotation3d(st["R"][i]), st["t"][i]))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rec.write(out_dir)


def _umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / (a**2).sum(1).mean()
    return float(s), R, mu_d - s * R @ mu_s


def trimmed_umeyama(src, dst, keep_pct=90.0):
    keep = np.ones(len(src), bool)
    for _ in range(5):
        s, R, t = _umeyama(src[keep], dst[keep])
        res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        keep = res <= np.percentile(res, keep_pct)
    return s, R, t


def _centres(R, t):
    return -np.einsum("nji,nj->ni", R, t)


# stage 1
def _tri_options(reproj_1600: float, res_scale: float) -> p.IncrementalPipelineOptions:
    o = p.IncrementalPipelineOptions()
    o.num_threads = usable_cpus()
    o.ba_refine_focal_length = False
    o.ba_refine_principal_point = False
    o.ba_refine_extra_params = False
    o.triangulation.random_seed = SEED
    o.triangulation.complete_max_reproj_error = reproj_1600 * res_scale
    o.triangulation.merge_max_reproj_error = reproj_1600 * res_scale
    o.mapper.filter_max_reproj_error = reproj_1600 * res_scale
    return o


def stage1(scan: Scan, db_path: Path, image_dir: Path, width: int, work: Path, device, tag: str) -> dict:
    """ARKit-seeded triangulation, shared-lens discovery, then re-triangulate + bundle-adjust rounds."""
    rs = width / 1600.0
    by = {f.id + ".jpg": f for f in scan.frames}
    db = p.Database.open(db_path)
    rec = p.Reconstruction()
    for cam in db.read_all_cameras():
        rec.add_camera_with_trivial_rig(cam)
    for im in db.read_all_images():
        w2c = np.linalg.inv(by[im.name].c2w_cv)
        rec.add_image_with_trivial_frame(im, p.Rigid3d(p.Rotation3d(w2c[:3, :3]), w2c[:3, 3]))
    db.close()

    def triangulate(r, reproj):
        with TemporaryDirectory(dir=work, prefix=f"tri-{tag}-") as tri:
            return p.triangulate_points(
                r, db_path, image_dir, tri, clear_points=True, options=_tri_options(reproj, rs)
            )

    rec = triangulate(rec, 6.0)
    d = _load(rec)
    f, cx, cy = _intrinsics(scan, d["names"], width)
    C_ark = np.array([by[n].c2w_cv[:3, 3] for n in d["names"]])
    pr = Problem(
        d["R"],
        d["t"],
        f,
        cx,
        cy,
        d["X"],
        d["oi"],
        d["op"],
        d["xy"],
        device=device,
        px_scale=rs,
        k0=(0.0, 0.0),
        loss_scale=LOSS_SCALE,
        pose_prior_C=C_ark,
        pose_prior_sigma=STAGE1_PRIOR_SIGMA,
    )
    out = pr.lm(max_iter=20, ftol=1e-4)
    k = pr.numpy_state()["k"]
    log(
        "solve_stage1_lens",
        tag=tag,
        k1=float(k[0]),
        k2=float(k[1]),
        points=pr.m,
        observations=pr.N,
        mean1600=out.mean_px1600,
        seconds=round(out.seconds, 1),
    )
    _store(rec, d, pr, f, cx, cy)
    db = p.Database.open(db_path)
    for cam in db.read_all_cameras():
        cam.params = [cam.params[0], cam.params[1], cam.params[2], float(k[0]), float(k[1])]
        db.update_camera(cam)
    db.close()

    prev_C = _centres(pr.numpy_state()["R"], pr.numpy_state()["t"])
    for rnd in range(1, 4):
        rec = triangulate(rec, 4.0)
        d = _load(rec)
        pr = Problem(
            d["R"],
            d["t"],
            f,
            cx,
            cy,
            d["X"],
            d["oi"],
            d["op"],
            d["xy"],
            device=device,
            px_scale=rs,
            k0=k,
            fixed_lens=True,
            loss_scale=1.0,
            pose_prior_C=C_ark,
            pose_prior_sigma=STAGE1_PRIOR_SIGMA,
        )
        out = pr.lm(max_iter=100, ftol=1e-6)
        _store(rec, d, pr, f, cx, cy)
        st = pr.numpy_state()
        cur_C = _centres(st["R"], st["t"])
        move_mm = float(np.median(np.linalg.norm(cur_C - prev_C, axis=1)) * 1000)
        prev_C = cur_C
        log(
            "solve_stage1_round",
            tag=tag,
            round=rnd,
            status=out.status,
            iterations=out.iterations,
            points=pr.m,
            observations=pr.N,
            mean1600=out.mean_px1600,
            median1600=out.median_px1600,
            move_med_mm=move_mm,
            seconds=round(out.seconds, 1),
        )
        if out.status == "STALLED":
            raise ValueError(f"stage 1 ({tag}) bundle adjustment stalled in round {rnd}")
        if rnd >= 2 and move_mm < 0.5:
            break
    # prune observations > 3.5 px at 1600 or behind the camera; drop points left with < 2 observations
    res = pr.residuals(jac=False)
    err = np.linalg.norm(res["r_uv_raw"].cpu().numpy(), axis=1)
    keep = (err <= PRUNE_PX * rs) & (res["pz"].cpu().numpy() > 0.05)
    st = pr.numpy_state()
    d.update(R=st["R"], t=st["t"], X=st["X"], k=st["k"])
    return _subset(d, keep) | {"rec": rec, "f": f, "cx": cx, "cy": cy}


def _subset(d: dict, keep_obs: np.ndarray) -> dict:
    cnt = np.bincount(d["op"][keep_obs], minlength=len(d["X"]))
    keep_pt = cnt >= 2
    keep_obs = keep_obs & keep_pt[d["op"]]
    remap = np.full(len(d["X"]), -1, np.int64)
    remap[keep_pt] = np.arange(int(keep_pt.sum()))
    out = dict(d)
    out.update(X=d["X"][keep_pt], oi=d["oi"][keep_obs], op=remap[d["op"][keep_obs]], xy=d["xy"][keep_obs])
    return out


# hybrid
def _lidar_at_obs(scan: Scan, names, oi, xy, W, H) -> np.ndarray:
    """bautil.lidar_at_obs: LiDAR metres at each observation's pixel (floor of the COLMAP keypoint), nan if invalid."""
    by = {f.id + ".jpg": f for f in scan.frames}
    D = np.full(len(oi), np.nan)
    order = np.argsort(oi, kind="stable")
    bounds = np.searchsorted(oi[order], np.arange(len(names) + 1))
    for i, n in enumerate(names):
        sel = order[bounds[i] : bounds[i + 1]]
        if not len(sel):
            continue
        depth, conf = read_depth(by[n].depth)
        u = np.clip(np.floor(xy[sel, 0]).astype(int), 0, W - 1)
        v = np.clip(np.floor(xy[sel, 1]).astype(int), 0, H - 1)
        D[sel] = depth_at_pixels(depth, conf, W, H, u, v)
    return D


def hybrid(scan: Scan, s: dict, a: dict, device) -> tuple[Problem, dict, np.ndarray]:
    if s["width"] != PHOTO_W or a["width"] != 1600 or sorted(s["names"]) != sorted(a["names"]):
        raise ValueError("The two feature sets do not cover the same scan")
    rs = PHOTO_W / 1600.0
    by = {f.id + ".jpg": f for f in scan.frames}
    s_idx = {n: i for i, n in enumerate(s["names"])}
    a_to_s = np.array([s_idx[n] for n in a["names"]], np.int64)  # ALIKED photo index -> SIFT photo index
    a = dict(a, oi=a_to_s[a["oi"]])
    k1, k2 = s["k"]
    C_ref = _centres(s["R"], s["t"])
    C_a = np.empty_like(C_ref)
    C_a[a_to_s] = _centres(a["R"], a["t"])
    sc, Rs, ts = trimmed_umeyama(C_a, C_ref)
    X_a = sc * (a["X"] @ Rs.T) + ts
    xy_a = a["xy"] * (PHOTO_W / 1600.0)
    pa = np.einsum("nij,nj->ni", s["R"][a["oi"]], X_a[a["op"]]) + s["t"][a["oi"]]
    ok_z = pa[:, 2] > 0.05
    zz = np.where(ok_z, pa[:, 2], 1.0)
    xn, yn = np.where(ok_z, pa[:, 0] / zz, 0), np.where(ok_z, pa[:, 1] / zz, 0)
    r2 = xn * xn + yn * yn
    dd = 1 + k1 * r2 + k2 * r2 * r2
    u = s["f"][a["oi"]] * xn * dd + s["cx"][a["oi"]]
    v = s["f"][a["oi"]] * yn * dd + s["cy"][a["oi"]]
    keep_a = ok_z & (np.hypot(u - xy_a[:, 0], v - xy_a[:, 1]) / rs < 12.0)
    a2 = _subset(dict(a, xy=xy_a, X=X_a), keep_a)
    m_s = len(s["X"])
    X = np.concatenate([s["X"], a2["X"]])
    oi = np.concatenate([s["oi"], a2["oi"]])
    op = np.concatenate([s["op"], a2["op"] + m_s])
    xy = np.concatenate([s["xy"], a2["xy"]])
    sig = np.concatenate([np.ones(len(s["oi"])), np.full(len(a2["oi"]), ALIKED_SIGMA)])
    is_sift = np.concatenate([np.ones(len(s["oi"]), bool), np.zeros(len(a2["oi"]), bool)])
    D = _lidar_at_obs(scan, s["names"], oi, xy, PHOTO_W, PHOTO_H)
    C_ark = np.array([by[n].c2w_cv[:3, 3] for n in s["names"]])
    sa, Ra, ta = trimmed_umeyama(C_ark, C_ref)
    log(
        "solve_hybrid_start",
        sift_points=m_s,
        aliked_points=len(a2["X"]),
        sift_obs=int(len(s["oi"])),
        aliked_obs=int(len(a2["oi"])),
        lidar_valid=int(np.isfinite(D).sum()),
    )
    pr = Problem(
        s["R"],
        s["t"],
        s["f"],
        s["cx"],
        s["cy"],
        X,
        oi,
        op,
        xy,
        device=device,
        px_scale=rs,
        k0=(k1, k2),
        obs_sigma=sig,
        depth=D,
        depth_sigma_m=DEPTH_SIGMA_M,
        s0=0.994,
        loss_scale=LOSS_SCALE,
        pose_prior_C=sa * (C_ark @ Ra.T) + ta,
        pose_prior_sigma=POSE_PRIOR_SIGMA,
    )
    out1 = pr.lm(max_iter=100, ftol=1e-6)
    log("solve_hybrid_pass1", **out1.as_dict())
    if out1.status == "STALLED":
        raise ValueError("hybrid bundle adjustment pass 1 stalled")
    r1 = pr.residuals(jac=False)
    e_norm = np.linalg.norm(r1["r_uv"].cpu().numpy(), axis=1)
    keep = (e_norm <= PRUNE_PX) & (r1["pz"].cpu().numpy() > 0.05)
    st = pr.numpy_state()
    d2 = _subset(dict(X=st["X"], oi=oi, op=op, xy=xy), keep)
    cnt = np.bincount(op[keep], minlength=len(X)) >= 2
    keep &= cnt[op]
    C_s2 = _centres(st["R"], st["t"])
    sa, Ra, ta = trimmed_umeyama(C_ark, C_s2)
    pr2 = Problem(
        st["R"],
        st["t"],
        s["f"],
        s["cx"],
        s["cy"],
        d2["X"],
        d2["oi"],
        d2["op"],
        d2["xy"],
        device=device,
        px_scale=rs,
        k0=st["k"],
        obs_sigma=sig[keep],
        depth=D[keep],
        depth_sigma_m=DEPTH_SIGMA_M,
        s0=st["s"],
        loss_scale=LOSS_SCALE,
        pose_prior_C=sa * (C_ark @ Ra.T) + ta,
        pose_prior_sigma=POSE_PRIOR_SIGMA,
    )
    out2 = pr2.lm(max_iter=40, ftol=1e-6)
    log("solve_hybrid_pass2", **out2.as_dict(), pruned_obs=int((~keep).sum()))
    if out2.status == "STALLED":
        raise ValueError("hybrid bundle adjustment pass 2 stalled")
    e = pr2.err1600(pr2.residuals(jac=False))
    stats = dict(
        pass1=out1.as_dict(),
        pass2=out2.as_dict(),
        sift_median_px1600=float(np.median(e[is_sift[keep]])),
        aliked_median_px1600=float(np.median(e[~is_sift[keep]])),
        mean_px1600=float(e.mean()),
        median_px1600=float(np.median(e)),
        points=pr2.m,
        observations=pr2.N,
    )
    return pr2, stats, d2["oi"]


def write_model(template: p.Reconstruction, s: dict, pr: Problem, out_dir: Path) -> None:
    """solve_hybrid_v2.write_merged_rec: solved cameras + poses + every active track."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = p.Reconstruction(template)
    rec.delete_all_points2D_and_points3D()
    st = pr.numpy_state()
    for i, iid in enumerate(s["ids"]):
        im = rec.images[iid]
        rec.cameras[im.camera_id] = p.Camera(
            model="RADIAL",
            width=PHOTO_W,
            height=PHOTO_H,
            params=[s["f"][i], s["cx"][i], s["cy"][i], st["k"][0], st["k"][1]],
            camera_id=im.camera_id,
        )
        rec.frame(im.frame_id).set_cam_from_world(iid, p.Rigid3d(p.Rotation3d(st["R"][i]), st["t"][i]))
    oi, op, xy = pr.oi.cpu().numpy(), pr.op.cpu().numpy(), pr.xy.cpu().numpy()
    per_img = [[] for _ in range(pr.n)]
    kp_idx = np.empty(len(oi), np.int64)
    for k in range(len(oi)):
        kp_idx[k] = len(per_img[oi[k]])
        per_img[oi[k]].append(p.Point2D(xy[k]))
    for i, iid in enumerate(s["ids"]):
        rec.images[iid].points2D = p.Point2DList(per_img[i])
    order = np.argsort(op, kind="stable")
    ops = op[order]
    starts = np.flatnonzero(np.r_[True, ops[1:] != ops[:-1]])
    ends = np.r_[starts[1:], len(ops)]
    for a0, b0 in zip(starts, ends, strict=True):
        if b0 - a0 < 2:
            continue
        tr = p.Track()
        for k in order[a0:b0]:
            tr.add_element(s["ids"][oi[k]], int(kp_idx[k]))
        rec.add_point3D(st["X"][op[order[a0]]], tr, np.array([128, 128, 128], np.uint8))
    rec.write(out_dir)


# entry
def run(scan: Scan, work: Path, device) -> SolveResult:
    sec = {}
    t = time.time()
    pairs = make_pairs(scan)
    sec["pairs"] = time.time() - t
    log("solve_pairs", pairs=len(pairs), seconds=round(sec["pairs"], 2))

    t = time.time()
    db_s = sift_database(scan, work / "sift", pairs, device)
    sec["sift"] = time.time() - t
    log("solve_sift", seconds=round(sec["sift"], 1))

    # The SIFT solve (mostly COLMAP on the CPU) and the whole ALIKED branch (mostly GPU) do not read each other's
    # results, so they run side by side; the hybrid below needs both.
    def sift_branch():
        t = time.time()
        s = stage1(scan, db_s, scan.frames[0].image.parent, PHOTO_W, work, device, "sift")
        sec["stage1_sift"] = time.time() - t
        return s

    def aliked_branch():
        t = time.time()
        db_a, img1600 = aliked_database(scan, work / "aliked", pairs, device)
        sec["aliked"] = time.time() - t
        log("solve_aliked", seconds=round(sec["aliked"], 1))
        t = time.time()
        a = stage1(scan, db_a, img1600, 1600, work, device, "aliked")
        sec["stage1_aliked"] = time.time() - t
        return a

    t = time.time()
    with ThreadPoolExecutor(2) as ex:
        fs, fa = ex.submit(sift_branch), ex.submit(aliked_branch)
        s, a = fs.result(), fa.result()
    sec["branches"] = time.time() - t
    log(
        "solve_branches",
        seconds=round(sec["branches"], 1),
        stage1_sift=round(sec["stage1_sift"], 1),
        aliked=round(sec["aliked"], 1),
        stage1_aliked=round(sec["stage1_aliked"], 1),
    )

    t = time.time()
    pr, hstats, oi_final = hybrid(scan, s, a, device)
    sec["hybrid"] = time.time() - t
    model = work / "solve-final"
    write_model(s["rec"], s, pr, model)

    obs = np.bincount(oi_final, minlength=len(scan.frames))
    by_name = {n: int(c) for n, c in zip(s["names"], obs, strict=True)}
    weak = [n for n, c in by_name.items() if c < MIN_OBS_PER_PHOTO]
    st = pr.numpy_state()
    C = _centres(st["R"], st["t"])
    by = {f.id + ".jpg": f for f in scan.frames}
    C_ark = np.array([by[n].c2w_cv[:3, 3] for n in s["names"]])
    sa, Ra, ta = trimmed_umeyama(C_ark, C)
    drift = np.linalg.norm(sa * C_ark @ Ra.T + ta - C, axis=1) / sa
    stats = dict(
        photos=len(scan.frames),
        registered=len(scan.frames) - len(weak),
        unregistered=[Path(n).stem for n in weak],
        pairs=len(pairs),
        observations_per_photo_median=float(np.median(obs)),
        observations_per_photo_p5=float(np.percentile(obs, 5)),
        arkit_drift_median_m=float(np.median(drift)),
        arkit_drift_p90_m=float(np.percentile(drift, 90)),
        lens_k1=float(st["k"][0]),
        lens_k2=float(st["k"][1]),
        room_scale=float(st["s"]),
        **hstats,
    )
    (work / "solve-stats.json").write_text(json.dumps(stats, indent=1))
    if len(weak) > MAX_UNREGISTERED_SHARE * len(scan.frames):
        raise ValueError(
            f"{len(weak)} of {len(scan.frames)} photos have fewer than "
            f"{MIN_OBS_PER_PHOTO} solve observations"
        )
    if stats["arkit_drift_median_m"] > MAX_DRIFT_MEDIAN_M:
        raise ValueError(f"solved cameras sit {stats['arkit_drift_median_m']:.3f} m (median) from ARKit")
    return SolveResult(model, stats, sec)
