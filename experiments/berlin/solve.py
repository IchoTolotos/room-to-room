"""Independently resection each room from 2D track correspondences and known intrinsics.

This module deliberately has no access to the reference camera poses or 3D coordinates.
All IDs originate in the public dataset. Calibration and track associations are reused.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as pc
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation


def select_pairs(features):
    """Match up to 24 adjacent images in the covisibility graph per camera."""
    ids = list(features)
    rows, tracks = [], []
    for i, key in enumerate(ids):
        tracks.extend(features[key][1])
        rows.extend([i] * len(features[key][1]))
    _, cols = np.unique(tracks, return_inverse=True)
    incidence = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)))
    common = (incidence @ incidence.T).toarray()
    np.fill_diagonal(common, 0)
    top = np.argsort(-common, axis=1, kind="stable")[:, :24]
    for i, j in combinations(range(len(ids)), 2):
        if common[i, j] >= 24 and (i in top[j] or j in top[i]):
            yield ids[i], ids[j]


def build_database(path, k, features):
    db = pc.Database.open(path)
    cam = pc.Camera(
        camera_id=1,
        model="PINHOLE",
        width=k["width"],
        height=k["height"],
        params=[k["fx"], k["fy"], k["cx"], k["cy"]],
        has_prior_focal_length=True,
    )
    cam.rescale(k["width"] // 4, k["height"] // 4)
    with pc.DatabaseTransaction(db):
        db.write_camera(cam, use_camera_id=True)
        rig = pc.Rig()
        rig.add_ref_sensor(cam.sensor_id)
        rig.rig_id = db.write_rig(rig)
        for key, (xy, _) in features.items():
            im = pc.Image(name=key + ".png", camera_id=1, image_id=int(key))
            db.write_image(im, use_image_id=True)
            frame = pc.Frame(rig_id=rig.rig_id)
            frame.add_data_id(im.data_id)
            db.write_frame(frame)
            db.write_keypoints(im.image_id, xy.astype(np.float32))

        options = pc.TwoViewGeometryOptions()
        options.compute_relative_pose = True
        options.ransac.max_error = 1.0
        options.ransac.random_seed = 42
        for a, b in select_pairs(features):
            xy1, tracks1 = features[a]
            xy2, tracks2 = features[b]
            _, left, right = np.intersect1d(tracks1, tracks2, return_indices=True)
            matches = np.stack([left, right], axis=-1).astype(np.uint32)
            geometry = pc.estimate_calibrated_two_view_geometry(cam, xy1, cam, xy2, matches, options)
            if len(geometry.inlier_matches) >= 20 and geometry.cam2_from_cam1 is not None:
                db.write_matches(int(a), int(b), matches)
                db.write_two_view_geometry(int(a), int(b), geometry)
    pairs = db.num_verified_image_pairs()
    db.close()
    return pairs


def solve(root: Path, shot_ids: list[str], work: Path, method: str):
    intrinsics = json.loads((root / "cameras.json").read_text())
    k = intrinsics[shot_ids[0]]
    features = {}
    for key in shot_ids:
        if not key.isdecimal() or intrinsics[key] != k:
            raise ValueError("Berlin expects integer photo IDs and one shared calibration")
        with np.load(root / (key + ".npz"), allow_pickle=False) as data:
            # COLMAP can associate more than one observation per image with a landmark.
            # Do not let an ambiguous match enter the pairwise geometry estimator.
            xy, ids = data["xy"], data["track"]
            _, first, counts = np.unique(ids, return_index=True, return_counts=True)
            take = np.sort(first[counts == 1])
            features[key] = (xy[take] / 4, ids[take])
    pc.logging.minloglevel = pc.logging.Level.WARNING
    pc.set_random_seed(42)
    with TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp)
        database = path / "camera.db"
        n = build_database(database, k, features)
        if method == "incremental":
            options = pc.IncrementalPipelineOptions()
            options.num_threads = 2
            options.random_seed = 42
            options.multiple_models = False
            options.ba_refine_focal_length = False
            options.ba_refine_principal_point = False
            options.ba_refine_extra_params = False
            options.ba_global_frames_ratio = 1.3
            options.ba_global_points_ratio = 1.3
            options.ba_global_max_num_iterations = 35
            options.ba_global_max_refinements = 2
            options.ba_local_max_num_iterations = 20
            options.ba_local_max_refinements = 1
            options.ba_use_gpu = False
            options.extract_colors = False
            models = pc.incremental_mapping(database, root / "colors", path, options)
        elif method == "global":
            options = pc.GlobalPipelineOptions()
            options.num_threads = 2
            options.random_seed = 42
            options.multiple_models = False
            options.mapper.global_positioning.use_gpu = False
            options.mapper.bundle_adjustment.ceres.use_gpu = False
            options.mapper.bundle_adjustment.ceres.solver_options.num_threads = 2
            options.mapper.bundle_adjustment.refine_focal_length = False
            options.mapper.bundle_adjustment.refine_extra_params = False
            options.mapper.bundle_adjustment.refine_principal_point = False
            options.mapper.bundle_adjustment.print_summary = False
            models = pc.global_mapping(database, root / "colors", path, options)
        else:
            raise ValueError(f"Unknown mapper {method}")
        if not models:
            raise ValueError("No reconstruction from the room's verified image pairs")
        model = max(models.values(), key=lambda r: r.num_reg_images())
        cameras = {}
        for iid in sorted(model.reg_image_ids()):
            pose = model.images[iid].cam_from_world().inverse()
            cameras[str(iid)] = dict(
                intrinsics=k,
                extrinsics=dict(
                    position=pose.translation.tolist(),
                    quaternion=Rotation.from_matrix(pose.rotation.matrix()).as_quat().tolist(),
                    coordinateSystem="rdf",
                ),
            )
        return dict(pairs=n, points=model.num_points3D(), cameras=cameras)


def one(spec):
    root, folder, name, shots, method = spec
    solution = solve(root, shots, folder, method)
    (folder / f"{name}.json").write_text(json.dumps(solution, allow_nan=False))
    print(
        f"{name} registered {len(solution['cameras'])}/{len(shots)} cameras "
        f"from {solution['pairs']} pairs and {solution['points']} points",
        flush=True,
    )


def solve_plans(work: Path, jobs: int, method: str = "incremental"):
    root = work / "inputs"
    plans = json.loads((root / "runs.json").read_text())
    folder = work / method
    folder.mkdir(exist_ok=False)
    tasks = [(root, folder, name, shots, method) for name, shots in plans.items()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, tasks))
