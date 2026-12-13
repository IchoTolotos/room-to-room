"""Estimate a pinhole reconstruction from an ordered single-lens walk on CPU."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .colmap import read_views


def inputs(photos: Path, folder: Path):
    originals = sorted(p for p in photos.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(originals) < 4:
        raise ValueError("Supply at least four overlapping JPEG or PNG photographs")
    folder.mkdir()
    size = None
    ids = {}
    for i, path in enumerate(originals):
        name = f"{i:06d}.png"
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            if size is not None and image.size != size:
                raise ValueError("Use one camera, orientation and image size throughout the capture")
            size = image.size
            image.info.clear()
            image.save(folder / name, compress_level=1)
        ids[name] = path.name
    return ids


def solve(images, database, work, jobs, overlap, focal_factor):
    import pycolmap as pc

    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.default_focal_length_factor = focal_factor
    extractor = pc.FeatureExtractionOptions()
    extractor.num_threads = jobs
    extractor.max_image_size = 2048
    pc.extract_features(
        database,
        images,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extractor,
        device=pc.Device.cpu,
    )
    pairing = pc.SequentialPairingOptions()
    pairing.overlap = overlap
    pairing.quadratic_overlap = False
    pairing.num_threads = jobs
    matcher = pc.FeatureMatchingOptions()
    matcher.num_threads = jobs
    pc.match_sequential(database, matching_options=matcher, pairing_options=pairing, device=pc.Device.cpu)
    options = pc.IncrementalPipelineOptions()
    options.num_threads = jobs
    options.ba_use_gpu = False
    options.random_seed = 42
    options.multiple_models = False
    options.min_model_size = 4
    (work / "solves").mkdir()
    result = pc.incremental_mapping(database, images, work / "solves", options)
    if not result:
        raise ValueError("No connected model. Check overlap, motion blur, focal length and parallax.")
    return max(result.values(), key=lambda model: model.num_reg_images())


def reconstruct(photos: Path, out: Path, jobs: int, overlap: int, focal_factor: float, allow_partial: bool):
    import pycolmap as pc

    if not 1 <= jobs <= 32 or overlap < 2 or not (math.isfinite(focal_factor) and focal_factor > 0):
        raise ValueError("Use 1–32 threads, overlap >= 2 and a positive focal factor")
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as folder:
        work = Path(folder)
        images = work / "images"
        ids = inputs(photos, images)
        result = solve(images, work / "features.db", work, jobs, overlap, focal_factor)
        registered = {result.images[i].name for i in result.reg_image_ids()}
        missing = sorted(ids[k] for k in ids.keys() - registered)
        report = dict(
            registered=len(registered),
            total=len(ids),
            unregistered=missing,
            source={key: ids[key] for key in sorted(registered)},
        )
        (out / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
        if missing and not allow_partial:
            raise ValueError(
                f"{len(missing)} photos were not registered. Inspect {out / 'registration.json'}. "
                "To export only the connected reconstruction, rerun with --allow-partial and a new output."
            )
        if len(registered) < 4:
            raise ValueError("Fewer than four photos registered")
        model = work / "model"
        model.mkdir()
        result.write_binary(model)
        dense = work / "undistorted"
        pc.undistort_images(dense, model, images, num_threads=jobs)
        # Keep the calibrated inputs. Dense-stereo scripts and temporary databases stay local.
        (out / "sparse").mkdir()
        (dense / "sparse").rename(out / "sparse" / "0")
        (dense / "images").rename(out / "images")
    calibrated = read_views(out / "sparse" / "0")
    if {v.name for v in calibrated} != registered:
        raise ValueError("Undistortion changed the registered image set")
    print(f"Registered {len(registered)}/{len(ids)} cameras with {result.num_points3D()} points.")


def add_parser(commands):
    p = commands.add_parser(
        "reconstruct", help="Run sequential CPU structure from motion on ordered photographs"
    )
    p.add_argument("photos", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", default=4, type=int)
    p.add_argument("--overlap", default=12, type=int, help="Number of adjacent photos to match")
    p.add_argument(
        "--focal-factor", type=float, default=1.2, help="Initial focal length divided by longer image edge"
    )
    p.add_argument(
        "--allow-partial", action="store_true", help="Export the connected model if some photos fail"
    )
    p.set_defaults(handler=reconstruct)
