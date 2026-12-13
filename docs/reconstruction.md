# From photographs to a scene

Start with an ordered walk, an undistorted COLMAP reconstruction or a [calibrated RGB-D capture](capture.md). All three paths produce the same bundle. The training command only needs that directory.

| Stage | Runs on | Output |
| --- | --- | --- |
| `reconstruct` | CPU, pycolmap | Registered, undistorted photos and a binary sparse model |
| `prepare` or `phone` | CPU, optionally CUDA for phone refinement | `scene.json`, `images/`, `seeds.npz`, optional `depth/` |
| `train` | NVIDIA GPU | `scene.spz`, `run.json`, `held-out/`, optional `master.npz` |
| `render` or `evaluate` | NVIDIA GPU | Camera path or held-out renders and measurements |
| `ply` | CPU | Coloured points from a bundle, or Gaussians from a v3 SPZ |
| Viewer | WebGL 2 | Interactive scene with a local camera selector |

## Environment

Run commands from the repository root. Start a Python 3.11 or 3.12 environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[sfm]'
```

The base install, `python -m pip install -e .`, suffices for preparing a precomputed sparse model, preparing a tracked phone capture, making masks and exporting PLY. The optional `sfm` extra adds pycolmap. Keep input photos, original filenames, intermediate models and personal scans under `datasets/` or `outputs/`. Both are ignored. Use a fresh destination for each experiment.

## Choose an input

### Ordered photos

Use a single lens and one orientation throughout. Move sideways as well as forward. Walk through doorways with the camera running, then turn to see the same objects from the next room. Avoid changing zoom. Use filenames that sort in capture order.

```sh
room-to-room reconstruct datasets/walk outputs/registered --jobs 4 --overlap 12
room-to-room prepare outputs/registered outputs/bundle --width 1600
```

[Reconstruction](../room_to_room/reconstruct.py) rotates JPEG or PNG pixels into display orientation, strips metadata, estimates a shared `SIMPLE_RADIAL` camera, matches adjacent frames and exports the connected reconstruction after undistortion. `--focal-factor` is the starting focal length in pixels divided by the longer image dimension. It defaults to 1.2. The [bundled sample](../experiments/berlin/sample) needs about 0.44 for its wide field of view. If the photos are smaller than 1,600 pixels across, omit `--width` or lower it.

Check `registration.json`. The command stops when photographs fail to register. Inspect the failed region and try a better focal estimate, more overlap or a new capture. Use `--allow-partial` only when a connected subset is useful. The report holds the map back to original filenames. Keep that local.

### Existing COLMAP model

```text
datasets/room/
  images/
  sparse/0/
    cameras.bin
    images.bin
    points3D.bin
```

Use undistorted `PINHOLE` or `SIMPLE_PINHOLE` cameras, with photo names relative to the image directory. Choose `--images images_2` or similar to read an existing same-aspect downscale. Intrinsics are scaled from the calibrated resolution. The loader rejects cropping disguised as a resize.

```sh
room-to-room prepare datasets/room outputs/bundle --width 1600 --every 16
room-to-room ply outputs/bundle outputs/seeds.ply
```

[Preparation](../room_to_room/prepare.py) sorts by filename and takes the first frame and every sixteenth thereafter for evaluation. It removes every landmark whose track touches an excluded photo. The published camera calibration can still contain information from those photographs. Use a [pass split](completion.md#measure-an-entire-missing-pass) for a more demanding test.

The [world transform](../room_to_room/colmap.py) centres the camera positions on their coordinate-wise median, puts average camera up along +Y and aligns the dominant horizontal direction with X. There is no absolute scale in a generic monocular reconstruction. If an independently measured 2 m length spans 5 reconstruction units, pass `--units-per-metre 2.5`. The Berlin example leaves the published scale unchanged.

### Phone photos and depth

Follow [the phone guide](capture.md#bring-a-recorded-rgb-d-capture). The loader converts camera axes and preserves the tracked world. Refinement is optional. Its shared lens fit and pose solve use training images only.

## Fit Gaussians

Use Linux with a compatible NVIDIA driver, CUDA development toolkit including `nvcc`, C++ compiler and a CUDA build of PyTorch. The Berlin runs used Python 3.11, PyTorch 2.9.1 with CUDA 12.8 and gsplat 1.5.3 on an RTX 4090. See the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for a different CUDA version.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[gpu]'
python -c 'import torch, gsplat; print(torch.__version__, torch.version.cuda, gsplat.__version__); assert torch.cuda.is_available()'
nvcc --version
MAX_JOBS=4 room-to-room train outputs/bundle outputs/run --steps 48000 --cap 2000000
```

The first invocation can compile gsplat kernels. Keep enough host RAM for the decoded RGB frames. A 1,416-view bundle at 1,600 × 912 uses roughly 6.2 GB for RGB alone. An aligned depth cache uses an additional two bytes per pixel. `--pin` pins the whole cache in host memory. Use it only with enough headroom.

The [trainer](../room_to_room/train.py) starts at sparse points or back-projected depth samples. Scales come from the three nearest neighbours. The colour starts as the constant spherical harmonic. Training progressively activates higher bands, up to degree 1 by default. Each step samples one view and optimizes a weighted L1 and SSIM loss with a small opacity penalty. [gsplat’s MCMC strategy](https://docs.gsplat.studio/main/apis/strategy.html) relocates low-opacity Gaussians and grows the population up to the cap.

- `--selection file.json` restricts the real RGB samples. Provide an object such as `{"ids":["12","19","35"]}` using unique training IDs from `scene.json`. It leaves the seed cloud and evaluation cameras unchanged.
- `--report-every 8000` writes a small diagnostic subset during optimization. The final evaluation reopens the packed model and scores **every** held-out camera.
- `--save-master` keeps an unquantized parameter archive for inspection. It does not contain optimizer state.
- With registered depth, a [geometry term](../room_to_room/losses.py) penalizes log depth error and extra foreground opacity. `--surface-lock` adds an experimental constraint for metric RGB-D captures. [Local PCA](../room_to_room/surfaces.py) requires at least 16 samples from three cameras in an 8 cm cell, checks thickness and spatial spread, then keeps supported centres within 3 mm of the fitted plane. Use it cautiously around thin objects and inaccurate poses.
- `--teachers path` adds explicitly masked views from a [completion experiment](completion.md). The default uses no synthetic images.

## View and export

Open **About → Open your own reconstruction** in the [viewer](../README.md#run-the-viewer). Choose `outputs/run/scene.spz` and `outputs/bundle/scene.json`. The camera slider follows the bundle. The scene and manifest must belong together. The browser uses a centred perspective camera and a movement estimate derived from the splats. For calibrated image comparisons, use the CUDA renderer below.

```sh
room-to-room ply outputs/run/scene.spz outputs/gaussians.ply
room-to-room evaluate outputs/bundle outputs/run/scene.spz outputs/rescore
```

If training used a selection, pass the same `--selection` when scoring so the nearest-camera diagnostics use the same poses. [SPZ export](../room_to_room/spz.py) writes a classic gzip-compressed v3 stream sorted in Morton order. It drops negligible-opacity and very distant outliers. Positions use signed 24-bit values with 12 fractional bits. The [PLY exporter](../room_to_room/ply.py) writes standard Gaussian properties including log scales, opacity logits, WXYZ quaternions and channel-major higher harmonics. Converting SPZ back to PLY does not recover quantization losses.

## Render a path

Create `outputs/path.json` with camera coordinates in your own levelled scene.

```json
[
  { "id": "window", "eye": [0, 0, 0], "focus": [0, -0.15, -2],
    "fov": 60, "travel": [0.35, 0, 0.1] }
]
```

```sh
room-to-room render outputs/run/scene.spz outputs/path.json outputs/frames --frames 180
```

`eye` and `focus` are world positions. `fov` is vertical in degrees. `travel` is a displacement in the starting camera’s right, down and forward axes. The eye eases out and back while the camera tracks the fixed focus point. One frame gives the start pose. The [Berlin paths](../experiments/berlin/route.json) are specific to that scene.
