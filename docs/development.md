# Working on Room to Room

The viewer is a static Vite project. The training tools are a separate Python package. They communicate through ordinary files. Only the Berlin alignment experiment invokes both runtimes.

## Check the viewer and capture code

Run commands from the repository root with Node.js 24 and npm.

```sh
npm ci
npm run lint
npm test
npm run replay
npm run gaps
npm run credits -- --check
```

- `lint` checks types and formatting. `test` exercises the numerical code, capture decisions, local scene parsing, movement and rendering controls.
- [Replay](../scripts/replay.ts) recomputes the camera joins from frozen solves. [Gaps](../experiments/desk/demo.ts) runs a synthetic depth sequence and compares the resulting diagram to the one in the guide.
- [Credits](../scripts/credits.mjs) compares the packaged notices to the installed dependencies and the project’s licenses. Run `npm run credits` after changing those inputs and review the diff.

### Viewer builds

After `npm ci`, choose a build from the table. Both static builds write to the same directory.

| Command | Output |
| --- | --- |
| `npm run build` | Static viewer in `viewer/dist/`. Run `npm run preview` to check it locally. |
| `npm run portable` | Offline viewer in `outputs/room-to-room.html`. Open the file directly in a browser. |
| `npm run build:portfolio` | [Portfolio demo](https://www.pablothiermann.com/room-to-room) with site navigation. Serve `viewer/dist/index.html` at `/room-to-room` and its assets under `/room-to-room/`. |

### Browser tests

```sh
npx playwright install chromium
npm run build
npm run test:browser
npm run portable
npm run test:portable
```

On Linux, Chromium also needs its system libraries. The [browser checks](../tests/web) serve the static build on loopback using port 43184. Set `PORT` to change it. They open both shipped models with WebGL 2, compare pixels to reference renders, enter a scene from a source camera, load user-selected files and exercise navigation at desktop and phone sizes. Software WebGL can be slow. The production viewer uses the browser’s normal GPU settings.

The [single-file builder](../scripts/portable.mjs) embeds the named assets in `outputs/room-to-room.html`. The [offline check](../scripts/verify-portable.mjs) opens the file with the network disabled, tests the film, map, mask controls, comparison and Light walkthrough, and fails on attempted HTTP requests. It is a large file since it includes both models as base64. For regular use the static build can fetch only the chosen model.

### Where to change things

| Directory | Responsibility |
| --- | --- |
| [capture](../capture) | Decisions from RGB, motion, pose, surface polygons and depth. The caller supplies sensor measurements. |
| [reconstruction](../reconstruction) | Camera conventions, group planning, pose graph and frame selection. |
| [viewer/src](../viewer/src) | Maps, comparison, cutaway, gallery and local file handling. |
| [viewer/src/walk](../viewer/src/walk) | Spark renderer, controls, Berlin floor plan and wall detection for imported scans. |
| [viewer/public/berlin](../viewer/public/berlin) | [Berlin assets](../DATA.md). See [Full](six-rooms.md) and the [gsplat baseline](berlin.md#make-the-walkthrough). |
| [experiments](../experiments) | Dataset-specific recipes, frozen evidence and the desk simulation. |

## Check the Python package

Use Python 3.11 or 3.12. The following installs a CPU build of PyTorch on Linux to include the tensor and bundle-adjustment tests. On other platforms choose an appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/). Without PyTorch, pytest skips tests that need it.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test,sfm]'
python -m pip check
ruff check experiments room_to_room tests
ruff format --check experiments room_to_room tests
python -m pytest -q
```

These tests run without the large dataset or any provider access. They cover binary formats, overlap between training and evaluation, camera projection, depth constraints, mask gradients and the checked-in assets. [The Berlin checks](../tests/test_berlin.py) verify the model hashes, recompute means from the 95 per-view measurements and check the gallery against the run records.

For a small end-to-end run, use the [48-photo reconstruction](../README.md#reconstruct-a-scene-on-the-cpu) and [three-view masking exercise](completion.md#remove-the-guitar-in-three-views). To exercise the learned matcher, use the [phone extra and proxy capture](capture.md#exercise-the-solver-with-berlin). Training, evaluation and rendering a new camera path [need CUDA](reconstruction.md#fit-gaussians).

## Bundle contract

- `scene.json` contains `version: 1` and a `frames` array. Every frame has a unique nonnegative integer `id`, JPEG basename `name`, integer `width` and `height`, boolean `holdout`, 3 × 3 `k` and 4 × 4 `c2w`. Matrices are arrays of rows. The last column of `c2w` is the camera origin. The first three columns point right, down and forward. `k` has focal lengths and principal point in pixels.
- `images/` holds the corresponding RGB images. When `depth/` is present, each JPEG has a matching `.npy` file, with positive camera Z and zero for invalid samples. [Scene validation](../room_to_room/scene.py) checks dimensions at load time.
- `seeds.npz` contains aligned `xyz` and `rgb` arrays with three columns each. Positions share the camera coordinate system. Colours are bytes. Keep the bundle with the model to reproduce a view.
- [Novel views](completion.md) have a separate `views.json` manifest, `images/` and `masks/`. They cannot replace an evaluation camera.

## What to keep local

Place source captures in `datasets/` and new work in `outputs/`. A registration report can include original filenames. A scene, a cutaway and a splat can all disclose the layout and contents of a room. Review every file before sharing. Vite copies the entire `viewer/public/` directory to the static build.

Both browser editions use the same [floor plan](../viewer/src/walk/berlin.ts). I traced it on horizontal slices of the Full reconstruction, inset the edges and joined rooms at their doors. Tests check all camera positions and both directions across each opening and partition. A tap projects onto the floor and travels up to three scene units, stopping at the first blocked cell. Near the horizon the viewer uses the same distance cap. Individual splats never intercept a tap. Keyboard and drag movements use the same grid.

For imported scans, a worker estimates the floor and looks for walls across three height bands. Gaps in sparse scans can fool it. If the worker can’t establish an enclosed walking area, you can still turn and switch cameras.

The phone fixture uses depth proxies. The [six-room experiment](six-rooms.md) uses estimated depth. The [Berlin notebook](berlin.md) describes the calibration, budgets, failure cases and limits on comparisons.
