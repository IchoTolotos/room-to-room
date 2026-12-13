# Room to Room

**A walkable Gaussian reconstruction of a Berlin apartment, with the cameras, experiments and failures left in.**

[**Walk through the apartment**](https://www.pablothiermann.com/room-to-room) · [Explore the camera map](https://www.pablothiermann.com/room-to-room#cameras) · [Compare photos and renders](https://www.pablothiermann.com/room-to-room#compare)

[![A moving view through the living room, rendered from the trained Gaussians](docs/living.webp)](https://www.pablothiermann.com/room-to-room)

[21-second film](viewer/public/berlin/walkthrough.mp4) · [Full scene, 34.6 MB](viewer/public/berlin/apartment.spz) · [Light scene, 10.8 MB](viewer/public/berlin/light.spz) · [Data credits](DATA.md)

I wanted to know what happens when you turn a corner. A camera can lose sight of almost everything it was tracking in the last room. A splat can look convincing from one side of a doorway and fall apart a step away.

I put together a pipeline for estimating camera poses, joining overlapping captures, fitting 3D Gaussians with [gsplat](https://github.com/nerfstudio-project/gsplat) and walking the result in [Spark](https://github.com/sparkjsdev/spark). It also includes my experiments with phone depth, capture guidance and masked world-model inputs.

The apartment comes from the public [Zip-NeRF Berlin](https://jonbarron.info/zipnerf/) photographs. I trained the splats from scratch using the dataset’s camera calibration and sparse landmarks. The separate camera experiments below test what happens when you have to estimate the poses yourself.

## Take a walk

Use Node.js 24 and a browser with WebGL 2. Both trained scenes are in this checkout. The gallery, film and comparison work without loading a 3D model.

```sh
npm ci
npm run dev
```

Open the local address printed by Vite.

- **Explore** starts at seven new camera poses. Choose Light or Full detail next to **Explore in 3D**. Drag to turn, click the floor to move, or use W A S D. Press Esc to leave.
- **Camera map** shows all 1,511 source cameras. Select a dot to see its photograph. Use the cube to step into that pose.
- **Compare** puts a held-out photograph and its matching render under one slider. Try *Leaves* and *Behind the door*. Use **Inspect detail** to magnify exactly the same area on both sides.
- **About** lets you open a local `scene.spz` with its `scene.json`. The files stay in the browser.

For a double-clickable copy, run `npm run portable` and open `outputs/room-to-room.html`. It includes both models, film, images, code and licenses in one offline file. For a static directory, use `npm run build`. Serve `viewer/dist` over HTTP with `npm run preview` to check it locally.

For the hosted portfolio edition, run `npm run build:portfolio` and serve the contents of `viewer/dist` under `/room-to-room/`, with its index at `/room-to-room`. This edition links back to the portfolio and keeps the model downloads, data credits and licenses together.

## Reconstruct a scene on the CPU

The repository includes 48 consecutive, reduced-resolution photographs. This example starts from pixels, estimates intrinsics and poses with COLMAP, then exports a sparse point cloud. It uses Python 3.11 or 3.12 and needs no GPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[sfm]'
room-to-room reconstruct experiments/berlin/sample outputs/sparse --focal-factor 0.44
room-to-room prepare outputs/sparse outputs/small --every 10
room-to-room ply outputs/small outputs/points.ply
```

The focal estimate is specific to this wide lens. On my run all 48 photos registered. Open `outputs/points.ply` in a point-cloud viewer, or continue with [CUDA training](docs/reconstruction.md). Use a new output directory for each run.

## Three experiments to try

### How much overlap does a doorway need?

I split the capture into six groups and compared two ways to place them. With a shared reference run, two groups joined. With 24 shared photos per neighbouring pair, all six joined. Changing the mapper exposed a failure that camera counts alone missed.

```sh
npm run replay
```

This redoes the similarity fits, graph placement and scoring from the included camera solves. [Rebuild the solves and inspect the errors](docs/berlin.md#joining-the-rooms).

### Which 512 photos would you keep?

I trained three models and rendered the exported SPZ files at the same 95 held-out cameras. The two small runs have the same training budget. Simple interval sampling beat my coverage selector on this scene.

| RGB training set | Steps | Gaussians | PSNR ↑ | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: |
| [Full · 1,416](experiments/berlin/results/full/scores.json) | 48,000 | 1,931,737 | 26.81 dB | 0.8842 |
| [Uniform · 512](experiments/berlin/results/uniform/scores.json) | 24,000 | 594,278 | 23.66 dB | 0.8308 |
| [Coverage · 512](experiments/berlin/results/selected/scores.json) | 24,000 | 594,332 | 23.24 dB | 0.8254 |

All three runs start from the same sparse cloud built with information from the larger training set. Full also gets twice the steps and a larger Gaussian budget. The split tests interpolation along the capture path. [Read the protocol and reproduce all three runs](docs/berlin.md).

### Can a generated view be trusted?

I tried filling blind spots with posed, masked views. In one earlier experiment a jacket came back with the right stripe and the wrong shape. Training preserved the mistake. That’s why the Berlin models use real photographs only.

```sh
python -m experiments.berlin.mask outputs/guitar
```

This local exercise projects one patch over the electric guitar in three views and prepares a [World Labs Chisel](https://docs.atlas.worldlabs.ai/inpainting) request with four real context photos. It stops before upload or inference. [Inspect the masks and learn how to test a completion](docs/completion.md).

## Inside the project

| Start here | What you can change |
| --- | --- |
| [Capture and phone depth](docs/capture.md) | Frame selection, surface coverage, missing views, RootSIFT and ALIKED matching, depth-constrained bundle adjustment |
| [Reconstruction](docs/reconstruction.md) | Your own photographs, COLMAP input, gsplat optimization, SPZ and PLY export |
| [Berlin notebook](docs/berlin.md) | Camera grouping, pose graph, three training runs, camera paths and film |
| [Completion](docs/completion.md) | Camera conventions, masks, optional synthetic supervision and evaluation away from the capture path |
| [Development](docs/development.md) | Tests, file formats, browser checks and limits |

## Credits and reuse

Original software © 2026 Pablo Thiermann and contributors, [Apache-2.0](LICENSE). See [third-party credits](THIRD_PARTY.md) and [NOTICE](NOTICE).

Berlin by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and Peter Hedman, [Zip-NeRF](https://jonbarron.info/zipnerf/) via [SMERF](https://smerf-3d.github.io/). The example includes resized photos, transformed cameras, trained models and rendered media under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Full attribution and what changed](DATA.md).
