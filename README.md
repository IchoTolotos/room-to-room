# Room to Room

[**Interactive demo**](https://www.pablothiermann.com/room-to-room) · [Camera map](https://www.pablothiermann.com/room-to-room#cameras) · [Photo vs. render](https://www.pablothiermann.com/room-to-room#compare)

I used [gsplat](https://github.com/nerfstudio-project/gsplat) to fit 3D Gaussians to 1,416 photos of a Berlin apartment. The camera poses and sparse points come from [Zip-NeRF](https://jonbarron.info/zipnerf/). [Spark](https://github.com/sparkjsdev/spark) renders the scene in the browser.

[![Living room rendered from the trained model](docs/living.webp)](https://www.pablothiermann.com/room-to-room)

[21-second film](viewer/public/berlin/walkthrough.mp4) · [Full SPZ, 34.5 MB](viewer/public/berlin/apartment.spz) · [Light SPZ, 10.8 MB](viewer/public/berlin/light.spz)

## Run the viewer

Use Node.js 24 and a browser with WebGL 2. Both models are included.

```sh
npm ci
npm run dev
```

Open the URL Vite prints. Drag to look around and click to move. To view your own reconstruction, open **About** and select `scene.spz` and `scene.json`.

## Reconstruct a scene on the CPU

This example estimates camera poses from 48 photos with COLMAP and exports a sparse point cloud. It requires Python 3.11 or 3.12.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[sfm]'
room-to-room reconstruct experiments/berlin/sample outputs/sparse --focal-factor 0.44
room-to-room prepare outputs/sparse outputs/small --every 10
room-to-room ply outputs/small outputs/points.ply
```

The focal estimate is specific to this lens. See the [reconstruction guide](docs/reconstruction.md) for other inputs and CUDA training.

## Berlin results

I compared four runs on the same 95 held-out photos. At 512 photos, uniform sampling beat my coverage selector on both metrics. I used the uniform model for **Light**.

| Training photos | Steps | Gaussians | PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: |
| [Full with depth · 1,416](experiments/berlin/results/depth/scores.json) | 48,000 | 1,921,429 | 27.06 dB | 0.8905 |
| [Original · 1,416](experiments/berlin/results/full/scores.json) | 48,000 | 1,931,737 | 26.81 dB | 0.8842 |
| [Uniform · 512](experiments/berlin/results/uniform/scores.json) | 24,000 | 594,278 | 23.66 dB | 0.8308 |
| [Coverage · 512](experiments/berlin/results/selected/scores.json) | 24,000 | 594,332 | 23.24 dB | 0.8254 |

Full adds points from estimated depth. The film shows the original run. Both 1,416-photo runs had twice as many steps and a higher Gaussian limit than the smaller runs. [Training and evaluation details](docs/berlin.md#reproduce-the-models)

## Experiments

- [Estimated depth](docs/berlin.md#estimated-depth) · I retrained the scene with depth estimates from the same photos. Median depth error at held-out landmarks fell from 0.91% to 0.60%.
- [Camera alignment](docs/berlin.md#joining-the-rooms) · With 24 shared photos per neighbouring pair, the incremental mapper connected all six groups. A single reference run connected two. Run `npm run replay` to repeat the alignment from the saved poses.
- [Capture guidance](docs/capture.md) · `npm run gaps` simulates how lowering a depth camera reveals the underside of a desk.
- [Masked views](docs/completion.md) · `python -m experiments.berlin.mask outputs/guitar` prepares a World Labs Chisel request without sending it. I trained the Berlin models on real photos only.

[Builds, tests and file formats](docs/development.md)

## License

Original code © 2026 Pablo Thiermann and contributors, [Apache-2.0](LICENSE). See [third-party credits](THIRD_PARTY.md) and [NOTICE](NOTICE).

Berlin photos, cameras, trained models and renders are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source photographs and calibration by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and Peter Hedman, [Zip-NeRF](https://jonbarron.info/zipnerf/) via [SMERF](https://smerf-3d.github.io/). [Attribution and modifications](DATA.md)
