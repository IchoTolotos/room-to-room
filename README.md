# Room to Room

[**Interactive demo**](https://www.pablothiermann.com/room-to-room) · [Camera map](https://www.pablothiermann.com/room-to-room#cameras) · [Photo vs. render](https://www.pablothiermann.com/room-to-room#compare)

I trained six overlapping rooms in [LiteGS](https://github.com/MooreThreads/LiteGS), then refined them together using 1,416 photos of a Berlin apartment. [Depth Anything 3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) estimated the surfaces. [Spark](https://github.com/sparkjsdev/spark) renders the result in the browser.

[![Living room in the six-room reconstruction](viewer/public/berlin/rooms/living.jpg)](https://www.pablothiermann.com/room-to-room)

**Noncommercial research and evaluation only** · [Full SPZ, 139 MB](https://github.com/IchoTolotos/room-to-room/releases/download/berlin-six-rooms-v1/scene.spz) · [Camera poses](experiments/berlin/results/rooms/scene.json) · [Method and results](docs/six-rooms.md)

## Run the viewer

Use Node.js 24 and a browser with WebGL 2. The viewer loads [Light](viewer/public/berlin/light-49aa007e.spz) (9.9 MB) when you enter 3D. For more detail, choose [Detail](viewer/public/berlin/detail-ed081423.spz) (19.9 MB) from the arrow beside **Explore in 3D**.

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

## What changed

I corrected the lens distortion in the original [Zip-NeRF](https://jonbarron.info/zipnerf/) photos to keep more of the floor and ceiling. On the 95 validation views, the biggest gain over the previous gsplat model was in those extra rows. PSNR went from 24.82 to 28.32 dB. The central crop barely changed, from 27.06 to 27.10 dB.

[Replay the room split](docs/six-rooms.md#replay-the-split) or inspect the [per-view scores](experiments/berlin/results/rooms/scores.json). The modified LiteGS trainer is external. The included [gsplat training pipeline](docs/berlin.md#reproduce-the-models) produces the earlier comparison models. The [film](viewer/public/berlin/walkthrough.mp4) shows the first photo-only run.

## Other experiments

- [Camera alignment](docs/berlin.md#joining-the-rooms) · How many shared photos let me join adjacent rooms?
- [Capture guidance](docs/capture.md) · Which surfaces can a phone see from a different height?
- [Masked views](docs/completion.md) · How do three cameras see the same patch? I used no generated images in the Berlin models.

[Builds and tests](docs/development.md) · [Research terms](LICENSE) · [Credits](THIRD_PARTY.md) · [Data and attribution](DATA.md)

Berlin by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and Peter Hedman, via [SMERF](https://smerf-3d.github.io/). The photos and calibration are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [earlier software](licenses/apache-2.0.txt) retains Apache 2.0.
