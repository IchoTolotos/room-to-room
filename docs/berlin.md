# Berlin reconstruction and camera alignment

The models in the [viewer](../README.md#run-the-viewer) use the published Zip-NeRF camera poses. In a separate experiment, I used 2D feature tracks to estimate poses in six groups and compared two ways to align them.

## Source files

The input is the undistorted Berlin apartment from [Zip-NeRF](https://jonbarron.info/zipnerf/), distributed through [SMERF](https://smerf-3d.github.io/). The [archive](https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/berlin.zip) is about 6 GB before extraction. See [credit and reuse](../DATA.md). The gallery, evaluation tables, camera replay, desk simulation and small reconstruction in the README all work without downloading the archive.

After the [environment setup](reconstruction.md#environment), run the following in a fresh checkout.

```sh
npm ci
mkdir -p datasets
curl -fL 'https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/berlin.zip' -o datasets/berlin.zip
unzip -q datasets/berlin.zip -d datasets
room-to-room prepare datasets/berlin outputs/berlin --images images_2 --width 1600
```

The input root is `datasets/berlin`. Preparation reads the three sparse model files in `sparse/0` and `images_2`. The alignment experiment reads `images_4`. The optional [phone fixture](capture.md#exercise-the-solver-with-berlin) reads `images`.

The prepared bundle has 1,511 calibrated images at 1,600 × 912. Sorted by filename, indices 0, 16, 32 and so on are held out. That leaves 1,416 training photos and 95 test photos. Frame IDs come from COLMAP and do not generally match those indices. Removing all landmark tracks touching a test image leaves 211,508 seed points. Original camera estimation used all views. This is an interpolation test with known cameras.

## Joining the rooms

### Inputs to the camera solver

The [group list](../experiments/berlin/groups.json) encodes 20 runs of `[group index, photo count]` in capture order. The six groups follow regions of the reference trajectory. Treat them as given labels for this experiment. They are approximate spatial groups, so a change of group need not be a literal doorway.

The [planner](../reconstruction/posing-plan.ts) works from labels, capture order, blur and thumbnail differences. The [mapper](../experiments/berlin/solve.py) receives the intrinsics and 2D observations with their public track associations. It estimates calibrated two-view geometry and solves the poses. It never uses the reference 3D coordinates or poses for this solve. The correspondences are unusually good because they come from the published reconstruction. The [48-photo example](../README.md#reconstruct-a-scene-on-the-cpu) exercises feature extraction and matching separately.

I limited each group to 150 photographs and compared two plans.

- **Shared backbone.** Make one more reconstruction from photos near the transitions plus samples spread through each group. Use cameras common to that reconstruction and each group to fit a similarity transform. The incremental backbone itself registered only 22 of its 135 requested cameras.
- **Neighbour links.** Each group lends its neighbour 12 photographs near their transitions. Both solves see the resulting 24. A borrowed view constrains the fit but only the owner contributes its pose to the final count. There are five links. The incremental solves actually registered 24, 24, 10, 23 and 7 shared cameras on them.

[Similarity fitting](../reconstruction/join.ts) finds a consistent rotation, then estimates translation and scale from camera centres and rejects outliers. [Graph placement](../reconstruction/room-links.ts) starts from the group containing the first training photo and refines the connected component with robust Levenberg–Marquardt. The final evaluation fits a similarity to the public reference. Errors are in **reference scene units** and degrees. There is no independent tape measure here.

| Mapper and plan | Groups placed | Registered / unique requested | Position p95 | Rotation p95 |
| --- | ---: | ---: | ---: | ---: |
| Incremental, backbone | 2 / 6 | 170 / 900 | 0.0066 | 0.093° |
| Incremental, linked | 6 / 6 | 667 / 780 | 0.0422 | 0.534° |
| Global, backbone | 4 / 6 | 586 / 900 | 4.7134 | 0.658° |
| Global, linked | 5 / 6 | 610 / 780 | 9.1721 | 0.636° |

The columns describe the cameras that each plan could place. The small error in the first row covers very little of the apartment. On the 87 cameras common to the two incremental results, the position p95 was 0.0044 for the backbone and 0.0036 for links. For this capture, the main win was getting through more rooms.

The global run is a useful counterexample. Hundreds of cameras registered and the rotation errors looked small, yet the tail of the position error was enormous. A plausible camera direction can coexist with a badly placed camera. I kept both [incremental](../experiments/berlin/results/alignment-incremental.json) and [global](../experiments/berlin/results/alignment-global.json) reports, including unplaced groups. The viewer’s map filters use incremental membership and show reference positions.

### Replay or re-solve

```sh
npm run replay
python -m experiments.berlin datasets/berlin outputs/alignment --mapper both --jobs 2
```

The first command needs Node only. It reloads the [recorded camera sets](../experiments/berlin/replay), recomputes placement and compares the resulting reports to the checked-in ones at seven decimal places. The second runs the full CPU experiment with pycolmap 4.2.1 and calls the TypeScript planner and scorer. It needs a filesystem with symlink support. It performs 13 solves per mapper. New solves can vary slightly across machines. The pose graph replay isolates those differences from changes to the joining code.

## Selecting the RGB views

[Frame selection](../reconstruction/frame-selection.ts) allocates quotas across the six groups, chooses diverse camera positions and directions, then tries to repair poor surface coverage with within-group swaps. The coverage experiment uses the public training poses and projected sparse points to estimate visibility. It does not depend on the success of the group solves above.

The selector swapped 128 views and left 214 of 2,315 cells short of its target. The uniform control takes a photo at the middle of each of 512 equal index intervals in the ordered training set. [Coverage IDs](../experiments/berlin/results/selected.json) and [uniform IDs](../experiments/berlin/results/uniform.json) are checked in, so you can retrain without rerunning the pose experiment.

## Reproduce the models

Install the [CUDA dependencies](reconstruction.md#fit-gaussians) on an NVIDIA machine. Keep the same `outputs/berlin` directory and its `scene.json` for all runs. These are three separate jobs. The example uses a single GPU sequentially.

```sh
export MAX_JOBS=4 OMP_NUM_THREADS=4
room-to-room train outputs/berlin outputs/full --steps 48000 --cap 2000000 --report-every 8000 --pin --save-master
room-to-room train outputs/berlin outputs/uniform --steps 24000 --cap 600000 --report-every 12000 --pin --selection experiments/berlin/results/uniform.json
room-to-room train outputs/berlin outputs/selected --steps 24000 --cap 600000 --report-every 12000 --pin --selection experiments/berlin/results/selected.json
```

Each job uses seed 42, degree-1 spherical harmonics, no depth and no synthetic supervision. I inspected intermediate renders during development and adjusted the optimization after an unstable early trial. In particular, limiting Gaussian scales to 1.2% of the scene extent kept nearby primitives from covering the whole image. The test set is a development check on one apartment. Repeating the commands on a GPU can yield different parameters and timings. Checksums in the records identify the actual exports used here.

| Run | Actual SPZ | PSNR | SSIM | Run record | Per-camera data |
| --- | ---: | ---: | ---: | --- | --- |
| Full | 34.56 MB | 26.81 dB | 0.8842 | [Configuration](../experiments/berlin/results/full/run.json) | [95 views](../experiments/berlin/results/full/scores.json) |
| Uniform | 10.83 MB | 23.66 dB | 0.8308 | [Configuration](../experiments/berlin/results/uniform/run.json) | [95 views](../experiments/berlin/results/uniform/scores.json) |
| Coverage | 10.85 MB | 23.24 dB | 0.8254 | [Configuration](../experiments/berlin/results/selected/run.json) | [95 views](../experiments/berlin/results/selected/scores.json) |

The two compact runs use the same initial cloud, steps and cap. Changing RGB selection also changes the measured extent of the selected camera centres, which scales the position schedule. The full model gets more photos, more steps and a larger cap. It would take another controlled experiment to assign its improvement to any one of these changes.

[Evaluation](../room_to_room/evaluate.py) decompresses each SPZ, renders with gsplat and compares against the prepared JPEG pixels in sRGB. PSNR uses a unit peak. SSIM uses valid 11 × 11 box windows at stride 1, averaged over RGB channels and pixels. The table averages per-photo scores. There is no per-view exposure fit. Metrics are computed before the comparison renders are encoded for the web. The seven examples are deliberately varied and include two difficult close-ups.

The 95 test photos follow the original walk. The 1,416 training cameras point between 12.5° down and 13.7° up, with a vertical field of view of about 66°. A steep look down at the coffee table or up at the ceiling can expose blurry patches even inside the room. The scores above measure the photographed views.

## Make the walkthrough

The [camera path](../experiments/berlin/route.json) contains seven short moves through the trained model. The first command makes the hero stills. The second renders one out-and-back loop per shot. FFmpeg packages the outbound half of each loop into the 21-second film. The README uses one full loop.

```sh
room-to-room render outputs/full/scene.spz experiments/berlin/route.json outputs/posters --width 1920 --height 1080
room-to-room render outputs/full/scene.spz experiments/berlin/route.json outputs/sequence --width 1600 --height 900 --frames 180
bash experiments/berlin/film.sh outputs/sequence outputs/film
python -m experiments.berlin.showcase outputs/berlin outputs/full outputs/uniform outputs/selected outputs/posters outputs/sequence outputs/film/berlin.mp4 outputs/site
```

The [site builder](../experiments/berlin/showcase.py) assembles the data in a new directory so a fresh run cannot overwrite the included scene. It makes thumbnails, matched photo/render pairs, the sliced top view and the revolving point sample. It uses the checked-in incremental alignment for map membership unless you supply `--results` with the corresponding alignment report and selection files.

The viewer includes the two models you can walk through. It uses stored renders for the coverage comparison. The full set of 95 render files for each run, optimizers and unquantized parameters stay out of version control. To regenerate the small raw sample alone, run `python -m experiments.berlin.sample datasets/berlin outputs/sample`.
