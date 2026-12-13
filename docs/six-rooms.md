# Six rooms in one coordinate system

When I cut each room off at the wall, parts of the door frames disappeared. I kept an overlap instead, lowered the opacity of the overlapping splats and trained the entire apartment together.

[Walk through Berlin](https://www.pablothiermann.com/room-to-room) · [Download the model](https://github.com/IchoTolotos/room-to-room/releases/tag/berlin-six-rooms-v1) · [Research terms](../LICENSE)

## Replay the split

With Python 3.11 or 3.12 and NumPy installed, run this from the repository root.

```sh
python -m experiments.berlin.rooms
```

The [script](../experiments/berlin/rooms.py) recomputes the room assignments from the [camera poses](../experiments/berlin/results/rooms/scene.json) and checks the photo IDs and step counts. The [original SPZ](https://github.com/IchoTolotos/room-to-room/releases/download/berlin-six-rooms-v1/scene.spz) has SHA-256 `340f13899b2f8bc4ea78f90170f02c2a51ab76c87dcd459f62f9173ed78064a5`.

## Browser editions

The viewer fetches one SPZ when you enter 3D. Light is the default. The [manifest](../viewer/public/berlin/index.json) lists both files and their checksums under `walk`. The photo comparisons use the original 7,842,077 splats. The cutaway and film come from [earlier runs](berlin.md).

| Edition | Download | Splats | PSNR vs. original render |
| --- | ---: | ---: | ---: |
| [Light](../viewer/public/berlin/light-49aa007e.spz) | 9.92 MB | 874,955 | 28.16 dB |
| [Detail](../viewer/public/berlin/detail-ed081423.spz) | 19.94 MB | 1,639,981 | 31.27 dB |

I ranked splats by their visible contribution in 284 views. Removing the rest left dark patches on the rug and walls. I gave more weight to splats in those patches, then used five passes to fit fixed colours and adjust sizes against 195 renders of the original. I rounded the SPZ parameters to improve gzip compression and removed splats that rounded to zero opacity. Both editions lose some fine texture and view-dependent reflections.

The numbers above measure compression error. I rendered the centre crop at 800 × 456 with the same CPU renderer for all three models and averaged RGB PSNR over the 95 validation cameras. The reference here is the original model. The [training scores](../experiments/berlin/results/rooms/scores.json) use real photos.

## Training

1. **Lens correction.** I decoded the [original Berlin photos](https://storage.googleapis.com/gresearch/refraw360/zipnerf/berlin.zip) at half resolution and used the calibrated fisheye lens to resample them onto 1,600 × 1,600 pinhole cameras. I kept the original focal length and pose for the middle 912 rows. [Four alignment checks](../experiments/berlin/results/rooms/crop-alignment.json) compare that crop to the undistorted set.
2. **Depth.** I ran [Depth Anything 3](../THIRD_PARTY.md#six-room-model) at 504 × 504 with known poses in overlapping windows of 64 training photos. For each photo I kept the prediction nearest a window's centre. When resizing I rejected neighbourhoods with depth jumps above 3%. I added surface samples on a 1.5 cm grid to the sparse COLMAP points.
3. **Surface constraints.** I fitted planes to contiguous patches where at least three photos agreed on position and surface direction. During room training I limited the splats on these patches to 1.2 cm of movement along the normal. Distances use predicted scale. The capture has no LiDAR.
4. **Room fits.** I used a modified [LiteGS](https://github.com/MooreThreads/LiteGS/tree/25feb5302baa4f90000b2edfa696798d31ee6303) trainer. Each room received 51 passes, including 15 with depth loss. Densification ran 20 times, every second epoch from index 4 through 42. There were 1,416 unique photos and 51 repeated assignments near doors.
5. **Joint refinement.** I kept 0.42 scene units of overlap and released the plane constraints. I trained for 18 passes, then for 12 more with a maximum splat scale of 8 estimated centimetres. Both stages used depth loss for the first four passes and free-space carving throughout. Visibility filtering left 7,842,077 Gaussians.

The [room assignments and planes](../experiments/berlin/results/rooms/rooms.json), [trainer settings](../experiments/berlin/results/rooms/recipe.json), [schedule](../experiments/berlin/results/rooms/schedule.json) and [run record](../experiments/berlin/results/rooms/run.json) document the 117,297 steps. Each room used its own target count and training-only cameras, so I removed `--eval` from the base arguments. The modified trainer and pretrained weights are outside this repository. Upstream LiteGS alone cannot reproduce those changes. The [gsplat guide](berlin.md#reproduce-the-models) covers training the baselines.

## What improved

| Model | Centre PSNR | Centre SSIM | Outer PSNR | Median depth error |
| --- | ---: | ---: | ---: | ---: |
| [gsplat with estimated depth](../experiments/berlin/results/depth/scores.json) | 27.06 dB | 0.8905 | 24.82 dB | 0.60% |
| [Six rooms with LiteGS](../experiments/berlin/results/rooms/scores.json) | 27.10 dB | 0.8982 | 28.32 dB | 0.30% |

The centre uses the original 1,600 × 912 reference. The [outer measurement](../experiments/berlin/results/rooms/outer-strips.json) uses the extra 344 rows above and below it. In that file, `live` is the earlier gsplat model, `previous` is a whole-apartment LiteGS trial and `rooms` is this release. The camera calibration includes all 1,511 photos. I excluded 95 images from training and depth estimation but used their scores to refine the method. These are validation results. Several settings changed together.

The median error improved while large errors increased. At [2,384 of 161,064 sparse points](../experiments/berlin/results/rooms/landmarks.json), rendered depth was more than 15% too close, up from [1,192](../experiments/berlin/results/depth/landmarks.json). Look under the coffee table for blurred parquet and above the lamp for short streaks. No generative completion was used.
