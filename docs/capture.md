# What should I photograph next?

A phone can collect hundreds of nearly identical images without ever seeing the underside of a desk. There are three separate decisions to make during a capture.

1. Is this frame sharp enough and different enough to keep?
2. Have I seen the same surfaces from useful angles?
3. Is there still a place I could see if I moved?

The TypeScript modules take measurements as input. They have no dependency on a camera application or cloud service. The Python path starts one step later with photographs, poses and synchronized depth.

## Try a room without a phone

```sh
npm ci
npm run gaps
```

![Two plan views of a desk. Thirteen cells start unseen and two remain unseen after a crouch.](desk.svg)

The [simulation](../experiments/desk/room.ts) puts a desk against the wall of a 4 × 4 m room. A virtual camera makes three passes around it at chest height, looking level, up and down. A ray marcher produces 256 × 192 depth maps with a small deterministic perturbation.

All 96 images leave a strip under the desk unseen. The tracker suggests holding the camera 0.50 m above the floor, near the front of the desk. Two additional views give evidence for 11 of the 13 target cells. The remaining two stay orange. The simulation tests whether a suggestion can clear a specific gap. It says nothing about the reliability of a physical depth sensor.

The scene definition and the [diagram generator](../experiments/desk/demo.ts) are editable. Run `npm run gaps -- --write` to replace the diagram after a change. The normal command checks it against a fresh simulation.

## Use the capture controls

- [Frame quality](../capture/frame-quality.ts) converts pixels to luma and measures sharpness, exposure, clipping and a 32 × 24 thumbnail. Call [`decideKeyframe`](../capture/capture-policy.ts) with these metrics, the last accepted thumbnail and motion data. Keep the last accepted state until a new photograph is actually taken. `BROWSER_CAPTURE` uses visual change. `APP_CAPTURE` can use tracked motion and pose. Unknown motion is represented by `null`.
- [Doorway guidance](../capture/doorway-guidance.ts) asks for four views looking through the doorway, a 1.2 m crossing and three views looking back after turning at least 120°. The threshold is based on the measured pose. The photographer can mark a blocked door.
- [Surface coverage](../capture/surface-coverage.ts) subdivides measured wall, floor and ceiling polygons into 25 cm patches. Two views from the same spot do little for depth. [The rule](../capture/surface-rule.ts) requires at least two weighted views and useful parallax, about 6° up close or the angle of a 30 cm baseline farther away. Registered depth can reject occluded patches. [Surface views](../capture/surface-views.ts) projects a completed set of polygons into a photo list for offline analysis.
- [Gap tracking](../capture/gap-targets/tracker.ts) uses a separate 10 cm grid. A ray through a cell is evidence of free space. A return in the cell is evidence of a surface. A missing depth return establishes neither. The tracker clusters unknown cells, looks for a clear line of sight from a plausible position and picks a reference photograph. The suggested eye heights are 1.3, 0.9 and 0.5 m.

For a replay, supply a measured floor height and a polygon in the XZ plane, then pass kept photographs in order.

```ts
import { OUTLINE_MARGIN_M } from "../capture/gap-targets/grid";
import { createGapTracker, type PhotoInput } from "../capture/gap-targets/tracker";

function findGaps(photos: PhotoInput[]) {
  const room = { floorY: 0, outline: [[0, 0], [4, 0], [4, 4], [0, 4]] } as const;
  const tracker = createGapTracker(room, OUTLINE_MARGIN_M);
  for (const photo of photos) tracker.addPhoto(photo);
  const { cards } = tracker.endCaptureRounds(room.outline);
  return { cards, tracker };
}
```

A `PhotoInput` includes an ID, pass number 1–3, [blur score](../capture/blur.ts), camera and depth map. Use the actual pixel intrinsics of each grid. The TypeScript tracker takes **column-major** 4 × 4 camera-to-world arrays with right, up and backward axes. After `endCaptureRounds`, pass additional views as round 4 and read `tracker.items()`. A target can finish because at least 60% of the cells were seen or because the photo allowance was exhausted. Check `doneBy` before treating a finished card as evidence.

## Bring a recorded RGB-D capture

The Python loader reads one tracked coordinate frame at a time. Put the files in an ignored directory.

```text
datasets/room/
  frames.json
  images/a001.jpg
  depth/a001.npz
  ...
```

The manifest has `version: 1` and a `frames` array. Here is one record for a 4,032 × 3,024 photo. Supply the actual calibration and poses from the device.

```json
{
  "id": "a001",
  "k": [[2750, 0, 2016], [0, 2750, 1512], [0, 0, 1]],
  "camera_to_world": [[1, 0, 0, 0], [0, 1, 0, 1.35], [0, 0, 1, 0], [0, 0, 0, 1]],
  "doorway": false,
  "holdout": false
}
```

- In JSON, write matrices as **arrays of rows**. Transpose a native column-major matrix when serializing it this way. `camera_to_world` uses ARKit’s right, up and backward axes in metres, with Y up in the world. The loader converts to the training convention by flipping the last two camera axes.
- Save physically oriented JPEGs with matching poses. Use IDs of 1–80 letters, digits, underscores or hyphens. Include at least three training views and one held-out view. `doorway` is optional.
- Depth and colour must be aligned, cover the same field of view and have the same aspect ratio. Depth can have a lower resolution. Each NumPy archive contains `depth`, an H × W floating-point array of positive camera Z distances in metres with 0 or NaN for unknown, and `confidence`, an H × W `uint8` array with values 0, 1 or 2. A range measured along a slanted ray must first be converted to axial depth.

```py
import numpy as np

np.savez("datasets/room/depth/a001.npz",
         depth=z_metres.astype(np.float32),
         confidence=confidence.astype(np.uint8))
```

```sh
room-to-room phone datasets/room outputs/phone --width 1600
room-to-room ply outputs/phone outputs/phone-points.ply
```

The [loader](../room_to_room/phone/scan.py) interpolates only when all four depth neighbours have maximum confidence and agree within 3%. Missing depth stays unknown. The [preparer](../room_to_room/phone/prepare.py) back-projects only training pixels, then keeps one initial point per centimetre cell. Held-out images and depth maps remain available for scoring.

## Refine tracked cameras

Use a separate Python environment if your machine already has another PyTorch or OpenCV setup. The tested solver used Linux, Python 3.12 and PyTorch 2.9.1 on CPU. For CUDA choose the matching PyTorch and torchvision wheels first.

```sh
python -m pip install -e '.[phone]'
room-to-room weights
room-to-room phone datasets/room outputs/refined --refine --device cpu --width 1600
```

The optional extra installs LightGlue from a pinned Git commit. It needs Git and the standard OpenCV wheel. On a headless Linux machine, check that the system provides OpenGL and GLib runtime libraries. The weights command fetches only ALIKED N16 and its LightGlue matcher, then checks [their SHA-256 digests](../room_to_room/phone/weights.py). Refinement verifies the files again. It requires at least eight training photos in landscape 4,032 × 3,024 with square pixels. Omit `--refine` to use supplied poses at other resolutions.

The [solver](../room_to_room/phone/pipeline.py) triangulates two track sets. RootSIFT runs at sensor resolution. ALIKED with LightGlue runs at 1,600 × 1,200. The hybrid solve estimates poses, landmarks, a shared radial lens and a depth scale. [Bundle adjustment](../room_to_room/phone/bundle.py) uses analytic Jacobians, a robust objective and a Schur complement to eliminate points. The resulting poses are aligned back into the device frame. Held-out cameras retain their tracked poses, so their error includes tracking drift.

### Exercise the solver with Berlin

If you have the full [Berlin data](berlin.md#source-files), you can test the entire refinement path without a sensor.

```sh
python -m experiments.berlin.proxy datasets/berlin outputs/proxy
room-to-room phone outputs/proxy outputs/proxy-refined --refine --device cpu --width 800
```

The [fixture generator](../experiments/berlin/proxy.py) crops eleven full-resolution images, projects COLMAP landmarks to a smaller depth grid and reserves one photo for scoring. The camera priors and depth come from the same reconstruction. I treat one scene unit as a metre only for this check. Use this to verify the matching and optimization pipeline. It cannot establish real-world scale accuracy or measure a phone’s LiDAR quality.

[Continue to training and evaluation](reconstruction.md#fit-gaussians).
