# What belongs behind the mask?

If the camera never made it behind the door, a world model can offer a plausible image. A plausible image can put the hinge on the wrong side. Once that image enters training, even several neighbouring views can agree on the same error.

In an earlier trial I followed a striped jacket across a sequence. A completion caught the stripe, changed the outline and smoothed away the fabric. The reconstruction then reproduced the invented shape from nearby angles. I now keep a set of real photographs outside the experiment and inspect specific objects across them. All three [Berlin training runs](berlin.md#reproduce-the-models) use real RGB supervision only.

## Remove the guitar in three views

<img src="../viewer/public/berlin/completion/living-0000.jpg" width="32%" alt="Start of the living room camera move" /> <img src="../viewer/public/berlin/completion/living-0045.jpg" width="32%" alt="Halfway through the outward move" /> <img src="../viewer/public/berlin/completion/living-0090.jpg" width="32%" alt="The far end of the move" />

These are unmodified views of the trained splat, resized for the exercise. In the [viewer](../README.md#take-a-walk), scroll to the guitar in the field notes. Toggle the masks and watch the patch move with the object.

Run this example on a CPU with the [base Python package](reconstruction.md#environment) installed. It takes the included images and cameras and prepares a local inpainting request. There is no account, upload, download or inference step.

```sh
python -m experiments.berlin.mask outputs/guitar
```

I marked the instrument in the two end views and estimated its depth from their parallax. The [example](../experiments/berlin/mask.py) places a rectangle at X = 6.11 in the levelled scene. For each pose, multiply a world corner by the inverse camera-to-world matrix, project with the pinhole intrinsics and divide by camera Z. Fill the resulting quadrilateral. This works here because the instrument is close to a flat wall. A foreground object crossing the patch would need an occlusion test.

| File in `outputs/guitar/` | What to check |
| --- | --- |
| `scene/scene.json` | The 48 bundled photos have the calibration used for the splat. Only the 45 training photos can serve as references. |
| `targets/views.json` | Frames 0, 45 and 90 of the 180-frame living room path, with intrinsics for 1,280 × 720. |
| `targets/images/` and `targets/masks/` | Original renders and grey PNGs. White marks the area to **change**. The target RGB still contains the original pixels. |
| `packet/target-*.png` and `packet/keep-*.png` | The same targets with the mask convention reversed. White means **keep** in this interface. |
| `packet/reference-*.png` | Four distinct real photographs. The adapter cycles through the targets and ranks training cameras by centre distance plus half the viewing angle in radians. |
| `packet/request.template.json` | Prompt, posed references, targets, masks and local asset placeholders. `order.json` preserves the target filenames. |

The covered pixels give you a known comparison when you remove something on purpose. In this example the comparison is a render. Judge real scene fidelity against actual photographs.

## Prepare a different set of views

Start from your own [bundle, model and camera path](reconstruction.md#render-a-path). The first command needs CUDA.

```sh
room-to-room render outputs/run/scene.spz outputs/path.json outputs/novel --width 1280 --height 720 --frames 1 --mask
```

Inspect each mask before proceeding. The proposal marks low-opacity pixels. It can miss a fully opaque smear or mark a view through glass. Paint a single-channel, 8-bit PNG at the original resolution with the same stem as the image. Use zero outside the editable region. Every mask needs both protected and editable pixels. A fully opaque render may leave an empty proposal.

```sh
room-to-room chisel outputs/bundle outputs/novel outputs/packet --context 4 --prompt 'A living room with a guitar against the wall. Preserve its shape across the views.'
```

The [Chisel adapter](../room_to_room/chisel.py) uses a camera-to-world pose with right, down and forward axes, XYZW quaternions and intrinsics in pixels. Four slots per masked frame and one per reference give 16 of 128 slots for the guitar. The service mask is binary. Any nonzero local weight becomes black.

The packet is a local file format exercise. See the [camera conventions](https://docs.atlas.worldlabs.ai/cameras-and-posed-images), [inpainting guide](https://docs.atlas.worldlabs.ai/inpainting) and [provider terms](https://docs.atlas.worldlabs.ai/terms-of-service) before considering any external use. Check your rights to the images and the permitted uses of any outputs separately. If you have independently uploaded permitted files, put each returned `assets/…` ID under the matching filename in `assets.json`. Run `room-to-room chisel-resolve outputs/packet` to write `request.json` locally. The command never submits it.

## Test a prediction you have rights to use

The [training interface](../room_to_room/completion.py) is independent of the provider. Use only material you are allowed to use for training. Copy `views.json` and `masks/` from your reviewed targets into a fresh directory, for example `outputs/predictions/`. Put aligned predictions in its `images/` directory using the exact JPEG names in the manifest. Keep every camera and crop unchanged. The loader rejects names or poses that duplicate a real camera, including a held-out one. Never feed an evaluation photograph into a completion model as context.

```sh
room-to-room train outputs/bundle outputs/control --steps 24000 --cap 600000
room-to-room train outputs/bundle outputs/augmented --steps 24000 --cap 600000 --teachers outputs/predictions
```

Between 10% and 75% of optimization, one step in four uses a masked prediction. The last quarter uses real images exclusively. [The loss](../room_to_room/losses.py) blends predictions into the target by mask intensity and blocks gradients at protected pixels, including those touched by neighbouring SSIM windows. A Gaussian spanning the boundary can still change its appearance on both sides. Check for seams and drifting silhouettes. At fixed steps the augmented run also sees fewer real examples, a possible confound.

## Measure an entire missing pass

For a stronger test, capture the same space at three heights. Write `datasets/passes.json` with arrays called `high`, `middle` and `low`, each in capture order. Every input photo must appear exactly once. Use at least three per pass and enough overlap for reconstruction. The phone path uses `<id>.jpg`. For COLMAP use the exact camera image names, including the numeric PNG names in `registration.json` if you used `reconstruct`.

```sh
room-to-room folds datasets/passes.json outputs/folds --every 10
room-to-room phone datasets/walk outputs/high-bundle --holdout outputs/folds/high.json --width 1600
room-to-room train outputs/high-bundle outputs/high-run --steps 24000 --cap 600000
```

For an undistorted COLMAP input use `room-to-room prepare datasets/room outputs/high-bundle --holdout outputs/folds/high.json` instead of the phone command. Camera calibration may still use all views. Rebuild any masked supervision from the training side of **this** split. Repeat with the middle and low folds. The included Berlin scores use the easier interleaved split.

The [fold planner](../room_to_room/folds.py) withholds one whole pass as `off_path`. It also withholds the first and then every tenth photo from each remaining pass as `on_path`. The two sets share a single trained model. In `held-out/scores.json`, a positive `psnr_gap_db` means the model did better along its training path. Compare the absolute scores too. Both can get worse while the gap closes.

[Per-photo diagnostics](../room_to_room/metrics.py) report the nearest training view by joint distance and angle, with one scene unit weighted like one radian. With measured depth, `floaters` is the fraction of valid pixels with opacity above 0.5 and rendered Z less than 85% of measured Z. Misregistration also raises that number. Examine the photographs alongside it, especially thin edges, reflections and shelves seen from below.
