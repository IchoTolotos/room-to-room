# Berlin data and attribution

The example uses **Berlin** (original and undistorted), from [Zip-NeRF](https://jonbarron.info/zipnerf/) by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and Peter Hedman. The [SMERF dataset table](https://smerf-3d.github.io/) identifies the license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I corrected the [original photographs](https://storage.googleapis.com/gresearch/refraw360/zipnerf/berlin.zip) for the six-room model. The [undistorted download](https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/berlin.zip) includes the photographs and sparse COLMAP reconstruction.

## Reusing an example

Keep the authors, source, license link and a description of changes with the example. For a slide, video or web page, this credit can travel with it.

> Berlin from [Zip-NeRF](https://jonbarron.info/zipnerf/) by J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan and P. Hedman, via [SMERF](https://smerf-3d.github.io/). Adapted in [Room to Room](https://github.com/IchoTolotos/room-to-room) by Pablo Thiermann. Photos resized, cameras transformed and Gaussian models trained and rendered. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Add your own changes if you adapt it further. The dataset authors do not endorse this project. The license covers copyright and related rights. Check any other rights that matter to your intended use, especially for recognizable people or objects in a scene.

## Six-room research release

The [research license](LICENSE) covers my contributions to the Full SPZ, its four browser files in `viewer/public/berlin/`, its seven `rooms/` previews and thumbnails, the `matches/*-full.jpg` renders, the reference render in `tests/web/fixtures/study-door.jpg`, the Full and walkthrough entries in `index.json` and the six-room run records in `experiments/berlin/results/rooms/`. The original photos and camera data, including the transformed calibration in `scene.json`, retain CC BY 4.0. Include the credit above and [notices](NOTICE) when sharing the research model.

## Source and baseline assets

The following data and earlier outputs retain **CC BY 4.0**, excluding the research contributions listed above.

| Path | Changes |
| --- | --- |
| `experiments/berlin/sample/` | 48 consecutive photographs, reduced to 640 × 365 and re-encoded as JPEG without EXIF |
| `experiments/berlin/groups.json`, `route.json` and `checks.json` | Capture group boundaries, seven authored camera paths and eleven inspection views in the levelled scene |
| `experiments/berlin/replay/` | Public reference poses, frame selections and independently estimated camera transforms |
| `experiments/berlin/results/` | Selection lists, registration reports, training metadata and per-camera metrics |
| `viewer/public/berlin/` | Camera sheets, metadata, clips, a cutaway, three local mask targets, source photos and rendered views |
| `tests/web/fixtures/scene.json` | First two camera positions on the rendered path, formatted for the local viewer test |
| Berlin visuals in `docs/` | Film loop and illustrations derived from the same material |

The [Apache license](licenses/apache-2.0.txt) covers the earlier software. Third-party dependencies keep their [own licenses](THIRD_PARTY.md). Nothing in this project grants rights to other people's captures or outputs of external services.

All walkthrough shots were rendered from the model trained here. No pre-trained scene, synthetic completion, private scan or commercial service output is mixed into these examples. The scene uses the source calibration and arbitrary scene units. It is unsuitable for surveying or measuring a room.
