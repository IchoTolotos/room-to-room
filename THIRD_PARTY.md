# Software and data credits

See [research terms](LICENSE) for the six-room release, [Apache-2.0](licenses/apache-2.0.txt) for the earlier software and [Berlin credits](DATA.md) for the data.

## Six-room model

- [LiteGS](https://github.com/MooreThreads/LiteGS/tree/25feb5302baa4f90000b2edfa696798d31ee6303) by Moore Threads, based on [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) by Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler and George Drettakis. The [Gaussian-Splatting License](licenses/litegs.txt) limits the software to noncommercial research and evaluation. The run used a modified trainer with surface locks, depth supervision and joint refinement.
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) supplied estimates for seeding and training. The [Nested Giant Large 1.1 weights](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7) carry [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The weights and predicted depth maps are not bundled.

## In the browser

The static build ships a [license file](viewer/public/licenses.txt) with the browser dependencies. Keep it alongside the viewer. Run `npm run credits` after updating those packages.

| Component | Purpose | License |
| --- | --- | --- |
| [Spark](https://github.com/sparkjsdev/spark) | Browser renderer, decoding and depth sorting | MIT, World Labs Technologies, Inc. |
| [Three.js](https://github.com/mrdoob/three.js) | Camera, transforms and WebGL | MIT, three.js authors |
| [fflate](https://github.com/101arrowz/fflate) | Compression code bundled by Spark | [MIT](licenses/fflate.txt), Arjun Barrett |

## In reconstruction and training

The Python packages are installed separately. No dependency source trees, binary extensions, pretrained checkpoints or proprietary SDKs are vendored here.

- [COLMAP](https://github.com/colmap/colmap) and PyCOLMAP supply structure from motion, camera models and triangulation. See [COLMAP's license and third-party terms](https://github.com/colmap/colmap/blob/main/COPYING.txt). The multi-group experiment uses the incremental mapper and the global mapper originating in [GLOMAP](https://github.com/colmap/glomap).
- [gsplat](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) provides the rasterizer and MCMC strategy under [Apache-2.0](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/LICENSE), copyright 2025 Nerfstudio Team. This trainer calls its public Python APIs. The original [3D Gaussian Splatting paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) and [MCMC paper](https://3dgs-mcmc.github.io/) describe the core rendering and densification ideas.
- [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) by Lihe Yang and collaborators supplies the optional relative depth estimates. This experiment uses the Apache-2.0 Small checkpoint through [Transformers](https://github.com/huggingface/transformers). The weights download separately.
- [SPZ](https://github.com/nianticlabs/spz) defines the compact binary layout. The NumPy codec implements the version 3 subset. The worker reads centres, opacity and radii. See the [MIT notice](licenses/spz.txt) for Niantic Labs and Adobe.
- The optional phone solver uses [OpenCV](https://github.com/opencv/opencv), [Kornia](https://github.com/kornia/kornia), [ALIKED](https://github.com/Shiaoming/ALIKED) (BSD-3-Clause) and [LightGlue](https://github.com/cvg/LightGlue) (Apache-2.0 for the code and LightGlue weights). The explicit weights command downloads only ALIKED N16 and its LightGlue matcher, with pinned SHA-256 digests. Other feature extractors can have different terms.
- [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Pillow](https://python-pillow.org/) and [PyTorch](https://pytorch.org/) provide numerical, image and tensor operations. [FFmpeg](https://ffmpeg.org/) is an external tool for encoding the showcase. Building CUDA extensions also requires a compatible NVIDIA toolchain.
- The optional [Chisel adapter](https://docs.atlas.worldlabs.ai/inpainting) implements local file preparation for a documented World Labs Atlas interface. Service access and output use are governed by the [provider terms](https://docs.atlas.worldlabs.ai/terms-of-service). No credentials, uploads or inference calls are required to use this repository.
