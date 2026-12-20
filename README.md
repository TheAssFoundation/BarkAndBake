# Bark & Bake

**Go from a text prompt to a textured 3D asset, locally.**

Bark & Bake is a **local, bring-your-own-model asset workspace** for AMD GPUs on Linux with ROCm. Generate a reference image with an installed image model or import one you already have. Then use TRELLIS.2, Pixal3D, or Hunyuan3D to generate, preview, and export a mesh with **4K PBR textures**. Choose the image and mesh models independently.

[Set up Model Lab](docs/model-lab.md#put-your-weights-in-models) · [Image model setup and compatibility](docs/image-models.md) · [Try the frontend without models](#try-the-preview)

## Dedicated to the Creation of Assman

This project was originally undertaken to bring Assman to life for the upcoming Ballwood game. What began as an attempt to generate a sufficiently detailed pair of heroic buttocks evolved into a comprehensive effort to improve local 3D inference, memory efficiency, texture fidelity and ROCm compatibility.

The Linux community gets a better inference pipeline because one developer refused to settle for inferior ass quality.

**Built for Assman. Improved for everyone.**

<p align="center">
  <img src="demo/assman/turntable.gif" width="448" alt="A twelve-second, 360-degree studio turntable of the finalized Assman character">
</p>

**Assman** is the official demonstration: generated with Hunyuan3D and finished with additional agent-assisted Blender refinement. The shag eyebrows, torn spandex, trim, and final material assignments include authored work. The final model is not a raw model output. The [original demo archive](https://github.com/TheAssFoundation/BarkAndBake/releases/tag/v0.001) contains the GLB, Blender source, comparison image, and Unreal import guide under `demo/assman/`, plus the interactive viewer under `demo/viewer/`.

## Model Lab: prompt to PNG to GLB

1. **Create a reference.** In **Create an asset**, select an installed image backend such as Z-Image Base or FLUX.2 Klein 4B Base, enter a prompt, and click **Generate Reference**. Or choose **Import an existing image** to start from a still or transparent PNG.
2. **Review the image.** Inspect it, revise the prompt or regenerate, then choose **Accept Reference**. **Save Reference** saves the original PNG with its generation settings. Accepting the image opens the mesh workspace in the same app.
3. **Build the mesh.** Choose a mesh **Backend** and click **Generate textured**, or choose **Generate shape** for geometry only. Mesh generation starts only after you click it. Usable alpha is preserved or the background is removed according to the backend settings.
4. **Inspect and export.** Rotate the result in **Appearance** and download the **Original textured GLB**. Completed assets can be reopened from **Saved assets**, and their reports include reference provenance.

| Backend | Generation workflow |
| --- | --- |
| **TRELLIS.2 Q8** · experimental | Native ROCm shape and PBR bake. Textured jobs support 12–64 steps (default 20) and an optional [Surface Detail preset](docs/model-lab.md#trellis2-surface-detail-experiments). |
| **Hunyuan3D 2.1** | Hunyuan shape and 4K PBR paint via the compatible ROCm worker. |
| **Hunyuan3D-2mini** | Mini geometry with the Hunyuan3D 2.1 paint stage. |
| **Pixal3D Q8** · experimental | Native ROCm shape and PBR bake with 1024 geometry and material sampling and a 4K atlas, like TRELLIS.2. |
| **Direct3D-V3 1.1** · experimental | Optional. Native ROCm geometry at 512, 1024 or 1536, painted by the TRELLIS.2 PBR stage. Keeps the dense mesh and can repaint a saved shape. See the [Direct3D-V3 guide](docs/direct3d-v3.md); it has not been measured on hardware yet. |

- **Follow the job:** Native runs show live stages and sampler steps. You can cancel your own job and get a desktop notification when generation finishes.
- **See what is using memory:** The worker checks available RAM and VRAM before inference. When an otherwise viable native job is blocked by occupied VRAM, the error shows the shortfall and the largest GPU users Linux can identify.
- **Get a separate closed mesh from TRELLIS.2:** With Blender installed, an automatic finishing pass publishes a geometry-only GLB under **Geometry** when validation passes. The native 4K bake stays under **Appearance**. See **Statistics** for the geometry checks and finishing status.

**Bring your own weights and runtimes.** The [Model Lab guide](docs/model-lab.md) covers pinned downloads, checksums, and how to launch the app at <http://127.0.0.1:7872>. The current native setup uses the pinned ROCm `trellis-cli` alongside the compatible Hunyuan worker. The frontend ships without model weights or inference runtimes; see the [model and runtime notices](docs/application-licenses.md#separately-installed-models-and-runtimes).

On a **Radeon RX 9070 XT with 16 GB VRAM**, all four mesh choices completed textured runs and Z-Image Base and FLUX.2 Klein 4B Base generated reference PNGs. The reference review and handoff to the mesh worker were also checked with test workers. See the [image validation notes](docs/image-models.md#controlled-comparison-and-workstation-results) and [mesh testing notes](docs/model-lab.md#first-local-trials) for the exact settings and scope.

## Independent application preview

The independently authored Gradio frontend also runs without Torch, ROCm, or model weights for reference preparation and saved-asset inspection. The earlier Hunyuan3D validation used a separately installed **Bark & Bake-compatible** ROCm worker through its version-1 protocol. Generation through that adapter requires the compatible worker described in the [installation guide](docs/application-install.md).

On the tested ROCm setup, **all 3 paired end-to-end production runs (6 total)** matched exactly on prepared RGB/alpha, initial shape and paint latent hashes, raw and painted geometry, UVs, decoded material maps/masks, and resolved texture coverage. **All 12 matched Blender comparison views were pixel-identical.** This validates frontend equivalence for the three tested configurations, **not** every optional experimental capability or every input.

### Try the preview

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m bark_and_bake
```

Open <http://127.0.0.1:7862>. Generation controls are disabled in this model-free preview. For multi-model generation, use the [Model Lab setup](docs/model-lab.md#put-your-weights-in-models). For implementation details, see [architecture](docs/application-architecture.md), [backend interface](docs/backend-interface.md), [A/B validation](docs/application-validation.md), and [licenses](docs/application-licenses.md).

### Verified A/B texture coverage (November 30, 2026)

Both frontends produced the same coverage over occupied UV texels. **After recovery** includes strict projection plus the two non-overlapping recovery passes. Any later inpainting is excluded from measured coverage.

| Reference | Strict projection | Same-face added | Targeted-view added | After recovery | Unresolved before inpainting |
| --- | ---: | ---: | ---: | ---: | ---: |
| Girl with a Pearl Earring | 93.64% | 1.50 pp | 4.33 pp | 99.47% | 0.53% |
| Crested bird | 50.38% | 6.24 pp | 11.58 pp | 68.19% | 31.81% |
| Backlit portrait | 75.94% | 8.07 pp | 9.64 pp | 93.65% | 6.35% |

All six exports contained lossless **4096 × 4096** textures and reimported in Blender with **160,000 textured triangles** each. The bird's larger unresolved region appeared in both frontends. These percentages are asset-specific; see the [coverage breakdown](docs/application-validation.md#4k-uv-coverage-both-frontends) for the rounding convention.

**Frontend overhead and checks:** Idle RSS was **158 MiB** for the independent frontend versus **1,147 MiB** for the patched frontend (about **86% less**). At the time of the A/B, the independent frontend passed **13 CPU tests** locally and in GitHub Actions without Torch. Cancellation, forced worker termination, resource admission, recovery, export, and ten-view ROCm CLIPSeg projection regression were exercised. The measured engine time varied by −0.4% to +2.2% across matched pairs; no inference-speed improvement is claimed. The production launcher was not changed. Refer to the [validation report](docs/application-validation.md) for exact conditions and caveats.

**Validation scope:** Standalone material reconstruction and Blender finishing passed separate end-to-end checks. The automatic reconstruction flag and output mapping were tested separately on CPU; the six A/B generations had optional reconstruction disabled. Landmark/ray-driven geometry deformation remains experimental and has **not** demonstrated successful correction of real generated meshes.

## How to use the tool

Most references can go straight into Model Lab. For more control over the cutout, use a reviewed straight-alpha PNG or run **Prepare alpha / green key** on an even `#00FF00` background. Keep the whole subject in frame, including small parts and accessory tips.

The optional CPU-only command-line helper does the same exact green key or preserves an existing matte:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy Pillow scipy
.venv/bin/python -m scripts.prepare_reference_key source.png clean-reference.png
```

Upload `clean-reference.png` and inspect the result from multiple angles. If the in-app green key cannot make a usable matte, the workspace passes the image on for automatic background removal during generation.

## Reference images for Hunyuan 3D 2.1

Research findings (November 2026): prepare one complete subject in a lossless sRGB PNG with reviewed straight alpha. Keep native RGB, readable structural boundaries, separated limbs and accessories, and roughly 8–12% source composition margin per side. Use a moderate three-quarter view when it reveals important surfaces, broad neutral lighting and modest modeling shadows. Avoid extreme foreshortening, clipped parts, background clutter, cast shadows and unnecessary lettering. For planar objects, validate thickness independently.

The stock shape processor crops the alpha bounding box, centers the subject and composites onto white. Retain default border_ratio=.15 (approximately 15% total blank allowance, not per side), RGB and CFG 5 as experimental baselines. The pinned DINOv2-family conditioner consumes 518×518 RGB, not alpha as a preservation mask. Native alpha is preferred; green is a matte extraction aid, not a model conditioning preference.

### Exact chromakey recipe

Generate an even saturated sRGB #00FF00 background (RGB 0,255,0), without gradient, floor, fog, shadows or spill. Prefer native alpha or an authored matte for green/turquoise or translucent subjects. Select a still from animations.

[`scripts/prepare_reference_key.py`](scripts/prepare_reference_key.py) applies EXIF orientation and preserves nonopaque native alpha. For opaque green-screen images, let `d = G − max(R,B)`. Remove 4-connected strong backing reached from the border (`G >= 185`, `d >= 110`, `R <= 80`, `B <= 80`); reject if there is no seed or backing is under 3% of the frame. Within two 4-connected dilation steps, feather pixels with `G >= 115`, `d > 22`, `R < 155`, `B < 155` using `alpha = round(255 × clamp((110 − d)/88, 0, 1))`. Despill partial-alpha pixels by removing the fraction `(1 − alpha/255)` of positive green excess. Preserve opaque RGB; fill fully transparent RGB from the nearest pixel with `alpha >= 128`. Review enclosed holes manually.

### Evidence and limits

Matte IoU against saved mattes: ShrinkGem 99.87%, Assman 2.0 99.45%, Armored Chihuahua 99.25%, ChiKaren 99.16%. These are matte agreement scores, not 3D accuracy. Two matched-seed Chihuahua tests preserved four legs with complete framing; clipped inputs produced volumetric busts, so clipping alone does not explain the original flat failure. No universal best camera, padding override or contrast transform has been established. Inspect raw clay from multiple angles before painting. Single-view hidden geometry remains ambiguous.

Local landmark correction reduced known damaged-mesh held-out 3D RMSE by 54.6%, but did not improve independent landmarks on real saved meshes. Sparse ray filtering improved AO buffers without outperforming dense rays on geometry. Both remain experimental. The separate worker used in the A/B has the diagonal material projection fix; all ten ROCm CLIPSeg views passed on retest. The historical `v0.001` release predates the independent preview.

## Research and source

- [Reference preparation and Tencent renderer audit](docs/reference-preparation.md)
- [Vision-assisted landmark correspondence](docs/landmark-vision.md) and [landmark, ray, and material experiments](docs/landmark-ray-correction.md)
- [Landmark proposal code](scripts/landmark_vision.py), [analytical ray reconstruction](tools/ray_reconstruction.py), and the [standalone Linux supervisor](docs/supervisor.md)

## Attribution and licensing

- **Bark & Bake contributors:** The independently authored source is [GPL-3.0-only](LICENSES/GPL-3.0-only.txt), as marked by its SPDX headers. The Assman turntable is part of the historical showcase.
- **Tencent Hunyuan:** [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) ([technical report](https://arxiv.org/abs/2506.15442)) and [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) use their respective Tencent Hunyuan community licenses.
- **Microsoft Research, TencentARC, and Piotr Wilkin:** [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [Pixal3D](https://github.com/TencentARC/Pixal3D) release their original code and checkpoints under MIT. The native ROCm adapter uses Wilkin’s [MIT-licensed `trellis.cpp`](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1).
- **DreamTech and the Direct3D-V3 authors:** the optional [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) backend uses their MIT-licensed code and 1.1 weights through a separate `trellis.cpp` v0.9.1 build. Its DINOv3 ViT-H/16+ encoder falls under Meta’s DINOv3 License.
- **Meta and the BiRefNet contributors:** The native image encoder uses [Meta’s DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), while the optional [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) matte model uses MIT. A GGUF conversion retains the original checkpoint’s terms.

The [full attribution and license inventory](docs/application-licenses.md) credits the GGUF converters and links to upstream notices. The inference backends and weights are obtained separately.

## GitHub metrics

[![TheAssFoundation GitHub metrics](https://raw.githubusercontent.com/TheAssFoundation/ass-reconnect/refs/heads/metrics/metrics.svg)](https://github.com/TheAssFoundation)
