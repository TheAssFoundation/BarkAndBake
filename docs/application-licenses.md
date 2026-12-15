# Attribution, licenses, and distribution

The Bark & Bake contributors license the independent `bark_and_bake/` application, its tests, comparison utility, procedural artwork generator, supervisor and research utilities under [GPL-3.0-only](../LICENSES/GPL-3.0-only.txt), as marked by their SPDX headers. The [Assman turntable](../demo/assman/turntable.gif) is the project’s showcase from the [historical v0.001 release](https://github.com/TheAssFoundation/BarkAndBake/releases/tag/v0.001). The GPL notice for the application code is not a license grant for the showcase artwork.

## Frontend dependencies

| Dependency | License | Role |
| --- | --- | --- |
| [Gradio](https://github.com/gradio-app/gradio/blob/main/LICENSE) | Apache-2.0 | Web UI and 3D preview host; installed via pip |
| [FastAPI](https://github.com/fastapi/fastapi/blob/master/LICENSE) | MIT | ASGI mounting |
| [Uvicorn](https://github.com/encode/uvicorn/blob/master/LICENSE.md) | BSD-3-Clause | Loopback web server |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | HPND | Images and original procedural animation |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | BSD-3-Clause | Exact standalone reference preparation |
| [trimesh](https://github.com/mikedh/trimesh/blob/main/LICENSE.md) | MIT | Optional A/B comparator only |
| Python and systemd | System dependencies | Python standard library, systemd user scopes and kernel cgroups |

## Separately installed models and runtimes

| Upstream credit | License and notices | Use in Bark & Bake |
| --- | --- | --- |
| Tencent — Hunyuan3D 2.1 | [Tencent Hunyuan 3D 2.1 Community License Agreement](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) and [checkpoint notices](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main) | Hunyuan shape and 4K paint via a separately installed ROCm worker. The worker and its components retain their own notices. |
| TwelveNights (Eddie Zhou) — Hunyuan3D 2.1 ROCm port | [Upstream port and notices](https://github.com/TwelveNights/Hunyuan3D-2.1-rocm/tree/ad0d862e0e36726deba4f377f4c588a261de9707) | The separately installed Hunyuan worker builds on this port; Tencent’s terms continue to apply to its Hunyuan-derived components. |
| Tencent — Hunyuan3D-2mini | [Mini checkpoint license and NOTICE](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6) | Optional single-view shape weights. |
| Microsoft Research — TRELLIS.2 | [MIT code license](https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE) and [MIT model card](https://huggingface.co/microsoft/TRELLIS.2-4B#license) | Native TRELLIS.2 geometry and materials; its shared decoders also serve Pixal3D. |
| TencentARC — Pixal3D | [MIT code license](https://github.com/TencentARC/Pixal3D/blob/master/LICENSE) and [MIT model card](https://huggingface.co/TencentARC/Pixal3D) | Native Pixal3D geometry and materials. |
| Piotr Wilkin and contributors — `trellis.cpp` | [MIT license at v0.8.1](https://github.com/pwilkin/trellis.cpp/blob/v0.8.1/LICENSE) | Separate GGML/ROCm CLI that runs both native models. The optional [Surface Detail patch](../patches/trellis-v0.8.1-surface-detail.patch) includes its own MIT notice and upstream credits. |
| Meta — DINOv3 | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and [ViT-L/16 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | Shared image-conditioning weights (`dinov3.gguf`). The license imposes separate use restrictions, requires that redistributed copies and derivatives carry the agreement, and calls for acknowledgment in research publications. |
| DreamTech, Nanjing University, HKU and Oxford authors — Direct3D-V3 | [MIT code license](https://github.com/DreamTechAI/Direct3D-V3) and [1.1 weights](https://huggingface.co/wushuang98/Direct3D-V3-1.1), stated as MIT by the [GGUF conversion](https://huggingface.co/ilintar/direct3d-v3-gguf/tree/0098c0afd52522f233791882be67ba3f76dbeade) | Optional Direct3D-V3 geometry (`d3dv3_512.gguf`, `d3dv3_1024.gguf`, `d3dv3_1536.gguf`). The upstream pipeline's Qwen image step has a research-only license and is not used. |
| Meta — DINOv3 ViT-H/16+ | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md); converted from `timm/vit_huge_plus_patch16_dinov3.lvd1689m` | Image conditioning for Direct3D-V3 (`dinov3_vithplus.gguf`). The same conditions as the ViT-L file above apply. |
| Piotr Wilkin and contributors — `trellis.cpp` v0.9.1 | [MIT license at 6b9d57fb](https://github.com/pwilkin/trellis.cpp/blob/6b9d57fb556641497e5b1e09a4b6b021e9c551c5/LICENSE) | Separate ROCm CLI for the Direct3D-V3 backend. The optional [patch-scale report](../patches/trellis-v0.9.1-direct3d-report.patch) adds one log line. |
| BiRefNet contributors (`ZhengPeng7`) | [MIT license](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE) and [model card](https://huggingface.co/ZhengPeng7/BiRefNet) | Optional native `birefnet.gguf` background remover. The installed GGUF identifies `ZhengPeng7/BiRefNet` as its source. |
| Xintao Wang and contributors — Real-ESRGAN | [BSD-3-Clause software license](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) | Upscaler for the Hunyuan 4K paint workflow; see the checkpoint’s source release for its notices. |
| Blender contributors | [GNU GPL and Blender notices](https://github.com/blender/blender/blob/main/COPYING) | Separately installed Blender for geometry finishing and review. |

The [Model Lab guide](model-lab.md#put-your-weights-in-models) links the exact model snapshots. Credit **ilintar** for the [TRELLIS.2 GGUF conversion](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b), which also supplies the shared encoder and optional BiRefNet, and **raven38** for the [Pixal3D single-view Q8 conversion and per-file license index](https://huggingface.co/raven38/pixal3d-sv-q8_0-v1/blob/46d399ac986f45a0d7f5b1ca5058614d8729a131/LICENSE.md). Credit **ilintar** also for the [Direct3D-V3 GGUF conversion](https://huggingface.co/ilintar/direct3d-v3-gguf/tree/0098c0afd52522f233791882be67ba3f76dbeade) and for `shape_enc.gguf` in the [newer TRELLIS.2 snapshot](https://huggingface.co/ilintar/trellis2-gguf/tree/13808dd52c2b14c8aa4b132e6129cc4f6a2edb54); see the [Direct3D-V3 guide](direct3d-v3.md#terms). These combined weight sets are not uniformly MIT. Keep each upstream copyright, license, and required notice with any redistributed code or weights.

The frontend uses separately installed runtimes and weights. The respective upstream terms apply to those components. The frontend’s GPL notice does not automatically license a user’s reference art or generated assets.
