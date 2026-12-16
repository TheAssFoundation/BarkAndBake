# Local model library and evaluation plan

Model Lab opens in **Create an asset**. [Install an optional image model](image-models.md#install) to generate a reference from a prompt, or import an existing still. **Accept Reference** opens the mesh workspace. With the native runtime configured, the mesh **Backend** menu defaults to **TRELLIS.2**, followed by **Hunyuan3D 2.1**, local checkpoints such as Hunyuan3D-2mini, and Pixal3D. Without the native runtime, it uses the configured Hunyuan worker. The comparison target is single-still or straight-alpha input, editable lossless PBR, sensible geometry, validated GLB/Blender/Unreal handoffs, and guarded operation on a Radeon RX 9070 XT (16 GB) with 64 GB system RAM.

## First local trials

All three alternatives completed textured generation on the test desktop. Mini also passed a separate shape-only run with ray-evidence downloads. KDE Plasma retained completion notices in history after the popup expired.

| Backend | Initial visual review | Sampled peak PCI VRAM | Worker RAM peak |
| --- | --- | ---: | ---: |
| Hunyuan3D-2mini | Promising differences in facial geometry; lettering remained poor. | — | — |
| Pixal3D Q8, 1024 field / 2048 atlas | Completed on the first try; poor match for the bundled robot reference. | 10,443 MiB | 10,969 MiB |
| TRELLIS.2 Q8, 512 field / 1024 atlas | Completed; produced a mailbox-like interpretation of the bundled robot. | 5,729 MiB | 4,851 MiB |

Native VRAM samples include the desktop; RAM peaks come from the worker cgroup. These are individual runs, so the measurements do not establish worst-case memory use, and the results do not establish a quality ranking.

## 4K trial presets and mesh checks

The two native menu entries request 1024 geometry and a 1024 PBR field with a **4096 × 4096 lossless atlas**. Pixal3D keeps its default camera and NAF. These presets use the same guard, so a job can still be refused or stopped if headroom is too low. Atlas size does not increase the resolution of the model's PBR field.

For each new native export, **Statistics → `mesh_topology`** reports open boundary edges, non-manifold edges, winding conflicts, collapsed or duplicate triangles, and whether the edge test passed. The check uses exact 3D positions so UV splits do not count as holes. It does not edit the asset or check for self-intersections or printability. Native GLBs have their own 1 GiB export limit, separate from the upload limit. Meshes with more than 2 million vertices or faces still have their geometry buffers validated, but skip the exact topology audit and Blender closing pass. They are saved at full resolution for download instead of being loaded in the browser's 3D viewer. **Generate shape** and **Generate textured** can differ: the native textured path runs an additional remesh before baking.

Both 4K textured exports completed on the built-in robot at seed 1234. Both had zero boundary edges, but neither passed the watertight edge test: TRELLIS.2 had 292 non-manifold edges and Pixal3D had 1,954. Both contained duplicate triangles. These results apply to that reference and seed.

TRELLIS.2 runs a 256-voxel CPU finishing pass with Blender (`blender` on `PATH`) for meshes within the audit budget. **Generate shape** opens the accepted closed GLB by default. **Generate textured** keeps the native 4K PBR GLB in **Appearance** and saves the closed, untextured GLB separately in **Geometry**. Use **Download geometry GLB** to get the saved geometry even when it is too large to preview. Format conversion and optional simplification are separate operations. If Blender is unavailable or the repair fails validation, the native mesh is retained. **Statistics → `geometry_finish`** records whether the closed export was accepted. The check covers edges, vertex connectivity, winding, and positive volume; it is not a slicer or self-intersection test.

Native progress is based on the CLI's actual stages and sampler steps, including coarse and refined geometry, PBR sampling, and UV baking. Percentages weight these stages and do not predict total run time. A stage without step counts stays at its last reported milestone until the CLI reports the next one.

Under **Advanced settings → TRELLIS.2 sampling steps**, choose any whole number from **12 to 64** for **Generate textured**. The default is **20**, and your browser remembers your last selection. The pinned runtime uses the same step count for geometry and PBR sampling, so both can change even at the same seed. The 1024 geometry and PBR field resolutions and the 4096 PNG atlas stay the same. **Generate shape** and Pixal3D keep using 12. The selected count appears in **Statistics**.

| Steps | Suggested use |
| --- | --- |
| 12 | Fast generation |
| 20 | Default |
| 28 | Higher-effort generation |
| 36 | Test detail retention |
| 48 | Look for diminishing returns |
| 64 | Test the upper sampling limit |

If a native job cannot start because VRAM is occupied, the error shows current free GPU memory, the worker and desktop budgets, and the largest visible GPU users when Linux exposes per-app estimates. If the preset exceeds total GPU memory with the reserve, the error reports that capacity limit instead.

## TRELLIS.2 Surface Detail experiments

Install the optional patched runtime and open **Advanced settings → TRELLIS.2 Surface Detail · Experimental** before choosing **Generate textured**. It defaults off and uses the same sampling slider, seed, 1024 geometry/PBR fields, and lossless 4K atlas as the standard run. The separate patched CLI runs only when this option is enabled.

- **Retain more geometry.** The quadric simplifier targets 450,000 faces instead of 300,000; Statistics reports the actual output count. A geometry-derived tangent-space normal map carries detail from the dense remeshed shell into the textured GLB. It does not infer normals from RGB.
- **Recover weak material samples.** Confident sparse PBR samples are kept. For weakly supported texels, the baker searches up to three field voxels for a similarly facing source triangle and tests that point and a half-voxel inside it. Sampling retains the decoder's RGB, metallic, roughness and alpha together. The xatlas pack also leaves more room between charts.
- **Audit the result.** Statistics lists direct, recovered, weak, and unresolved texels before the existing inpaint, plus normal projection misses. If xatlas fails, a valid fallback export is marked as such. The preset requires at least 14 GiB of admitted worker RAM and the usual GPU budget; actual RAM usage and running time vary.

A user reported visibly better detail without a noticeable slowdown. A saved pair with the same reference, seed and 20 sampling steps produced **276,748 → 407,684 faces** (+47%). Worker time was **15:00 → 16:12**, and peak worker RAM was **7.3 → 15.4 GiB** for that pair. The detailed export recovered about 3.5 million texels before inpainting. These are single-pair measurements.

TRELLIS.2's reference path uses DINOv3 at 512 and 1024, cascaded shape latents and a sparse PBR field guided by the shape decoder. The atlas cannot recreate detail the latent never captured. See the [official pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) and the [native port's dense-texture notes](https://github.com/pwilkin/trellis.cpp/issues/22). The v0.8.1 port's 1536 cascade can fall back to 1024 and the 1024 floor can exceed the requested token budget; sparse decoder streaming already exists. Qualify higher capture resolution separately against real peak RAM/VRAM rather than bumping the atlas or allowing silent fallback.

The native baker samples a 3D field rather than blending generated camera views, so Hunyuan's camera schedule and view re-paint are not direct ports. [Newer `trellis.cpp` multi-view conditioning](https://github.com/pwilkin/trellis.cpp/commit/a069eaeb7) accepts real views with known angles and changes inference cost. For single-image inputs the initial geometry experiment used ray depth and silhouette as diagnostics against the dense shell; an independently aligned reference is still needed before using rays to move contours. The separate experimental material reconstruction tab can already take an uploaded single-atlas GLB.

### Build and test the optional runtime

The [Surface Detail patch](../patches/trellis-v0.8.1-surface-detail.patch) applies to `trellis.cpp` v0.8.1 (`c0bed38c1578f7e36e3e50c8ff1e38fa0d47583f`). It backports the upstream [face target](https://github.com/pwilkin/trellis.cpp/commit/9abb07c68) and [normal map](https://github.com/pwilkin/trellis.cpp/commit/b5e1dd778) with their MIT notice. It uses the same GGUF weights.

```sh
# From the Bark & Bake checkout; example for RX 9070 XT with ROCm in /opt/rocm.
git clone --branch v0.8.1 --recurse-submodules https://github.com/pwilkin/trellis.cpp.git trellis-surface-detail
git -C trellis-surface-detail apply "$PWD/patches/trellis-v0.8.1-surface-detail.patch"
cmake -S trellis-surface-detail -B trellis-surface-detail/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DAMDGPU_TARGETS=gfx1201 -DTRELLIS_WEBP=OFF
cmake --build trellis-surface-detail/build --target trellis-cli
```

Pass `--trellis-detail-cli "$PWD/trellis-surface-detail/build/trellis-cli"` to the Model Lab launcher. Keep `--native-cli` pointing at the existing runtime for the standard paths.

The local tests built the ROCm CLI, passed the sparse PBR, tangent-frame and UV preset controls, and booted the frontend on a separate port without loading model weights. On a procedural engraved panel, CPU 4K replay recovered 3,653,266 target texels and recorded 1,747,524 still unresolved before inpaint. Both exports kept the same mesh, and the detail GLB checked with three embedded 4K PNGs. In a separate pair of CPU decimation runs from a 522,242-face panel, the 300k and 450k targets retained 298,628 and 428,408 faces. Five orthographic ray comparisons kept the panel silhouette and roughly halved depth RMSE against the dense source. These controls isolate the bake and decimation; they do not measure real-image capture quality or time on complex generated meshes.

## Direct3D-V3 (optional, experimental)

A fifth backend generates geometry with Direct3D-V3 1.1 at 512, 1024 or 1536 and paints it with the TRELLIS.2 PBR stage. It needs five more pinned files (11.5 GB) and its own `trellis.cpp` v0.9.1 build; the v0.8.1 and Surface Detail runtimes stay as they are. The [Direct3D-V3 guide](direct3d-v3.md) covers the download, the build, the settings, memory and an offline proof. It has not been measured on hardware yet, so TRELLIS.2 remains the default.

## Put your weights in `models/`

The repo provides the frontend and setup scripts. Obtain all weights and runtimes separately; see the [attribution and license inventory](application-licenses.md#separately-installed-models-and-runtimes). Initialize the local layout:

```sh
python3 -m scripts.setup_model_library --init
```

Use another path as the last argument to keep weights outside the checkout. The script creates directories only; `--verify` checks the [pinned file inventory](../scripts/model_files.json) with SHA-256. Without flags the checker only compares file sizes.

```text
models/
├── hunyuan3d-2mini/
│   └── hunyuan3d-dit-v2-mini/
│       ├── config.yaml
│       └── model.fp16.ckpt
└── native/
    ├── dinov3.gguf, ss_dec.gguf, shape_dec.gguf, tex_dec.gguf
    ├── ss_flow.gguf, shape_flow_512.gguf, tex_flow_512.gguf
    ├── shape_flow_1024.gguf, tex_flow_1024.gguf
    ├── pixal3d_naf.gguf, pixal3d_ss_flow.gguf
    ├── pixal3d_shape_flow_512.gguf, pixal3d_shape_flow_1024.gguf
    └── pixal3d_tex_flow_1024.gguf
```

1. **Mini:** obtain the pinned [standard single-view Hunyuan3D-2mini checkpoint pair](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6/hunyuan3d-dit-v2-mini).
2. **Shared + TRELLIS:** obtain the listed files from the pinned [`trellis2-gguf` Q8 set](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b/q8). Keep one copy of the shared encoder/decoders. The 1024 cascade uses both shape flows and the 1024 texture flow.
3. **Pixal:** obtain the four flow files and `pixal3d_naf.gguf` from the [pinned Pixal3D SV Q8 set](https://huggingface.co/raven38/pixal3d-sv-q8_0-v1/tree/46d399ac986f45a0d7f5b1ca5058614d8729a131). Remove the `_sv` suffix from the flow filenames for the pinned CLI. GGUF conversions, the shared vision encoder and the auxiliary checkpoints can have different terms; keep their notices with the weights.
4. **Optional neural background removal:** save [`q8/birefnet.gguf`](https://huggingface.co/ilintar/trellis2-gguf/blob/a57397bd3d351599d9729fc144b3f87c3f87d65b/q8/birefnet.gguf) as `models/native/birefnet.gguf` for both native engines. Its SHA-256 is `10c5dd4dcac904cf81c9a16180eb66f167dd52ab55867f54a44567b0b2babbc1`. This is separate from the required file inventory.

Use a separately built [ROCm `trellis-cli` v0.8.1](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1) for the native choices. Use the pinned ROCm build, not a resident server or an unmodified CUDA package. From the Model Lab checkout:

```sh
BARK_MODELS="$MODEL_LIBRARY" BARK_FRONTEND_PYTHON="$FRONTEND_PYTHON" \
  bash scripts/launch_model_lab.sh \
    --backend-root "$BACKEND_SOURCE" \
    --backend-python "$BACKEND_RUNTIME/bin/python" \
    --real-esrgan "$REALESRGAN_CHECKPOINT" \
    --native-cli "$TRELLIS_CLI"
```

Omit `BARK_MODELS` to use the checkout's `models/` folder. The script uses port **7872** and separate saves and state. [Backend setup](application-install.md) explains the worker and optional `--hf-modules-cache`. Choose a backend before generating. Choices are per request; changing the menu doesn't load a model or change a job already submitted.

Model Lab remembers your backend, generation settings, and export options in the current browser. If a saved backend or checkpoint is no longer available, it selects the current default. References, asset names, and open results are not part of these preferences.

## Add another compatible Hunyuan checkpoint

Place its real `config.yaml` and `model.fp16.ckpt` files in a single folder at either depth:

```text
models/
├── My single-view experiment/
│   ├── config.yaml
│   └── model.fp16.ckpt
└── Another-model-family/
    └── single-view-shape/
        ├── config.yaml
        └── model.fp16.ckpt
```

Click **Refresh models** and choose the folder under **Backend**. The main Hunyuan entry uses the worker's configured default path. The local Hunyuan route switches shape weights only; it uses the same Hunyuan 2.1 PBR paint worker. The app checks both files locally before each job; architecture compatibility is verified by the worker on load. Use checkpoint/config pairs from sources you trust. Symlink aliases and arbitrary uploads are excluded. The worker interprets `mv` anywhere in the model root as multi-view, so use library/model root names without that substring.

Keep Mini's original `config.yaml`. The app stages a worker-compatible config for the job. Mini's legacy `hy3dgen.shapegen` targets use the worker's `hy3dshape` imports, and the legacy DINOv2 encoder's fused SwiGLU tensors are split on load when required by the installed Transformers version. The original config and checkpoint stay intact.

The model change uses the existing disposable worker and the same RAM limits, desktop GPU budget, shared lease, and cleanup checks. Even with a separate port, keep heavyweight tests sequential. The worker records the resolved shape checkpoint path and the configured paint model in the generation report.

## Which models to try

| Priority | Model | Why it fits | Evidence and compatibility |
| --- | --- | --- | --- |
| Production control | [Hunyuan3D 2.1 / Paint PBR 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Keep the current result quality, recovery masks, 4K maps and Unreal handoff as the baseline. | Six matched runs on the RX 9070 XT peaked at **11,482–12,654 MiB graphics-inclusive VRAM** with the patched worker. Upstream's quoted texture-generation demand is **21 GB**, so use the installed patched worker. Already installed. |
| First in-app experiment | [Hunyuan3D-2mini, standard single-view](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/main/hunyuan3d-dit-v2-mini) | Test a smaller shape checkpoint while holding the familiar paint stage fixed. Good candidate for quick shape iteration on characters and props. | Its published FP16 checkpoint is **3.82 GB on disk** versus **7.37 GB** for the stock 2.1 shape file. That's download size, not peak VRAM or proof of better throughput. The tested checkpoint is standard Mini; Fast, Turbo and multi-view are separate variants. |
| First alternative engine | [Pixal3D](https://github.com/TencentARC/Pixal3D) via [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1) | Pixel-aligned conditioning is worth testing for lettering, surface detail, trim and other visible details that drift in single-view generation. | The native profile requests **1024 geometry / 1024 PBR field**, a **4096** lossless atlas, 12 steps, a 12,288 token budget, and the pinned port's default FOV. |
| Second alternative engine | [TRELLIS.2 4B](https://github.com/microsoft/TRELLIS.2) via [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1) | A different geometry and PBR representation to compare on thin pieces, complex topology and occlusions. | The official Python implementation calls for **24 GB NVIDIA VRAM**. The native preset requests **1024 geometry / 1024 PBR field**, a **4096** lossless atlas, and a 12,288 token budget. Textured jobs use 20 steps by default; shape-only jobs use 12. |
| Optional rough draft | [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) | Useful as a fast placeholder/proportions baseline if quality iteration is the bottleneck. | Upstream quotes about **6 GB VRAM** for one image and documents CUDA, CPU and experimental MPS. AMD GPU compatibility is unverified. It provides UV textures and material estimates and is not a substitute for the checked 4K PBR workflow. Separate runtime, adapter and license review. |

[UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0) is worth revisiting for geometry refinement if a deliberately selected coarse mesh needs another pass; it isn't a replacement for texture painting, and its CUDA-oriented setup and ROCm fit are unqualified.

The native adapter accepts ordinary stills as well as transparent references. It preserves usable alpha; otherwise it prefers the optional BiRefNet model and uses the built-in white-background threshold when that model is absent. A fully transparent input can be retried from any underlying RGB pixels. The generation report records the chosen background-removal method. An opaque sample was tested through BiRefNet and TRELLIS.2 shape generation on the RX 9070 XT.

The native adapter requires one measurable AMD GPU. It runs one ROCm CLI worker at a time under the same heavyweight lease as Hunyuan, with graph CPU fallback disabled. Before launch it checks the cgroup RAM ceiling and graphics-inclusive PCI VRAM; it samples VRAM during inference and stops on desktop-reserve breach. VRAM monitoring is sampled, not a hard allocator limit. The admission thresholds are conservative starting points, not measured capacity guarantees. It returns a shape GLB or textured GLB with checked embedded PNGs. Hunyuan's targeted recovery, Unreal bundle, and raw geometry for a textured native job are not part of that output. Hunyuan is still available for standalone post-processing; the material route can take an uploaded GLB, and the beta saved-asset route still requires the Hunyuan source OBJ and reference.

## What already moves between RAM and VRAM?

- **Installed Hunyuan:** automatic. The background-removal session and shape model are released before paint. DINO keeps only the reference embedding; the paint VAE and UNet take turns on the GPU. The diffusion and upscaler weights return to RAM between passes that reuse them, and are released before final atlas projection. The checkpoint picker uses that same policy.
- **Native Pixal3D and TRELLIS.2 (`trellis.cpp`):** weights load and release by stage. [The pinned CLI source](https://github.com/pwilkin/trellis.cpp/blob/v0.8.1/src/trellis_cli.cpp) does this for the encoder, flows, and decoders. The active flow's weights and GPU intermediates still have to fit. The [native Pixal3D notes](https://github.com/pwilkin/trellis.cpp/blob/v0.8.1/docs/pixal3d/README.md#naf) identify the 1024 texture stage as the memory peak and document a smaller `--max-tokens` profile for 16 GB devices. Qualify that separately because it can change detail.
- **Official Python runtimes:** [Pixal3D](https://github.com/TencentARC/Pixal3D#inference) has an explicit `--low_vram` setting and lowers its default resolution from 1536 to 1024 when enabled. [TRELLIS.2's Python pipeline](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) stages modules by default, but the official NVIDIA memory requirement still applies to that supported runtime.

Ollama's split of a model across GPU and CPU is runtime-specific. The frontend cannot apply it to unrelated engines. For a native trial, keep the built-in staging, check the worst stage against desktop-inclusive VRAM and the host reserve, and label any smaller-token or lower-resolution run explicitly. Treat a stage that cannot fit as a failed profile rather than silently switching the pipeline to CPU.

### Hunyuan paint limits and diagnostics

In **Advanced settings**, **Refresh paint limits** reads the selected adapter's AMDGPU VRAM counter and estimates the new worker's RAM ceiling. The same check also runs on page load and when the backend, extraction resolution or automatic-material option changes. Paint requires 8 GiB of allocator budget after the desktop and driver reserves. Once that requirement is met, system RAM determines the painted-triangle ceiling for the selected extraction resolution. Texture steps change runtime without increasing the batch size; the range still goes to 60.

If a saved triangle choice is above the live limit, the app keeps it and disables textured generation. **Use available triangle limit** is an explicit change. The worker rechecks HIP, physical-adapter VRAM and the cgroup RAM budget at admission, then rechecks VRAM after shape teardown before allocating paint. Work started by other applications can still consume headroom during inference; the existing reserves stay enforced.

The Statistics report records current and peak PyTorch memory, physical-adapter VRAM, worker RSS, cgroup anonymous/file memory, system RAM and swap at stage boundaries. If a textured Hunyuan worker fails before saving its output, the most recent trace is retained in `last-worker-memory.json` under the configured `--state-dir`, including when cleanup is still pending. The error shows the original generation failure and the cleanup status separately. After the shared lease verifies that the worker scope and adapter are clear, the same page can retry or reset.

## Smallest useful comparison

1. Reuse the same reviewed alpha and settings. First confirm that **Configured default** and the same installed 2.1 checkpoint opened through the picker both reach shape generation. Use a fixed seed and separate test saves.
2. Try the standard Mini on that same reference as **shape only**. Compare silhouette, hands/feet/accessories, thickness, triangles and failure/retry behavior from front, side and rear. Log wall time, peak graphics-inclusive VRAM, worker RAM, and cleanup. The same seed identifies a repeat within a model; different model architectures do not share the same initial latent.
3. Only paint candidates worth keeping. Compare **strict coverage, same-face recovery, targeted recovery, and unresolved before inpainting**, plus decoded PBR maps and Blender reimport. A larger atlas alone doesn't imply more authored texture detail.
4. Use the same source for Pixal3D and TRELLIS.2, but record their resolutions, camera, quantization, atlas settings, backend, device and seed as distinct profiles. Test varied subjects before considering either profile for production use.
