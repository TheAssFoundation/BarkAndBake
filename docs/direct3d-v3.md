# Direct3D-V3 on your own GPU (experimental)

This backend generates geometry with **Direct3D-V3 1.1** and paints it with the **TRELLIS.2 PBR** stage you already have. Both run through a separately built `trellis.cpp` v0.9.1 on ROCm. After the one-time setup, generation and export use no network, no account and no credits.

**Status:** the adapter, runner, setup and proof scripts pass their tests against a stand-in runtime, and a CPU build of the pinned runtime accepts the app's exact command lines up to the first weight file. **Nothing here has run on an RX 9070 XT yet.** The memory estimates are unmeasured, and so are speed and visual quality. Run the [offline proof](#prove-it-offline) before relying on it. TRELLIS.2 stays the default backend until a comparison says otherwise.

## Why not Meshy 7

Meshy 7 has no downloadable weights; it runs on Meshy's servers. This backend is the open-weight alternative. No Meshy code, key or network call is part of it.

## What runs

| Stage | Engine | Output |
| --- | --- | --- |
| Reference matte | Input alpha, BiRefNet if installed, or the threshold matte | — |
| Coarse shell | TRELLIS.2 at 512 (`dinov3`, `ss_flow`, `ss_dec`, `shape_flow_512`, `shape_dec`) | In memory |
| Geometry | Direct3D-V3 1.1 cascade: 512, then 1024, then 1536, one 3 GB stage model at a time | `white_mesh.glb`, the dense mesh, unsimplified |
| Paint | TRELLIS.2 PBR field on that dense mesh (`shape_enc`, `tex_flow_512` or `_1024`, `tex_dec`) | `textured_mesh.glb` with a 4096 lossless atlas |

Geometry and paint are two processes. The dense mesh is checked and written to disk before painting starts, so a failed or cancelled paint keeps the finished shape.

The upstream Qwen image-enhancement step is not used. It carries a research-only license, and the runtime here has no such step.

## Terms

These are the terms the upstream pages state. Read them yourself before any commercial use; this is not legal advice.

| Component | Stated terms | Source |
| --- | --- | --- |
| Direct3D-V3 code | MIT | [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) |
| Direct3D-V3 1.1 weights, converted to GGUF | MIT, per the conversion's card | [ilintar/direct3d-v3-gguf](https://huggingface.co/ilintar/direct3d-v3-gguf/tree/0098c0afd52522f233791882be67ba3f76dbeade), from [wushuang98/Direct3D-V3-1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) |
| DINOv3 ViT-H/16+ encoder (`dinov3_vithplus.gguf`) | [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). It restricts some uses, requires that copies and derivatives carry the agreement, and asks for acknowledgment in publications. | Converted from `timm/vit_huge_plus_patch16_dinov3.lvd1689m` |
| `shape_enc.gguf` | TRELLIS.2 is MIT; the conversion repository is labelled "other, see source model" | [ilintar/trellis2-gguf](https://huggingface.co/ilintar/trellis2-gguf/tree/13808dd52c2b14c8aa4b132e6129cc4f6a2edb54) |
| `trellis.cpp` v0.9.1 | MIT | [pwilkin/trellis.cpp at 6b9d57fb](https://github.com/pwilkin/trellis.cpp/tree/6b9d57fb556641497e5b1e09a4b6b021e9c551c5) |

Weights stay in your model library, outside the app and outside this repository.

## Set up once

These three steps are the only ones that use the network.

**1. Download the pinned files** into your model library's `native/` folder:

```sh
"$FRONTEND_PYTHON" -m scripts.setup_direct3d "$MODEL_LIBRARY" --download
```

Without `--download` the command only reports what is missing. Each file is fetched from a pinned revision, resumed if interrupted, and published only after its SHA-256 matches [`scripts/model_files_direct3d.json`](../scripts/model_files_direct3d.json). `--resolution 1024` skips the 1536 stage file.

| File | Bytes | Needed from |
| --- | ---: | --- |
| `dinov3_vithplus.gguf` | 1,682,365,792 | 512 |
| `d3dv3_512.gguf` | 3,043,352,992 | 512 |
| `d3dv3_1024.gguf` | 3,043,352,992 | 1024 |
| `d3dv3_1536.gguf` | 3,043,352,992 | 1536 |
| `shape_enc.gguf` | 709,034,016 | Textured jobs |

That is 11.5 GB in total. The setup then reads each Direct3D-V3 header and refuses anything but the 1.1 layout (22 transformer blocks, decoder width 4) at the right resolution. `python -m scripts.setup_model_library "$MODEL_LIBRARY" --profile direct3d` checks the five files on their own (add `--verify` for SHA-256); the standard check ignores them, so an existing library still verifies.

**2. Build the runtime** next to the existing ones:

```sh
bash scripts/build_direct3d_cli.sh
```

It clones `trellis.cpp` at commit `6b9d57fb556641497e5b1e09a4b6b021e9c551c5`, builds `trellis-cli` with ROCm for `gfx1201`, and installs it with its ggml libraries in `~/.local/opt/bark-and-bake-native-rocm-v0.9.1-direct3d/`. The v0.8.1 and Surface Detail builds are not touched. `--help` lists the overrides.

The build applies [one small patch](../patches/trellis-v0.9.1-direct3d-report.patch) that prints how far the runtime shrank the subject to fit the patch budget. Without it (`BARK_DIRECT3D_NO_PATCH=1`) the app estimates that figure and labels it as an estimate.

**3. Restart Bark & Bake.** `scripts/launch_model_lab.sh` adds `--direct3d-cli` when that runtime exists; set `BARK_DIRECT3D_CLI` for another path. If the runtime is missing or too old, the app starts without this backend and says so in its log.

## Use it

Choose **Direct3D-V3 1.1 + TRELLIS.2 PBR · ROCm (experimental)** under **Backend**. Its settings appear under the asset name.

| Setting | Default | What it does |
| --- | --- | --- |
| Geometry resolution | 1024 | 512, 1024 or 1536. Each step up runs one more stage after the one below it. |
| Patch budget | 60,000 | Surface patches a stage may process. See below. |
| Direct3D-V3 steps and guidance | 15 and 4.0 | The published recipe. The port's own defaults are 10 and 7.0. |
| TRELLIS.2 steps | 20 | For the coarse shell and the PBR pass. |
| PBR field resolution | 1024 | 512 or 1024, baked into a 4096 atlas. 8K is not offered. |
| Textured mesh triangles | 300,000 | Simplification target for the textured mesh only. |
| Normal map | On | Bakes the dense surface into the lighter textured mesh. |
| Reuse a saved shape | — | Paints saved Direct3D-V3 geometry from its own saved reference. |
| Geometry reference | — | Optional normal map or clay render of the same view, for geometry only. |

Seed 0 is refused because the runtime treats it as "random". Use **Randomize seed** or a seed from 1.

**The patch budget decides real detail.** When a subject needs more patches than the budget, the runtime shrinks the subject until it fits, so a 1024 or 1536 stage can deliver less than its nominal resolution. The port's default budget is 20,000; the model's own pipeline uses 180,000. The app passes your budget explicitly, records every stage's patch count, and marks a budget-limited stage with its effective resolution in the status line and in **Statistics**. A higher budget needs more VRAM.

The pinned runtime's own patch-fitting code, run on the CPU for one closed test surface that needs 20,126 patches at 512, gave:

| Patch budget | 1024 stage | 1536 stage |
| ---: | --- | --- |
| 20,000 | shrunk to 0.49, about 502 | shrunk to 0.33, about 503 |
| 60,000 | shrunk to 0.85, about 872 | shrunk to 0.56, about 866 |
| 120,000 | full | shrunk to 0.80, about 1,231 |
| 180,000 | full | shrunk to 0.98, about 1,505 |

So at the port's default every stage delivers about 512, and at 60,000 a 1536 run adds nothing over 1024 for a subject like this. Choose 1536 only with a budget well above what 1024 needs. A budget far below the need also costs time: the runtime shrinks in 1% steps on the CPU before each stage. Other subjects need more or fewer patches; the report shows the real counts for yours.

**What you get.** `white_mesh.glb` is the dense mesh exactly as the runtime wrote it, before any simplification or repair. **Geometry** shows `geometry_preview.glb`, a simplified copy for the viewer; the download is the dense file. A textured job adds `textured_mesh.glb`: the runtime remeshes a copy of the dense surface, simplifies it to the triangle target and bakes the maps onto it. The report says how many tiny floaters it dropped and small holes it filled in that copy. The runtime's own logs are saved as `direct3d_geometry.log` and `direct3d_paint.log`.

**What is checked.** Before a worker starts, the app refuses missing files and any Direct3D-V3 file that is not the 1.1 layout. After each stage it compares the runtime's log with the request: stages run, layout, patch budget, steps, seed, PBR field, atlas, triangle target and normal map. Any difference fails the job; nothing is lowered or swapped silently. A CPU-only runtime build is refused. The report keeps geometry resolution, PBR field resolution and atlas size as separate values, with the runtime's commit.

**If painting fails or is cancelled,** the finished geometry is saved as a shape asset. Pick it under **Reuse a saved Direct3D-V3 shape** and click **Generate textured** to paint it without generating geometry again.

## Memory

One heavy worker runs at a time under the same lease, cgroup limits and 2,048 MiB desktop VRAM reserve as the other backends. A job that would cross the reserve is stopped and names the stage.

The runtime keeps one stage model on the GPU, runs one transformer block at a time, and parks activations in system RAM. Admission asks for:

| | Estimate |
| --- | --- |
| VRAM, geometry | The larger of 6,144 MiB and 3,600 MiB + 87 KiB per budgeted patch: 8,698 MiB at 60,000. |
| VRAM, paint | 9,216 MiB at a 1024 field, 8,192 MiB at 512 |
| System RAM | 12, 16 or 24 GiB for 512, 1024 or 1536, plus 1 MiB per 16 budgeted patches, plus 2 GiB for a textured job above 512 |

ROCm pins its memory in VRAM and cannot spill into system memory, so the patch budget slider stops at the largest budget the VRAM free at that moment admits. It is measured when the page loads and when you choose the backend.

These are estimates, not measurements. Once the proof has measured a stage, set `BARK_DIRECT3D_KIB_PER_PATCH` in the launch environment to the measured value to admit larger budgets.

## Prove it offline

The proof starts its own copy of the app on another port, with its own saves and state, inside a network namespace that has only loopback. The app, its supervisor and every worker inherit that namespace. It then drives the app through the app's own local API.

```sh
cd "$CHECKOUT"
"$FRONTEND_PYTHON" -m scripts.prove_direct3d \
  --reference /path/to/reference.png --out ~/direct3d-proof --models "$MODEL_LIBRARY" \
  -- bash /path/to/your/launcher.sh
```

Everything after `--` is your usual launch command. Close other GPU-heavy apps first. The default run:

1. Geometry only at 512.
2. Cancel during geometry, then check that the worker, its scope and its job folder are gone.
3. Textured at 1024 with a 4096 atlas.
4. Cancel during painting and check that the finished shape was saved.
5. Restart the app, reopen the textured asset, and paint the saved shape without geometry.
6. In a third instance with one weight file hidden and no spare VRAM, confirm both refusals.

`--resolutions 512 1024 1536` adds 1536. It is attempted only when the 1024 run passed, was not already limited by the patch budget, and left at least 1,024 MiB of measured headroom; pair it with a higher `--budget`. `--ladder` raises the patch budget in steps of 20,000 while measured VRAM allows. `--baseline` runs TRELLIS.2 and Surface Detail on the same reference and seed. `--renders` saves front, side and rear clay and textured stills with Blender.

`report.md` and `report.json` in the output folder record the namespace and what it could reach, each command, the runtime commit and device, every stage with its patch count, time, peak VRAM with the desktop included and peak worker RAM, triangle counts, and the GLB paths. Visual wins and regressions are yours to judge from the GLBs and stills.

The proof needs unprivileged user namespaces. `--skip-offline` runs without the namespace, and the report then says so.

## Not verified yet

- Any run on the RX 9070 XT: speed, peak memory, and whether ROCm and the supervisor work inside the proof's namespace.
- The download itself and the ROCm build. The downloader was tested against a local stand-in server and the build script against a CPU build of the same commit.
- The VRAM and RAM estimates above.
- 1536 on 16 GB, and which patch budget the card holds at 1024.
- Visual quality against TRELLIS.2 Surface Detail or a paid service.
- The Blender still renderer in `scripts/render_asset_views.py`.
- A separate texture-detail pass and SUPRA-Tex. Only the standard TRELLIS.2 bake is wired in.
