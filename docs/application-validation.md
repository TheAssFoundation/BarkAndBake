# Application parity validation

**Acceptance status: qualified for standalone frontend preview on the tested ROCm setup.** All three A/B pairs matched exactly. The repeated ROCm material projection, backend lifecycle, and end-to-end export and finishing checks passed. The production launcher remains in use.

## Baseline and locked cases

Arm A uses the existing patched frontend in a private snapshot of local baseline `713ae255bd4c284bfb2157e19e8edf763652bab8`, including its existing staged changes. The production launcher and installation were not changed. Both audit apps point to this same private backend snapshot. Observer hooks hash the prepared RGB and mask and record shape and paint latents on their existing sampling callbacks; the paint observer is separate from the research switch that uses fixed instead of adaptive recovery cameras. These hooks are private audit instrumentation, not a distributed patch or production change.

| Locked fixture | What it probes |
| --- | --- |
| Girl with a Pearl Earring | Painterly detail, head wrap, and rotation of a textured bust |
| Crested bird | Individual feather edges, silhouette complexity, and difficult rear coverage |
| Backlit portrait | Foreground isolation and reconstruction of low-contrast hair detail |

The original three images were verified against the pre-run SHA-256 manifest. The source filenames, hashes and audit files are retained privately. Both arms used the same cached revisions; SHA-256 was recorded for the shape checkpoint and config, paint network and encoder files, RealESRGAN, and the cached segmentation checkpoints.

Both audit interfaces use the same source, foreground-removal path, ROCm environment (PyTorch 2.10.0 + ROCm 7.0, Gradio 6.32.0, Transformers 5.24.1), 45 shape steps, CFG 5, octree 256, decode chunk request 8,000, 160,000 paint faces, 23 paint steps, up to 8 selected 768-pixel views, and lossless 4K atlas and adaptive recovery. Seed randomization is off and the requested seed is `1234` for each pair. Optional material reconstruction, Blender finishing, and contour/ray outputs are off as in production; separate tests are required to qualify the enabled routes. The same fullscreen request was supplied while the actual overlay was disabled in both arms for numerical and timing comparisons; this does not test fullscreen behavior.

The shared lease verifies resource reclamation between heavyweight requests. Ceilings based on instantaneous desktop headroom are recorded, rather than treated as identical nominal numbers. No desktop responsiveness claim follows from inference-only timings. The private audit holds the installation paths, model snapshots, exact settings and output files. `scripts.compare_app_outputs` compares numerical geometry, UVs, decoded maps/masks, resolved coverage, settings and captured latents, and preserves the separate runtime reports.

## Feature inventory and test scope

| Production feature | Independent route | Validation |
| --- | --- | --- |
| Still upload, sRGB RGB/alpha, optional background removal, exact key | Form plus shared standalone chromakey; unchanged backend background removal | Real key route, paired RGB/mask hashes, and CPU alpha handling |
| Shape-only, textured, defaults, fixed/random seed | Typed requests through same worker | Three exact A/B pairs and two consecutive shape jobs; random seed mapping covered on CPU |
| Adaptive coverage, lossless 4K PBR, strict/same-face/targeted masks | Existing engine unchanged | Exact decoded texture, geometry and mask comparisons |
| Appearance, geometry, resource and mesh statistics | Gradio Model3D, backend receipts, PCI and host counters | Model3D outputs and underlying files downloaded from the app; matched Blender views |
| Saved assets and names, formats and untextured simplification | Existing backend store, adapter result mapping, separate transform | Named saves, real exports and reimports, and textured download checks |
| Automatic/standalone material reconstruction and Unreal packs | Experimental backend operations; original has a separate download | Actual ten-view ROCm CLIPSeg and standalone reconstruction/package; automatic flag and separate original/reconstructed outputs covered by the adapter contract test |
| Blender finishing and duplicate correction | Beta backend operation | Retained a clean original; accepted removal of one injected exact duplicate with unchanged fixed-view renders |
| Contour and ray evidence | Existing optional backend capabilities; no production landmark/ray deformation | Route implemented, not a new quality claim |
| Progress, texturing animation and desktop notifications | Worker status and stage-owned backend; original generated dog loop | Worker progress observed on real jobs; original loop verified in Qt's offscreen fullscreen mode with Escape dismissal. Desktop notices were disabled for the A/B |
| NEW GENERATION, cancellation, recovery, multiple sessions | Controller owns page/job; shared lease and bound systemd scopes | Real concurrent-session and forced-exit probes plus CPU contract tests |
| Missing backend/model, systemd bus, low RAM/VRAM, no fallback | Explicit capability and path errors; backend safeguards unchanged | CPU path failures, real missing model/bus, and scoped RAM and graphics-inclusive VRAM admission |

## Results and acceptance

### Arm A — patched frontend

| Fixture | Raw vertices / triangles | Textured triangles on Blender reimport | Strict / same-face / targeted / unresolved | Engine / API time (s) |
| --- | ---: | ---: | --- | ---: |
| Girl with a Pearl Earring | 246,267 / 492,538 | 160,000 | 93.64% / 1.50% / 4.33% / 0.53% | 848.0 / 1,023.7 |
| Crested bird | 287,400 / 576,296 | 160,000 | 50.38% / 6.24% / 11.58% / 31.81% | 970.0 / 977.5 |
| Backlit portrait | 276,492 / 554,356 | 160,000 | 75.94% / 8.07% / 9.64% / 6.35% | 950.8 / 958.3 |

Each baseline report recorded a 4096×4096 atlas and the actual prepared RGB, alpha, shape latent, and three or four paint batches. Blender reimport did not require an exact-duplicate retry. The higher API time for the painting includes waiting for the preceding lease owner. Across these three runs, the measured peaks ranged from **31,398–32,340 MiB system RAM**, **21,793–27,484 MiB worker-cgroup RAM**, and **11,482–12,654 MiB graphics-inclusive VRAM**. Swap traffic varied by run: **19/554**, **30/77**, and **2/3 MiB** in/out respectively.

### Arm B — independent frontend

Arm A exited before the independent frontend started. Both frontends submitted all runs through their real Gradio APIs. Three of three pairs were identical across prepared RGB and mask hashes; initial shape and paint latent hashes (four, three, and three paint batches respectively); shape and texture settings; raw and painted geometry; UVs and embedded material wiring; decoded PNG maps and masks; and stable coverage and recovery fields. Each candidate reimported into Blender with all **160,000 textured triangles** without a duplicate retry and included two lossless 4096×4096 PNGs. Fixed-camera geometry reviewed at 0°, 45°, 90°, and 180° showed the same shape and pre-existing defects in each pair. The painting retained its head wrap and shoulder silhouette, the bird retained the same open feather edges and crested silhouette, and the backlit portrait retained the same fragmented hair detail.

Separate Blender reimports agreed on the complete mesh and material metadata. All **12** matched-lighting views (front, side, back and three-quarter for each case) were pixel-for-pixel identical. The rendered assets and diagnostic images remain private.

| Fixture | Engine A / B (s) | API wall A / B (s) | Peak system RAM A / B (MiB) | Peak graphics-inclusive VRAM A / B (MiB) | Peak worker RAM A / B (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Girl with a Pearl Earring | 848.0 / 867.0 | 1,023.7 / 874.7 | 31,954 / 33,504 | 11,482 / 11,539 | 21,793 / 23,710 |
| Crested bird | 970.0 / 975.6 | 977.5 / 983.2 | 32,340 / 31,787 | 12,654 / 12,137 | 25,823 / 22,237 |
| Backlit portrait | 950.8 / 947.4 | 958.3 / 954.8 | 31,398 / 31,853 | 11,597 / 12,010 | 27,484 / 25,098 |

Engine time changed by **−0.4% to +2.2%** across the three pairs. The painting’s baseline API wall time includes an earlier lease wait, so the wall-time difference does not measure frontend speed. In Arm B, swap traffic was **3/0**, **3/1**, and **2/0 MiB** in/out. The shared policy preserved the 512 MiB worker swap limit and a 9,588 MiB system reserve, but recalculated worker RAM ceilings and GPU allocator caps from instantaneous headroom. For example, the first worker RAM ceiling was **41,595 / 45,298 MiB** A/B and the allocator cap was **9,656 / 10,421 MiB**. The resource policy matched; the realized ceilings were not numerically identical. The output comparisons established determinism at these realized limits.

### Material regression and lifecycle

The actual cached ROCm CLIPSeg model ran all ten material views in a separate guarded worker: front, front-right, right, back-right, back, back-left, left, front-left, top, and bottom. The exact diagonal `x=672` regression, owned-pixel checks, and decoded GIF/still parity also passed. The supervisor verified cgroup RAM and PCI VRAM reclamation. This run exercises the backend projection regression; it does not by itself qualify the standalone reconstruction button or its Unreal package.

The connected independent Gradio server rejected a missing reference, confirmed a queued reset in the requesting browser session only, cancelled an active worker, and returned a clear failure after the test worker scope was force-killed. Both worker exits were followed by verified reclamation. The queued and active cancellations returned within 1.1 and 4.9 seconds respectively, including the test wait for their initial states.

After deliberate frontend SIGKILL, its bound worker stopped and startup recovered the abandoned output ledger in **8.8 s**. Two consecutive shape jobs saved their distinct names and survived resetting the page. Startup failed explicitly with an isolated, unavailable systemd user bus. An offline nonexistent model was refused without download or fallback. With a **6 GiB** worker RAM cap the **19 GiB** shape request was refused; inflating only the configured VRAM reserve refused admission before model load without filling the desktop GPU.

Saved GLBs were downloaded byte-for-byte through Gradio's normal component URLs. Direct HTTP reads of the raw store and private state returned **403**. One session could not export another session's selected result. The independent app simplified and reimported the untextured GLB/OBJ/PLY/STL at **40,000 triangles** each. The textured GLB export was a byte-for-byte copy; the textured OBJ ZIP included its MTL and 4K color map and reimported with **160,000 triangles**. The standalone material route returned a reconstructed GLB, six Unreal texture maps, ten masks, and a report. A real three-view Blender review retained the already clean result. The Beta cleanup accepted removal of one injected duplicate from a private copy and returned six before/after views and a separate candidate GLB. A fullscreen Qt probe with the independently generated GIF observed animation and verified Escape dismissal without opening a window on the live desktop.

### Frontend overhead and desktop responsiveness

With both frontends idle in separately guarded scopes, the patched frontend used **1,147 MiB RSS** with AMDGPU render/KFD descriptors. The independent frontend used **158 MiB RSS** without GPU descriptors, about **86% less**. Each frontend's twenty local configuration requests had a median latency of **5.35 ms** (A) and **5.50 ms** (B). The independent app also passed its CPU suite in a clean Python 3.11 environment without Torch installed. Its saved browser toggle survived a fresh page after restart.

In separate post-A/B material jobs on the same copied 4K asset, KWin D-Bus ping remained responsive for all **19** samples per arm. Both medians were **5.53 ms**; p95 was **6.25 ms** (A) and **6.00 ms** (B). These are compositor event-loop round trips during 4K material reconstruction, not input-to-display latency or measurements during the six full generations.

The two arms used separate private save directories. The user's unrelated interrupted production job is excluded.
