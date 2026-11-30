# Application parity validation

**Acceptance status: not qualified to replace the production launcher.** The implementation and CPU tests are separate evidence from the three required ROCm A/B pairs and the full application lifecycle checks. No evaluation results or private assets are published with this branch.

## Baseline and locked cases

Arm A uses the existing patched frontend in a private snapshot of local baseline `713ae255bd4c284bfb2157e19e8edf763652bab8`, including its existing staged changes. The production launcher and installation were not changed. Both audit apps point to this same private backend snapshot. Observer hooks hash the prepared RGB and mask and record shape and paint latents on their existing sampling callbacks; the paint observer is separate from the research switch that uses fixed instead of adaptive recovery cameras. These hooks are private audit instrumentation, not a distributed patch or production change.

| Locked fixture | Source basename | SHA-256 before either arm |
| --- | --- | --- |
| Complex painting | `1665_Girl_with_a_Pearl_Earring.webp` | `aad13f2fde88b2bb9d8364c69956dfae8815b6b56bac82b17c43d3c87fcadc24` |
| Fine animal structure | `w=960 (1).avif` | `f1523f5e8774acc108c4c91ca8a9980f535d301ac0d024d7fef8198adf04f1d1` |
| Difficult contrast/isolation | `360_F_1481241349_VxoDBBwpEuY9qaPQT3PW44NW8SafgQU6.jpg` | `e05ccd33d53c23690dc0570114848e579a227dd3eb292bda4b2ad5219698f6e3` |

Both audit interfaces use the same source, foreground-removal path, ROCm environment (PyTorch 2.10.0 + ROCm 7.0, Gradio 6.32.0, Transformers 5.24.1), 45 shape steps, CFG 5, octree 256, decode chunk request 8,000, 160,000 paint faces, 23 paint steps, up to 8 selected 768-pixel views, and lossless 4K atlas and adaptive recovery. Seed randomization is off and the requested seed is `1234` for each pair. Optional material reconstruction, Blender finishing, and contour/ray outputs are off as in production; separate tests are required to qualify the enabled routes. The same fullscreen request was supplied while the actual overlay was disabled in both arms for numerical and timing comparisons; this does not test fullscreen behavior.

The shared lease verifies resource reclamation between heavyweight requests. Ceilings based on instantaneous desktop headroom are recorded, rather than treated as identical nominal numbers. No desktop responsiveness claim follows from inference-only timings. The private audit holds the installation paths, model snapshots, exact settings and output files. `scripts.compare_app_outputs` compares numerical geometry, UVs, decoded maps/masks, resolved coverage, settings and captured latents, and preserves the separate runtime reports.

## Feature inventory and test scope

| Production feature | Independent route | Validation |
| --- | --- | --- |
| Still upload, sRGB RGB/alpha, optional background removal, exact key | Form plus shared standalone chromakey; unchanged backend background removal | CPU key/alpha tests; paired backend generation required |
| Shape-only, textured, defaults, fixed/random seed | Typed requests through same worker | CPU request/contract tests; paired generation required |
| Adaptive coverage, lossless 4K PBR, strict/same-face/targeted masks | Existing engine unchanged | Paired decoded comparisons required |
| Appearance, geometry, resource and mesh statistics | Gradio Model3D, direct backend receipts, PCI and host counters | CPU form and resource components; browser/real results required |
| Saved assets and names, formats and untextured simplification | Existing backend store, adapter result mapping, separate transform | CPU path/metadata tests; real round trip required |
| Automatic/standalone material reconstruction and Unreal packs | Experimental backend operations; original keeps separate download | Actual CLIPSeg ten-view and full pack checks required |
| Blender finishing and duplicate correction | Beta backend operation | Real Blender review still required |
| Contour and ray evidence | Existing optional backend capabilities; no production landmark/ray deformation | Route implemented, not a new quality claim |
| Progress, texturing animation and desktop notifications | Worker status and stage-owned backend; original generated dog loop | CPU animation test; real fullscreen and notification test required |
| NEW GENERATION, cancellation, recovery, multiple sessions | Controller owns page/job; shared lease and bound systemd scopes | CPU ownership, cancellation, reset and failure tests pass; actual failure and cleanup probes required |
| Missing backend/model, systemd bus, low RAM/VRAM, no fallback | Explicit capability and path errors; backend safeguards untouched | CPU preflight tested; system and hardware lifecycle probes required |

## Results and acceptance

First completed baseline row: Girl with a Pearl Earring produced **246,267 vertices / 492,538 raw triangles** and a **160,000-triangle** textured asset. Blender reimport kept all 160,000; the two embedded maps were lossless 4096×4096 PNGs. Strict coverage was **93.64%**, same-face **1.50%**, targeted **4.33%**, and unresolved **0.53%**. The engine took **848.0 s**; API wall time was **1,023.7 s**, including waiting for the previous owner's lease. Peak measured system RAM was **31,954 MiB**, worker-cgroup RAM **21,793 MiB**, graphics-inclusive VRAM **11,482 MiB**, and swap traffic **19 MiB in / 554 MiB out**. Prepared-byte and actual latent observers were present. This is a baseline receipt, not an A/B result.

A disconnected independent frontend started in its real systemd scope and measured **156 MiB RSS** with no AMDGPU device descriptors. The original frontend process was sampled at **1,161 MiB RSS** while its separate worker was busy, so these are different conditions and do not establish an idle-to-idle performance ratio. Building the actual Gradio configuration loaded neither Torch nor the shape backend, and distinct Gradio `SessionState` instances received distinct tokens. Startup failed explicitly with an isolated, unavailable user bus and did not start an unguarded frontend. These observations do not qualify active cancellation, forced termination, KDE responsiveness, or exact resource-envelope equivalence.

The report intentionally does not infer parity from the shared worker or from test doubles. Publication and launcher replacement are blocked on six complete runs, exact or explained output differences, actual lifecycle and material regressions, and review of the remaining distribution boundaries. Arm B is scheduled after Arm A exits; both use a separate private save root. Comparison artifacts are produced after both arms, excluding any unpublished runs.
