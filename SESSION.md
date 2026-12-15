# Public source status

**December 15 Direct3D-V3 backend (source only, not yet run on the GPU):** Added an optional fifth mesh backend: Direct3D-V3 1.1 geometry at 512, 1024 or 1536 through a separately built `trellis.cpp` v0.9.1 (`6b9d57fb`), painted by the TRELLIS.2 PBR stage. Geometry and paint are separate saved stages; a failed or cancelled paint keeps the shape, and a saved shape can be painted again without regenerating it. The app passes the patch budget explicitly (the port's default of 20,000 silently shrinks detailed subjects), verifies the runtime's log against each request, and records geometry, PBR field and atlas sizes separately. Setup, build and an offline proof script are in the [Direct3D-V3 guide](docs/direct3d-v3.md). Tests cover the adapter, runner, setup and proof against a stand-in runtime. No job has run on the RX 9070 XT, so memory estimates, speed and quality are unmeasured and TRELLIS.2 stays the default. Meshy 7 was checked first and has no downloadable weights.

**Arch install repair:** Bundle the pinned Gradio frontend privately in the
AUR package so installation is independent of Gradio's source package and its
full optional-model test suite. Keep the web server's local Host and Origin
checks in the application, with a CPU-only regression test. Separate ROCm
workers keep their own Gradio and Torch environments.

**December 4 mesh recovery build:** Deployed durable mesh and material job recovery on port 7872. Failed, cancelled and interrupted jobs retain the request, reference, logs and available artifacts. Settled jobs move their ledger from `~/.local/state/bark-and-bake-model-lab/jobs/` to `recovery/` beside it; `outputs.json` points to Hunyuan's checkpointed asset folder. A forced Blender failure retained a lossless candidate GLB, OBJ and maps, and an export-only retry passed real Blender. Startup recovery and all 46 CPU tests passed. The next full ROCm generation will exercise the deployed path with live inference.

**December 4 Blender recovery:** Replaced the CachyOS `blender` package with AUR `blender-bin 5.3.0-1` after a MaterialX 1.39.6/1.39.5 ABI mismatch broke Blender startup. Model Lab is running on port 7872 and resolves `/usr/bin/blender`. The installed build passed headless `bpy` and production reimport checks on a saved 160,000-triangle 4K PBR GLB. The worker's exporter also wrote, reimported, and promoted a small lossless GLB with an embedded normal map.

**Next for the failed bake:** The 33m 54s job's temporary output and worker request were cleaned up after the Blender failure. No mesh was recovered and no new inference job was started. Replay when the original reference and settings are available.

**Publication build:** The image-generation, review, and mesh handoff source is ready for `main`. Updated the README with the prompt-to-GLB steps and linked the independent runtime setup and validation notes. All 44 CPU tests passed in the publication checkout.

**Z-Image high-resolution fix:** Deployed bounded attention and default CPU VAE decoding on port 7872. The original 2048×1152, 48-step, CFG 4 request last reported step 27/48 and crossed the 2,048 MiB desktop reserve at 16,113 MiB. The adapter later returned to baseline. The UI now relates GPU-limit errors to the last reported stage and keeps the shared reclamation gate. A Gradio HTTP fixture verified the same-page path from unsettled failure to retry and review with identical settings.

**Unified reference workflow:** Deployed the updated Model Lab at `http://127.0.0.1:7872`. It has a dedicated image-model selector, optional editable asset prompt, lossless PNG save, explicit review gate, one server-owned reference, and handoff to the existing mesh request. Image and mesh workers share the systemd supervisor, resource limits, heavyweight lease and reclamation checks. The ROCm workstation has Z-Image Base, both FLUX.2 Klein 4B variants, Qwen-Image-2512 and Qwen-Image-Edit-2511 installed as local snapshots. FLUX.2 dev remains license-gated and Z-Image Turbo is an additional installable profile. See [image model setup, licensing and measurement](docs/image-models.md).

**Qualified so far:** 43 Python tests and a local Gradio integration fixture passed the reference workflow. The deployed browser showed all five local choices, displayed edit inputs for Qwen-Image-Edit, and sent an imported sample to the existing TRELLIS.2 mesh screen. Native ROCm generated a separate Klein 4B Base 512² smoke PNG. Synthetic CPU validation of the streamed Qwen transformer matched the resident forward to about `1.2e-7` absolute. The 1024² Klein trial completed denoising, then AMDGPU reported graphics-ring timeouts and resets before PNG publication. Adapter VRAM stayed over the pre-job baseline after the worker exited, and the supervisor blocked more jobs. Evidence is under `~/.local/state/bark-and-bake-model-lab/image-validation/`.

**Z-Image replay passed:** The original prompt rendered at native 2048×1152, 48 steps and CFG 4 with seed `2985659498` in 11m 2s. Peak adapter VRAM was 8,986 MiB versus 16,113 MiB on the failed run, and worker swap was zero. The supervisor verified reclamation before publishing the test result. The test image has not been accepted or sent to a mesh worker.

**Next:** Qualify native tiled 1024² decoding, exercise the installed models and the six-subject comparison, and rerun the accepted-reference path into real TRELLIS.2 and Hunyuan textured generation.

**Build stage:** Model Lab on port 7872 serves the experimental TRELLIS.2 Surface Detail preset, alongside the existing sampling slider and 4K presets. The desktop launcher uses the separate patched CLI only when Surface Detail is enabled.

**December 3 Hunyuan memory audit:** Deployed live AMDGPU/RAM admission for the Hunyuan paint sliders on port 7872 and kept the 60-step range. The isolated browser confirmed that the low-VRAM guard disables textured generation while preserving the selected settings. Failed worker traces survive partial-output cleanup. All 38 frontend tests passed. The full 512/160k/60 ROCm replay validated the original 4K PBR and reconstructed GLBs in 33m 51s, with zero worker swap and verified cleanup.

**Follow-up max-settings failure:** The actual error was the 2,048 MiB desktop reserve during targeted recovery (1,851 MiB adapter free, 10,704 MiB HIP free, 4,672 MiB PyTorch reserved). This coincided with the project’s concurrent Unreal Vulkan review; the worker scope exited, but adapter usage was still 5,403 MiB over its pre-job baseline. Model Lab was masking the paint error with the cleanup error. The frontend now retains both and rechecks the same-page block through the existing shared lease. Deployed locally after all 40 tests passed. The saved request replay finished in 35m 26s with verified cleanup, zero worker swap, 100 shape steps, 512 extraction, 160k painted triangles, 60 paint steps and 12 recovery views. The request randomized the seed (3660205 on replay). Verified 4K PBR in both the original and reconstructed GLBs.

## Completed

- Added a how-to guide and the runnable straight-alpha PNG helper.
- Added the reference, landmark, and ray reports, plus independent landmark and ray math and the Linux supervisor source.
- Implemented typed generation and artifact interfaces, isolated Gradio sessions, a subprocess adapter for the existing guarded worker, original artwork, and the CPU regression suite.
- Recorded the existing production snapshot, settings and three fixed reference hashes for paired evaluation.
- Completed all three patched-frontend baseline generations. Each reimported with 160,000 textured triangles. The first independent-frontend generation acquired the shared lease after Arm A exited.
- Completed all three independent generations. Geometry, textures, coverage, prepared pixels and actual latent hashes matched in all three pairs. The repeated ten-view ROCm material projection passed.
- Verified lifecycle reclamation, named saves, Blender review and duplicate
  correction, 4K material reconstruction, cached previews, export reimport,
  browser preference reload, and the original full-screen animation.
- Checked the standalone source inventory and tested a clean Python
  environment without Torch. Kept private run evidence, model files, and
  the separately installed backend outside the publication tree.
- Published the standalone preview to `main`. Added the measured strict,
  recovered, and pre-inpaint unresolved UV coverage to the README and
  documented the separate recovery contributions in the validation report.
- Added an opt-in local Hunyuan checkpoint picker beside the backend label,
  using the existing guarded worker and separate shape/paint settings.
- Verified the draft's boot and actual stock checkpoint discovery in a
  separate CPU-only frontend. Ran all 15 CPU tests without starting inference.
- Reviewed open-weight candidates for the 16 GB AMD workflow, distinguishing
  installed controls, checkpoint compatibility, and unreleased native adapters.
- Checked stage-by-stage memory handling in the installed Hunyuan worker and
  pinned native CLI; recorded the active-stage limit in the model lab plan.
- Staged the standard Mini and both native Q8 families in an external models
  folder and verified all 16 pinned files. Added the backend menu, a separate
  launcher, model setup and checksum scripts, and guarded native adapters.
- Passed 19 CPU tests and confirmed the local launcher serves all four
  backend choices without opening a GPU device or submitting a worker.
- Fixed Gradio delivery of ray evidence and included it when reopening a save.
  Saved assets can also recover a uniquely renamed original textured GLB.
- Added a job-local Mini config translation and DINOv2 checkpoint load hook.
  Verified a real Mini ROCm shape run, GLB delivery, ray downloads and worker
  reclamation. The original checkpoint and installed runtime are unchanged.
- Moved generation notices into the frontend and verified a live Plasma
  `Notify` request with a 15-second timeout and `transient=false`.
- Passed all 22 CPU tests and replayed the preview response for two previously
  affected saved textured assets, including their ray-evidence files.
- Restored the original Assman dedication and turntable in the README, with
  the full demo linked through the existing v0.001 release.
- Confirmed Mini, Pixal3D and TRELLIS.2 textured runs and KDE notification
  retention in user testing. Recorded first visual observations and the
  native runs' sampled memory in the Model Lab guide.
- Removed the native alpha gate and let the workspace defer to automatic
  removal when the green key cannot form a matte. Verified an opaque sample
  through BiRefNet, TRELLIS.2 geometry export, and guarded worker reclamation.
- Set both native presets to 1024 geometry and PBR field with 4096 PNG atlases.
  Added a topology check for each native GLB that merges UV seams for analysis
  without editing the result. Passed 25 CPU tests and checked earlier raw and
  baked GLBs.
- Verified both 4K textured exports and worker reclamation on the built-in
  robot. Neither passed the watertight edge test: both had zero boundary
  edges, but TRELLIS.2 had 292 non-manifold edges and Pixal3D had 1,954.
- Reimported both GLBs in Blender, confirmed the edge counts, and reviewed
  front/rear overlays. TRELLIS.2 defects project mainly around the faceplate
  and lower body; Pixal3D's densest cluster is on the folded underside.
- Rechecked the seven upstream `trellis.cpp` v0.4.3 Radeon 8060S ROCm
  showcase GLBs with the same topology audit. All seven had zero boundary
  edges and 17–10,110 non-manifold edges. Found similar Pixal3D reports
  outside this ROCm runtime, but no matched ROCm topology comparison.
- Probed watertight TRELLIS.2 finishing on the existing robot without
  rerunning inference. Blender voxel remesh produced a closed geometry-only
  GLB in a 0.93 s remesh pass. Native tetrahedral remesh also produced clean
  edges, but its topology-preserving QEM took 190 s on this sample before
  baking. A faster 6.6 s simplifier reintroduced 426 non-manifold edges.
- Made the bounded Blender pass automatic for TRELLIS.2. Closed geometry is
  published only after validation, and the native 4K textured GLB is kept
  byte-for-byte. Replayed both shape-only and textured results under the
  worker guard: closing and validation took 1.8 s and 2.8 s, respectively.
  Passed 27 CPU tests, including save/reopen and rejected-remesh fallback.
- Replaced the stuck 9% native progress update with streamed CLI stages and
  sampler steps for both native engines. Verified 1024 cascade log replay and
  observed live shape, PBR, UV and Blender progress in a guarded TRELLIS.2
  smoke run.
- Added README and license-inventory credits for the Model Lab runtimes,
  upstream models, and pinned GGUF conversions. Clarified the separate
  DINOv3 terms and documented the source of the installed BiRefNet GGUF.
- Put TRELLIS.2 first and Hunyuan3D 2.1 second in Model Lab. The Hunyuan-only
  configuration keeps its existing default. All 29 CPU tests passed.
- Added a TRELLIS.2 textured sampling selector with 12 as the default and
  16 and 20 as options. Matched Assman runs with seed 1234 took 9:46, 12:23,
  and 15:03, respectively; all three returned verified closed geometry
  alongside the 4K bake. The 20-step result showed finer front-side detail.
- Added VRAM admission numbers and Linux per-app estimates to native startup
  errors after an otherwise viable run was blocked by open Blender viewports.
  Passed all 30 CPU tests.
- Updated the README to lead with the local bring-your-own-model workflow,
  with setup links, supported backends, and the upload-to-export steps.
- Reproduced a completed Hunyuan job hidden by a reclamation check after its
  scope exited. Allowed bounded desktop VRAM drift after scope removal and
  added specific cleanup diagnostics. The completed GLB was intact.
- Extended browser preferences to remember the backend, generation settings,
  and export options, with defaults for missing models and support for the
  earlier checkbox preferences.
- Added 24- and 28-step TRELLIS.2 textured sampling choices and extended CPU
  coverage of the API enum, restored preferences, and native job settings.
- Replaced the fixed step choices with an integer slider. Kept the browser
  preference key so existing selections carry forward. Covered the default,
  saved preferences, invalid counts, and native arguments at both limits.
  Passed all 33 CPU tests and verified that a browser reload restored 64.
- Added an opt-in TRELLIS.2-only path with a 450k face target, same-facing sparse
  PBR recovery, a geometry-derived normal map and reported pre-inpaint coverage.
  Built a separate ROCm CLI, passed three native controls and 35 app CPU tests,
  and validated the preset in an isolated frontend. Synthetic 4K bake and
  dense-mesh ray comparisons isolated promising improvements from capture.
- Restarted the Model Lab user service after the Hunyuan worker was idle.
  Closing the browser had left the previous service loaded. Verified the live
  checkbox appears for TRELLIS.2 and is wired to Generate textured.
- The user reported better detail and no noticeable slowdown. A matched
  reference, seed and 20-step pair retained 47% more triangles; saved worker
  times were 15:00 and 16:12. Prepared the source and MIT patch for publication.

- Fixed Model Lab's tab-close cancellation to use Gradio's unload event
  instead of waiting for session expiry. A real heartbeat disconnect in a
  CPU-only probe removed the systemd worker scope and its descendant and
  released the shared lease.
- Kept the live VRAM admission limits and credited measured private DRM
  growth only after the previous scope disappeared. Covered the reported
  1,181 MiB delta, unexplained memory, and legacy records in the 48-test CPU
  suite. Restarted the local Model Lab while idle; the recovery queue cleared.
- Split image inference into ROCm denoising and isolated final VAE decoding
  after the denoiser is released. Qwen and FLUX now keep their VAEs on CPU;
  Z-Image's optional GPU decode has a separate admission check. Image
  inference keeps an extra 512 MiB of graphics headroom; mesh limits did not
  change. The 50-test CPU suite passed, and the installed Qwen, FLUX.2 Klein,
  and Z-Image VAEs each decoded native BF16 latents on CPU.
- Restarted Model Lab after the active TRELLIS.2 output finished publishing.
  Guarded 256×256 Qwen and FLUX.2 Klein BF16 runs preserved seed and native
  output size and routed old GPU-decode requests to CPU. Both scopes were
  reclaimed without AMDGPU graphics timeouts or resets; 76–80 MiB of
  PyTorch allocations remained at the decode boundary.
- Fixed a separate Klein prompt-encoding memory spike by offloading the
  encoder backbone in blocks and removing the unused vocabulary projection.
  A CPU comparison matched the hidden states with and without that projection.
- Separated generated native GLB validation from the upload limit. Dense
  native meshes use bounded buffer validation and are saved for download
  without automatic remeshing or browser preview. Recovered the 17-million
  triangle, 293 MiB TRELLIS.2 GLB without rerunning inference and verified
  the saved file against the original SHA-256. The live Model Lab lists the
  recovered asset and serves its download control. All 51 CPU tests passed.

## Next

- Qualify the staged decode path again at production output sizes. The
  original image failure coincided with two AMDGPU graphics-queue resets;
  both preceded System Monitor opening.
- Repeat the matched TRELLIS.2 comparison on other references to measure
  timing and resource variability. Qualify higher capture resolution and true
  multi-view conditioning separately.
