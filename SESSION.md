# Public source status

**Build stage:** Standalone independent Gradio preview qualified on the tested ROCm setup; production launcher retained.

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

## Next

- Validate landmark or ray-driven correction on additional real assets with independent views before considering production integration.
- Broaden frontend preview testing to more ROCm configurations. Any future
  integrated backend distribution needs a separate license and asset review.
