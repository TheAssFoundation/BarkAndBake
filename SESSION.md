# Public source status

**Build stage:** Independent Gradio evaluation branch; production launcher retained.

## Completed

- Added a how-to guide and the runnable straight-alpha PNG helper.
- Added the reference, landmark, and ray reports, plus independent landmark and ray math and the Linux supervisor source.
- Implemented typed generation and artifact interfaces, isolated Gradio sessions, a subprocess adapter for the existing guarded worker, original artwork, and the CPU regression suite.
- Recorded the existing production snapshot, settings and three fixed reference hashes for paired evaluation.
- Completed all three patched-frontend baseline generations. Each reimported with 160,000 textured triangles. The first independent-frontend generation acquired the shared lease after Arm A exited.

## Next

- Validate landmark or ray-driven correction on additional real assets with independent views before considering production integration.
- Resolve distribution terms and demo asset rights before changing the public scope.
- Complete all three actual A/B pairs and the hardware/lifecycle checks in `docs/application-validation.md` before publishing or switching launchers.
