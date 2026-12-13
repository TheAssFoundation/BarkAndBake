# Install and run the independent frontend

Use Linux with a systemd user manager and cgroups v2. Python 3.11 is the validated frontend interpreter. Gradio runs on CPU; Torch, ROCm, checkpoints and Blender inference requirements belong to the separately installed backend.

On Arch and CachyOS the [AUR package](https://aur.archlinux.org/packages/bark-and-bake)
ships its own pinned Gradio frontend, with Arch libraries as dependencies. Run
`bark-and-bake` after installation; use the same flags shown below. Transformers
and its optional `kernels` package are not needed to start the packaged frontend.

To run from a source checkout:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m bark_and_bake
```

Open <http://127.0.0.1:7862>. With no backend connected, you can prepare a reference and inspect saved files; the generation and engine-dependent action buttons are disabled. The frontend binds to loopback only.

To evaluate with a separately installed working Bark & Bake-compatible Hunyuan ROCm backend, point the adapter at that checkout, its ROCm Python executable and the already installed upscaler:

```sh
.venv/bin/python -m bark_and_bake \
  --backend-root "$BACKEND_SOURCE" \
  --backend-python "$BACKEND_RUNTIME/bin/python" \
  --real-esrgan "$REALESRGAN_CHECKPOINT" \
  --save-dir "$EVALUATION_SAVES" --state-dir "$EVALUATION_STATE" --port 7862
```

Use absolute paths and keep state and saves in separate directories. Use a new evaluation save directory for testing. The optional `--hf-modules-cache` can point to the already installed model module cache; the backend can use its normal per-user Hugging Face model caches. No download or inference runs merely to start the UI. Model and backend licensing is separate. The [backend interface](backend-interface.md) documents why a plain upstream checkout is not sufficient.

To enable the **Backend** picker for trusted local Hunyuan-compatible checkpoints, add `--model-library "$MODEL_LIBRARY"`. On the experimental Model Lab, `--native-cli` also enables Pixal3D and TRELLIS.2. See the [library layout and model evaluation plan](model-lab.md).

1. Upload a reference or click **Prepare alpha / green key** on a keyed still. The latter sets **Remove background** off for the resulting reviewed alpha.
2. Generate a shape, or generate and paint with the production profile. Use **Geometry** and **Appearance** to inspect it, and **Statistics** for backend timing and outputs.
3. Material reconstruction and contour/ray evidence controls are **Experimental**. Blender inspection and exact duplicate cleanup are **Beta**. They are opt-in. The Unreal pack is supplied by material reconstruction.
4. Fullscreen barking uses the independent generated dog animation, not the inherited GIF. It requires the backend's optional Qt runtime and a desktop display. Escape dismisses it without canceling the job.
5. **Cancel this page's job** requests cancellation for this page only. **NEW GENERATION** asks before cancelling an outstanding job and waits for verified cleanup.

Export textures as GLB for embedded maps or as OBJ for an archive containing the mesh, MTL, and external maps. Unpack the OBJ archive together before importing it. GLB, OBJ, PLY, and STL support raw geometry export and simplification.

For CPU development:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

**Rollback:** Stop the independent server using Ctrl+C or its own supervised service. Continue using the unchanged old desktop launcher and its original port. The independent app does not install a desktop file, overwrite the production launcher, migrate saved data, or modify its browser preferences. If an interrupted evaluation reports unsettled cleanup, do not kill an unrelated worker; check the supervisor and restart the same evaluation state after the shared lease is reclaimed.
