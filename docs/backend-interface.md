# Backend interface

The frontend-facing operation is:

```python
backend.run(request: Request, cancelled: threading.Event, progress: Progress) -> Result
```

`Progress` is a callback taking a fraction in `[0,1]` and human-readable status. `Capabilities.operations` and optional flags determine which controls and requests a backend can accept. Raise `BackendError` for unsupported capability, invalid model installation, admission failure, or an invalid result. Use `Cancelled` only after cancellation is confirmed. Mark `settled=False` if worker exit, cleanup or reclamation cannot be established. Never silently weaken quality or fall back to another implementation.

The typed request families are shape/textured generation, reconstruction of a saved or uploaded GLB, Blender inspection/duplicate cleanup, and export. `Result` exposes paths for ready artifacts, optional downloads, the effective seed, report, and gallery/evidence. Browsable output must live under the configured save root, be explicitly published, and not traverse a symlink or an unpublished staging folder. Keep temporary inputs and crash manifests outside the saved-asset directory. A future engine implements this contract and is injected in `Application`; neither the Gradio layout nor the session controller needs an inference-engine import.

## Existing Hunyuan integration

The adapter connects to a separately acquired Bark & Bake-compatible checkout that supports the version-1 `--worker-request` file protocol. Stock Tencent installation alone does not implement this protocol. Use the licensed backend installation with the same worker code that your patched production launcher uses. This repository contains the caller, not the backend server, installation patch, training code, or weights.

For each private request directory the adapter generates a `request.json` record containing `version: 1`, `kind`, and the operation's positional `values`. Image values are typed references to numbered PNGs adjacent to that record. The adapter executes the separately installed Python/interpreter and worker entrypoint with an argument vector, never a shell. Supported kinds are `shape`, `textured`, `materials`, `finishing` and `export`. Mapping and decoding live in `HunyuanWorker`; other modules do not depend on positional ordering. The deployed worker reports progress in `progress.json`, emits a result/error in `response.json`, and tracks unpublished paths in `outputs.json`. `lifecycle.json` is from the trusted supervisor, not the worker. Request/response and image limits are enforced independently of model admission.

The supervisor uses the same user-wide lock and scope names as production. The installed backend enforces its own HIP/ROCm checkpoint, cgroup and GPU requirements. Configure a real upscaler checkpoint for texturing; an absent path fails explicitly. Optional text or multi-view controls require a separately qualified model. Unmodified inference and material code, including the diagonal view fix, run on the backend side.
