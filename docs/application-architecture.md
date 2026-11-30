# Independent Bark & Bake application

This frontend is written independently with Gradio and uses the existing inference engine as a separate process. It is an evaluation build. The desktop launcher still starts the previously validated production frontend.

| Responsibility | Owner |
| --- | --- |
| Model-free process, loopback binding, dependency composition and one app instance per state directory | `Application` and `python -m bark_and_bake` |
| Orange/dark interface, preview widgets, request construction and browser preferences | `MainWindow` |
| Typed requests/results, explicit operations, capability negotiation and settings validation | `models.py` |
| Per-page result, job ownership, cancel and NEW GENERATION handshake | `SessionController` |
| Saved mesh discovery, validated paths, backward-compatible metadata | `AssetStorage` |
| Exact standalone chromakey, reference size validation, original procedural animation | `reference.py` and the existing `scripts.prepare_reference_key` |
| Legacy wire protocol and separate worker processes | `HunyuanWorker` |
| Cross-application admission, cgroups v2, resource pressure and scope reclamation | Existing, independently authored `scripts.watchdog`, `host_memory` and `residency` |
| Remeshing, sampler, shaders, material segmentation, PBR, masks, Unreal packaging, Blender and final export | Separately installed backend only |

The UI speaks `Backend` and `Result`. Backend-specific fields never enter the preview: worker HTML is discarded in favor of Gradio's local Model3D control. The file route serves Gradio's private upload and component-output cache; verified saved artifacts enter that cache through a component, and raw save and request paths cannot be retrieved directly. `SessionController` permits one pending operation per page, disallows operations while that page has unverified cleanup, and does not cancel another page's process. Browser display preferences are stored under a stable private key. The existing application's settings remain at its original browser origin; changing launchers does not delete them. Saved results can be read from the configured existing asset folder.

Every admitted job runs in a short-lived supervisor scope bound to the frontend's systemd scope. The production Hunyuan admission checks still run inside the worker. The frontend displays PCI VRAM, RAM, swap and shared lease status but does not second-guess the backend's safety checks. Cancellation waits for the supervisor to reap the process and verify reclamation. The adapter retains a private session-independent output ledger so a later frontend can discard abandoned, unpublished job-owned directories only with the shared lease. Completed saves and prior results are not part of this cleanup. Neither frontend owns persistent GPU models.

The current UI preserves the single-view production profile. A configured multi-view backend can expose its four reference slots and a separately installed text-reference engine can expose its prompt. The production integration uses neither optional capability. There is no automatic downgrade of view count, texture size or precision, and no production landmark or ray deformation was added.
