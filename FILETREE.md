# Repository file tree

```text
.
├── .gitattributes                         # Git text normalization
├── .gitignore                             # Local Python cache and virtual environment
├── .github/workflows/
│   ├── archive-check.yml                  # Existing archive verification
│   ├── application-cpu.yml                # Independent application/interface tests without models
│   ├── landmark-ab.yml                    # Synthetic landmark A/B checks
│   ├── landmark-mesh.yml                  # Synthetic contour and mesh checks
│   └── research-inspection.yml            # Existing inspection and research controls
├── README.md                              # Start here: create or import a reference
├── FILETREE.md                            # This source inventory
├── SESSION.md                             # Public source and research status
├── LICENSES/GPL-3.0-only.txt              # License for standalone code with SPDX headers
├── requirements-app.txt                   # CPU frontend dependency constraints
├── patches/
│   ├── trellis-v0.8.1-surface-detail.patch  # Optional native bake, face-budget and normal-map changes
│   └── trellis-v0.9.1-direct3d-report.patch # Optional log line: how far Direct3D-V3 shrank the subject
├── bark_and_bake/
│   ├── __init__.py                         # Independent application package
│   ├── __main__.py                         # Guarded command-line startup and backend configuration
│   ├── application.py                     # Frontend composition, mounting and instance ownership
│   ├── backends.py                        # Typed backend protocol and out-of-process Hunyuan adapter
│   ├── controller.py                      # Session, reference review, job and cancellation ownership
│   ├── direct3d.py                        # Direct3D-V3 files, layout check, budgets and runtime log facts
│   ├── gguf_meta.py                       # Bounded GGUF header reader for model checks
│   ├── guarded_job.py                     # Shared subprocess, cleanup and worker lifecycle
│   ├── image_attention.py                 # Z-Image native attention with a bounded fallback workspace
│   ├── image_backend.py                   # Guarded image worker adapter and lossless reference
│   ├── image_models.py                    # Image profile capabilities, local discovery and validation
│   ├── image_runner.py                    # Native ROCm diffusion, offloading and telemetry
│   ├── image_ui.py                        # Initial image/import screen and mandatory reference review
│   ├── legacy_dino.py                      # Worker-side DINOv2 checkpoint layout compatibility
│   ├── model_library.py                   # Trusted local Hunyuan shape checkpoint discovery
│   ├── models.py                          # Requests, results, capabilities and validation
│   ├── native_backend.py                  # Per-request Pixal3D, TRELLIS.2 and Direct3D-V3 CLI adapters
│   ├── native_progress.py                 # Native CLI stages and sampler steps for the progress bar
│   ├── native_runner.py                   # Scope/VRAM admission, staged native jobs and GLB validation
│   ├── notifications.py                   # Frontend-owned desktop generation notices
│   ├── reference.py                       # Image preparation and original procedural artwork
│   ├── storage.py                         # Safe discovery and presentation of saved assets
│   └── ui.py                              # Independent dark/orange Gradio workspace
├── demo/assman/turntable.gif                # Original Assman showcase from release v0.001
├── docs/
│   ├── application-architecture.md        # Application subsystems and process boundaries
│   ├── application-install.md             # Launch, connect a backend and roll back
│   ├── application-licenses.md            # Independent and external dependency terms
│   ├── application-validation.md          # Locked A/B protocol and acceptance evidence
│   ├── backend-interface.md               # Typed contract and legacy worker interchange
│   ├── direct3d-v3.md                     # Optional Direct3D-V3 backend: setup, settings, memory, proof
│   ├── image-models.md                    # Image workflow, installation, licensing and benchmark status
│   ├── model-lab.md                       # Model picker setup and hardware-specific evaluation plan
│   ├── reference-preparation.md           # Exact chromakey, training audit and framing evidence
│   ├── landmark-vision.md                 # Landmark correspondence benchmark
│   ├── landmark-ray-correction.md         # Geometry, ray reconstruction and projection findings
│   └── supervisor.md                     # Linux supervisor usage
├── hy3dpaint/
│   ├── host_memory.py                     # Linux kernel memory admission and accounting
│   └── residency.py                       # Shared lease and reclamation checks
├── scripts/
│   ├── benchmark_image_models.py          # Guarded fixed-seed comparison for six reference subjects
│   ├── build_direct3d_cli.sh              # Build and install the pinned ROCm runtime for Direct3D-V3
│   ├── close_native_geometry.py           # Headless Blender voxel remesh and closed geometry export
│   ├── compare_app_outputs.py             # Numeric and decoded-pixel A/B comparison
│   ├── launch_model_lab.sh                # Isolated model-lab launch and model folder selection
│   ├── model_files.json                   # Pinned weight sizes and hashes (metadata only)
│   ├── model_files_direct3d.json          # Optional Direct3D-V3 files: source, revision, size and hash
│   ├── prepare_reference_key.py           # Straight-alpha PNG prep from a still
│   ├── prove_direct3d.py                  # Offline, on-hardware proof run with a written report
│   ├── render_asset_views.py              # Blender front, side and rear stills for review
│   ├── landmark_vision.py                 # Independent landmark proposal methods
│   ├── setup_direct3d.py                  # Check or download the pinned Direct3D-V3 files
│   ├── setup_image_models.py              # Install official, unbundled image-model snapshots
│   ├── setup_model_library.py             # Create and verify a user-supplied models folder
│   └── watchdog.py                        # systemd-scoped external command supervision
├── tests/
│   ├── direct3d_fixture.py                # Stand-in GGUF files and trellis-cli for the Direct3D-V3 tests
│   ├── direct3d_harness.py                # Real worker and runner over the stand-in, without systemd or a GPU
│   ├── test_application.py                # Model-free frontend, adapter and session tests
│   ├── test_direct3d.py                   # Direct3D-V3 layout, log, runner and worker tests
│   ├── test_direct3d_proof.py             # Proof scenarios, namespace and API driver tests
│   ├── test_direct3d_setup.py             # Pinned inventory, resumable download and verification tests
│   ├── test_direct3d_ui.py                # Direct3D-V3 controls, API parameters and preferences
│   └── test_image_workflow.py             # Reference authority, cancellation and quality policy tests
└── tools/ray_reconstruction.py            # Analytical sparse-ray allocation and AO filtering
```
