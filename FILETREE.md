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
├── README.md                              # Start here: prepare and upload a reference still
├── FILETREE.md                            # This source inventory
├── SESSION.md                             # Public source and research status
├── LICENSES/GPL-3.0-only.txt              # License for standalone code with SPDX headers
├── requirements-app.txt                   # CPU frontend dependency constraints
├── bark_and_bake/
│   ├── __init__.py                         # Independent application package
│   ├── __main__.py                         # Guarded command-line startup and backend configuration
│   ├── application.py                     # Frontend composition, mounting and instance ownership
│   ├── backends.py                        # Typed backend protocol and out-of-process Hunyuan adapter
│   ├── controller.py                      # Session, reset and cancellation ownership
│   ├── models.py                          # Requests, results, capabilities and validation
│   ├── reference.py                       # Image preparation and original procedural artwork
│   ├── storage.py                         # Safe discovery and presentation of saved assets
│   └── ui.py                              # Independent dark/orange Gradio workspace
├── docs/
│   ├── application-architecture.md        # Application subsystems and process boundaries
│   ├── application-install.md             # Launch, connect a backend and roll back
│   ├── application-licenses.md            # Independent and external dependency terms
│   ├── application-validation.md          # Locked A/B protocol and acceptance evidence
│   ├── backend-interface.md               # Typed contract and legacy worker interchange
│   ├── reference-preparation.md           # Exact chromakey, training audit and framing evidence
│   ├── landmark-vision.md                 # Landmark correspondence benchmark
│   ├── landmark-ray-correction.md         # Geometry, ray reconstruction and projection findings
│   └── supervisor.md                     # Linux supervisor usage
├── hy3dpaint/
│   ├── host_memory.py                     # Linux kernel memory admission and accounting
│   └── residency.py                       # Shared lease and reclamation checks
├── scripts/
│   ├── compare_app_outputs.py             # Numeric and decoded-pixel A/B comparison
│   ├── prepare_reference_key.py           # Straight-alpha PNG prep from a still
│   ├── landmark_vision.py                 # Independent landmark proposal methods
│   └── watchdog.py                        # systemd-scoped external command supervision
├── tests/test_application.py              # Model-free frontend, adapter and session tests
└── tools/ray_reconstruction.py            # Analytical sparse-ray allocation and AO filtering
```
