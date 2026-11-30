# Application distribution and dependency inventory

The independent `bark_and_bake/` application, its tests, comparison utility, original procedural barking artwork source and previously published Bark & Bake supervisor and research utilities are [GPL-3.0-only](../LICENSES/GPL-3.0-only.txt), as marked by SPDX headers. Generated artwork is produced locally by the GPL artwork generator. No Tencent/frontend source, screenshot or legacy animation is used or bundled by the independent app.

| Dependency | License | Role |
| --- | --- | --- |
| [Gradio](https://github.com/gradio-app/gradio/blob/main/LICENSE) | Apache-2.0 | Web UI and 3D preview host; installed via pip |
| [FastAPI](https://github.com/fastapi/fastapi/blob/master/LICENSE) | MIT | ASGI mounting |
| [Uvicorn](https://github.com/encode/uvicorn/blob/master/LICENSE.md) | BSD-3-Clause | Loopback web server |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | HPND | Images and original procedural animation |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | BSD-3-Clause | Exact standalone reference preparation |
| [trimesh](https://github.com/mikedh/trimesh/blob/main/LICENSE.md) | MIT | Optional A/B comparator only |
| Python and systemd | System dependencies | Python standard library, systemd user scopes and kernel cgroups |

These are direct dependencies; dependency distributions retain their own notices. This is a source application, not a bundled installer or binary distribution. The published source contains neither the Hunyuan code nor copies of its libraries, model weights or restricted data. The adapter documents and calls the existing installed protocol across a process boundary without importing its modules. This separation does not relicense that separately installed backend or confer rights to distribute Tencent-derived code, backend integration patches, weights, saved reference images or generated assets. No backend patch or auto-downloading backend installer is shipped here.
