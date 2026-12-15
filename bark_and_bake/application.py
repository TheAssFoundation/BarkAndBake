# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Composition root for the model-free Gradio process."""

import fcntl
from pathlib import Path
from secrets import token_hex
import sys

from fastapi import FastAPI, Request, Response
import gradio as gr
import uvicorn

from bark_and_bake.backends import BackendRouter, DisconnectedBackend, HunyuanConfig, HunyuanWorker
from bark_and_bake.controller import SessionController
from bark_and_bake.direct3d import DIRECT3D_BACKEND
from bark_and_bake.guarded_job import GuardedJobs
from bark_and_bake.image_backend import ImageWorker
from bark_and_bake.image_models import ImageModelLibrary
from bark_and_bake.model_library import ModelLibrary
from bark_and_bake.native_backend import Direct3DWorker, NativeWorker, PROFILES
from bark_and_bake.reference import UPLOAD_LIMIT, bark_animation
from bark_and_bake.storage import AssetStorage
from bark_and_bake.ui import MainWindow


class Application:
    def __init__(self, store: Path, state: Path, config: HunyuanConfig | None, *,
                 dark: bool = True, library: ModelLibrary | None = None, native_cli: Path | None = None,
                 trellis_detail_cli: Path | None = None, image_library: Path | None = None,
                 image_python: Path | None = None, direct3d_cli: Path | None = None):
        self.storage = AssetStorage(store)
        self.state = state
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.hunyuan = HunyuanWorker(config, self.storage, self.state / "jobs", library) if config else None
        self.backend = self.hunyuan or DisconnectedBackend()
        self.native_choices = {}
        self.native_detail_available = False
        alternatives = {}
        if native_cli:
            if not self.hunyuan or not library or config.multi_view or not config.texturing:
                raise ValueError("Native backends require a model library and a single-view Hunyuan paint worker.")
            native = NativeWorker(native_cli, library.root / "native", self.hunyuan.jobs,
                                  detail_executable=trellis_detail_cli)
            alternatives.update((key, native) for key in PROFILES)
            self.native_choices = PROFILES
            self.native_detail_available = native.detail_available
        if direct3d_cli:
            if not self.hunyuan or not library or config.multi_view:
                raise ValueError("Direct3D-V3 requires a model library and a single-view Hunyuan worker.")
            direct3d = Direct3DWorker(direct3d_cli, library.root / "native", self.hunyuan.jobs)
            if direct3d.available:
                alternatives[DIRECT3D_BACKEND] = direct3d
                self.native_choices = {**self.native_choices, DIRECT3D_BACKEND: direct3d.profile}
            else:  # An optional backend must not keep the rest of the app from starting.
                print(f"Direct3D-V3 is disabled: {direct3d_cli} is missing or is not trellis.cpp v0.9.0 or newer.",
                      flush=True)
        if alternatives:
            self.backend = BackendRouter(self.hunyuan, alternatives)
        models = image_library or (library.root / "image" if library else None)
        self.image_worker = None
        if models is not None:
            runtime = image_python or (config.python if config else Path(sys.executable))
            jobs = self.hunyuan.jobs if self.hunyuan else GuardedJobs(self.storage, self.state / "jobs")
            self.image_worker = ImageWorker(ImageModelLibrary(models), runtime, jobs)
        self.controller = SessionController(self.backend, self.storage, self.image_worker)
        self.dark = dark
        self.library = library

    def web_app(self, window: MainWindow) -> FastAPI:
        ui = window.build()
        ui.queue(default_concurrency_limit=8, max_size=24)
        app = FastAPI()
        cache = Path(gr.utils.get_upload_folder()).resolve()

        @app.middleware("http")
        async def cached_files_only(request: Request, call_next):
            path = request.url.path
            for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
                if path.startswith(prefix):
                    try:
                        target = Path(path.removeprefix(prefix)).resolve()
                    except (OSError, RuntimeError, ValueError):
                        return Response(status_code=403)
                    if not target.is_relative_to(cache):
                        return Response(status_code=403)
                    break
            return await call_next(request)

        # Gradio copies approved component outputs into its private cache.
        # Its HTTP route must not also serve the original save root.
        return gr.mount_gradio_app(app, ui, "/", max_file_size=UPLOAD_LIMIT,
                                   allowed_paths=[str(self.storage.root)], blocked_paths=[str(self.state)],
                                   theme=window.theme, css=window.css)

    def run(self, host: str, port: int) -> None:
        lockfile = self.state / "instance.lock"
        with lockfile.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("An application already owns this state directory.") from error
            if self.hunyuan:
                bark_animation(self.hunyuan.config.assets)
            jobs = self.image_worker.jobs if self.image_worker else self.hunyuan.jobs if self.hunyuan else None
            if jobs:
                warning = jobs.recover()
                if warning:
                    print(warning, flush=True)
            preference_key = self.state / "preferences.key"
            if not preference_key.exists():
                preference_key.touch(mode=0o600)
                preference_key.write_text(token_hex(32))
            window = MainWindow(self.controller, preference_key.read_text(), dark=self.dark, library=self.library,
                                native_choices=self.native_choices, native_detail_available=self.native_detail_available,
                                paint_budget=self.hunyuan.paint_budget if self.hunyuan else None)
            app = self.web_app(window)
            local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            local_origins = {f"http://{address}" for address in local_hosts}

            @app.middleware("http")
            async def local_requests_only(request: Request, call_next):
                if request.headers.get("host") not in local_hosts:
                    return Response(status_code=403)
                origin = request.headers.get("origin")
                if origin is not None and origin not in local_origins:
                    return Response(status_code=403)
                return await call_next(request)

            try:
                uvicorn.run(app, host=host, port=port, access_log=False)
            finally:
                self.controller.close()
