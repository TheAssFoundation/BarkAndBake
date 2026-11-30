# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Composition root for the model-free Gradio process."""

import fcntl
from pathlib import Path
from secrets import token_hex

from fastapi import FastAPI, Request, Response
import gradio as gr
import uvicorn

from bark_and_bake.backends import DisconnectedBackend, HunyuanConfig, HunyuanWorker
from bark_and_bake.controller import SessionController
from bark_and_bake.reference import UPLOAD_LIMIT, bark_animation
from bark_and_bake.storage import AssetStorage
from bark_and_bake.ui import MainWindow


class Application:
    def __init__(self, store: Path, state: Path, config: HunyuanConfig | None, *, dark: bool = True):
        self.storage = AssetStorage(store)
        self.state = state
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.backend = HunyuanWorker(config, self.storage, self.state / "jobs") if config else DisconnectedBackend()
        self.controller = SessionController(self.backend, self.storage)
        self.dark = dark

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
            if isinstance(self.backend, HunyuanWorker):
                bark_animation(self.backend.config.assets)
                warning = self.backend.recover()
                if warning:
                    print(warning, flush=True)
            preference_key = self.state / "preferences.key"
            if not preference_key.exists():
                preference_key.touch(mode=0o600)
                preference_key.write_text(token_hex(32))
            window = MainWindow(self.controller, preference_key.read_text(), dark=self.dark)
            app = self.web_app(window)
            try:
                uvicorn.run(app, host=host, port=port, access_log=False)
            finally:
                self.controller.close()
