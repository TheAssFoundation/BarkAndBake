# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run the real Direct3D-V3 worker, staged runner and publishing against the stand-in CLI.

Only the supervisor is replaced, so tests need no systemd scope, GPU, weights or network.
"""

from collections import Counter
from io import BytesIO
import os
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from bark_and_bake.guarded_job import GuardedJobs, read_record
from bark_and_bake.models import BackendError, Cancelled, Direct3DSettings, GenerationRequest, Operation, ShapeSettings
from bark_and_bake.native_backend import DIRECT3D_BACKEND, Direct3DWorker
from bark_and_bake.native_runner import execute_stages
from bark_and_bake.storage import AssetStorage
from hy3dpaint.host_memory import GIB, ResourceLimit
from tests import direct3d_fixture
from tests.direct3d_fixture import write_models


class Harness:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.storage = AssetStorage(root / "saves")
        self.jobs = GuardedJobs(self.storage, root / "jobs")
        self.models = root / "models"
        write_models(self.models)
        self.cli = root / "trellis-cli"
        self.cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{direct3d_fixture.__file__}" "$@"\n')
        self.cli.chmod(0o700)
        self.worker = Direct3DWorker(self.cli, self.models, self.jobs)
        self.scope = root / "scope"
        self.scope.mkdir()
        (self.scope / "memory.peak").write_text(str(3 * GIB))
        (self.scope / "memory.current").write_text(str(2 * GIB))
        self.counter = root / "mem_info_vram_used"
        self.counter.write_text("0")
        self.counter.with_name("mem_info_vram_total").write_text(str(16 * GIB))
        self.records = []

    @staticmethod
    def request(operation=Operation.TEXTURED, *, seed=4242, image=None, name="Sidekick", **settings):
        settings = {"atlas": 2048, **settings}
        return GenerationRequest(operation, image or Image.new("RGBA", (64, 64), (200, 90, 10, 255)), name,
                                 ShapeSettings(seed=seed, randomize=False, remove_background=False), barking=False,
                                 backend=DIRECT3D_BACKEND, direct3d=Direct3DSettings(**settings))

    def run_job(self, request, *, env=None, cancel_after_failure=False, settled=True, progress=None):
        """Stand in for the supervisor: real prepare, real two-stage runner, real finish and folder handling."""
        jobs = self.jobs

        def supervise(_cancelled, _progress, prepare, finish, *, retain_on_failure):
            assert retain_on_failure, "Direct3D-V3 jobs must keep their files when they fail."
            folder = jobs.queue_root / uuid4().hex
            folder.mkdir()
            (folder / ".retain-on-failure").touch()
            prepare(folder)
            record = read_record(folder / "native.json", 64 * 1024)
            self.records.append(record)
            try:
                with (patch.dict(os.environ, {"HUNYUAN_VRAM_RESERVE_MIB": "2048", **(env or {})}),
                      patch("bark_and_bake.native_runner.required_worker_scope",
                            return_value=(self.scope, self.root, 30 * GIB, 40 * GIB, 0)),
                      patch("bark_and_bake.native_runner.amd_counter", return_value=self.counter),
                      patch("bark_and_bake.native_runner.vram_users", return_value=Counter()),
                      patch("bark_and_bake.native_runner.sys.stdout",
                            SimpleNamespace(buffer=BytesIO(), flush=lambda: None))):
                    code = execute_stages(record, folder)
                response = read_record(folder / "response.json", 2 * 1024**2)
            except (ResourceLimit, ValueError) as error:  # native_runner.main reports these the same way.
                code, response = 1, {"error": str(error)}
            if code or "error" in response:
                if settled:
                    jobs._finish_folder(folder)
                # GuardedJobs reports a cancelled, settled job this way and adds where the files were kept.
                kind, detail = ((Cancelled, "Cancelled. The worker has released its resources.")
                                if cancel_after_failure else (BackendError, response["error"]))
                raise kind(f"{detail}\n\nRecovery files: {jobs.recovery_root / folder.name}", settled=settled)
            result = finish(folder, response["result"])
            jobs._finish_folder(folder, succeeded=True)
            return result

        with (patch.object(jobs, "run", side_effect=supervise),
              patch("bark_and_bake.native_backend.supervised", side_effect=lambda _reason, _folder, worker: worker)):
            return self.worker.run(request, Event(), progress or (lambda *_: None))
