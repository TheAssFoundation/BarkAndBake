# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only contract tests: no weights, GPU, backend install or systemd required."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from bark_and_bake.application import Application
from bark_and_bake.backends import DisconnectedBackend, HunyuanConfig, HunyuanWorker, read_record
from bark_and_bake.controller import Session, SessionController
from bark_and_bake.models import (
    BackendError, Cancelled, Capabilities, ExportRequest, GenerationRequest, Operation, Result, ShapeSettings,
)
from bark_and_bake.reference import bark_animation, key_image
from bark_and_bake.storage import AssetStorage
from bark_and_bake.ui import MainWindow
from hy3dpaint.host_memory import GIB, HostSample, ResourceLimit, launch_limits


class ControllableBackend:
    name = "Test backend"
    capabilities = Capabilities(frozenset({Operation.SHAPE}))

    def __init__(self):
        self.entered = Event()
        self.pending = Event()
        self.hold = False
        self.failure = None
        self.output = Result(raw=Path("shape.glb"))

    def run(self, request, cancelled, progress):
        request.validate()
        progress(.1, "Started")
        self.entered.set()
        if self.hold and cancelled.wait(4):
            raise Cancelled("Verified cancellation")
        if self.failure:
            raise self.failure
        return self.output


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.storage = AssetStorage(self.root / "saves")
        self.fake = ControllableBackend()
        self.controller = SessionController(self.fake, self.storage)
        self.page = Session()
        self.request = GenerationRequest(Operation.SHAPE, Image.new("RGBA", (20, 20)), barking=False)

    def call(self, page=None, request=None):
        return self.controller.run(page or self.page, request or self.request, lambda *_: None)

    def test_consecutive_jobs_and_sessions(self):
        self.assertIs(self.call(), self.fake.output)
        self.assertIs(self.call(), self.fake.output)
        other = Session()
        self.assertIsNone(self.controller.result(other))
        self.assertIs(self.controller.result(self.page), self.fake.output)
        self.assertTrue(self.controller.reset(other))
        self.assertIs(self.controller.result(self.page), self.fake.output)

    def test_reject_duplicate_and_cancel_only_owned_job(self):
        self.fake.hold = True
        with ThreadPoolExecutor() as pool:
            task = pool.submit(self.call)
            self.assertTrue(self.fake.entered.wait(1))
            self.assertIn("no queued", self.controller.cancel(Session()))
            self.assertFalse(task.done())
            with self.assertRaisesRegex(BackendError, "already"):
                self.call()
            self.assertFalse(self.controller.reset(self.page))
            self.assertTrue(self.controller.reset(self.page, confirm=True))
            with self.assertRaises(Cancelled):
                task.result()

    def test_recover_from_failure_but_block_unsettled(self):
        self.fake.failure = BackendError("Missing checkpoint")
        with self.assertRaisesRegex(BackendError, "checkpoint"):
            self.call()
        self.fake.failure = None
        self.call()
        self.fake.failure = BackendError("Resource check failed", settled=False)
        with self.assertRaisesRegex(BackendError, "Resource"):
            self.call()
        with self.assertRaisesRegex(BackendError, "reclaimed"):
            self.call()
        with self.assertRaisesRegex(BackendError, "cleanup"):
            self.controller.reset(self.page)

    def test_invalid_settings_and_unsupported_operation(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            self.call(request=replace(self.request, shape=ShapeSettings(seed=10_000_001)))
        with self.assertRaisesRegex(BackendError, "does not support"):
            self.call(request=replace(self.request, operation=Operation.TEXTURED))
        with self.assertRaisesRegex(ValueError, "reference"):
            self.call(request=replace(self.request, image=None))

    def test_asset_storage_is_read_only_and_rejects_escape(self):
        folder = self.storage.root / "old"
        folder.mkdir()
        (folder / "white_mesh.glb").write_bytes(b"data")
        (folder / "generation_report.json").write_text('{"asset_name":"Previously saved"}')
        self.assertEqual(self.storage.choices(), [("Previously saved · old", "old")])
        (folder / "textured_mesh.glb").touch()
        self.assertFalse(self.storage.choices(textured_only=True))
        (folder / "textured_mesh.obj").touch()
        self.assertTrue(self.storage.choices(textured_only=True))
        self.assertFalse(self.storage.choices(needs_reference=True))
        (folder / "reference.png").touch()
        self.assertTrue(self.storage.choices(needs_reference=True))
        bad = self.root / "outside"
        bad.write_text("outside")
        (folder / "secret.glb").symlink_to(bad)
        with self.assertRaises(ValueError):
            self.storage.owned_file(folder / "secret.glb")
        with self.assertRaises(ValueError):
            self.storage.lookup("../old")
        (folder / ".generation-incomplete").touch()
        self.assertFalse(self.storage.choices())

    def test_adapter_protocol_defaults_and_preflight(self):
        folder = self.root / "jobs"
        config = HunyuanConfig(self.root / "missing.py", Path("/usr/bin/python3"), None, self.root / "original")
        worker = HunyuanWorker(config, self.storage, folder)
        with self.assertRaisesRegex(BackendError, "missing"):
            worker.run(self.request, Event(), lambda *_: None)
        job = folder / "test"
        job.mkdir()
        request = worker._prepare(Operation.SHAPE, worker._values(self.request), job)
        data = read_record(request, 8192)
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["values"][1], {"image": "image-1.png"})
        self.assertEqual(data["values"][6:13], [45, 5., 1234, 256, True, 8000, True])
        with self.assertRaisesRegex(ValueError, "limit"):
            read_record(request, 5)
        self.assertEqual(json.loads(request.read_text())["kind"], "shape")

    def test_key_and_original_animation(self):
        rgba = Image.new("RGBA", (24, 24), (0, 255, 0, 128))
        self.assertEqual(key_image(rgba).tobytes(), rgba.tobytes())
        bark_animation(self.root / "art")
        with Image.open(self.root / "art/chihuahua-angry.gif") as animation:
            self.assertGreater(animation.n_frames, 4)

    def test_http_file_route_serves_gradio_cache_only(self):
        application = Application(self.storage.root, self.root / "state", None)
        cache = self.root / "gradio"
        cache.mkdir()
        original = application.storage.root / "unpublished.glb"
        internal = application.state / "request.json"
        cached = cache / "visible.glb"
        for path in (original, internal, cached):
            path.write_bytes(b"test")
        with patch.dict(os.environ, {"GRADIO_TEMP_DIR": str(cache)}):
            app = application.web_app(MainWindow(application.controller, "test"))
            with TestClient(app) as client:
                self.assertEqual(client.get(f"/gradio_api/file={cached}").content, b"test")
                for path in (original, internal):
                    for route in ("file=", "file/"):
                        self.assertEqual(client.get(f"/gradio_api/{route}{path}").status_code, 403)

    def test_gradio_api_and_disconnected_controls(self):
        from gradio.state_holder import SessionState

        controller = SessionController(DisconnectedBackend(), self.storage)
        ui = MainWindow(controller, "test").build()
        endpoints = {dep["api_name"] for dep in ui.get_config_file()["dependencies"]}
        self.assertTrue({"generate_shape", "generate_textured", "prepare_reference", "cancel_current",
                         "new_generation", "review_blender_finishing", "transform_export"} <= endpoints)
        state_id = next(row["id"] for row in ui.get_config_file()["components"] if row["type"] == "state")
        self.assertNotEqual(SessionState(ui)[state_id].token, SessionState(ui)[state_id].token)
        with self.assertRaisesRegex(BackendError, "support"):
            controller.run(self.page, self.request, lambda *_: None)

    def test_missing_upscaler_fails_before_launch(self):
        entry = self.root / "gradio_app.py"
        entry.touch()
        worker = HunyuanWorker(HunyuanConfig(entry, Path("/usr/bin/python3"), None, self.root / "art"),
                               self.storage, self.root / "jobs")
        request = replace(self.request, operation=Operation.TEXTURED)
        with self.assertRaisesRegex(BackendError, "RealESRGAN checkpoint is missing"):
            worker.run(request, Event(), lambda *_: None)
        self.assertEqual(list(worker.queue_root.iterdir()), [])

    def test_automatic_materials_keep_the_original_and_reconstructed_downloads(self):
        worker = HunyuanWorker(HunyuanConfig(self.root / "unused.py", Path("/usr/bin/python3"),
                                           None, self.root / "art"), self.storage, self.root / "jobs")
        request = replace(self.request, operation=Operation.TEXTURED, reconstruct=True, name="Automatic")
        self.assertEqual(worker._values(request)[13:15], [True, "Automatic"])
        original = self.storage.root / "textured_mesh.glb"
        raw = original.with_name("white_mesh.glb")
        reconstructed = self.storage.root / "reconstructed/textured_mesh.glb"
        package = reconstructed.with_name("unreal_materials.zip")
        reconstructed.parent.mkdir()
        for path in (original, raw, reconstructed, package):
            path.touch()
        result = worker._decode(Operation.TEXTURED, [None, {"value": str(reconstructed)}, None, {},
                                                     1234, str(original), str(package)])
        self.assertEqual((result.preview, result.original, result.package), (reconstructed, original, package))

    def test_textured_obj_exports_companions_and_uses_textured_preview(self):
        worker = HunyuanWorker(HunyuanConfig(self.root / "unused.py", Path("/usr/bin/python3"),
                                           None, self.root / "art"), self.storage, self.root / "jobs")
        companions = ("material.mtl", "paint map.png")
        for path in ("white_mesh.glb", "textured_mesh.glb", "textured_mesh.obj", *companions):
            (self.storage.root / path).touch()
        export = self.storage.root / "textured_mesh.obj"
        result = worker._decode(Operation.EXPORT, [None, {"value": str(export)}])
        self.assertEqual(result.export, export.with_suffix(".zip"))
        self.assertEqual(result.preview, export.with_suffix(".glb"))
        with ZipFile(result.export) as archive:
            self.assertEqual(set(archive.namelist()), {export.name, *companions})
        with self.assertRaisesRegex(ValueError, "PLY and STL"):
            ExportRequest(export, export, "stl", include_texture=True).validate()

    def test_insufficient_ram_uses_existing_guard(self):
        from inspect import signature

        arguments = {name: 0 for name in signature(HostSample).parameters}
        arguments.update(total=64 * GIB, available=2 * GIB)
        with self.assertRaises(ResourceLimit):
            launch_limits(HostSample(**arguments))


if __name__ == "__main__":
    unittest.main()
