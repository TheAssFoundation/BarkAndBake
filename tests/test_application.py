# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only contract tests: no weights, GPU, backend install or systemd required."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from gradio import Request as GradioRequest
from gradio.routes import App as GradioApp
from gradio.state_holder import SessionState
import numpy as np
from PIL import Image
from starlette.requests import Request as HTTPRequest

from bark_and_bake.application import Application
from bark_and_bake.backends import BackendRouter, DisconnectedBackend, HunyuanConfig, HunyuanWorker
from bark_and_bake.controller import Session, SessionController
from bark_and_bake.model_library import ModelLibrary
from bark_and_bake.guarded_job import GuardedJobs, read_record
from bark_and_bake.models import (
    BackendError, Cancelled, Capabilities, ExportRequest, GenerationRequest, Operation, Result, ShapeSettings,
)
from bark_and_bake.reference import bark_animation, key_image
from bark_and_bake.native_backend import NativeWorker, PROFILES
from bark_and_bake.native_progress import NativeProgress
from bark_and_bake.native_runner import (
    checked_geometry, closed_geometry, execute as run_native, mesh_report, surface_detail_report, topology_report,
    vram_users,
)
from bark_and_bake.notifications import notify_generation
from bark_and_bake.storage import AssetStorage
from bark_and_bake.ui import MainWindow
from hy3dpaint.host_memory import GIB, MIB, HostSample, ResourceLimit, launch_limits
from hy3dpaint.residency import read_desktop_vram, read_marker, reclamation_issue, start_reclamation, verify_reclamation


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

    def test_frontend_requires_local_host_and_origin(self):
        application = Application(self.root / "web-saves", self.root / "web-state", None)
        url = "http://127.0.0.1:7862"

        def serve(app, *, host, port, access_log):
            self.assertEqual((host, port), ("127.0.0.1", 7862))
            with TestClient(app, base_url=url) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/", headers={"Origin": url}).status_code, 200)
                self.assertEqual(client.get("/", headers={"Origin": "https://example.invalid"}).status_code, 403)
                self.assertEqual(client.get("/", headers={"Host": "example.invalid"}).status_code, 403)

        with patch("bark_and_bake.application.uvicorn.run", side_effect=serve):
            application.run("127.0.0.1", 7862)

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

    def test_same_page_reopens_only_after_backend_verifies_cleanup(self):
        self.fake.failure = BackendError("Worker failed", settled=False)
        with self.assertRaisesRegex(BackendError, "Worker failed"):
            self.call()
        self.fake.failure = None
        self.fake.recover_worker = lambda: "Previous worker cleanup pending: GPU still occupied."
        with self.assertRaisesRegex(BackendError, "GPU still occupied"):
            self.call()
        self.fake.recover_worker = lambda: None
        self.assertIs(self.call(), self.fake.output)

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

    def test_prepare_reference_defers_to_automatic_removal_when_key_cannot_find_matte(self):
        color = (114, 78, 29)
        for image in (Image.new("RGB", (16, 16), color), Image.new("RGBA", (16, 16), (*color, 0)),
                      Image.new("RGB", (16, 16), (0, 255, 0))):
            with self.subTest(mode=image.mode, pixel=image.getpixel((0, 0))):
                prepared, remove_background, advice = MainWindow._prepare(image)
                self.assertTrue(remove_background)
                self.assertEqual(prepared.tobytes(), image.convert("RGB").tobytes())
                self.assertIn("automatically", advice)
        matted = Image.new("RGBA", (16, 16), (*color, 0))
        matted.putpixel((8, 8), (*color, 255))
        prepared, remove_background, _ = MainWindow._prepare(matted)
        self.assertFalse(remove_background)
        self.assertEqual(prepared.tobytes(), matted.tobytes())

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
        controller = SessionController(DisconnectedBackend(), self.storage)
        ui = MainWindow(controller, "test").build()
        endpoints = {dep["api_name"] for dep in ui.get_config_file()["dependencies"]}
        self.assertTrue({"generate_shape", "generate_textured", "prepare_reference", "cancel_current",
                         "new_generation", "review_blender_finishing", "transform_export"} <= endpoints)
        state_id = next(row["id"] for row in ui.get_config_file()["components"] if row["type"] == "state")
        self.assertNotEqual(SessionState(ui)[state_id].token, SessionState(ui)[state_id].token)
        with self.assertRaisesRegex(BackendError, "support"):
            controller.run(self.page, self.request, lambda *_: None)

    def test_gradio_unload_cancels_only_the_disconnected_pages_job(self):
        ui = MainWindow(self.controller, "test").build()
        app = GradioApp.create_app(ui)
        closing = app.state_holder["closing-page"]
        other = app.state_holder["other-page"]
        state_id = next(row["id"] for row in ui.get_config_file()["components"] if row["type"] == "state")
        page, other_page = closing[state_id], other[state_id]
        unload = next(fn for fn in ui.fns.values() if (None, "unload") in fn.targets)
        browser = GradioRequest(HTTPRequest({"type": "http", "app": app}), session_hash="closing-page")
        self.fake.hold = True
        with ThreadPoolExecutor() as pool:
            task = pool.submit(self.call, page)
            self.assertTrue(self.fake.entered.wait(1))
            asyncio.run(ui.process_api(unload, [], state=closing, request=browser, session_hash="closing-page"))
            with self.assertRaises(Cancelled):
                task.result(timeout=1)
        self.assertTrue(page.closed)
        self.assertFalse(other_page.closed)
        self.fake.hold = False
        self.assertIs(self.call(other_page), self.fake.output)

    def test_saved_asset_with_ray_evidence_postprocesses_in_gradio(self):
        folder = self.storage.root / "saved"
        folder.mkdir()
        (folder / "white_mesh.glb").write_bytes(b"glTF")
        (folder / "white_mesh_original.glb").write_bytes(b"glTF")
        (folder / "textured_mesh.obj").touch()
        (folder / "renamed.glb").write_bytes(b"glTF")
        evidence = folder / "ray_refinement.json"
        evidence.write_text("{}")
        (folder / "ray_comparison.png").symlink_to(evidence)
        window = MainWindow(self.controller, "test")
        with patch.dict(os.environ, {"GRADIO_TEMP_DIR": str(self.root / "gradio")}):
            ui = window.build()
            ui.allowed_paths = [str(self.storage.root)]
            saved = self.storage.open("saved")
            self.assertEqual(saved.rays, (evidence, folder / "white_mesh_original.glb"))
            self.assertFalse(self.storage.choices(textured_only=True))
            for api in ("generate_textured", "open_saved"):
                event = next(event for event in ui.fns.values() if event.api_name == api)
                values = window._result(saved)
                if api == "generate_textured":
                    values += (1234, "Complete")
                result = asyncio.run(ui.postprocess_data(event, values, SessionState(ui)))
                self.assertEqual(result[0]["orig_name"], "renamed.glb")
                self.assertEqual(result[1]["orig_name"], "white_mesh.glb")
                self.assertEqual([file["orig_name"] for file in result[5]],
                                 ["ray_refinement.json", "white_mesh_original.glb"])

    def test_dense_shape_is_downloadable_without_loading_the_webgl_preview(self):
        folder = self.storage.root / "dense"
        folder.mkdir()
        raw = folder / "white_mesh.glb"
        raw.write_bytes(b"native GLB")
        (folder / "generation_report.json").write_text(json.dumps({
            "number_of_faces": 17_039_110, "previewable": False,
            "geometry_finish": {"status": "skipped", "reason": "Too dense for automatic closure"},
        }))
        window = MainWindow(self.controller, "test")
        result = self.storage.open("dense")
        with patch.dict(os.environ, {"GRADIO_TEMP_DIR": str(self.root / "gradio")}):
            ui = window.build()
            ui.allowed_paths = [str(self.storage.root)]
            event = next(event for event in ui.fns.values() if event.api_name == "open_saved")
            values = asyncio.run(ui.postprocess_data(event, window._result(result), SessionState(ui)))
        self.assertEqual(result.raw, raw)
        self.assertIsNone(values[0])
        self.assertIsNone(values[1])
        self.assertEqual(values[6]["orig_name"], raw.name)

    def test_generation_notification_is_non_transient_and_best_effort(self):
        with (patch.dict(os.environ, {"BARK_DESKTOP_ENTRY": "bark-and-bake-preview", "HUNYUAN_NOTIFY": "1"}),
              patch("bark_and_bake.notifications.shutil.which", return_value="/usr/bin/notify-send"),
              patch("bark_and_bake.notifications.subprocess.run") as send):
            notify_generation("Mini <check>", 61, saved=self.storage.root / "saved/white_mesh.glb")
            args = send.call_args.args[0]
            self.assertIn("--hint=boolean:transient:false", args)
            self.assertIn("--hint=string:desktop-entry:bark-and-bake-preview", args)
            self.assertIn("--expire-time=15000", args)
            self.assertEqual(args[-2], "Generation complete")
            self.assertIn("Mini &lt;check&gt;\nElapsed: 1m 1s", args[-1])
            self.assertEqual(send.call_count, 1)
            send.side_effect = OSError("no desktop")
            with self.assertLogs("bark_and_bake.notifications", level="WARNING"):
                notify_generation("Mini", 1, error="Load failed")
            self.assertEqual(send.call_args.args[0][-2], "Generation failed")
            with patch.dict(os.environ, {"HUNYUAN_NOTIFY": "0"}):
                notify_generation("Mini", 2)
            self.assertEqual(send.call_count, 2)

    def test_missing_upscaler_fails_before_launch(self):
        entry = self.root / "gradio_app.py"
        entry.touch()
        worker = HunyuanWorker(HunyuanConfig(entry, Path("/usr/bin/python3"), None, self.root / "art"),
                               self.storage, self.root / "jobs")
        request = replace(self.request, operation=Operation.TEXTURED)
        with self.assertRaisesRegex(BackendError, "RealESRGAN checkpoint is missing"):
            worker.run(request, Event(), lambda *_: None)
        self.assertEqual(list(worker.queue_root.iterdir()), [])

    def test_hunyuan_paint_limits_use_live_adapter_memory_and_requested_octree(self):
        mib = 1024**2
        counter = self.root / "mem_info_vram_used"
        counter.with_name("mem_info_vram_total").write_text(str(16384 * mib))
        worker = HunyuanWorker(HunyuanConfig(self.root / "entry.py", Path("/usr/bin/python3"), None,
                                            self.root / "art"), self.storage, self.root / "jobs")
        worker.__dict__["_vram_counter"] = counter
        with (patch.dict(os.environ, HUNYUAN_GPU_CAP_MIB="0", HUNYUAN_VRAM_RESERVE_MIB="2048"),
              patch("bark_and_bake.backends.launch_limits", return_value=(0, 23 * 1024 * mib, 0))):
            counter.write_text(str(5000 * mib))
            ceiling, detail = worker.paint_budget(256, False)
            self.assertEqual(ceiling, 0)
            self.assertIn("PBR requires at least 8,192 MiB", detail)
            counter.write_text(str(4000 * mib))
            ceiling, detail = worker.paint_budget(256, False)
            self.assertGreater(ceiling, 1000)
            self.assertLess(ceiling, 160_000)
            self.assertIn(f"{ceiling:,} painted triangles", detail)
            self.assertEqual(worker.paint_budget(512, False)[0], 0)

    def test_hunyuan_budget_never_changes_a_selection_without_confirmation(self):
        window = MainWindow(self.controller, "test", native_choices=PROFILES,
                            paint_budget=lambda *_: (90_000, "Current budget"))
        slider, detail, accept, generate = window._paint_limits("", 256, False, 160_000)
        self.assertNotIn("value", slider)
        self.assertIn("160,000", detail)
        self.assertTrue(accept["visible"])
        self.assertFalse(generate["interactive"])
        slider, _, _, generate = window._paint_limits("", 256, False, 160_000, accept=True)
        self.assertEqual(slider["value"], 90_000)
        self.assertEqual(slider["maximum"], 90_000)
        self.assertTrue(generate["interactive"])
        slider, _, _, generate = window._paint_limits("", 256, False, 80_000)
        self.assertEqual(slider["maximum"], 90_000)
        self.assertNotIn("value", slider)
        self.assertTrue(generate["interactive"])
        self.assertTrue(window._paint_limits("native:trellis2", 256, False, 160_000)[-1]["interactive"])

    def test_failed_worker_memory_survives_job_cleanup(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        detail = "GPU desktop reserve reached"
        boundaries = [{"boundary": "GPU guard rejected checkpoint", "torch_reserved_mib": 7012}]

        def prepare(folder):
            (folder / "memory.json").write_text(json.dumps(boundaries))
            (folder / "response.json").write_text(json.dumps({"error": detail}))
            return [sys.executable, "-c", "raise SystemExit(1)"], None

        with self.assertRaisesRegex(BackendError, detail):
            jobs.run(Event(), lambda *_: None, prepare, lambda *_: self.fail("Failed worker published an asset"))
        self.assertEqual(list(jobs.queue_root.iterdir()), [])
        self.assertEqual(read_record(self.root / "last-worker-memory.json", 8192),
                         {"error": detail, "settled": True, "boundaries": boundaries})

    def test_failed_bake_preserves_workspace_and_stays_out_of_saved_assets(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        asset = self.storage.root / "test-bake"
        asset.mkdir()
        (asset / ".generation-incomplete").touch()
        (asset / "white_mesh.glb").write_bytes(b"geometry")
        candidate = asset / "textured_mesh.unvalidated-test.glb"
        candidate.write_bytes(b"painted")

        def prepare(folder):
            (folder / "request.json").write_text('{"kind":"textured"}')
            (folder / "outputs.json").write_text(json.dumps([str(asset)]))
            (folder / "response.json").write_text('{"error":"Blender reimport failed"}')
            return [sys.executable, "-c", "raise SystemExit(1)"], None

        with self.assertRaisesRegex(BackendError, "Blender reimport failed") as error:
            jobs.run(Event(), lambda *_: None, prepare, lambda *_: self.fail("Published invalid GLB"),
                     retain_on_failure=True)
        workspace, = jobs.recovery_root.iterdir()
        self.assertIn(str(workspace), str(error.exception))
        self.assertEqual(read_record(workspace / "request.json", 8192), {"kind": "textured"})
        self.assertEqual(read_record(workspace / "outputs.json", 8192), [str(asset)])
        self.assertEqual(candidate.read_bytes(), b"painted")
        self.assertEqual(self.storage.choices(), [])
        self.assertEqual(list(jobs.queue_root.iterdir()), [])

    def test_startup_archives_interrupted_mesh_jobs_without_deleting_outputs(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        interrupted = jobs.queue_root / "interrupted"
        interrupted.mkdir()
        (interrupted / ".retain-on-failure").touch()
        asset = self.storage.root / "interrupted-bake"
        asset.mkdir()
        (interrupted / "outputs.json").write_text(json.dumps([str(asset)]))
        (interrupted / "asset.glb").write_bytes(b"native model")

        with patch("bark_and_bake.guarded_job.reservation", return_value=nullcontext()):
            self.assertIsNone(jobs.recover())
            self.assertIsNone(jobs.recover())
        self.assertEqual((jobs.recovery_root / interrupted.name / "asset.glb").read_bytes(), b"native model")
        self.assertTrue(asset.is_dir())
        self.assertEqual(list(jobs.queue_root.iterdir()), [])

    def test_image_vram_failure_reports_the_limit_instead_of_loading_progress(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")

        def prepare(folder):
            mib = 1024**2
            (folder / "memory.json").write_text(json.dumps({
                "kind": "image worker peaks", "desktop_reserve_breached": True,
                "peak_adapter_vram_bytes": 16113 * mib, "adapter_total_bytes": 16304 * mib,
                "desktop_reserve_bytes": 2048 * mib,
            }))
            (folder / "progress.json").write_text(json.dumps({"fraction": .59375, "description": "Diffusion 27/48"}))
            (folder / "lifecycle.json").write_text(json.dumps({"version": 1, "settled": False}))
            return [sys.executable, "-c", "import sys; sys.stderr.write('Loading weights: 100%'); sys.exit(75)"], None

        with self.assertRaises(BackendError) as error:
            jobs.run(Event(), lambda *_: None, prepare, lambda *_: self.fail("Unverified PNG was published"))
        self.assertFalse(error.exception.settled)
        self.assertIn("Diffusion 27/48", str(error.exception))
        self.assertIn("16,113 MiB of 16,304 MiB", str(error.exception))
        self.assertIn("2,048 MiB desktop reserve", str(error.exception))
        self.assertIn("cleanup is still unverified", str(error.exception))
        self.assertNotIn("Loading weights", str(error.exception))

    def test_unsettled_worker_does_not_hide_original_error_or_discard_ledger(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        detail = "Paint targeted views: Only 1851 MiB of GPU headroom remains"
        boundaries = [{"boundary": "GPU guard rejected checkpoint", "adapter_vram_free_mib": 1851}]

        def prepare(folder):
            (folder / "memory.json").write_text(json.dumps(boundaries))
            (folder / "response.json").write_text(json.dumps({"error": detail}))
            (folder / "lifecycle.json").write_text(json.dumps({"version": 1, "settled": False}))
            return [sys.executable, "-c", "raise SystemExit(1)"], None

        with self.assertRaisesRegex(BackendError, "Only 1851 MiB") as error:
            jobs.run(Event(), lambda *_: None, prepare, lambda *_: self.fail("Unverified worker published an asset"))
        self.assertFalse(error.exception.settled)
        self.assertIn("cleanup is still unverified", str(error.exception))
        self.assertEqual(len(list(jobs.queue_root.iterdir())), 1)
        trace = read_record(self.root / "last-worker-memory.json", 8192)
        self.assertEqual(trace["boundaries"], boundaries)
        self.assertFalse(trace["settled"])
        with patch("bark_and_bake.guarded_job.reservation", side_effect=ResourceLimit("GPU still busy")):
            self.assertIn("GPU still busy", jobs.recover(startup=False))
            self.assertEqual(len(list(jobs.queue_root.iterdir())), 1)
        with patch("bark_and_bake.guarded_job.reservation", return_value=nullcontext()):
            self.assertIsNone(jobs.recover(startup=False))
        self.assertEqual(list(jobs.queue_root.iterdir()), [])

    def test_checkpoint_library_and_worker_flags(self):
        root = self.root / "checkpoints"
        shape = root / "Model family" / "Shape v1"
        shape.mkdir(parents=True)
        (shape / "config.yaml").write_text("model: {}")
        (shape / "model.fp16.ckpt").write_bytes(b"test")
        library = ModelLibrary(root)
        key = "Model family/Shape v1"
        self.assertEqual(library.choices(), [("Configured default", ""), (key, key)])
        self.assertEqual(library.checkpoint(key), shape)
        (root / "alias").symlink_to(shape, target_is_directory=True)
        for invalid in ("alias", "../checkpoints/Model family/Shape v1", str(shape)):
            with self.assertRaises(ValueError):
                library.checkpoint(invalid)

        config = HunyuanConfig(self.root / "unused.py", Path("/usr/bin/python3"), None, self.root / "art",
                               model_path="default/model", subfolder="default-shape")
        backend = HunyuanWorker(config, self.storage, self.root / "jobs", library)
        selected = replace(self.request, local_model=key)
        with (patch.dict(os.environ, {"BARK_WORKER_SCOPE": "test.scope"}),
              patch("bark_and_bake.guarded_job.current_cgroup", return_value=Path("/test.scope"))):
            default_command, _ = backend._command(Operation.SHAPE, self.root / "request.json")
            command, _ = backend._command(Operation.SHAPE, self.root / "request.json",
                                          backend._model_folder(selected))
        self.assertEqual(default_command[default_command.index("--model_path") + 1], "default/model")
        self.assertEqual(command[command.index("--model_path") + 1], str(shape.parent))
        self.assertEqual(command[command.index("--subfolder") + 1], "Shape v1")
        self.assertIn("scripts.watchdog", command)
        self.assertNotIn("--texgen_model_path", command)
        (shape / "model.fp16.ckpt").unlink()
        self.assertEqual(library.choices(), [("Configured default", "")])
        with self.assertRaisesRegex(BackendError, "model.fp16.ckpt"):
            backend._model_folder(selected)

    def test_legacy_checkpoint_stages_translated_config_for_this_job_only(self):
        checkpoint = self.root / "models" / "hunyuan3d-2mini" / "hunyuan3d-dit-v2-mini"
        checkpoint.mkdir(parents=True)
        config = checkpoint / "config.yaml"
        source = (b"model:\n  target: 'hy3dgen.shapegen.models.Hunyuan3DDiT'\n  note: hy3dgen.shapegen.example\n"
                  b"conditioner:\n  target: hy3dgen.shapegen.models.SingleImageEncoder\n")
        config.write_bytes(source)
        weights = checkpoint / "model.fp16.ckpt"
        weights.write_bytes(b"mock weights")
        backend = HunyuanWorker(HunyuanConfig(self.root / "unused.py", Path("/usr/bin/python3"), None,
                                             self.root / "art"), self.storage, self.root / "jobs")
        job = backend.queue_root / "mini"
        job.mkdir()
        with (patch.dict(os.environ, {"BARK_WORKER_SCOPE": "test.scope", "HY3DGEN_MODELS": "/stock"}),
              patch("bark_and_bake.guarded_job.current_cgroup", return_value=Path("/test.scope"))):
            command, env = backend._command(Operation.TEXTURED, job / "request.json", checkpoint)
            _, default_env = backend._command(Operation.SHAPE, job / "request.json")
        self.assertEqual(command[command.index("--model_path") + 1], checkpoint.parent.name)
        self.assertEqual(command[command.index("--subfolder") + 1], checkpoint.name)
        self.assertEqual(env["HY3DGEN_MODELS"], str(job))
        self.assertEqual(env["HUNYUAN_NOTIFY"], "0")
        self.assertEqual(default_env["HY3DGEN_MODELS"], "/stock")
        staged = job / checkpoint.parent.name / checkpoint.name
        expected = source.replace(b"hy3dgen.shapegen.models.Hunyuan3DDiT", b"hy3dshape.models.Hunyuan3DDiT")
        expected = expected.replace(b"hy3dgen.shapegen.models.SingleImageEncoder",
                                    b"bark_and_bake.legacy_dino.single_image_encoder")
        self.assertEqual((staged / "config.yaml").read_bytes(), expected)
        self.assertEqual((staged / weights.name).readlink(), weights)
        self.assertEqual(config.read_bytes(), source)

    def test_optional_library_appears_next_to_backend(self):
        root = self.root / "checkpoints"
        mini = root / "hunyuan3d-2mini/hunyuan3d-dit-v2-mini"
        mini.mkdir(parents=True)
        for name in ("config.yaml", "model.fp16.ckpt"):
            (mini / name).write_text("test")
        mini_key = "hunyuan3d-2mini/hunyuan3d-dit-v2-mini"
        for profiles, expected in ((PROFILES, ["native:trellis2", "", mini_key, "native:pixal3d"]),
                                   ({}, ["", mini_key])):
            with self.subTest(native=bool(profiles)):
                window = MainWindow(self.controller, "test", library=ModelLibrary(root), native_choices=profiles)
                ui = window.build()
                config = ui.get_config_file()
                selector = next(item["props"] for item in config["components"]
                                if item["type"] == "dropdown" and item["props"]["label"] == "Backend")
                self.assertEqual(selector["value"], expected[0])
                self.assertEqual([key for _, key in selector["choices"]], expected)
                if profiles:
                    slider = next(item for item in config["components"]
                                  if item["props"].get("label") == "TRELLIS.2 sampling steps")
                    self.assertEqual(slider["type"], "slider")
                    self.assertEqual({key: slider["props"][key] for key in ("minimum", "maximum", "step", "value")},
                                     {"minimum": 12, "maximum": 64, "step": 1, "value": 20})
                endpoints = ui.get_api_info()["named_endpoints"]
                for endpoint in ("/generate_shape", "/generate_textured"):
                    params = {param["parameter_name"]: param for param in endpoints[endpoint]["parameters"]}
                    if profiles and endpoint == "/generate_textured":
                        self.assertEqual(params["native_steps"]["parameter_default"], 20)
                    else:
                        self.assertNotIn("native_steps", params)

    def test_browser_generation_preferences_restore_choices_and_legacy_toggles(self):
        self.fake.capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}), contour=True)
        ui = MainWindow(self.controller, "test", library=ModelLibrary(self.root), native_choices=PROFILES).build()
        restore = next(event.fn for event in ui.fns.values() if event.api_name == "restore_settings")

        def settings(payload):
            return {component.label: value for component, value in restore(payload).items()}

        saved = settings({"backend": "", "seed": 4321, "randomize_seed": False, "trellis_steps": 20,
                          "shape_steps": 51, "export_format": "obj"})
        self.assertEqual(saved["Backend"]["value"], "")
        self.assertEqual(saved["Seed"], 4321)
        self.assertFalse(saved["Randomize seed"])
        self.assertEqual(saved["TRELLIS.2 sampling steps"], 20)
        self.assertEqual(saved["Shape steps"], 51)
        self.assertEqual(saved["Format"], "obj")
        self.assertNotIn("Reference", saved)

        for steps in (12, 24, 28, 37, 64):
            with self.subTest(trellis_steps=steps):
                restored = settings({"backend": "native:trellis2", "trellis_steps": steps})
                self.assertEqual(restored["TRELLIS.2 sampling steps"], steps)

        invalid = settings({"backend": "missing/checkpoint", "seed": -1, "trellis_steps": 65})
        self.assertEqual(invalid["Backend"]["value"], "native:trellis2")
        self.assertEqual(invalid["Seed"], 1234)
        self.assertEqual(invalid["TRELLIS.2 sampling steps"], 20)
        self.assertEqual(settings({"trellis_steps": 36.5})["TRELLIS.2 sampling steps"], 20)
        self.assertEqual(settings({})["TRELLIS.2 sampling steps"], 20)

        legacy = settings([True, False, True, True])
        self.assertTrue(legacy["Contour refinement · Experimental"])
        self.assertFalse(legacy["Fullscreen barking"])
        self.assertFalse(legacy["Ray comparison · Experimental"])

    def test_native_options_route_per_request_and_keep_default(self):
        other = ControllableBackend()
        other.output = Result(preview=Path("native.glb"), original=Path("native.glb"))
        router = BackendRouter(self.fake, {"native:pixal3d": other})
        controller = SessionController(router, self.storage)
        request = replace(self.request, backend="native:pixal3d")
        self.assertIs(controller.run(self.page, request, lambda *_: None), other.output)
        self.assertIs(controller.result(self.page), other.output)
        self.assertIs(controller.run(Session(), self.request, lambda *_: None), self.fake.output)
        with self.assertRaisesRegex(BackendError, "not been configured"):
            controller.run(self.page, replace(request, backend="native:unknown"), lambda *_: None)

    def test_native_command_pins_quality_and_forbids_fallback(self):
        native = NativeWorker(self.root / "trellis-cli", self.root / "models",
                              GuardedJobs(self.storage, self.root / "jobs"))
        for profile in PROFILES.values():
            with self.subTest(model=profile.family):
                args = native._command(profile, 1234, self.root, True, "input-alpha")
                for flag, value in (("--backend", "ROCm"), ("--sched", "off"), ("--seed", "1234"),
                                    ("--res", "1024"), ("--tex-res", "1024"), ("--atlas", "4096"),
                                    ("--webp", "off")):
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertIn("--require-gpu", args)
                self.assertIn("--no-texture", native._command(profile, 1234, self.root, False, "threshold"))
        trellis = PROFILES["native:trellis2"]
        self.assertIn("shape_flow_1024.gguf", trellis.required)
        self.assertEqual(trellis.paint, "tex_flow_1024.gguf")

    def test_trellis_surface_detail_is_opt_in_and_reaches_guarded_native_request(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        executable = self.root / "trellis-cli"
        executable.write_text("#!/bin/sh\nprintf '%s\\n' --surface-recovery --normal-map --faces >&2\n")
        executable.chmod(0o700)
        standard_executable = self.root / "standard-cli"
        native = NativeWorker(standard_executable, self.root / "models", jobs, detail_executable=executable)
        self.assertTrue(native.detail_available)
        record = jobs.queue_root / "surface-detail"
        record.mkdir()
        request = replace(self.request, operation=Operation.TEXTURED, backend="native:trellis2", native_detail=True)

        def complete(_cancel, _progress, prepare, finish, *, retain_on_failure):
            self.assertTrue(retain_on_failure)
            prepare(record)
            (record / "asset.glb").touch()
            return finish(record, [{}])

        with (patch.object(native, "_check_installation"), patch.object(jobs, "run", side_effect=complete),
              patch("bark_and_bake.native_backend.supervised")):
            result = native.run(request, Event(), lambda *_: None)
        self.assertEqual(result.report["params"]["face_target"], 450_000)
        run = read_record(record / "native.json", 8192)
        self.assertEqual(run["host_working_mib"], 14 * 1024)
        self.assertTrue(run["surface_detail"])
        self.assertEqual(run["command"][0], str(executable))
        self.assertEqual(run["command"][-5:], ["--surface-recovery", "--faces", "450000", "--normal-map", "on"])
        standard = native._command(PROFILES["native:trellis2"], 1234, self.root, True, "input-alpha")
        self.assertEqual(standard[0], str(standard_executable))
        self.assertNotIn("--surface-recovery", standard)
        for other in (replace(request, backend="native:pixal3d"), replace(request, operation=Operation.SHAPE)):
            with self.assertRaisesRegex(BackendError, "patched TRELLIS.2 CLI"):
                native.run(other, Event(), lambda *_: None)

        def params(available, endpoint):
            view = MainWindow(self.controller, "test", library=ModelLibrary(self.root), native_choices=PROFILES,
                              native_detail_available=available).build()
            return {p["parameter_name"]: p for p in view.get_api_info()["named_endpoints"][endpoint]["parameters"]}

        self.assertIs(params(True, "/generate_textured")["native_detail"]["parameter_default"], False)
        self.assertNotIn("native_detail", params(False, "/generate_textured"))
        self.assertNotIn("native_detail", params(True, "/generate_shape"))

    def test_surface_detail_report_does_not_credit_failed_bake(self):
        log = self.root / "native.log"
        valid = "  surface recovery: direct=1200 recovered=243 weak=91 unresolved=22\n"
        normal = "  normal bake: 1540 texels (16 no facing shell hit within radius -> flat, 5 hemisphere flips) in 0.3s\n"
        log.write_text(valid + normal)
        report = surface_detail_report(log, 4096)
        self.assertEqual(report["texels"]["recovered"], 243)
        self.assertEqual(report["normal_projection"]["flat_fallback"], 16)
        log.write_text(valid + "  surface recovery: fallback\n")
        self.assertEqual(surface_detail_report(log, None), {"status": "fallback", "normal_map": None})

    def test_trellis_rejects_invalid_textured_step_counts(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        native = NativeWorker(self.root / "trellis-cli", self.root / "models", jobs)
        for steps in (11, 65, 36.5, True, "36", float("nan")):
            with self.subTest(steps=steps), patch.object(jobs, "run") as run:
                request = replace(self.request, operation=Operation.TEXTURED, backend="native:trellis2",
                                  native_steps=steps)
                with self.assertRaisesRegex(ValueError, r"TRELLIS\.2 sampling steps must be an integer from 12 through 64"):
                    native.run(request, Event(), lambda *_: None)
                run.assert_not_called()

    def test_native_jobs_preserve_real_alpha_and_automatically_matte_opaque_references(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        models = self.root / "models"
        models.mkdir()
        native = NativeWorker(self.root / "trellis-cli", models, jobs)
        matted = Image.new("RGBA", (16, 16), (45, 80, 123, 0))
        matted.putpixel((8, 8), (45, 80, 123, 255))
        opaque = matted.convert("RGB")
        transparent = Image.new("RGBA", (16, 16), (45, 80, 123, 0))
        cases = (
            (opaque, None, "threshold", "RGBA"),
            (opaque, b"invalid", "threshold", "RGBA"),
            (opaque, b"GGUF", "birefnet", "RGBA"),
            (matted, b"GGUF", "input-alpha", "RGBA"),
            (transparent, b"GGUF", "birefnet", "RGB"),
        )
        for index, (image, weights, background, staged_mode) in enumerate(cases):
            with self.subTest(background=background, staged_mode=staged_mode):
                if weights is not None:
                    (models / "birefnet.gguf").write_bytes(weights)
                folder = jobs.queue_root / f"job-{index}"
                folder.mkdir()

                def complete(_cancel, _progress, prepare, finish, *, retain_on_failure):
                    self.assertTrue(retain_on_failure)
                    prepare(folder)
                    (folder / "asset.glb").touch()
                    return finish(folder, [{}])

                request = replace(self.request, backend="native:trellis2", image=image)
                with (patch.object(native, "_check_installation"),
                      patch.object(jobs, "run", side_effect=complete),
                      patch("bark_and_bake.native_backend.supervised")):
                    result = native.run(request, Event(), lambda *_: None)
                self.assertEqual(result.report["params"]["background_removal"], background)
                record = read_record(folder / "native.json", 8192)
                self.assertTrue(record["close_geometry"])
                command = record["command"]
                flag = command[command.index("--bg-removal") + 1]
                self.assertEqual(flag, "birefnet" if background == "birefnet" else "threshold")
                with Image.open(folder / "reference.png") as staged:
                    self.assertEqual(staged.mode, staged_mode)
                    self.assertEqual(staged.tobytes(), image.convert(staged_mode).tobytes())

    def test_trellis_publishes_closed_geometry_and_keeps_the_textured_glb(self):
        jobs = GuardedJobs(self.storage, self.root / "jobs")
        native = NativeWorker(self.root / "trellis-cli", self.root / "models", jobs)
        source = {"number_of_faces": 12, "mesh_topology": {"edge_watertight": False}}
        closed = {"number_of_faces": 20, "mesh_topology": {"edge_watertight": True}, "status": "closed"}
        rejected = {"status": "rejected", "reason": "Test rejection"}
        for index, (op, finish_report, requested_steps, expected_steps) in enumerate((
            (Operation.TEXTURED, closed, 16, 16), (Operation.SHAPE, closed, 20, 12),
            (Operation.TEXTURED, rejected, 20, 20), (Operation.SHAPE, rejected, None, 12),
            (Operation.TEXTURED, closed, None, 20), (Operation.SHAPE, closed, 64, 12),
            (Operation.TEXTURED, closed, 24, 24), (Operation.TEXTURED, closed, 28, 28),
            (Operation.TEXTURED, closed, 12, 12), (Operation.TEXTURED, closed, 37, 37),
            (Operation.TEXTURED, closed, 64, 64),
        )):
            with self.subTest(operation=op, finish=finish_report["status"], steps=requested_steps):
                folder = jobs.queue_root / f"trellis-{index}"
                folder.mkdir()

                def complete(_cancel, _progress, prepare, finish, *, retain_on_failure):
                    self.assertTrue(retain_on_failure)
                    prepare(folder)
                    (folder / "asset.glb").write_bytes(b"native")
                    (folder / "closed.glb").write_bytes(b"closed")
                    return finish(folder, [{**source, "geometry_finish": finish_report}])

                request = replace(self.request, operation=op, backend="native:trellis2", native_steps=requested_steps)
                with (patch.object(native, "_check_installation"),
                      patch.object(jobs, "run", side_effect=complete),
                      patch("bark_and_bake.native_backend.supervised")):
                    result = native.run(request, Event(), lambda *_: None)
                command = read_record(folder / "native.json", 8192)["command"]
                self.assertEqual(command[command.index("--steps") + 1], str(expected_steps))
                self.assertEqual(result.report["params"]["steps"], expected_steps)
                if op == Operation.TEXTURED:
                    for flag, value in (("--res", "1024"), ("--tex-res", "1024"), ("--atlas", "4096"),
                                        ("--webp", "off")):
                        self.assertEqual(command[command.index(flag) + 1], value)
                if finish_report is closed:
                    self.assertEqual(result.raw.read_bytes(), b"closed")
                elif op == Operation.TEXTURED:
                    self.assertIsNone(result.raw)
                else:
                    self.assertEqual(result.raw.read_bytes(), b"native")
                if op == Operation.TEXTURED:
                    self.assertEqual(result.original.read_bytes(), b"native")
                    self.assertEqual(result.preview, result.original)
                    self.assertEqual(result.report["mesh_topology"], source["mesh_topology"])
                elif finish_report is closed:
                    self.assertEqual(result.report["mesh_topology"], closed["mesh_topology"])
                    self.assertEqual(result.report["native_mesh_topology"], source["mesh_topology"])
                saved = self.storage.open(result.preview.parent.name)
                self.assertEqual((saved.raw, saved.preview, saved.original),
                                 (result.raw, result.preview, result.original))

    def test_native_closed_geometry_rejects_an_open_export(self):
        with (patch("bark_and_bake.native_runner.shutil.which", return_value="/usr/bin/blender"),
              patch("bark_and_bake.native_runner.subprocess.run") as run,
              patch("bark_and_bake.native_runner.mesh_report",
                    return_value={"mesh_topology": {"edge_watertight": False, "winding_conflicts": 0}})):
            result = closed_geometry(self.root)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("closed-edge", result["reason"])
        self.assertEqual(run.call_args.kwargs["timeout"], 45)

    def test_native_vram_preflight_starts_no_engine_when_headroom_is_low(self):
        counter = self.root / "mem_info_vram_used"
        record = {"host_working_mib": 12 * 1024, "gpu_working_mib": 9 * 1024}
        with (patch.dict(os.environ, {"HUNYUAN_VRAM_RESERVE_MIB": "2048"}),
              patch("bark_and_bake.native_runner.required_worker_scope",
                    return_value=(self.root, self.root, 18 * GIB, 20 * GIB, 0)),
              patch("bark_and_bake.native_runner.amd_counter", return_value=counter),
              patch("bark_and_bake.native_runner.vram_users", return_value=Counter(blender=4 * GIB)) as apps,
              patch("bark_and_bake.native_runner.subprocess.Popen") as process):
            counter.write_text(str(12 * GIB))
            total = counter.with_name("mem_info_vram_total")
            total.write_text(str(16 * GIB))
            with self.assertRaisesRegex(ResourceLimit, r"4,096 MiB free.*11,264 MiB.*blender") as shortage:
                run_native(record, self.root)
            self.assertIn("closing unneeded apps", str(shortage.exception))

            counter.write_text("0")
            total.write_text(str(8 * GIB))
            with self.assertRaisesRegex(ResourceLimit, r"exceeds GPU memory capacity .*8,192 MiB") as too_small:
                run_native(record, self.root)
            self.assertNotIn("closing", str(too_small.exception))
            apps.assert_called_once()
            process.assert_not_called()

    def test_reclamation_allows_bounded_desktop_drift_only_after_scope_removal(self):
        scope = self.root / "bark-inference-test.scope"
        scope.mkdir()
        events = scope / "cgroup.events"
        events.write_text("populated 1\n")
        stats = scope / "memory.stat"
        stats.write_text(f"anon {80 * MIB}\nshmem 0\n")
        marker = {"boot": "current", "scope": scope.name, "vram": {"gpu": 2 * GIB}}
        latest = {"gpu": 2 * GIB + 900 * MIB}
        with (patch("hy3dpaint.residency.boot_id", return_value="current"),
              patch("hy3dpaint.residency.CGROUP_ROOT", self.root),
              patch("hy3dpaint.residency.counters", return_value=latest)):
            self.assertIn("contains processes", reclamation_issue(marker))
            events.write_text("populated 0\n")
            self.assertIn("holds system RAM", reclamation_issue(marker))
            stats.write_text("anon 0\nshmem 0\n")
            self.assertIn("768 MiB allowed", reclamation_issue(marker))
            events.unlink()
            stats.unlink()
            scope.rmdir()
            self.assertIsNone(reclamation_issue(marker))
            latest["gpu"] = 2 * GIB + 1100 * MIB
            self.assertIn("1,100 MiB above", reclamation_issue(marker))
            latest.clear()
            self.assertIn("counter is unavailable", reclamation_issue(marker))

    def test_reclamation_credits_private_drm_growth_only_for_matching_removed_scope(self):
        marker_path = self.root / "bark-inference-reclamation.json"
        scope = self.root / "bark-inference-test.scope"
        scope.mkdir()
        (scope / "cgroup.events").write_text("populated 0\n")
        (scope / "memory.stat").write_text("anon 0\nshmem 0\n")
        current = {"gpu": 4 * GIB}
        with (patch("hy3dpaint.residency.boot_id", return_value="current"),
              patch("hy3dpaint.residency.CGROUP_ROOT", self.root),
              patch("hy3dpaint.residency.counters", side_effect=lambda: current.copy()),
              patch("hy3dpaint.residency.desktop_vram", return_value=900 * MIB) as desktop):
            start_reclamation(marker_path, scope.name)
            marker = read_marker(marker_path)
            self.assertEqual(set(marker), {"boot", "scope", "vram"})
            self.assertEqual(read_desktop_vram(marker_path, dict(marker, scope="another.scope")), {})
            baseline = read_desktop_vram(marker_path, marker)
            self.assertEqual(baseline, {"gpu": 900 * MIB})
            current["gpu"] += 1181 * MIB
            desktop.return_value += 400 * MIB
            self.assertIn("768 MiB allowed", reclamation_issue(marker, baseline))
            (scope / "cgroup.events").unlink()
            (scope / "memory.stat").unlink()
            scope.rmdir()
            self.assertIn("1,181 MiB above", reclamation_issue(marker))
            desktop.return_value = 1000 * MIB
            self.assertIn("Unattributed GPU usage is 1,081 MiB", reclamation_issue(marker, baseline))
            desktop.return_value = 1300 * MIB
            verify_reclamation(marker_path, timeout=0)
            self.assertFalse(marker_path.exists())
            self.assertFalse((self.root / "bark-inference-desktop-vram.json").exists())

    def test_vram_diagnostics_group_app_clients_on_the_selected_gpu(self):
        pci = "0000:03:00.0"
        for pid, name, fdinfo in (
            ("100", "blender", {1: (pci, 1, 2048), 2: (pci, 1, 2048)}),
            ("200", "blender", {1: (pci, 2, 1024), 2: ("0000:04:00.0", 3, 4096)}),
            ("300", "brave", {1: (pci, 3, 512)}),
        ):
            proc = self.root / pid
            folder = proc / "fdinfo"
            folder.mkdir(parents=True)
            (proc / "comm").write_text(name)
            for fd, (device, client, kib) in fdinfo.items():
                (folder / str(fd)).write_text(
                    f"drm-driver:\tamdgpu\ndrm-pdev:\t{device}\ndrm-client-id:\t{client}\n"
                    f"drm-resident-vram:\t{kib} KiB\n"
                    + ("drm-shared-vram:\t512 KiB\n" if name == "blender" else "")
                )
        self.assertEqual(vram_users(pci, self.root), {"blender": 3 * 1024**2, "brave": 512 * 1024})
        self.assertEqual(vram_users(pci, self.root, private=True), {"blender": 2 * 1024**2})

    def test_native_progress_tracks_cascade_and_pbr_steps_from_streamed_logs(self):
        events = []
        tracker = NativeProgress(textured=True, update=lambda portion, label: events.append((portion, label)))
        log = b"\r\n".join([
            b"[1/6] preprocess reference.png",
            b"[2/6] DINOv3 conditioning",
            b"[3/6] sparse-structure flow + decode",
            b"      [flow] [....] 0/2    0.0s starting",
            b"      [flow] [##..] 1/2    0.5s",
            b"      [flow] [####] 2/2    1.0s",
            b"[4/7] shape SLAT flow (LR 512 -> upsample -> HR 1024 cascade, max_tok=12288)",
            b"      [flow] [....] 0/2    0.0s",
            b"      [flow] [##..] 1/2    0.5s",
            b"      [flow] [####] 2/2    1.0s",
            b"      upsampled coords @res512=190497 -> quantized @res1024 (grid 64) = 5377 tokens",
            b"      [flow] [....] 0/2    0.0s",
            b"      [flow] [##..] 1/2    0.5s",
            b"      [flow] [####] 2/2    1.0s",
            b"[5/7] FlexiDualGrid shape decode -> mesh @res1024",
            b"[6/7] texture SLAT flow + PBR decode",
            b"      [flow] [....] 0/2    0.0s",
            b"      [flow] [##..] 1/2    0.5s",
            b"      [flow] [####] 2/2    1.0s",
            b"[7/7] write asset.glb",
            b"  uv_bake: 5 components (0 tiny, 0 faces -> strip S=0)",
            b"  uv_bake: atlas 4096x4096 (xatlas 1124x1128), Vo=192937 Fo=297982",
            b"",
        ])
        for offset in range(0, len(log), 13):
            tracker.feed(log[offset:offset + 13])
        self.assertEqual([portion for portion, _ in events], sorted(portion for portion, _ in events))
        labels = [label for _, label in events]
        for expected in ("Sample sparse structure", "Sample coarse geometry", "Refine high-resolution geometry",
                         "Sample PBR materials"):
            self.assertIn(f"{expected} · step 1/2", labels)
        self.assertIn("Unwrap UVs and bake the atlas", labels)
        self.assertEqual(events[-1], (.90, "Encode textures and write the GLB"))

    def test_native_shape_progress_skips_texture_stages(self):
        events = []
        tracker = NativeProgress(textured=False, update=lambda portion, label: events.append((portion, label)))
        tracker.feed(b"[4/7] shape SLAT flow (512)\n"
                     b"  [flow] [....] 0/2\n  [flow] [##..] 1/2\n  [flow] [####] 2/2\n"
                     b"[5/7] FlexiDualGrid shape decode -> mesh @res512\n[7/7] write asset.glb\n")
        self.assertIn((.55, "Sample geometry · step 1/2"), events)
        self.assertEqual(events[-1], (.88, "Export geometry"))
        self.assertFalse(any("PBR" in label for _, label in events))

    def test_native_glb_checks_embedded_lossless_atlas(self):
        png = BytesIO()
        Image.new("RGB", (4, 4)).save(png, format="PNG")
        payload = png.getvalue()
        positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        indices = struct.pack("<3I", 0, 1, 2)
        unpadded = positions + indices + payload
        binary = unpadded + bytes(-len(unpadded) % 4)
        data = json.dumps({
            "buffers": [{"byteLength": len(unpadded)}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                  "metallicRoughnessTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"mimeType": "image/png", "bufferView": 2}],
            "bufferViews": [{"byteLength": len(positions)},
                            {"byteOffset": len(positions), "byteLength": len(indices)},
                            {"byteOffset": len(positions) + len(indices), "byteLength": len(payload)}],
        }).encode()
        data += b" " * (-len(data) % 4)
        output = self.root / "native.glb"
        output.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(data) + len(binary))
                           + struct.pack("<I4s", len(data), b"JSON") + data
                           + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)
        report = mesh_report(output, 4)
        self.assertEqual(report["number_of_faces"], 1)
        self.assertEqual(report["mesh_topology"]["boundary_edges"], 3)
        self.assertFalse(report["mesh_topology"]["edge_watertight"])
        with self.assertRaisesRegex(ValueError, "atlas size"):
            mesh_report(output, 8)
        with patch("bark_and_bake.native_runner.PREVIEW_GLB_LIMIT", 128):
            report = mesh_report(output, 4)
            self.assertFalse(report["previewable"])
            self.assertEqual(report["mesh_topology"]["boundary_edges"], 3)
        with (patch("bark_and_bake.native_runner.TOPOLOGY_ELEMENT_LIMIT", 1),
              patch("bark_and_bake.native_runner.closed_geometry") as close):
            report = mesh_report(output, 4)
            self.assertEqual(report["number_of_faces"], 1)
            self.assertEqual(report["mesh_topology"]["status"], "skipped")
            self.assertIsNone(report["mesh_topology"]["edge_watertight"])
            self.assertEqual(checked_geometry(self.root, report)["status"], "skipped")
            close.assert_not_called()
        with patch("bark_and_bake.native_runner.NATIVE_GLB_LIMIT", 128):
            with self.assertRaisesRegex(ValueError, "generated GLBs are limited"):
                mesh_report(output, 4)

    def test_native_topology_distinguishes_seams_holes_and_nonmanifold_edges(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        split_vertices = vertices[faces.ravel()]
        split_faces = np.arange(len(split_vertices)).reshape(-1, 3)
        closed = topology_report(split_vertices, split_faces)
        self.assertTrue(closed["edge_watertight"])
        self.assertEqual(closed["winding_conflicts"], 0)
        open_mesh = topology_report(vertices, faces[:-1])
        self.assertFalse(open_mesh["edge_watertight"])
        self.assertEqual(open_mesh["boundary_edges"], 3)
        doubled = topology_report(vertices, np.concatenate([faces, faces[:1]]))
        self.assertFalse(doubled["edge_watertight"])
        self.assertEqual(doubled["nonmanifold_edges"], 3)
        self.assertEqual(doubled["duplicate_triangles"], 1)
        reversed_face = faces.copy()
        reversed_face[0] = faces[0, ::-1]
        self.assertEqual(topology_report(vertices, reversed_face)["winding_conflicts"], 3)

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
