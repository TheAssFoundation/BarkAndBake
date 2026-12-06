# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from bark_and_bake.controller import Session, SessionController
from bark_and_bake.image_backend import Reference
from bark_and_bake.image_models import PROFILES, validate_settings
from bark_and_bake.image_runner import IMAGE_GPU_HEADROOM, decode_workspace, sample_resources
from bark_and_bake.models import BackendError, Cancelled, Capabilities, GenerationRequest, Operation, Result
from bark_and_bake.storage import AssetStorage
from hy3dpaint.host_memory import GIB, MIB


def png(color):
    with BytesIO() as stream:
        Image.new("RGB", (256, 256), color).save(stream, "PNG")
        return stream.getvalue()


class ImageWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.storage = AssetStorage(Path(folder.name))
        self.session = Session()
        self.mesh_calls = []
        backend = SimpleNamespace(capabilities=Capabilities(frozenset({Operation.SHAPE})), run=self.mesh)
        self.reference = Reference(png("magenta"), {"source": "generated", "settings": {"seed": 17}})
        worker = SimpleNamespace(run=lambda *_: self.reference)
        self.controller = SessionController(backend, self.storage, worker)

    def mesh(self, request, _cancel, _progress):
        self.mesh_calls.append(request.image.getpixel((0, 0)))
        folder = self.storage.root / "verified"
        folder.mkdir(exist_ok=True)
        raw = folder / "white_mesh.glb"
        raw.write_bytes(b"mesh")
        return Result(raw=raw)

    def generate_image(self):
        return self.controller.generate_image(self.session, "test", {}, None, lambda *_: None)

    def generate_mesh(self):
        return self.controller.run(self.session, GenerationRequest(Operation.SHAPE, Image.new("RGB", (64, 64))),
                                   lambda *_: None)

    def test_review_is_authoritative_and_provenance_reaches_mesh(self):
        ref, identity, accepted = self.generate_image()
        self.assertFalse(accepted)
        self.assertIs(ref, self.reference)
        with self.assertRaisesRegex(BackendError, "Accept the reviewed reference"):
            self.generate_mesh()
        self.assertEqual(self.mesh_calls, [])
        with self.assertRaisesRegex(BackendError, "current image"):
            self.controller.accept_reference(self.session, "stale")
        self.controller.accept_reference(self.session, identity)
        result = self.generate_mesh()
        self.assertEqual(self.mesh_calls, [(255, 0, 255)])
        self.assertEqual(result.report["reference_provenance"]["settings"]["seed"], 17)
        saved = Path(self.controller.save_reference(self.session, identity))
        self.assertEqual(hashlib.sha256(saved.read_bytes()).digest(), hashlib.sha256(ref.png).digest())
        self.assertEqual(Path(self.controller.save_reference(self.session, identity)), saved)

    def test_cancelled_regeneration_holds_reference_and_mesh(self):
        previous, identity, _ = self.generate_image()
        self.controller.accept_reference(self.session, identity)
        mesh = self.generate_mesh()
        started = Event()
        errors = []

        def waiting(_key, _settings, _source, cancel, _progress):
            started.set()
            if cancel.wait(4):
                raise Cancelled("cancelled")
            raise BackendError("test did not cancel")

        def regenerate():
            try:
                self.generate_image()
            except BackendError as error:
                errors.append(error)

        self.controller.image_worker.run = waiting
        thread = Thread(target=regenerate)
        thread.start()
        try:
            self.assertTrue(started.wait(3))
            with self.assertRaisesRegex(BackendError, "already has"):
                self.generate_mesh()
        finally:
            self.controller.cancel(self.session)
            thread.join(5)
        self.assertIsInstance(errors[0], Cancelled)
        self.assertEqual(self.controller.reference(self.session), (previous, identity, True))
        self.assertIs(self.controller.result(self.session), mesh)

    def test_profile_admission_leaves_requested_quality_and_seed_unchanged(self):
        model = PROFILES["z-image"]
        settings = validate_settings(model, dict(prompt="Ceramic prop", width=1536, height=1024, steps=50,
                                                 seed=213, randomize=False), has_image=False)
        self.assertEqual((settings["width"], settings["height"], settings["steps"], settings["seed"]),
                         (1536, 1024, 50, 213))
        self.assertEqual(settings["vae_device"], "cpu")
        self.assertFalse(settings["tiled_vae"])
        self.assertEqual(validate_settings(model, {"prompt": "Ceramic prop", "vae_device": "gpu"},
                                           has_image=False)["vae_device"], "gpu")
        for key, profile in PROFILES.items():
            if profile.pipeline == "ZImagePipeline":
                continue
            with self.subTest(profile=key):
                has_image = profile.use == "edit"
                options = {"prompt": "Ceramic prop", "width": 512, "height": 768, "randomize": False, "seed": 17}
                self.assertEqual(validate_settings(profile, options, has_image=has_image)["vae_device"], "cpu")
                migrated = validate_settings(profile, {**options, "vae_device": "gpu"}, has_image=has_image)
                self.assertEqual((migrated["vae_device"], migrated["width"], migrated["height"], migrated["seed"]),
                                 ("cpu", 512, 768, 17))
        with self.assertRaisesRegex(ValueError, "decoding device"):
            validate_settings(model, {"prompt": "Ceramic prop", "vae_device": "unknown"}, has_image=False)
        with self.assertRaisesRegex(ValueError, "requires an input"):
            validate_settings(PROFILES["qwen-image-edit-2511"], {"prompt": "Make it blue"}, has_image=False)
        with self.assertRaisesRegex(ValueError, "does not support"):
            validate_settings(model, {"prompt": "Ceramic prop", "offload": "disk"}, has_image=False)
        with self.assertRaisesRegex(ValueError, "increments of 16"):
            validate_settings(model, {"prompt": "Ceramic prop", "width": 1025}, has_image=False)

    def test_image_guard_aborts_before_desktop_reserve_but_not_during_cpu_decode(self):
        root = self.storage.root
        total, reserve = 16 * GIB, 2 * GIB
        counter, trace, abort = (root / name for name in ("mem_info_vram_used", "memory.json", "abort"))
        counter.with_name("mem_info_vram_total").write_text(str(total))
        (root / "memory.swap.current").write_text("0")
        host = SimpleNamespace(control=root, scope=root, usage=lambda: 0, resident=lambda: 0)
        sample = SimpleNamespace(total=64 * GIB, available=32 * GIB, swap_used=0)
        with patch("bark_and_bake.image_runner.host_sample", return_value=sample):
            counter.write_text(str(total - reserve - IMAGE_GPU_HEADROOM // 2))
            with sample_resources(host, counter, reserve, trace) as stats:
                self.assertTrue(stats["gpu_guard_tripped"])
                self.assertNotIn("desktop_reserve_breached", stats)
                self.assertTrue(abort.exists())
            abort.unlink()
            counter.write_text(str(total - reserve - GIB))
            with sample_resources(host, counter, reserve, trace) as stats:
                stats["decode_device"] = "cpu"
                counter.write_text(str(total - reserve + 128 * MIB))
            self.assertFalse(abort.exists())
            self.assertNotIn("gpu_guard_tripped", stats)

    def test_decode_workspace_honors_tiling_and_precision(self):
        sizes = {"height": 1536, "width": 1024, "precision": "bf16", "tiled_vae": False}
        vae = SimpleNamespace(tile_sample_min_height=256, tile_sample_min_width=512)
        full = decode_workspace(sizes, vae)
        tiled = decode_workspace({**sizes, "tiled_vae": True}, vae)
        fp32 = decode_workspace({**sizes, "precision": "fp32"}, vae)
        self.assertGreater(full, tiled)
        self.assertGreater(fp32, full)
