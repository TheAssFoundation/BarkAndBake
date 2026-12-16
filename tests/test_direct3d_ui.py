# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""How Direct3D-V3 appears in the workspace. Needs Gradio, but no weights, GPU or network."""

from contextlib import redirect_stdout
import inspect
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from bark_and_bake.application import Application
from bark_and_bake.backends import HunyuanConfig
from bark_and_bake.controller import Session, SessionController
from bark_and_bake.direct3d import DIRECT3D_BACKEND
from bark_and_bake.model_library import ModelLibrary
from bark_and_bake.models import BackendError, Capabilities, Operation, Result
from bark_and_bake.native_backend import Direct3DProfile, Direct3DWorker, PROFILES
from bark_and_bake.storage import AssetStorage
from bark_and_bake.ui import MainWindow
from hy3dpaint.residency import write_json
from tests import direct3d_fixture


LABELS = {
    "d3d_resolution": "Direct3D-V3 geometry resolution", "d3d_budget": "Direct3D-V3 patch budget",
    "d3d_steps": "Direct3D-V3 steps", "d3d_guidance": "Direct3D-V3 guidance", "d3d_trellis_steps": "TRELLIS.2 steps",
    "d3d_texture": "PBR field resolution", "d3d_faces": "Textured mesh triangles",
    "d3d_normal": "Bake a normal map from the dense surface", "d3d_shape": "Reuse a saved Direct3D-V3 shape",
    "d3d_geometry": "Geometry reference · optional",
}


class Recorder:
    name = "Recorder"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))

    def __init__(self):
        self.requests = []
        self.result = Result()

    def run(self, request, _cancelled, _progress):
        self.requests.append(request)
        return self.result


class Direct3DInterfaceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.storage = AssetStorage(self.root / "saves")
        self.backend = Recorder()
        self.controller = SessionController(self.backend, self.storage)
        (self.root / "library").mkdir()
        self.library = ModelLibrary(self.root / "library")
        self.choices = {**PROFILES, DIRECT3D_BACKEND: Direct3DProfile()}

    def window(self, choices=None, **options):
        return MainWindow(self.controller, "test", library=self.library,
                          native_choices=self.choices if choices is None else choices, **options)

    @staticmethod
    def component(ui, label):
        return next((block for block in ui.blocks.values() if getattr(block, "label", None) == label), None)

    @staticmethod
    def event(ui, name):
        return next(event for event in ui.fns.values() if event.api_name == name)

    def saved_shape(self, name="Saved"):
        folder = self.storage.root / name.lower()
        folder.mkdir()
        (folder / "white_mesh.glb").write_bytes(b"glTF")
        Image.new("RGB", (8, 8)).save(folder / "reference.png")
        write_json(folder / "generation_report.json",
                   {"asset_name": name, "direct3d": {"geometry": {"requested": {"resolution": 1024}}}})
        return folder.name

    def test_backend_and_controls_appear_only_when_the_runtime_is_configured(self):
        ui = self.window().build()
        backend = self.component(ui, "Backend")
        self.assertEqual([key for _, key in backend.choices][-1], DIRECT3D_BACKEND)
        self.assertEqual(backend.value, "native:trellis2")
        for label in LABELS.values():
            self.assertIsNotNone(self.component(ui, label), label)
        self.assertEqual(self.component(ui, "Direct3D-V3 patch budget").value, 60_000)
        plain = self.window(PROFILES).build()
        self.assertNotIn(DIRECT3D_BACKEND, [key for _, key in self.component(plain, "Backend").choices])
        for label in LABELS.values():
            self.assertIsNone(self.component(plain, label), label)
        only = self.window({DIRECT3D_BACKEND: Direct3DProfile()}).build()
        self.assertEqual([key for _, key in self.component(only, "Backend").choices], ["", DIRECT3D_BACKEND])

    def test_every_generation_input_reaches_its_own_parameter(self):
        for native in (PROFILES, {}):
            for detail in (False, True):
                ui = self.window({**native, DIRECT3D_BACKEND: Direct3DProfile()}, native_detail_available=detail).build()
                for name in ("generate_shape", "generate_textured"):
                    with self.subTest(native=bool(native), detail=detail, endpoint=name):
                        event = self.event(ui, name)
                        parameters = [key for key in inspect.signature(event.fn).parameters if key != "progress"]
                        self.assertEqual(len(parameters), len(event.inputs))
                        labels = {key: getattr(block, "label", None) for key, block in zip(parameters, event.inputs)}
                        self.assertEqual({key: labels[key] for key in LABELS}, LABELS)
                        textured = bool(native) and name == "generate_textured"
                        self.assertEqual(labels["native_steps"], "TRELLIS.2 sampling steps" if textured else None)
                        self.assertEqual(labels["native_detail"],
                                         "TRELLIS.2 Surface Detail · Experimental" if textured and detail else None)
                        self.assertEqual(labels["local_model"], "Backend")

    def test_api_lists_direct3d_parameters_only_when_configured(self):
        def parameters(window, endpoint):
            info = window.build().get_api_info()["named_endpoints"][endpoint]["parameters"]
            return {item["parameter_name"]: item.get("parameter_default") for item in info}

        configured = parameters(self.window(), "/generate_textured")
        self.assertEqual((configured["d3d_resolution"], configured["d3d_budget"], configured["d3d_steps"],
                          configured["d3d_guidance"], configured["d3d_normal"], configured["native_steps"]),
                         (1024, 60_000, 15, 4.0, True, 20))
        shape = parameters(self.window(), "/generate_shape")
        self.assertEqual(shape["d3d_texture"], 1024)
        self.assertNotIn("native_steps", shape)
        self.assertFalse(any(name.startswith("d3d_") for name in parameters(self.window(PROFILES), "/generate_textured")))

    def generate(self, operation=Operation.TEXTURED, image=True, **options):
        values = dict(image=Image.new("RGB", (64, 64)) if image else None, name="Sidekick", steps=45, guidance=5.,
                      seed=77, octree=256, chunks=8000, randomize=False, background=True, paint_faces=160_000,
                      paint_steps=23, automatic=False, contour=False, strength=.6, iterations=24, rays=False,
                      bark=False, prompt="", front=None, back=None, left=None, right=None,
                      local_model=DIRECT3D_BACKEND, session=Session(), progress=lambda *_, **__: None)
        with patch("bark_and_bake.ui.notify_generation"):
            output = self.window()._generation_callback(operation)(**values, **options)
        return self.backend.requests[-1], output

    def test_selected_settings_reach_the_backend(self):
        clay = Image.new("RGB", (64, 64), "blue")
        request, _ = self.generate(d3d_resolution=1536, d3d_budget=120_000., d3d_steps=20., d3d_guidance=5.5,
                                   d3d_trellis_steps=24, d3d_texture=512, d3d_faces=450_000, d3d_normal=False,
                                   d3d_shape="", d3d_geometry=clay)
        settings = request.direct3d
        self.assertEqual(request.backend, DIRECT3D_BACKEND)
        self.assertEqual((settings.resolution, settings.patch_budget, settings.steps, settings.guidance,
                          settings.trellis_steps, settings.texture_resolution, settings.atlas, settings.faces,
                          settings.normal_map, settings.reuse_shape), (1536, 120_000, 20, 5.5, 24, 512, 4096, 450_000,
                                                                       False, None))
        self.assertIs(type(settings.patch_budget), int)
        self.assertIs(settings.geometry_image, clay)
        self.assertEqual((request.shape.seed, request.shape.randomize, request.shape.remove_background), (77, False, False))
        default, _ = self.generate(Operation.SHAPE)
        self.assertEqual((default.direct3d.resolution, default.direct3d.patch_budget, default.direct3d.steps), (1024, 60_000, 15))
        other = self.backend.requests
        self.window()._generation_callback(Operation.SHAPE)  # Building a callback sends nothing.
        self.assertIs(other, self.backend.requests)

    def test_other_backends_never_receive_direct3d_settings(self):
        values = dict(image=Image.new("RGB", (64, 64)), name="", steps=45, guidance=5., seed=77, octree=256,
                      chunks=8000, randomize=False, background=True, paint_faces=160_000, paint_steps=23,
                      automatic=False, contour=False, strength=.6, iterations=24, rays=False, bark=False, prompt="",
                      front=None, back=None, left=None, right=None, session=Session(), progress=lambda *_, **__: None)
        with patch("bark_and_bake.ui.notify_generation"):
            for backend in ("native:trellis2", ""):
                self.window()._generation_callback(Operation.SHAPE)(**values, local_model=backend, d3d_resolution=1536)
                self.assertIsNone(self.backend.requests[-1].direct3d)

    def test_a_saved_shape_can_be_painted_without_a_reference_on_the_page(self):
        shape = self.saved_shape()
        request, _ = self.generate(image=False, d3d_shape=shape)
        self.assertEqual(request.direct3d.reuse_shape, shape)
        self.assertIsNone(request.image)
        session = Session()
        self.controller.import_reference(session, Image.new("RGB", (64, 64), "red"))
        page = self.controller._page(session)
        page.accepted = False  # A new, unreviewed reference must not block or relabel a saved shape.
        folder = self.storage.root / "painted"
        folder.mkdir()
        (folder / "textured_mesh.glb").write_bytes(b"glTF")
        self.backend.result = Result(original=folder / "textured_mesh.glb")
        result = self.controller.run(session, request, lambda *_: None)
        self.assertIsNone(self.backend.requests[-1].image)
        self.assertNotIn("reference_provenance", result.report)
        self.assertFalse((folder / "reference_provenance.json").exists())

    def test_completion_status_explains_budget_limits_reuse_and_the_preview(self):
        dense = self.storage.root / "asset"
        dense.mkdir()
        for name in ("white_mesh.glb", "textured_mesh.glb", "geometry_preview.glb"):
            (dense / name).write_bytes(b"glTF")
        report = {"previewable": True, "dense_geometry": {"previewable": False},
                  "direct3d": {"reused_shape": "abc", "paint": {"warnings": ["uv_bake: xatlas charting exceeded 300s"]},
                               "geometry": {"stages": [{"resolution": 512, "budget_limited": False},
                                                       {"resolution": 1024, "budget_limited": True,
                                                        "effective_resolution": 870}]}}}
        self.backend.result = Result(raw=dense / "white_mesh.glb", preview=dense / "textured_mesh.glb",
                                     original=dense / "textured_mesh.glb", report=report, seed=77,
                                     geometry_preview=dense / "geometry_preview.glb")
        _, output = self.generate()
        preview, geometry, _, original, _, _, raw, seed, status = output
        self.assertEqual((preview, geometry, original, raw, seed),
                         (dense / "textured_mesh.glb", dense / "geometry_preview.glb", dense / "textured_mesh.glb",
                          dense / "white_mesh.glb", 77))
        for expected in ("limited the 1024³ stage to about 870³", "without regenerating", "fallback while painting",
                         "simplified preview"):
            self.assertIn(expected, status)
        self.assertNotIn("exceeds the interactive preview budget", status)
        shape_only = Result(raw=dense / "white_mesh.glb", preview=dense / "white_mesh.glb",
                            report={"previewable": False}, geometry_preview=dense / "geometry_preview.glb")
        shown = MainWindow._result(shape_only)
        self.assertEqual((shown[0], shown[1], shown[6]),
                         (dense / "geometry_preview.glb", dense / "geometry_preview.glb", dense / "white_mesh.glb"))

    def test_settings_are_remembered_and_bad_values_fall_back(self):
        restore = self.event(self.window().build(), "restore_settings").fn

        def restored(saved):
            return {component.label: value for component, value in restore(saved).items()}

        kept = restored({"backend": DIRECT3D_BACKEND, "direct3d_resolution": 1536, "direct3d_patch_budget": 120_000,
                         "direct3d_steps": 20, "direct3d_guidance": 5.5, "direct3d_texture_resolution": 512,
                         "direct3d_faces": 450_000, "direct3d_normal_map": False, "direct3d_trellis_steps": 24})
        self.assertEqual(kept["Backend"]["value"], DIRECT3D_BACKEND)
        self.assertEqual((kept[LABELS["d3d_resolution"]], kept[LABELS["d3d_budget"]], kept[LABELS["d3d_steps"]],
                          kept[LABELS["d3d_guidance"]], kept[LABELS["d3d_texture"]], kept[LABELS["d3d_faces"]],
                          kept[LABELS["d3d_normal"]], kept[LABELS["d3d_trellis_steps"]]),
                         (1536, 120_000, 20, 5.5, 512, 450_000, False, 24))
        self.assertNotIn(LABELS["d3d_shape"], kept)
        self.assertNotIn(LABELS["d3d_geometry"], kept)
        bad = restored({"direct3d_resolution": 768, "direct3d_patch_budget": 500_000, "direct3d_normal_map": "yes"})
        self.assertEqual((bad[LABELS["d3d_resolution"]], bad[LABELS["d3d_budget"]], bad[LABELS["d3d_normal"]]),
                         (1024, 60_000, True))

    def test_reuse_picker_lists_saved_shapes_and_backend_switch_shows_the_settings(self):
        shape = self.saved_shape()
        window = self.window()
        ui = window.build()
        picker = self.component(ui, LABELS["d3d_shape"])
        self.assertEqual([value for _, value in picker.choices], ["", shape])
        self.assertEqual(picker.value, "")
        second = self.saved_shape("Another")
        self.assertEqual({value for _, value in window._direct3d_shapes()}, {"", shape, second})
        switch = next(event for event in ui.fns.values() if getattr(event.fn, "__name__", "") == "show_backend")
        shown = dict(zip((getattr(block, "label", None) or type(block).__name__ for block in switch.outputs),
                         switch.fn(DIRECT3D_BACKEND)))
        hidden = switch.fn("native:trellis2")
        self.assertTrue(switch.fn(DIRECT3D_BACKEND)[-1]["visible"])
        self.assertFalse(hidden[-1]["visible"])
        self.assertFalse(shown["TRELLIS.2 sampling steps"]["visible"])
        self.assertIn("Direct3D-V3 1.1 geometry", switch.fn(DIRECT3D_BACKEND)[0])

    def test_patch_budget_slider_stops_at_what_the_free_vram_can_hold(self):
        with patch("bark_and_bake.ui.free_vram_mib", return_value=13_204):
            capped = MainWindow._budget_limit(120_000)
            kept = MainWindow._budget_limit(40_000)
        self.assertEqual((capped["maximum"], capped["value"], kept["value"]), (85_000, 85_000, 40_000))
        self.assertIn("85,000", capped["info"])
        self.assertIn("13,204 MiB", capped["info"])
        with patch("bark_and_bake.ui.free_vram_mib", return_value=4_000):
            starved = MainWindow._budget_limit(60_000)
        self.assertEqual((starved["maximum"], starved["value"]), (10_000, 10_000))
        self.assertIn("Not enough VRAM", starved["info"])
        with patch("bark_and_bake.ui.free_vram_mib", return_value=None):  # No readable counter: leave the full range.
            unknown = MainWindow._budget_limit(60_000)
        self.assertEqual(unknown["maximum"], 180_000)
        self.assertNotIn("value", unknown)
        ui = self.window().build()
        slider = self.component(ui, LABELS["d3d_budget"])
        wired = [event for event in ui.fns.values() if getattr(event.fn, "__name__", "") == "_budget_limit"]
        self.assertEqual(len(wired), 2)  # When the page loads and when the backend is chosen.
        self.assertTrue(all(event.outputs == [slider] for event in wired))

    def test_new_generation_clears_the_reuse_choice_and_the_geometry_reference(self):
        ui = self.window().build()
        reset = self.event(ui, "new_generation")
        values = dict(zip((getattr(block, "label", None) or type(block).__name__ for block in reset.outputs),
                          reset.fn(Session())))
        self.assertEqual(values[LABELS["d3d_shape"]], "")
        self.assertIsNone(values[LABELS["d3d_geometry"]])
        self.assertIsNone(values["Asset name"])
        plain = self.window(PROFILES).build()
        self.assertEqual(len(self.event(plain, "new_generation").fn(Session())),
                         len(self.event(plain, "new_generation").outputs))

    def test_application_registers_the_backend_or_starts_without_it(self):
        cli = self.root / "trellis-cli"
        cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{direct3d_fixture.__file__}" "$@"\n')
        cli.chmod(0o700)
        config = HunyuanConfig(self.root / "entry.py", Path("/usr/bin/python3"), None, self.root / "art")

        def application(**options):
            return Application(self.root / "app-saves", self.root / "app-state", config, library=self.library, **options)

        ready = application(direct3d_cli=cli)
        self.assertIsInstance(ready.backend.alternatives[DIRECT3D_BACKEND], Direct3DWorker)
        self.assertEqual(ready.backend.alternatives[DIRECT3D_BACKEND].models, self.library.root / "native")
        self.assertEqual(list(ready.native_choices), [DIRECT3D_BACKEND])
        self.assertNotIn(DIRECT3D_BACKEND, PROFILES)
        with redirect_stdout(StringIO()) as printed:
            broken = application(direct3d_cli=self.root / "absent")
        self.assertIn("Direct3D-V3 is disabled", printed.getvalue())
        self.assertEqual(broken.native_choices, {})
        self.assertIs(broken.backend, broken.hunyuan)
        self.assertEqual(application().native_choices, {})
        with self.assertRaisesRegex(ValueError, "model library"):
            Application(self.root / "app-saves", self.root / "app-state", config, direct3d_cli=cli)
        with self.assertRaises(BackendError):
            ready.backend.run(self.backend_request("native:unknown"), None, lambda *_: None)

    def backend_request(self, backend):
        from bark_and_bake.models import GenerationRequest
        return GenerationRequest(Operation.SHAPE, Image.new("RGB", (8, 8)), backend=backend)

    def test_command_line_documents_the_new_option(self):
        usage = subprocess.run([sys.executable, "-m", "bark_and_bake", "--help"], capture_output=True, text=True,
                               cwd=Path(__file__).resolve().parents[1], timeout=60).stdout
        self.assertIn("--direct3d-cli", usage)
        launcher = (Path(__file__).resolve().parents[1] / "scripts/launch_model_lab.sh").read_text()
        self.assertIn('direct3d_args=(--direct3d-cli "$direct3d_cli")', launcher)


if __name__ == "__main__":
    unittest.main()
