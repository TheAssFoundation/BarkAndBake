# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Direct3D-V3 backend tests: no weights, GPU, network, systemd or Gradio."""

from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from bark_and_bake.direct3d import (
    Direct3DLog, check_models, free_vram_mib, geometry_summary, glb_asset, gpu_working_mib, host_working_mib,
    largest_patch_budget, required_files, verify,
)
from bark_and_bake.gguf_meta import read_gguf
from bark_and_bake.models import BackendError, Cancelled, Direct3DSettings, GenerationRequest, Operation
from bark_and_bake.native_backend import Direct3DWorker
from bark_and_bake.native_runner import clay_preview, execute_stages, mesh_report
from hy3dpaint.host_memory import GIB, ResourceLimit
from tests import direct3d_fixture
from tests.direct3d_fixture import COMMIT, d3d_gguf, geometry_lines, gguf, glb, paint_lines, write_models
from tests.direct3d_harness import Harness


def feed(kind, lines, **options):
    events = []
    log = Direct3DLog(kind, lambda fraction, label: events.append((fraction, label)), **options)
    data = "\n".join(lines).encode() + b"\n"
    for start in range(0, len(data), 37):  # Lines arrive split at arbitrary points.
        log.feed(data[start:start + 37])
    return log, events


class FolderCase(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)


class GGUFTests(FolderCase):
    def test_reader_returns_metadata_and_tensor_shapes(self):
        path = self.root / "model.gguf"
        path.write_bytes(gguf({"general.architecture": "direct3d-v3-dit", "count": 7, "ratio": .5, "flag": True,
                               "names": ["a", "b"]}, {"blocks.0.norm1.weight": (1536,), "decoder.w": (1, 4)}))
        info = read_gguf(path)
        self.assertEqual(info.version, 3)
        self.assertEqual(info.metadata["general.architecture"], "direct3d-v3-dit")
        self.assertEqual((info.metadata["count"], info.metadata["ratio"], info.metadata["flag"]), (7, .5, True))
        self.assertEqual(info.metadata["names"], ["a", "b"])
        self.assertEqual(info.tensors, {"blocks.0.norm1.weight": (1536,), "decoder.w": (1, 4)})

    def test_reader_rejects_malformed_and_oversized_files(self):
        valid = gguf({"general.architecture": "x" * 300}, {"t": (2, 2)})
        cases = {
            "not GGUF": b"GGML" + valid[4:],
            "version": gguf({}, version=1),
            "ends early": valid[:40],
            "limit": valid,
        }
        for expected, data in cases.items():
            with self.subTest(expected=expected):
                path = self.root / "bad.gguf"
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, expected):
                    read_gguf(path, limit=128 if expected == "limit" else 1024**2)
        with self.assertRaises(OSError):
            read_gguf(self.root / "absent.gguf")


class LayoutTests(FolderCase):
    def test_required_files_follow_the_resolution_and_whether_the_job_paints(self):
        shape = required_files(512, False, 1024)
        self.assertEqual(shape, ("dinov3.gguf", "ss_flow.gguf", "ss_dec.gguf", "shape_flow_512.gguf",
                                 "shape_dec.gguf", "dinov3_vithplus.gguf", "d3dv3_512.gguf"))
        textured = required_files(1536, True, 1024)
        self.assertEqual(textured[len(shape):], ("d3dv3_1024.gguf", "d3dv3_1536.gguf", "shape_enc.gguf",
                                                 "tex_flow_1024.gguf", "tex_dec.gguf"))
        self.assertEqual(required_files(1024, True, 512, geometry=False),
                         ("dinov3.gguf", "shape_enc.gguf", "tex_flow_512.gguf", "tex_dec.gguf"))

    def test_accepts_the_1_1_layout_and_reports_each_stage(self):
        write_models(self.root)
        layout = check_models(self.root, 1536, True, 1024)
        self.assertEqual(layout["d3dv3_1024.gguf"], {"architecture": "direct3d-v3-dit", "resolution": 1024,
                                                     "depth": 22, "decoder_hidden_size": 4})
        self.assertEqual(sorted(layout), ["d3dv3_1024.gguf", "d3dv3_1536.gguf", "d3dv3_512.gguf",
                                          "dinov3_vithplus.gguf"])
        self.assertEqual(sorted(check_models(self.root, 512, False, 1024)), ["d3dv3_512.gguf", "dinov3_vithplus.gguf"])
        self.assertEqual(check_models(self.root, 1024, True, 1024, geometry=False), {})

    def test_refuses_weights_the_pinned_backend_was_not_validated_for(self):
        cases = (
            ("d3dv3_512.gguf", d3d_gguf(512, depth=17, decoder=8), "1.0 layout"),
            ("d3dv3_1024.gguf", d3d_gguf(512), "is a 512 model"),
            ("d3dv3_512.gguf", d3d_gguf(512, architecture="trellis-dit"), "not a Direct3D-V3 model"),
            ("d3dv3_512.gguf", d3d_gguf(512, config={"depth": 22}), "does not state its resolution"),
            ("d3dv3_512.gguf", d3d_gguf(512, depth=20), "20 transformer blocks"),
            ("dinov3_vithplus.gguf", gguf({"general.architecture": "dinov3-vitl16"}), "DINOv3 ViT-H"),
            ("d3dv3_512.gguf", b"GGUF" + bytes(3), "could not be read"),
        )
        for name, data, expected in cases:
            with self.subTest(expected=expected):
                write_models(self.root)
                (self.root / name).write_bytes(data)
                with self.assertRaisesRegex(BackendError, expected) as error:
                    check_models(self.root, 1024, True, 1024)
                self.assertIn(name, str(error.exception))

    def test_missing_weights_name_the_file_and_the_setup_command(self):
        write_models(self.root, resolutions=(512,))
        self.assertTrue(check_models(self.root, 512, True, 1024))
        with self.assertRaisesRegex(BackendError, r"d3dv3_1024\.gguf.*scripts\.setup_direct3d"):
            check_models(self.root, 1024, False, 1024)
        (self.root / "shape_enc.gguf").write_bytes(b"not a model")
        with self.assertRaisesRegex(BackendError, r"shape_enc\.gguf.*scripts\.setup_direct3d"):
            check_models(self.root, 512, True, 1024)
        self.assertTrue(check_models(self.root, 512, False, 1024))
        # A TRELLIS.2 file is not something the Direct3D-V3 setup can fetch; say where it comes from instead.
        write_models(self.root, resolutions=(512,))
        (self.root / "tex_flow_1024.gguf").unlink()
        with self.assertRaises(BackendError) as missing:
            check_models(self.root, 512, True, 1024)
        self.assertIn("tex_flow_1024.gguf", str(missing.exception))
        self.assertIn("TRELLIS.2", str(missing.exception))
        self.assertNotIn("setup_direct3d", str(missing.exception))


class SettingsTests(unittest.TestCase):
    def test_defaults_follow_the_published_direct3d_recipe(self):
        settings = Direct3DSettings()
        settings.validate()
        self.assertEqual((settings.resolution, settings.steps, settings.guidance, settings.texture_resolution,
                          settings.atlas, settings.normal_map), (1024, 15, 4.0, 1024, 4096, True))

    def test_rejects_values_the_runtime_does_not_support(self):
        for change in (dict(resolution=768), dict(patch_budget=1_000), dict(patch_budget=200_000), dict(steps=0),
                       dict(guidance=float("nan")), dict(guidance=25), dict(trellis_steps=8),
                       dict(texture_resolution=2048), dict(atlas=8192), dict(faces=500), dict(normal_map=1),
                       dict(reuse_shape=7)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Direct3DSettings(**change).validate()
        request = GenerationRequest(Operation.SHAPE, Image.new("RGB", (8, 8)), direct3d=Direct3DSettings(steps=0))
        with self.assertRaises(ValueError):
            request.validate()

    def test_largest_budget_is_the_most_the_free_vram_admits(self):
        # 16,304 MiB card with 3,100 MiB in use: 13,204 free, 2,048 kept for the desktop.
        ceiling = largest_patch_budget(13_204)
        self.assertEqual(ceiling, 85_000)
        self.assertLessEqual(gpu_working_mib("geometry", Direct3DSettings(patch_budget=ceiling)) + 2048, 13_204)
        self.assertGreater(gpu_working_mib("geometry", Direct3DSettings(patch_budget=ceiling + 5_000)) + 2048, 13_204)
        self.assertEqual(largest_patch_budget(64_000), 180_000)  # Never above what the model supports.
        self.assertEqual(largest_patch_budget(8_192), 25_000)  # The 6,144 MiB floor of the estimate just fits.
        self.assertEqual(largest_patch_budget(8_000), 0)  # Not even the smallest job fits.
        self.assertEqual(largest_patch_budget(13_204, reserve=4096), 60_000)
        with patch.dict(os.environ, {"BARK_DIRECT3D_KIB_PER_PATCH": "50"}):  # A measured, lower cost admits more.
            self.assertEqual(largest_patch_budget(13_204), 150_000)

    def test_free_vram_comes_from_the_single_amd_card_or_is_unknown(self):
        with TemporaryDirectory() as folder:
            drm = Path(folder)
            self.assertIsNone(free_vram_mib(drm))
            device = drm / "card1/device"
            device.mkdir(parents=True)
            (device / "vendor").write_text("0x1002\n")
            (device / "mem_info_vram_used").write_text(str(3100 * 1024**2))
            (device / "mem_info_vram_total").write_text(str(16_304 * 1024**2))
            self.assertEqual(free_vram_mib(drm), 13_204)
            other = drm / "card0/device"
            other.mkdir(parents=True)
            (other / "vendor").write_text("0x8086\n")
            (other / "mem_info_vram_used").write_text("0")
            self.assertEqual(free_vram_mib(drm), 13_204)
            (device / "mem_info_vram_used").write_text("garbage")
            self.assertIsNone(free_vram_mib(drm))

    def test_memory_estimates_grow_with_the_patch_budget_and_resolution(self):
        low, high = Direct3DSettings(patch_budget=20_000), Direct3DSettings(patch_budget=120_000)
        self.assertLess(gpu_working_mib("geometry", low), gpu_working_mib("geometry", high))
        self.assertGreater(gpu_working_mib("geometry", Direct3DSettings(patch_budget=180_000)), 16 * 1024)
        self.assertGreater(gpu_working_mib("paint", low), gpu_working_mib("paint", Direct3DSettings(texture_resolution=512)))
        self.assertLess(host_working_mib(Direct3DSettings(resolution=512)), host_working_mib(Direct3DSettings(resolution=1536)))


class LogTests(unittest.TestCase):
    geometry = dict(resolution=1024, patch_budget=60_000, steps=15, seed=4242, trellis_steps=20)
    paint = dict(texture_resolution=1024, atlas=4096, faces=300_000, normal_map=True, seed=4242, trellis_steps=20)

    def test_geometry_log_records_what_ran_and_reports_progress_in_order(self):
        log, events = feed("geometry", geometry_lines(1024, 60_000, 15, 4242), span=(.04, .6))
        facts = log.facts
        self.assertEqual((facts["seed"], facts["target"], facts["finished"]), (4242, 1024, True))
        self.assertEqual(facts["coarse"], {"source": "TRELLIS.2 512", "vertices": 211034, "faces": 422064})
        self.assertEqual([stage["resolution"] for stage in facts["stages"]], [512, 1024])
        first = facts["stages"][0]
        self.assertEqual((first["depth"], first["decoder_hidden_size"], first["patches"], first["patch_budget"],
                          first["steps"], first["faces"]), (22, 4, 14_872, 60_000, 15, 14_872 * 160))
        self.assertEqual(facts["dense"], {"vertices": 8, "faces": 12})
        self.assertEqual(facts["trellis_steps"], [20, 20])
        fractions = [fraction for fraction, _ in events]
        self.assertEqual(fractions, sorted(fractions))
        self.assertGreaterEqual(fractions[0], .04)
        self.assertLessEqual(fractions[-1], .6)
        labels = [label for _, label in events]
        self.assertIn("Direct3D-V3 1024³ · step 8/15", labels)
        self.assertTrue(any(label.startswith("Build the coarse shell") for label in labels))
        verify("geometry", facts, self.geometry)

    def test_stage_names_follow_the_log_for_memory_attribution(self):
        log = Direct3DLog("geometry", lambda *_: None)
        seen = []
        for line in geometry_lines(1024, 60_000, 2, 1):
            log.feed(line.encode() + b"\n")
            if not seen or seen[-1] != log.stage:
                seen.append(log.stage)
        self.assertEqual(seen, ["start", "reference", "coarse shell", "Direct3D-V3 512", "Direct3D-V3 1024",
                                "write dense mesh"])
        log = Direct3DLog("paint", lambda *_: None)
        seen = []
        for line in paint_lines(1024, 4096, 300_000, 1):
            log.feed(line.encode() + b"\n")
            if not seen or seen[-1] != log.stage:
                seen.append(log.stage)
        self.assertEqual(seen, ["start", "voxelize + encode", "PBR sampling + decode", "remesh + simplify", "UV + bake"])

    def test_patch_budget_shrink_is_exact_when_the_runtime_prints_it(self):
        log, _ = feed("geometry", geometry_lines(1536, 60_000, 4, 9))
        stages = geometry_summary(log.facts)
        self.assertEqual([stage["budget_limited"] for stage in stages], [False, True, True])
        self.assertEqual((stages[0]["effective_resolution"], stages[0]["effective_resolution_exact"]), (512, True))
        limited = stages[2]
        self.assertTrue(limited["effective_resolution_exact"])
        self.assertEqual(limited["effective_resolution"], round(1536 * limited["scale"]))
        self.assertLess(limited["effective_resolution"], 1100)

    def test_patch_budget_shrink_is_estimated_without_the_optional_runtime_patch(self):
        log, _ = feed("geometry", geometry_lines(1536, 60_000, 4, 9, report_scale=False))
        stages = geometry_summary(log.facts)
        self.assertEqual([stage["budget_limited"] for stage in stages], [False, True, True])
        self.assertIsNone(stages[1]["scale"])
        self.assertFalse(stages[2]["effective_resolution_exact"])
        exact = geometry_summary(feed("geometry", geometry_lines(1536, 60_000, 4, 9))[0].facts)[2]
        self.assertAlmostEqual(stages[2]["effective_resolution"], exact["effective_resolution"], delta=120)
        roomy = geometry_summary(feed("geometry", geometry_lines(1024, 180_000, 4, 9, report_scale=False))[0].facts)
        self.assertEqual([(stage["budget_limited"], stage["effective_resolution"]) for stage in roomy],
                         [(False, 512), (False, 1024)])

    def test_shrink_is_recognized_on_patch_counts_the_real_runtime_produced(self):
        # Printed by the pinned runtime's own d3d_mesh_patches for one closed test surface at a 60,000 budget.
        measured = ((512, 1.0, 20_126), (1024, .8515, 59_342), (1536, .5639, 58_448))
        for patched in (True, False):
            lines = ["[d3d 3/4] Direct3D-V3 latent-free voxel cascade up to 1536^3"]
            for resolution, scale, patches in measured:
                if patched:
                    lines.append(f"      [d3d {resolution}] patch scale {scale:.4f} -> {patches} patches (budget 60000)")
                lines.append(f"      stage {resolution}^3: depth=22 C_dec=4 patches={patches} (max_tokens=60000) image=512")
            stages = geometry_summary(feed("geometry", lines)[0].facts)
            with self.subTest(patched=patched):
                self.assertEqual([stage["budget_limited"] for stage in stages], [False, True, True])
                self.assertEqual([stage["effective_resolution_exact"] for stage in stages], [True, patched, patched])
                # At this budget the 1536 stage holds no more detail than the 1024 stage.
                self.assertAlmostEqual(stages[1]["effective_resolution"], 872, delta=0 if patched else 20)
                self.assertAlmostEqual(stages[2]["effective_resolution"], 866, delta=0 if patched else 25)

    def test_progress_names_the_wait_while_a_stage_loads_and_fits_the_budget(self):
        _, events = feed("geometry", geometry_lines(1024, 60_000, 3, 4242))
        labels = [label for _, label in events]
        first = labels.index("Load Direct3D-V3 512³ and fit the subject to the patch budget")
        second = labels.index("Load Direct3D-V3 1024³ and fit the subject to the patch budget")
        self.assertLess(first, labels.index("Direct3D-V3 512³ · step 1/3"))
        self.assertLess(labels.index("Extract the 512³ surface"), second)
        self.assertLess(second, labels.index("Direct3D-V3 1024³ · step 1/3"))
        self.assertNotIn("Load Direct3D-V3 1536³ and fit the subject to the patch budget", labels)

    def test_geometry_verification_fails_when_the_runtime_ran_something_else(self):
        cases = (
            (geometry_lines(1024, 60_000, 15, 4242, depth=17, decoder=8), "17 blocks"),
            (geometry_lines(512, 60_000, 15, 4242), "1024"),
            (geometry_lines(1024, 20_000, 15, 4242), "patch budget"),
            (geometry_lines(1024, 60_000, 10, 4242), "10 steps"),
            (geometry_lines(1024, 60_000, 15, 7), "seed 7"),
            (geometry_lines(1024, 60_000, 15, 4242, stages=[512]), "1024"),
            (geometry_lines(1024, 60_000, 15, 4242, trellis_steps=12), "12 TRELLIS.2 steps"),
            (geometry_lines(1024, 60_000, 15, 4242)[:-1], "did not finish"),
        )
        for lines, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                verify("geometry", feed("geometry", lines)[0].facts, self.geometry)

    def test_paint_log_records_field_atlas_and_simplification(self):
        log, events = feed("paint", paint_lines(1024, 4096, 300_000, 4242), span=(.62, .92))
        facts = log.facts
        self.assertEqual(facts["pbr"], {"voxels": 1832110, "resolution": 1024})
        self.assertEqual(facts["slat"], {"resolution": 1024, "grid": 64, "tokens": 15234, "fine": 1832110})
        self.assertEqual(facts["simplify"], {"from": 6200000, "target": 300_000, "faces": 300_000})
        self.assertEqual((facts["atlas"], facts["uv"], facts["normal_map"], facts["finished"]),
                         (4096, "xatlas", True, True))
        self.assertEqual(facts["normal_bake"], {"texels": 9123456, "flat": 1200, "hemisphere_flips": 34})
        self.assertEqual([fraction for fraction, _ in events], sorted(fraction for fraction, _ in events))
        self.assertTrue(.62 <= events[0][0] and events[-1][0] <= .92)
        self.assertIn("Sample PBR materials · step 10/20", [label for _, label in events])
        verify("paint", facts, self.paint)

    def test_repairs_made_to_the_copy_that_gets_painted_are_recorded(self):
        lines = paint_lines(1024, 4096, 300_000, 4242)
        self.assertEqual(feed("paint", lines)[0].facts["repairs"], {"floaters_dropped": 0, "holes_filled": 0})
        lines[2:2] = ["      dropped 3 tiny floater comps -> V=4819000 F=9638000",
                      "      filled 12 small holes -> V=4819000 F=9638040"]
        log, _ = feed("paint", lines)
        self.assertEqual(log.facts["repairs"], {"floaters_dropped": 3, "holes_filled": 12})
        verify("paint", log.facts, self.paint)

    def test_paint_verification_catches_fallbacks_and_mismatches(self):
        cases = (
            (paint_lines(512, 4096, 300_000, 4242, requested=1024), "512"),
            (paint_lines(1024, 2048, 300_000, 4242), "2048"),
            (paint_lines(1024, 4096, 150_000, 4242), "150,000"),
            (paint_lines(1024, 4096, 300_000, 4242, normal=False), "normal map"),
            (paint_lines(1024, 4096, 300_000, 4242, trellis_steps=12), "12 TRELLIS.2 steps"),
            (paint_lines(1024, 4096, 300_000, 4242)[:-2], "did not finish"),
        )
        for lines, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                verify("paint", feed("paint", lines)[0].facts, self.paint)

    def test_abandoned_xatlas_is_recorded_as_a_warning_not_hidden(self):
        log, _ = feed("paint", paint_lines(1024, 4096, 300_000, 4242, abandoned_xatlas=True))
        self.assertEqual(log.facts["uv"], "chart projection")
        self.assertIn("xatlas", " ".join(log.facts["warnings"]))
        verify("paint", log.facts, self.paint)
        noisy, _ = feed("paint", [f"pool: alloc {index} failed, retrying" for index in range(500)])
        self.assertEqual(len(noisy.facts["warnings"]), 20)  # A chatty runtime cannot bloat the saved report.
        self.assertIn("alloc 0 failed", noisy.facts["warnings"][0])

    def test_the_device_the_runtime_chose_is_recorded_and_a_cpu_run_is_refused(self):
        log, _ = feed("geometry", geometry_lines(1024, 60_000, 15, 4242))
        self.assertEqual(log.facts["devices"], ["ROCm0 -- AMD Radeon RX 9070 XT (16304 MB)"])
        painted, _ = feed("paint", paint_lines(1024, 4096, 300_000, 4242, device="CPU -- Ryzen 9 (64000 MB)"))
        self.assertEqual(painted.facts["devices"], ["CPU -- Ryzen 9 (64000 MB)"])
        with self.assertRaisesRegex(ValueError, "ran on the CPU"):
            verify("paint", painted.facts, self.paint)
        # The matte may retry on the CPU after a GPU allocation error; inference still ran on the GPU.
        mixed = paint_lines(1024, 4096, 300_000, 4242)
        mixed.insert(3, "[trellis] using CPU -- Ryzen 9 (64000 MB)")
        mixed.insert(4, "[trellis] using CPU -- Ryzen 9 (64000 MB)")
        log, _ = feed("paint", mixed)
        self.assertEqual(log.facts["devices"], ["ROCm0 -- AMD Radeon RX 9070 XT (16304 MB)", "CPU -- Ryzen 9 (64000 MB)"])
        verify("paint", log.facts, self.paint)
        silent, _ = feed("paint", paint_lines(1024, 4096, 300_000, 4242, device=None))
        self.assertEqual(silent.facts["devices"], [])
        verify("paint", silent.facts, self.paint)  # The GLB's build tag still refuses a CPU-only build.

    def test_runtime_provenance_is_read_from_the_exported_glb(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "shape.glb"
            path.write_bytes(glb(extras={"seed": 5, "commit": COMMIT, "backend": "hip"}))
            self.assertEqual(glb_asset(path)["extras"], {"seed": 5, "commit": COMMIT, "backend": "hip"})
            path.write_bytes(b"glTF")
            self.assertEqual(glb_asset(path), {})


CLI = [sys.executable, direct3d_fixture.__file__]


class RunnerTests(FolderCase):
    def setUp(self):
        super().setUp()
        self.folder = self.root / "job"
        self.scope = self.root / "scope"
        for folder in (self.folder, self.scope):
            folder.mkdir()
        (self.scope / "memory.peak").write_text(str(3 * GIB))
        (self.scope / "memory.current").write_text(str(2 * GIB))
        self.counter = self.root / "mem_info_vram_used"
        self.counter.write_text("0")
        self.counter.with_name("mem_info_vram_total").write_text(str(16 * GIB))
        Image.new("RGBA", (8, 8), (9, 9, 9, 255)).save(self.folder / "reference.png")

    def stage(self, name, **requested):
        folder = self.folder
        common = ["--seed", "4242", "--steps", "20"]
        if name == "geometry":
            wanted = dict(resolution=1024, patch_budget=60_000, steps=15, seed=4242, trellis_steps=20) | requested
            command = [*CLI, str(folder / "reference.png"), str(folder / "shape.glb"), "--model", "direct3d", "--res",
                       str(wanted["resolution"]), "--no-texture", "--d3d-steps", "15", "--d3d-max-tokens",
                       str(wanted["patch_budget"]), *common]
            return {"name": name, "command": command, "gpu_working_mib": 6144, "output": "shape.glb", "atlas": None,
                    "requested": wanted}
        wanted = dict(texture_resolution=1024, atlas=256, faces=300_000, normal_map=True, seed=4242,
                      trellis_steps=20) | requested
        command = [*CLI, str(folder / "reference.png"), str(folder / "asset.glb"), "--texture-mesh",
                   str(folder / "shape.glb"), "--tex-res", "1024", "--atlas", "256", "--faces", "300000",
                   "--normal-map", "on", *common]
        return {"name": name, "command": command, "gpu_working_mib": 9216, "output": "asset.glb", "atlas": 256,
                "requested": wanted}

    def run_stages(self, *stages, env=None, **record):
        record = {"host_working_mib": 16 * 1024, "stages": list(stages), "preview": True, **record}
        with (patch.dict(os.environ, {"HUNYUAN_VRAM_RESERVE_MIB": "2048", **(env or {})}),
              patch("bark_and_bake.native_runner.required_worker_scope",
                    return_value=(self.scope, self.root, 30 * GIB, 40 * GIB, 0)),
              patch("bark_and_bake.native_runner.amd_counter", return_value=self.counter),
              patch("bark_and_bake.native_runner.vram_users", return_value=Counter()),
              patch("bark_and_bake.native_runner.sys.stdout", SimpleNamespace(buffer=BytesIO(), flush=lambda: None))):
            return execute_stages(record, self.folder)

    def response(self):
        return json.loads((self.folder / "response.json").read_text())

    def test_runs_geometry_then_paint_and_persists_each_stage(self):
        code = self.run_stages(self.stage("geometry"), self.stage("paint"),
                               env={"D3D_FIXTURE_VRAM": f"{self.counter}:5000", "D3D_FIXTURE_AT": "[d3d 1024] step  3/"})
        self.assertEqual(code, 0)
        report = self.response()["result"][0]
        self.assertEqual((report["number_of_faces"], report["dense_geometry"]["number_of_faces"]), (12, 12))
        self.assertEqual(report["normal_map_size"], 256)
        details = report["direct3d"]
        self.assertEqual(details["runtime"], {"commit": COMMIT, "pinned_commit": COMMIT, "matches_pin": True,
                                              "build_backend": "hip", "modified": False,
                                              "build": "2026-12-15T10:53:02Z"})
        self.assertEqual([stage["resolution"] for stage in details["geometry"]["stages"]], [512, 1024])
        self.assertTrue(details["geometry"]["stages"][1]["budget_limited"])
        self.assertEqual(details["paint"]["pbr"]["resolution"], 1024)
        self.assertEqual(details["commands"]["paint"][-4:], ["--seed", "4242", "--steps", "20"])
        self.assertEqual(report["peak_sampled_pci_vram_mib"], 5000)
        self.assertEqual(report["worker_ram_peak_mib"], 3 * 1024)
        stages = report["resource_stages"]
        self.assertEqual(list(stages), ["start", "reference", "coarse shell", "Direct3D-V3 512", "Direct3D-V3 1024",
                                        "write dense mesh", "paint: start", "paint: voxelize + encode",
                                        "paint: PBR sampling + decode", "paint: remesh + simplify", "paint: UV + bake"])
        busiest = stages["Direct3D-V3 1024"]
        self.assertEqual((busiest["peak_pci_vram_mib"], busiest["peak_worker_ram_mib"]), (5000, 2 * 1024))
        self.assertGreater(busiest["seconds"], .4)
        self.assertEqual(stages["coarse shell"]["peak_pci_vram_mib"], 0)
        for name in ("shape.glb", "asset.glb", "geometry_preview.glb", "stage-geometry.json", "stage-paint.json",
                     "native-geometry.log", "native-paint.log"):
            self.assertTrue((self.folder / name).is_file(), name)
        self.assertEqual(json.loads((self.folder / "stage-geometry.json").read_text())["mesh"]["number_of_faces"], 12)
        progress = json.loads((self.folder / "progress.json").read_text())
        self.assertGreater(progress["fraction"], .9)

    def test_geometry_only_and_paint_only_jobs_are_complete_reports(self):
        self.assertEqual(self.run_stages(self.stage("geometry")), 0)
        shape = self.response()["result"][0]
        self.assertNotIn("dense_geometry", shape)
        self.assertIsNone(shape["direct3d"]["paint"])
        self.assertEqual(shape["direct3d"]["geometry"]["dense"], {"vertices": 8, "faces": 12})
        self.assertEqual(self.run_stages(self.stage("paint")), 0)
        painted = self.response()["result"][0]
        self.assertIsNone(painted["direct3d"]["geometry"])
        self.assertEqual(painted["direct3d"]["paint"]["atlas"], 256)

    def test_the_dense_mesh_has_its_own_size_limit(self):
        # A 1536 surface is far larger than a textured GLB; the cap for finished assets must not reject it.
        with patch("bark_and_bake.native_runner.NATIVE_GLB_LIMIT", 600):
            self.assertEqual(self.run_stages(self.stage("geometry")), 0)
            self.assertGreater(self.response()["result"][0]["glb_size_bytes"], 600)
            with self.assertRaisesRegex(ValueError, "limited to 0 MiB"):
                self.run_stages(self.stage("paint"))
        with patch("bark_and_bake.native_runner.DENSE_GLB_LIMIT", 600):
            with self.assertRaisesRegex(ValueError, "The native GLB is"):
                self.run_stages(self.stage("geometry"))

    def test_refuses_to_start_a_stage_without_vram_headroom_and_keeps_the_finished_shape(self):
        self.counter.write_text(str(9 * GIB))
        with self.assertRaisesRegex(ResourceLimit, r"Geometry.*7,168 MiB free.*8,192 MiB"):
            self.run_stages(self.stage("geometry"), self.stage("paint"))
        self.assertFalse((self.folder / "native-geometry.log").exists())
        self.counter.write_text("0")
        with self.assertRaisesRegex(ResourceLimit, r"Painting.*7,384 MiB free.*11,264 MiB"):
            self.run_stages(self.stage("geometry"), self.stage("paint"),
                            env={"D3D_FIXTURE_VRAM": f"{self.counter}:9000", "D3D_FIXTURE_AT": "stage 512^3:"})
        self.assertTrue((self.folder / "shape.glb").is_file())
        self.assertTrue((self.folder / "stage-geometry.json").is_file())
        self.assertFalse((self.folder / "native-paint.log").exists())

    def test_stops_the_runtime_when_the_desktop_reserve_is_breached(self):
        with self.assertRaisesRegex(ResourceLimit, r"desktop VRAM reserve during Direct3D-V3 1024: 1,384 MiB free"):
            self.run_stages(self.stage("geometry"), env={"D3D_FIXTURE_VRAM": f"{self.counter}:15000",
                                                         "D3D_FIXTURE_AT": "stage 1024^3:"})
        self.assertFalse((self.folder / "shape.glb").exists())

    def test_failed_paint_reports_the_runtime_error_and_keeps_the_shape(self):
        code = self.run_stages(self.stage("geometry"), self.stage("paint"), env={"D3D_FIXTURE_FAIL": "paint"})
        self.assertEqual(code, 1)
        self.assertRegex(self.response()["error"], r"painting failed.*stand-in paint failure")
        self.assertTrue((self.folder / "stage-geometry.json").is_file())
        self.assertFalse((self.folder / "stage-paint.json").exists())
        self.assertFalse((self.folder / "asset.glb").exists())

    def test_a_runtime_that_ran_something_else_fails_the_stage(self):
        for env, stages, expected in (
            ({"D3D_FIXTURE_DEPTH": "17", "D3D_FIXTURE_DECODER": "8"}, ("geometry",), "17 blocks"),
            ({"D3D_FIXTURE_PBR": "512"}, ("geometry", "paint"), "PBR field ran at 512"),
            ({"D3D_FIXTURE_ATLAS": "128"}, ("geometry", "paint"), "atlas is 128"),
            ({"D3D_FIXTURE_BACKEND": "cpu"}, ("geometry",), "CPU-only build"),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                self.run_stages(*(self.stage(name) for name in stages), env=env)

    def test_a_different_runtime_commit_is_recorded_not_hidden(self):
        self.run_stages(self.stage("geometry"), env={"D3D_FIXTURE_COMMIT": "0123abc"})
        runtime = self.response()["result"][0]["direct3d"]["runtime"]
        self.assertEqual((runtime["commit"], runtime["matches_pin"]), ("0123abc", False))

    def test_clay_preview_is_small_valid_and_leaves_the_dense_file_alone(self):
        dense = self.root / "dense.glb"
        dense.write_bytes(glb(sphere=48))
        original = dense.read_bytes()
        preview = self.root / "preview.glb"
        report = clay_preview(dense, preview, budget=1500)
        self.assertEqual(mesh_report(dense, None)["number_of_faces"], 9216)
        checked = mesh_report(preview, None)
        self.assertEqual(checked["number_of_faces"], report["faces"])
        self.assertTrue(500 < report["faces"] <= 1500, report)
        self.assertEqual(checked["mesh_topology"]["collapsed_triangles"], 0)
        self.assertEqual(checked["mesh_topology"]["duplicate_triangles"], 0)
        self.assertEqual(report["source_faces"], 9216)
        self.assertEqual(dense.read_bytes(), original)
        small = clay_preview(dense, self.root / "same.glb", budget=10_000)
        self.assertEqual((small["faces"], small["grid"]), (9216, None))


class WorkerTests(FolderCase):
    def setUp(self):
        super().setUp()
        harness = Harness(self.root)
        for name in ("storage", "jobs", "models", "cli", "worker", "records", "request", "run_job"):
            setattr(self, name, getattr(harness, name))

    def test_probe_needs_a_runtime_that_lists_the_direct3d_flags(self):
        self.assertTrue(self.worker.available)
        old = self.root / "old-cli"
        old.write_text("#!/bin/sh\necho 'usage: trellis-cli --model FAMILY trellis | pixal3d' >&2\n")
        old.chmod(0o700)
        self.assertFalse(Direct3DWorker(old, self.models, self.jobs).available)
        self.assertFalse(Direct3DWorker(self.root / "absent", self.models, self.jobs).available)
        with self.assertRaisesRegex(BackendError, "build_direct3d_cli"):
            Direct3DWorker(self.root / "absent", self.models, self.jobs).run(self.request(), Event(), lambda *_: None)

    def test_commands_pin_every_requested_value_and_forbid_cpu_fallback(self):
        self.run_job(self.request(resolution=1024, patch_budget=80_000, steps=18, guidance=5.5, trellis_steps=24,
                                  texture_resolution=512, faces=450_000, normal_map=False))
        record = self.records[0]
        folder = Path(record["stages"][0]["command"][1]).parent
        shared = ["--models", str(self.models), "--backend", "ROCm", "--gpu", "0", "--require-gpu", "--sched", "off",
                  "--threads", "4", "--seed", "4242", "--steps", "24", "--bg-removal", "threshold"]
        self.assertEqual(record["stages"][0]["command"], [
            str(self.cli), str(folder / "reference.png"), str(folder / "shape.glb"), "--model", "direct3d",
            "--res", "1024", "--no-texture", "--d3d-steps", "18", "--d3d-cfg", "5.5", "--d3d-max-tokens", "80000",
            *shared])
        self.assertEqual(record["stages"][1]["command"], [
            str(self.cli), str(folder / "reference.png"), str(folder / "asset.glb"), "--texture-mesh",
            str(folder / "shape.glb"), "--res", "1024", "--tex-res", "512", "--atlas", "2048", "--webp", "off",
            "--faces", "450000", "--normal-map", "off", *shared])
        self.assertEqual([stage["gpu_working_mib"] for stage in record["stages"]],
                         [gpu_working_mib("geometry", Direct3DSettings(patch_budget=80_000)), 8192])
        self.assertEqual(record["host_working_mib"], host_working_mib(Direct3DSettings(patch_budget=80_000)))
        self.assertEqual(record["stages"][0]["requested"], {"resolution": 1024, "patch_budget": 80_000, "steps": 18,
                                                            "seed": 4242, "trellis_steps": 24})

    def test_textured_job_publishes_the_dense_shape_the_textured_glb_a_preview_and_the_logs(self):
        result = self.run_job(self.request())
        folder = result.original.parent
        self.assertEqual((result.original.name, result.raw.name, result.geometry_preview.name, result.seed),
                         ("textured_mesh.glb", "white_mesh.glb", "geometry_preview.glb", 4242))
        self.assertEqual(result.preview, result.original)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), [
            "direct3d_geometry.log", "direct3d_paint.log", "generation_report.json", "geometry_preview.glb",
            "reference.png", "textured_mesh.glb", "white_mesh.glb"])
        report = result.report
        self.assertEqual((report["asset_name"], report["seed"], report["model"]),
                         ("Sidekick", 4242, self.worker.profile.name))
        self.assertEqual(report["params"], {
            "geometry_resolution": 1024, "patch_budget": 60_000, "direct3d_steps": 15, "direct3d_guidance": 4.0,
            "trellis_steps": 20, "texture_field_resolution": 1024, "atlas_size": 2048, "face_target": 300_000,
            "normal_map": True, "background_removal": "threshold", "geometry_reference": False})
        self.assertEqual(report["model_layout"]["d3dv3_1024.gguf"]["depth"], 22)
        self.assertEqual(report["direct3d"]["runtime"]["commit"], COMMIT)
        self.assertIn("[d3d 3/4] Direct3D-V3 latent-free voxel cascade up to 1024^3",
                      (folder / "direct3d_geometry.log").read_text())
        reopened = self.storage.open(folder.name)
        self.assertEqual((reopened.raw, reopened.original, reopened.geometry_preview, reopened.report["params"]),
                         (result.raw, result.original, result.geometry_preview, report["params"]))
        self.assertEqual(self.storage.direct3d_shapes(), [(f"Sidekick · 1024³ · painted · {folder.name[:8]}", folder.name)])
        self.assertEqual(list(self.jobs.queue_root.iterdir()), [])

    def test_shape_job_publishes_the_dense_mesh_with_its_preview(self):
        result = self.run_job(self.request(Operation.SHAPE, resolution=512))
        self.assertIsNone(result.original)
        self.assertEqual((result.raw.name, result.preview, result.geometry_preview.name),
                         ("white_mesh.glb", result.raw, "geometry_preview.glb"))
        self.assertEqual([stage["name"] for stage in self.records[0]["stages"]], ["geometry"])
        self.assertIsNone(result.report["params"]["texture_field_resolution"])
        self.assertIsNone(result.report["direct3d"]["paint"])
        self.assertEqual(self.storage.direct3d_shapes()[0][0].split(" · ")[:2], ["Sidekick", "512³"])

    def test_missing_or_wrong_weights_stop_before_any_worker_starts(self):
        (self.models / "d3dv3_1024.gguf").unlink()
        with patch.object(self.jobs, "run") as run:
            with self.assertRaisesRegex(BackendError, r"d3dv3_1024\.gguf"):
                self.worker.run(self.request(), Event(), lambda *_: None)
            (self.models / "d3dv3_1024.gguf").write_bytes(d3d_gguf(1024, depth=17, decoder=8))
            with self.assertRaisesRegex(BackendError, "1.0 layout"):
                self.worker.run(self.request(), Event(), lambda *_: None)
            run.assert_not_called()
        self.assertTrue(self.run_job(self.request(Operation.SHAPE, resolution=512)).raw.is_file())

    def test_seed_zero_is_refused_and_random_seeds_are_never_zero(self):
        with self.assertRaisesRegex(ValueError, "seed 0 as random"):
            self.worker.run(self.request(seed=0), Event(), lambda *_: None)
        request = self.request(Operation.SHAPE, resolution=512)
        request = replace(request, shape=replace(request.shape, randomize=True))
        with patch("bark_and_bake.native_backend.secrets.randbelow", return_value=0) as draw:
            self.assertEqual(self.run_job(request).seed, 1)
        draw.assert_called_once_with(10_000_000)

    def test_failed_paint_saves_the_shape_and_reuse_paints_it_without_regenerating(self):
        with self.assertRaisesRegex(BackendError, r"stand-in paint failure(.|\n)*saved as “Sidekick”(.|\n)*Reuse a saved"):
            self.run_job(self.request(), env={"D3D_FIXTURE_FAIL": "paint"})
        (label, shape), = self.storage.direct3d_shapes()
        self.assertEqual(label, f"Sidekick · 1024³ · {shape[:8]}")
        saved = self.storage.open(shape)
        self.assertIsNone(saved.original)
        self.assertIn("stand-in paint failure", saved.report["direct3d"]["paint_interrupted"])
        self.assertTrue((self.jobs.recovery_root / shape / "shape.glb").is_file())

        painted = self.run_job(self.request(seed=77, name="Second coat", reuse_shape=shape, resolution=512))
        record = self.records[-1]
        self.assertEqual([stage["name"] for stage in record["stages"]], ["paint"])
        self.assertFalse(record["preview"])
        command = record["stages"][0]["command"]
        self.assertEqual((command[command.index("--res") + 1], command[command.index("--seed") + 1]), ("1024", "77"))
        self.assertEqual(painted.raw.read_bytes(), saved.raw.read_bytes())
        self.assertNotEqual(painted.raw.parent, saved.raw.parent)
        details = painted.report["direct3d"]
        self.assertEqual((details["reused_shape"], details["geometry"]["requested"]["seed"], painted.seed),
                         (shape, 4242, 77))
        self.assertEqual(painted.report["params"]["geometry_resolution"], 1024)
        self.assertEqual(painted.geometry_preview.read_bytes(), saved.geometry_preview.read_bytes())
        self.assertIn("cascade up to 1024^3", (painted.raw.parent / "direct3d_geometry.log").read_text())
        self.assertEqual(len(self.storage.direct3d_shapes()), 2)

    def test_cancelling_during_paint_keeps_the_finished_shape(self):
        with self.assertRaises(Cancelled) as stopped:
            self.run_job(self.request(), env={"D3D_FIXTURE_FAIL": "paint"}, cancel_after_failure=True)
        self.assertIn("saved as “Sidekick”", str(stopped.exception))
        self.assertEqual(len(self.storage.direct3d_shapes()), 1)

    def test_nothing_is_published_while_cleanup_is_unverified_or_before_geometry_finishes(self):
        with self.assertRaises(BackendError) as failure:
            self.run_job(self.request(), env={"D3D_FIXTURE_FAIL": "paint"}, settled=False)
        self.assertFalse(failure.exception.settled)
        self.assertNotIn("saved as", str(failure.exception))
        with self.assertRaisesRegex(BackendError, "stand-in geometry failure") as early:
            self.run_job(self.request(), env={"D3D_FIXTURE_FAIL": "geometry"})
        self.assertNotIn("saved as", str(early.exception))
        self.assertEqual(self.storage.direct3d_shapes(), [])
        self.assertEqual(self.storage.choices(), [])

    def test_reuse_needs_a_textured_job_and_an_available_shape(self):
        with patch.object(self.jobs, "run") as run:
            with self.assertRaisesRegex(BackendError, "Generate textured"):
                self.worker.run(self.request(Operation.SHAPE, reuse_shape="abc"), Event(), lambda *_: None)
            with self.assertRaisesRegex(BackendError, "no longer available"):
                self.worker.run(self.request(reuse_shape="abc"), Event(), lambda *_: None)
            other = self.storage.root / "hunyuan"
            other.mkdir()
            (other / "white_mesh.glb").write_bytes(b"glTF")
            (other / "reference.png").write_bytes(b"png")
            with self.assertRaisesRegex(BackendError, "no longer available"):
                self.worker.run(self.request(reuse_shape="hunyuan"), Event(), lambda *_: None)
            run.assert_not_called()

    def test_reference_alpha_is_kept_and_a_geometry_reference_is_aligned_to_it(self):
        matted = Image.new("RGBA", (64, 48), (10, 20, 30, 0))
        matted.paste((200, 90, 10, 255), (8, 8, 40, 40))
        normals = Image.new("RGB", (128, 96), (128, 128, 255))
        self.run_job(self.request(Operation.SHAPE, resolution=512, image=matted, geometry_image=normals))
        command = self.records[0]["stages"][0]["command"]
        folder = Path(command[1]).parent
        self.assertEqual(command[-2:], ["--geom-image", str(folder / "geometry.png")])
        self.assertEqual(command[command.index("--bg-removal") + 1], "threshold")
        saved = next(iter(self.storage.root.iterdir()))
        with Image.open(saved / "geometry_reference.png") as aligned:
            self.assertEqual((aligned.mode, aligned.size), ("RGBA", (64, 48)))
            self.assertEqual(aligned.getchannel("A").tobytes(), matted.getchannel("A").tobytes())
            self.assertEqual(aligned.getpixel((20, 20))[:3], (128, 128, 255))
        with self.assertRaisesRegex(ValueError, "same framing"):
            self.worker.run(self.request(image=matted, geometry_image=Image.new("RGB", (64, 64))), Event(), lambda *_: None)
        (self.models / "birefnet.gguf").write_bytes(b"GGUF")
        self.run_job(self.request(Operation.SHAPE, resolution=512))
        command = self.records[-1]["stages"][0]["command"]
        self.assertEqual(command[command.index("--bg-removal") + 1], "birefnet")


if __name__ == "__main__":
    unittest.main()
