# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""The offline proof script, exercised against the real worker and the stand-in runtime.

ProofTests need no Gradio. DriverTests serve the real interface on loopback and need Gradio and its client.
"""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from bark_and_bake.models import BackendError, Cancelled, Capabilities, Operation
from hy3dpaint.residency import write_json
from scripts import prove_direct3d as prove
from tests.direct3d_fixture import glb
from tests.direct3d_harness import Harness

try:
    import gradio as gr
    import gradio_client
    import uvicorn
except ImportError:  # The driver tests need the frontend environment.
    gr = gradio_client = uvicorn = None


SETTINGS = {"d3d_resolution": 1024, "d3d_budget": 60_000, "d3d_steps": 15, "d3d_guidance": 4.0, "d3d_trellis_steps": 20,
            "d3d_texture": 1024, "d3d_faces": 300_000, "d3d_normal": True, "d3d_shape": "", "d3d_geometry": None}
COMMON = {"image": None, "name": "", "seed": 1234, "randomize": True, "local_model": "native:trellis2"}


STUB_APP = """
import argparse, http.server, json, os, sys
parser = argparse.ArgumentParser()
for name in ("--port", "--save-dir", "--state-dir", "--model-library"):
    parser.add_argument(name)
args = parser.parse_args()
os.makedirs(args.state_dir, exist_ok=True)
with open(os.path.join(args.state_dir, "started.json"), "w") as record:
    json.dump({"arguments": sys.argv[1:], "reserve": os.environ.get("HUNYUAN_VRAM_RESERVE_MIB")}, record)

class Config(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        body = json.dumps({"components": [{"choices": [["Direct3D-V3", "native:direct3d-v3"]]}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

http.server.HTTPServer(("127.0.0.1", int(args.port)), Config).serve_forever()
"""


class LocalDriver:
    """The proof's driver interface over the real worker, instead of over the app's HTTP API."""

    def __init__(self, harness, *, backends=(prove.BACKEND,)):
        self.harness = harness
        self.saves, self.state = harness.storage.root, harness.root
        self.backends = backends
        self.plans, self.calls, self.cancelled, self.opened = [], [], False, []

    def offers(self, backend):
        return backend in self.backends

    def parameters(self, endpoint):
        extra = {"native_steps": 20, "native_detail": False} if endpoint.endswith("textured") else {}
        return {**COMMON, **extra, **SETTINGS}

    def assets(self):
        return {path.name for path in self.saves.iterdir() if (path / "generation_report.json").is_file()}

    def start(self, operation, **settings):
        unknown = set(settings) - set(self.parameters(f"/generate_{operation}"))
        if unknown:
            raise RuntimeError(f"This app does not offer: {', '.join(sorted(unknown))}.")
        self.calls.append((operation, settings))
        self.cancelled = False
        return {"operation": operation, "settings": settings, "plan": self.plans.pop(0) if self.plans else {}}

    def progress(self, handle):
        return handle["plan"].get("progress", "")

    def done(self, handle):
        return "hold" not in handle["plan"] or self.cancelled

    def cancel(self):
        self.cancelled = True
        return "Cancellation requested. Waiting for verified worker cleanup."

    def result(self, handle):
        plan, settings = handle["plan"], handle["settings"]
        if "error" in plan:
            raise RuntimeError(plan["error"])
        if settings["local_model"] != prove.BACKEND:
            folder = self.saves / uuid4().hex
            folder.mkdir()
            (folder / "textured_mesh.glb").write_bytes(glb())
            write_json(folder / "generation_report.json",
                       {"asset_name": settings["name"], "seed": settings["seed"], "model": "TRELLIS.2 · ROCm (experimental)",
                        "params": {"surface_detail": settings.get("native_detail", False)}, "number_of_faces": 12,
                        "time_seconds": 3.0, "peak_sampled_pci_vram_mib": 11_000, "worker_ram_peak_mib": 9000})
            return "Complete · backend worker resources reclaimed."
        image = settings.get("image")
        request = self.harness.request(
            Operation(handle["operation"]), seed=settings["seed"], name=settings["name"],
            image=Image.open(image) if image else None, atlas=4096,
            resolution=settings.get("d3d_resolution", 1024), patch_budget=settings.get("d3d_budget", 60_000),
            reuse_shape=settings.get("d3d_shape") or None)
        if not image:
            request = replace(request, image=None)
        env = dict(plan.get("env", {}))
        if "hold" in plan:
            env["D3D_FIXTURE_FAIL"] = plan["hold"]
        try:
            self.harness.run_job(request, env=env, cancel_after_failure="hold" in plan)
        except (BackendError, ValueError) as error:
            raise RuntimeError(str(error)) from error
        finally:
            self.harness.counter.write_text("0")  # The worker has exited; its VRAM is free again.
        return "Complete · backend worker resources reclaimed."

    def open_saved(self, asset):
        self.opened.append(asset)
        self.harness.storage.open(asset)


class ProofTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.harness = Harness(self.root / "app")
        self.driver = LocalDriver(self.harness)
        self.reference = self.root / "reference.png"
        Image.new("RGBA", (64, 64), (200, 90, 10, 255)).save(self.reference)
        def refuse():
            raise AssertionError("A test must never move the test process into another namespace.")

        for name, value in (("gpu_memory", lambda: (1500, 16_384)), ("worker_scopes", lambda: ["bark-inference-a.scope"]),
                            ("enter_offline_namespace", refuse)):
            patcher = patch.object(prove, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def proof(self, *arguments):
        args = prove.parse(["--reference", str(self.reference), "--out", str(self.root / "out"), *arguments, "--", "true"])
        args.poll = .01
        return prove.Proof(args)

    def run_quietly(self, action):
        with redirect_stdout(StringIO()):
            return action()

    def statuses(self, proof):
        return {entry["name"]: entry["status"] for entry in proof.results}

    def hold(self, stage):
        return {"hold": stage, "progress": "Direct3D-V3 512³ · step 2/15" if stage == "geometry"
                else "Sample PBR materials · step 1/20"}

    def test_default_run_proves_shape_cancel_textured_and_resume(self):
        proof = self.proof()
        self.driver.plans = [{}, self.hold("geometry"), {}, self.hold("paint")]
        kept = self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(self.statuses(proof), {
            "Geometry only at 512": "passed", "Cancel during geometry, then check cleanup": "passed",
            "Textured at 1024 with a 4096 atlas": "passed", "Interrupt painting and keep the finished shape": "passed"})
        shape, cancelled, textured, interrupted = proof.results
        self.assertEqual([call[0] for call in self.driver.calls], ["shape", "shape", "textured", "textured"])
        first = self.driver.calls[0][1]
        self.assertEqual((first["local_model"], first["d3d_resolution"], first["d3d_budget"], first["seed"],
                          first["randomize"], first["image"]),
                         (prove.BACKEND, 512, 60_000, 4242, False, self.reference))
        summary = shape["direct3d"]
        self.assertEqual([stage["resolution"] for stage in summary["stages"]], [512])
        self.assertEqual((summary["runtime"]["matches_pin"], summary["runtime"]["build_backend"]), (True, "hip"))
        self.assertEqual(summary["devices"], ["ROCm0 -- AMD Radeon RX 9070 XT (16304 MB)"])
        self.assertTrue(any("[d3d 3/4] Direct3D-V3" in line for line in summary["log_evidence"]))
        self.assertTrue(any("depth=22 C_dec=4" in line for line in summary["log_evidence"]))
        self.assertIsNone(summary["textured_faces"])
        self.assertTrue(Path(shape["files"]["white_mesh.glb"]).is_file())
        painted = textured["direct3d"]
        self.assertEqual([stage["resolution"] for stage in painted["stages"]], [512, 1024])
        self.assertTrue(painted["stages"][1]["budget_limited"])
        self.assertEqual((painted["pbr_field"], painted["atlas"], painted["normal_map"], painted["uv"]),
                         (1024, 4096, True, "xatlas"))
        self.assertIn("paint: PBR sampling + decode", painted["resource_stages"])
        self.assertEqual(set(textured["files"]), {"white_mesh.glb", "textured_mesh.glb", "geometry_preview.glb"})
        self.assertIn("released its resources", cancelled["message"])
        self.assertEqual(cancelled["cancelled_during"], "Direct3D-V3 512³ · step 2/15")
        self.assertEqual(kept, {"painted": textured["asset"], "rescued": interrupted["rescued"]})
        self.assertNotEqual(kept["painted"], kept["rescued"])
        self.assertEqual(self.driver.calls[3][1]["d3d_resolution"], 512)

    def test_after_a_restart_the_asset_reopens_and_the_rescued_shape_is_painted_without_geometry(self):
        proof = self.proof()
        self.driver.plans = [{}, self.hold("geometry"), {}, self.hold("paint")]
        kept = self.run_quietly(lambda: proof.run(self.driver))
        before = len(self.driver.calls)
        self.run_quietly(lambda: proof.after_restart(self.driver, kept))
        self.assertEqual(self.driver.opened, [kept["painted"]])
        operation, settings = self.driver.calls[before]
        self.assertEqual((operation, settings["d3d_shape"], settings["image"]), ("textured", kept["rescued"], None))
        repaint = proof.results[-1]
        self.assertEqual((repaint["name"], repaint["status"]),
                         ("Paint the saved shape without regenerating geometry", "passed"))
        self.assertEqual(repaint["direct3d"]["reused_shape"], kept["rescued"])
        self.assertTrue(all(name.startswith("paint: ") for name in repaint["direct3d"]["resource_stages"]))
        self.assertEqual(self.harness.records[-1]["stages"][0]["name"], "paint")
        self.assertEqual(len(self.harness.records[-1]["stages"]), 1)

    def test_a_cancel_that_leaves_work_behind_fails_the_scenario(self):
        proof = self.proof("--resolutions", "512")
        self.driver.plans = [{}, self.hold("geometry")]
        leftover = self.harness.jobs.queue_root / "stuck"
        with patch.object(prove, "worker_scopes", side_effect=[["a.scope"], ["a.scope", "bark-inference-b.scope"]]):
            self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(proof.results[1]["status"], "failed")
        self.assertIn("bark-inference-b.scope", proof.results[1]["detail"])
        proof = self.proof("--resolutions", "512")
        self.driver.plans = [{}, self.hold("geometry")]
        leftover.mkdir()
        self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(proof.results[1]["status"], "failed")
        self.assertIn("stuck", proof.results[1]["detail"])
        leftover.rmdir()
        proof = self.proof("--resolutions", "512")
        unverified = "Worker exit 137.\n\nWorker cleanup is still unverified. Heavyweight jobs remain blocked until it clears."
        self.driver.plans = [{}, {**self.hold("geometry"), "error": unverified}]
        self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(proof.results[1]["status"], "failed")
        self.assertIn("did not confirm a clean cancellation", proof.results[1]["detail"])
        self.assertIn("cleanup is still unverified", proof.results[1]["detail"])

    def test_a_job_that_finishes_instead_of_cancelling_or_never_starts_sampling_fails(self):
        proof = self.proof("--resolutions", "512", "--cancel-wait", "1")
        self.driver.plans = [{}, {"progress": "Direct3D-V3 512³ · step 2/15"}]
        self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(proof.results[1]["status"], "failed")
        self.assertIn("before it could be cancelled", proof.results[1]["detail"])
        proof = self.proof("--resolutions", "512", "--cancel-wait", "1")
        self.driver.plans = [{}, {"hold": "geometry", "progress": "Starting the Direct3D-V3 worker"}]
        self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(proof.results[1]["status"], "failed")
        self.assertIn("did not reach", proof.results[1]["detail"])
        self.assertTrue(self.driver.cancelled)  # The proof never leaves a job running.

    def test_a_failed_scenario_is_recorded_and_later_ones_still_run(self):
        proof = self.proof("--skip-cancel")
        self.driver.plans = [{}, {"error": "Painting can't start. Not enough GPU memory (VRAM): 900 MiB free of 16,384 MiB."}]
        kept = self.run_quietly(lambda: proof.run(self.driver))
        self.assertEqual(list(self.statuses(proof).values()), ["passed", "failed"])
        self.assertIn("Not enough GPU memory", proof.results[1]["detail"])
        self.assertEqual(kept, {"painted": None, "rescued": None})
        stopped = self.proof()
        self.driver.plans = [{"error": "The Direct3D-V3 runtime is missing or too old."}]
        self.run_quietly(lambda: stopped.run(self.driver))
        self.assertEqual(len(stopped.results), 1)  # Nothing else can be proved without geometry.

    def test_expected_refusals_pass_only_when_the_app_explains_them(self):
        proof = self.proof()
        (self.harness.models / "d3dv3_1536.gguf").unlink()
        self.driver.plans = [{}, {"error": "Geometry can't start. Not enough GPU memory (VRAM): 1,024 MiB free."}]
        self.run_quietly(lambda: proof.negative(self.driver))
        missing, shortage = proof.results
        self.assertEqual((missing["status"], shortage["status"]), ("passed", "passed"))
        self.assertIn("d3dv3_1536.gguf", missing["detail"])
        self.assertIn("setup_direct3d", missing["detail"])
        self.assertEqual(self.driver.calls[0][1]["d3d_resolution"], 1536)
        self.assertEqual(list(self.harness.jobs.queue_root.iterdir()), [])
        self.assertEqual(self.driver.assets(), set())
        unexplained = self.proof()
        self.driver.plans = [{"error": "Backend request failed: KeyError"}, {}]
        self.run_quietly(lambda: unexplained.negative(self.driver))
        self.assertEqual([entry["status"] for entry in unexplained.results], ["failed", "failed"])
        self.assertIn("succeeded", unexplained.results[1]["detail"])

    def test_1536_runs_only_with_measured_headroom_and_a_budget_that_can_add_detail(self):
        def vram(megabytes):
            return {"env": {"D3D_FIXTURE_VRAM": f"{self.harness.counter}:{megabytes}",
                            "D3D_FIXTURE_AT": "[d3d 1024] step  3/", "D3D_FIXTURE_VRAM_RELEASE": "1"}}

        def attempt(budget, plans):
            proof = self.proof("--resolutions", "512", "1024", "1536", "--skip-cancel", "--budget", str(budget))
            self.driver.plans, self.driver.calls = plans, []
            self.run_quietly(lambda: proof.run(self.driver))
            return proof.results[-1]

        tight = attempt(80_000, [{}, vram(13_800)])
        self.assertEqual((tight["name"], tight["status"]), ("Textured at 1536 with a 4096 atlas", "skipped"))
        self.assertIn("536 MiB", tight["detail"])
        self.assertEqual(len(self.driver.calls), 2)
        # The stand-in subject needs 61,230 patches at 1024, so a 60,000 budget already shrinks that stage.
        pointless = attempt(60_000, [{}, vram(9000)])
        self.assertEqual(pointless["status"], "skipped")
        self.assertIn("cannot add detail", pointless["detail"])
        self.assertIn("60,000", pointless["detail"])
        self.assertEqual(len(self.driver.calls), 2)
        roomy = attempt(80_000, [{}, vram(9000), {}])
        self.assertEqual(roomy["status"], "passed")
        self.assertEqual([stage["resolution"] for stage in roomy["direct3d"]["stages"]], [512, 1024, 1536])
        self.assertEqual(self.driver.calls[2][1]["d3d_budget"], 80_000)
        broken = attempt(80_000, [{}, {"error": "Painting can't start. Not enough GPU memory (VRAM)."}])
        self.assertEqual((broken["status"], len(self.driver.calls)), ("skipped", 2))
        self.assertIn("1024 run did not pass", broken["detail"])

    def test_budget_ladder_stops_when_the_subject_fits_or_the_app_refuses(self):
        proof = self.proof("--skip-cancel", "--ladder")
        self.run_quietly(lambda: proof.run(self.driver))
        ladder = proof.results[-1]
        self.assertEqual((ladder["name"], ladder["status"]), ("Patch budget ladder at 1024", "passed"))
        self.assertEqual([(point["budget"], point["budget_limited"]) for point in ladder["points"]],
                         [(60_000, True), (80_000, False)])
        self.assertEqual(ladder["points"][1]["effective_resolution"], 1024)
        self.assertEqual(ladder["stopped"], "The subject fits at full scale; a larger budget changes nothing.")
        refused = self.proof("--skip-cancel", "--ladder")
        self.driver.plans = [{}, {}, {}, {"error": "Geometry can't start. Not enough GPU memory (VRAM)."}]
        with patch.object(prove, "LADDER_STEP", 1_000):
            self.run_quietly(lambda: refused.run(self.driver))
        points = refused.results[-1]["points"]
        self.assertEqual([point["budget"] for point in points], [60_000, 61_000])
        self.assertIn("Not enough GPU memory", points[1]["refused"])
        self.assertEqual(refused.results[-1]["status"], "passed")

    def test_baseline_runs_only_the_engines_the_app_offers(self):
        self.driver.backends = (prove.BACKEND, prove.TRELLIS)
        proof = self.proof("--skip-cancel", "--baseline")
        self.run_quietly(lambda: proof.run(self.driver))
        names = [entry["name"] for entry in proof.results]
        self.assertEqual(names[-2:], ["TRELLIS.2 baseline, same reference and seed", "TRELLIS.2 Surface Detail baseline"])
        plain, detail = self.driver.calls[-2][1], self.driver.calls[-1][1]
        self.assertEqual((plain["local_model"], plain["seed"], plain["native_detail"], detail["native_detail"]),
                         (prove.TRELLIS, 4242, False, True))
        self.assertEqual(proof.results[-1]["report"]["peak_sampled_pci_vram_mib"], 11_000)
        self.driver.backends = (prove.BACKEND,)
        without = self.proof("--skip-cancel", "--baseline")
        self.run_quietly(lambda: without.run(self.driver))
        self.assertNotIn("TRELLIS.2 baseline, same reference and seed", [entry["name"] for entry in without.results])

    def test_report_states_isolation_measurements_and_what_was_not_covered(self):
        proof = self.proof("--skip-cancel")
        self.run_quietly(lambda: proof.run(self.driver))
        document = {"finished": "2026-12-15T12:00:00", "sandboxed": True, "launch": ["bash", "launch.sh"],
                    "network": {"interfaces": ["lo"], "loopback_works": True, "external_address_unreachable": True,
                                "name_lookup_fails": True, "offline": True, "namespace": "net:[4026532436]"},
                    "results": proof.results, "not_covered": ["The separate texture-detail pass was not run."]}
        text = prove.markdown(document)
        for expected in ("**Offline: True**", "net:[4026532436]", "| Geometry only at 512 | passed |",
                         "Stage 1024³: 22 blocks, decoder 4", "budget-limited, effective resolution",
                         "peak VRAM", "ROCm0 -- AMD Radeon RX 9070 XT", "matches the pinned commit: True",
                         "| paint: UV + bake |", "white_mesh.glb", "## Not covered by this run",
                         "0 tiny floaters dropped and 0 small holes filled",
                         "The separate texture-detail pass was not run.", "--d3d-max-tokens 60000"):
            self.assertIn(expected, text)
        json.dumps(document)  # The JSON report must be writable as is.
        document.update(sandboxed=False, network={**document["network"], "offline": False, "interfaces": ["lo", "enp5s0"]})
        self.assertIn("**Offline: False** (the network namespace was skipped on request)", prove.markdown(document))

    def free_ports(self):
        for _ in range(50):
            sockets = []
            try:
                first = socket.socket()
                sockets.append(first)
                first.bind(("127.0.0.1", 0))
                base = first.getsockname()[1]
                for port in (base + 1, base + 2):
                    other = socket.socket()
                    sockets.append(other)
                    other.bind(("127.0.0.1", port))
                return base
            except OSError:
                continue
            finally:
                for item in sockets:
                    item.close()
        self.skipTest("No three neighbouring loopback ports are free.")

    def test_main_runs_three_instances_and_writes_both_reports(self):
        stub = self.root / "app.py"
        stub.write_text(STUB_APP)
        models = self.root / "library"
        (models / "native").mkdir(parents=True)
        for name in ("d3dv3_512.gguf", "d3dv3_1024.gguf", "d3dv3_1536.gguf", "dinov3.gguf"):
            (models / "native" / name).write_bytes(b"GGUF")
        out, port, made = self.root / "proof", self.free_ports(), []

        def driver_for(url, saves, state):
            driver = LocalDriver(self.harness)
            made.append((url, saves, state))
            if len(made) == 1:
                driver.plans = [{}, self.hold("geometry"), {}, self.hold("paint")]
            if len(made) == 3:
                (self.harness.models / "d3dv3_1536.gguf").unlink()
                driver.plans = [{}, {"error": "Geometry can't start. Not enough GPU memory (VRAM): 0 MiB free."}]
            return driver

        code = self.run_quietly(lambda: prove.main(
            ["--reference", str(self.reference), "--out", str(out), "--models", str(models), "--skip-offline",
             "--port", str(port), "--", sys.executable, str(stub)], driver_for=driver_for))
        report = json.loads((out / "report.json").read_text())
        self.assertEqual([(entry["name"], entry["status"]) for entry in report["results"]], [
            ("Geometry only at 512", "passed"), ("Cancel during geometry, then check cleanup", "passed"),
            ("Textured at 1024 with a 4096 atlas", "passed"), ("Interrupt painting and keep the finished shape", "passed"),
            ("Reopen the saved asset after a restart", "passed"),
            ("Paint the saved shape without regenerating geometry", "passed"),
            ("Missing weights are refused before a worker starts", "passed"),
            ("Low VRAM is refused with the shortfall", "passed")])
        self.assertEqual(code, 0)
        self.assertEqual([url for url, _, _ in made], [f"http://127.0.0.1:{port + offset}" for offset in range(3)])
        self.assertEqual(made[0][1:], (out / "main-saves", out / "main-state"))
        self.assertEqual(made[1][1:], made[0][1:])  # The restarted instance reads the same saves and state.
        self.assertEqual(made[2][1:], (out / "negative-saves", out / "negative-state"))
        started = json.loads((out / "negative-state" / "started.json").read_text())
        library = out / "library-without-1536"
        self.assertEqual(started["arguments"][-2:], ["--model-library", str(library)])
        self.assertEqual(started["reserve"], str(16_384 - 1500))
        self.assertEqual(json.loads((out / "main-state" / "started.json").read_text())["reserve"], None)
        linked = sorted(path.name for path in (library / "native").iterdir())
        self.assertEqual(linked, ["d3dv3_1024.gguf", "d3dv3_512.gguf", "dinov3.gguf"])
        self.assertTrue(all((library / "native" / name).is_symlink() for name in linked))
        self.assertFalse(report["sandboxed"])
        text = (out / "report.md").read_text()
        self.assertIn("the network namespace was skipped on request", text)
        for expected in ("--baseline", "--ladder", "--renders", "--resolutions 512 1024 1536", "SUPRA-Tex"):
            self.assertIn(expected, "\n".join(report["not_covered"]))
        self.assertEqual(prove.runtime_processes(os.fsencode(str(out))), [])

    def test_main_reports_an_app_that_does_not_start(self):
        out = self.root / "proof"
        code = self.run_quietly(lambda: prove.main(
            ["--reference", str(self.reference), "--out", str(out), "--skip-offline", "--port", str(self.free_ports()),
             "--", "false"], driver_for=lambda *_: self.fail("No driver should be made.")))
        self.assertEqual(code, 1)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual([(entry["name"], entry["status"]) for entry in report["results"]], [("Run the proof", "failed")])
        self.assertIn("exited during startup", report["results"][0]["detail"])
        self.assertIn("Run the proof | failed", (out / "report.md").read_text())

    def test_command_line_needs_a_reference_a_new_folder_and_a_launch_command(self):
        def refused(*arguments):
            with self.assertRaises(SystemExit) as stopped, patch("sys.stderr", StringIO()) as errors:
                prove.main(list(arguments))
            return stopped.exception.code, errors.getvalue()

        code, message = refused("--reference", str(self.root / "absent.png"), "--out", str(self.root / "o"), "--", "true")
        self.assertEqual(code, 2)
        self.assertIn("is not a file", message)
        self.assertIn("launch command", refused("--reference", str(self.reference), "--out", str(self.root / "o"))[1])
        used = self.root / "used"
        used.mkdir()
        (used / "report.md").write_text("earlier")
        self.assertIn("not empty", refused("--reference", str(self.reference), "--out", str(used), "--", "true")[1])
        args = prove.parse(["--reference", str(self.reference), "--out", "o", "--", "bash", "launch.sh", "--flag"])
        self.assertEqual((args.launch, args.resolutions, args.budget, args.seed), (["bash", "launch.sh", "--flag"],
                                                                                    [512, 1024], 60_000, 4242))


class EnvironmentTests(unittest.TestCase):
    def test_the_private_namespace_has_loopback_and_nothing_else(self):
        script = ("import json, sys\nfrom scripts import prove_direct3d as prove\n"
                  "before = prove.network_evidence()\n"
                  "try:\n    prove.enter_offline_namespace()\nexcept OSError as error:\n    print('unavailable', error); sys.exit(0)\n"
                  "print(json.dumps([before, prove.network_evidence()]))\n")
        output = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                                cwd=Path(__file__).resolve().parents[1]).stdout.strip()
        if output.startswith("unavailable"):
            self.skipTest(f"This system does not allow private network namespaces: {output}")
        before, inside = json.loads(output)
        self.assertEqual(inside["interfaces"], ["lo"])
        self.assertTrue(inside["loopback_works"] and inside["external_address_unreachable"] and inside["name_lookup_fails"])
        self.assertTrue(inside["offline"])
        self.assertNotEqual(inside["namespace"], before["namespace"])
        self.assertEqual(before["namespace"], os.readlink("/proc/self/ns/net"))

    def test_evidence_is_offline_only_when_nothing_but_loopback_answers(self):
        def evidence(interfaces, outside, lookup):
            with (patch.object(prove.socket, "if_nameindex", return_value=list(enumerate(interfaces, 1))),
                  patch.object(prove, "reaches", side_effect=lambda address: address[0] == "127.0.0.1" or outside),
                  patch.object(prove, "resolves", return_value=lookup)):
                return prove.network_evidence()

        self.assertTrue(evidence(["lo"], False, False)["offline"])
        self.assertFalse(evidence(["lo", "enp5s0"], False, False)["offline"])
        self.assertFalse(evidence(["lo"], True, False)["offline"])
        self.assertFalse(evidence(["lo"], False, True)["offline"])
        self.assertEqual(evidence(["lo"], True, True)["interfaces"], ["lo"])

    def test_runtime_processes_are_found_by_this_proofs_own_state_folder(self):
        with TemporaryDirectory() as folder:
            cli = Path(folder) / "trellis-cli"
            cli.write_text("#!/bin/sh\nsleep 30\n")
            cli.chmod(0o700)
            child = subprocess.Popen([str(cli), f"{folder}/state/jobs/abc/reference.png"])
            try:
                deadline = monotonic() + 5
                found = []
                while not found and monotonic() < deadline:
                    found = prove.runtime_processes(os.fsencode(f"{folder}/state"))
                    sleep(.05)
                self.assertEqual(found, [(child.pid, os.readlink("/proc/self/ns/net"))])
                self.assertEqual(prove.runtime_processes(os.fsencode(f"{folder}/other-state")), [])
            finally:
                child.kill()
                child.wait()


class Stage:
    """A backend that reports progress, can be cancelled, and publishes a small saved asset."""

    name = "Stand-in"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))

    def __init__(self, storage):
        self.storage, self.requests = storage, []

    def run(self, request, cancelled, progress):
        self.requests.append(request)
        progress(.3, "Direct3D-V3 512³ · step 3/15")
        if request.name.endswith("hold"):
            if not cancelled.wait(30):
                raise BackendError("The stand-in was never cancelled.")
            raise Cancelled("Cancelled. The worker has released its resources.")
        if request.name.endswith("refuse"):
            raise BackendError("Geometry can't start. Not enough GPU memory (VRAM).")
        folder = self.storage.root / uuid4().hex
        folder.mkdir()
        (folder / "white_mesh.glb").write_bytes(glb())
        if request.image is not None:
            request.image.save(folder / "reference.png")
        report = {"asset_name": request.name, "seed": request.shape.seed, "model": "Stand-in",
                  "direct3d": {"geometry": {"requested": {"resolution": request.direct3d.resolution}}}}
        write_json(folder / "generation_report.json", report)
        return replace(self.storage.open(folder.name), report=report, seed=request.shape.seed)


@unittest.skipUnless(gr and gradio_client and uvicorn, "Needs Gradio, its client and Uvicorn.")
class DriverTests(unittest.TestCase):
    """The driver against the real interface, served on loopback."""

    def setUp(self):
        from fastapi import FastAPI

        from bark_and_bake.controller import SessionController
        from bark_and_bake.model_library import ModelLibrary
        from bark_and_bake.native_backend import Direct3DProfile, PROFILES
        from bark_and_bake.storage import AssetStorage
        from bark_and_bake.ui import MainWindow

        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.storage = AssetStorage(self.root / "saves")
        (self.root / "library").mkdir()
        (self.root / "state").mkdir()
        self.backend = Stage(self.storage)
        self.reference = self.root / "reference.png"
        Image.new("RGB", (96, 64), (200, 90, 10)).save(self.reference)
        environment = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                                              "GRADIO_ANALYTICS_ENABLED": "False"})
        environment.start()
        self.addCleanup(environment.stop)
        notifications = patch("bark_and_bake.ui.notify_generation")
        notifications.start()
        self.addCleanup(notifications.stop)

        def serve():
            window = MainWindow(SessionController(self.backend, self.storage), "test",
                                library=ModelLibrary(self.root / "library"),
                                native_choices={**PROFILES, prove.BACKEND: Direct3DProfile()})
            ui = window.build()
            ui.queue(default_concurrency_limit=8, max_size=24)
            app = gr.mount_gradio_app(FastAPI(), ui, "/", allowed_paths=[str(self.storage.root)])
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False))
            thread = Thread(target=server.run, daemon=True)
            thread.start()
            deadline = monotonic() + 30
            while not server.started and monotonic() < deadline:
                sleep(.05)
            self.assertTrue(server.started, "The test server did not start.")

            def stop():
                server.should_exit = True
                thread.join(timeout=20)

            self.addCleanup(stop)
            return prove.Driver(f"http://127.0.0.1:{port}", self.storage.root, self.root / "state")

        self.serve = serve

    def test_interface_exposes_what_the_proof_sends(self):
        driver = self.serve()
        self.assertTrue(driver.offers(prove.BACKEND))
        self.assertTrue(driver.offers(prove.TRELLIS))
        self.assertFalse(driver.offers("native:absent"))
        shape, textured = driver.parameters("/generate_shape"), driver.parameters("/generate_textured")
        for name in ("image", "name", "seed", "randomize", "local_model", *SETTINGS):
            self.assertIn(name, shape)
            self.assertIn(name, textured)
        self.assertEqual((shape["d3d_resolution"], shape["d3d_budget"], shape["d3d_shape"]), (1024, 60_000, ""))
        self.assertIn("native_detail" if "native_detail" in textured else "native_steps", textured)
        self.assertNotIn("native_steps", shape)
        with self.assertRaisesRegex(RuntimeError, "does not offer: d3d_absent"):
            driver.start("shape", d3d_absent=1)

    def test_a_job_sends_the_reference_and_settings_and_returns_the_saved_asset(self):
        driver = self.serve()
        before = driver.assets()
        handle = driver.start("shape", image=self.reference, name="Sidekick", seed=77, randomize=False,
                              local_model=prove.BACKEND, d3d_resolution=512, d3d_budget=80_000)
        status = driver.result(handle)
        self.assertTrue(driver.done(handle))
        self.assertIn("Complete", status)
        request = self.backend.requests[-1]
        self.assertEqual((request.backend, request.name, request.shape.seed, request.shape.randomize,
                          request.direct3d.resolution, request.direct3d.patch_budget, request.image.size),
                         (prove.BACKEND, "Sidekick", 77, False, 512, 80_000, (96, 64)))
        created, = driver.assets() - before
        self.assertEqual(json.loads((self.storage.root / created / "generation_report.json").read_text())["seed"], 77)

    def test_progress_is_visible_and_cancel_stops_the_same_sessions_job(self):
        driver = self.serve()
        handle = driver.start("shape", image=self.reference, name="please hold", seed=5, randomize=False,
                              local_model=prove.BACKEND)
        deadline = monotonic() + 20
        seen = ""
        while "step" not in seen and monotonic() < deadline:
            seen = driver.progress(handle)
            sleep(.05)
        self.assertEqual(seen, "Direct3D-V3 512³ · step 3/15")
        self.assertFalse(driver.done(handle))
        self.assertIn("Cancellation requested", driver.cancel())
        with self.assertRaisesRegex(Exception, "Cancelled. The worker has released its resources."):
            driver.result(handle)
        self.assertEqual(driver.assets(), set())

    def test_the_apps_refusal_reaches_the_proof_in_its_own_words(self):
        driver = self.serve()
        handle = driver.start("shape", image=self.reference, name="refuse", seed=5, randomize=False,
                              local_model=prove.BACKEND)
        with self.assertRaisesRegex(Exception, r"Geometry can't start\. Not enough GPU memory"):
            driver.result(handle)

    def test_after_a_restart_saved_assets_open_and_a_saved_shape_can_be_painted(self):
        first = self.serve()
        first.result(first.start("shape", image=self.reference, name="Keeper", seed=9, randomize=False,
                                 local_model=prove.BACKEND, d3d_resolution=512))
        asset, = first.assets()
        restarted = self.serve()  # A new interface lists what is on disk, as the app does after a restart.
        restarted.open_saved(asset)
        restarted.result(restarted.start("textured", name="Second coat", seed=10, randomize=False,
                                         local_model=prove.BACKEND, d3d_shape=asset))
        request = self.backend.requests[-1]
        self.assertEqual((request.operation, request.direct3d.reuse_shape, request.image),
                         (Operation.TEXTURED, asset, None))
        with self.assertRaises(Exception):
            restarted.open_saved("missing")


class StagedBackend:
    """Route the interface's requests to the real Direct3D-V3 worker over the stand-in runtime."""

    name = "Stand-in Hunyuan"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))

    def __init__(self, harness):
        self.harness, self.plans, self.requests = harness, [], []

    def run(self, request, cancelled, progress):
        self.requests.append(request)
        plan = self.plans.pop(0) if self.plans else {}
        env = {}
        if "hold" in plan:  # Report a stage, wait for the page's cancel, then fail that stage as a cancelled job does.
            progress(.3, plan["progress"])
            if not cancelled.wait(60):
                raise BackendError("The job was never cancelled.")
            env["D3D_FIXTURE_FAIL"] = plan["hold"]
        return self.harness.run_job(request, env=env, cancel_after_failure="hold" in plan)


@unittest.skipUnless(gr and gradio_client and uvicorn, "Needs Gradio, its client and Uvicorn.")
class EndToEndTests(unittest.TestCase):
    """The whole proof through the real interface, controller, worker and staged runner; only the GPU runtime
    and the systemd supervisor are stand-ins."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.harness = Harness(self.root / "app")
        self.backend = StagedBackend(self.harness)
        (self.root / "library").mkdir()
        self.reference = self.root / "reference.png"
        Image.new("RGBA", (96, 96), (200, 90, 10, 255)).save(self.reference)
        patches = [patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                                           "GRADIO_ANALYTICS_ENABLED": "False"}),
                   patch("bark_and_bake.ui.notify_generation"),
                   patch.object(prove, "gpu_memory", lambda: (1500, 16_384)),
                   patch.object(prove, "worker_scopes", lambda: ["bark-inference-frontend.scope"])]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def serve(self):
        from fastapi import FastAPI

        from bark_and_bake.controller import SessionController
        from bark_and_bake.model_library import ModelLibrary
        from bark_and_bake.ui import MainWindow

        window = MainWindow(SessionController(self.backend, self.harness.storage), "test",
                            library=ModelLibrary(self.root / "library"),
                            native_choices={prove.BACKEND: self.harness.worker.profile})
        ui = window.build()
        ui.queue(default_concurrency_limit=8, max_size=24)
        app = gr.mount_gradio_app(FastAPI(), ui, "/", allowed_paths=[str(self.harness.storage.root)],
                                  blocked_paths=[str(self.harness.jobs.queue_root)])
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        deadline = monotonic() + 30
        while not server.started and monotonic() < deadline:
            sleep(.05)
        self.assertTrue(server.started, "The test server did not start.")

        def stop():
            server.should_exit = True
            thread.join(timeout=20)

        self.addCleanup(stop)
        return prove.Driver(f"http://127.0.0.1:{port}", self.harness.storage.root, self.harness.root)

    def test_every_default_scenario_passes_through_the_real_interface(self):
        args = prove.parse(["--reference", str(self.reference), "--out", str(self.root / "out"), "--", "true"])
        args.poll = .05
        proof = prove.Proof(args)
        self.backend.plans = [{}, {"hold": "geometry", "progress": "Direct3D-V3 512³ · step 2/15"}, {},
                              {"hold": "paint", "progress": "Sample PBR materials · step 1/20"}]
        with redirect_stdout(StringIO()):
            kept = proof.run(self.serve())
            proof.after_restart(self.serve(), kept)  # A new interface over the same saves, as after a restart.
            (self.harness.models / "d3dv3_1536.gguf").unlink()
            self.harness.counter.write_text(str(15 * 1024**3))  # Another app now holds nearly all the VRAM.
            proof.negative(self.serve())
        outcome = [(entry["name"], entry["status"], entry.get("detail", "")[:300]) for entry in proof.results]
        self.assertEqual([(name, status) for name, status, _ in outcome], [
            ("Geometry only at 512", "passed"), ("Cancel during geometry, then check cleanup", "passed"),
            ("Textured at 1024 with a 4096 atlas", "passed"), ("Interrupt painting and keep the finished shape", "passed"),
            ("Reopen the saved asset after a restart", "passed"),
            ("Paint the saved shape without regenerating geometry", "passed"),
            ("Missing weights are refused before a worker starts", "passed"),
            ("Low VRAM is refused with the shortfall", "passed")], outcome)
        textured, repainted, shortage = proof.results[2], proof.results[5], proof.results[7]
        self.assertEqual((textured["direct3d"]["atlas"], textured["direct3d"]["pbr_field"]), (4096, 1024))
        self.assertIn("Complete", textured["status_line"])
        self.assertIn("patch budget limited the 1024³ stage", textured["status_line"])
        self.assertEqual(repainted["direct3d"]["reused_shape"], kept["rescued"])
        self.assertIn("without regenerating geometry", repainted["status_line"])
        self.assertRegex(shortage["detail"], r"Geometry can't start\. Not enough GPU memory \(VRAM\): 1,024 MiB free")
        # The reference reached the worker as uploaded, and the repaint used the shape's own saved reference.
        self.assertEqual(self.backend.requests[0].image.size, (96, 96))
        self.assertIsNone(self.backend.requests[4].image)
        json.dumps(proof.results)
        document = {"finished": "now", "sandboxed": False, "launch": ["true"], "results": proof.results,
                    "not_covered": [], "network": {"namespace": "net:[1]", "interfaces": ["lo"], "loopback_works": True,
                                                   "external_address_unreachable": True, "name_lookup_fails": True,
                                                   "offline": True}}
        self.assertIn("Painted the saved shape", prove.markdown(document))


if __name__ == "__main__":
    unittest.main()
