# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Direct3D-V3 setup tests. Downloads are served by a local stand-in; nothing leaves this computer."""

from contextlib import redirect_stdout
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from bark_and_bake.direct3d import RUNTIME_COMMIT
from scripts import setup_direct3d, setup_model_library
from tests.direct3d_fixture import COMMIT, d3d_gguf, gguf, write_models


class Files:
    """Serve named byte strings over HTTP with Range support, recording each request."""

    def __init__(self, files, *, ranges=True):
        self.files, self.requests, self.agents = files, [], []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                data = owner.files[self.path.rsplit("/", 1)[1]]
                start = 0
                owner.requests.append((self.path, self.headers.get("Range")))
                owner.agents.append(self.headers.get("User-Agent", ""))
                if ranges and (requested := self.headers.get("Range")):
                    start = int(re.fullmatch(r"bytes=(\d+)-", requested)[1])
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                self.wfile.write(data[start:])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class SetupTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.native = self.root / "native"

    def serve(self, files, **options):
        server = Files(files, **options)
        self.addCleanup(server.close)
        return server

    def test_pinned_inventory_matches_the_published_files(self):
        inventory = json.loads(setup_direct3d.INVENTORY.read_text())
        self.assertEqual(sorted(inventory), ["native/d3dv3_1024.gguf", "native/d3dv3_1536.gguf", "native/d3dv3_512.gguf",
                                             "native/dinov3_vithplus.gguf", "native/shape_enc.gguf"])
        self.assertEqual(sum(item["size"] for item in inventory.values()), 11_521_458_784)
        self.assertEqual(sum(item["size"] for item in inventory.values() if item["from_resolution"] == 512
                             and item["repo"] == "ilintar/direct3d-v3-gguf"), 4_725_718_784)
        for item in inventory.values():
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(setup_direct3d.source(inventory["native/shape_enc.gguf"]),
                         "https://huggingface.co/ilintar/trellis2-gguf/resolve/"
                         "13808dd52c2b14c8aa4b132e6129cc4f6a2edb54/shape_enc.gguf")
        self.assertEqual(inventory["native/d3dv3_512.gguf"]["sha256"],
                         "ac06dc41d858fdb7715148482d856b3d9fabcc4d8c9d484babaf7ea6b2d23454")

    def test_download_resumes_a_partial_file_and_publishes_only_a_verified_one(self):
        data = bytes(range(256)) * 4000
        server = self.serve({"model.gguf": data})
        target = self.root / "model.gguf"
        target.with_name(".model.gguf.part").write_bytes(data[:300_000])
        notes = []
        setup_direct3d.fetch(f"{server.url}/x/model.gguf", target, len(data), sha256(data).hexdigest(), report=notes.append)
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(server.requests, [("/x/model.gguf", "bytes=300000-")])
        self.assertEqual(server.agents, ["bark-and-bake-setup"])  # Some hosts refuse the default Python agent.
        self.assertFalse(target.with_name(".model.gguf.part").exists())
        self.assertTrue(notes)

    def test_download_restarts_when_the_server_ignores_the_range(self):
        data = b"weights" * 50_000
        server = self.serve({"model.gguf": data}, ranges=False)
        target = self.root / "model.gguf"
        target.with_name(".model.gguf.part").write_bytes(b"stale bytes")
        setup_direct3d.fetch(f"{server.url}/model.gguf", target, len(data), sha256(data).hexdigest(), report=lambda _: None)
        self.assertEqual(target.read_bytes(), data)

    def test_a_download_with_the_wrong_content_is_removed_not_installed(self):
        server = self.serve({"model.gguf": b"tampered" * 1000})
        target = self.root / "model.gguf"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            setup_direct3d.fetch(f"{server.url}/model.gguf", target, 8000, sha256(b"expected").hexdigest(),
                                 report=lambda _: None)
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name(".model.gguf.part").exists())
        with self.assertRaisesRegex(ValueError, "expected 9,000"):
            setup_direct3d.fetch(f"{server.url}/model.gguf", target, 9000, "0" * 64, report=lambda _: None)

    def run_setup(self, *arguments, inventory=None, opener=urlopen):
        with (patch.object(setup_direct3d, "INVENTORY", inventory or setup_direct3d.INVENTORY),
              redirect_stdout(StringIO()) as output):
            code = setup_direct3d.main([str(self.root), *arguments], opener=opener)
        return code, output.getvalue()

    def test_reports_what_is_missing_without_touching_the_network(self):
        write_models(self.native, resolutions=())

        def refuse(*_, **__):
            self.fail("Setup contacted the network without --download.")

        code, output = self.run_setup("--resolution", "1024", opener=refuse)
        self.assertEqual(code, 1)
        self.assertIn("4 of 4 Direct3D-V3 files are missing", output)  # Stand-in files have other sizes.
        self.assertIn("https://huggingface.co/ilintar/direct3d-v3-gguf/resolve/"
                      "0098c0afd52522f233791882be67ba3f76dbeade/d3dv3_1024.gguf", output)
        self.assertNotIn("d3dv3_1536.gguf", output)
        self.assertIn("--download", output)

    def test_downloads_verifies_and_confirms_the_layout(self):
        write_models(self.native, resolutions=())
        files = {"d3dv3_512.gguf": d3d_gguf(512), "dinov3_vithplus.gguf": gguf({"general.architecture": "dinov3-vith16plus"}),
                 "shape_enc.gguf": gguf({"general.architecture": "shape-enc"})}
        for name in ("dinov3_vithplus.gguf", "shape_enc.gguf"):
            (self.native / name).unlink()
        server = self.serve(files)
        inventory = self.root / "inventory.json"
        inventory.write_text(json.dumps({
            f"native/{name}": {"repo": "stand-in", "revision": "0" * 40, "path": name, "size": len(data),
                               "sha256": sha256(data).hexdigest(), "from_resolution": 512}
            for name, data in files.items()}))
        with patch.object(setup_direct3d, "source", lambda item: f"{server.url}/{item['path']}"):
            code, output = self.run_setup("--resolution", "512", "--download", inventory=inventory)
            self.assertEqual(code, 0, output)
            self.assertIn("ready", output)
            self.assertIn("build_direct3d_cli.sh", output)
            self.assertEqual(len(server.requests), 3)
            again, _ = self.run_setup("--resolution", "512", "--download", "--verify", inventory=inventory)
            self.assertEqual((again, len(server.requests)), (0, 3))
            older = d3d_gguf(512, depth=17, decoder=8)
            (self.native / "d3dv3_512.gguf").write_bytes(older)
            listed = json.loads(inventory.read_text())
            listed["native/d3dv3_512.gguf"].update(size=len(older), sha256=sha256(older).hexdigest())
            inventory.write_text(json.dumps(listed))
            wrong, output = self.run_setup("--resolution", "512", "--verify", inventory=inventory)
        self.assertEqual(wrong, 1)
        self.assertIn("1.0 layout", output)

    def test_standard_library_check_ignores_the_optional_files(self):
        base = json.loads(Path(setup_model_library.__file__).with_name("model_files.json").read_text())
        self.assertFalse(any("d3dv3" in name or "vithplus" in name or "shape_enc" in name for name in base))

        def check(*arguments):
            with (patch("sys.argv", ["setup_model_library", str(self.root), *arguments]),
                  redirect_stdout(StringIO()) as output):
                return setup_model_library.main(), output.getvalue()

        code, output = check()
        self.assertEqual(code, 1)
        self.assertIn(f"0/{len(base)} pinned files", output)
        self.assertNotIn("d3dv3", output)
        self.assertIn("docs/model-lab.md", output)
        code, output = check("--profile", "direct3d")
        self.assertEqual(code, 1)
        self.assertIn("0/5 pinned files", output)
        self.assertIn("d3dv3_512.gguf", output)
        self.assertIn("docs/direct3d-v3.md", output)
        self.assertNotIn("docs/model-lab.md", output)


class BuildScriptTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/build_direct3d_cli.sh"

    def test_script_parses_and_explains_itself_without_building(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(self.script)]).returncode, 0)
        usage = subprocess.run(["bash", str(self.script), "--help"], capture_output=True, text=True, timeout=30,
                               env={**os.environ, "HOME": "/nonexistent-home"})
        self.assertEqual(usage.returncode, 0)
        self.assertIn("/nonexistent-home/.local/opt/bark-and-bake-native-rocm-v0.9.1-direct3d", usage.stdout)
        self.assertIn("BARK_DIRECT3D_NO_PATCH", usage.stdout)

    def test_every_place_pins_the_same_runtime_commit_and_install_path(self):
        text = self.script.read_text()
        self.assertIn(f"commit={RUNTIME_COMMIT}", text)
        self.assertEqual(RUNTIME_COMMIT, COMMIT)
        self.assertIn(RUNTIME_COMMIT, (self.root / "docs/direct3d-v3.md").read_text())
        install = ".local/opt/bark-and-bake-native-rocm-v0.9.1-direct3d"
        self.assertIn(install, text)
        self.assertIn(f"$HOME/{install}/trellis-cli", (self.root / "scripts/launch_model_lab.sh").read_text())
        self.assertIn("-DTRELLIS_WEBP=OFF", text)  # The app checks lossless PNG atlases.
        self.assertIn("-DGGML_HIP=ON", text)
        patch_text = (self.root / "patches/trellis-v0.9.1-direct3d-report.patch").read_text()
        self.assertIn("src/direct3d_geom.cpp", patch_text)
        self.assertIn("patch scale %.4f -> %zu patches (budget %d)", patch_text)


if __name__ == "__main__":
    unittest.main()
