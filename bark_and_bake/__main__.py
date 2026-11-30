# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run the independent app and connect a separately installed worker."""

import argparse
import os
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-root", type=Path, help="Separately installed patched Hunyuan backend checkout.")
    parser.add_argument("--backend-python", type=Path, help="Python executable from the backend's ROCm environment.")
    parser.add_argument("--real-esrgan", type=Path, help="Path to the separately obtained backend checkpoint.")
    parser.add_argument("--hf-modules-cache", type=Path)
    parser.add_argument("--save-dir", type=Path, default=Path.home() / ".local/share/bark-and-bake/assets")
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/bark-and-bake")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--backend-model", default="tencent/Hunyuan3D-2.1")
    parser.add_argument("--backend-subfolder", default="hunyuan3d-dit-v2-1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--enable-text-reference", action="store_true")
    parser.add_argument("--shape-only-backend", action="store_true")
    parser.add_argument("--scoped", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a loopback port from 1024 through 65535.")
    if not args.scoped:
        command = [sys.executable, "-u", "-m", "scripts.watchdog", "--frontend", "--",
                   "nice", "-n", "5", sys.executable, "-u", "-m", "bark_and_bake", "--scoped", *sys.argv[1:]]
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        os.environ.setdefault("GRADIO_TEMP_DIR", str(args.state_dir.expanduser().resolve() / "gradio"))
        os.execv(sys.executable, command)
    from hy3dpaint.host_memory import current_cgroup

    if os.environ.get("BARK_WORKER_SCOPE") != current_cgroup().name:
        parser.error("The guarded application scope is unavailable. Launch without --scoped.")
    from bark_and_bake.application import Application
    from bark_and_bake.backends import HunyuanConfig

    state = args.state_dir.expanduser().resolve()
    saves = args.save_dir.expanduser().resolve()
    if saves == Path.home() or saves.is_relative_to(state) or state.is_relative_to(saves):
        parser.error("Use dedicated, separate application state and saved-asset directories.")
    backend = None
    if args.backend_root:
        root = args.backend_root.expanduser().resolve()
        # Do not resolve the Python symlink: venv discovery depends on its directory.
        runtime = args.backend_python or root / ".venv/bin/python"
        weights = args.real_esrgan or root / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        flags = ["--model_path", args.backend_model, "--subfolder", args.backend_subfolder, "--device", args.device]
        if args.enable_text_reference:
            flags.append("--enable_t23d")
        if args.shape_only_backend:
            flags.append("--disable_tex")
        backend = HunyuanConfig(
            root / "gradio_app.py", runtime.expanduser().absolute(), weights.expanduser().resolve(),
            state / "original-animation", args.hf_modules_cache, tuple(flags),
            multi_view="mv" in args.backend_model, text_reference=args.enable_text_reference,
            texturing=not args.shape_only_backend,
        )
    try:
        Application(saves, state, backend).run("127.0.0.1", args.port)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"Bark & Bake: {error}\n")


if __name__ == "__main__":
    main()
