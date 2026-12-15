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
    parser.add_argument("--model-library", type=Path, help="Local directory of trusted single-view Hunyuan shape checkpoints.")
    parser.add_argument("--image-library", type=Path, help="Trusted local Diffusers models; defaults to MODEL_LIBRARY/image.")
    parser.add_argument("--image-python", type=Path, help="Python with ROCm PyTorch and image dependencies; defaults to the worker Python.")
    parser.add_argument("--native-cli", type=Path, help="Separately installed ROCm build of trellis-cli.")
    parser.add_argument("--trellis-detail-cli", type=Path, help="Optional patched trellis-cli for Surface Detail only.")
    parser.add_argument("--direct3d-cli", type=Path,
                        help="Optional ROCm trellis-cli v0.9.1 or newer for the experimental Direct3D-V3 backend.")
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

    # A distro package can ship its Gradio frontend alongside this module.
    # Keep it off PYTHONPATH so separately installed model workers retain their own runtimes.
    gradio_runtime = Path(__file__).resolve().parent.parent / "gradio-runtime"
    if gradio_runtime.is_dir():
        sys.path.insert(0, str(gradio_runtime))

    from bark_and_bake.application import Application
    from bark_and_bake.backends import HunyuanConfig
    from bark_and_bake.model_library import ModelLibrary

    state = args.state_dir.expanduser().resolve()
    saves = args.save_dir.expanduser().resolve()
    if saves == Path.home() or saves.is_relative_to(state) or state.is_relative_to(saves):
        parser.error("Use dedicated, separate application state and saved-asset directories.")
    library = None
    if args.model_library:
        if not args.backend_root or "mv" in args.backend_model:
            parser.error("--model-library requires a single-view Hunyuan backend.")
        try:
            library = ModelLibrary(args.model_library)
        except (OSError, ValueError) as error:
            parser.error(f"Could not open the model library: {error}")
        if library.root == Path.home() or any(
            library.root.is_relative_to(path) or path.is_relative_to(library.root) for path in (saves, state)
        ):
            parser.error("Use a dedicated model library outside application state and saves.")
    if args.native_cli and (not library or args.shape_only_backend):
        parser.error("--native-cli requires --model-library with a single-view Hunyuan paint worker.")
    if args.trellis_detail_cli and not args.native_cli:
        parser.error("--trellis-detail-cli requires --native-cli.")
    if args.direct3d_cli and not library:
        parser.error("--direct3d-cli requires --model-library with a single-view Hunyuan worker.")
    backend = None
    if args.backend_root:
        root = args.backend_root.expanduser().resolve()
        # Do not resolve the Python symlink: venv discovery depends on its directory.
        runtime = args.backend_python or root / ".venv/bin/python"
        weights = args.real_esrgan or root / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        flags = ["--device", args.device]
        if args.enable_text_reference:
            flags.append("--enable_t23d")
        if args.shape_only_backend:
            flags.append("--disable_tex")
        backend = HunyuanConfig(
            root / "gradio_app.py", runtime.expanduser().absolute(), weights.expanduser().resolve(),
            state / "original-animation", args.hf_modules_cache, tuple(flags),
            multi_view="mv" in args.backend_model, text_reference=args.enable_text_reference,
            texturing=not args.shape_only_backend, model_path=args.backend_model, subfolder=args.backend_subfolder,
            device=args.device,
        )
    try:
        image_library = args.image_library.expanduser().resolve() if args.image_library else None
        if image_library and (image_library == Path.home() or any(
            image_library.is_relative_to(path) or path.is_relative_to(image_library) for path in (saves, state)
        )):
            raise ValueError("Use a dedicated image library outside application state and saves.")
        image_python = args.image_python.expanduser().absolute() if args.image_python else None
        if image_python and (not image_python.is_file() or not os.access(image_python, os.X_OK)):
            raise ValueError("The image worker Python executable is missing or not executable.")
        native_cli = args.native_cli.expanduser().resolve() if args.native_cli else None
        detail_cli = args.trellis_detail_cli.expanduser().resolve() if args.trellis_detail_cli else None
        direct3d_cli = args.direct3d_cli.expanduser().resolve() if args.direct3d_cli else None
        Application(saves, state, backend, library=library, native_cli=native_cli,
                     trellis_detail_cli=detail_cli, image_library=image_library, image_python=image_python,
                     direct3d_cli=direct3d_cli).run("127.0.0.1", args.port)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Bark & Bake: {error}\n")


if __name__ == "__main__":
    main()
