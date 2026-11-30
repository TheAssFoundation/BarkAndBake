# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Backend contract and out-of-process adapter for a separately installed engine."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from typing import Callable, Protocol
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

from bark_and_bake.models import (
    BackendError, Cancelled, Capabilities, ExportRequest, FinishingRequest, GenerationRequest,
    MaterialRequest, Operation, Request, Result,
)
from bark_and_bake.reference import UPLOAD_LIMIT, check_image
from bark_and_bake.storage import AssetStorage
from hy3dpaint.host_memory import ResourceLimit, current_cgroup
from hy3dpaint.residency import reservation, status, write_json


Progress = Callable[[float, str], None]


class Backend(Protocol):
    name: str
    capabilities: Capabilities

    def run(self, request: Request, cancelled: Event, progress: Progress) -> Result: ...


class DisconnectedBackend:
    name = "No backend configured"
    capabilities = Capabilities()

    def run(self, request: Request, cancelled: Event, progress: Progress) -> Result:
        raise BackendError("Configure a backend on the command line before starting a job.")


@dataclass(frozen=True)
class HunyuanConfig:
    entrypoint: Path
    python: Path
    real_esrgan: Path | None
    assets: Path
    model_cache: Path | None = None
    flags: tuple[str, ...] = ()
    multi_view: bool = False
    text_reference: bool = False
    texturing: bool = True


def read_record(path: Path, limit: int) -> dict | list:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Backend message exceeds its limit: {path.name}.")
    return json.loads(data)


class HunyuanWorker:
    """Bridge the deployed JSON worker protocol; imports no code from it."""

    name = "Hunyuan 3D 2.1 · ROCm"

    def __init__(self, config: HunyuanConfig, storage: AssetStorage, queue_root: Path):
        self.config = config
        self.storage = storage
        self.queue_root = queue_root
        self.queue_root.mkdir(mode=0o700, exist_ok=True)
        self._abandoned: tuple[Path, ...] = ()
        operations = {Operation.SHAPE, Operation.EXPORT, Operation.FINISHING, Operation.MATERIALS}
        if config.texturing:
            operations.add(Operation.TEXTURED)
        self.capabilities = Capabilities(frozenset(operations), contour=not config.multi_view,
                                         ray_comparison=not config.multi_view, barking=config.texturing,
                                         multi_view=config.multi_view, text_reference=config.text_reference)

    def _check_installation(self, op: Operation) -> None:
        if not self.config.entrypoint.is_file() or not os.access(self.config.python, os.X_OK):
            raise BackendError("The configured backend entrypoint or Python executable is missing.")
        if op == Operation.TEXTURED and (self.config.real_esrgan is None or not self.config.real_esrgan.is_file()):
            raise BackendError("The configured RealESRGAN checkpoint is missing. Install or select the backend weight.")
        scope = os.environ.get("BARK_WORKER_SCOPE")
        if not scope or scope != current_cgroup().name:
            raise BackendError("Launch Bark & Bake in its systemd user scope before starting backend work.")

    def _values(self, request: Request) -> list:
        if isinstance(request, GenerationRequest):
            request.validate()
            if self.config.multi_view and not any(request.views):
                raise ValueError("This backend requires at least one of the four view images.")
            shape = request.shape
            values = [request.caption, request.image, *request.views, shape.steps, shape.guidance, shape.seed,
                      shape.octree, shape.remove_background, shape.chunks, shape.randomize]
            if request.operation == Operation.TEXTURED:
                values += [request.reconstruct, request.name, request.paint.face_limit, request.paint.steps]
            else:
                values.append(request.name)
            values += [request.contour, request.contour_strength, request.contour_iterations, request.ray_comparison]
            if request.operation == Operation.TEXTURED:
                values.append(request.barking)
            return values
        if isinstance(request, MaterialRequest):
            if request.uploaded:
                source = request.uploaded
                if not source.is_file() or source.suffix.lower() != ".glb" or source.stat().st_size > UPLOAD_LIMIT:
                    raise ValueError("Choose an available GLB under 192 MiB.")
            else:
                self.storage.verify_textured_input(self.storage.lookup(request.saved_id))
            return [None if request.uploaded else request.saved_id,
                    str(request.uploaded) if request.uploaded else None, request.image, request.name]
        if isinstance(request, FinishingRequest):
            if not request.inspect:
                raise ValueError("Enable inspection and choose a saved textured asset.")
            self.storage.verify_textured_input(self.storage.lookup(request.saved_id), needs_reference=True)
            return [request.saved_id, request.inspect, request.cleanup]
        if isinstance(request, ExportRequest):
            request.validate()
            return [str(self.storage.owned_file(request.raw)),
                    str(self.storage.owned_file(request.textured)) if request.textured else None,
                    request.file_type, request.simplify, request.include_texture, request.faces]
        raise ValueError("Unsupported backend request.")

    def _prepare(self, operation: Operation, values: list, folder: Path) -> Path:
        encoded = []
        for index, value in enumerate(values):
            if isinstance(value, Image.Image):
                check_image(value)
                name = f"image-{index}.png"
                value.save(folder / name, format="PNG")
                value = {"image": name}
            encoded.append(value)
        request_file = folder / "request.json"
        write_json(request_file, {"version": 1, "kind": operation.value, "values": encoded})
        return request_file

    def _decode(self, operation: Operation, values: list) -> Result:
        def path(value=None):
            if isinstance(value, dict):
                value = value.get("value")
            return self.storage.owned_file(value, optional=True)

        def rays(raw):
            names = ("ray_refinement.json", "ray_comparison.png", "ray_before_after.png",
                     "ray_comparison.npz", "ray_comparison_after.npz", "white_mesh_original.glb")
            return tuple(path(raw.parent / name) for name in names if (raw.parent / name).is_file())

        if operation == Operation.TEXTURED:
            original = path(values[5])
            raw = path(original.parent / "white_mesh.glb")
            return Result(raw, path(values[1]), original, path(values[6]), values[3], int(values[4]), rays=rays(raw))
        if operation == Operation.SHAPE:
            raw = path(values[0])
            return Result(raw=raw, preview=raw, report=values[2], seed=int(values[3]), rays=rays(raw))
        if operation == Operation.MATERIALS:
            return Result(preview=path(values[2]), package=path(values[3]), report=values[1])
        if operation == Operation.FINISHING:
            return Result(report=values[1], export=path(values[2]),
                          gallery=tuple((path(image), label) for image, label in values[0]))
        destination = path(values[1])
        if destination.suffix == ".glb":
            return Result(preview=destination, export=destination)
        preview = destination.with_suffix(".glb")
        if destination.name == "textured_mesh.obj":
            destination = self._pack_obj(destination)
        return Result(preview=path(preview) if preview.is_file() else None, export=destination)

    def _pack_obj(self, obj: Path) -> Path:
        # The backend creates a separate directory for each export. Download
        # the OBJ with its companion MTL and image files so material links work
        # after the bundle is unpacked.
        companion_types = {".mtl", ".png", ".jpg", ".jpeg", ".webp"}
        companions = sorted(path for path in obj.parent.iterdir()
                            if path.is_file() and path.suffix.lower() in companion_types)
        if not any(path.suffix.lower() == ".mtl" for path in companions):
            raise ValueError("The textured OBJ is missing its material file.")
        destination = obj.with_suffix(".zip")
        with TemporaryDirectory(dir=obj.parent, prefix=".obj-bundle-") as temporary:
            staged = Path(temporary) / destination.name
            with ZipFile(staged, "w") as archive:
                for path in (obj, *companions):
                    source = self.storage.owned_file(path)
                    compression = ZIP_DEFLATED if source.suffix.lower() in {".obj", ".mtl"} else ZIP_STORED
                    archive.write(source, arcname=source.name, compress_type=compression)
            staged.replace(destination)
        return self.storage.owned_file(destination)

    def _discard(self, folder: Path) -> None:
        record = folder / "outputs.json"
        if not record.exists():
            return
        paths = read_record(record, 128 * 1024)
        if not isinstance(paths, list):
            raise ValueError("Invalid backend ownership manifest.")
        for item in paths:
            path = Path(item)
            if not path.is_absolute() or not path.is_relative_to(self.storage.root) or path == self.storage.root:
                raise ValueError("The backend reported a job output outside the save root.")
            if path.is_dir() and path.resolve() == path:
                shutil.rmtree(path)

    def recover(self, *, startup: bool = True) -> str | None:
        """Clean the tracked outputs of a previous app instance only under the shared lease."""
        if startup:
            self._abandoned = tuple(path for path in self.queue_root.iterdir() if path.is_dir() and not path.is_symlink())
        if not self._abandoned:
            return None
        try:
            with reservation("Bark & Bake frontend recovery"):
                for path in self._abandoned:
                    if path.is_dir():
                        self._discard(path)
                        shutil.rmtree(path)
                self._abandoned = ()
        except (OSError, ValueError, ResourceLimit) as error:
            return f"Previous request recovery pending: {error}"
        return None

    def _command(self, operation: Operation, request: Path) -> tuple[list[str], dict[str, str]]:
        config = self.config
        command = [
            sys.executable, "-u", "-m", "scripts.watchdog", "--wait", "--reason", f"Bark & Bake · {operation.value}",
            "--frontend-scope", os.environ["BARK_WORKER_SCOPE"], "--lifecycle", str(request.parent / "lifecycle.json"),
            "--", "nice", "-n", "5", "/usr/bin/env", "-C", str(config.entrypoint.parent),
            str(config.python), "-u", str(config.entrypoint), "--cache-path", str(self.storage.root),
            *config.flags, "--worker-request", str(request),
        ]
        env = dict(os.environ)
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
        env["OPENBLAS_NUM_THREADS"] = os.environ.get("HUNYUAN_BLAS_THREADS", "1")
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
            env[variable] = os.environ.get("HUNYUAN_CPU_THREADS", "4")
        env["HUNYUAN_BARK_ASSET_DIR"] = str(config.assets)
        if config.real_esrgan:
            env["HUNYUAN_REALESRGAN_WEIGHTS"] = str(config.real_esrgan)
        if config.model_cache and "HF_MODULES_CACHE" not in env:
            env["HF_MODULES_CACHE"] = str(config.model_cache)
        return command, env

    @staticmethod
    def _tail(path: Path, limit: int = 3000) -> str:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read(limit).decode(errors="replace").strip()

    def run(self, request: Request, cancelled: Event, progress: Progress) -> Result:
        self.capabilities.require(request)
        operation = request.operation
        self._check_installation(operation)
        if warning := self.recover(startup=False):
            raise BackendError(warning)
        values = self._values(request)
        folder = self.queue_root / uuid4().hex
        folder.mkdir(mode=0o700)
        launched = False
        settled = True
        try:
            request_path = self._prepare(operation, values, folder)
            if cancelled.is_set():
                raise Cancelled("Cancelled before launching a worker.")
            command, env = self._command(operation, request_path)
            log_path = folder / "worker.log"
            with log_path.open("wb") as log:
                child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
            launched = True
            settled = False
            lifecycle, updates = folder / "lifecycle.json", folder / "progress.json"
            previous = None
            signalled_at = None
            try:
                while child.poll() is None:
                    if cancelled.is_set() and lifecycle.exists() and signalled_at is None:
                        child.send_signal(signal.SIGTERM)
                        signalled_at = monotonic()
                    if signalled_at is not None and monotonic() - signalled_at > 30:
                        raise BackendError("The worker supervisor did not settle after cancellation.", settled=False)
                    raw = read_record(updates, 8 * 1024) if updates.exists() else {
                        "fraction": 0, "description": f"Waiting for worker admission · {status()}",
                    }
                    update = (min(1., max(0., float(raw["fraction"]))), str(raw["description"])[:850])
                    if update != previous:
                        progress(*update)
                        previous = update
                    try:
                        child.wait(timeout=.3)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        # Its systemd scope remains bound to the frontend;
                        # leave the ledger for verified recovery.
                        child.kill()
                        child.wait()
                if lifecycle.exists():
                    state = read_record(lifecycle, 1024)
                    settled = state.get("version") == 1 and state.get("settled") is True
                else:
                    # No launch is legal before a lifecycle receipt. A
                    # supervisor killed before writing it can't have a worker.
                    settled = True
            if not settled:
                raise BackendError("Backend resource reclamation was not verified.", settled=False)
            if cancelled.is_set():
                raise Cancelled("Cancelled. The worker has released its resources.")
            response_file = folder / "response.json"
            response = read_record(response_file, 2 * 1024**2) if response_file.exists() else {}
            if child.returncode or "error" in response:
                raise BackendError(response.get("error") or self._tail(log_path) or f"Worker exit {child.returncode}.")
            if not isinstance(response.get("result"), list):
                raise BackendError("The backend did not return a valid result.")
            result = self._decode(operation, response["result"])
            if operation == Operation.SHAPE:
                self.storage.name_geometry(result, request.name)
            return result
        except BackendError:
            raise
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise BackendError(f"Backend request failed: {error}", settled=settled) from error
        finally:
            if not launched or settled:
                try:
                    self._discard(folder)
                    shutil.rmtree(folder)
                except (OSError, ValueError) as error:
                    raise BackendError(f"Backend output cleanup could not be verified: {error}", settled=False) from error
