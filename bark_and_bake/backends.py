# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Backend contract and out-of-process adapter for a separately installed engine."""

from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from typing import Callable, Protocol
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

from bark_and_bake.guarded_job import GuardedJobs, supervised
from bark_and_bake.model_library import ModelLibrary, stage_legacy_config
from bark_and_bake.models import (
    BackendError, Capabilities, ExportRequest, FinishingRequest, GenerationRequest,
    MaterialRequest, Operation, Request, Result,
)
from bark_and_bake.reference import UPLOAD_LIMIT, check_image
from bark_and_bake.storage import AssetStorage
from hy3dpaint.host_memory import (
    MIB, MIN_GPU_ALLOCATOR_BYTES, ResourceLimit, current_cgroup, gpu_allocator_budget, gpu_limits, host_sample,
    launch_limits, paint_face_ceiling,
)
from hy3dpaint.residency import write_json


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


class BackendRouter:
    """Keep Hunyuan post-processing while selecting a generator per request."""

    def __init__(self, primary: Backend, alternatives: dict[str, Backend]):
        self.primary = primary
        self.alternatives = alternatives
        self.name = primary.name
        self.capabilities = primary.capabilities

    def run(self, request: Request, cancelled: Event, progress: Progress) -> Result:
        if isinstance(request, GenerationRequest) and request.backend:
            backend = self.alternatives.get(request.backend)
            if backend is None:
                raise BackendError("That backend has not been configured.")
            return backend.run(request, cancelled, progress)
        return self.primary.run(request, cancelled, progress)

    def recover_worker(self):
        recover = getattr(self.primary, "recover_worker", None)
        return recover() if recover else "This backend cannot recheck cleanup."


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
    model_path: str = "tencent/Hunyuan3D-2.1"
    subfolder: str = "hunyuan3d-dit-v2-1"
    device: str = "cuda"


class HunyuanWorker:
    """Bridge the deployed JSON worker protocol; imports no code from it."""

    name = "Hunyuan 3D 2.1 · ROCm"

    def __init__(self, config: HunyuanConfig, storage: AssetStorage, queue_root: Path,
                 library: ModelLibrary | None = None):
        self.config = config
        self.storage = storage
        self.library = library
        self.jobs = GuardedJobs(storage, queue_root)
        self.queue_root = self.jobs.queue_root
        operations = {Operation.SHAPE, Operation.EXPORT, Operation.FINISHING, Operation.MATERIALS}
        if config.texturing:
            operations.add(Operation.TEXTURED)
        self.capabilities = Capabilities(frozenset(operations), contour=not config.multi_view,
                                         ray_comparison=not config.multi_view, barking=config.texturing,
                                         multi_view=config.multi_view, text_reference=config.text_reference)

    def recover_worker(self):
        return self.jobs.recover(startup=False)

    @cached_property
    def _vram_counter(self):
        counters = {path.resolve() for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")}
        visibility = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
        if (len(counters) == 1 and self.config.device in ("cuda", "cuda:0")
                and not any(key in os.environ for key in visibility)):
            return counters.pop()
        # Resolve the worker's HIP ordinal exactly for filtered or multi-GPU hosts.
        code = ("import sys, torch; from hy3dpaint.resources import rocm_pci_address; "
                "print(rocm_pci_address(torch.device(sys.argv[1]).index or 0))")
        try:
            result = subprocess.run([str(self.config.python), "-c", code, self.config.device],
                                    cwd=self.config.entrypoint.parent, capture_output=True, text=True,
                                    timeout=15, check=True)
            pci = result.stdout.strip().splitlines()[-1]
        except (OSError, subprocess.SubprocessError, IndexError):
            return None
        if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci):
            return Path("/sys/bus/pci/devices") / pci / "mem_info_vram_used"
        return None

    def paint_budget(self, octree, reconstruct):
        """Preview next-worker limits; the new guarded process rechecks admission."""
        try:
            _, ram, _ = launch_limits(host_sample())
            faces = paint_face_ceiling(ram, int(octree), reconstruct=reconstruct)
            counter = self._vram_counter
            if counter is None:
                gpu = "Live VRAM counter unavailable; the worker checks its selected GPU before inference."
            else:
                total = int(counter.with_name("mem_info_vram_total").read_text())
                free = max(0, total - int(counter.read_text()))
                reserve, manual_cap = gpu_limits()
                allocator = gpu_allocator_budget(free, reserve, manual_cap)
                gpu = (f"GPU `{counter.parent.name}`: {free // MIB:,}/{total // MIB:,} MiB free; "
                       f"{allocator // MIB:,} MiB after reserves.")
                if allocator < MIN_GPU_ALLOCATOR_BYTES:
                    return 0, f"{gpu} PBR requires at least {MIN_GPU_ALLOCATOR_BYTES // MIB:,} MiB after reserves."
        except (OSError, ResourceLimit, ValueError) as error:
            return 0, f"Could not admit paint with the current memory budget: {error}"
        if not faces:
            return 0, f"{gpu} Available system RAM cannot admit paint at this extraction resolution."
        return faces, f"{gpu} System RAM allows up to {faces:,} painted triangles at this extraction resolution."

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

        if operation == Operation.TEXTURED:
            original = path(values[5])
            raw = path(original.parent / "white_mesh.glb")
            return Result(raw, path(values[1]), original, path(values[6]), values[3], int(values[4]),
                          rays=self.storage.ray_evidence(raw.parent))
        if operation == Operation.SHAPE:
            raw = path(values[0])
            return Result(raw=raw, preview=raw, report=values[2], seed=int(values[3]),
                          rays=self.storage.ray_evidence(raw.parent))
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

    def _model_folder(self, request: Request) -> Path | None:
        if not isinstance(request, GenerationRequest) or not request.local_model:
            return None
        if self.library is None or self.config.multi_view:
            raise BackendError("Local shape checkpoints require a configured single-view Hunyuan model library.")
        try:
            return self.library.checkpoint(request.local_model)
        except (OSError, ValueError) as error:
            raise BackendError(f"Local checkpoint could not be selected: {error}") from error

    def _command(self, operation: Operation, request: Path,
                 folder: Path | None = None) -> tuple[list[str], dict[str, str]]:
        config = self.config
        model_path, subfolder = (str(folder.parent), folder.name) if folder else (config.model_path, config.subfolder)
        env = dict(os.environ)
        if folder and (staged := stage_legacy_config(folder, request.parent)):
            # Relative model path is resolved against this job's private model root.
            model_path = staged.parent.name
            env["HY3DGEN_MODELS"] = str(request.parent)
            frontend = str(Path(__file__).resolve().parents[1])
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), frontend)))
        if operation in (Operation.SHAPE, Operation.TEXTURED):
            # These notices are dispatched by the frontend once the result is ready.
            env["HUNYUAN_NOTIFY"] = "0"
        worker = [
            "/usr/bin/env", "-C", str(config.entrypoint.parent),
            str(config.python), "-u", str(config.entrypoint), "--cache-path", str(self.storage.root),
            "--model_path", model_path, "--subfolder", subfolder,
            *config.flags, "--worker-request", str(request),
        ]
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
        env["OPENBLAS_NUM_THREADS"] = os.environ.get("HUNYUAN_BLAS_THREADS", "1")
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
            env[variable] = os.environ.get("HUNYUAN_CPU_THREADS", "4")
        env["HUNYUAN_BARK_ASSET_DIR"] = str(config.assets)
        if config.real_esrgan:
            env["HUNYUAN_REALESRGAN_WEIGHTS"] = str(config.real_esrgan)
        if config.model_cache and "HF_MODULES_CACHE" not in env:
            env["HF_MODULES_CACHE"] = str(config.model_cache)
        return supervised(f"Bark & Bake · {operation.value}", request.parent, worker), env

    def run(self, request: Request, cancelled: Event, progress: Progress) -> Result:
        self.capabilities.require(request)
        operation = request.operation
        self._check_installation(operation)
        model = self._model_folder(request)
        values = self._values(request)

        def prepare(folder):
            return self._command(operation, self._prepare(operation, values, folder), model)

        def finish(_folder, result):
            result = self._decode(operation, result)
            if operation == Operation.SHAPE:
                self.storage.name_geometry(result, request.name)
            return result

        return self.jobs.run(cancelled, progress, prepare, finish,
                             retain_on_failure=operation in (Operation.SHAPE, Operation.TEXTURED, Operation.MATERIALS))
