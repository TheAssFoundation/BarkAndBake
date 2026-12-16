# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Bark & Bake adapter for a separately installed ROCm trellis.cpp CLI."""

from dataclasses import dataclass, replace
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

from PIL import Image

from bark_and_bake.direct3d import (
    DIRECT3D_BACKEND, check_models, gpu_working_mib, host_working_mib,
)
from bark_and_bake.guarded_job import GuardedJobs, read_record, supervised
from bark_and_bake.models import (
    BackendError, Capabilities, Direct3DSettings, GenerationRequest, Operation, Result, integer,
)
from bark_and_bake.reference import check_image
from hy3dpaint.residency import write_json


@dataclass(frozen=True)
class NativeProfile:
    name: str
    family: str
    resolution: int
    atlas: int
    shape_vram_mib: int
    texture_vram_mib: int
    required: tuple[str, ...]
    paint: str


TRELLIS_BACKEND = "native:trellis2"
PROFILES = {
    "native:pixal3d": NativeProfile(
        "Pixal3D · ROCm (experimental)", "pixal3d", 1024, 4096, 8192, 9216,
        ("pixal3d_naf.gguf", "pixal3d_ss_flow.gguf", "pixal3d_shape_flow_512.gguf",
         "pixal3d_shape_flow_1024.gguf"), "pixal3d_tex_flow_1024.gguf"),
    TRELLIS_BACKEND: NativeProfile(
        "TRELLIS.2 · ROCm (experimental)", "trellis", 1024, 4096, 8192, 9216,
        ("ss_flow.gguf", "shape_flow_512.gguf", "shape_flow_1024.gguf"), "tex_flow_1024.gguf"),
}
SHARED = ("dinov3.gguf", "ss_dec.gguf", "shape_dec.gguf")
FIXED_NATIVE_STEPS = 12
TRELLIS_MIN_STEPS = 12
TRELLIS_MAX_STEPS = 64
TRELLIS_DEFAULT_STEPS = 20
MAX_TOKENS = 12288
DETAIL_FACES = 450_000
DETAIL_FLAGS = ("--surface-recovery", "--faces", "--normal-map")


def is_gguf(path: Path) -> bool:
    try:
        with path.open("rb") as weights:
            return weights.read(4) == b"GGUF"
    except OSError:
        return False


def publish_native_asset(storage, folder, report, *, textured):
    staging = storage.root / f".native-{folder.name}"
    destination = storage.root / folder.name
    write_json(folder / "outputs.json", [str(staging)])
    staging.mkdir(mode=0o700)
    geometry = report.get("geometry_finish", {})
    closed = geometry.get("status") == "closed"
    if textured:
        shutil.copyfile(folder / "asset.glb", staging / "textured_mesh.glb")
    if closed or not textured:
        source = "closed.glb" if closed else "asset.glb"
        shutil.copyfile(folder / source, staging / "white_mesh.glb")
    if closed and not textured:
        report = {**report, "native_mesh_topology": report["mesh_topology"],
                  "native_number_of_faces": report["number_of_faces"]}
        for key in ("mesh_topology", "number_of_faces", "number_of_vertices", "glb_size_bytes", "previewable"):
            if key in geometry:
                report[key] = geometry[key]
    shutil.copyfile(folder / "reference.png", staging / "reference.png")
    write_json(staging / "generation_report.json", report)
    staging.rename(destination)
    raw = storage.owned_file(destination / "white_mesh.glb") if closed or not textured else None
    original = storage.owned_file(destination / "textured_mesh.glb") if textured else None
    return Result(raw=raw, preview=original or raw, original=original, report=report, seed=report["seed"])


class NativeWorker:
    name = "trellis.cpp · ROCm"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))

    def __init__(self, executable: Path, models: Path, jobs: GuardedJobs, *, detail_executable: Path | None = None):
        self.executable = executable
        self.detail_executable = detail_executable or executable
        self.models = models
        self.jobs = jobs
        self.detail_available = self._supports_detail()

    def _supports_detail(self):
        try:
            result = subprocess.run([str(self.detail_executable), "--help"], capture_output=True, check=True, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return False
        usage = result.stdout + result.stderr
        return all(flag.encode() in usage for flag in DETAIL_FLAGS)

    def _check_installation(self, profile, textured, *, detail=False):
        executable = self.detail_executable if detail else self.executable
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise BackendError("The separately installed ROCm trellis-cli executable is missing.")
        required = SHARED + profile.required + ((profile.paint, "tex_dec.gguf") if textured else ())
        for name in required:
            if not is_gguf(self.models / name):
                raise BackendError(f"Missing or invalid {name}. See the native model library setup.")

    def _command(self, profile, seed, folder, textured, background, *, steps=FIXED_NATIVE_STEPS, detail=False):
        executable = self.detail_executable if detail else self.executable
        args = [str(executable), str(folder / "reference.png"), str(folder / "asset.glb"),
                "--models", str(self.models), "--model", profile.family, "--backend", "ROCm",
                "--gpu", "0", "--require-gpu", "--sched", "off", "--threads", "4",
                "--seed", str(seed), "--steps", str(steps), "--res", str(profile.resolution),
                "--max-tokens", str(MAX_TOKENS),
                "--bg-removal", "birefnet" if background == "birefnet" else "threshold"]
        if textured:
            args += ["--tex-res", str(profile.resolution), "--atlas", str(profile.atlas), "--webp", "off"]
        else:
            args.append("--no-texture")
        if detail:
            args += ["--surface-recovery", "--faces", str(DETAIL_FACES), "--normal-map", "on"]
        return args

    def run(self, request: GenerationRequest, cancelled, progress):
        profile = PROFILES.get(request.backend)
        if profile is None or request.local_model:
            raise BackendError("Select a configured native model.")
        self.capabilities.require(request)
        request.validate()
        if request.image is None:
            raise BackendError("Upload a reference image for this native model.")
        textured = request.operation == Operation.TEXTURED
        detail = request.native_detail
        if type(detail) is not bool:
            raise ValueError("TRELLIS.2 Surface Detail must be on or off.")
        if detail and (request.backend != TRELLIS_BACKEND or not textured or not self.detail_available):
            raise BackendError("Surface Detail requires Generate textured with the patched TRELLIS.2 CLI.")
        steps = FIXED_NATIVE_STEPS
        if request.backend == TRELLIS_BACKEND and textured:
            selected = TRELLIS_DEFAULT_STEPS if request.native_steps is None else request.native_steps
            integer(selected, TRELLIS_MIN_STEPS, TRELLIS_MAX_STEPS, "TRELLIS.2 sampling steps")
            steps = int(selected)
        check_image(request.image)
        image = request.image.convert("RGBA")
        low, high = image.getchannel("A").getextrema()
        if high == 0:
            image = image.convert("RGB")  # Let the engine retry from the underlying colors.
        if low < 250 and high > 0:  # The pinned CLI checks for alpha below 250.
            background = "input-alpha"
        else:
            background = "birefnet" if is_gguf(self.models / "birefnet.gguf") else "threshold"
        self._check_installation(profile, textured, detail=detail)
        seed = secrets.randbelow(10_000_001) if request.shape.randomize else int(request.shape.seed)

        def prepare(folder):
            image.save(folder / "reference.png", format="PNG")
            record = folder / "native.json"
            write_json(record, {
                "command": self._command(profile, seed, folder, textured, background, steps=steps, detail=detail),
                "gpu_working_mib": profile.texture_vram_mib if textured else profile.shape_vram_mib,
                "host_working_mib": (14 if detail else 12) * 1024,
                "atlas": profile.atlas if textured else None,
                "close_geometry": profile.family == "trellis",
                "surface_detail": detail,
            })
            runner = [sys.executable, "-u", "-m", "bark_and_bake.native_runner", str(record)]
            return supervised(f"Bark & Bake · {profile.name}", folder, runner), dict(os.environ)

        def finish(folder, result):
            params = {"geometry_resolution": profile.resolution, "steps": steps, "max_tokens": MAX_TOKENS,
                      "texture_field_resolution": profile.resolution if textured else None,
                      "atlas_size": profile.atlas if textured else None, "background_removal": background}
            if detail:
                params.update(surface_detail=True, face_target=DETAIL_FACES)
            report = {
                "asset_name": request.name.strip() or profile.name,
                "seed": seed,
                "model": profile.name,
                "params": params,
                **result[0],
            }
            return publish_native_asset(self.jobs.storage, folder, report, textured=textured)

        return self.jobs.run(cancelled, progress, prepare, finish, retain_on_failure=True)


@dataclass(frozen=True)
class Direct3DProfile:
    name: str = "Direct3D-V3 1.1 + TRELLIS.2 PBR · ROCm (experimental)"
    detail: str = ("Experimental · Direct3D-V3 1.1 geometry at 512, 1024 or 1536, textured with TRELLIS.2 PBR. "
                   "Everything runs on this computer. The dense mesh is kept under Geometry, and a finished shape "
                   "can be painted again without regenerating it.")


DIRECT3D_FLAGS = (b"direct3d", b"--texture-mesh", b"--d3d-max-tokens")
DIRECT3D_CARRIED = (("geometry_preview.glb", "geometry_preview.glb"), ("reference.png", "reference.png"),
                    ("geometry.png", "geometry_reference.png"), ("native-geometry.log", "direct3d_geometry.log"),
                    ("native-paint.log", "direct3d_paint.log"),
                    ("reference_provenance.json", "reference_provenance.json"))
MESH_KEYS = ("number_of_faces", "number_of_vertices", "glb_size_bytes", "previewable", "mesh_topology")


def publish_direct3d_asset(storage, folder, report, *, textured, ledger=True):
    """Publish the dense shape, its preview, the logs and, when painted, the textured GLB as one saved asset."""
    staging = storage.root / f".native-{folder.name}"
    destination = storage.root / folder.name
    if ledger:
        write_json(folder / "outputs.json", [str(staging)])
    staging.mkdir(mode=0o700)
    try:
        shutil.copyfile(folder / "shape.glb", staging / "white_mesh.glb")
        if textured:
            shutil.copyfile(folder / "asset.glb", staging / "textured_mesh.glb")
        for source, name in DIRECT3D_CARRIED:
            if (folder / source).is_file():
                shutil.copyfile(folder / source, staging / name)
        write_json(staging / "generation_report.json", report)
        staging.rename(destination)
    except BaseException:
        if not ledger:  # A job folder's ledger owns the cleanup otherwise.
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return replace(storage.open(destination.name), report=report, seed=report["seed"])


class Direct3DWorker:
    """Direct3D-V3 geometry, then TRELLIS.2 paint, as two saved stages of a separately built trellis-cli."""

    name = "trellis.cpp v0.9.1 · Direct3D-V3 · ROCm"
    capabilities = Capabilities(frozenset({Operation.SHAPE, Operation.TEXTURED}))
    profile = Direct3DProfile()

    def __init__(self, executable: Path, models: Path, jobs: GuardedJobs):
        self.executable = executable
        self.models = models
        self.jobs = jobs
        self.available = self._supports_direct3d()

    def _supports_direct3d(self):
        try:
            # A ROCm build can take a few seconds to load its libraries the first time after boot.
            result = subprocess.run([str(self.executable), "--help"], capture_output=True, check=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False
        usage = result.stdout + result.stderr
        return all(flag in usage for flag in DIRECT3D_FLAGS)

    def _shared(self, seed, settings, background):
        return ["--models", str(self.models), "--backend", "ROCm", "--gpu", "0", "--require-gpu", "--sched", "off",
                "--threads", "4", "--seed", str(seed), "--steps", str(settings.trellis_steps),
                "--bg-removal", "birefnet" if background == "birefnet" else "threshold"]

    def _geometry_command(self, folder, seed, settings, background, geometry_reference):
        args = [str(self.executable), str(folder / "reference.png"), str(folder / "shape.glb"), "--model", "direct3d",
                "--res", str(settings.resolution), "--no-texture", "--d3d-steps", str(settings.steps),
                "--d3d-cfg", repr(float(settings.guidance)), "--d3d-max-tokens", str(settings.patch_budget),
                *self._shared(seed, settings, background)]
        if geometry_reference:
            args += ["--geom-image", str(folder / "geometry.png")]
        return args

    def _paint_command(self, folder, seed, settings, background):
        # Explicit field, atlas and face values: the runtime's "auto" choices can lower them without saying so.
        return [str(self.executable), str(folder / "reference.png"), str(folder / "asset.glb"),
                "--texture-mesh", str(folder / "shape.glb"), "--res", str(settings.resolution),
                "--tex-res", str(settings.texture_resolution), "--atlas", str(settings.atlas), "--webp", "off",
                "--faces", str(settings.faces), "--normal-map", "on" if settings.normal_map else "off",
                *self._shared(seed, settings, background)]

    def _matte(self, image):
        check_image(image)
        image = image.convert("RGBA")
        low, high = image.getchannel("A").getextrema()
        if high == 0:
            image = image.convert("RGB")  # Let the engine retry from the underlying colors.
        if low < 250 and high > 0:  # The runtime keeps alpha below 250 as the matte.
            return image, "input-alpha"
        return image, "birefnet" if is_gguf(self.models / "birefnet.gguf") else "threshold"

    @staticmethod
    def _aligned(geometry, reference):
        """Give an opaque geometry reference the accepted reference's frame and matte, so both crop alike."""
        check_image(geometry)
        if abs(geometry.width * reference.height - geometry.height * reference.width) > .01 * geometry.width * reference.height:
            raise ValueError("The geometry reference must have the same framing as the reference image.")
        geometry = geometry.convert("RGBA")
        if geometry.size != reference.size:
            geometry = geometry.resize(reference.size, Image.Resampling.LANCZOS)
        if reference.mode == "RGBA" and geometry.getchannel("A").getextrema()[0] >= 250:
            geometry.putalpha(reference.getchannel("A"))
        return geometry

    def _saved_shape(self, asset_id):
        storage = self.jobs.storage
        try:
            asset = storage.lookup(asset_id)
            report = storage.report(asset.directory)
            resolution = int(report["direct3d"]["geometry"]["requested"]["resolution"])
            if asset.raw is None or resolution not in (512, 1024, 1536):
                raise ValueError("no dense shape")
            with Image.open(storage.owned_file(asset.directory / "reference.png")) as reference:
                reference.load()
                image = reference.copy()
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise BackendError("That saved Direct3D-V3 shape is no longer available. Refresh the list and choose "
                               "another, or generate new geometry.") from error
        return asset, report, image, resolution

    def _rescue_shape(self, folder, name, seed, params, layout, reason):
        """After paint failed or was cancelled, publish the finished geometry so it need not be generated again."""
        kept = self.jobs.recovery_root / folder.name
        try:
            checkpoint = read_record(kept / "stage-geometry.json", 2 * 1024**2)
            if checkpoint.get("stage") != "geometry" or not (kept / "shape.glb").is_file():
                return None
            report = {
                "asset_name": name, "seed": seed, "model": self.profile.name,
                "params": {**params, "texture_field_resolution": None, "atlas_size": None, "face_target": None,
                           "normal_map": None},
                "model_layout": layout, **checkpoint["mesh"],
                "direct3d": {"geometry": checkpoint["details"], "paint": None, "runtime": checkpoint["runtime"],
                             "commands": {"geometry": checkpoint["command"]}, "paint_interrupted": reason[:600]},
            }
            publish_direct3d_asset(self.jobs.storage, kept, report, textured=False, ledger=False)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return name

    def run(self, request: GenerationRequest, cancelled, progress):
        if request.backend != DIRECT3D_BACKEND or request.local_model:
            raise BackendError("Select the Direct3D-V3 backend.")
        self.capabilities.require(request)
        request.validate()
        settings = request.direct3d or Direct3DSettings()
        settings.validate()
        textured = request.operation == Operation.TEXTURED
        reuse = settings.reuse_shape
        if reuse and not textured:
            raise BackendError("Choose Generate textured to paint a saved Direct3D-V3 shape.")
        if not request.shape.randomize and int(request.shape.seed) == 0:
            raise ValueError("The Direct3D-V3 runtime treats seed 0 as random. Choose a seed from 1, or turn on "
                             "Randomize seed.")
        saved = saved_report = None
        image = request.image
        if reuse:
            saved, saved_report, image, resolution = self._saved_shape(reuse)
            settings = replace(settings, resolution=resolution, geometry_image=None)
        if image is None:
            raise BackendError("Add a reference image for Direct3D-V3.")
        image, background = self._matte(image)
        geometry_reference = None
        if settings.geometry_image is not None:
            geometry_reference = self._aligned(settings.geometry_image, image)
        if not self.available:
            raise BackendError("The Direct3D-V3 runtime is missing or too old. Build trellis.cpp v0.9.1 with "
                               "scripts/build_direct3d_cli.sh and restart Bark & Bake.")
        layout = check_models(self.models, settings.resolution, textured, settings.texture_resolution,
                              geometry=not reuse)
        seed = 1 + secrets.randbelow(10_000_000) if request.shape.randomize else int(request.shape.seed)
        name = request.name.strip() or self.profile.name
        params = {
            "geometry_resolution": settings.resolution, "patch_budget": settings.patch_budget,
            "direct3d_steps": settings.steps, "direct3d_guidance": float(settings.guidance),
            "trellis_steps": settings.trellis_steps,
            "texture_field_resolution": settings.texture_resolution if textured else None,
            "atlas_size": settings.atlas if textured else None, "face_target": settings.faces if textured else None,
            "normal_map": settings.normal_map if textured else None, "background_removal": background,
            "geometry_reference": geometry_reference is not None,
        }
        if reuse:
            earlier = saved_report.get("params", {})
            params.update({key: earlier.get(key, params[key]) for key in
                           ("patch_budget", "direct3d_steps", "direct3d_guidance", "geometry_reference")})
        state = {}

        def prepare(folder):
            state["folder"] = folder
            image.save(folder / "reference.png", format="PNG")
            stages = []
            if reuse:
                shutil.copyfile(saved.raw, folder / "shape.glb")
                for target, source in DIRECT3D_CARRIED:
                    if source != "reference.png" and (saved.directory / source).is_file():
                        shutil.copyfile(saved.directory / source, folder / target)
            else:
                if geometry_reference is not None:
                    geometry_reference.save(folder / "geometry.png", format="PNG")
                stages.append({
                    "name": "geometry", "output": "shape.glb", "atlas": None,
                    "command": self._geometry_command(folder, seed, settings, background, geometry_reference),
                    "gpu_working_mib": gpu_working_mib("geometry", settings),
                    "requested": {"resolution": settings.resolution, "patch_budget": settings.patch_budget,
                                  "steps": settings.steps, "seed": seed, "trellis_steps": settings.trellis_steps},
                })
            if textured:
                stages.append({
                    "name": "paint", "output": "asset.glb", "atlas": settings.atlas,
                    "command": self._paint_command(folder, seed, settings, background),
                    "gpu_working_mib": gpu_working_mib("paint", settings),
                    "requested": {"texture_resolution": settings.texture_resolution, "atlas": settings.atlas,
                                  "faces": settings.faces, "normal_map": settings.normal_map, "seed": seed,
                                  "trellis_steps": settings.trellis_steps},
                })
            record = folder / "native.json"
            write_json(record, {"host_working_mib": host_working_mib(settings, textured), "stages": stages,
                                "preview": not reuse})
            runner = [sys.executable, "-u", "-m", "bark_and_bake.native_runner", str(record)]
            return supervised(f"Bark & Bake · {self.profile.name}", folder, runner), dict(os.environ)

        def finish(folder, result):
            measured = result[0]
            if reuse:
                details = measured["direct3d"]
                earlier = saved_report["direct3d"]
                details.update(geometry=earlier["geometry"], reused_shape=reuse,
                               commands={**earlier.get("commands", {}), **details["commands"]})
                measured["dense_geometry"] = saved_report.get("dense_geometry") or {
                    key: saved_report[key] for key in MESH_KEYS if key in saved_report}
            report = {"asset_name": name, "seed": seed, "model": self.profile.name, "params": params,
                      "model_layout": layout, **measured}
            return publish_direct3d_asset(self.jobs.storage, folder, report, textured=textured)

        try:
            return self.jobs.run(cancelled, progress, prepare, finish, retain_on_failure=True)
        except BackendError as error:
            rescued = None
            if textured and not reuse and error.settled and "folder" in state:
                rescued = self._rescue_shape(state["folder"], name, seed, params, layout, str(error))
            if rescued is None:
                raise
            raise type(error)(
                f"{error}\n\nThe finished geometry was saved as “{rescued}”. Choose it under Reuse a saved "
                "Direct3D-V3 shape to paint it without regenerating.", settled=error.settled) from error
