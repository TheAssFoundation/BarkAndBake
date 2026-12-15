# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Backend-neutral requests, capabilities and results."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Any

from PIL import Image


class Operation(StrEnum):
    SHAPE = "shape"
    TEXTURED = "textured"
    MATERIALS = "materials"
    FINISHING = "finishing"
    EXPORT = "export"


class BackendError(RuntimeError):
    def __init__(self, message: str, *, settled: bool = True):
        super().__init__(message)
        self.settled = settled


class Cancelled(BackendError):
    pass


@dataclass(frozen=True)
class Capabilities:
    operations: frozenset[Operation] = frozenset()
    contour: bool = False
    ray_comparison: bool = False
    barking: bool = False
    multi_view: bool = False
    text_reference: bool = False

    def require(self, request: "Request") -> None:
        if request.operation not in self.operations:
            raise BackendError(f"The connected backend does not support {request.operation.value}.")
        if isinstance(request, GenerationRequest):
            requirements = (
                (request.contour, self.contour, "experimental contour refinement"),
                (request.ray_comparison, self.ray_comparison, "experimental ray comparison"),
                (request.barking and request.operation == Operation.TEXTURED, self.barking, "fullscreen barking"),
                (any(request.views), self.multi_view, "multi-view input"),
                (bool(request.caption and not request.image), self.text_reference, "text reference generation"),
                (request.reconstruct and request.operation == Operation.TEXTURED,
                 Operation.MATERIALS in self.operations, "automatic material reconstruction"),
            )
            for requested, available, label in requirements:
                if requested and not available:
                    raise BackendError(f"The connected backend does not support {label}.")


def integer(value: int, low: int, high: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be an integer from {low} through {high}.")
    if not low <= value <= high or value != int(value):
        raise ValueError(f"{name} must be an integer from {low} through {high}.")


@dataclass(frozen=True)
class ShapeSettings:
    steps: int = 45
    guidance: float = 5.0
    seed: int = 1234
    octree: int = 256
    chunks: int = 8000
    randomize: bool = True
    remove_background: bool = True

    def validate(self) -> None:
        integer(self.steps, 1, 100, "Shape steps")
        integer(self.seed, 0, 10_000_000, "Seed")
        integer(self.octree, 16, 512, "Extraction resolution")
        integer(self.chunks, 1000, 5_000_000, "Decode chunk size")
        if not isinstance(self.guidance, (float, int)) or not isfinite(self.guidance):
            raise ValueError("Guidance must be finite.")


@dataclass(frozen=True)
class PaintSettings:
    face_limit: int = 160_000
    steps: int = 23

    def validate(self) -> None:
        integer(self.face_limit, 1000, 160_000, "Paint triangle limit")
        integer(self.steps, 1, 60, "Texture steps")


@dataclass(frozen=True)
class Direct3DSettings:
    """One Direct3D-V3 job. Geometry, PBR field and atlas sizes are separate on purpose."""

    resolution: int = 1024
    patch_budget: int = 60_000
    steps: int = 15
    guidance: float = 4.0
    trellis_steps: int = 20
    texture_resolution: int = 1024
    atlas: int = 4096
    faces: int = 300_000
    normal_map: bool = True
    reuse_shape: str | None = None
    geometry_image: Image.Image | None = None

    def validate(self) -> None:
        if self.resolution not in (512, 1024, 1536):
            raise ValueError("Choose a Direct3D-V3 geometry resolution of 512, 1024 or 1536.")
        integer(self.patch_budget, 5_000, 180_000, "Direct3D-V3 patch budget")
        integer(self.steps, 1, 100, "Direct3D-V3 steps")
        guidance = self.guidance
        if isinstance(guidance, bool) or not isinstance(guidance, (float, int)) or not 0 <= guidance <= 20:
            raise ValueError("Direct3D-V3 guidance must be from 0 through 20.")
        integer(self.trellis_steps, 12, 64, "TRELLIS.2 sampling steps")
        if self.texture_resolution not in (512, 1024):
            raise ValueError("Choose a PBR field resolution of 512 or 1024.")
        if self.atlas not in (2048, 4096):
            raise ValueError("Choose a 2048 or 4096 atlas.")
        integer(self.faces, 20_000, 2_000_000, "Textured triangle target")
        if type(self.normal_map) is not bool:
            raise ValueError("The normal map option must be on or off.")
        if self.reuse_shape is not None and not isinstance(self.reuse_shape, str):
            raise ValueError("Choose a saved Direct3D-V3 shape.")


@dataclass(frozen=True)
class GenerationRequest:
    operation: Operation
    image: Image.Image | None
    name: str = ""
    shape: ShapeSettings = field(default_factory=ShapeSettings)
    paint: PaintSettings = field(default_factory=PaintSettings)
    reconstruct: bool = False
    contour: bool = False
    contour_strength: float = .6
    contour_iterations: int = 24
    ray_comparison: bool = False
    barking: bool = True
    caption: str | None = None
    views: tuple[Image.Image | None, ...] = (None, None, None, None)
    local_model: str | None = None
    backend: str = ""
    native_steps: int | None = None
    native_detail: bool = False
    direct3d: Direct3DSettings | None = None

    def validate(self) -> None:
        if self.operation not in (Operation.SHAPE, Operation.TEXTURED):
            raise ValueError("Choose shape or textured generation.")
        reusing = self.direct3d is not None and bool(self.direct3d.reuse_shape)  # Painted from its saved reference.
        if len(self.views) != 4 or not (self.image or any(self.views) or (self.caption or "").strip() or reusing):
            raise ValueError("Supply a reference image or an enabled text prompt.")
        if self.image is not None and any(self.views):
            raise ValueError("Choose one image or the multi-view references.")
        if len(self.name) > 160 or (self.caption and len(self.caption) > 2000):
            raise ValueError("The asset name or prompt is too long.")
        self.shape.validate()
        if self.direct3d is not None:
            self.direct3d.validate()
        if self.operation == Operation.TEXTURED:
            self.paint.validate()
        if self.contour:
            integer(self.contour_iterations, 1, 48, "Contour iterations")
            if not 0 <= self.contour_strength <= 1:
                raise ValueError("Contour strength must be between 0 and 1.")


@dataclass(frozen=True)
class MaterialRequest:
    saved_id: str | None
    uploaded: Path | None
    image: Image.Image | None
    name: str = ""
    operation = Operation.MATERIALS


@dataclass(frozen=True)
class FinishingRequest:
    saved_id: str
    inspect: bool = True
    cleanup: bool = False
    operation = Operation.FINISHING


@dataclass(frozen=True)
class ExportRequest:
    raw: Path
    textured: Path | None
    file_type: str = "glb"
    simplify: bool = False
    include_texture: bool = False
    faces: int = 40_000
    operation = Operation.EXPORT

    def validate(self) -> None:
        if self.file_type not in {"glb", "obj", "ply", "stl"}:
            raise ValueError("Choose GLB, OBJ, PLY or STL.")
        if self.include_texture and self.file_type not in {"glb", "obj"}:
            raise ValueError("Choose GLB or OBJ when including textures. PLY and STL export geometry.")
        if self.include_texture and self.textured is None:
            raise ValueError("Choose a textured result before exporting textures.")
        if self.simplify:
            integer(self.faces, 100, 160_000, "Export triangle limit")


Request = GenerationRequest | MaterialRequest | FinishingRequest | ExportRequest


@dataclass(frozen=True)
class Result:
    raw: Path | None = None
    preview: Path | None = None
    original: Path | None = None
    package: Path | None = None
    report: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    export: Path | None = None
    gallery: tuple[tuple[Path, str], ...] = ()
    rays: tuple[Path, ...] = ()
    geometry_preview: Path | None = None
