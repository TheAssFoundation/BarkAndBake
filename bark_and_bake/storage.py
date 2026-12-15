# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Read existing backend assets without taking ownership of previous saves."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from bark_and_bake.models import Result
from hy3dpaint.residency import write_json


@dataclass(frozen=True)
class SavedAsset:
    id: str
    name: str
    directory: Path
    raw: Path | None
    textured: Path | None


class AssetStorage:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def owned_file(self, value: str | Path | None, *, optional: bool = False) -> Path | None:
        if value is None and optional:
            return None
        if not isinstance(value, (str, Path)):
            raise ValueError("The backend did not provide a file.")
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
        target = path.resolve(strict=True)
        if not target.is_relative_to(self.root) or not target.is_file() or target != path:
            raise ValueError("The backend returned a file outside the saved asset store.")
        if any(part.startswith(".") for part in target.relative_to(self.root).parts):
            raise ValueError("The backend returned an unpublished asset.")
        if any((parent / ".generation-incomplete").exists()
               for parent in target.parents if parent.is_relative_to(self.root)):
            raise ValueError("The backend returned an unfinished asset.")
        return target

    def lookup(self, asset_id: str | None) -> SavedAsset:
        if not isinstance(asset_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,120}", asset_id):
            raise ValueError("Choose a saved asset.")
        directory = self.root / asset_id
        if not directory.is_dir() or directory.is_symlink() or (directory / ".generation-incomplete").exists():
            raise ValueError("The saved asset is unavailable.")
        raw, textured = (self.owned_file(path) if path.is_file() else None for path in
                         (directory / "white_mesh.glb", directory / "textured_mesh.glb"))
        if textured is None and (directory / "textured_mesh.obj").is_file():
            # A user can rename the exported GLB and keep the rest of the bake.
            candidates = [path for path in directory.iterdir()
                          if path.suffix.lower() == ".glb" and not path.name.startswith(".")
                          and path.name not in {"white_mesh.glb", "white_mesh_original.glb"}
                          and path.is_file() and not path.is_symlink()]
            if len(candidates) == 1:
                textured = self.owned_file(candidates[0])
        if raw is None and textured is None:
            raise ValueError("The saved directory has no published mesh.")
        title = self.report(directory).get("asset_name")
        return SavedAsset(asset_id, title if isinstance(title, str) and title else asset_id, directory, raw, textured)

    @staticmethod
    def report(directory: Path) -> dict:
        def read(path):
            try:
                if path.is_symlink() or path.stat().st_size > 2 * 1024**2:
                    return {}
                data = json.loads(path.read_text())
                return data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return {}

        data = read(directory / "generation_report.json")
        if provenance := read(directory / "reference_provenance.json"):
            data["reference_provenance"] = provenance
        return data

    def verify_textured_input(self, asset: SavedAsset, *, needs_reference: bool = False) -> None:
        if asset.textured is None:
            raise ValueError("Choose a saved textured asset.")
        if asset.textured.name != "textured_mesh.glb":
            raise ValueError("This worker operation requires the original filename textured_mesh.glb.")
        try:
            self.owned_file(asset.directory / "textured_mesh.obj")
            if needs_reference:
                self.owned_file(asset.directory / "reference.png")
        except (OSError, ValueError) as error:
            details = "OBJ and reference PNG" if needs_reference else "source OBJ"
            raise ValueError(f"The saved textured asset is missing its {details}.") from error

    def choices(self, *, textured_only: bool = False, needs_reference: bool = False) -> list[tuple[str, str]]:
        assets = []
        for directory in self.root.iterdir():
            try:
                asset = self.lookup(directory.name)
                if textured_only or needs_reference:
                    self.verify_textured_input(asset, needs_reference=needs_reference)
                label = f"{asset.name} · {asset.id[:8]}" if asset.name != asset.id else asset.id
                assets.append((directory.stat().st_mtime_ns, label, asset.id))
            except (OSError, ValueError):
                continue
        return [(label, asset_id) for _, label, asset_id in sorted(assets, reverse=True)]

    def ray_evidence(self, directory: Path) -> tuple[Path, ...]:
        names = ("ray_refinement.json", "ray_comparison.png", "ray_before_after.png",
                 "ray_comparison.npz", "ray_comparison_after.npz", "white_mesh_original.glb")
        files = []
        for name in names:
            try:
                files.append(self.owned_file(directory / name))
            except (OSError, ValueError):
                continue  # Optional evidence cannot prevent opening the mesh.
        return tuple(files)

    def open(self, asset_id: str) -> Result:
        asset = self.lookup(asset_id)
        report = self.report(asset.directory)
        candidate = asset.directory / "reconstructed/textured_mesh.glb"
        package = asset.directory / "reconstructed/unreal_materials.zip"
        simplified = asset.directory / "geometry_preview.glb"
        return Result(
            raw=asset.raw, preview=self.owned_file(candidate) if candidate.is_file() else asset.textured or asset.raw,
            original=asset.textured, package=self.owned_file(package) if package.is_file() else None, report=report,
            rays=self.ray_evidence(asset.directory),
            geometry_preview=self.owned_file(simplified) if simplified.is_file() else None,
        )

    def direct3d_shapes(self) -> list[tuple[str, str]]:
        """Saved Direct3D-V3 geometry that can be painted again without regenerating it, newest first."""
        shapes = []
        for directory in self.root.iterdir():
            try:
                asset = self.lookup(directory.name)
                resolution = int(self.report(directory)["direct3d"]["geometry"]["requested"]["resolution"])
                if asset.raw is None:
                    continue
                self.owned_file(directory / "reference.png")
                painted = " · painted" if asset.textured else ""
                shapes.append((directory.stat().st_mtime_ns,
                               f"{asset.name} · {resolution}³{painted} · {asset.id[:8]}", asset.id))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return [(label, asset_id) for _, label, asset_id in sorted(shapes, reverse=True)]

    def name_geometry(self, result: Result, name: str) -> None:
        raw = self.owned_file(result.raw)
        receipt = raw.parent / "generation_report.json"
        if raw.parent.parent != self.root or receipt.exists():
            # Legacy textured reports and pre-existing results own their metadata.
            return
        write_json(receipt, {**result.report, "asset_name": name.strip() or "Geometry asset",
                             "seed": result.seed})
