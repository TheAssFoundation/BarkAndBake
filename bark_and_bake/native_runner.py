# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run a native CLI inside a verified worker scope; sample the desktop's VRAM."""

from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from time import monotonic

import numpy as np
from PIL import Image

from bark_and_bake.direct3d import RUNTIME_COMMIT, Direct3DLog, geometry_summary, glb_asset, verify
from bark_and_bake.guarded_job import read_record
from bark_and_bake.native_progress import NativeProgress
from hy3dpaint.host_memory import MIB, ResourceLimit, required_worker_scope
from hy3dpaint.residency import vram_users, write_json


RECOVERY_STATS = re.compile(r"  surface recovery: direct=(\d+) recovered=(\d+) weak=(\d+) unresolved=(\d+)")
NORMAL_STATS = re.compile(r"  normal bake: (\d+) texels \((\d+) no facing shell hit within radius -> flat, "
                          r"(\d+) hemisphere flips\) in [\d.]+s")
NATIVE_GLB_LIMIT = 1024 * MIB
PREVIEW_GLB_LIMIT = 192 * MIB
TOPOLOGY_ELEMENT_LIMIT = 2_000_000
DENSE_GLB_LIMIT = 4096 * MIB  # An unsimplified Direct3D-V3 surface; viewers get the simplified preview.
CLAY_PREVIEW_FACES = 600_000
CLAY_PREVIEW_GRIDS = (384, 320, 256, 208, 160, 128, 96, 64, 48, 32, 24, 16, 12, 8)
STAGE_LABELS = {"geometry": "Geometry", "paint": "Painting"}


def surface_detail_report(log_path, normal_map):
    result = {"status": "unreported", "normal_map": normal_map}
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            line = line.rstrip("\n")
            if match := RECOVERY_STATS.fullmatch(line):
                direct, recovered, weak, unresolved = map(int, match.groups())
                result.update(status="baked", texels={
                    "direct": direct, "recovered": recovered, "weak": weak, "unresolved_before_inpaint": unresolved,
                })
            elif line == "  surface recovery: fallback":
                # Counts may describe a rejected xatlas bake rather than the exported fallback.
                result = {"status": "fallback", "normal_map": normal_map}
            elif normal_map and (match := NORMAL_STATS.fullmatch(line)):
                sampled, missed, flipped = map(int, match.groups())
                result["normal_projection"] = {"sampled": sampled, "flat_fallback": missed,
                                               "hemisphere_flips": flipped}
    return result


def amd_counter():
    devices = {path.resolve() for path in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
               if path.with_name("vendor").read_text().strip() == "0x1002"}
    if len(devices) != 1:
        raise ResourceLimit("The experimental native adapter requires one visible AMD PCI VRAM counter.")
    return devices.pop()


def vram_admission_error(counter, total, free, working, reserve):
    required = working + reserve
    budget = (f"Needs {required // MIB:,} MiB free "
              f"({working // MIB:,} MiB worker + {reserve // MIB:,} MiB desktop reserve).")
    if total < required:
        return f"This preset exceeds GPU memory capacity ({total // MIB:,} MiB total). {budget}"
    apps = vram_users(counter.parent.name).most_common(4)
    shortfall = (required - free + MIB - 1) // MIB
    detail = (f"Not enough GPU memory (VRAM): {free // MIB:,} MiB free of {total // MIB:,} MiB. "
              f"{budget} Free at least {shortfall:,} MiB by closing unneeded apps or GPU previews, then retry.")
    if apps:
        largest = ", ".join(f"{app} (~{memory // MIB:,} MiB)" for app, memory in apps)
        detail += f" Largest visible GPU users: {largest}."
    return detail


def read_accessor(stream, data, bin_start, bin_size, index, kind, components):
    accessor = data["accessors"][index]
    view = data["bufferViews"][accessor["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4"} if kind == "SCALAR" else {5126: "<f4"}
    element = np.dtype(dtype[accessor["componentType"]])
    row = components * element.itemsize
    length = accessor["count"] * row
    view_offset = view.get("byteOffset", 0)
    offset = accessor.get("byteOffset", 0)
    if (accessor["type"] != kind or "sparse" in accessor or view.get("buffer", 0) != 0
            or view.get("byteStride", row) != row or length <= 0 or offset < 0 or view_offset < 0
            or offset + length > view["byteLength"] or view_offset + view["byteLength"] > bin_size):
        raise ValueError("The native GLB has an invalid geometry buffer.")
    return np.memmap(stream, dtype=element, mode="r", offset=bin_start + view_offset + offset,
                     shape=(accessor["count"] * components,))


def topology_report(vertices, faces):
    # Weld exact positions in the audit only, so UV charts and split normals
    # do not make a closed exported surface look open.
    _, vertices_by_position = np.unique(vertices, axis=0, return_inverse=True)
    faces = vertices_by_position.reshape(-1)[faces].astype(np.uint64)
    ordered_faces = np.sort(faces, axis=1)
    collapsed = np.any(ordered_faces[:, 1:] == ordered_faces[:, :-1], axis=1)
    unique_faces = np.unique(ordered_faces[~collapsed], axis=0)
    duplicates = len(faces) - int(collapsed.sum()) - len(unique_faces)
    faces = faces[~collapsed]
    boundary = nonmanifold = winding = 0
    if len(faces):
        start = faces.ravel()
        end = np.roll(faces, -1, axis=1).ravel()
        edges = (np.minimum(start, end) << 32) | np.maximum(start, end)
        order = np.argsort(edges)
        sorted_edges = edges[order]
        groups = np.r_[0, np.flatnonzero(sorted_edges[1:] != sorted_edges[:-1]) + 1]
        count = np.diff(groups, append=len(edges))
        forward = np.add.reduceat((start < end)[order], groups)
        boundary = int(np.count_nonzero(count == 1))
        nonmanifold = int(np.count_nonzero(count > 2))
        winding = int(np.count_nonzero((count == 2) & (forward != 1)))
    return {
        "edge_watertight": bool(len(faces) and not (boundary or nonmanifold or duplicates or collapsed.any())),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "winding_conflicts": winding,
        "collapsed_triangles": int(collapsed.sum()),
        "duplicate_triangles": duplicates,
    }


def mesh_report(path, atlas, limit=None):
    reports = {}
    limit = NATIVE_GLB_LIMIT if limit is None else limit
    with path.open("rb") as stream:
        actual_size = os.fstat(stream.fileno()).st_size
        if actual_size > limit:
            raise ValueError(f"The native GLB is {actual_size / MIB:,.0f} MiB; "
                             f"generated GLBs are limited to {limit // MIB:,} MiB.")
        magic, version, size = struct.unpack("<4sII", stream.read(12))
        length, kind = struct.unpack("<I4s", stream.read(8))
        if (magic != b"glTF" or version != 2 or size != actual_size or length + 28 > size
                or kind != b"JSON" or not 0 < length <= 16 * MIB):
            raise ValueError("The native GLB has an invalid header or JSON chunk.")
        data = json.loads(stream.read(length))
        bin_size, bin_kind = struct.unpack("<I4s", stream.read(8))
        bin_start = stream.tell()
        if bin_kind != b"BIN\x00" or not bin_size or bin_start + bin_size != size:
            raise ValueError("The native GLB needs an embedded binary buffer.")
        buffers = data["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0] or not 0 <= bin_size - buffers[0]["byteLength"] <= 3:
            raise ValueError("The native GLB must be self-contained.")
        primitives = [p for mesh in data["meshes"] for p in mesh["primitives"]]
        positions, triangles = [], []
        vertex_count = face_count = 0
        for primitive in primitives:
            if primitive.get("mode", 4) != 4:
                continue
            vertices = read_accessor(stream, data, bin_start, bin_size,
                                     primitive["attributes"]["POSITION"], "VEC3", 3).reshape(-1, 3)
            indices = read_accessor(stream, data, bin_start, bin_size, primitive["indices"], "SCALAR", 1)
            if indices.size % 3 or indices.max() >= len(vertices):
                raise ValueError("The native GLB has invalid triangle geometry.")
            for start in range(0, len(vertices), 262_144):
                if not np.isfinite(vertices[start:start + 262_144]).all():
                    raise ValueError("The native GLB has non-finite vertex positions.")
            positions.append(vertices)
            triangles.append((indices.reshape(-1, 3), vertex_count))
            vertex_count += len(vertices)
            face_count += indices.size // 3
        if not triangles:
            raise ValueError("The native GLB has no valid triangle mesh.")
        if atlas:
            primitive = primitives[0]
            material = data["materials"][primitive["material"]]
            pbr = material["pbrMetallicRoughness"]
            maps = [pbr[role] for role in ("baseColorTexture", "metallicRoughnessTexture")]
            normal = material.get("normalTexture")
            if normal is not None:
                tangents = read_accessor(stream, data, bin_start, bin_size,
                                         primitive["attributes"]["TANGENT"], "VEC4", 4).reshape(-1, 4)
                if len(tangents) != len(positions[0]) or not np.isfinite(tangents).all():
                    raise ValueError("The native normal map needs one finite tangent per vertex.")
                maps.append(normal)
                reports["normal_map_size"] = atlas
            for texture in maps:
                image = data["images"][data["textures"][texture["index"]]["source"]]
                view = data["bufferViews"][image["bufferView"]]
                offset, length = view.get("byteOffset", 0), view["byteLength"]
                if (image["mimeType"] != "image/png" or view.get("buffer", 0) != 0
                        or offset < 0 or not 24 <= length <= 128 * MIB or offset + length > bin_size):
                    raise ValueError("Native PBR maps must be embedded PNGs.")
                stream.seek(bin_start + offset)
                with Image.open(BytesIO(stream.read(length))) as map_image:
                    if map_image.format != "PNG" or map_image.size != (atlas, atlas):
                        raise ValueError("A native PBR map did not match the requested atlas size.")
                    map_image.verify()
    dense = max(vertex_count, face_count) > TOPOLOGY_ELEMENT_LIMIT
    if dense:
        topology = {"status": "skipped", "edge_watertight": None,
                    "reason": f"Exact topology analysis is limited to {TOPOLOGY_ELEMENT_LIMIT:,} vertices and triangles."}
    else:
        faces = np.concatenate([indices.astype(np.int64) + offset for indices, offset in triangles])
        topology = topology_report(np.concatenate(positions), faces)
    return {"number_of_faces": face_count, "number_of_vertices": vertex_count, "glb_size_bytes": size,
            "previewable": not dense and size <= PREVIEW_GLB_LIMIT, "mesh_topology": topology, **reports}


def checked_geometry(folder, report):
    if report["mesh_topology"].get("status") == "skipped":
        return {"status": "skipped", "reason": "The full-resolution mesh was saved without the Blender closing pass because it exceeds the topology budget."}
    return closed_geometry(folder)


def closed_geometry(folder):
    """Validate the Blender companion independently of the native appearance GLB."""
    blender = shutil.which("blender")
    grid = 256
    outcome = {"method": "blender-voxel-remesh", "grid": grid}
    if blender is None:
        return {**outcome, "status": "skipped", "reason": "Blender was not found on PATH."}
    output = folder / "closed.glb"
    script = Path(__file__).resolve().parents[1] / "scripts" / "close_native_geometry.py"
    started = monotonic()
    try:
        subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--threads", "4",
                        "--python-exit-code", "1", "--python", str(script), "--",
                        str(folder / "asset.glb"), str(output), str(grid)],
                       stdin=subprocess.DEVNULL, check=True, timeout=45)
        report = mesh_report(output, None)
        topology = report["mesh_topology"]
        if not topology["edge_watertight"] or topology["winding_conflicts"]:
            raise ValueError("The exported GLB did not pass the closed-edge and winding checks.")
    except subprocess.TimeoutExpired:
        return {**outcome, "status": "rejected", "reason": "The Blender finishing pass timed out."}
    except subprocess.CalledProcessError:
        return {**outcome, "status": "rejected", "reason": "Blender could not produce a checked closed mesh."}
    except (OSError, ValueError, struct.error, KeyError, IndexError, TypeError) as error:
        return {**outcome, "status": "rejected", "reason": str(error)[:240]}
    return {**outcome, **report, "status": "closed", "time_seconds": monotonic() - started}


def execute(record, folder):
    scope, control, _, maximum, _ = required_worker_scope()
    host_working = record["host_working_mib"]
    if maximum < host_working * MIB:
        raise ResourceLimit(f"Not enough admitted system RAM: {maximum // MIB:,} MiB for the worker; "
                            f"this preset needs {host_working:,} MiB.")
    counter = amd_counter()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    reserve = max(2048, int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048"))) * MIB
    peak = int(counter.read_text())
    free = max(0, total - peak)
    working = record["gpu_working_mib"] * MIB
    if free < reserve + working:
        raise ResourceLimit(vram_admission_error(counter, total, free, working, reserve))
    progress = folder / "progress.json"

    def update(fraction, description):
        write_json(progress, {"fraction": fraction, "description": description})

    tracker = NativeProgress(bool(record["atlas"]), update)
    log_path = folder / "native.log"

    def forward_log(stream):
        block = stream.read(64 * 1024)
        if block:
            sys.stdout.buffer.write(block)
            sys.stdout.flush()
            tracker.feed(block)

    started = monotonic()
    update(.04, "Starting the native ROCm worker")
    (control / "active").touch()
    try:
        with (log_path.open("wb") as output, log_path.open("rb") as stream,
              subprocess.Popen(record["command"], stdout=output, stderr=subprocess.STDOUT) as child):
            try:
                while child.poll() is None:
                    peak = max(peak, int(counter.read_text()))
                    if total - peak < reserve:
                        raise ResourceLimit("Stopped native inference to protect the desktop VRAM reserve.")
                    forward_log(stream)
                    try:
                        child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                forward_log(stream)
            if child.returncode:
                # Keep the native CLI's diagnostic at the end of the guarded log.
                stream.seek(max(stream.tell(), log_path.stat().st_size - 8 * 1024))
                forward_log(stream)
                return child.returncode
        update(.92, "Check native mesh topology and material maps")
        report = mesh_report(folder / "asset.glb", record["atlas"])
        if record.get("surface_detail"):
            report["surface_detail"] = surface_detail_report(log_path, report.get("normal_map_size"))
        if record.get("close_geometry"):
            update(.95, "Close and verify separate TRELLIS.2 geometry")
            report["geometry_finish"] = checked_geometry(folder, report)
        report.update(time_seconds=monotonic() - started, peak_sampled_pci_vram_mib=peak // MIB,
                      worker_ram_peak_mib=int((scope / "memory.peak").read_text()) // MIB)
        write_json(folder / "response.json", {"result": [report]})
        return 0
    finally:
        (control / "active").unlink(missing_ok=True)


def _triangles(stream):
    """Every triangle of a self-contained GLB as (vertices, faces), read through memory maps."""
    size = os.fstat(stream.fileno()).st_size
    magic, version, declared = struct.unpack("<4sII", stream.read(12))
    length, kind = struct.unpack("<I4s", stream.read(8))
    if magic != b"glTF" or version != 2 or declared != size or kind != b"JSON" or not 0 < length <= 16 * MIB:
        raise ValueError("The GLB has an invalid header.")
    data = json.loads(stream.read(length))
    bin_size, bin_kind = struct.unpack("<I4s", stream.read(8))
    bin_start = stream.tell()
    if bin_kind != b"BIN\x00" or bin_start + bin_size != size:
        raise ValueError("The GLB needs an embedded binary buffer.")
    vertices, faces, offset = [], [], 0
    for primitive in (item for mesh in data["meshes"] for item in mesh["primitives"]):
        if primitive.get("mode", 4) != 4:
            continue
        points = read_accessor(stream, data, bin_start, bin_size, primitive["attributes"]["POSITION"], "VEC3", 3)
        indices = read_accessor(stream, data, bin_start, bin_size, primitive["indices"], "SCALAR", 1)
        vertices.append(points.reshape(-1, 3))
        faces.append(indices.reshape(-1, 3).astype(np.int64) + offset)
        offset += len(vertices[-1])
    if not faces:
        raise ValueError("The GLB has no triangle mesh.")
    return np.concatenate(vertices), np.concatenate(faces)


def _write_geometry_glb(path, vertices, faces):
    vertices = np.ascontiguousarray(vertices, dtype="<f4")
    faces = np.ascontiguousarray(faces, dtype="<u4")
    data = json.dumps({
        "asset": {"version": "2.0", "generator": "Bark & Bake simplified preview"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": vertices.nbytes + faces.nbytes}],
        "bufferViews": [{"buffer": 0, "byteLength": vertices.nbytes},
                        {"buffer": 0, "byteOffset": vertices.nbytes, "byteLength": faces.nbytes}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3",
                       "min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist()},
                      {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"}],
    }).encode()
    data += b" " * (-len(data) % 4)
    binary = vertices.nbytes + faces.nbytes
    with path.open("wb") as output:
        output.write(struct.pack("<4sII", b"glTF", 2, 28 + len(data) + binary))
        output.write(struct.pack("<I4s", len(data), b"JSON") + data + struct.pack("<I4s", binary, b"BIN\x00"))
        output.write(vertices.tobytes())
        output.write(faces.tobytes())


def clay_preview(source, target, *, budget=CLAY_PREVIEW_FACES):
    """Write a lightweight copy of a dense mesh for the 3D viewer by merging vertices on a grid.

    The dense file stays as the runtime wrote it. This copy is for looking, not for export.
    """
    with source.open("rb") as stream:
        vertices, faces = _triangles(stream)
        source_faces = len(faces)
        if source_faces <= budget:
            _write_geometry_glb(target, vertices, faces)
            return {"faces": source_faces, "source_faces": source_faces, "grid": None}
        low = vertices.min(axis=0)
        extent = max(float((vertices.max(axis=0) - low).max()), 1e-9)
        unit = (vertices - low) / extent
        for grid in CLAY_PREVIEW_GRIDS:
            cells = np.minimum((unit * grid).astype(np.int64), grid - 1)
            keys = (cells[:, 0] * grid + cells[:, 1]) * grid + cells[:, 2]
            _, cluster = np.unique(keys, return_inverse=True)
            cluster = cluster.reshape(-1)
            merged = cluster[faces]
            merged = merged[(merged[:, 0] != merged[:, 1]) & (merged[:, 1] != merged[:, 2])
                            & (merged[:, 0] != merged[:, 2])]
            count = int(cluster.max()) + 1
            if len(merged) and count < 1 << 21:  # Drop triangles that now coincide.
                ordered = np.sort(merged, axis=1).astype(np.uint64)
                _, first = np.unique((ordered[:, 0] << 42) | (ordered[:, 1] << 21) | ordered[:, 2], return_index=True)
                merged = merged[np.sort(first)]
            if 0 < len(merged) <= budget:
                members = np.bincount(cluster, minlength=count)
                centers = np.stack([np.bincount(cluster, weights=vertices[:, axis], minlength=count)
                                    for axis in range(3)], axis=1) / members[:, None]
                used, compact = np.unique(merged, return_inverse=True)
                _write_geometry_glb(target, centers[used], compact.reshape(-1, 3))
                return {"faces": len(merged), "source_faces": source_faces, "grid": grid}
    raise ValueError("The dense mesh could not be simplified for preview.")


def _run_stage(stage, folder, counter, total, reserve, scope, tracker, telemetry, peak):
    """Run one runtime process under the VRAM guard. Returns (exit code, peak VRAM in bytes)."""
    log_path = folder / f"native-{stage['name']}.log"
    prefix = "" if stage["name"] == "geometry" else "paint: "
    clock = monotonic()

    def forward_log(stream):
        block = stream.read(64 * 1024)
        if block:
            sys.stdout.buffer.write(block)
            sys.stdout.flush()
            tracker.feed(block)
            for name in tracker.seen:  # Every stage the runtime reported gets a row, however brief.
                telemetry.setdefault(prefix + name, {"seconds": 0., "peak_pci_vram_mib": 0, "peak_worker_ram_mib": 0})

    def sample(used):
        nonlocal clock
        entry = telemetry.setdefault(prefix + tracker.stage,
                                     {"seconds": 0., "peak_pci_vram_mib": 0, "peak_worker_ram_mib": 0})
        now = monotonic()
        entry["seconds"] += now - clock
        clock = now
        entry["peak_pci_vram_mib"] = max(entry["peak_pci_vram_mib"], used // MIB)
        try:
            resident = int((scope / "memory.current").read_text()) // MIB
            entry["peak_worker_ram_mib"] = max(entry["peak_worker_ram_mib"], resident)
        except (OSError, ValueError):
            pass

    with (log_path.open("wb") as output, log_path.open("rb") as stream,
          subprocess.Popen(stage["command"], stdout=output, stderr=subprocess.STDOUT) as child):
        try:
            while child.poll() is None:
                forward_log(stream)
                used = int(counter.read_text())
                peak = max(peak, used)
                sample(used)
                if total - used < reserve:
                    raise ResourceLimit(
                        f"Stopped {STAGE_LABELS[stage['name']].lower()} to protect the desktop VRAM reserve "
                        f"during {prefix}{tracker.stage}: {max(0, total - used) // MIB:,} MiB free of "
                        f"{total // MIB:,} MiB, reserve {reserve // MIB:,} MiB.")
                try:
                    child.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            forward_log(stream)
            while stream.peek(1):
                forward_log(stream)
    for entry in telemetry.values():
        entry["seconds"] = round(entry["seconds"], 1)
    return child.returncode, peak


def _failure_lines(log_path, limit=6):
    """The last meaningful lines of a runtime log, without sampler progress."""
    with log_path.open("rb") as log:
        log.seek(max(0, log_path.stat().st_size - 16 * 1024))
        lines = [line.strip() for line in log.read().decode(errors="replace").replace("\r", "\n").split("\n")]
    kept = [line for line in lines if line and "[flow] [" not in line and "] step " not in line]
    return " | ".join(kept[-limit:])[:1200]


def execute_stages(record, folder):
    """Run a multi-process native job. Each finished stage is checked and written to disk before the next starts."""
    scope, control, _, maximum, _ = required_worker_scope()
    host_working = record["host_working_mib"]
    if maximum < host_working * MIB:
        raise ResourceLimit(f"Not enough admitted system RAM: {maximum // MIB:,} MiB for the worker; "
                            f"these settings need {host_working:,} MiB.")
    counter = amd_counter()
    total = int(counter.with_name("mem_info_vram_total").read_text())
    reserve = max(2048, int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048"))) * MIB
    progress = folder / "progress.json"

    def update(fraction, description):
        write_json(progress, {"fraction": fraction, "description": description})

    stages = record["stages"]
    spans = ((.04, .92),) if len(stages) == 1 else ((.04, .60), (.62, .92))
    started = monotonic()
    peak = 0
    telemetry, details, meshes, runtime = {}, {"geometry": None, "paint": None, "commands": {}}, {}, None
    update(.03, "Starting the Direct3D-V3 worker")
    (control / "active").touch()
    try:
        for stage, span in zip(stages, spans):
            name, label = stage["name"], STAGE_LABELS[stage["name"]]
            used = int(counter.read_text())
            free, working = max(0, total - used), stage["gpu_working_mib"] * MIB
            if free < reserve + working:
                raise ResourceLimit(f"{label} can't start. " + vram_admission_error(counter, total, free, working, reserve))
            tracker = Direct3DLog(name, update, span)
            code, peak = _run_stage(stage, folder, counter, total, reserve, scope, tracker, telemetry, max(peak, used))
            if code:
                write_json(folder / "response.json", {
                    "error": f"Direct3D-V3 {label.lower()} failed (exit {code}): "
                             f"{_failure_lines(folder / f'native-{name}.log')}"})
                return code
            verify(name, tracker.facts, stage["requested"])
            output = folder / stage["output"]
            mesh = meshes[name] = mesh_report(output, stage.get("atlas"),
                                              DENSE_GLB_LIMIT if name == "geometry" else None)
            extras = glb_asset(output).get("extras") or {}
            if extras.get("backend") == "cpu":
                raise ValueError("The Direct3D-V3 runtime is a CPU-only build. GPU inference is required; "
                                 "rebuild it with ROCm (scripts/build_direct3d_cli.sh).")
            runtime = runtime or {"commit": extras.get("commit"), "pinned_commit": RUNTIME_COMMIT,
                                  "matches_pin": extras.get("commit") == RUNTIME_COMMIT,
                                  "build_backend": extras.get("backend"), "modified": bool(extras.get("dirty")),
                                  "build": extras.get("build")}
            facts = {key: value for key, value in tracker.facts.items() if key != "finished"}
            if name == "geometry":
                facts["stages"] = geometry_summary(tracker.facts)
            details[name] = {"requested": stage["requested"], **facts}
            details["commands"][name] = stage["command"]
            checkpoint = {"version": 1, "stage": name, "mesh": mesh, "details": details[name], "runtime": runtime,
                          "command": stage["command"]}
            if name == "geometry" and record.get("preview"):
                update(span[1], "Prepare a lightweight preview of the dense mesh")
                try:
                    checkpoint["preview"] = clay_preview(output, folder / "geometry_preview.glb")
                except (OSError, ValueError, MemoryError, struct.error, KeyError, IndexError, TypeError) as error:
                    checkpoint["preview"] = {"unavailable": str(error)[:240]}
                details[name]["preview"] = checkpoint["preview"]
            write_json(folder / f"stage-{name}.json", checkpoint)
        update(.96, "Check the meshes and material maps")
        report = dict(meshes["paint" if "paint" in meshes else "geometry"])
        if len(meshes) == 2:
            report["dense_geometry"] = meshes["geometry"]
        report.update(direct3d={**details, "runtime": runtime}, resource_stages=telemetry,
                      time_seconds=monotonic() - started, peak_sampled_pci_vram_mib=peak // MIB,
                      worker_ram_peak_mib=int((scope / "memory.peak").read_text()) // MIB)
        write_json(folder / "response.json", {"result": [report]})
        return 0
    finally:
        (control / "active").unlink(missing_ok=True)


def main():
    request = Path(sys.argv[1])
    try:
        record = read_record(request, 64 * 1024)
        if "stages" in record:
            return execute_stages(record, request.parent)
        return execute(record, request.parent)
    except (OSError, ResourceLimit, ValueError, struct.error, KeyError, IndexError, TypeError) as error:
        write_json(request.parent / "response.json", {"error": str(error)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
