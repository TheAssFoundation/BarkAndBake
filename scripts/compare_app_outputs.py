# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Compare two published backend runs, ignoring container or timing metadata."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import trimesh


def fingerprint(array, dtype):
    return sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def mesh_metadata(path):
    mesh = trimesh.load_scene(path, process=False, skip_materials=True).to_mesh()
    if not len(mesh.faces):
        raise ValueError(f"No geometry in {path.name}.")
    return {
        "vertices": len(mesh.vertices), "faces": len(mesh.faces),
        "positions_sha256": fingerprint(mesh.vertices, "<f8"), "indices_sha256": fingerprint(mesh.faces, "<i8"),
        "bounds": mesh.bounds.tolist(), "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent), "euler": int(mesh.euler_number),
        "components": int(len(trimesh.graph.connected_components(mesh.edges_unique, nodes=np.arange(len(mesh.vertices))))),
    }


def pixels(image):
    return {"mode": image.mode, "size": list(image.size), "format": image.format,
            "pixels_sha256": sha256(image.tobytes()).hexdigest()}


def glb_contents(path):
    with path.open("rb") as file:
        magic, version, length = struct.unpack("<4sII", file.read(12))
        if magic != b"glTF" or version != 2 or length != path.stat().st_size:
            raise ValueError(f"Invalid GLB framing in {path.name}.")
        json_length, json_kind = struct.unpack("<I4s", file.read(8))
        if json_kind != b"JSON":
            raise ValueError("Missing GLB JSON.")
        description = json.loads(file.read(json_length))
        bin_length, bin_kind = struct.unpack("<I4s", file.read(8))
        if bin_kind != b"BIN\x00":
            raise ValueError("Missing embedded GLB buffer.")
        data = file.read(bin_length)
    maps = []
    for image in description.get("images", []):
        view = description["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(data[start:start + view["byteLength"]])) as embedded:
            maps.append(pixels(embedded))
    attributes = {}
    for mesh in description["meshes"]:
        for item in mesh["primitives"]:
            for name, ident in item["attributes"].items():
                if name.startswith("TEXCOORD"):
                    accessor = description["accessors"][ident]
                    view = description["bufferViews"][accessor["bufferView"]]
                    start = view.get("byteOffset", 0)
                    size = view["byteLength"]
                    attributes[f"{name}:{ident}"] = {
                        "count": accessor["count"], "sha256": sha256(data[start:start + size]).hexdigest(),
                    }
    return {"embedded": maps, "uv": attributes, "materials": description.get("materials", [])}


def run_metadata(root):
    report = json.loads((root / "generation_report.json").read_text())
    names = ("white_mesh.glb", "white_mesh.obj", "white_mesh_remesh.obj", "textured_mesh.glb")
    mesh = {name: mesh_metadata(root / name) for name in names if (root / name).is_file()}
    images = {}
    for path in sorted(root.rglob("*.png")):
        if path.parent != root and path.relative_to(root).parts[0] not in ("reconstructed",):
            continue
        with Image.open(path) as image:
            images[str(path.relative_to(root))] = pixels(image)
    glbs = {name: glb_contents(root / name) for name in ("textured_mesh.glb", "reconstructed/textured_mesh.glb")
            if (root / name).is_file()}
    stable_coverage = {key: item for key, item in report.get("uv_bake", {}).items()
                       if any(part in key for part in ("coverage", "unresolved", "targeted", "trusted", "recover",
                                                       "same_face", "selected_views", "texture_size", "enhancement_tile"))
                       and "seconds" not in key}
    shape_latents = report.get("ab_shape_latents")
    paint_latents = report.get("ab_paint_latents")

    def sampling(record):
        if record is None:
            return None
        return {key: value for key, value in record.items() if not key.startswith("torch_")}

    return {
        "geometry": mesh, "images": images, "glb": glbs, "coverage": stable_coverage,
        "settings": report.get("params"), "model": report.get("model"),
        "prepared_bytes": report.get("ab_conditioning"),
        "shape_latents": sampling(shape_latents),
        "paint_latents": [sampling(latent) for latent in paint_latents] if paint_latents is not None else None,
    }, {"time": report.get("time"), "memory": report.get("memory"),
        "mesh_export_validation": report.get("mesh_export"),
        "observed_shape_rng": shape_latents, "observed_paint_rng": paint_latents}


def compare(first: Path, second: Path) -> dict:
    a, a_runtime = run_metadata(first)
    b, b_runtime = run_metadata(second)
    equality = {name: a[name] == b[name] for name in a}
    observed = all(a.get(name) and b.get(name) for name in ("prepared_bytes", "shape_latents", "paint_latents"))
    limit_keys = ("worker_ram_high_mib", "worker_ram_max_mib", "worker_swap_max_mib", "allocator_cap_mib")
    limits = {key: [runtime["memory"].get(key) if runtime["memory"] else None for runtime in (a_runtime, b_runtime)]
              for key in limit_keys}
    return {"exact_fields": equality, "matched_latents_observed": bool(observed),
            "strict_parity": bool(observed and all(equality.values())),
            "effective_resource_limits": limits,
            "effective_resource_limits_equal": all(x is not None and x == y for x, y in limits.values()),
            "baseline": a, "candidate": b, "baseline_runtime": a_runtime, "candidate_runtime": b_runtime}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    output = compare(args.baseline, args.candidate)
    args.report.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["exact_fields"], indent=2))
    if not output["strict_parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
