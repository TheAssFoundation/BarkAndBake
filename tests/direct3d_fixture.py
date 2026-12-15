# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Test-only stand-ins for Direct3D-V3 model files and the trellis.cpp v0.9.1 CLI.

Run as a script, this file behaves like ``trellis-cli`` for the two commands the adapter uses.
The printed lines follow the ``printf`` formats in trellis.cpp at commit 6b9d57fb.
D3D_FIXTURE_* environment variables inject failures, memory use and other runtime behavior.
"""

from io import BytesIO
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

from PIL import Image


COMMIT = "6b9d57fb556641497e5b1e09a4b6b021e9c551c5"
STAGES = (512, 1024, 1536)
DEMAND = {512: 14_872, 1024: 61_230, 1536: 139_500}  # Patches the stand-in subject needs at full scale.
PLAIN = ("dinov3.gguf", "ss_flow.gguf", "ss_dec.gguf", "shape_flow_512.gguf", "shape_dec.gguf", "shape_enc.gguf",
         "tex_flow_512.gguf", "tex_flow_1024.gguf", "tex_dec.gguf")


def _string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def gguf(metadata, tensors=None, *, version=3):
    """Encode a GGUF header: metadata key-values and tensor descriptions, no tensor data."""
    tensors = tensors or {}
    body = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for key, value in metadata.items():
        body += _string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + _string(value)
        elif isinstance(value, bool):
            body += struct.pack("<IB", 7, value)
        elif isinstance(value, float):
            body += struct.pack("<If", 6, value)
        elif isinstance(value, int):
            body += struct.pack("<IQ", 10, value)
        else:
            body += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_string(item) for item in value)
    for index, (name, dimensions) in enumerate(tensors.items()):
        body += _string(name) + struct.pack("<I", len(dimensions))
        body += b"".join(struct.pack("<Q", size) for size in dimensions) + struct.pack("<IQ", 1, index * 32)
    return body + bytes(64)


def d3d_gguf(resolution, *, depth=22, decoder=4, architecture="direct3d-v3-dit", config=None):
    settings = {"resolution": resolution, "depth": depth, "decoder_hidden_size": decoder, "patch_size": 8,
                "hidden_size": 1536, "context_dim": 5120, "image_size": 512, "steps": 15, "guidance_scale": 4.0}
    tensors = {f"blocks.{index}.norm1.weight": (1536,) for index in range(depth)}
    tensors.update({"decoder.input_proj.weight": (1, decoder), "decoder.input_proj.bias": (decoder,)})
    return gguf({"general.architecture": architecture, "general.name": f"d3dv3_{resolution}",
                 "trellis.config_json": json.dumps(settings if config is None else config)}, tensors)


def write_models(folder, resolutions=STAGES, **options):
    folder.mkdir(parents=True, exist_ok=True)
    for name in PLAIN:
        (folder / name).write_bytes(gguf({"general.architecture": "trellis"}))
    (folder / "dinov3_vithplus.gguf").write_bytes(gguf({"general.architecture": "dinov3-vith16plus"}))
    for resolution in resolutions:
        (folder / f"d3dv3_{resolution}.gguf").write_bytes(d3d_gguf(resolution, **options))


def glb(*, atlas=None, normal=False, extras=None, sphere=0):
    """A closed cube, or a ``sphere`` with that many latitude bands. With ``atlas``, a textured material."""
    positions, indices = [], []
    if sphere:
        columns = sphere * 2
        for row in range(sphere + 1):
            for column in range(columns):
                polar, around = math.pi * row / sphere, 2 * math.pi * column / columns
                positions.append((math.sin(polar) * math.cos(around), math.sin(polar) * math.sin(around), math.cos(polar)))
        for row in range(sphere):
            for column in range(columns):
                a, b = row * columns + column, row * columns + (column + 1) % columns
                indices += [a, a + columns, b, b, a + columns, b + columns]
    else:
        positions = [(x * .5, y * .5, z * .5) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            indices += [a, b, c, a, c, d]
    blocks = [struct.pack(f"<{len(positions) * 3}f", *(value for point in positions for value in point)),
              struct.pack(f"<{len(indices)}I", *indices)]
    accessors = [{"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3"},
                 {"bufferView": 1, "componentType": 5125, "count": len(indices), "type": "SCALAR"}]
    primitive = {"attributes": {"POSITION": 0}, "indices": 1}
    data = {"asset": {"version": "2.0", "generator": "trellis.cpp v0.8.1", "extras": extras or {}},
            "meshes": [{"primitives": [primitive]}]}
    if atlas:
        with BytesIO() as stream:
            Image.new("RGB", (atlas, atlas)).save(stream, format="PNG", compress_level=1)
            image = stream.getvalue()
        material = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}}
        images = [image, image]
        if normal:
            blocks.append(struct.pack(f"<{len(positions) * 4}f", *([1., 0., 0., 1.] * len(positions))))
            accessors.append({"bufferView": 2, "componentType": 5126, "count": len(positions), "type": "VEC4"})
            primitive["attributes"]["TANGENT"] = 2
            material["normalTexture"] = {"index": 2}
            images.append(image)
        first = len(blocks)
        blocks += images
        primitive["material"] = 0
        data.update(materials=[material], textures=[{"source": index} for index in range(len(images))],
                    images=[{"mimeType": "image/png", "bufferView": first + index} for index in range(len(images))])
    views, binary = [], b""
    for block in blocks:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(block)})
        binary += block + bytes(-len(block) % 4)
    data.update(buffers=[{"byteLength": len(binary)}], bufferViews=views, accessors=accessors)
    header = json.dumps(data).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary))
            + struct.pack("<I4s", len(header), b"JSON") + header
            + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def _flow(steps):
    lines = [f"      [flow] [{'.' * 20}] {0:2d}/{steps}  {0.0:5.1f}s  {'starting':<12}"]
    for done in range(1, steps + 1):
        bar = "#" * (done * 20 // steps)
        lines.append(f"      [flow] [{bar:.<20}] {done:2d}/{steps}  {done * .4:5.1f}s  {'~1s left':<12}")
    lines.append(f"      [flow] {steps} steps, {steps * 2 - 8} forwards, {steps * .4:.1f}s")
    return lines


DEVICE = "ROCm0 -- AMD Radeon RX 9070 XT (16304 MB)"


def _opening(seed, device):
    lines = [f"[trellis] generating model with seed {seed}"]
    if device:
        lines.append(f"[trellis] using {device}")
    return [*lines, "[trellis] FlashAttention precision: BF16 K/V + F32 accumulation"]


def geometry_lines(resolution, budget, steps, seed, *, trellis_steps=20, depth=22, decoder=4, output="shape.glb",
                   report_scale=True, stages=None, coarse=None, device=DEVICE):
    lines = [*_opening(seed, device), "[d3d 1/4] preprocess reference image(s)"]
    if coarse:
        lines += [f"[d3d 2/4] load coarse mesh {coarse}", "      coarse mesh V=1200 F=2400"]
    else:
        lines += ["[d3d 2/4] generate Stage-1 coarse mesh via TRELLIS.2 res-512", *_flow(trellis_steps),
                  *_flow(trellis_steps), "      Stage-1 coarse mesh V=211034 F=422064"]
    lines.append(f"[d3d 3/4] Direct3D-V3 latent-free voxel cascade up to {resolution}^3")
    for stage in stages or [value for value in STAGES if value <= resolution]:
        demand = DEMAND[stage]
        scale = 1.0
        patches = demand
        while patches > budget:  # The runtime shrinks the subject by 1% at a time until it fits.
            scale *= .99
            patches = int(demand * scale * scale)
        if report_scale:
            lines.append(f"      [d3d {stage}] patch scale {scale:.4f} -> {patches} patches (budget {budget})")
        lines.append(f"      stage {stage}^3: depth={depth} C_dec={decoder} patches={patches} "
                     f"(max_tokens={budget}) image=512")
        for step in range(1, steps + 1):
            guided = " (CFG)" if .1 < (step - 1) / steps < .9 else ""
            lines.append(f"      [d3d {stage}] step {step:2d}/{steps}  t={(step - 1) / steps:.3f}{guided}  {step * 2.5:.1f}s")
        lines += [f"      [d3d {stage}] {steps} steps, {steps * 2 - 3} forwards, {steps * 2.5:.1f}s",
                  f"      stage {stage}^3 mesh: V={patches * 80} F={patches * 160}"]
    lines += [f"[d3d 4/4] write clay mesh {output}", f"done in 345.6s -> {output} (V=8 F=12)"]
    return lines


def paint_lines(texture_resolution, atlas, faces, seed, *, normal=True, trellis_steps=20, output="asset.glb",
                requested=None, abandoned_xatlas=False, device=DEVICE):
    requested = requested or texture_resolution
    lines = [*_opening(seed, device),
             f"[tex 1/4] voxelize mesh to flexible dual grid @res{requested} (V=4820000 F=9640000)",
             f"      dual-grid surface voxels @res{requested} = 1832110",
             "[tex 2/4] FlexiDualGrid shape_enc -> shape SLAT",
             f"      encoded SLAT tokens @res{requested} (grid {requested // 16}) = 15234 (fine=1832110)"]
    if requested != texture_resolution:
        lines.append(f"      15234 tokens > max_tokens (12288); retrying texturing @res{texture_resolution}")
    lines += [f"[tex 3/4] DINOv3@{texture_resolution} + texture SLAT flow + PBR decode", *_flow(trellis_steps),
              f"      PBR voxels=1832110 @res{texture_resolution}",
              f"[tex 4/4] postprocess + watertight remesh + UV PBR bake -> {output}", f"[7/7] write {output}",
              "  weld: V 4820000->4819000 (1000 near-duplicates merged, eps=0.00012)",
              "  remesh postproc: dropped 0 floater comps -> V=3100000 F=6200000",
              f"  QEM simplify: F=6200000 -> target {faces} faces",
              f"  simplify(target={faces}): V 3100000->{faces // 2 + 6}, F 6200000->{faces} (err 0.0001)"]
    if normal:
        lines.append("  normal map: BVH over the remeshed shell (F=6200000) in 3.2s")
    lines.append("  uv_bake: 12 components (3 tiny, 40 faces -> strip S=64), 0 duplicate faces dropped")
    if abandoned_xatlas:
        lines += ["  uv_bake: xatlas charting exceeded 300s; abandoning it",
                  f"  uv_chart_project: atlas {atlas}x{atlas}, charts=5120, Vo=192937 Fo={faces} (scale 3.1 tex/unit)"]
    else:
        lines.append(f"  uv_bake: atlas {atlas}x{atlas} (xatlas 4012x4080), Vo=192937 Fo={faces}")
    if normal:
        lines.append("  normal bake: 9123456 texels (1200 no facing shell hit within radius -> flat, "
                     "34 hemisphere flips) in 12.3s")
    stem = output.rsplit(".", 1)[0]
    lines += [f"      textured GLB (atlas {atlas}, +{stem}_base.png{', +normal map' if normal else ''})",
              f"done in 512.3s -> {output}"]
    return lines


USAGE = """usage: trellis-cli <image.png> <out.glb> [options]
      --model FAMILY      trellis (default) | pixal3d | direct3d
      --texture-mesh PATH texture an existing mesh
      --d3d-steps N --d3d-cfg F --d3d-max-tokens N --geom-image PATH
      --faces N --normal-map on|off --require-gpu
"""


def main(argv):
    """Stand-in CLI. Environment switches inject the failures the adapter must handle."""
    if "--help" in argv:
        sys.stderr.write(USAGE)
        return 0
    values, positional, index = {}, [], 0
    switches = {"--no-texture", "--require-gpu", "--direct3d"}
    while index < len(argv):
        if argv[index] in switches:
            values[argv[index]] = True
            index += 1
        elif argv[index].startswith("--"):
            values[argv[index]] = argv[index + 1]
            index += 2
        else:
            positional.append(argv[index])
            index += 1
    image, output = positional
    env = os.environ
    painting = "--texture-mesh" in values
    kind = "paint" if painting else "geometry"
    seed = int(values["--seed"])
    extras = {"seed": seed, "commit": env.get("D3D_FIXTURE_COMMIT", COMMIT), "backend": env.get("D3D_FIXTURE_BACKEND", "hip"),
              "build": "2026-12-15T10:53:02Z"}
    for needed in (image, values.get("--texture-mesh"), values.get("--geom-image")):
        if needed and not Path(needed).is_file():
            print(f"preprocess: cannot load {needed}")
            return 1
    if painting:
        texture = int(values["--tex-res"])
        lines = paint_lines(int(env.get("D3D_FIXTURE_PBR", texture)), int(env.get("D3D_FIXTURE_ATLAS", values["--atlas"])),
                            int(values["--faces"]), seed, normal=values["--normal-map"] == "on",
                            trellis_steps=int(values["--steps"]), output=output, requested=texture)
    else:
        lines = geometry_lines(int(values["--res"]), int(values["--d3d-max-tokens"]), int(values["--d3d-steps"]), seed,
                               trellis_steps=int(values["--steps"]), output=output,
                               depth=int(env.get("D3D_FIXTURE_DEPTH", 22)), decoder=int(env.get("D3D_FIXTURE_DECODER", 4)),
                               report_scale="D3D_FIXTURE_NO_SCALE" not in env)
    usage, before = env.get("D3D_FIXTURE_VRAM"), None
    # The injected event happens at the first line containing D3D_FIXTURE_AT, or halfway through.
    marker = env.get("D3D_FIXTURE_AT")
    moment = next((index for index, line in enumerate(lines) if marker and marker in line), len(lines) // 2)
    for position, line in enumerate(lines):
        print(line, flush=True)
        if position == moment:
            if usage:  # Occupy "VRAM" while this stage runs: counter file, then megabytes.
                counter, megabytes = usage.rsplit(":", 1)
                before = Path(counter).read_text()
                Path(counter).write_text(str(int(megabytes) * 1024**2))
                time.sleep(.6)
            if env.get("D3D_FIXTURE_FAIL") == kind:
                print(f"[trellis] failed: stand-in {kind} failure", file=sys.stderr)
                return 1
            if hold := env.get(f"D3D_FIXTURE_HOLD_{kind.upper()}"):
                Path(hold).touch()
                time.sleep(60)
    if before is not None and "D3D_FIXTURE_VRAM_RELEASE" in env:  # A real process frees its VRAM when it exits.
        Path(usage.rsplit(":", 1)[0]).write_text(before)
    if painting:
        Path(output).write_bytes(glb(atlas=int(values["--atlas"]), normal=values["--normal-map"] == "on", extras=extras))
        Path(output.rsplit(".", 1)[0] + "_base.png").write_bytes(b"png")
    else:
        Path(output).write_bytes(glb(extras=extras, sphere=int(env.get("D3D_FIXTURE_SPHERE", 0))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
