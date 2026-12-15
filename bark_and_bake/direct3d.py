# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Direct3D-V3 1.1 through trellis.cpp v0.9.1: model files, layout, budgets and what the runtime reported.

Everything here is local bookkeeping. Nothing in this module opens a network connection.
"""

import json
from math import prod
import os
from pathlib import Path
import re
import struct

from bark_and_bake.gguf_meta import read_gguf
from bark_and_bake.models import BackendError


DIRECT3D_BACKEND = "native:direct3d-v3"
# The runtime build this adapter was written against (trellis.cpp v0.9.1).
RUNTIME_COMMIT = "6b9d57fb556641497e5b1e09a4b6b021e9c551c5"
RESOLUTIONS = (512, 1024, 1536)
ARCHITECTURE = "direct3d-v3-dit"
ENCODER = "dinov3_vithplus.gguf"
ENCODER_ARCHITECTURE = "dinov3-vith16plus"
LAYOUT = (22, 4)  # Direct3D-V3 1.1: transformer blocks, decoder width. Version 1.0 has 17 and 8.
COARSE = ("dinov3.gguf", "ss_flow.gguf", "ss_dec.gguf", "shape_flow_512.gguf", "shape_dec.gguf")
SETUP = "python -m scripts.setup_direct3d <model library> --download"
# The files scripts/setup_direct3d.py installs; everything else comes with the TRELLIS.2 set.
OWN_FILES = (ENCODER, "shape_enc.gguf", *(f"d3dv3_{stage}.gguf" for stage in RESOLUTIONS))
# The runtime shrinks a subject by 1% at a time until its patches fit the budget, which leaves the count a
# few percent under it (2.6% in the lowest case measured). This close to the budget means it was shrunk.
LIMITED = .95
MAX_LINE = 4096
MIB = 1024**2


def required_files(resolution, textured, texture_resolution, *, geometry=True):
    files = []
    if geometry:
        files += [*COARSE, ENCODER, *(f"d3dv3_{stage}.gguf" for stage in RESOLUTIONS if stage <= resolution)]
    if textured:
        paint = ("dinov3.gguf", "shape_enc.gguf", f"tex_flow_{texture_resolution}.gguf", "tex_dec.gguf")
        files += [name for name in paint if name not in files]
    return tuple(files)


def _is_gguf(path):
    try:
        with path.open("rb") as weights:
            return weights.read(4) == b"GGUF"
    except OSError:
        return False


def _header(path):
    try:
        return read_gguf(path)
    except (OSError, ValueError, struct.error) as error:
        raise BackendError(f"{path.name} could not be read as a GGUF model: {error}") from error


def _config_number(text, key):
    """Find a number the way the runtime does: the first ``"key": N`` anywhere in the embedded JSON."""
    match = re.search(rf'"{re.escape(key)}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    return int(float(match[1])) if match else None


def check_models(models: Path, resolution: int, textured: bool, texture_resolution: int, *, geometry=True) -> dict:
    """Refuse missing files and any Direct3D-V3 file this backend was not validated for, before a worker starts."""
    for name in required_files(resolution, textured, texture_resolution, geometry=geometry):
        if not _is_gguf(models / name):
            if name in OWN_FILES:
                raise BackendError(f"Missing or invalid {name} in {models}. Install the pinned Direct3D-V3 files "
                                   f"with: {SETUP}")
            raise BackendError(f"Missing or invalid {name} in {models}. It belongs to the TRELLIS.2 set this "
                               "backend shares; see the native model library setup in docs/model-lab.md.")
    layout = {}
    if not geometry:
        return layout
    for stage in RESOLUTIONS:
        if stage > resolution:
            break
        name = f"d3dv3_{stage}.gguf"
        header = _header(models / name)
        architecture = header.metadata.get("general.architecture")
        if architecture != ARCHITECTURE:
            raise BackendError(f"{name} is not a Direct3D-V3 model (architecture: {architecture!r}).")
        config = header.metadata.get("trellis.config_json")
        stated = _config_number(config, "resolution") if isinstance(config, str) else None
        if stated is None:
            raise BackendError(f"{name} does not state its resolution, so the runtime would run it at 512.")
        if stated != stage:
            raise BackendError(f"{name} is a {stated} model. Each cascade stage needs its own file.")
        depth = 0
        while f"blocks.{depth}.norm1.weight" in header.tensors:
            depth += 1
        bias = header.tensors.get("decoder.input_proj.bias")
        decoder = prod(bias) if bias else None
        if (depth, decoder) == (17, 8):
            raise BackendError(f"{name} has the Direct3D-V3 1.0 layout (17 blocks, decoder width 8). "
                               "This backend is pinned to version 1.1 (22 blocks, decoder width 4).")
        if (depth, decoder) != LAYOUT:
            raise BackendError(f"{name} has {depth} transformer blocks and decoder width {decoder}; "
                               "Direct3D-V3 1.1 has 22 and 4.")
        layout[name] = {"architecture": architecture, "resolution": stage, "depth": depth,
                        "decoder_hidden_size": decoder}
    architecture = _header(models / ENCODER).metadata.get("general.architecture")
    if architecture != ENCODER_ARCHITECTURE:
        raise BackendError(f"{ENCODER} is not the DINOv3 ViT-H/16+ encoder Direct3D-V3 needs "
                           f"(architecture: {architecture!r}).")
    layout[ENCODER] = {"architecture": architecture}
    return layout


def gpu_working_mib(kind, settings) -> int:
    """Admission estimates, not measurements. The sampled desktop reserve still guards the run itself.

    Geometry keeps one 3 GB stage model resident and runs a block at a time, so activations scale with the
    patch count. BARK_DIRECT3D_KIB_PER_PATCH replaces the per-patch estimate once a real run has measured it.
    """
    if kind == "geometry":
        per_patch = float(os.environ.get("BARK_DIRECT3D_KIB_PER_PATCH", "87"))
        return max(6144, round(3600 + settings.patch_budget * per_patch / 1024))
    return 9216 if settings.texture_resolution == 1024 else 8192


BUDGET_STEP, BUDGET_MAX = 5_000, 180_000


def desktop_reserve_mib() -> int:
    return max(2048, int(os.environ.get("HUNYUAN_VRAM_RESERVE_MIB", "2048")))


def largest_patch_budget(free_mib, reserve=None) -> int:
    """The largest patch budget the geometry admission check would accept with this much VRAM free, or 0.

    ROCm pins its memory in VRAM and cannot spill into system memory, so a budget beyond this cannot run.
    """
    room = free_mib - (desktop_reserve_mib() if reserve is None else reserve)
    if room < 6144:
        return 0
    per_patch = float(os.environ.get("BARK_DIRECT3D_KIB_PER_PATCH", "87"))
    return min(BUDGET_MAX, int((room - 3600) * 1024 / per_patch) // BUDGET_STEP * BUDGET_STEP)


def free_vram_mib(drm=Path("/sys/class/drm")):
    """Free VRAM on the one AMD card, desktop use included, or None when it cannot be read."""
    cards = {path.resolve() for path in drm.glob("card*/device/mem_info_vram_used")}
    try:
        cards = [path for path in cards if path.with_name("vendor").read_text().strip() == "0x1002"]
        if len(cards) != 1:
            return None
        used, total = int(cards[0].read_text()), int(cards[0].with_name("mem_info_vram_total").read_text())
    except (OSError, ValueError):
        return None
    return max(0, total - used) // MIB


def host_working_mib(settings, textured=True) -> int:
    """System RAM the worker must be admitted with. The runtime parks activations and skip tensors in RAM."""
    base = {512: 12, 1024: 16, 1536: 24}[settings.resolution] * 1024
    return base + settings.patch_budget // 16 + (2048 if textured and settings.resolution > 512 else 0)


def glb_asset(path) -> dict:
    """The ``asset`` block of a GLB. trellis.cpp records its commit, build backend and seed there."""
    try:
        with Path(path).open("rb") as stream:
            magic, _, _ = struct.unpack("<4sII", stream.read(12))
            length, kind = struct.unpack("<I4s", stream.read(8))
            if magic != b"glTF" or kind != b"JSON" or not 0 < length <= 16 * MIB:
                return {}
            asset = json.loads(stream.read(length)).get("asset")
            return asset if isinstance(asset, dict) else {}
    except (OSError, ValueError, struct.error):
        return {}


SEED = re.compile(rb"^\[trellis\] generating model with seed (\d+)")
DEVICE = re.compile(rb"^\[trellis\] using (.{1,160})$")
D3D_STAGE = re.compile(rb"^\[d3d ([1-4])/4\] (.*)")
CASCADE = re.compile(rb"cascade up to (\d+)\^3")
COARSE_MESH = re.compile(rb"^(?:Stage-1 )?coarse mesh V=(\d+) F=(\d+)")
SCALE = re.compile(rb"^\[d3d (\d+)\] patch scale ([\d.]+) -> (\d+) patches")
STAGE = re.compile(rb"^stage (\d+)\^3: depth=(\d+) C_dec=(\d+) patches=(\d+) \(max_tokens=(\d+)\) image=(\d+)")
STAGE_MESH = re.compile(rb"^stage (\d+)\^3 mesh: V=(\d+) F=(\d+)")
D3D_STEP = re.compile(rb"^\[d3d (\d+)\] step\s+(\d+)/(\d+)")
D3D_DONE = re.compile(rb"^\[d3d (\d+)\] (\d+) steps, (\d+) forwards, ([\d.]+)s")
CLAY_DONE = re.compile(rb"^done in [\d.]+s -> .* \(V=(\d+) F=(\d+)\)$")
FLOW_STEP = re.compile(rb"^\[flow\] \[[.#]+\]\s+(\d{1,4})/(\d{1,4})\b")
FLOW_DONE = re.compile(rb"^\[flow\] (\d+) steps, ")
TEX_STAGE = re.compile(rb"^\[tex ([1-4])/4\] ")
DROPPED = re.compile(rb"^dropped (\d+) tiny floater comps")
FILLED = re.compile(rb"^filled (\d+) small holes")
TEX_VOXELS = re.compile(rb"@res(\d+) \(V=(\d+) F=(\d+)\)")
SLAT = re.compile(rb"^encoded SLAT tokens @res(\d+) \(grid (\d+)\) = (\d+) \(fine=(\d+)\)")
PBR = re.compile(rb"^PBR voxels=(\d+) @res(\d+)")
QEM = re.compile(rb"^QEM simplify: F=(\d+) -> target (\d+) faces")
SIMPLIFIED = re.compile(rb"^simplify\(target=\d+\): V \d+->\d+, F \d+->(\d+)")
ATLAS = re.compile(rb"^(uv_bake|uv_chart_project|uv_box_project): atlas (\d+)x\d+")
NORMAL_BAKE = re.compile(rb"^normal bake: (\d+) texels \((\d+) no facing shell hit within radius -> flat, "
                         rb"(\d+) hemisphere flips\)")
TEXTURED = re.compile(rb"^textured GLB \(atlas (\d+), .*?(, \+normal map)?\)$")
DONE = re.compile(rb"^done in [\d.]+s -> ")
UV_METHODS = {b"uv_bake": "xatlas", b"uv_chart_project": "chart projection", b"uv_box_project": "box projection"}
NOTABLE = (b"falling back", b"retrying", b"abandoning")
WEIGHTS = {512: 1, 1024: 3, 1536: 6}


class Direct3DLog:
    """Follow one runtime process: progress for the UI, the current stage for telemetry, and facts to verify."""

    def __init__(self, kind, update, span=(0., 1.)):
        self.kind = kind
        self.update = update
        self.span = span
        self.seen = []
        self.stage = "start"
        self.fraction = -1.
        self.pending = b""
        self.facts = {"seed": None, "finished": False, "trellis_steps": [], "warnings": [], "devices": []}
        if kind == "geometry":
            self.facts.update(target=None, coarse=None, stages=[], dense=None)
        else:
            # The runtime paints a copy with tiny floaters dropped and small holes filled; the dense file is untouched.
            self.facts.update(voxelized=None, slat=None, pbr=None, simplify=None, atlas=None, uv=None,
                              normal_map=False, normal_bake=None,
                              repairs={"floaters_dropped": 0, "holes_filled": 0})
        self._passes = []
        self._sampling = None
        self._current = None
        self._scales = {}
        self._windows = {}

    @property
    def stage(self):
        return self.seen[-1]

    @stage.setter
    def stage(self, name):
        if not self.seen or self.seen[-1] != name:
            self.seen.append(name)

    def feed(self, block):
        lines = (self.pending + block).replace(b"\r", b"\n").split(b"\n")
        self.pending = lines.pop()[-MAX_LINE:]
        for line in lines:
            if len(line) <= MAX_LINE:
                self._line(line.strip())

    def _show(self, portion, label):
        start, end = self.span
        fraction = round(start + (end - start) * portion, 4)
        if fraction >= self.fraction:
            self.fraction = fraction
            self.update(fraction, label)

    def _line(self, line):
        facts = self.facts
        if match := SEED.match(line):
            facts["seed"] = int(match[1])
        elif match := DEVICE.match(line):
            device = match[1].decode(errors="replace")
            if device not in facts["devices"]:
                facts["devices"].append(device)
        elif match := FLOW_STEP.match(line):
            step, total = map(int, match.groups())
            if step == 0 and self._sampling is None and self._passes:
                self._sampling = self._passes.pop(0)
            if self._sampling and total and step <= total:
                start, end, label = self._sampling
                self._show(start + (end - start) * step / total, f"{label} · step {step}/{total}")
                if step == total:
                    self._sampling = None
        elif match := FLOW_DONE.match(line):
            facts["trellis_steps"].append(int(match[1]))
        elif any(marker in line for marker in NOTABLE):
            if len(facts["warnings"]) < 20:
                facts["warnings"].append(line.decode(errors="replace")[:240])
        elif self.kind == "geometry":
            self._geometry(line)
        else:
            self._paint(line)

    @staticmethod
    def _loading(resolution):
        # Fitting can take minutes on the CPU when the budget is far below what the subject needs.
        return f"Load Direct3D-V3 {resolution}³ and fit the subject to the patch budget"

    def _geometry(self, line):
        facts = self.facts
        if match := D3D_STAGE.match(line):
            number, detail = int(match[1]), match[2]
            if number == 1:
                self.stage = "reference"
                self._show(.01, "Prepare the reference")
            elif number == 2:
                self.stage = "coarse shell"
                if detail.startswith(b"load coarse mesh"):
                    facts["coarse"] = {"source": "file"}
                    self._show(.1, "Load the coarse mesh")
                else:
                    facts["coarse"] = {"source": "TRELLIS.2 512"}
                    self._passes = [(.03, .08, "Build the coarse shell · structure"),
                                    (.08, .14, "Build the coarse shell · shape")]
                    self._show(.03, "Build the coarse shell (TRELLIS.2 512)")
            elif number == 3:
                if target := CASCADE.search(detail):
                    facts["target"] = int(target[1])
                    active = [stage for stage in RESOLUTIONS if stage <= facts["target"]]
                    total, start = sum(WEIGHTS[stage] for stage in active), .16
                    for stage in active:
                        end = start + .81 * WEIGHTS[stage] / total
                        self._windows[stage] = (start, end)
                        start = end
                self.stage = "Direct3D-V3 512"
                self._show(.15, self._loading(512))
            else:
                self.stage = "write dense mesh"
                self._show(.98, "Write the dense mesh")
        elif match := COARSE_MESH.match(line):
            if facts["coarse"] is not None:
                facts["coarse"].update(vertices=int(match[1]), faces=int(match[2]))
        elif match := SCALE.match(line):
            self._scales[int(match[1])] = float(match[2])
        elif match := STAGE.match(line):
            resolution, depth, decoder, patches, budget, image = map(int, match.groups())
            self._current = {"resolution": resolution, "depth": depth, "decoder_hidden_size": decoder,
                             "patches": patches, "patch_budget": budget, "image_size": image,
                             "scale": self._scales.get(resolution), "steps": None, "forwards": None,
                             "seconds": None, "vertices": None, "faces": None}
            facts["stages"].append(self._current)
            self.stage = f"Direct3D-V3 {resolution}"
            self._show(self._windows.get(resolution, (.16, .97))[0], f"Direct3D-V3 {resolution}³ · {patches:,} patches")
        elif self._current is None:
            return
        elif match := D3D_STEP.match(line):
            resolution, step, total = map(int, match.groups())
            if resolution == self._current["resolution"] and total and step <= total:
                start, end = self._windows.get(resolution, (.16, .97))
                self._show(start + (end - start) * step / total, f"Direct3D-V3 {resolution}³ · step {step}/{total}")
        elif match := D3D_DONE.match(line):
            if int(match[1]) == self._current["resolution"]:
                self._current.update(steps=int(match[2]), forwards=int(match[3]), seconds=float(match[4]))
        elif match := STAGE_MESH.match(line):
            resolution = int(match[1])
            if resolution == self._current["resolution"]:
                self._current.update(vertices=int(match[2]), faces=int(match[3]))
                self._show(self._windows.get(resolution, (.16, .97))[1], f"Extract the {resolution}³ surface")
                following = [stage for stage in RESOLUTIONS if resolution < stage <= (facts["target"] or 0)]
                if following:  # The next model loads and fits the budget before its own stage line appears.
                    self.stage = f"Direct3D-V3 {following[0]}"
                    self._show(self._windows.get(resolution, (.16, .97))[1], self._loading(following[0]))
        elif match := CLAY_DONE.match(line):
            facts["dense"] = {"vertices": int(match[1]), "faces": int(match[2])}
            facts["finished"] = True
            self._show(1, "Dense mesh written")

    def _paint(self, line):
        facts = self.facts
        if match := TEX_STAGE.match(line):
            number = int(match[1])
            if number == 1:
                self.stage = "voxelize + encode"
                if voxels := TEX_VOXELS.search(line):
                    facts["voxelized"] = dict(zip(("resolution", "vertices", "faces"), map(int, voxels.groups())))
                self._show(.03, "Voxelize the dense mesh")
            elif number == 2:
                self._show(.08, "Encode the shape for texturing")
            elif number == 3:
                self.stage = "PBR sampling + decode"
                self._passes = [(.12, .55, "Sample PBR materials")]
                self._show(.12, "Sample PBR materials")
            else:
                self.stage = "remesh + simplify"
                self._show(.62, "Remesh the surface")
        elif match := DROPPED.match(line):
            facts["repairs"]["floaters_dropped"] = int(match[1])
        elif match := FILLED.match(line):
            facts["repairs"]["holes_filled"] = int(match[1])
        elif match := SLAT.match(line):
            facts["slat"] = dict(zip(("resolution", "grid", "tokens", "fine"), map(int, match.groups())))
        elif match := PBR.match(line):
            facts["pbr"] = {"voxels": int(match[1]), "resolution": int(match[2])}
            self._show(.58, "Decode PBR materials")
        elif match := QEM.match(line):
            facts["simplify"] = {"from": int(match[1]), "target": int(match[2]), "faces": None}
            self._show(.70, f"Simplify to {int(match[2]):,} triangles")
        elif match := SIMPLIFIED.match(line):
            if facts["simplify"]:
                facts["simplify"]["faces"] = int(match[1])
        elif line.startswith(b"normal map: BVH"):
            self._show(.76, "Prepare the dense surface for normal baking")
        elif line.startswith(b"uv_bake:") and b"components" in line:
            self.stage = "UV + bake"
            self._show(.80, "Unwrap UVs and bake the atlas")
        elif match := ATLAS.match(line):
            facts["uv"] = UV_METHODS[match[1]]
            self._show(.90, "Finish the material maps")
        elif match := NORMAL_BAKE.match(line):
            facts["normal_bake"] = dict(zip(("texels", "flat", "hemisphere_flips"), map(int, match.groups())))
            self._show(.94, "Bake surface normals")
        elif match := TEXTURED.match(line):
            facts["atlas"] = int(match[1])
            facts["normal_map"] = bool(match[2])
            self._show(.97, "Write the GLB")
        elif DONE.match(line):
            facts["finished"] = True
            self._show(1, "Textured GLB written")


def geometry_summary(facts) -> list[dict]:
    """Say, per stage, whether the patch budget made the runtime shrink the subject, and by how much."""
    summary, full_scale = [], None
    for stage in facts["stages"]:
        resolution, patches, budget, scale = (stage[key] for key in ("resolution", "patches", "patch_budget", "scale"))
        if scale is not None:
            limited, effective, exact = scale < .9999, round(resolution * scale), True
        elif patches < LIMITED * budget:
            limited, effective, exact = False, resolution, True
        else:
            # Without the optional runtime patch only the patch count is known. Surface patches grow with the
            # square of the resolution, so the last unshrunk stage gives an estimate.
            limited, effective, exact = True, None, False
            if full_scale:
                demand = full_scale["patches"] * (resolution / full_scale["resolution"]) ** 2
                effective = round(resolution * min(1., (budget / demand) ** .5))
        if not limited:
            full_scale = stage
        summary.append({**stage, "budget_limited": limited, "effective_resolution": effective,
                        "effective_resolution_exact": exact})
    return summary


def verify(kind, facts, requested) -> None:
    """Compare what the runtime reported with what was asked for. Any difference fails the job."""
    problems = []
    if not facts["finished"]:
        problems.append("the runtime did not finish this stage")
    if facts["seed"] != requested["seed"]:
        problems.append(f"it used seed {facts['seed']} instead of {requested['seed']}")
    if facts["devices"] and all(device.upper().startswith("CPU") for device in facts["devices"]):
        problems.append(f"it ran on the CPU ({facts['devices'][0]})")
    wrong_steps = sorted({steps for steps in facts["trellis_steps"] if steps != requested["trellis_steps"]})
    if wrong_steps:
        problems.append(f"it ran {wrong_steps[0]} TRELLIS.2 steps instead of {requested['trellis_steps']}")
    if kind == "geometry":
        target = requested["resolution"]
        if facts["target"] != target:
            problems.append(f"the cascade ran up to {facts['target']}³ instead of {target}³")
        ran = {stage["resolution"]: stage for stage in facts["stages"]}
        for resolution in (stage for stage in RESOLUTIONS if stage <= target):
            stage = ran.get(resolution)
            if stage is None or not stage["faces"]:
                problems.append(f"the {resolution}³ stage did not produce a surface")
                continue
            if (stage["depth"], stage["decoder_hidden_size"]) != LAYOUT:
                problems.append(f"the {resolution}³ stage ran {stage['depth']} blocks with decoder width "
                                f"{stage['decoder_hidden_size']}; Direct3D-V3 1.1 has 22 and 4")
            if stage["patch_budget"] != requested["patch_budget"]:
                problems.append(f"the {resolution}³ stage used a patch budget of {stage['patch_budget']:,} "
                                f"instead of {requested['patch_budget']:,}")
            if stage["steps"] != requested["steps"]:
                problems.append(f"the {resolution}³ stage ran {stage['steps']} steps instead of {requested['steps']}")
    else:
        field = (facts["pbr"] or {}).get("resolution")
        if field != requested["texture_resolution"]:
            problems.append(f"the PBR field ran at {field} instead of {requested['texture_resolution']}")
        if facts["atlas"] != requested["atlas"]:
            problems.append(f"the atlas is {facts['atlas']} instead of {requested['atlas']}")
        target = (facts["simplify"] or {}).get("target")
        if target != requested["faces"]:
            shown = f"{target:,}" if target is not None else "an unknown number of"
            problems.append(f"simplification targeted {shown} triangles instead of {requested['faces']:,}")
        if facts["normal_map"] != requested["normal_map"]:
            problems.append("no normal map was baked" if requested["normal_map"]
                            else "a normal map was baked although it was turned off")
    if problems:
        raise ValueError("The runtime did not run what was requested: " + "; ".join(problems) + ".")
