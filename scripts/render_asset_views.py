# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Render front, side and rear stills of a GLB with Blender's Workbench engine, for side-by-side review.

  blender --background --factory-startup --python scripts/render_asset_views.py -- model.glb PREFIX clay|textured

Writes PREFIX_front.png, PREFIX_side.png and PREFIX_rear.png. Clay shows the surface alone, with cavity
shading so fine relief reads; textured shows the base color map without lighting changes between assets.
"""

from pathlib import Path
import sys

import bpy
from mathutils import Vector


VIEWS = (("front", (0, -1, 0)), ("side", (1, 0, 0)), ("rear", (0, 1, 0)))  # glTF front (+Z) is Blender -Y.


def render_views(source: Path, prefix: str, mode: str, size: int = 1600) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The GLB has no mesh.")
    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector([min(corner[axis] for corner in corners) for axis in range(3)])
    high = Vector([max(corner[axis] for corner in corners) for axis in range(3)])
    center, span = (low + high) / 2, max(high - low)
    if span <= 0:
        raise ValueError("The mesh has no size.")

    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world = bpy.data.worlds.new("review")
    scene.world.color = (.04, .04, .04)
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.show_shadows = False
    shading.show_cavity = mode == "clay"
    shading.color_type = "SINGLE" if mode == "clay" else "TEXTURE"
    shading.single_color = (.78, .78, .78)
    scene.display.render_aa = "8"

    lens = bpy.data.cameras.new("review")
    lens.type = "ORTHO"
    lens.ortho_scale = span * 1.08
    lens.clip_start, lens.clip_end = span * .01, span * 10
    camera = bpy.data.objects.new("review", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, direction in VIEWS:
        camera.location = center + Vector(direction) * span * 3
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = f"{prefix}_{name}.png"
        if "FINISHED" not in bpy.ops.render.render(write_still=True):
            raise ValueError(f"Blender did not render the {name} view.")


if __name__ == "__main__":
    source, prefix, mode = sys.argv[sys.argv.index("--") + 1:][:3]
    if mode not in ("clay", "textured"):
        raise SystemExit("Choose clay or textured.")
    render_views(Path(source), prefix, mode)
