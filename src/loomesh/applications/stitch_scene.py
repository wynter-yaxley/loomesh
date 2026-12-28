"""Blender entry point for editable, inferred straight stitches."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

bpy: Any


def _material(name: str, rgb: np.ndarray, roughness: float) -> Any:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = roughness
    return mat


def _layers(scene: Any, data: dict) -> None:
    rgb = data["colors"]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    palette = [_material(f"Silk {i + 1:03d}", col, 0.415) for i, col in enumerate(linear)]
    dest = bpy.data.collections.new("Inferred stitches")
    scene.collection.children.link(dest)
    xyz, offsets, ids = data["xyz_mm"] * 0.001, data["offsets"], data["ids"]
    group = data["groups"]
    levels = data.get("support", np.zeros_like(group))
    for idx, level in np.unique(np.column_stack((group, levels)), axis=0):
        which = np.flatnonzero((group == idx) & (levels == level))
        label = f"Region {idx:03d}"
        if "support" in data:
            label += " · " + ("Generated", "Direction", "Profile")[level]
        curve = bpy.data.curves.new(label, "CURVE")
        curve.dimensions = "3D"
        curve.resolution_u = 1
        curve.bevel_depth = 0.0001
        curve.bevel_resolution = 1
        curve.use_fill_caps = True
        obj = bpy.data.objects.new(label, curve)
        dest.objects.link(obj)
        pivot = xyz[offsets[which]].mean(axis=0)
        obj.location = pivot
        obj["region_id"] = int(idx)
        if "support" in data:
            obj["support"] = int(level)
        swatches, remap = np.unique(ids[which], return_inverse=True)
        for mid in swatches:
            curve.materials.append(palette[mid])
        obj.color = palette[int(np.bincount(ids[which]).argmax())].diffuse_color
        for index, slot in zip(which, remap, strict=True):
            section = slice(offsets[index], offsets[index + 1])
            path = xyz[section] - pivot
            spline = curve.splines.new("POLY")
            spline.points.add(len(path) - 1)
            spline.material_index = int(slot)
            spline.use_smooth = True
            co = np.ones((len(path), 4), "f4")
            co[:, :3] = path
            spline.points.foreach_set("co", co.ravel())
            spline.points.foreach_set("radius", data["radius_mm"][section] / 0.1)


def _studio(scene: Any, xyz: np.ndarray) -> None:
    x, y = (xyz[:, :2].max(axis=0) + xyz[:, :2].min(axis=0)) * 0.0005
    span = float(np.ptp(xyz[:, :2], axis=0).max()) * 0.001
    bpy.ops.mesh.primitive_plane_add(size=span * 1.16, location=(x, y, 0))
    cloth = bpy.context.object
    cloth.name = "Inferred cloth"
    cloth.data.materials.append(_material("Cloth", np.array([0.82, 0.775, 0.68]), 0.81))
    bpy.ops.object.camera_add(location=(x, y, span + 0.1))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = span * 1.23
    scene.camera.data.clip_start = 0.0005
    scene.camera.hide_set(True)
    scene.render.resolution_x = scene.render.resolution_y = 1600
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    for dx, dy, power in [(-0.6, 0.6, 1.9), (0.9, -0.3, 0.88), (0.5, 0.95, 0.53)]:
        bpy.ops.object.light_add(type="AREA", location=(x + dx * span, y + dy * span, span))
        light = bpy.context.object
        light.data.energy = power * (span / 0.20) ** 2
        light.data.size = span
        light.rotation_euler = (cloth.location - light.location).to_track_quat("-Z", "Y").to_euler()
        light.hide_set(True)
    bpy.ops.object.select_all(action="DESELECT")
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_perspective = "CAMERA"
            space.shading.color_type = "MATERIAL"
            space.overlay.show_overlays = False


def _study(scene: Any, folder: Path, xyz: np.ndarray) -> None:
    """Keep annotations and test lighting outside the editable model and default render."""
    overlay = bpy.data.collections.new("Experimental observations")
    scene.collection.children.link(overlay)
    overlay.hide_render = overlay.hide_viewport = True
    with np.load(folder / "bundles.npz") as data:
        lines = data["xy_mm"]
    z = float(xyz[:, 2].max() + 1) * 0.001
    marks = bpy.data.curves.new("Visible spans", "CURVE")
    marks.dimensions = "3D"
    marks.bevel_depth = 0.00003
    for line in lines:
        spline = marks.splines.new("POLY")
        spline.points.add(1)
        for point, (x, y) in zip(spline.points, line, strict=True):
            point.co = (x * 0.001, y * 0.001, z, 1)
    obj = bpy.data.objects.new("Visible spans (display height only)", marks)
    obj.color = (1.0, 0.22, 0.04, 1)
    overlay.objects.link(obj)
    rig = bpy.data.collections.new("Simulated side lights")
    scene.collection.children.link(rig)
    rig.hide_render = rig.hide_viewport = True
    target = scene.camera.location.copy()
    target.z = 0
    size = scene.camera.data.ortho_scale
    for name, dx, dy in [("Right", 1, 0), ("Top", 0, 1), ("Left", -1, 0), ("Bottom", 0, -1)]:
        lamp = bpy.data.lights.new(name, "AREA")
        lamp.size = 0.3 * size
        lamp.energy = 3.8 * (size / 0.24) ** 2
        light = bpy.data.objects.new(name, lamp)
        rig.objects.link(light)
        light.location = (target.x + size * dx, target.y + size * dy, 0.68 * size)
        light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()
        light.hide_render = name != "Right"


def main() -> None:
    global bpy
    bpy = import_module("bpy")
    source, folder = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    if source.suffix.lower() == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(source))
        (reference,) = scene.objects
        reference.name = "Source reference"
        reference.hide_viewport = reference.hide_render = True
        bpy.ops.file.pack_all()
    with np.load(folder / "stitches.npz", allow_pickle=False) as data:
        arrays = dict(data)
    _layers(scene, arrays)
    _studio(scene, arrays["xyz_mm"])
    if (folder / "bundles.npz").is_file():
        _study(scene, folder, arrays["xyz_mm"])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "stitches.blend"), compress=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
