"""Run with Blender in a second clean process, away from the original textures."""

import sys
from pathlib import Path


def check_wiring(obj):
    (material,) = obj.data.materials
    tree = material.node_tree
    (bsdf,) = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]

    def source(node, name):
        (link,) = node.inputs[name].links
        return link.from_node

    base = source(bsdf, "Base Color")
    separate = source(bsdf, "Roughness")
    normal = source(bsdf, "Normal")
    if normal.type != "NORMAL_MAP" or normal.space != "TANGENT" or source(bsdf, "Metallic") != separate:
        raise ValueError("unexpected shader graph")
    textures = (base, source(separate, "Color"), source(normal, "Color"))
    for texture in textures:
        img = texture.image
        if img.packed_file is None or min(img.size) <= 0:
            raise ValueError("missing embedded image")


def render(bpy, target):
    from mathutils import Vector

    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    (mesh,) = [obj for obj in scene.objects if obj.type == "MESH"]
    check_wiring(mesh)
    bpy.ops.object.camera_add(location=(0, 0, 0.4))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 0.176
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.data.energy = 3
    sun.rotation_euler = Vector((0, -1, -1)).to_track_quat("-Z", "Y").to_euler()
    scene.world = None
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(target)
    bpy.ops.render.render(write_still=True)


def main():
    import bpy

    for path in map(Path, sys.argv[sys.argv.index("--") + 1 :]):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if path.suffix == ".blend":
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        else:
            bpy.ops.import_scene.gltf(filepath=str(path))
        render(bpy, path.with_name(path.name + ".png"))


if __name__ == "__main__":
    main()
