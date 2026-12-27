"""Blender-only PBR export, clean re-import and four-view visual verification."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import time
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

# Blender executes --python by filename, outside the installed package.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from loomesh.applications.cycles import select_device
from loomesh.applications.options import add_display_options
from loomesh.core.assets.validation import verify_import
from loomesh.workflows.paths import ArtifactPaths

bpy: Any
Vector: Any


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Export and verify a PBR mesh in Blender")
    p.add_argument("--flat", action="store_true", help="Use the flattened mesh and normal map")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, help="Original scan used for naming")
    add_display_options(p)
    return p.parse_args(argv)


# Compact 5x7 bitmap font (no PIL dependency inside Blender)
FONT_5X7: dict[str, list[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00110", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
}


def _draw_text(
    img: np.ndarray, text: str, x0: int, y0: int, scale: int, color: tuple[float, float, float]
) -> None:
    h, w, _ = img.shape
    cx = x0
    col = np.array(color, dtype=np.float32)
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                x, y = cx + gx * scale, y0 + gy * scale
                if bit == "1" and 0 <= x < w and 0 <= y < h:
                    img[y : y + scale, x : x + scale] = col
        cx += 6 * scale


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _clear_lights_and_cameras() -> None:
    for obj in list(bpy.data.objects):
        if obj.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (bpy.data.lights, bpy.data.cameras):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def _build_surface_object(
    name: str, mesh_path: Path, albedo_path: Path, rough_path: Path, normal_path: Path
) -> Any:
    data = np.load(mesh_path)
    verts = data["vertices"].astype(np.float32)
    faces = data["faces"].astype(np.int32)
    uvs = data["uvs"].astype(np.float32)

    mesh = bpy.data.meshes.new(name + "Mesh")
    n_verts = len(verts)
    n_faces = len(faces)
    n_loops = n_faces * 3

    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", verts.ravel())

    mesh.loops.add(n_loops)
    mesh.loops.foreach_set("vertex_index", faces.ravel())

    mesh.polygons.add(n_faces)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_loops, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_faces, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_faces, dtype=bool))

    # Create UVMap using exact per-loop UVs
    uv_layer = mesh.uv_layers.new(name="UVMap")
    loop_uvs = uvs[faces.ravel()]
    uv_layer.data.foreach_set("uv", loop_uvs.ravel())

    mesh.update(calc_edges=True)
    mesh.validate(clean_customdata=False)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    obj.data.materials.append(_pbr_material(name, albedo_path, rough_path, normal_path))
    return obj


def _pbr_material(name, albedo_path, rough_path, normal_path):
    # Create standard PBR Principled BSDF material (glTF-native node graph)
    mat = bpy.data.materials.new(name + "Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Albedo (sRGB) -> Base Color
    img_albedo = bpy.data.images.load(str(albedo_path), check_existing=False)
    img_albedo.colorspace_settings.name = "sRGB"
    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.image = img_albedo
    tex_albedo.location = (-360, 260)
    nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    # MetallicRoughness (Non-Color, R=0, G=Roughness, B=0) -> Separate Color -> Roughness / Metallic
    img_rough = bpy.data.images.load(str(rough_path), check_existing=False)
    img_rough.colorspace_settings.name = "Non-Color"
    tex_rough = nt.nodes.new("ShaderNodeTexImage")
    tex_rough.image = img_rough
    tex_rough.location = (-460, -20)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.mode = "RGB"
    sep.location = (-140, -20)
    nt.links.new(tex_rough.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    # Normal Map (Non-Color, Tangent Space, OpenGL +Y)
    img_norm = bpy.data.images.load(str(normal_path), check_existing=False)
    img_norm.colorspace_settings.name = "Non-Color"
    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.image = img_norm
    tex_norm.location = (-460, -320)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = 1.0
    nmap.location = (-140, -320)
    nt.links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _setup_scene_camera(target: Any, loc: Any, lens_mm: float = 55.0) -> Any:
    cd = bpy.data.cameras.new("QACam")
    cd.lens = lens_mm
    cd.clip_start = 0.002
    cd.clip_end = 10.0
    cam = bpy.data.objects.new("QACam", cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def _add_sun(
    name: str, direction_from: Any, energy: float, angle_deg: float, color=(1.0, 0.99, 0.97)
) -> Any:
    ld = bpy.data.lights.new(name, type="SUN")
    ld.energy = energy
    ld.angle = float(np.deg2rad(angle_deg))
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.rotation_euler = (-direction_from.normalized()).to_track_quat("-Z", "Y").to_euler()
    return lo


def _configure_cycles(width: int, height: int, samples: int = 32) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True

    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except TypeError:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("QAWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.30, 0.31, 0.33, 1.0)
        bg.inputs["Strength"].default_value = 0.55

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_denoising = True
    with contextlib.suppress(Exception):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"

    return select_device(bpy.context)


def _render_panel(
    label: str, target: Any, loc: Any, lens_mm: float, light_fn, tmp_dir: Path, idx: int
) -> np.ndarray:
    _clear_lights_and_cameras()
    _setup_scene_camera(target, loc, lens_mm=lens_mm)
    light_fn()
    out_p = tmp_dir / f"panel_{idx}.png"
    bpy.context.scene.render.filepath = str(out_p)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt = time.perf_counter() - t0
    print(f"[Render] Panel {idx} ({label}) done in {dt:.2f}s", flush=True)

    img = bpy.data.images.load(str(out_p), check_existing=False)
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    # Blender image pixels are bottom-up -> flip vertically
    rgb = np.flipud(arr.reshape(h, w, 4)[..., :3]).copy()
    return rgb


def _set_lighting_soft():
    _add_sun(
        "SoftKey", Vector((-0.35, -0.35, 0.87)), energy=1.65, angle_deg=32.0, color=(1.0, 0.99, 0.98)
    )
    _add_sun(
        "SoftFill", Vector((0.55, 0.35, 0.75)), energy=0.55, angle_deg=55.0, color=(0.95, 0.97, 1.0)
    )


def _set_lighting_oblique():
    # Directional 32 deg elevation to show macro cloth folds nicely
    _add_sun(
        "ObliqueKey", Vector((-0.68, -0.52, 0.52)), energy=2.5, angle_deg=8.0, color=(1.0, 0.98, 0.95)
    )
    _add_sun(
        "ObliqueFill", Vector((0.50, 0.50, 0.71)), energy=0.45, angle_deg=45.0, color=(0.90, 0.94, 1.0)
    )


def _set_lighting_oblique_strong():
    # Strong raking side light (20 deg elevation) so flatness of cloth + raised silk embroidery are unmistakably clear
    _add_sun(
        "ObliqueKey", Vector((-0.78, -0.52, 0.34)), energy=3.4, angle_deg=4.5, color=(1.0, 0.98, 0.94)
    )
    _add_sun(
        "ObliqueFill", Vector((0.55, 0.45, 0.70)), energy=0.45, angle_deg=50.0, color=(0.91, 0.95, 1.0)
    )


def _set_lighting_rake(az_deg: float, el_deg: float, energy: float = 4.0):
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    d = Vector((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    _add_sun("RakeSun", d, energy=energy, angle_deg=4.5, color=(1.0, 0.975, 0.94))
    # Gentle cool opposite fill so threads keep vivid true colors
    df = Vector((-d.x, -d.y, 0.85))
    _add_sun("CoolFill", df, energy=0.52, angle_deg=50.0, color=(0.92, 0.96, 1.0))


def _inspect_imported_scene() -> dict:
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("Re-imported GLB contains NO mesh objects!")
    obj = meshes[0]
    m = obj.data
    deps = bpy.context.evaluated_depsgraph_get()
    oe = obj.evaluated_get(deps)
    corners = [oe.matrix_world @ Vector(c) for c in oe.bound_box]
    bmin = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
    bmax = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
    bsize = bmax - bmin

    mat_info = []
    for mat in m.materials:
        if mat is None or not mat.use_nodes:
            mat_info.append({"name": str(mat), "nodes": []})
            continue
        imgs = []
        nodes = []
        for n in mat.node_tree.nodes:
            nodes.append(n.type)
            if n.type == "TEX_IMAGE" and n.image is not None:
                imgs.append(
                    {
                        "name": n.image.name,
                        "size": list(n.image.size),
                        "colorspace": n.image.colorspace_settings.name,
                        "packed": n.image.packed_file is not None,
                    }
                )
        mat_info.append({"name": mat.name, "nodes": nodes, "images": imgs})

    info = {
        "mesh_count": len(meshes),
        "obj_name": obj.name,
        "verts": len(m.vertices),
        "faces": len(m.polygons),
        "uv_layers": [uv.name for uv in m.uv_layers],
        "has_custom_normals": m.has_custom_normals,
        "bbox_min_m": [round(float(x), 5) for x in bmin],
        "bbox_max_m": [round(float(x), 5) for x in bmax],
        "bbox_size_m": [round(float(x), 5) for x in bsize],
        "materials": mat_info,
    }
    print(f"[Verify GLB] {json.dumps(info, indent=2)}", flush=True)
    return info


def main() -> None:
    """Run inside Blender. The raw and flattened variants share one exporter."""
    global bpy, Vector
    bpy = import_module("bpy")
    Vector = import_module("mathutils").Vector
    args = _parse_args()
    flat = args.flat
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    glb = ap.flattened_glb if flat else ap.glb
    blend = ap.flattened_blend if flat else ap.blend
    render_path = ap.flattened_glb_render_check if flat else ap.glb_render_check
    report_path = ap.flattened_glb_verify_report if flat else ap.glb_verify_report
    t_all = time.perf_counter()
    meta = json.loads((ap.assets_meta_flat if flat else ap.assets_meta).read_bytes())
    _clear_scene()
    obj = _build_surface_object(
        "SuzhouEmbroideryFlat" if flat else "SuzhouEmbroidery",
        ap.mesh_data_flat if flat else ap.mesh_data,
        *ap.pbr_textures(flat, args.denoise_cloth, args.deshadow),
    )
    # Set up nice default camera + soft sun in the saved .blend file so double-clicking looks great immediately
    center = Vector((0.0, 0.0, 0.0))
    bsize = Vector(meta["bbox_size_m"])
    span = max(bsize.x, bsize.y)
    _setup_scene_camera(center, Vector((0.0, -span * 0.02, span * 1.45)), lens_mm=50.0)
    _set_lighting_soft()

    dt_exp, dt_blend, dt_imp = _export_and_reload(obj, glb, blend)
    glb_bytes = glb.stat().st_size
    blend_bytes = blend.stat().st_size
    verify_info = _inspect_imported_scene()
    verify_import(verify_info, meta)
    dev = _configure_cycles(width=960, height=720, samples=32)
    panels = _render_views(meta, verify_info, flat)
    _write_sheet(panels, verify_info, flat, render_path)

    total_dt = time.perf_counter() - t_all
    report = {
        "glb_path": str(glb),
        "glb_bytes": glb_bytes,
        "glb_mb": round(glb_bytes / 1024 / 1024, 2),
        "blend_path": str(blend),
        "blend_bytes": blend_bytes,
        "blend_mb": round(blend_bytes / 1024 / 1024, 2),
        "render_path": str(render_path),
        "device": dev,
        "export_sec": round(dt_exp, 2),
        "save_blend_sec": round(dt_blend, 2),
        "reimport_sec": round(dt_imp, 2),
        "total_sec": round(total_dt, 2),
        "verify_info": verify_info,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Total Blender pipeline elapsed: {total_dt:.2f}s | saved {render_path}", flush=True)


def _export_and_reload(obj, glb, blend):
    # 2. Export standard GLB
    t_exp = time.perf_counter()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.export_scene.gltf(
        filepath=str(glb),
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_yup=True,
        export_apply=True,
    )
    dt_exp = time.perf_counter() - t_exp

    # 3. Pack all textures & save self-contained .blend
    t_blend = time.perf_counter()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    dt_blend = time.perf_counter() - t_blend

    # 4. CRITICAL CLOSED-LOOP CHECK: Clear scene -> Re-import GLB
    t_imp = time.perf_counter()
    _clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb))
    dt_imp = time.perf_counter() - t_imp
    print(f"[Re-import GLB] Done in {dt_imp:.2f}s", flush=True)
    return dt_exp, dt_blend, dt_imp


def _render_views(meta, verify_info, flat):
    bmin = Vector(verify_info["bbox_min_m"])
    bmax = Vector(verify_info["bbox_max_m"])
    bcenter = 0.5 * (bmin + bmax)
    bdim = bmax - bmin
    max_xy = max(bdim.x, bdim.y)

    # ROI centers are invariant because object was exported & re-imported centered at origin
    roi_motif = Vector(meta["roi_motif_m"])
    roi_detail = Vector(meta["roi_detail_m"])

    # Use world Z-up camera positions (note: Blender glTF importer restores Z-up automatically!)
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        p1 = _render_panel(
            "1. FLAT GLB TOP OVERVIEW" if flat else "1. TOP OVERVIEW (RE-IMPORTED GLB)",
            bcenter,
            bcenter + Vector((0.0, 0.0, max_xy * 1.48)),
            lens_mm=50.0,
            light_fn=_set_lighting_soft,
            tmp_dir=tmp_dir,
            idx=1,
        )
        p2 = _render_panel(
            "2. FLAT GLB 45-DEG OBLIQUE (STRONG SIDE LIGHT)"
            if flat
            else "2. 45-DEG OBLIQUE (CLOTH FOLDS)",
            bcenter,
            bcenter + Vector((0.0, -max_xy * 1.08, max_xy * 1.02)),
            lens_mm=50.0,
            light_fn=_set_lighting_oblique_strong if flat else _set_lighting_oblique,
            tmp_dir=tmp_dir,
            idx=2,
        )
        p3 = _render_panel(
            "3. MAIN MOTIF (RAKE L+UP)",
            roi_motif,
            roi_motif + Vector((0.0, -0.025, 0.115)),
            lens_mm=65.0,
            light_fn=lambda: _set_lighting_rake(az_deg=145.0, el_deg=16.0, energy=4.2),
            tmp_dir=tmp_dir,
            idx=3,
        )
        p4 = _render_panel(
            "4. FINE DETAIL (RAKE L+UP)",
            roi_detail,
            roi_detail + Vector((0.0, -0.025, 0.110)),
            lens_mm=65.0,
            light_fn=lambda: _set_lighting_rake(az_deg=145.0, el_deg=16.0, energy=4.2),
            tmp_dir=tmp_dir,
            idx=4,
        )

    return p1, p2, p3, p4


def _write_sheet(panels, verify_info, flat, render_path):
    p1, p2, p3, p4 = panels
    title = "FLAT GLB" if flat else "GLB"
    # Assemble 2x2 QA sheet with crisp headers
    ph, pw, _ = p1.shape
    hdr_h, gap = 38, 10
    sheet_w = pw * 2 + gap
    sheet_h = (ph + hdr_h) * 2 + gap
    sheet = np.full((sheet_h, sheet_w, 3), 0.09, dtype=np.float32)

    panels = [
        (p1, 0, 0, f"1. {title} TOP OVERVIEW ({verify_info['verts']}V {verify_info['faces']}F)"),
        (
            p2,
            pw + gap,
            0,
            "2. FLAT GLB 45-DEG OBLIQUE (NO WRINKLES - SILK RELIEF)"
            if flat
            else "2. GLB 45-DEG OBLIQUE (FOLDS + SILK GLOSS)",
        ),
        (p3, 0, ph + hdr_h + gap, "3. MAIN MOTIF (RAKE AZ145 EL16 - FROM LEFT-TOP)"),
        (p4, pw + gap, ph + hdr_h + gap, "4. DETAIL ROI (RAKE AZ145 EL16 - FROM LEFT-TOP)"),
    ]
    for arr, ox, oy, label in panels:
        sheet[oy + hdr_h : oy + hdr_h + ph, ox : ox + pw] = np.clip(arr, 0.0, 1.0)
        _draw_text(sheet, label, ox + 12, oy + 11, scale=2, color=(0.95, 0.95, 0.92))

    # Save via Blender image API
    out_img = bpy.data.images.new(
        "FlatQASheet" if flat else "QASheet", width=sheet_w, height=sheet_h, alpha=False
    )
    rgba = np.ones((sheet_h, sheet_w, 4), dtype=np.float32)
    rgba[..., :3] = np.flipud(sheet)
    out_img.pixels.foreach_set(rgba.ravel())
    out_img.filepath_raw = str(render_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


if __name__ == "__main__":
    main()
