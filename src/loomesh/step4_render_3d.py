"""Step 4: Headless Blender 3D QA renderer for colored embroidery PLY.

Usage:
    blender.exe --background --python step4_render_3d.py -- \
        --ply <colored.ply> --frame <ply_frame.npz> --out <render_3d_check.png>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


# Compact 5x7 uppercase/symbol bitmap font (no PIL dependency inside Blender)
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


try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []

    p = argparse.ArgumentParser(description="Blender headless 3D QA renderer")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", default=None, help="Colored PLY path (default: ArtifactPaths.colored_ply)")
    p.add_argument("--frame", default=None, help="ply_frame.npz path (default: ArtifactPaths.ply_frame)")
    p.add_argument(
        "--out", default=None, help="Output 2x2 PNG path (default: ArtifactPaths.render_3d_check)"
    )
    p.add_argument("--maps", default=None, help="Optional ply_maps.npz path for fallback focus")
    p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"])
    p.add_argument("--samples", type=int, default=24, help="Render samples per panel")
    p.add_argument("--res", default="960x720", help="Per-panel resolution WxH (2x2 output)")
    p.add_argument("--color-space", default="SRGB", choices=["SRGB", "LINEAR"])
    p.add_argument(
        "--decimate-ratio", type=float, default=1.0, help="Optional mesh decimate ratio (0, 1]"
    )
    p.add_argument("--device", default="AUTO", choices=["AUTO", "OPTIX", "CUDA", "CPU"])
    return p.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_node_tree(datablock) -> bpy.types.NodeTree:
    nt = getattr(datablock, "node_tree", None)
    if nt is None:
        datablock.use_nodes = True
        nt = datablock.node_tree
    return nt


def configure_render(engine: str, samples: int, width: int, height: int, device_pref: str) -> str:
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True

    # Neutral accurate sRGB display (avoid AgX desaturation/roll-off on white cloth & silk threads)
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except TypeError:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Gentle neutral ambient world fill so raking shadows stay crisp without crushing colors
    world = bpy.data.worlds.new("QAWorld")
    scene.world = world
    nt = ensure_node_tree(world)
    bg = nt.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.30, 0.31, 0.33, 1.0)
        bg.inputs["Strength"].default_value = 0.55

    active_device = "GPU/EEVEE"
    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transparent_max_bounces = 2
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass

        active_device = "CPU"
        if device_pref != "CPU":
            prefs = bpy.context.preferences.addons["cycles"].preferences
            candidates = [device_pref] if device_pref in ("OPTIX", "CUDA") else ["OPTIX", "CUDA"]
            for ct in candidates:
                try:
                    prefs.compute_device_type = ct
                    prefs.get_devices()
                    matched = [d for d in prefs.devices if d.type == ct]
                    if matched:
                        for d in prefs.devices:
                            d.use = d.type == ct
                        scene.cycles.device = "GPU"
                        active_device = f"GPU/{ct} ({matched[0].name})"
                        break
                except Exception:
                    continue
        if active_device == "CPU":
            scene.cycles.device = "CPU"
    else:
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = False

    return active_device


def import_colored_ply(ply_path: Path, color_space: str, decimate_ratio: float) -> bpy.types.Object:
    t0 = time.perf_counter()
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(
        filepath=str(ply_path),
        forward_axis="Y",
        up_axis="Z",
        import_colors=color_space,
        import_attributes=True,
    )
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not added:
        raise RuntimeError(f"No mesh imported from {ply_path}")
    obj = added[0]
    mesh = obj.data
    print(
        f"[import] {ply_path.name}: {len(mesh.vertices):,} verts, {len(mesh.polygons):,} faces ({time.perf_counter() - t0:.2f}s)"
    )

    if 0.0 < decimate_ratio < 1.0:
        t1 = time.perf_counter()
        mod = obj.modifiers.new(name="DecimatePreview", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = decimate_ratio
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        print(
            f"[decimate] ratio={decimate_ratio:.3f} -> {len(obj.data.vertices):,} verts, {len(obj.data.polygons):,} faces ({time.perf_counter() - t1:.2f}s)"
        )

    return obj


def align_to_frame(obj: bpy.types.Object, frame_path: Path) -> dict[str, float]:
    frame = np.load(str(frame_path))
    origin = frame["origin"].astype(np.float64)
    basis = frame["basis"].astype(np.float64)  # rows = [PC1, PC2, PC3], det=+1
    t = -(basis @ origin)
    mat = Matrix(
        (
            (basis[0, 0], basis[0, 1], basis[0, 2], t[0]),
            (basis[1, 0], basis[1, 1], basis[1, 2], t[1]),
            (basis[2, 0], basis[2, 1], basis[2, 2], t[2]),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    obj.matrix_world = mat
    return {
        "u_min": float(frame["u_min"]),
        "u_max": float(frame["u_max"]),
        "v_min": float(frame["v_min"]),
        "v_max": float(frame["v_max"]),
        "mm_per_px": float(frame["mm_per_px"]),
    }


def setup_material(obj: bpy.types.Object) -> str | None:
    mesh = obj.data
    attr_name = None
    if len(mesh.color_attributes) > 0:
        names = [a.name for a in mesh.color_attributes]
        attr_name = "Col" if "Col" in names else names[0]
        attr = mesh.color_attributes[attr_name]
        print(
            f"[color_attr] using '{attr_name}' (all={names}, domain={attr.domain}, type={attr.data_type})"
        )
    else:
        print("[color_attr] WARNING: no color attributes found; using fallback neutral white")

    mat = bpy.data.materials.new("EmbroideryVertexColor")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (400, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.30
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.12

    if attr_name is not None:
        attr_node = nt.nodes.new("ShaderNodeAttribute")
        attr_node.location = (-220, 0)
        attr_node.attribute_name = attr_name
        nt.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.78, 0.78, 0.78, 1.0)

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    mesh.materials.clear()
    mesh.materials.append(mat)
    return attr_name


def smooth_2d_box(arr: np.ndarray, radius: int = 1) -> np.ndarray:
    """Pure-numpy box smoothing for 2D density histogram."""
    if radius <= 0:
        return arr
    padded = np.pad(arr, radius, mode="constant", constant_values=0.0)
    out = np.zeros_like(arr, dtype=np.float64)
    k = 2 * radius + 1
    for dy in range(k):
        for dx in range(k):
            out += padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return out / (k * k)


def refine_centroid(
    col_pts: np.ndarray, cx: float, cy: float, radius: float, z_fallback: float
) -> Vector:
    near = np.hypot(col_pts[:, 0] - cx, col_pts[:, 1] - cy) <= radius
    if int(near.sum()) >= 5:
        sub = col_pts[near]
        return Vector(
            (float(np.mean(sub[:, 0])), float(np.mean(sub[:, 1])), float(np.median(sub[:, 2])))
        )
    return Vector((float(cx), float(cy), z_fallback))


def find_view_targets(
    obj: bpy.types.Object,
    attr_name: str | None,
    bounds: dict[str, float],
    maps_path: Path | None,
) -> dict[str, tuple[Vector, float]]:
    """Return XY-aligned targets for overview, flower center, and secondary stem/leaf cluster."""
    u_min, u_max = bounds["u_min"], bounds["u_max"]
    v_min, v_max = bounds["v_min"], bounds["v_max"]
    mesh = obj.data
    n_verts = len(mesh.vertices)
    stride = max(1, n_verts // 200_000)

    co_buf = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co_buf)
    co_local = co_buf.reshape(n_verts, 3)[::stride]

    mat_np = np.array(obj.matrix_world, dtype=np.float32)
    pts = co_local @ mat_np[:3, :3].T + mat_np[:3, 3]
    z_med = float(np.median(pts[:, 2]))

    pu_lo, pu_hi = np.percentile(pts[:, 0], [0.5, 99.5])
    pv_lo, pv_hi = np.percentile(pts[:, 1], [0.5, 99.5])
    u_span = max(float(pu_hi - pu_lo), 10.0)
    v_span = max(float(pv_hi - pv_lo), 10.0)
    cloth_center = Vector((0.5 * float(pu_lo + pu_hi), 0.5 * float(pv_lo + pv_hi), z_med))

    flower_pt = cloth_center.copy()
    sec_pt = Vector((cloth_center.x + 0.12 * u_span, cloth_center.y + 0.22 * v_span, z_med))
    used_source = "cloth_default"

    col_pts = None
    if attr_name is not None:
        attr = mesh.color_attributes[attr_name]
        if attr.domain == "POINT" and len(attr.data) == n_verts:
            cbuf = np.empty(n_verts * 4, dtype=np.float32)
            attr.data.foreach_get("color", cbuf)
            rgb = cbuf.reshape(n_verts, 4)[::stride, :3]
            chroma = np.max(rgb, axis=1) - np.min(rgb, axis=1)
            thr = max(0.06, float(np.percentile(chroma, 95)))
            mask = chroma >= thr
            if int(mask.sum()) >= 50:
                col_pts = pts[mask]
                used_source = f"vertex_chroma(thr={thr:.3f}, n={int(mask.sum())})"
        elif attr.domain == "CORNER" and len(mesh.loops) > 0:
            n_loops = len(mesh.loops)
            l_stride = max(1, n_loops // 200_000)
            vidx_buf = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", vidx_buf)
            vidx_s = vidx_buf[::l_stride]
            cbuf = np.empty(n_loops * 4, dtype=np.float32)
            attr.data.foreach_get("color", cbuf)
            rgb = cbuf.reshape(n_loops, 4)[::l_stride, :3]
            chroma = np.max(rgb, axis=1) - np.min(rgb, axis=1)
            thr = max(0.06, float(np.percentile(chroma, 95)))
            mask = chroma >= thr
            if int(mask.sum()) >= 50:
                sel_co = co_buf.reshape(n_verts, 3)[vidx_s[mask]]
                col_pts = sel_co @ mat_np[:3, :3].T + mat_np[:3, 3]
                used_source = f"corner_chroma(thr={thr:.3f}, n={int(mask.sum())})"

    if col_pts is None and maps_path is not None and maps_path.exists():
        m = np.load(str(maps_path))
        feat = m["ply_feat"]
        inner = m["inner_mask"]
        thr = float(np.nanpercentile(feat[inner], 97))
        ys, xs = np.where(inner & (feat >= thr))
        if len(ys) >= 50:
            us = u_min + xs * bounds["mm_per_px"]
            vs = v_min + ys * bounds["mm_per_px"]
            col_pts = np.stack([us, vs, np.full_like(us, z_med)], axis=1)
            used_source = f"ply_maps(thr={thr:.3f}, n={len(ys)})"

    if col_pts is not None:
        cu_lo, cu_hi = float(col_pts[:, 0].min()), float(col_pts[:, 0].max())
        cv_lo, cv_hi = float(col_pts[:, 1].min()), float(col_pts[:, 1].max())
        bins = 24
        hist, xe, ye = np.histogram2d(
            col_pts[:, 0],
            col_pts[:, 1],
            bins=bins,
            range=[[cu_lo, cu_hi + 1e-3], [cv_lo, cv_hi + 1e-3]],
        )
        hist_s = smooth_2d_box(hist, radius=2)
        bi, bj = np.unravel_index(int(np.argmax(hist_s)), hist_s.shape)
        fx_raw = 0.5 * (xe[bi] + xe[bi + 1])
        fy_raw = 0.5 * (ye[bj] + ye[bj + 1])
        refine_r = max(0.11 * max(u_span, v_span), 14.0)
        flower_pt = refine_centroid(col_pts, fx_raw, fy_raw, refine_r, z_med)

        # Secondary target: well-separated cluster favoring upper stem+bud or right leaf
        min_sep = max(0.20 * max(u_span, v_span), 30.0)
        centers = np.stack(
            [
                0.5 * (xe[:-1] + xe[1:])[:, None].repeat(bins, axis=1),
                0.5 * (ye[:-1] + ye[1:])[None, :].repeat(bins, axis=0),
            ],
            axis=-1,
        )
        dists = np.hypot(centers[:, :, 0] - flower_pt.x, centers[:, :, 1] - flower_pt.y)
        nz = hist[hist > 0]
        cand_mask = (hist >= max(2.0, float(np.percentile(nz, 40)))) & (dists >= min_sep)
        if np.any(cand_mask):
            ny = (centers[:, :, 1] - cv_lo) / max(cv_hi - cv_lo, 1.0)
            nx = (centers[:, :, 0] - cu_lo) / max(cu_hi - cu_lo, 1.0)
            score = np.where(cand_mask, hist_s * (0.5 + 0.7 * ny + 0.3 * nx), -1.0)
            si, sj = np.unravel_index(int(np.argmax(score)), score.shape)
            sx_raw = float(centers[si, sj, 0])
            sy_raw = float(centers[si, sj, 1])
            sec_pt = refine_centroid(
                col_pts, sx_raw, sy_raw, max(0.08 * max(u_span, v_span), 10.0), z_med
            )
        else:
            top_idx = int(np.argmax(col_pts[:, 1]))
            sec_pt = Vector(
                (float(col_pts[top_idx, 0]), float(col_pts[top_idx, 1]), float(col_pts[top_idx, 2]))
            )

    print(
        f"[targets] source={used_source} | cloth_span=({u_span:.1f}x{v_span:.1f}mm) "
        f"| flower=({flower_pt.x:.1f},{flower_pt.y:.1f},{flower_pt.z:.1f}) "
        f"| secondary=({sec_pt.x:.1f},{sec_pt.y:.1f},{sec_pt.z:.1f})"
    )
    diag = float(np.hypot(u_span, v_span))
    return {
        "cloth": (cloth_center, max(u_span, v_span)),
        "cloth_dims": (Vector((u_span, v_span, z_med)), diag),
        "flower": (flower_pt, max(0.24 * max(u_span, v_span), 46.0)),
        "secondary": (sec_pt, max(0.24 * max(u_span, v_span), 46.0)),
    }


def make_camera(
    name: str, loc: Vector, target: Vector, ortho_scale: float | None = None, lens: float = 50.0
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name)
    cam_data.clip_start = 1.0
    cam_data.clip_end = 10000.0
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = loc
    cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    return cam_obj


def add_area_light(
    name: str, loc: Vector, target: Vector, energy: float, size: float, color=(1.0, 1.0, 1.0)
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    return lo


def add_sun_light(
    name: str, direction_from: Vector, energy: float, angle_deg: float = 6.0, color=(1.0, 0.985, 0.96)
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="SUN")
    ld.energy = energy
    ld.angle = float(np.deg2rad(angle_deg))
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = Vector((0.0, 0.0, 500.0))
    lo.rotation_euler = (-direction_from.normalized()).to_track_quat("-Z", "Y").to_euler()
    return lo


def clear_lights() -> None:
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)


def set_lighting_soft(center: Vector, span: float) -> None:
    """Bright neutral studio illumination so white cloth stays clean off-white without clipping."""
    clear_lights()
    dist = span * 1.4
    # Gentle high sun gives even crispness across the entire cloth
    add_sun_light(
        "SoftSun", Vector((-0.35, -0.30, 0.89)), energy=0.75, angle_deg=35.0, color=(1.0, 0.99, 0.98)
    )
    # Broad balanced key + fill area lights scaled to mm units (4*pi*d^2 compensation)
    add_area_light(
        "SoftKey",
        center + Vector((-0.50 * span, -0.40 * span, dist)),
        center,
        energy=5.2 * (dist**2),
        size=span * 1.6,
        color=(1.0, 0.99, 0.97),
    )
    add_area_light(
        "SoftFill",
        center + Vector((0.55 * span, 0.45 * span, dist * 1.1)),
        center,
        energy=3.2 * (dist**2),
        size=span * 1.8,
        color=(0.95, 0.97, 1.0),
    )


def set_lighting_raking(
    target: Vector,
    span: float,
    sun_az_deg: float,
    sun_el_deg: float,
    sun_energy: float = 3.8,
    fill_factor: float = 7.5,
) -> None:
    """Low-angle directional cross-light + cool soft fill to highlight stitch relief and true thread hue."""
    clear_lights()
    az = np.deg2rad(sun_az_deg)
    el = np.deg2rad(sun_el_deg)
    sun_from = Vector((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    add_sun_light("RakeSun", sun_from, energy=sun_energy, angle_deg=5.0, color=(1.0, 0.975, 0.94))

    fill_az = az + np.pi * 0.85
    fdist = max(span * 1.6, 120.0)
    fill_loc = target + Vector(
        (np.cos(fill_az) * fdist * 0.65, np.sin(fill_az) * fdist * 0.65, fdist * 0.90)
    )
    add_area_light(
        "RakeFill",
        fill_loc,
        target,
        energy=fill_factor * (fdist**2),
        size=max(span * 1.6, 160.0),
        color=(0.93, 0.96, 1.0),
    )


def draw_label(img_rgb: np.ndarray, text: str) -> np.ndarray:
    """Draw a clean semi-transparent dark top-left label bar with bitmap text."""
    h, w, _ = img_rgb.shape
    scale = max(2, min(4, w // 420))
    text_u = text.upper()
    pad_x, pad_y = 12, 8
    char_w = 6 * scale
    box_w = min(w - 16, pad_x * 2 + len(text_u) * char_w)
    box_h = 7 * scale + pad_y * 2
    x0, y0 = 10, 10
    img_rgb[y0 : y0 + box_h, x0 : x0 + box_w] = (
        img_rgb[y0 : y0 + box_h, x0 : x0 + box_w].astype(np.float32) * 0.32
    ).astype(np.uint8)

    cx, cy = x0 + pad_x, y0 + pad_y
    for ch in text_u:
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    py, px = cy + ry * scale, cx + rx * scale
                    if py + scale <= h and px + scale <= w:
                        img_rgb[py : py + scale, px : px + scale] = (255, 240, 195)
        cx += char_w
    return img_rgb


def stitch_2x2(panel_paths: list[tuple[Path, str]], out_path: Path, pw: int, ph: int) -> None:
    canvas = np.zeros((ph * 2, pw * 2, 3), dtype=np.uint8)
    for idx, (pp, label) in enumerate(panel_paths):
        im = bpy.data.images.load(str(pp))
        buf = np.empty(pw * ph * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        bpy.data.images.remove(im)
        rgba = buf.reshape(ph, pw, 4)
        rgb = np.clip(rgba[::-1, :, :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8).copy()
        rgb = draw_label(rgb, label)
        r, c = divmod(idx, 2)
        canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = rgb

    out_rgba = np.ones((ph * 2, pw * 2, 4), dtype=np.float32)
    out_rgba[:, :, :3] = canvas[::-1].astype(np.float32) / 255.0
    out_img = bpy.data.images.new("QA_2x2", width=pw * 2, height=ph * 2, alpha=False)
    out_img.pixels.foreach_set(out_rgba.ravel())
    out_img.filepath_raw = str(out_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def main() -> None:
    global bpy, Matrix, Vector
    import bpy
    from mathutils import Matrix, Vector

    t_total = time.perf_counter()
    args = parse_args()
    ap = ArtifactPaths(args.artifact_dir)
    ply_path = Path(args.ply) if args.ply else ap.colored_ply
    frame_path = Path(args.frame) if args.frame else ap.ply_frame
    out_path = Path(args.out) if args.out else ap.render_3d_check
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pw, ph = (int(x) for x in args.res.lower().split("x"))
    maps_path = Path(args.maps) if args.maps else (frame_path.parent / "ply_maps.npz")

    clear_scene()
    dev = configure_render(args.engine, args.samples, pw, ph, args.device)
    print(f"[init] engine={args.engine} device={dev} samples={args.samples} panel={pw}x{ph}")

    obj = import_colored_ply(ply_path, args.color_space, args.decimate_ratio)
    bounds = align_to_frame(obj, frame_path)
    attr_name = setup_material(obj)
    targets = find_view_targets(obj, attr_name, bounds, maps_path)

    cloth_c, cloth_span = targets["cloth"]
    dims, _ = targets["cloth_dims"]
    u_span, v_span = dims.x, dims.y
    flower_c, flower_w = targets["flower"]
    sec_c, sec_w = targets["secondary"]

    aspect = pw / ph
    ortho_scale = max(u_span, v_span * aspect) * 1.12
    cam1 = make_camera(
        "Cam1_TopOrtho", cloth_c + Vector((0.0, 0.0, cloth_span * 1.8)), cloth_c, ortho_scale=ortho_scale
    )

    d2 = cloth_span * 1.38
    cam2 = make_camera(
        "Cam2_Oblique45", cloth_c + Vector((0.18 * d2, -0.70 * d2, 0.70 * d2)), cloth_c, lens=45.0
    )

    d3 = flower_w * 1.90
    cam3 = make_camera(
        "Cam3_FlowerClose", flower_c + Vector((-0.26 * d3, -0.66 * d3, 0.64 * d3)), flower_c, lens=55.0
    )

    d4 = sec_w * 1.90
    cam4 = make_camera(
        "Cam4_DetailClose", sec_c + Vector((0.28 * d4, -0.62 * d4, 0.66 * d4)), sec_c, lens=55.0
    )

    shots = [
        ("1. TOP ORTHO (SOFT)", cam1, lambda: set_lighting_soft(cloth_c, cloth_span)),
        (
            "2. 45 DEG OBLIQUE (FOLDS)",
            cam2,
            lambda: set_lighting_raking(
                cloth_c, cloth_span, sun_az_deg=18.0, sun_el_deg=20.0, sun_energy=3.2, fill_factor=5.5
            ),
        ),
        (
            "3. FLOWER CENTER (RAKE LIGHT)",
            cam3,
            lambda: set_lighting_raking(
                flower_c, flower_w, sun_az_deg=12.0, sun_el_deg=16.0, sun_energy=4.2, fill_factor=6.5
            ),
        ),
        (
            "4. STEM/LEAF DETAIL (RAKE)",
            cam4,
            lambda: set_lighting_raking(
                sec_c, sec_w, sun_az_deg=155.0, sun_el_deg=17.0, sun_energy=4.2, fill_factor=6.5
            ),
        ),
    ]

    scene = bpy.context.scene
    panel_paths: list[tuple[Path, str]] = []
    with tempfile.TemporaryDirectory(prefix="loomesh_qa_") as tmpdir:
        for i, (label, cam, setup_lights) in enumerate(shots):
            t_r = time.perf_counter()
            setup_lights()
            scene.camera = cam
            out_tile = Path(tmpdir) / f"tile_{i}.png"
            scene.render.filepath = str(out_tile)
            bpy.ops.render.render(write_still=True)
            print(f"[render] {label} -> {time.perf_counter() - t_r:.2f}s")
            panel_paths.append((out_tile, label))

        t_s = time.perf_counter()
        stitch_2x2(panel_paths, out_path, pw, ph)
        print(f"[stitch] {out_path} ({pw * 2}x{ph * 2}) ({time.perf_counter() - t_s:.2f}s)")

    print(f"TOTAL_ELAPSED: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
