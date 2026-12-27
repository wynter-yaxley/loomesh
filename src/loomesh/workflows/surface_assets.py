"""Build common color textures and per-surface meshes from the scan alignment."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from loomesh.core.assets.mesh import (
    build_surface_mesh,
)
from loomesh.core.assets.normals import (
    ScanNormals,
    bake_tangent_normals,
    normal_statistics,
    resolve_normals,
)
from loomesh.core.assets.textures import ALBEDO_SCALE, bake_albedo, bake_roughness
from loomesh.core.geometry import project_grid, project_normals
from loomesh.core.io_ply import vertex_layout
from loomesh.core.raster import CHUNK_SIZE, ScanAccumulator
from loomesh.core.surface.cloth import EMB_THRESH
from loomesh.workflows.aligned_scan import prepare_aligned_scan
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_mesh import save_surface_mesh
from loomesh.workflows.textures import read_texture, write_texture


def _write_albedo(ap, valid, dx, dy, transform, response, feature_valid):
    image = read_texture(ap.dng_srgb)
    rgb, mask, measured = bake_albedo(image, valid, dx, dy, transform)
    write_texture(ap.albedo_png, rgb)
    np.savez_compressed(
        ap.texture_validity,
        albedo=mask & measured,
        feature=valid & feature_valid,
        embroidery=(response > EMB_THRESH) & valid & feature_valid,
        invalid_albedo=int((mask & ~measured).sum()),
        invalid_feature=int((valid & ~feature_valid).sum()),
    )


def read_scan_normals(path: Path, frame: dict, grid_h: int, grid_w: int) -> ScanNormals:
    """Stream original full-density normals without modifying the scan."""
    count, dtype, offset = vertex_layout(path)
    vertices = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))
    grid = ScanAccumulator((grid_h, grid_w))
    for start in range(0, count, CHUNK_SIZE):
        chunk = vertices[start : start + CHUNK_SIZE]
        grid.add(*project_grid(chunk, frame), *project_normals(chunk, frame["basis"]))
    return resolve_normals(grid)


def _write_preview(ap, normal_rgb, regions, stats):
    box_main, box_detail = regions
    cloth_rgb_mean = stats["cloth_normal_rgb_mean"]
    cloth_rgb_std = stats["cloth_normal_rgb_std"]
    emb_tilt_p95 = stats["emb_tilt_p95"]
    prev_full = cv2.resize(normal_rgb, (1026, 934), interpolation=cv2.INTER_AREA)
    mx0, my0, mx1, my1 = box_main
    dx0_b, dy0_b, dx1_b, dy1_b = box_detail
    zoom_main = cv2.resize(normal_rgb[my0:my1, mx0:mx1], (600, 600), interpolation=cv2.INTER_NEAREST)
    zoom_detail = cv2.resize(
        normal_rgb[dy0_b:dy1_b, dx0_b:dx1_b], (600, 600), interpolation=cv2.INTER_NEAREST
    )
    prev_rot = cv2.rotate(prev_full, cv2.ROTATE_90_CLOCKWISE)
    zf_rot = cv2.rotate(zoom_main, cv2.ROTATE_90_CLOCKWISE)
    zb_rot = cv2.rotate(zoom_detail, cv2.ROTATE_90_CLOCKWISE)

    panel_h = 900
    w_ov = round(prev_rot.shape[1] * panel_h / prev_rot.shape[0])
    ov_r = cv2.resize(prev_rot, (w_ov, panel_h), interpolation=cv2.INTER_AREA)
    z_col = np.vstack(
        [
            cv2.resize(zf_rot, (440, 440), interpolation=cv2.INTER_AREA),
            np.full((20, 440, 3), 24, dtype=np.uint8),
            cv2.resize(zb_rot, (440, 440), interpolation=cv2.INTER_AREA),
        ]
    )
    sheet = np.full((panel_h + 48, w_ov + 16 + 440, 3), 24, dtype=np.uint8)
    sheet[48:, :w_ov] = ov_r
    sheet[48:, w_ov + 16 :] = z_col
    cv2.putText(
        sheet,
        f"normal.png preview (rot90CW) | cloth={cloth_rgb_mean} std={cloth_rgb_std} | emb_tilt_p95={emb_tilt_p95:.3f}",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Main motif (normal)",
        (w_ov + 26, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Detail ROI (normal)",
        (w_ov + 26, 536),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    write_texture(ap.glb_normal_preview, sheet)


def bake_surface_assets(ap: ArtifactPaths, *, textures_only: bool = False) -> None:
    """Write shared textures and, when requested, the original surface assets."""
    start = time.perf_counter()
    scan, dx, dy = prepare_aligned_scan(ap)
    _write_albedo(ap, scan.valid, dx, dy, scan.scan_to_image, scan.response, scan.photo_valid)
    del dx, dy
    roughness, feature = bake_roughness(scan.response, scan.valid & scan.photo_valid)
    write_texture(ap.roughness_png, roughness)
    if textures_only:
        return
    mesh = build_surface_mesh(scan.height_mm, scan.valid, scan.frame, scan.scan_to_image)
    metadata, regions = save_surface_mesh(mesh, scan, ap.mesh_data)
    rows, cols = scan.height_mm.shape
    high = read_scan_normals(ap.raw_ply, scan.frame, rows, cols)
    texture = bake_tangent_normals(mesh.grid_normals, high, scan.valid, scan.inner)
    write_texture(ap.normal_png, texture.rgb)
    check = scan.inner & scan.observed & texture.valid
    normal = normal_statistics(texture, check & (feature < 0.05), check & (feature > 0.55))
    metadata.update(
        {
            "albedo_size": [round(cols * ALBEDO_SCALE), round(rows * ALBEDO_SCALE)],
            "albedo_scale": ALBEDO_SCALE,
            "albedo_bytes": ap.albedo_png.stat().st_size,
            "normal_size": [cols, rows],
            "normal_bytes": ap.normal_png.stat().st_size,
            "roughness_size": [cols, rows],
            "roughness_bytes": ap.roughness_png.stat().st_size,
            "cloth_normal_rgb_mean": normal["cloth_rgb_mean"],
            "cloth_normal_rgb_std": normal["cloth_rgb_std"],
            "emb_normal_rgb_std": normal["emb_rgb_std"],
            "emb_tilt_p95": normal["emb_tilt_p95"],
            "cloth_tilt_p95": normal["cloth_tilt_p95"],
            "tbn_handedness_dot": texture.handedness,
        }
    )
    _write_preview(ap, texture.rgb, regions, metadata)
    metadata["elapsed_sec"] = round(time.perf_counter() - start, 2)
    ap.assets_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[Mesh] {len(mesh.vertices_m):,} vertices, {len(mesh.faces):,} faces | TBN dot={texture.handedness:.6f}",
        flush=True,
    )
