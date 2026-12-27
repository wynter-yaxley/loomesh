"""Build common color textures and per-surface meshes from the scan alignment."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from loomesh.core.assets.mesh import (
    MESH_STEP,
    PixelBox,
    SurfaceMesh,
    build_surface_mesh,
    preview_center,
    preview_regions,
)
from loomesh.core.assets.normals import (
    NormalAccumulator,
    ScanNormals,
    bake_tangent_normals,
    normal_statistics,
)
from loomesh.core.assets.textures import ALBEDO_SCALE, bake_albedo, bake_roughness
from loomesh.core.io_ply import vertex_layout
from loomesh.core.registration.mapping import sample_photo, selected_flow
from loomesh.core.surface.cloth import EMB_THRESH
from loomesh.core.surface.flattening import project_vertices
from loomesh.workflows.paths import ArtifactPaths

CHUNK_SIZE = 2_000_000


@dataclass(frozen=True)
class AlignedScan:
    frame: dict
    height_mm: np.ndarray
    valid: np.ndarray
    inner: np.ndarray
    scan_to_image: np.ndarray
    photo_response: np.ndarray
    response: np.ndarray
    photo_valid: np.ndarray


def prepare_aligned_scan(ap: ArtifactPaths, *, textures: bool = False) -> AlignedScan:
    """Align the photo response and optionally write albedo and its validity masks."""
    with np.load(ap.ply_frame) as archive:
        frame = dict(archive)
    with np.load(ap.ply_maps) as maps:
        height = maps["height_map"].astype(np.float32)
        valid = maps["valid_mask"].astype(bool)
        inner = maps["inner_mask"].astype(bool)
    if height.shape != (int(frame["grid_h"]), int(frame["grid_w"])):
        raise ValueError("Unexpected shape for input data")
    with np.load(ap.alignment_result) as alignment:
        transform = alignment["H_ply_to_dng"].astype(np.float64)
        dx, dy = selected_flow(alignment, height.shape)
    photo = np.load(ap.dng_feat).astype(np.float32)
    row, col = np.indices(height.shape, dtype=np.float32)
    response, measured = sample_photo(photo, col, row, dx, dy, transform)
    if textures:
        _write_albedo(ap, valid, dx, dy, transform, response, measured)
    return AlignedScan(frame, height, valid, inner, transform, photo, response, measured)


def write_texture(path: Path, rgb: np.ndarray) -> None:
    """Encode an RGB PNG with the same channel convention for both products."""
    if not cv2.imwrite(
        str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ):
        raise OSError(f"Failed to write {path}")


def _write_albedo(ap, valid, dx, dy, transform, response, feature_valid):
    bgr = cv2.imread(str(ap.dng_srgb))
    if bgr is None:
        raise RuntimeError(f"Failed to read {ap.dng_srgb}")
    rgb, mask, measured = bake_albedo(np.ascontiguousarray(bgr[..., ::-1]), valid, dx, dy, transform)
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
    grid = NormalAccumulator((grid_h, grid_w))
    for start in range(0, count, CHUNK_SIZE):
        grid.add(*project_vertices(vertices[start : start + CHUNK_SIZE], frame, precise=False))
    return grid.resolve()


def save_surface_mesh(
    mesh: SurfaceMesh, scan: AlignedScan, path: Path
) -> tuple[dict, tuple[PixelBox, PixelBox]]:
    """Keep the on-disk mesh schema and historical ROI keys for Blender and Python exporters."""
    np.savez(
        path,
        vertices=mesh.vertices_m,
        faces=mesh.faces,
        uvs=mesh.uvs,
        rotation_2d=mesh.rotation.astype(np.float64),
        rotation_deg=np.float64(mesh.angle_deg),
        center_offset_m=mesh.center_m.astype(np.float64),
    )
    low = mesh.vertices_m.min(axis=0)
    high = mesh.vertices_m.max(axis=0)
    main, detail = preview_regions(scan.photo_response, scan.scan_to_image, scan.valid)
    return {
        "mesh_step": MESH_STEP,
        "mesh_verts": len(mesh.vertices_m),
        "mesh_tris": len(mesh.faces),
        "mesh_bytes": path.stat().st_size,
        "bbox_min_m": low.tolist(),
        "bbox_max_m": high.tolist(),
        "bbox_size_m": (high - low).tolist(),
        "rotation_deg": float(mesh.angle_deg),
        "roi_flower_m": preview_center(mesh, scan.frame, scan.valid, main),
        "roi_bud_stem_m": preview_center(mesh, scan.frame, scan.valid, detail),
    }, (main, detail)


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
    prev_path = ap.glb_normal_preview
    if not cv2.imwrite(str(prev_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write {prev_path}")


def bake_surface_assets(ap: ArtifactPaths, *, textures_only: bool = False) -> None:
    """Write shared textures and, when requested, the original surface assets."""
    start = time.perf_counter()
    scan = prepare_aligned_scan(ap, textures=True)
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
    check = scan.inner & texture.valid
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
