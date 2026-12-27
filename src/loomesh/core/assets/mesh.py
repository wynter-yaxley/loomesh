"""Downsample a measured grid into a centered, upright mesh with pixel-center UVs."""

from dataclasses import dataclass

import numpy as np

from loomesh.core.filters import masked_gaussian_filter
from loomesh.core.geometry import compute_upright_rotation_2d, pixel_uv

MESH_STEP = 4
HEIGHT_PRE_SIGMA_PX = 1.0
PixelBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class SurfaceMesh:
    vertices_m: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    rotation: np.ndarray
    angle_deg: float
    center_m: np.ndarray
    grid_normals: np.ndarray
    smoothed_mm: np.ndarray


def _triangulate(valid_s: np.ndarray) -> np.ndarray:
    """Keep both CCW triangles only where all four samples exist."""
    gh, gw = valid_s.shape
    q_ok = valid_s[:-1, :-1] & valid_s[1:, :-1] & valid_s[1:, 1:] & valid_s[:-1, 1:]
    qi, qj = np.nonzero(q_ok)
    idx_grid = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
    q00 = idx_grid[qi, qj]
    q10 = idx_grid[qi + 1, qj]
    q11 = idx_grid[qi + 1, qj + 1]
    q01 = idx_grid[qi, qj + 1]

    tri1 = np.stack([q00, q10, q11], axis=1)
    tri2 = np.stack([q00, q11, q01], axis=1)
    return np.vstack([tri1, tri2]).astype(np.int32)


def _normal_grid(points, faces, shape):
    """Retain unused grid cells for interpolation, with a neutral +w fallback."""
    e1 = points[faces[:, 1]] - points[faces[:, 0]]
    e2 = points[faces[:, 2]] - points[faces[:, 0]]
    area_normals = np.cross(e1, e2)
    normals = np.zeros_like(points)
    for column in faces.T:
        np.add.at(normals, column, area_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = lengths[:, 0] > 1e-12
    normals[valid] /= lengths[valid]
    normals[~valid] = (0.0, 0.0, 1.0)
    return normals.reshape(*shape, 3).astype(np.float32)


def build_surface_mesh(
    height_mm: np.ndarray, valid: np.ndarray, frame: dict, scan_to_image: np.ndarray
) -> SurfaceMesh:
    """Build one mesh for either the original or the corrected height field."""
    rows, cols = height_mm.shape
    spacing = float(frame["mm_per_px"])
    smooth = masked_gaussian_filter(height_mm, valid.astype(np.float32), sigma=HEIGHT_PRE_SIGMA_PX)
    smooth[~valid] = 0
    grid_valid = valid[::MESH_STEP, ::MESH_STEP]
    grid_row, grid_col = np.indices(grid_valid.shape, dtype=np.int32) * MESH_STEP
    grid_u = float(frame["u_min"]) + grid_col.astype(np.float64) * spacing
    grid_v = float(frame["v_max"]) - grid_row.astype(np.float64) * spacing
    grid_w = smooth[::MESH_STEP, ::MESH_STEP].astype(np.float64)
    points = np.stack([grid_u, grid_v, grid_w], axis=-1).reshape(-1, 3)
    triangles = _triangulate(grid_valid)
    grid_normals = _normal_grid(points, triangles, grid_valid.shape)

    # Compact unused border and hole vertices only after normal computation.
    used_mask = np.zeros(grid_valid.size, dtype=bool)
    used_mask[triangles.ravel()] = True
    used = np.flatnonzero(used_mask)
    remap = np.full(grid_valid.size, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    vertices = points[used]
    col = grid_col.ravel()[used].astype(np.float32)
    row = grid_row.ravel()[used].astype(np.float32)
    uvs = pixel_uv(col, row, cols, rows)
    rotation, angle = compute_upright_rotation_2d(scan_to_image, float(col.mean()), float(row.mean()))
    xy_m = (vertices[:, :2].copy() @ rotation.T) / 1000.0
    world_m = np.column_stack((xy_m, vertices[:, 2] / 1000.0))
    center_m = 0.5 * (world_m.min(axis=0) + world_m.max(axis=0))
    return SurfaceMesh(
        (world_m - center_m).astype(np.float32),
        remap[triangles],
        uvs,
        rotation,
        angle,
        center_m,
        grid_normals,
        smooth,
    )


def preview_regions(
    dng_feat: np.ndarray, scan_to_image: np.ndarray, valid: np.ndarray
) -> tuple[PixelBox, PixelBox]:
    """Map the two established preview crops from the optical motif to the scan."""
    height, width = valid.shape
    ys_d, xs_d = np.where(dng_feat > 0.25)
    if xs_d.size < 200:
        ys_d, xs_d = np.where(dng_feat > 0.10)
    dx0, dx1 = float(np.percentile(xs_d, 0.5)), float(np.percentile(xs_d, 99.5))
    dy0, dy1 = float(np.percentile(ys_d, 0.5)), float(np.percentile(ys_d, 99.5))
    H_inv = np.linalg.inv(scan_to_image)

    def dng_rel_to_ply(rx: float, ry: float) -> tuple[float, float]:
        xd = dx0 + rx * (dx1 - dx0)
        yd = dy0 + ry * (dy1 - dy0)
        p = H_inv @ np.array([xd, yd, 1.0], dtype=np.float64)
        return float(p[0] / p[2]), float(p[1] / p[2])

    corners_p = np.array(
        [dng_rel_to_ply(0, 0), dng_rel_to_ply(1, 0), dng_rel_to_ply(1, 1), dng_rel_to_ply(0, 1)]
    )
    span_p = float(
        max(corners_p[:, 0].max() - corners_p[:, 0].min(), corners_p[:, 1].max() - corners_p[:, 1].min())
    )
    half_roi = int(np.clip(round(0.28 * span_p), 180, 300))

    def roi_box_at(rx: float, ry: float) -> tuple[int, int, int, int]:
        cx_p, cy_p = dng_rel_to_ply(rx, ry)
        x0 = int(np.clip(round(cx_p) - half_roi, 0, max(0, width - 2 * half_roi)))
        y0 = int(np.clip(round(cy_p) - half_roi, 0, max(0, height - 2 * half_roi)))
        return x0, y0, min(width, x0 + 2 * half_roi), min(height, y0 + 2 * half_roi)

    return roi_box_at(0.52, 0.44), roi_box_at(0.22, 0.85)


def preview_center(mesh: SurfaceMesh, frame: dict, valid: np.ndarray, box: PixelBox) -> list[float]:
    """World-space target for the Blender preview camera."""
    x0, y0, x1, y1 = box
    spacing = float(frame["mm_per_px"])
    u = float(frame["u_min"]) + 0.5 * (x0 + x1) * spacing
    v = float(frame["v_max"]) - 0.5 * (y0 + y1) * spacing
    region = mesh.smoothed_mm[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
    w = float(np.median(region)) if region.size else 0.0
    xy_m = mesh.rotation @ np.array([u, v], dtype=np.float64) / 1000.0
    return (np.array([*xy_m, w / 1000.0]) - mesh.center_m).tolist()
