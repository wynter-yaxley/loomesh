"""Step 5A: Build high-resolution UV textures and clean regular mesh for GLB export.

Outputs under ArtifactPaths (textures/, cache/, qa/):
  - textures/albedo.png      (1.5x supersampled sRGB: 3078x2800, matched 1:1 to DNG sharpness)
  - textures/normal.png      (2052x1867 tangent-space OpenGL normal map: micro-relief only, no double folds)
  - textures/roughness.png   (2052x1867 glTF metallicRoughness RGB: R=0, G=Roughness, B=0)
  - cache/mesh_data.npz      (vertices in meters, upright XY rotation, centered, CCW faces, exact UVs)
  - qa/assets_meta.json      (statistics and exact parameters)
  - qa/glb_normal_preview.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

PLY_PATH = ArtifactPaths().raw_ply

# 1.5x matches effective DNG density (~1.30 DNG px / PLY px) without bloated GLB size
ALBEDO_SCALE = 1.5
MESH_STEP = 4
CHUNK_SIZE = 2_000_000
HEIGHT_PRE_SIGMA_PX = 1.0  # remove 1px speckle (0.15 mm), preserve all folds & flower relief

ROUGH_CLOTH = 0.88
ROUGH_SILK = 0.48
ROUGH_SMOOTH_SIGMA_PX = 0.8

PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def parse_ply_vertex_layout(path: Path):
    n_verts = None
    in_vertex = False
    is_little = False
    props = []
    with open(path, "rb") as f:
        while True:
            line_b = f.readline()
            if not line_b:
                raise ValueError("Unexpected EOF before end_header")
            line = line_b.decode("ascii").strip()
            if line == "end_header":
                data_offset = f.tell()
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                if parts[1] != "binary_little_endian":
                    raise ValueError(f"Unsupported PLY format: {line}")
                is_little = True
            elif parts[0] == "element":
                if parts[1] == "vertex":
                    n_verts = int(parts[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List property not supported for vertex: {line}")
                props.append((parts[2], "<" + PLY_TYPE_MAP[parts[1]]))
    if not is_little or n_verts is None or not props:
        raise ValueError("Failed to parse valid binary_little_endian vertex layout")
    return n_verts, np.dtype(props), data_offset


def norm_gaussian_filter(arr: np.ndarray, mask_f: np.ndarray, sigma: float) -> np.ndarray:
    num = gaussian_filter(arr * mask_f, sigma=sigma, mode="nearest")
    den = gaussian_filter(mask_f, sigma=sigma, mode="nearest")
    out = np.zeros_like(arr, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-6)
    return out


# Exact copies of bilinear samplers from step3_finalize_and_map.py
def bilinear_sample_f32(img2d: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img2d.shape
    xc = np.clip(xs.astype(np.float64), 0.0, w - 1.0)
    yc = np.clip(ys.astype(np.float64), 0.0, h - 1.0)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    v00 = img2d[y0, x0]
    v01 = img2d[y0, x1]
    v10 = img2d[y1, x0]
    v11 = img2d[y1, x1]
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


def bilinear_sample_rgb_u8(rgb_img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w, _ = rgb_img.shape
    xc = np.clip(xs.astype(np.float64), 0.0, w - 1.0)
    yc = np.clip(ys.astype(np.float64), 0.0, h - 1.0)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy
    out = np.empty(xs.shape + (3,), dtype=np.uint8)
    for c in range(3):
        ch = rgb_img[..., c]
        val = (
            ch[y0, x0].astype(np.float32) * w00
            + ch[y0, x1].astype(np.float32) * w01
            + ch[y1, x0].astype(np.float32) * w10
            + ch[y1, x1].astype(np.float32) * w11
        )
        out[..., c] = np.clip(np.rint(val), 0, 255).astype(np.uint8)
    return out


def map_ply_grid_to_dng(
    col: np.ndarray,
    row: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    H_ply_to_dng: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact same mapping as step3_finalize_and_map.py:
       (col, row) -> +(flow_dx, flow_dy) -> H_ply_to_dng -> (dng_x, dng_y)
    """
    dxf = bilinear_sample_f32(flow_dx, col, row)
    dyf = bilinear_sample_f32(flow_dy, col, row)
    col_s = col.astype(np.float64) + dxf.astype(np.float64)
    row_s = row.astype(np.float64) + dyf.astype(np.float64)

    H = H_ply_to_dng
    hx = H[0, 0] * col_s + H[0, 1] * row_s + H[0, 2]
    hy = H[1, 0] * col_s + H[1, 1] * row_s + H[1, 2]
    hw = H[2, 0] * col_s + H[2, 1] * row_s + H[2, 2]
    dng_x = hx / hw
    dng_y = hy / hw
    return dng_x, dng_y


def dilate_outside_mask_rgb(img: np.ndarray, mask: np.ndarray, radius_px: int = 4) -> np.ndarray:
    """Fill pixels outside mask (within radius_px) with nearest valid pixel color to prevent dark seams."""
    out = img.copy()
    inv = ~mask
    if not inv.any() or not mask.any():
        return out
    dist, indices = distance_transform_edt(inv, return_distances=True, return_indices=True)
    fill_zone = inv & (dist <= radius_px)
    out[fill_zone] = img[indices[0][fill_zone], indices[1][fill_zone]]
    return out


def aggregate_high_res_normals(frame: dict, grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate full 9M-vertex normals from the raw PLY scan onto PLY local (u, v, w) grid."""
    t0 = time.perf_counter()
    n_verts, v_dtype, data_offset = parse_ply_vertex_layout(PLY_PATH)
    verts = np.memmap(PLY_PATH, dtype=v_dtype, mode="r", offset=data_offset, shape=(n_verts,))

    origin_f32 = frame["origin"].astype(np.float32)
    basis_f32 = frame["basis"].astype(np.float32)
    u_min_f32 = np.float32(float(frame["u_min"]))
    v_max_f32 = np.float32(float(frame["v_max"]))
    inv_res = np.float32(1.0 / float(frame["mm_per_px"]))

    n_pix = grid_h * grid_w
    count = np.zeros(n_pix, dtype=np.int32)
    sum_nu = np.zeros(n_pix, dtype=np.float64)
    sum_nv = np.zeros(n_pix, dtype=np.float64)
    sum_nw = np.zeros(n_pix, dtype=np.float64)

    for start in range(0, n_verts, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_verts)
        vc = verts[start:end]
        dx = vc["x"] - origin_f32[0]
        dy = vc["y"] - origin_f32[1]
        dz = vc["z"] - origin_f32[2]
        u = dx * basis_f32[0, 0] + dy * basis_f32[0, 1] + dz * basis_f32[0, 2]
        v = dx * basis_f32[1, 0] + dy * basis_f32[1, 1] + dz * basis_f32[1, 2]

        col = np.clip(np.rint((u - u_min_f32) * inv_res).astype(np.int32), 0, grid_w - 1)
        row = np.clip(np.rint((v_max_f32 - v) * inv_res).astype(np.int32), 0, grid_h - 1)
        idx = row * grid_w + col

        nx, ny, nz = vc["nx"], vc["ny"], vc["nz"]
        nu = nx * basis_f32[0, 0] + ny * basis_f32[0, 1] + nz * basis_f32[0, 2]
        nv = nx * basis_f32[1, 0] + ny * basis_f32[1, 1] + nz * basis_f32[1, 2]
        nw = nx * basis_f32[2, 0] + ny * basis_f32[2, 1] + nz * basis_f32[2, 2]

        count += np.bincount(idx, minlength=n_pix).astype(np.int32)
        sum_nu += np.bincount(idx, weights=nu, minlength=n_pix)
        sum_nv += np.bincount(idx, weights=nv, minlength=n_pix)
        sum_nw += np.bincount(idx, weights=nw, minlength=n_pix)

    count = count.reshape(grid_h, grid_w)
    raw_valid = count > 0
    nu_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    nv_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    nw_map = np.zeros((grid_h, grid_w), dtype=np.float32)

    inv_cnt = np.zeros((grid_h, grid_w), dtype=np.float64)
    inv_cnt[raw_valid] = 1.0 / count[raw_valid]
    nu_map[raw_valid] = sum_nu.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid]
    nv_map[raw_valid] = sum_nv.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid]
    nw_map[raw_valid] = sum_nw.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid]

    # Exact same hole-filling as step2_ply_features.py
    closed_mask = binary_closing(raw_valid, structure=np.ones((5, 5), dtype=bool))
    hole_mask = closed_mask & (~raw_valid)
    raw_mask_f = raw_valid.astype(np.float32)
    if hole_mask.any():
        for arr in (nu_map, nv_map, nw_map):
            filled = norm_gaussian_filter(arr, raw_mask_f, sigma=1.2)
            arr[hole_mask] = filled[hole_mask]

    n_len = np.sqrt(nu_map ** 2 + nv_map ** 2 + nw_map ** 2)
    good = closed_mask & (n_len > 1e-6)
    nu_map[good] /= n_len[good]
    nv_map[good] /= n_len[good]
    nw_map[good] /= n_len[good]

    # Ensure outward normal faces +w
    mean_nw = float(nw_map[good].mean())
    if mean_nw < 0.0:
        print(f"[WARN] mean_nw={mean_nw:.4f} < 0, flipping normals to +w", flush=True)
        nu_map[good] = -nu_map[good]
        nv_map[good] = -nv_map[good]
        nw_map[good] = -nw_map[good]
        mean_nw = -mean_nw

    N_high = np.stack([nu_map, nv_map, nw_map], axis=-1)
    N_high[~good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    print(
        f"[Normals] Aggregated {n_verts:,} verts in {time.perf_counter()-t0:.2f}s | "
        f"raw_valid={int(raw_valid.sum()):,}, filled_holes={int(hole_mask.sum()):,}, mean_nw={mean_nw:.4f}",
        flush=True,
    )
    return N_high, closed_mask


def compute_upright_rotation_2d(H_ply_to_dng: np.ndarray, cx: float, cy: float) -> tuple[np.ndarray, float]:
    """Compute exact 2D proper rotation R (det=+1) mapping local PLY (u, v) to upright DNG (right, up)."""
    eps = 1.0
    def proj(x, y):
        hx = H_ply_to_dng[0, 0] * x + H_ply_to_dng[0, 1] * y + H_ply_to_dng[0, 2]
        hy = H_ply_to_dng[1, 0] * x + H_ply_to_dng[1, 1] * y + H_ply_to_dng[1, 2]
        hw = H_ply_to_dng[2, 0] * x + H_ply_to_dng[2, 1] * y + H_ply_to_dng[2, 2]
        return np.array([hx / hw, hy / hw], dtype=np.float64)

    # dcol=+1 -> +u; drow=-1 -> +v
    d_dng_du = (proj(cx + eps, cy) - proj(cx - eps, cy)) / (2.0 * eps)
    d_dng_dv = (proj(cx, cy - eps) - proj(cx, cy + eps)) / (2.0 * eps)

    # Convert DNG (x right, y down) -> upright (X right, Y up = -y)
    M = np.array([
        [d_dng_du[0], d_dng_dv[0]],
        [-d_dng_du[1], -d_dng_dv[1]],
    ], dtype=np.float64)

    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt

    angle_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return R, angle_deg


def main() -> None:
    global PLY_PATH
    p = argparse.ArgumentParser(description="Step 5a: Build high-res PBR textures and regular mesh for GLB")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    PLY_PATH = ap.raw_ply

    t0 = time.perf_counter()

    # 1. Load upstream data
    frame_npz = np.load(ap.ply_frame)
    frame = {k: frame_npz[k] for k in frame_npz.files}
    maps = np.load(ap.ply_maps)
    al = np.load(ap.alignment_result, allow_pickle=True)

    H_ply_to_dng = al["H_ply_to_dng"].astype(np.float64)
    flow_dx = al["flow_dx"].astype(np.float32)
    flow_dy = al["flow_dy"].astype(np.float32)

    height_map = maps["height_map"].astype(np.float32)
    valid_mask = maps["valid_mask"].astype(bool)
    inner_mask = maps["inner_mask"].astype(bool)

    dng_bgr = cv2.imread(str(ap.dng_srgb))
    if dng_bgr is None:
        raise RuntimeError(f"Failed to read {ap.dng_srgb}")
    dng_rgb = np.ascontiguousarray(dng_bgr[..., ::-1])
    dng_feat = np.load(ap.dng_feat).astype(np.float32)

    H_d, W_d = dng_feat.shape
    H_p, W_p = height_map.shape
    u_min = float(frame["u_min"])
    v_max = float(frame["v_max"])
    mm_per_px = float(frame["mm_per_px"])
    assert H_p == int(frame["grid_h"]) and W_p == int(frame["grid_w"])
    print(f"[Load] PLY grid={W_p}x{H_p}, DNG={W_d}x{H_d}, mm/px={mm_per_px}", flush=True)

    # 2. Build high-res albedo.png with exact pixel-center alignment to 1x textures
    t_alb = time.perf_counter()
    W_a = int(round(W_p * ALBEDO_SCALE))
    H_a = int(round(H_p * ALBEDO_SCALE))
    ix = np.arange(W_a, dtype=np.float32)
    iy = np.arange(H_a, dtype=np.float32)
    u_uv_a = (ix + 0.5) / float(W_a)
    v_uv_a = 1.0 - (iy + 0.5) / float(H_a)
    col_1d = u_uv_a * float(W_p) - 0.5
    row_1d = (1.0 - v_uv_a) * float(H_p) - 0.5
    col_a, row_a = np.meshgrid(col_1d, row_1d)

    dng_x_a, dng_y_a = map_ply_grid_to_dng(col_a, row_a, flow_dx, flow_dy, H_ply_to_dng)
    oob_a = (dng_x_a < 0.0) | (dng_x_a > W_d - 1.0) | (dng_y_a < 0.0) | (dng_y_a > H_d - 1.0)
    albedo_rgb = bilinear_sample_rgb_u8(dng_rgb, dng_x_a, dng_y_a)

    # Dilate valid cloth edge 6 px outward on supersampled albedo to eliminate seam bleeding
    valid_hr = cv2.resize(valid_mask.astype(np.uint8), (W_a, H_a), interpolation=cv2.INTER_NEAREST).astype(bool)
    albedo_rgb = dilate_outside_mask_rgb(albedo_rgb, valid_hr, radius_px=6)

    albedo_path = ap.albedo_png
    cv2.imwrite(str(albedo_path), cv2.cvtColor(albedo_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(
        f"[Albedo] {W_a}x{H_a} saved ({albedo_path.stat().st_size:,} B, {time.perf_counter()-t_alb:.2f}s) | "
        f"OOB_in_valid={int((oob_a & valid_hr).sum()):,}, mean_RGB={np.round(albedo_rgb[valid_hr].mean(axis=0), 1).tolist()}",
        flush=True,
    )

    # 3. Build roughness.png (glTF metallicRoughness RGB: R=0, G=Roughness, B=0)
    t_r = time.perf_counter()
    col_1, row_1 = np.meshgrid(np.arange(W_p, dtype=np.float32), np.arange(H_p, dtype=np.float32))
    dng_x_1, dng_y_1 = map_ply_grid_to_dng(col_1, row_1, flow_dx, flow_dy, H_ply_to_dng)
    feat_w = bilinear_sample_f32(dng_feat, dng_x_1.astype(np.float32), dng_y_1.astype(np.float32))
    feat_w = np.clip(feat_w, 0.0, 1.0)
    feat_w = gaussian_filter(feat_w, sigma=ROUGH_SMOOTH_SIGMA_PX, mode="nearest")
    feat_w = np.clip(feat_w, 0.0, 1.0)
    feat_w[~valid_mask] = 0.0

    rough_f = ROUGH_CLOTH - (ROUGH_CLOTH - ROUGH_SILK) * feat_w
    rough_u8 = np.clip(np.rint(rough_f * 255.0), 0, 255).astype(np.uint8)
    # glTF metallicRoughness convention: G = Roughness, B = Metallic (0), R = 0
    mr_rgb = np.zeros((H_p, W_p, 3), dtype=np.uint8)
    mr_rgb[..., 1] = rough_u8
    rough_path = ap.roughness_png
    cv2.imwrite(str(rough_path), cv2.cvtColor(mr_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    emb_m = valid_mask & (feat_w > 0.55)
    cloth_m = valid_mask & (feat_w < 0.05)
    print(
        f"[Roughness] {W_p}x{H_p} saved ({rough_path.stat().st_size:,} B, {time.perf_counter()-t_r:.2f}s) | "
        f"cloth_mean={rough_f[cloth_m].mean():.3f} (n={int(cloth_m.sum()):,}), "
        f"emb_mean={rough_f[emb_m].mean():.3f} (n={int(emb_m.sum()):,})",
        flush=True,
    )

    # 4. Build clean regular triangle mesh (step=4, smooth folds preserved)
    t_m = time.perf_counter()
    h_smooth = norm_gaussian_filter(height_map, valid_mask.astype(np.float32), sigma=HEIGHT_PRE_SIGMA_PX)
    h_smooth[~valid_mask] = 0.0

    rows_s = np.arange(0, H_p, MESH_STEP, dtype=np.int32)
    cols_s = np.arange(0, W_p, MESH_STEP, dtype=np.int32)
    gh, gw = len(rows_s), len(cols_s)
    rr_s, cc_s = np.meshgrid(rows_s, cols_s, indexing="ij")

    valid_s = valid_mask[rr_s, cc_s]
    u_s = u_min + cc_s.astype(np.float64) * mm_per_px
    v_s = v_max - rr_s.astype(np.float64) * mm_per_px
    w_s = h_smooth[rr_s, cc_s].astype(np.float64)

    # Build CCW quads facing +w:
    # q00=(i,j), q10=(i+1,j) [-v], q11=(i+1,j+1) [+u,-v], q01=(i,j+1) [+u]
    # tri1: (q00, q10, q11) -> (0,-s) x (s,-s) = (0,0,+s^2) [+w]
    # tri2: (q00, q11, q01) -> (s,-s) x (s,0)  = (0,0,+s^2) [+w]
    q_ok = (
        valid_s[:-1, :-1]
        & valid_s[1:, :-1]
        & valid_s[1:, 1:]
        & valid_s[:-1, 1:]
    )
    qi, qj = np.nonzero(q_ok)
    idx_grid = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
    q00 = idx_grid[qi, qj]
    q10 = idx_grid[qi + 1, qj]
    q11 = idx_grid[qi + 1, qj + 1]
    q01 = idx_grid[qi, qj + 1]

    tri1 = np.stack([q00, q10, q11], axis=1)
    tri2 = np.stack([q00, q11, q01], axis=1)
    faces_full = np.vstack([tri1, tri2]).astype(np.int32)

    # Compute exact area-weighted vertex normals on the full subsampled grid (in local u,v,w space)
    # matching Blender's shade_smooth normals
    P_grid_uvw = np.stack([u_s, v_s, w_s], axis=-1).reshape(-1, 3)
    e1 = P_grid_uvw[faces_full[:, 1]] - P_grid_uvw[faces_full[:, 0]]
    e2 = P_grid_uvw[faces_full[:, 2]] - P_grid_uvw[faces_full[:, 0]]
    fn = np.cross(e1, e2)  # area-weighted * 2, points toward +w
    vn_grid = np.zeros_like(P_grid_uvw, dtype=np.float64)
    np.add.at(vn_grid, faces_full[:, 0], fn)
    np.add.at(vn_grid, faces_full[:, 1], fn)
    np.add.at(vn_grid, faces_full[:, 2], fn)
    vn_len = np.linalg.norm(vn_grid, axis=1, keepdims=True)
    vn_has = vn_len[:, 0] > 1e-12
    vn_grid[vn_has] /= vn_len[vn_has]
    vn_grid[~vn_has] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    vn_grid_2d = vn_grid.reshape(gh, gw, 3).astype(np.float32)
    vn_has_2d = vn_has.reshape(gh, gw)
    print(
        f"[Mesh] Subgrid={gw}x{gh}, quads={len(qi):,}, faces={len(faces_full):,}, "
        f"mean_mesh_nw={float(vn_grid_2d[vn_has_2d, 2].mean()):.4f}, min_mesh_nw={float(vn_grid_2d[vn_has_2d, 2].min()):.4f}",
        flush=True,
    )

    # Prune unused vertices for clean GLB export
    used_mask = np.zeros(gh * gw, dtype=bool)
    used_mask[faces_full.ravel()] = True
    remap = np.full(gh * gw, -1, dtype=np.int32)
    used_ids = np.nonzero(used_mask)[0]
    remap[used_ids] = np.arange(len(used_ids), dtype=np.int32)
    faces = remap[faces_full].astype(np.int32)

    u_v = u_s.ravel()[used_ids]
    v_v = v_s.ravel()[used_ids]
    w_v = w_s.ravel()[used_ids]
    col_v = cc_s.ravel()[used_ids].astype(np.float32)
    row_v = rr_s.ravel()[used_ids].astype(np.float32)

    # Exact UV mapping matching image pixel-center convention:
    # u_uv = (col + 0.5) / W_p, v_uv = 1.0 - (row + 0.5) / H_p
    u_uv = (col_v + 0.5) / float(W_p)
    v_uv = 1.0 - (row_v + 0.5) / float(H_p)
    uvs = np.stack([u_uv, v_uv], axis=1).astype(np.float32)

    # Rotate in-plane (XY) so DNG right -> +X, DNG up -> +Y, +w -> +Z (right-handed!)
    cx_emb = float(col_v.mean())
    cy_emb = float(row_v.mean())
    R2, angle_deg = compute_upright_rotation_2d(H_ply_to_dng, cx_emb, cy_emb)
    print(f"[Orient] Proper XY rotation from H_ply_to_dng at ({cx_emb:.1f},{cy_emb:.1f}): {angle_deg:.3f} deg (det={np.linalg.det(R2):.6f})", flush=True)

    # Convert mm -> meters, center at origin
    xy_rot = (np.stack([u_v, v_v], axis=1) @ R2.T) / 1000.0
    z_m = w_v / 1000.0
    verts_m = np.column_stack([xy_rot[:, 0], xy_rot[:, 1], z_m]).astype(np.float64)
    center = 0.5 * (verts_m.min(axis=0) + verts_m.max(axis=0))
    verts_m = (verts_m - center).astype(np.float32)

    bbox_min = verts_m.min(axis=0)
    bbox_max = verts_m.max(axis=0)
    bbox_size = bbox_max - bbox_min
    print(
        f"[Mesh] Final verts={len(verts_m):,}, tris={len(faces):,} ({time.perf_counter()-t_m:.2f}s) | "
        f"bbox_size_m=({bbox_size[0]:.4f}, {bbox_size[1]:.4f}, {bbox_size[2]:.4f})",
        flush=True,
    )

    # Compute exact upright XY coordinates of the cloth grid for focus ROI tracking in Blender
    def ply_to_world_m(col_p: float, row_p: float, w_mm: float = 0.0) -> list[float]:
        u_p = u_min + col_p * mm_per_px
        v_p = v_max - row_p * mm_per_px
        xy = (R2 @ np.array([u_p, v_p], dtype=np.float64)) / 1000.0
        p = np.array([xy[0], xy[1], w_mm / 1000.0], dtype=np.float64) - center
        return [float(x) for x in p]

    # Auto-locate two diagnostic ROIs from upright DNG embroidery bbox mapped into PLY grid
    ys_d, xs_d = np.where(dng_feat > 0.25)
    if xs_d.size < 200:
        ys_d, xs_d = np.where(dng_feat > 0.10)
    dx0, dx1 = float(np.percentile(xs_d, 0.5)), float(np.percentile(xs_d, 99.5))
    dy0, dy1 = float(np.percentile(ys_d, 0.5)), float(np.percentile(ys_d, 99.5))
    H_inv = np.linalg.inv(H_ply_to_dng)

    def dng_rel_to_ply(rx: float, ry: float) -> tuple[float, float]:
        xd = dx0 + rx * (dx1 - dx0)
        yd = dy0 + ry * (dy1 - dy0)
        p = H_inv @ np.array([xd, yd, 1.0], dtype=np.float64)
        return float(p[0] / p[2]), float(p[1] / p[2])

    corners_p = np.array([dng_rel_to_ply(0, 0), dng_rel_to_ply(1, 0), dng_rel_to_ply(1, 1), dng_rel_to_ply(0, 1)])
    span_p = float(max(corners_p[:, 0].max() - corners_p[:, 0].min(), corners_p[:, 1].max() - corners_p[:, 1].min()))
    half_roi = int(np.clip(round(0.28 * span_p), 180, 300))

    def roi_box_at(rx: float, ry: float) -> tuple[int, int, int, int]:
        cx_p, cy_p = dng_rel_to_ply(rx, ry)
        x0 = int(np.clip(round(cx_p) - half_roi, 0, max(0, W_p - 2 * half_roi)))
        y0 = int(np.clip(round(cy_p) - half_roi, 0, max(0, H_p - 2 * half_roi)))
        return x0, y0, min(W_p, x0 + 2 * half_roi), min(H_p, y0 + 2 * half_roi)

    def roi_center(x0, y0, x1, y1):
        sub_h = h_smooth[y0:y1, x0:x1]
        sub_m = valid_mask[y0:y1, x0:x1]
        wm = float(np.median(sub_h[sub_m])) if sub_m.any() else 0.0
        return ply_to_world_m(0.5 * (x0 + x1), 0.5 * (y0 + y1), wm)

    box_main = roi_box_at(0.52, 0.44)
    box_detail = roi_box_at(0.22, 0.85)
    roi_flower = roi_center(*box_main)
    roi_bud_stem = roi_center(*box_detail)

    # Save mesh_data.npz
    mesh_path = ap.mesh_data
    np.savez(
        mesh_path,
        vertices=verts_m,
        faces=faces,
        uvs=uvs,
        rotation_2d=R2.astype(np.float64),
        rotation_deg=np.float64(angle_deg),
        center_offset_m=center.astype(np.float64),
    )

    # 5. Build exact tangent-space normal.png (micro-relief ONLY = N_high projected onto low-mesh TBN)
    t_n = time.perf_counter()
    N_high, n_valid = aggregate_high_res_normals(frame, H_p, W_p)

    # Interpolate smooth mesh vertex normals vn_grid_2d back to full 2052x1867 grid
    gx_1 = col_1 / float(MESH_STEP)
    gy_1 = row_1 / float(MESH_STEP)
    N_low = np.empty((H_p, W_p, 3), dtype=np.float32)
    for k in range(3):
        N_low[..., k] = bilinear_sample_f32(vn_grid_2d[..., k], gx_1, gy_1)
    nl_len = np.linalg.norm(N_low, axis=-1, keepdims=True)
    nl_good = nl_len[..., 0] > 1e-6
    N_low[nl_good] /= nl_len[nl_good]
    N_low[~nl_good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Construct orthonormal right-handed tangent frame (T_low, B_low, N_low)
    # T_low aligned with +U (+u local), B_low = N_low x T_low aligned with +V (+v local)
    eu_dot_n = N_low[..., 0:1]  # dot((1,0,0), N_low)
    T_low = np.empty_like(N_low)
    T_low[..., 0] = 1.0 - eu_dot_n[..., 0] * N_low[..., 0]
    T_low[..., 1] = -eu_dot_n[..., 0] * N_low[..., 1]
    T_low[..., 2] = -eu_dot_n[..., 0] * N_low[..., 2]
    tl_len = np.linalg.norm(T_low, axis=-1, keepdims=True)
    tl_good = tl_len[..., 0] > 1e-6
    T_low[tl_good] /= tl_len[tl_good]
    T_low[~tl_good] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    B_low = np.cross(N_low, T_low)
    # Verify handedness T x B == +N
    hand_dot = float(np.sum(np.cross(T_low, B_low) * N_low, axis=-1)[inner_mask].mean())
    print(f"[TBN] Handedness check mean dot(T x B, N) = {hand_dot:.6f} (must be +1.0)", flush=True)

    # Project N_high onto (T_low, B_low, N_low)
    tx = np.sum(N_high * T_low, axis=-1)
    ty = np.sum(N_high * B_low, axis=-1)
    tz = np.sum(N_high * N_low, axis=-1)

    # Guard against wild boundary spikes / inverted samples
    tz = np.maximum(tz, 0.25)
    t_len = np.sqrt(tx * tx + ty * ty + tz * tz)
    tx /= t_len
    ty /= t_len
    tz /= t_len

    # Use inner 1px eroded valid mask to prevent edge noise in tangent-space normal map
    n_safe = cv2.erode(
        (valid_mask & n_valid).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
    ).astype(bool)
    tx[~n_safe] = 0.0
    ty[~n_safe] = 0.0
    tz[~n_safe] = 1.0

    normal_rgb = np.stack([
        np.clip(np.rint((tx * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((ty * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((tz * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).astype(np.uint8)

    normal_path = ap.normal_png
    cv2.imwrite(str(normal_path), cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])

    # Self-check stats: flat white cloth vs embroidery
    cloth_n = inner_mask & n_safe & (feat_w < 0.05)
    emb_n = inner_mask & n_safe & (feat_w > 0.55)
    cloth_rgb_mean = np.round(normal_rgb[cloth_n].mean(axis=0), 2).tolist()
    cloth_rgb_std = np.round(normal_rgb[cloth_n].std(axis=0), 2).tolist()
    emb_rgb_std = np.round(normal_rgb[emb_n].std(axis=0), 2).tolist()
    emb_tilt_p95 = float(np.percentile(np.hypot(tx[emb_n], ty[emb_n]), 95))
    cloth_tilt_p95 = float(np.percentile(np.hypot(tx[cloth_n], ty[cloth_n]), 95))
    print(
        f"[Normal] {W_p}x{H_p} saved ({normal_path.stat().st_size:,} B, {time.perf_counter()-t_n:.2f}s)\n"
        f"  cloth RGB mean={cloth_rgb_mean}, std={cloth_rgb_std}, tilt_p95={cloth_tilt_p95:.4f}\n"
        f"  emb   RGB std ={emb_rgb_std}, tilt_p95={emb_tilt_p95:.4f}",
        flush=True,
    )

    # Save preview sheet of normal.png (overview + main motif zoom + detail zoom)
    prev_full = cv2.resize(normal_rgb, (1026, 934), interpolation=cv2.INTER_AREA)
    mx0, my0, mx1, my1 = box_main
    dx0_b, dy0_b, dx1_b, dy1_b = box_detail
    zoom_flower = cv2.resize(normal_rgb[my0:my1, mx0:mx1], (600, 600), interpolation=cv2.INTER_NEAREST)
    zoom_bud = cv2.resize(normal_rgb[dy0_b:dy1_b, dx0_b:dx1_b], (600, 600), interpolation=cv2.INTER_NEAREST)
    prev_rot = cv2.rotate(prev_full, cv2.ROTATE_90_CLOCKWISE)
    zf_rot = cv2.rotate(zoom_flower, cv2.ROTATE_90_CLOCKWISE)
    zb_rot = cv2.rotate(zoom_bud, cv2.ROTATE_90_CLOCKWISE)

    panel_h = 900
    w_ov = int(round(prev_rot.shape[1] * panel_h / prev_rot.shape[0]))
    ov_r = cv2.resize(prev_rot, (w_ov, panel_h), interpolation=cv2.INTER_AREA)
    z_col = np.vstack([
        cv2.resize(zf_rot, (440, 440), interpolation=cv2.INTER_AREA),
        np.full((20, 440, 3), 24, dtype=np.uint8),
        cv2.resize(zb_rot, (440, 440), interpolation=cv2.INTER_AREA),
    ])
    sheet = np.full((panel_h + 48, w_ov + 16 + 440, 3), 24, dtype=np.uint8)
    sheet[48:, :w_ov] = ov_r
    sheet[48:, w_ov + 16:] = z_col
    cv2.putText(
        sheet,
        f"normal.png preview (rot90CW) | cloth={cloth_rgb_mean} std={cloth_rgb_std} | emb_tilt_p95={emb_tilt_p95:.3f}",
        (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(sheet, "Main motif (normal)", (w_ov + 26, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(sheet, "Detail ROI (normal)", (w_ov + 26, 536), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    prev_path = ap.glb_normal_preview
    cv2.imwrite(str(prev_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    # Also save a small upright check of albedo.png right next to it (optional sanity)
    meta = {
        "albedo_size": [W_a, H_a],
        "albedo_scale": ALBEDO_SCALE,
        "albedo_bytes": albedo_path.stat().st_size,
        "normal_size": [W_p, H_p],
        "normal_bytes": normal_path.stat().st_size,
        "roughness_size": [W_p, H_p],
        "roughness_bytes": rough_path.stat().st_size,
        "mesh_step": MESH_STEP,
        "mesh_verts": int(len(verts_m)),
        "mesh_tris": int(len(faces)),
        "mesh_bytes": mesh_path.stat().st_size,
        "bbox_min_m": [float(x) for x in bbox_min],
        "bbox_max_m": [float(x) for x in bbox_max],
        "bbox_size_m": [float(x) for x in bbox_size],
        "rotation_deg": float(angle_deg),
        "roi_flower_m": roi_flower,
        "roi_bud_stem_m": roi_bud_stem,
        "cloth_normal_rgb_mean": cloth_rgb_mean,
        "cloth_normal_rgb_std": cloth_rgb_std,
        "emb_normal_rgb_std": emb_rgb_std,
        "emb_tilt_p95": emb_tilt_p95,
        "cloth_tilt_p95": cloth_tilt_p95,
        "tbn_handedness_dot": hand_dot,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    ap.assets_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nALL ASSETS DONE in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
