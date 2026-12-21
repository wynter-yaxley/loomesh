"""Step 6A: Macro cloth-wrinkle flattening with micro embroidery stitch preservation.

Produces under ArtifactPaths (processed/, textures/, cache/, qa/):
  - processed/<stem>_flattened_colored.ply
  - cache/flatten_surface.npz
  - cache/mesh_data_flat.npz
  - textures/normal_flat.png
  - qa/assets_meta_flat.json
  - qa/flatten_check.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_closing, gaussian_filter
from scipy.sparse.linalg import spsolve

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

# Flattening parameters (tuned via sweep on 257x234 TPS grid)
TPS_STEP = 8
EMB_THRESH = 0.08
EMB_DILATE_PX = 10      # 1.50 mm margin around embroidery contours
GAP_EMB_THRESH = 0.03   # pure white cloth bays inside petals
TPS_LAM2_SWEEP = (1.0, 2.0, 8.0)
TPS_LAM2_CHOSEN = 1.0   # cloth std=0.0194 mm, p99-p1=0.1074 mm, preserves full stitch relief
TPS_LAM1 = 1e-4

# GLB mesh / normal settings matching step5_build_glb_assets.py
MESH_STEP = 4
CHUNK_SIZE = 2_000_000
HEIGHT_PRE_SIGMA_PX = 1.0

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


def parse_ply_layout(path: Path):
    n_verts = None
    n_faces = None
    in_vertex = False
    is_little = False
    props = []
    header_chunks = []
    with open(path, "rb") as f:
        while True:
            line_b = f.readline()
            if not line_b:
                raise ValueError("Unexpected EOF before end_header")
            header_chunks.append(line_b)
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
                elif parts[1] == "face":
                    n_faces = int(parts[2])
                    in_vertex = False
                else:
                    in_vertex = False
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List property not supported for vertex: {line}")
                props.append((parts[2], "<" + PLY_TYPE_MAP[parts[1]]))
    if not is_little or n_verts is None or not props:
        raise ValueError("Failed to parse valid binary_little_endian PLY layout")
    return n_verts, n_faces, np.dtype(props), data_offset, b"".join(header_chunks)


def norm_gaussian_filter(arr: np.ndarray, mask_f: np.ndarray, sigma: float) -> np.ndarray:
    num = gaussian_filter(arr * mask_f, sigma=sigma, mode="nearest")
    den = gaussian_filter(mask_f, sigma=sigma, mode="nearest")
    out = np.zeros_like(arr, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-6)
    return out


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


def map_ply_grid_to_dng(
    col: np.ndarray,
    row: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    H_ply_to_dng: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact same mapping as step5_build_glb_assets.py: (col,row) -> +(flow_dx,flow_dy) -> H_ply_to_dng."""
    dxf = bilinear_sample_f32(flow_dx, col, row)
    dyf = bilinear_sample_f32(flow_dy, col, row)
    col_s = col.astype(np.float64) + dxf.astype(np.float64)
    row_s = row.astype(np.float64) + dyf.astype(np.float64)
    H = H_ply_to_dng
    hx = H[0, 0] * col_s + H[0, 1] * row_s + H[0, 2]
    hy = H[1, 0] * col_s + H[1, 1] * row_s + H[1, 2]
    hw = H[2, 0] * col_s + H[2, 1] * row_s + H[2, 2]
    return hx / hw, hy / hw


def compute_upright_rotation_2d(H_ply_to_dng: np.ndarray, cx: float, cy: float) -> tuple[np.ndarray, float]:
    eps = 1.0

    def proj(x, y):
        hx = H_ply_to_dng[0, 0] * x + H_ply_to_dng[0, 1] * y + H_ply_to_dng[0, 2]
        hy = H_ply_to_dng[1, 0] * x + H_ply_to_dng[1, 1] * y + H_ply_to_dng[1, 2]
        hw = H_ply_to_dng[2, 0] * x + H_ply_to_dng[2, 1] * y + H_ply_to_dng[2, 2]
        return np.array([hx / hw, hy / hw], dtype=np.float64)

    d_dng_du = (proj(cx + eps, cy) - proj(cx - eps, cy)) / (2.0 * eps)
    d_dng_dv = (proj(cx, cy - eps) - proj(cx, cy + eps)) / (2.0 * eps)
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


def build_tps_operators(gh: int, gw: int):
    """Build sparse 1st-order gradient energy G and 2nd-order thin-plate bending energy B."""
    n = gh * gw
    idx = np.arange(n, dtype=np.int32).reshape(gh, gw)

    r_x = np.repeat(np.arange(gh * (gw - 1)), 2)
    c_x = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1).ravel()
    Dx = sparse.csr_matrix((np.tile([-1.0, 1.0], gh * (gw - 1)), (r_x, c_x)), shape=(gh * (gw - 1), n))

    r_y = np.repeat(np.arange((gh - 1) * gw), 2)
    c_y = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1).ravel()
    Dy = sparse.csr_matrix((np.tile([-1.0, 1.0], (gh - 1) * gw), (r_y, c_y)), shape=((gh - 1) * gw, n))
    G = (Dx.T @ Dx + Dy.T @ Dy).tocsc()

    r_xx = np.repeat(np.arange(gh * (gw - 2)), 3)
    c_xx = np.stack([idx[:, :-2].ravel(), idx[:, 1:-1].ravel(), idx[:, 2:].ravel()], axis=1).ravel()
    Dxx = sparse.csr_matrix((np.tile([1.0, -2.0, 1.0], gh * (gw - 2)), (r_xx, c_xx)), shape=(gh * (gw - 2), n))

    r_yy = np.repeat(np.arange((gh - 2) * gw), 3)
    c_yy = np.stack([idx[:-2, :].ravel(), idx[1:-1, :].ravel(), idx[2:, :].ravel()], axis=1).ravel()
    Dyy = sparse.csr_matrix((np.tile([1.0, -2.0, 1.0], (gh - 2) * gw), (r_yy, c_yy)), shape=((gh - 2) * gw, n))

    r_xy = np.repeat(np.arange((gh - 1) * (gw - 1)), 4)
    c_xy = np.stack(
        [idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()],
        axis=1,
    ).ravel()
    Dxy = sparse.csr_matrix(
        (np.tile([1.0, -1.0, -1.0, 1.0], (gh - 1) * (gw - 1)), (r_xy, c_xy)),
        shape=((gh - 1) * (gw - 1), n),
    )
    B = (Dxx.T @ Dxx + 2.0 * (Dxy.T @ Dxy) + Dyy.T @ Dyy).tocsc()
    return G, B


def downsample_weighted(arr: np.ndarray, mask: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    H_p, W_p = arr.shape
    gh = (H_p + step - 1) // step
    gw = (W_p + step - 1) // step
    rr = np.arange(H_p) // step
    cc = np.arange(W_p) // step
    gidx = (rr[:, None] * gw + cc[None, :]).ravel()
    m = mask.ravel()
    tot = np.bincount(gidx, minlength=gh * gw)
    cnt = np.bincount(gidx[m], minlength=gh * gw)
    sh = np.bincount(gidx[m], weights=arr.ravel()[m].astype(np.float64), minlength=gh * gw)
    h_ds = np.zeros(gh * gw, dtype=np.float64)
    w_ds = np.zeros(gh * gw, dtype=np.float64)
    ok = cnt > 0
    h_ds[ok] = sh[ok] / cnt[ok]
    w_ds[ok] = cnt[ok] / tot[ok]
    return h_ds.reshape(gh, gw), w_ds.reshape(gh, gw)


def main() -> None:
    p = argparse.ArgumentParser(description="Step 6a: Flatten macro cloth wrinkles and build flat PBR assets")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--lam2", type=float, default=TPS_LAM2_CHOSEN, help="Chosen biharmonic TPS smoothness lam2")
    args = p.parse_args()
    lam2_chosen = float(args.lam2)

    ap = ArtifactPaths(args.artifact_dir)
    ap.ensure_dirs()
    SRC_PLY = ap.colored_ply
    OUT_PLY = ap.flattened_colored_ply

    t0 = time.perf_counter()

    # 1. Load upstream data
    frame_npz = np.load(ap.ply_frame)
    frame = {k: frame_npz[k] for k in frame_npz.files}
    maps = np.load(ap.ply_maps)
    al = np.load(ap.alignment_result, allow_pickle=True)

    origin = frame["origin"].astype(np.float64)
    basis = frame["basis"].astype(np.float64)
    ortho_err = float(np.max(np.abs(basis @ basis.T - np.eye(3))))
    assert ortho_err < 1e-6, f"basis not orthonormal: {ortho_err}"

    u_min = float(frame["u_min"])
    v_max = float(frame["v_max"])
    mm_per_px = float(frame["mm_per_px"])
    height_map = maps["height_map"].astype(np.float32)
    valid_mask = maps["valid_mask"].astype(bool)
    inner_mask = maps["inner_mask"].astype(bool)
    normal_hf = maps["normal_hf"].astype(np.float32)
    H_p, W_p = height_map.shape
    assert H_p == int(frame["grid_h"]) and W_p == int(frame["grid_w"])

    H_ply_to_dng = al["H_ply_to_dng"].astype(np.float64)
    flow_dx = al["flow_dx"].astype(np.float32)
    flow_dy = al["flow_dy"].astype(np.float32)
    dng_feat = np.load(ap.dng_feat).astype(np.float32)

    print(f"[Load] PLY grid={W_p}x{H_p}, mm/px={mm_per_px}, ortho_err={ortho_err:.2e}", flush=True)

    # 2. Build embroidery exclusion mask & pure white cloth fit mask
    t_m = time.perf_counter()
    col_1, row_1 = np.meshgrid(np.arange(W_p, dtype=np.float32), np.arange(H_p, dtype=np.float32))
    dng_x_1, dng_y_1 = map_ply_grid_to_dng(col_1, row_1, flow_dx, flow_dy, H_ply_to_dng)
    emb_mask_raw = np.clip(
        bilinear_sample_f32(dng_feat, dng_x_1.astype(np.float32), dng_y_1.astype(np.float32)),
        0.0,
        1.0,
    )
    emb_mask = emb_mask_raw > EMB_THRESH
    from scipy.ndimage import binary_fill_holes

    # Fill strictly enclosed holes inside solid embroidery motifs (e.g. interior background cutouts)
    # so they are never misclassified as flat background cloth anchors during TPS fitting.
    # Open bays between separate leaves/petals are NOT closed holes and remain unaffected.
    emb_filled = binary_fill_holes(emb_mask).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EMB_DILATE_PX + 1, 2 * EMB_DILATE_PX + 1))
    emb_exclude_mask = cv2.dilate(emb_filled, k_dil).astype(bool)

    nhf_cloth_p90 = float(np.percentile(normal_hf[valid_mask & (~emb_exclude_mask)], 90))
    gap_cloth_anchor = (
        valid_mask
        & (emb_filled == 0)
        & (emb_mask_raw < GAP_EMB_THRESH)
        & (normal_hf < nhf_cloth_p90)
    )
    cloth_fit_mask = (valid_mask & (~emb_exclude_mask)) | gap_cloth_anchor

    emb_eval_mask = valid_mask & (emb_mask_raw > 0.35)
    emb_eval_55 = valid_mask & (emb_mask_raw > 0.55)
    raw_c = height_map[cloth_fit_mask]
    raw_p1, raw_p50, raw_p99 = np.percentile(raw_c, [1, 50, 99])
    raw_std = float(raw_c.std())
    raw_p99_p1 = float(raw_p99 - raw_p1)
    print(
        f"[Mask] emb>0.08={int((valid_mask & emb_mask).sum()):,}, "
        f"cloth_fit={int(cloth_fit_mask.sum()):,} (gaps_added={int((gap_cloth_anchor & emb_exclude_mask).sum()):,}, "
        f"nhf_p90={nhf_cloth_p90:.4f}) | {time.perf_counter()-t_m:.2f}s\n"
        f"  RAW cloth: std={raw_std:.4f} mm, p1={raw_p1:.4f}, p50={raw_p50:.4f}, p99={raw_p99:.4f}, p99-p1={raw_p99_p1:.4f} mm",
        flush=True,
    )

    # 3. Weighted biharmonic thin-plate spline fit on step=8 grid
    t_tps = time.perf_counter()
    h_ds, w_ds = downsample_weighted(height_map, cloth_fit_mask, TPS_STEP)
    gh, gw = h_ds.shape
    G, B = build_tps_operators(gh, gw)
    W_diag = sparse.diags(w_ds.ravel(), 0, format="csc")
    rhs = (w_ds * h_ds).ravel()

    yc_1d = (np.arange(H_p, dtype=np.float32) + 0.5) / float(TPS_STEP) - 0.5
    xc_1d = (np.arange(W_p, dtype=np.float32) + 0.5) / float(TPS_STEP) - 0.5
    mx = np.broadcast_to(xc_1d[None, :], (H_p, W_p)).astype(np.float32)
    my = np.broadcast_to(yc_1d[:, None], (H_p, W_p)).astype(np.float32)

    sweep_results = []
    f_full_chosen = None
    # Auto-detect main motif region (largest connected component of emb_eval_mask)
    _n_cc, _cc_lbl, _cc_st, _ = cv2.connectedComponentsWithStats(emb_eval_mask.astype(np.uint8), connectivity=8)
    if _n_cc > 1:
        _best_cid = 1 + int(np.argmax(_cc_st[1:, cv2.CC_STAT_AREA]))
        main_motif_mask = (_cc_lbl == _best_cid) & emb_eval_mask
    else:
        main_motif_mask = emb_eval_mask

    print(f"[TPS] Solving on {gw}x{gh} grid (step={TPS_STEP}, {TPS_STEP*mm_per_px:.2f} mm/cell)...", flush=True)
    for lam2 in TPS_LAM2_SWEEP:
        ts = time.perf_counter()
        A = (W_diag + lam2 * B + TPS_LAM1 * G).tocsc()
        f_ds = spsolve(A, rhs, permc_spec="MMD_AT_PLUS_A").reshape(gh, gw).astype(np.float32)
        f_full = cv2.remap(f_ds, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        hf = height_map - f_full
        cf = hf[cloth_fit_mask]
        ef = hf[emb_eval_mask]
        ef55 = hf[emb_eval_55]
        fl = hf[main_motif_mask]
        cp = np.percentile(cf, [1, 50, 99])
        ep = np.percentile(ef, [10, 50, 90, 95])
        ep55 = np.percentile(ef55, [10, 50, 90, 95])
        flp = np.percentile(fl, [10, 50, 90, 95])
        rec = {
            "lam2": float(lam2),
            "lam1": float(TPS_LAM1),
            "solve_sec": round(time.perf_counter() - ts, 2),
            "cloth_std_mm": round(float(cf.std()), 5),
            "cloth_p99_p1_mm": round(float(cp[2] - cp[0]), 5),
            "emb35_p10_50_90_95_mm": [round(float(x), 4) for x in ep],
            "emb35_mean_mm": round(float(ef.mean()), 4),
            "emb55_p10_50_90_95_mm": [round(float(x), 4) for x in ep55],
            "emb55_mean_mm": round(float(ef55.mean()), 4),
            "flower_p10_50_90_95_mm": [round(float(x), 4) for x in flp],
            "flower_mean_mm": round(float(fl.mean()), 4),
        }
        sweep_results.append(rec)
        print(
            f"  lam2={lam2:4.1f} ({rec['solve_sec']:.2f}s) | cloth std={rec['cloth_std_mm']:.4f} p99-p1={rec['cloth_p99_p1_mm']:.4f} | "
            f"emb>0.35 p10/50/90/95={rec['emb35_p10_50_90_95_mm']} mean={rec['emb35_mean_mm']:.4f} | "
            f"flower mean={rec['flower_mean_mm']:.4f}",
            flush=True,
        )
        if abs(lam2 - lam2_chosen) < 1e-9:
            f_full_chosen = f_full

    assert f_full_chosen is not None
    f_full = f_full_chosen
    height_flat = (height_map - f_full).astype(np.float32)

    # Exact partial derivatives in local (u, v) frame (mm/mm):
    # u = u_min + col * mm_per_px  => fu = +df/dcol / mm_per_px
    # v = v_max - row * mm_per_px  => fv = -df/drow / mm_per_px
    fu = (np.gradient(f_full, axis=1) / mm_per_px).astype(np.float32)
    fv = (-np.gradient(f_full, axis=0) / mm_per_px).astype(np.float32)
    print(
        f"[Deriv] TPS total={time.perf_counter()-t_tps:.2f}s | chosen lam2={lam2_chosen} | "
        f"|fu| p99={np.percentile(np.abs(fu[valid_mask]), 99):.4f}, |fv| p99={np.percentile(np.abs(fv[valid_mask]), 99):.4f}",
        flush=True,
    )

    # Verify derivative sign convention on synthetic plane f = 0.2*u - 0.3*v
    u_test = u_min + np.arange(50, dtype=np.float64)[None, :] * mm_per_px
    v_test = v_max - np.arange(50, dtype=np.float64)[:, None] * mm_per_px
    f_test = 0.2 * u_test - 0.3 * v_test
    fu_t = float(np.median(np.gradient(f_test, axis=1) / mm_per_px))
    fv_t = float(np.median(-np.gradient(f_test, axis=0) / mm_per_px))
    assert abs(fu_t - 0.2) < 1e-6 and abs(fv_t - (-0.3)) < 1e-6, f"Derivative sign error: {fu_t}, {fv_t}"

    # 4. Stream full 9M-vertex colored PLY: flatten positions, inverse-transpose normals, aggregate N'_high
    t_ply = time.perf_counter()
    n_verts, n_faces, v_dtype, data_offset, header_bytes = parse_ply_layout(SRC_PLY)
    src_size = SRC_PLY.stat().st_size
    face_offset = data_offset + n_verts * v_dtype.itemsize
    print(f"[PLY] Streaming {n_verts:,} verts, {n_faces:,} faces from {SRC_PLY.name} ({src_size:,} B)...", flush=True)

    origin_f32 = origin.astype(np.float32)
    basis_f32 = basis.astype(np.float32)
    u_min_f32 = np.float32(u_min)
    v_max_f32 = np.float32(v_max)
    inv_res = np.float32(1.0 / mm_per_px)
    ew = basis[2]  # float64
    eu = basis[0]
    ev = basis[1]

    n_pix = H_p * W_p
    cnt_n = np.zeros(n_pix, dtype=np.int32)
    sum_nu = np.zeros(n_pix, dtype=np.float64)
    sum_nv = np.zeros(n_pix, dtype=np.float64)
    sum_nw = np.zeros(n_pix, dtype=np.float64)

    verts_in = np.memmap(SRC_PLY, dtype=v_dtype, mode="r", offset=data_offset, shape=(n_verts,))
    with open(OUT_PLY, "wb") as fout:
        fout.write(header_bytes)
        for start in range(0, n_verts, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_verts)
            vc = verts_in[start:end]
            out_chunk = np.array(vc, copy=True)

            # Local (u, v) coordinates
            dx = vc["x"].astype(np.float64) - origin[0]
            dy = vc["y"].astype(np.float64) - origin[1]
            dz = vc["z"].astype(np.float64) - origin[2]
            u = dx * eu[0] + dy * eu[1] + dz * eu[2]
            v = dx * ev[0] + dy * ev[1] + dz * ev[2]

            col_f = (u - u_min) * (1.0 / mm_per_px)
            row_f = (v_max - v) * (1.0 / mm_per_px)

            # Bilinear sample f, fu, fv
            f_s = bilinear_sample_f32(f_full, col_f, row_f).astype(np.float64)
            fu_s = bilinear_sample_f32(fu, col_f, row_f).astype(np.float64)
            fv_s = bilinear_sample_f32(fv, col_f, row_f).astype(np.float64)

            # Flatten position: p' = p - f * e_w (exact, zero round-trip error in u, v!)
            out_chunk["x"] = (vc["x"].astype(np.float64) - f_s * ew[0]).astype(np.float32)
            out_chunk["y"] = (vc["y"].astype(np.float64) - f_s * ew[1]).astype(np.float32)
            out_chunk["z"] = (vc["z"].astype(np.float64) - f_s * ew[2]).astype(np.float32)

            # Inverse-transpose normal correction in local frame:
            # nu' = nu + fu * nw, nv' = nv + fv * nw, nw' = nw
            nx = vc["nx"].astype(np.float64)
            ny = vc["ny"].astype(np.float64)
            nz = vc["nz"].astype(np.float64)
            nu = nx * eu[0] + ny * eu[1] + nz * eu[2]
            nv = nx * ev[0] + ny * ev[1] + nz * ev[2]
            nw = nx * ew[0] + ny * ew[1] + nz * ew[2]

            nu_p = nu + fu_s * nw
            nv_p = nv + fv_s * nw
            nw_p = nw
            n_len = np.sqrt(nu_p * nu_p + nv_p * nv_p + nw_p * nw_p)
            good_n = n_len > 1e-12
            nu_p[good_n] /= n_len[good_n]
            nv_p[good_n] /= n_len[good_n]
            nw_p[good_n] /= n_len[good_n]

            # Transform corrected normal back to world frame (preserving original orientation for winding)
            out_chunk["nx"] = (nu_p * eu[0] + nv_p * ev[0] + nw_p * ew[0]).astype(np.float32)
            out_chunk["ny"] = (nu_p * eu[1] + nv_p * ev[1] + nw_p * ew[1]).astype(np.float32)
            out_chunk["nz"] = (nu_p * eu[2] + nv_p * ev[2] + nw_p * ew[2]).astype(np.float32)

            fout.write(out_chunk.tobytes())

            # Aggregate flattened local normals onto 2052x1867 grid for normal_flat.png
            col_i = np.clip(np.rint(col_f).astype(np.int32), 0, W_p - 1)
            row_i = np.clip(np.rint(row_f).astype(np.int32), 0, H_p - 1)
            gidx = row_i * W_p + col_i
            cnt_n += np.bincount(gidx, minlength=n_pix).astype(np.int32)
            sum_nu += np.bincount(gidx, weights=nu_p, minlength=n_pix)
            sum_nv += np.bincount(gidx, weights=nv_p, minlength=n_pix)
            sum_nw += np.bincount(gidx, weights=nw_p, minlength=n_pix)

        # Copy exact face block verbatim
        with open(SRC_PLY, "rb") as fin:
            fin.seek(face_offset)
            buf_sz = 64 * 1024 * 1024
            while True:
                buf = fin.read(buf_sz)
                if not buf:
                    break
                fout.write(buf)

    del verts_in
    out_size = OUT_PLY.stat().st_size
    assert out_size == src_size, f"PLY byte size mismatch! out={out_size:,} vs src={src_size:,}"
    print(f"[PLY] Wrote {OUT_PLY} ({out_size:,} B == src EXACT!) in {time.perf_counter()-t_ply:.2f}s", flush=True)

    # Finalize aggregated high-res flattened normals N'_high
    cnt_2d = cnt_n.reshape(H_p, W_p)
    raw_valid = cnt_2d > 0
    nu_map = np.zeros((H_p, W_p), dtype=np.float32)
    nv_map = np.zeros((H_p, W_p), dtype=np.float32)
    nw_map = np.zeros((H_p, W_p), dtype=np.float32)
    inv_cnt = np.zeros((H_p, W_p), dtype=np.float64)
    inv_cnt[raw_valid] = 1.0 / cnt_2d[raw_valid]
    nu_map[raw_valid] = sum_nu.reshape(H_p, W_p)[raw_valid] * inv_cnt[raw_valid]
    nv_map[raw_valid] = sum_nv.reshape(H_p, W_p)[raw_valid] * inv_cnt[raw_valid]
    nw_map[raw_valid] = sum_nw.reshape(H_p, W_p)[raw_valid] * inv_cnt[raw_valid]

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

    mean_nw_raw = float(nw_map[good].mean())
    flipped_to_plus_w = False
    if mean_nw_raw < 0.0:
        print(f"[Normals] mean_nw={mean_nw_raw:.4f} < 0, flipping N'_high to +w for tangent-space map", flush=True)
        nu_map[good] = -nu_map[good]
        nv_map[good] = -nv_map[good]
        nw_map[good] = -nw_map[good]
        flipped_to_plus_w = True
    N_high = np.stack([nu_map, nv_map, nw_map], axis=-1)
    N_high[~good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    print(f"[Normals] Flattened N'_high ready | raw_valid={int(raw_valid.sum()):,}, mean_nw_after={float(nw_map[good].mean()):.4f}", flush=True)

    # 5. Build flattened GLB mesh (step=4, upright rotation, meters, identical UVs to step5)
    t_mesh = time.perf_counter()
    h_smooth = norm_gaussian_filter(height_flat, valid_mask.astype(np.float32), sigma=HEIGHT_PRE_SIGMA_PX)
    h_smooth[~valid_mask] = 0.0

    rows_s = np.arange(0, H_p, MESH_STEP, dtype=np.int32)
    cols_s = np.arange(0, W_p, MESH_STEP, dtype=np.int32)
    gh_m, gw_m = len(rows_s), len(cols_s)
    rr_s, cc_s = np.meshgrid(rows_s, cols_s, indexing="ij")

    valid_s = valid_mask[rr_s, cc_s]
    u_s = u_min + cc_s.astype(np.float64) * mm_per_px
    v_s = v_max - rr_s.astype(np.float64) * mm_per_px
    w_s = h_smooth[rr_s, cc_s].astype(np.float64)

    q_ok = valid_s[:-1, :-1] & valid_s[1:, :-1] & valid_s[1:, 1:] & valid_s[:-1, 1:]
    qi, qj = np.nonzero(q_ok)
    idx_grid = np.arange(gh_m * gw_m, dtype=np.int32).reshape(gh_m, gw_m)
    q00 = idx_grid[qi, qj]
    q10 = idx_grid[qi + 1, qj]
    q11 = idx_grid[qi + 1, qj + 1]
    q01 = idx_grid[qi, qj + 1]
    faces_full = np.vstack([
        np.stack([q00, q10, q11], axis=1),
        np.stack([q00, q11, q01], axis=1),
    ]).astype(np.int32)

    P_grid_uvw = np.stack([u_s, v_s, w_s], axis=-1).reshape(-1, 3)
    e1 = P_grid_uvw[faces_full[:, 1]] - P_grid_uvw[faces_full[:, 0]]
    e2 = P_grid_uvw[faces_full[:, 2]] - P_grid_uvw[faces_full[:, 0]]
    fn = np.cross(e1, e2)
    vn_grid = np.zeros_like(P_grid_uvw, dtype=np.float64)
    np.add.at(vn_grid, faces_full[:, 0], fn)
    np.add.at(vn_grid, faces_full[:, 1], fn)
    np.add.at(vn_grid, faces_full[:, 2], fn)
    vn_len = np.linalg.norm(vn_grid, axis=1, keepdims=True)
    vn_has = vn_len[:, 0] > 1e-12
    vn_grid[vn_has] /= vn_len[vn_has]
    vn_grid[~vn_has] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    vn_grid_2d = vn_grid.reshape(gh_m, gw_m, 3).astype(np.float32)

    used_mask = np.zeros(gh_m * gw_m, dtype=bool)
    used_mask[faces_full.ravel()] = True
    remap = np.full(gh_m * gw_m, -1, dtype=np.int32)
    used_ids = np.nonzero(used_mask)[0]
    remap[used_ids] = np.arange(len(used_ids), dtype=np.int32)
    faces = remap[faces_full].astype(np.int32)

    u_v = u_s.ravel()[used_ids]
    v_v = v_s.ravel()[used_ids]
    w_v = w_s.ravel()[used_ids]
    col_v = cc_s.ravel()[used_ids].astype(np.float32)
    row_v = rr_s.ravel()[used_ids].astype(np.float32)

    u_uv = (col_v + 0.5) / float(W_p)
    v_uv = 1.0 - (row_v + 0.5) / float(H_p)
    uvs = np.stack([u_uv, v_uv], axis=1).astype(np.float32)

    cx_emb = float(col_v.mean())
    cy_emb = float(row_v.mean())
    R2, angle_deg = compute_upright_rotation_2d(H_ply_to_dng, cx_emb, cy_emb)

    xy_rot = (np.stack([u_v, v_v], axis=1) @ R2.T) / 1000.0
    z_m = w_v / 1000.0
    verts_m = np.column_stack([xy_rot[:, 0], xy_rot[:, 1], z_m]).astype(np.float64)
    center = 0.5 * (verts_m.min(axis=0) + verts_m.max(axis=0))
    verts_m = (verts_m - center).astype(np.float32)
    bbox_min = verts_m.min(axis=0)
    bbox_max = verts_m.max(axis=0)
    bbox_size = bbox_max - bbox_min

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

    roi_flower = roi_center(*roi_box_at(0.52, 0.44))
    roi_bud_stem = roi_center(*roi_box_at(0.22, 0.85))

    mesh_path = ap.mesh_data_flat
    np.savez(
        mesh_path,
        vertices=verts_m,
        faces=faces,
        uvs=uvs,
        rotation_2d=R2.astype(np.float64),
        rotation_deg=np.float64(angle_deg),
        center_offset_m=center.astype(np.float64),
    )
    print(
        f"[Mesh] {len(verts_m):,} verts, {len(faces):,} tris, rot={angle_deg:.3f} deg | "
        f"bbox_size_m=({bbox_size[0]:.4f}, {bbox_size[1]:.4f}, {bbox_size[2]:.4f}) | {time.perf_counter()-t_mesh:.2f}s",
        flush=True,
    )

    # 6. Build tangent-space normal_flat.png (N'_high projected onto flattened low-mesh TBN)
    t_n = time.perf_counter()
    gx_1 = col_1 / float(MESH_STEP)
    gy_1 = row_1 / float(MESH_STEP)
    N_low = np.empty((H_p, W_p, 3), dtype=np.float32)
    for k in range(3):
        N_low[..., k] = bilinear_sample_f32(vn_grid_2d[..., k], gx_1, gy_1)
    nl_len = np.linalg.norm(N_low, axis=-1, keepdims=True)
    nl_good = nl_len[..., 0] > 1e-6
    N_low[nl_good] /= nl_len[nl_good]
    N_low[~nl_good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    eu_dot_n = N_low[..., 0:1]
    T_low = np.empty_like(N_low)
    T_low[..., 0] = 1.0 - eu_dot_n[..., 0] * N_low[..., 0]
    T_low[..., 1] = -eu_dot_n[..., 0] * N_low[..., 1]
    T_low[..., 2] = -eu_dot_n[..., 0] * N_low[..., 2]
    tl_len = np.linalg.norm(T_low, axis=-1, keepdims=True)
    tl_good = tl_len[..., 0] > 1e-6
    T_low[tl_good] /= tl_len[tl_good]
    T_low[~tl_good] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    B_low = np.cross(N_low, T_low)
    hand_dot = float(np.sum(np.cross(T_low, B_low) * N_low, axis=-1)[inner_mask].mean())

    tx = np.sum(N_high * T_low, axis=-1)
    ty = np.sum(N_high * B_low, axis=-1)
    tz = np.sum(N_high * N_low, axis=-1)
    tz = np.maximum(tz, 0.25)
    t_len = np.sqrt(tx * tx + ty * ty + tz * tz)
    tx /= t_len
    ty /= t_len
    tz /= t_len

    n_safe = cv2.erode((valid_mask & closed_mask).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
    tx[~n_safe] = 0.0
    ty[~n_safe] = 0.0
    tz[~n_safe] = 1.0

    # Sign correlation check: compare tangent-space (tx, ty) vs negative gradient of residual height_flat
    # (micro-relief = height_flat - h_smooth_low; also check total height_flat negative gradient!)
    neg_dh_du = -(np.gradient(height_flat, axis=1) / mm_per_px)
    neg_dh_dv = (np.gradient(height_flat, axis=0) / mm_per_px)  # -(-d/drow) = +d/drow
    res_hf = height_flat - h_smooth  # pure sub-step=4 detail isn't in h_smooth, check against full height_flat minus TPS of step=4
    h_low_on_full = cv2.resize(
        h_smooth[rows_s[:, None], cols_s[None, :]], (W_p, H_p), interpolation=cv2.INTER_LINEAR
    )
    res_micro = height_flat - h_low_on_full
    neg_dres_du = -(np.gradient(res_micro, axis=1) / mm_per_px)
    neg_dres_dv = (np.gradient(res_micro, axis=0) / mm_per_px)

    chk_m = inner_mask & n_safe & (emb_mask_raw > 0.35)
    corr_tx_du = float(np.corrcoef(tx[chk_m], neg_dh_du[chk_m])[0, 1])
    corr_ty_dv = float(np.corrcoef(ty[chk_m], neg_dh_dv[chk_m])[0, 1])
    corr_micro_du = float(np.corrcoef(tx[chk_m], neg_dres_du[chk_m])[0, 1])
    corr_micro_dv = float(np.corrcoef(ty[chk_m], neg_dres_dv[chk_m])[0, 1])
    # Also check raw N_high (nu, nv) vs (-dh/du, -dh/dv) on total height_flat (both raw and s=1 smoothed for weave-grain robustness)!
    corr_nh_u = float(np.corrcoef(N_high[chk_m, 0], neg_dh_du[chk_m])[0, 1])
    corr_nh_v = float(np.corrcoef(N_high[chk_m, 1], neg_dh_dv[chk_m])[0, 1])
    hf_s1 = gaussian_filter(height_flat, 1.0)
    neg_dhs1_du = -(np.gradient(hf_s1, axis=1) / mm_per_px)
    neg_dhs1_dv = (np.gradient(hf_s1, axis=0) / mm_per_px)
    nu_s1 = gaussian_filter(N_high[..., 0], 1.0)
    nv_s1 = gaussian_filter(N_high[..., 1], 1.0)
    corr_nh_s1_u = float(np.corrcoef(nu_s1[chk_m], neg_dhs1_du[chk_m])[0, 1])
    corr_nh_s1_v = float(np.corrcoef(nv_s1[chk_m], neg_dhs1_dv[chk_m])[0, 1])

    normal_rgb = np.stack([
        np.clip(np.rint((tx * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((ty * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.rint((tz * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).astype(np.uint8)
    normal_path = ap.normal_flat_png
    cv2.imwrite(str(normal_path), cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])

    cloth_n = inner_mask & n_safe & (emb_mask_raw < 0.05)
    emb_n = inner_mask & n_safe & (emb_mask_raw > 0.55)
    cloth_rgb_mean = np.round(normal_rgb[cloth_n].mean(axis=0), 2).tolist()
    cloth_rgb_std = np.round(normal_rgb[cloth_n].std(axis=0), 2).tolist()
    emb_rgb_std = np.round(normal_rgb[emb_n].std(axis=0), 2).tolist()
    emb_tilt_p95 = float(np.percentile(np.hypot(tx[emb_n], ty[emb_n]), 95))
    cloth_tilt_p95 = float(np.percentile(np.hypot(tx[cloth_n], ty[cloth_n]), 95))

    print(
        f"[Normal] {normal_path.name} ({normal_path.stat().st_size:,} B, {time.perf_counter()-t_n:.2f}s) | TBN dot={hand_dot:.6f}\n"
        f"  cloth RGB mean={cloth_rgb_mean}, std={cloth_rgb_std}, tilt_p95={cloth_tilt_p95:.4f}\n"
        f"  emb   RGB std ={emb_rgb_std}, tilt_p95={emb_tilt_p95:.4f}\n"
        f"  Sign corr vs -grad(h_flat): N'_high raw (u={corr_nh_u:+.4f}, v={corr_nh_v:+.4f}) | "
        f"s=1 (u={corr_nh_s1_u:+.4f}, v={corr_nh_s1_v:+.4f}) | "
        f"tangent (tx={corr_tx_du:+.4f}, ty={corr_ty_dv:+.4f}) | micro (tx={corr_micro_du:+.4f}, ty={corr_micro_dv:+.4f})",
        flush=True,
    )
    assert corr_nh_s1_u > 0.15 and corr_nh_s1_v > 0.15, (
        f"N'_high sign mismatch! s=1 u={corr_nh_s1_u}, v={corr_nh_s1_v}"
    )

    # 7. Save flatten_surface.npz & assets_meta_flat.json
    np.savez_compressed(
        ap.flatten_surface,
        f_full=f_full,
        fu=fu,
        fv=fv,
        cloth_fit_mask=cloth_fit_mask,
        emb_mask=emb_mask,
    )

    cf = height_flat[cloth_fit_mask]
    cp = np.percentile(cf, [1, 50, 99])
    ef = height_flat[emb_eval_mask]
    ep = np.percentile(ef, [5, 10, 50, 90, 95, 99])
    ef55 = height_flat[emb_eval_55]
    ep55 = np.percentile(ef55, [5, 10, 50, 90, 95, 99])
    fl = height_flat[main_motif_mask]
    flp = np.percentile(fl, [5, 10, 50, 90, 95, 99])

    meta = {
        "source_ply": str(SRC_PLY),
        "flattened_ply": str(OUT_PLY),
        "flattened_ply_bytes": int(out_size),
        "albedo_path": str(ap.albedo_png),
        "roughness_path": str(ap.roughness_png),
        "normal_flat_path": str(normal_path),
        "mesh_flat_path": str(mesh_path),
        "mesh_step": MESH_STEP,
        "mesh_verts": int(len(verts_m)),
        "mesh_tris": int(len(faces)),
        "mesh_bytes": int(mesh_path.stat().st_size),
        "normal_size": [W_p, H_p],
        "normal_bytes": int(normal_path.stat().st_size),
        "bbox_min_m": [float(x) for x in bbox_min],
        "bbox_max_m": [float(x) for x in bbox_max],
        "bbox_size_m": [float(x) for x in bbox_size],
        "rotation_deg": float(angle_deg),
        "roi_flower_m": roi_flower,
        "roi_bud_stem_m": roi_bud_stem,
        "tps_params": {
            "grid_step": TPS_STEP,
            "grid_shape_wh": [gw, gh],
            "emb_thresh": EMB_THRESH,
            "emb_dilate_px": EMB_DILATE_PX,
            "emb_dilate_mm": round(EMB_DILATE_PX * mm_per_px, 3),
            "gap_emb_thresh": GAP_EMB_THRESH,
            "gap_nhf_p90": round(nhf_cloth_p90, 5),
            "lam2_chosen": lam2_chosen,
            "lam1": TPS_LAM1,
            "sweep": sweep_results,
        },
        "cloth_stats": {
            "raw_std_mm": round(raw_std, 5),
            "raw_p99_p1_mm": round(raw_p99_p1, 5),
            "raw_p1_50_99_mm": [round(float(x), 4) for x in (raw_p1, raw_p50, raw_p99)],
            "flat_std_mm": round(float(cf.std()), 5),
            "flat_p99_p1_mm": round(float(cp[2] - cp[0]), 5),
            "flat_p1_50_99_mm": [round(float(x), 4) for x in cp],
            "std_reduction_factor": round(raw_std / max(float(cf.std()), 1e-9), 2),
            "p99_p1_reduction_factor": round(raw_p99_p1 / max(float(cp[2] - cp[0]), 1e-9), 2),
        },
        "embroidery_stats": {
            "emb_gt_035_count": int(emb_eval_mask.sum()),
            "emb_gt_035_mean_mm": round(float(ef.mean()), 4),
            "emb_gt_035_p5_10_50_90_95_99_mm": [round(float(x), 4) for x in ep],
            "emb_gt_055_mean_mm": round(float(ef55.mean()), 4),
            "emb_gt_055_p5_10_50_90_95_99_mm": [round(float(x), 4) for x in ep55],
            "main_flower_mean_mm": round(float(fl.mean()), 4),
            "main_flower_p5_10_50_90_95_99_mm": [round(float(x), 4) for x in flp],
        },
        "normal_stats": {
            "raw_mean_nw_before_flip": round(mean_nw_raw, 5),
            "flipped_to_plus_w": flipped_to_plus_w,
            "tbn_handedness_dot": round(hand_dot, 6),
            "cloth_rgb_mean": cloth_rgb_mean,
            "cloth_rgb_std": cloth_rgb_std,
            "emb_rgb_std": emb_rgb_std,
            "cloth_tilt_p95": round(cloth_tilt_p95, 4),
            "emb_tilt_p95": round(emb_tilt_p95, 4),
            "corr_N_high_vs_neg_grad_h_flat_u": round(corr_nh_u, 4),
            "corr_N_high_vs_neg_grad_h_flat_v": round(corr_nh_v, 4),
            "corr_N_high_s1_vs_neg_grad_h_flat_s1_u": round(corr_nh_s1_u, 4),
            "corr_N_high_s1_vs_neg_grad_h_flat_s1_v": round(corr_nh_s1_v, 4),
            "corr_tangent_vs_neg_grad_h_flat_u": round(corr_tx_du, 4),
            "corr_tangent_vs_neg_grad_h_flat_v": round(corr_ty_dv, 4),
            "corr_tangent_vs_neg_grad_micro_u": round(corr_micro_du, 4),
            "corr_tangent_vs_neg_grad_micro_v": round(corr_micro_dv, 4),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    ap.assets_meta_flat.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 8. Generate 4-panel flatten_check.png
    t_fig = time.perf_counter()
    h_raw_vis = np.where(valid_mask, height_map, np.nan)
    f_vis = np.where(valid_mask, f_full, np.nan)
    h_flat_vis = np.where(valid_mask, height_flat, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13.5), dpi=110)

    # Panel 1: Raw height_map
    vmin_r, vmax_r = np.percentile(height_map[valid_mask], [1, 99])
    im0 = axes[0, 0].imshow(h_raw_vis, cmap="viridis", vmin=vmin_r, vmax=vmax_r)
    axes[0, 0].set_title(
        f"1. Raw Height Map (before flattening)\n"
        f"cloth std = {raw_std:.3f} mm | p99-p1 = {raw_p99_p1:.3f} mm",
        fontsize=11, fontweight="bold",
    )
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.042, pad=0.02, label="w (mm)")
    axes[0, 0].axis("off")

    # Panel 2: Fitted TPS cloth surface f(u, v) + embroidery contour
    im1 = axes[0, 1].imshow(f_vis, cmap="viridis", vmin=vmin_r, vmax=vmax_r)
    axes[0, 1].contour(emb_mask.astype(np.uint8), levels=[0.5], colors="white", linewidths=0.55, alpha=0.85)
    axes[0, 1].set_title(
        f"2. Fitted Biharmonic TPS Cloth f(u,v) (lam2={lam2_chosen}, dil={EMB_DILATE_PX}px)\n"
        f"white contour = emb_raw > {EMB_THRESH} (with pure white gap anchors)",
        fontsize=11, fontweight="bold",
    )
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.042, pad=0.02, label="f (mm)")
    axes[0, 1].axis("off")

    # Panel 3: Flattened relative height [-0.5, +0.8] mm
    norm_f = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.8)
    im2 = axes[1, 0].imshow(h_flat_vis, cmap="RdBu_r", norm=norm_f)
    # Auto-place horizontal/vertical profile lines through main embroidery centroid
    _ys_m, _xs_m = np.where(main_motif_mask if main_motif_mask.any() else emb_eval_mask)
    if _ys_m.size > 0:
        fl_row = int(np.clip(round(float(_ys_m.mean())), 0, H_p - 1))
        fl_col = int(np.clip(round(float(_xs_m.mean())), 0, W_p - 1))
    else:
        _ys_v, _xs_v = np.where(valid_mask)
        fl_row = int(round(float(_ys_v.mean())))
        fl_col = int(round(float(_xs_v.mean())))
    axes[1, 0].axhline(fl_row, color="#111111", linestyle="--", linewidth=0.9, alpha=0.75, label=f"H profile y={fl_row}")
    axes[1, 0].axvline(fl_col, color="#006633", linestyle="--", linewidth=0.9, alpha=0.75, label=f"V profile x={fl_col}")
    axes[1, 0].legend(loc="lower right", fontsize=8, framealpha=0.85)
    axes[1, 0].set_title(
        f"3. Flattened Relative Height (w_flat = w - f)\n"
        f"cloth std = {cf.std():.4f} mm ({meta['cloth_stats']['std_reduction_factor']:.1f}x) | "
        f"p99-p1 = {cp[2]-cp[0]:.4f} mm ({meta['cloth_stats']['p99_p1_reduction_factor']:.1f}x)",
        fontsize=11, fontweight="bold",
    )
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.042, pad=0.02, label="w_flat (mm)")
    axes[1, 0].axis("off")

    # Panel 4: Cross-section profiles (dual stacked inside axes[1,1] via inset/subgridspec)
    axes[1, 1].axis("off")
    gs_p = axes[1, 1].get_subplotspec().subgridspec(2, 1, hspace=0.40)
    ax_h = fig.add_subplot(gs_p[0])
    ax_v = fig.add_subplot(gs_p[1])

    # Horizontal profile across flower center & stem
    x_idx = np.arange(W_p)
    x_mm = x_idx * mm_per_px
    vh = valid_mask[fl_row]
    ax_h.plot(x_mm[vh], height_map[fl_row, vh], color="#1f77b4", lw=1.0, alpha=0.85, label="Raw h")
    ax_h.plot(x_mm[vh], f_full[fl_row, vh], color="#ff7f0e", lw=1.2, ls="--", label="Fitted cloth f")
    ax_h.plot(x_mm[vh], height_flat[fl_row, vh], color="#d62728", lw=1.2, label="Flattened w_flat")
    ax_h.fill_between(x_mm, -4, 6, where=emb_mask[fl_row], color="#999999", alpha=0.18, label="Embroidery")
    ax_h.set_ylim(float(np.percentile(height_map[fl_row, vh], 1)) - 1.0, float(np.percentile(height_map[fl_row, vh], 99)) + 1.0)
    ax_h.axhline(0.0, color="k", lw=0.6, alpha=0.5)
    ax_h.set_title(f"4a. Horizontal Profile across Main Flower (row y={fl_row})", fontsize=10, fontweight="bold")
    ax_h.set_ylabel("mm")
    ax_h.grid(True, alpha=0.25)
    ax_h.legend(loc="upper right", ncol=4, fontsize=7.5)

    # Vertical profile across flower center & curved arch stem
    y_idx = np.arange(H_p)
    y_mm = y_idx * mm_per_px
    vv = valid_mask[:, fl_col]
    ax_v.plot(y_mm[vv], height_map[vv, fl_col], color="#1f77b4", lw=1.0, alpha=0.85, label="Raw h")
    ax_v.plot(y_mm[vv], f_full[vv, fl_col], color="#ff7f0e", lw=1.2, ls="--", label="Fitted cloth f")
    ax_v.plot(y_mm[vv], height_flat[vv, fl_col], color="#d62728", lw=1.2, label="Flattened w_flat")
    ax_v.fill_between(y_mm, -4, 6, where=emb_mask[:, fl_col], color="#999999", alpha=0.18, label="Embroidery")
    ax_v.set_ylim(float(np.percentile(height_map[vv, fl_col], 1)) - 1.0, float(np.percentile(height_map[vv, fl_col], 99)) + 1.0)
    ax_v.axhline(0.0, color="k", lw=0.6, alpha=0.5)
    ax_v.set_title(f"4b. Vertical Profile across Main Flower & Stem (col x={fl_col})", fontsize=10, fontweight="bold")
    ax_v.set_xlabel("Position (mm)")
    ax_v.set_ylabel("mm")
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(loc="upper right", ncol=4, fontsize=7.5)

    fig.suptitle(
        "Suzhou Embroidery Cloth Flattening QA (Weighted Biharmonic TPS + Micro Stitch Preservation)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    chk_path = ap.flatten_check
    plt.savefig(chk_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {chk_path} ({chk_path.stat().st_size:,} B, {time.perf_counter()-t_fig:.2f}s)", flush=True)
    print(f"\nALL STEP 6A DONE in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
