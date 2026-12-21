import argparse
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import cv2

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

_parser = argparse.ArgumentParser(description="Step 3a: Coarse + ECC + flow alignment")
_parser.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
_args = _parser.parse_args()
AP = ArtifactPaths(_args.artifact_dir)
AP.ensure_dirs()
WORK = str(AP.cache)
QA_DIR = str(AP.qa)
t_start = time.time()

# ---------------------------------------------------------------------------
# 1. Load upstream inputs
# ---------------------------------------------------------------------------
dng_bgr = cv2.imread(os.path.join(WORK, "dng_srgb.png"))
dng_feat = np.load(os.path.join(WORK, "dng_feat.npy")).astype(np.float32)
m = np.load(os.path.join(WORK, "ply_maps.npz"))
normal_hf = m["normal_hf"].astype(np.float32)
inner_mask = m["inner_mask"].astype(bool)
height_map = m["height_map"].astype(np.float32)
height_hp = m["height_hp"].astype(np.float32)
valid_mask = m["valid_mask"].astype(bool)

H_d, W_d = dng_feat.shape
H_p, W_p = normal_hf.shape
print(f"[Load] DNG={W_d}x{H_d}, PLY={W_p}x{H_p} ({time.time()-t_start:.2f}s)", flush=True)

# ---------------------------------------------------------------------------
# 2. Clean feature construction
# ---------------------------------------------------------------------------
inner_u8 = inner_mask.astype(np.uint8)
kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
inner_clean = cv2.erode(inner_u8, kernel_erode).astype(bool)

vals_in = normal_hf[inner_clean]
p50 = float(np.percentile(vals_in, 50))
p90 = float(np.percentile(vals_in, 90))
p995 = float(np.percentile(vals_in, 99.5))
print(f"[PLY normal_hf] inside clean mask: p50={p50:.4f}, p90={p90:.4f}, p99.5={p995:.4f}", flush=True)

ply_raw = np.where(inner_clean, normal_hf, 0.0).astype(np.float32)
ply_norm = np.clip(ply_raw / max(p995, 1e-6), 0.0, 1.0).astype(np.float32)
ply_sub = np.clip((ply_raw - p50) / max(p995 - p50, 1e-6), 0.0, 1.0).astype(np.float32)
ply_sub[~inner_clean] = 0.0

def norm_grad(img, sigma=2.5, ksize=5, pct=99.5):
    sm = cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=ksize)
    g = np.hypot(gx, gy)
    nz = g[g > 1e-4]
    denom = float(np.percentile(nz, pct)) if nz.size > 0 else 1.0
    return np.clip(g / max(denom, 1e-6), 0.0, 1.0).astype(np.float32)

dng_edge = norm_grad(dng_feat, sigma=2.5, ksize=5, pct=99.5)
dng_mix = (0.5 * dng_feat + 0.5 * dng_edge).astype(np.float32)
dng_mix37 = (0.3 * dng_feat + 0.7 * dng_edge).astype(np.float32)

def robust_bbox(arr, blur_sigma=6.0, thr_rel=0.18, min_area=2000):
    sm = cv2.GaussianBlur(arr, (0, 0), blur_sigma)
    mx = float(sm.max())
    bw = (sm > thr_rel * mx).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 1
    if keep.sum() == 0:
        keep = bw
    ys, xs = np.where(keep > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

db = robust_bbox(dng_feat, blur_sigma=6.0, thr_rel=0.12, min_area=2000)
pb = robust_bbox(ply_sub, blur_sigma=8.0, thr_rel=0.18, min_area=2000)
d_w, d_h = db[2] - db[0], db[3] - db[1]
p_w, p_h = pb[2] - pb[0], pb[3] - pb[1]
d_diag = float(np.hypot(d_w, d_h))
p_diag = float(np.hypot(p_w, p_h))
s_est = d_diag / max(p_diag, 1.0)
print(f"[BBox] DNG={db} ({d_w}x{d_h}, diag={d_diag:.1f})", flush=True)
print(f"[BBox] PLY={pb} ({p_w}x{p_h}, diag={p_diag:.1f})", flush=True)
print(f"[Scale est] dng_px/ply_px = {s_est:.4f}", flush=True)

# ---------------------------------------------------------------------------
# 3. Step A: Global automatic coarse registration (no hardcoded angle!)
# ---------------------------------------------------------------------------
def rotate_with_affine(img, angle_deg):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(np.ceil(h * sin + w * cos))
    nh = int(np.ceil(h * cos + w * sin))
    M[0, 2] += (nw - 1) / 2.0 - cx
    M[1, 2] += (nh - 1) / 2.0 - cy
    rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return rot, M

def coarse_search_pair(dng_f, ply_f, label, coarse_w=260):
    ts = time.time()
    s_d = coarse_w / float(W_d)
    dw = int(round(W_d * s_d))
    dh = int(round(H_d * s_d))
    scene = cv2.resize(dng_f, (dw, dh), interpolation=cv2.INTER_AREA)
    scene = cv2.GaussianBlur(scene, (0, 0), 1.6)
    scene_pos = np.clip(scene, 0.0, None).astype(np.float32)

    pad_p = 30
    px0 = max(0, pb[0] - pad_p)
    py0 = max(0, pb[1] - pad_p)
    px1 = min(W_p, pb[2] + pad_p)
    py1 = min(H_p, pb[3] + pad_p)
    ply_crop = ply_f[py0:py1, px0:px1]
    ch, cw = ply_crop.shape
    ply_cx = px0 + (cw - 1) / 2.0
    ply_cy = py0 + (ch - 1) / 2.0

    scales = np.geomspace(0.75 * s_est, 1.90 * s_est, 15)
    angles = np.arange(0, 360, 5, dtype=np.float32)
    max_dim = int(np.ceil(np.hypot(cw, ch) * scales[-1] * s_d))
    pad = max_dim // 2 + 12
    scene_pad = np.pad(scene_pos, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)

    # Integral images for zero-variance guard
    ii_s = cv2.integral(scene_pad, sdepth=cv2.CV_64F)
    ii_sq = cv2.integral(scene_pad * scene_pad, sdepth=cv2.CV_64F)
    min_std_thresh = max(1e-3, 0.15 * float(np.std(scene_pos)))

    dx0_s = db[0] * s_d + pad
    dy0_s = db[1] * s_d + pad
    dx1_s = db[2] * s_d + pad
    dy1_s = db[3] * s_d + pad

    results = []
    for flip in [False, True]:
        base = cv2.flip(ply_crop, 1) if flip else ply_crop
        for sc in scales:
            f_sc = sc * s_d
            tw = max(12, int(round(cw * f_sc)))
            th = max(12, int(round(ch * f_sc)))
            tmpl0 = cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA)
            tmpl0 = cv2.GaussianBlur(tmpl0, (0, 0), 1.6)
            for ang in angles:
                rot, _ = rotate_with_affine(tmpl0, float(ang))
                rh, rw = rot.shape
                if rh >= scene_pad.shape[0] or rw >= scene_pad.shape[1]:
                    continue
                if float(np.std(rot)) < 1e-4:
                    continue
                res = cv2.matchTemplate(scene_pad, rot, cv2.TM_CCOEFF_NORMED)
                r_h, r_w = res.shape
                x_lo = max(0, int(dx0_s - rw / 2.0))
                x_hi = min(r_w, int(dx1_s - rw / 2.0) + 1)
                y_lo = max(0, int(dy0_s - rh / 2.0))
                y_hi = min(r_h, int(dy1_s - rh / 2.0) + 1)
                if x_hi <= x_lo or y_hi <= y_lo:
                    continue
                sub = np.nan_to_num(res[y_lo:y_hi, x_lo:x_hi], nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, max_val, _, max_loc = cv2.minMaxLoc(sub)
                gx = max_loc[0] + x_lo
                gy = max_loc[1] + y_lo
                area = float(rw * rh)
                s1 = ii_s[gy + rh, gx + rw] - ii_s[gy, gx + rw] - ii_s[gy + rh, gx] + ii_s[gy, gx]
                s2 = ii_sq[gy + rh, gx + rw] - ii_sq[gy, gx + rw] - ii_sq[gy + rh, gx] + ii_sq[gy, gx]
                var = max(0.0, s2 / area - (s1 / area) ** 2)
                if np.sqrt(var) < 0.05 * min_std_thresh:
                    continue
                tx_d = (gx - pad + (rw - 1) / 2.0) / s_d
                ty_d = (gy - pad + (rh - 1) / 2.0) / s_d
                results.append((float(max_val), bool(flip), float(ang), float(sc), tx_d, ty_d, ply_cx, ply_cy))

    results.sort(key=lambda x: x[0], reverse=True)
    distinct = []
    for r in results:
        if all((r[1] != d[1]) or (min(abs(r[2] - d[2]), 360.0 - abs(r[2] - d[2])) > 20.0) for d in distinct):
            distinct.append(r)
        if len(distinct) >= 3:
            break
    gap = distinct[0][0] - distinct[1][0] if len(distinct) >= 2 else 0.0
    print(f"[Coarse {label}] ({time.time()-ts:.2f}s) gap12={gap:.4f}", flush=True)
    for i, d in enumerate(distinct, 1):
        print(f"  #{i}: ncc={d[0]:.4f} flip={str(d[1]):5s} ang={d[2]:5.1f} scale={d[3]:.4f} dng_c=({d[4]:.1f},{d[5]:.1f})", flush=True)
    return distinct, gap, (px0, py0, cw, ch)

candidates = [
    ("dng_solid vs ply_sub", dng_feat, ply_sub),
    ("dng_mix55 vs ply_sub", dng_mix, ply_sub),
    ("dng_mix37 vs ply_sub", dng_mix37, ply_sub),
    ("dng_edge vs ply_sub", dng_edge, ply_sub),
]

best_combo = None
for lbl, df, pf in candidates:
    dist, gap, crop_info = coarse_search_pair(df, pf, lbl, coarse_w=260)
    if best_combo is None or dist[0][0] > best_combo[1][0][0]:
        best_combo = (lbl, dist, df, pf, crop_info, gap)

best_lbl, best_dist, best_df, best_pf, crop_info, best_gap = best_combo
top = best_dist[0]
print(f"\n>>> Best coarse combo: {best_lbl} | ncc={top[0]:.4f} gap={best_gap:.4f}", flush=True)

def refine_coarse(dng_f, ply_f, top_cand, crop_info, fine_w=480):
    ts = time.time()
    _, flip, ang0, sc0, tx0, ty0, ply_cx, ply_cy = top_cand
    px0, py0, cw, ch = crop_info
    ply_crop = ply_f[py0:py0 + ch, px0:px0 + cw]
    base = cv2.flip(ply_crop, 1) if flip else ply_crop

    s_d = fine_w / float(W_d)
    dw = int(round(W_d * s_d))
    dh = int(round(H_d * s_d))
    scene = cv2.GaussianBlur(cv2.resize(dng_f, (dw, dh), interpolation=cv2.INTER_AREA), (0, 0), 1.8)
    scene_pos = np.clip(scene, 0.0, None).astype(np.float32)
    scales = sc0 * np.linspace(0.92, 1.08, 9)
    angles = ang0 + np.arange(-6, 7, 1, dtype=np.float32)

    max_dim = int(np.ceil(np.hypot(cw, ch) * scales[-1] * s_d))
    pad = max_dim // 2 + 12
    scene_pad = np.pad(scene_pos, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    win_r = int(round(120 * s_d)) + 10

    best = None
    for sc in scales:
        f_sc = sc * s_d
        tw = max(16, int(round(cw * f_sc)))
        th = max(16, int(round(ch * f_sc)))
        tmpl0 = cv2.GaussianBlur(cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA), (0, 0), 1.8)
        for ang in angles:
            rot, _ = rotate_with_affine(tmpl0, float(ang) % 360.0)
            rh, rw = rot.shape
            if rh >= scene_pad.shape[0] or rw >= scene_pad.shape[1]:
                continue
            res = cv2.matchTemplate(scene_pad, rot, cv2.TM_CCOEFF_NORMED)
            r_h, r_w = res.shape
            cx_exp = tx0 * s_d + pad - (rw - 1) / 2.0
            cy_exp = ty0 * s_d + pad - (rh - 1) / 2.0
            x_lo = max(0, int(cx_exp - win_r))
            x_hi = min(r_w, int(cx_exp + win_r) + 1)
            y_lo = max(0, int(cy_exp - win_r))
            y_hi = min(r_h, int(cy_exp + win_r) + 1)
            if x_hi <= x_lo or y_hi <= y_lo:
                continue
            sub = np.nan_to_num(res[y_lo:y_hi, x_lo:x_hi], nan=-1.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(sub)
            if best is None or max_val > best[0]:
                gx = max_loc[0] + x_lo
                gy = max_loc[1] + y_lo
                tx_d = (gx - pad + (rw - 1) / 2.0) / s_d
                ty_d = (gy - pad + (rh - 1) / 2.0) / s_d
                best = (float(max_val), bool(flip), float(ang) % 360.0, float(sc), tx_d, ty_d, ply_cx, ply_cy)
    print(f"[Coarse Fine] ({time.time()-ts:.2f}s) ncc={best[0]:.4f} flip={best[1]} ang={best[2]:.2f} scale={best[3]:.4f} dng_c=({best[4]:.1f},{best[5]:.1f})", flush=True)
    return best

fine_c = refine_coarse(best_df, best_pf, top, crop_info, fine_w=480)

def build_initial_H(cand):
    _, flip, ang_deg, sc, tx_d, ty_d, ply_cx, ply_cy = cand
    T1 = np.array([[1, 0, -ply_cx], [0, 1, -ply_cy], [0, 0, 1]], dtype=np.float64)
    F = np.array([[-1 if flip else 1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    S = np.array([[sc, 0, 0], [0, sc, 0], [0, 0, 1]], dtype=np.float64)
    M2 = cv2.getRotationMatrix2D((0.0, 0.0), ang_deg, 1.0)
    R = np.vstack([M2, [0, 0, 1]])
    T2 = np.array([[1, 0, tx_d], [0, 1, ty_d], [0, 0, 1]], dtype=np.float64)
    return T2 @ R @ S @ F @ T1

H_init = build_initial_H(fine_c)

def ncc_score(a, b, mask=None):
    if mask is not None:
        va = a[mask].astype(np.float64)
        vb = b[mask].astype(np.float64)
    else:
        va = a.ravel().astype(np.float64)
        vb = b.ravel().astype(np.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)

def warp_dng_to_ply(src, H, size=(W_p, H_p), interp=cv2.INTER_LINEAR, border=0):
    return cv2.warpPerspective(src, H, size, flags=interp | cv2.WARP_INVERSE_MAP, borderValue=border)

w_init = warp_dng_to_ply(best_df, H_init)
init_ncc_all = ncc_score(ply_sub, w_init, inner_clean)
emb_mask_init = ((ply_sub > 0.15) | (w_init > 0.15)) & inner_clean
init_ncc_emb = ncc_score(ply_sub, w_init, emb_mask_init)
print(f"[H_init verify] NCC(inner)={init_ncc_all:.4f}, NCC(emb)={init_ncc_emb:.4f}", flush=True)

# ---------------------------------------------------------------------------
# 4. Step B: Multi-scale Homography (8-DoF) ECC refinement
# ---------------------------------------------------------------------------
def run_ecc_pyramid(ply_f, dng_f, mask_b, H_start, label):
    H_cur = H_start.copy().astype(np.float64)
    levels = [
        (512, 4.0, cv2.MOTION_AFFINE, 80, 1e-5),
        (512, 3.0, cv2.MOTION_HOMOGRAPHY, 80, 1e-5),
        (1024, 1.8, cv2.MOTION_HOMOGRAPHY, 60, 1e-5),
        (W_p, 1.0, cv2.MOTION_HOMOGRAPHY, 40, 1e-5),
    ]
    for pw, sigma, mtype, iters, eps in levels:
        s_p = pw / float(W_p)
        ph = int(round(H_p * s_p))
        s_d = min(1.0, max(0.15, (s_p / max(fine_c[3], 0.1)) * 1.1))
        dw = int(round(W_d * s_d))
        dh = int(round(H_d * s_d))

        p_lvl = cv2.resize(ply_f, (pw, ph), interpolation=cv2.INTER_AREA if s_p < 1 else cv2.INTER_LINEAR)
        d_lvl = cv2.resize(dng_f, (dw, dh), interpolation=cv2.INTER_AREA if s_d < 1 else cv2.INTER_LINEAR)
        if sigma > 0:
            p_lvl = cv2.GaussianBlur(p_lvl, (0, 0), sigma)
            d_lvl = cv2.GaussianBlur(d_lvl, (0, 0), sigma)

        Sp = np.diag([s_p, s_p, 1.0])
        Sd = np.diag([s_d, s_d, 1.0])
        H_lvl = Sd @ H_cur @ np.linalg.inv(Sp)
        H_lvl /= H_lvl[2, 2]

        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
        try:
            if mtype == cv2.MOTION_AFFINE:
                W_mat = H_lvl[:2, :].astype(np.float32)
                cc, W_out = cv2.findTransformECC(p_lvl, d_lvl, W_mat, mtype, crit, None, 5)
                H_new_lvl = np.vstack([W_out.astype(np.float64), [0, 0, 1]])
            else:
                W_mat = H_lvl.astype(np.float32)
                cc, W_out = cv2.findTransformECC(p_lvl, d_lvl, W_mat, mtype, crit, None, 5)
                H_new_lvl = W_out.astype(np.float64)
            H_cand = np.linalg.inv(Sd) @ H_new_lvl @ Sp
            H_cand /= H_cand[2, 2]
            mname = "AFF" if mtype == cv2.MOTION_AFFINE else "HOM"
            print(f"  [ECC {label}] w={pw:4d} s={sigma:.1f} {mname}: ecc={cc:.5f}", flush=True)
            H_cur = H_cand
        except cv2.error as e:
            print(f"  [ECC {label}] w={pw:4d} failed: {e}", flush=True)
    return H_cur

print("\n[Step B] Running multi-scale ECC...", flush=True)
H_a = run_ecc_pyramid(ply_sub, dng_mix, inner_clean, H_init, "mix55/ply_sub")
H_b = run_ecc_pyramid(ply_sub, dng_mix37, inner_clean, H_init, "mix37/ply_sub")
H_c = run_ecc_pyramid(ply_sub, dng_feat, inner_clean, H_init, "solid/ply_sub")

def eval_H(H, name):
    w_s = warp_dng_to_ply(dng_feat, H)
    w_m = warp_dng_to_ply(dng_mix, H)
    w_e = warp_dng_to_ply(dng_edge, H)
    emb = ((ply_sub > 0.12) | (w_s > 0.12)) & inner_clean
    n_solid = ncc_score(ply_sub, w_s, inner_clean)
    n_mix = ncc_score(ply_sub, w_m, inner_clean)
    n_edge = ncc_score(ply_sub, w_e, inner_clean)
    n_emb_mix = ncc_score(ply_sub, w_m, emb)
    n_emb_solid = ncc_score(ply_sub, w_s, emb)
    print(f"[Eval {name}] inner: solid={n_solid:.4f} mix={n_mix:.4f} edge={n_edge:.4f} | emb: solid={n_emb_solid:.4f} mix={n_emb_mix:.4f}", flush=True)
    return dict(n_solid=n_solid, n_mix=n_mix, n_edge=n_edge, n_emb_mix=n_emb_mix, n_emb_solid=n_emb_solid)

ev_a = eval_H(H_a, "H_a(mix55)")
ev_b = eval_H(H_b, "H_b(mix37)")
ev_c = eval_H(H_c, "H_c(solid)")

cands_H = [("H_a(mix55)", H_a, ev_a), ("H_b(mix37)", H_b, ev_b), ("H_c(solid)", H_c, ev_c)]
cands_H.sort(key=lambda x: x[2]["n_mix"] + x[2]["n_edge"], reverse=True)
chosen_H_name, H_ply_to_dng, ev_H = cands_H[0]
print(f">>> Chosen Homography: {chosen_H_name}", flush=True)

corners = np.array([[0, 0, 1], [W_p-1, 0, 1], [W_p-1, H_p-1, 1], [0, H_p-1, 1]], dtype=np.float64).T
c0 = H_init @ corners; c0 = (c0[:2] / c0[2]).T
c1 = H_ply_to_dng @ corners; c1 = (c1[:2] / c1[2]).T
print("[H matrix]\n", np.round(H_ply_to_dng, 6), flush=True)
print("[Corner delta H_init->H_homog px]:", np.round(np.linalg.norm(c1 - c0, axis=1), 2).tolist(), flush=True)

# ---------------------------------------------------------------------------
# 5. Step C: Heavily smoothed, bounded non-rigid residual flow (Farneback)
# ---------------------------------------------------------------------------
print("\n[Step C] Evaluating smooth residual displacement field...", flush=True)
warped_srgb_homog = warp_dng_to_ply(dng_bgr, H_ply_to_dng, border=(240, 240, 240))
warped_feat_homog = warp_dng_to_ply(dng_feat, H_ply_to_dng, border=0.0)
warped_mix_homog = warp_dng_to_ply(dng_mix, H_ply_to_dng, border=0.0)
warped_edge_homog = warp_dng_to_ply(dng_edge, H_ply_to_dng, border=0.0)

s_f = 0.5
fw, fh = int(round(W_p * s_f)), int(round(H_p * s_f))

ply_fl = cv2.GaussianBlur(cv2.resize(ply_sub, (fw, fh), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
dng_fl = cv2.GaussianBlur(cv2.resize(warped_mix_homog, (fw, fh), interpolation=cv2.INTER_AREA), (0, 0), 1.5)

p_u8 = np.clip(ply_fl * 255.0, 0, 255).astype(np.uint8)
d_u8 = np.clip(dng_fl * 255.0, 0, 255).astype(np.uint8)

flow_raw = cv2.calcOpticalFlowFarneback(
    p_u8, d_u8, None,
    pyr_scale=0.5, levels=4, winsize=41,
    iterations=5, poly_n=7, poly_sigma=1.5,
    flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
)

# Confidence-weighted normalized Gaussian smoothing (sigma = 40 px full-res => ~6.0 mm)
w_emb = np.clip(np.maximum(ply_fl, dng_fl), 0.0, 1.0)
w_emb = (w_emb > 0.08).astype(np.float32) * w_emb
sigma_half = 20.0
num_x = cv2.GaussianBlur(flow_raw[..., 0] * w_emb, (0, 0), sigma_half)
num_y = cv2.GaussianBlur(flow_raw[..., 1] * w_emb, (0, 0), sigma_half)
den = cv2.GaussianBlur(w_emb, (0, 0), sigma_half)
dx_h = num_x / (den + 0.03)
dy_h = num_y / (den + 0.03)

flow_dx = (cv2.resize(dx_h, (W_p, H_p), interpolation=cv2.INTER_LINEAR) / s_f).astype(np.float32)
flow_dy = (cv2.resize(dy_h, (W_p, H_p), interpolation=cv2.INTER_LINEAR) / s_f).astype(np.float32)

# Clamp magnitude <= 25 px (3.75 mm)
mag = np.hypot(flow_dx, flow_dy)
max_allowed = 25.0
scale_cap = np.where(mag > max_allowed, max_allowed / np.maximum(mag, 1e-6), 1.0).astype(np.float32)
flow_dx *= scale_cap
flow_dy *= scale_cap
mag = np.hypot(flow_dx, flow_dy)

grid_x, grid_y = np.meshgrid(np.arange(W_p, dtype=np.float32), np.arange(H_p, dtype=np.float32))
w_mix_pos = cv2.remap(warped_mix_homog, grid_x + flow_dx, grid_y + flow_dy, interpolation=cv2.INTER_LINEAR, borderValue=0.0)
w_mix_neg = cv2.remap(warped_mix_homog, grid_x - flow_dx, grid_y - flow_dy, interpolation=cv2.INTER_LINEAR, borderValue=0.0)
n_pos = ncc_score(ply_sub, w_mix_pos, inner_clean)
n_neg = ncc_score(ply_sub, w_mix_neg, inner_clean)
print(f"[Flow sign check] +flow NCC={n_pos:.5f}, -flow NCC={n_neg:.5f} (homog={ev_H['n_mix']:.5f})", flush=True)
if n_neg > n_pos:
    print("  Flipping flow sign to -flow (verified higher NCC)", flush=True)
    flow_dx = -flow_dx
    flow_dy = -flow_dy

ddx_dx = np.gradient(flow_dx, axis=1)
ddx_dy = np.gradient(flow_dx, axis=0)
ddy_dx = np.gradient(flow_dy, axis=1)
ddy_dy = np.gradient(flow_dy, axis=0)
jac_det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx

map_x = grid_x + flow_dx
map_y = grid_y + flow_dy

def warp_flow(src, border=0):
    return cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

warped_srgb_flow = warp_flow(warped_srgb_homog, (240, 240, 240))
warped_feat_flow = warp_flow(warped_feat_homog, 0.0)
warped_mix_flow = warp_flow(warped_mix_homog, 0.0)
warped_edge_flow = warp_flow(warped_edge_homog, 0.0)

emb_union = ((ply_sub > 0.12) | (warped_feat_homog > 0.12) | (warped_feat_flow > 0.12)) & inner_clean
metrics = {
    "homog_inner_solid": ncc_score(ply_sub, warped_feat_homog, inner_clean),
    "flow_inner_solid":  ncc_score(ply_sub, warped_feat_flow,  inner_clean),
    "homog_inner_mix":   ncc_score(ply_sub, warped_mix_homog,  inner_clean),
    "flow_inner_mix":    ncc_score(ply_sub, warped_mix_flow,   inner_clean),
    "homog_inner_edge":  ncc_score(ply_sub, warped_edge_homog, inner_clean),
    "flow_inner_edge":   ncc_score(ply_sub, warped_edge_flow,  inner_clean),
    "homog_emb_solid":   ncc_score(ply_sub, warped_feat_homog, emb_union),
    "flow_emb_solid":    ncc_score(ply_sub, warped_feat_flow,  emb_union),
    "homog_emb_mix":     ncc_score(ply_sub, warped_mix_homog,  emb_union),
    "flow_emb_mix":      ncc_score(ply_sub, warped_mix_flow,   emb_union),
    "homog_emb_edge":    ncc_score(ply_sub, warped_edge_homog, emb_union),
    "flow_emb_edge":     ncc_score(ply_sub, warped_edge_flow,  emb_union),
    "flow_mag_mean_emb": float(mag[emb_union].mean()),
    "flow_mag_p95_emb":  float(np.percentile(mag[emb_union], 95)),
    "flow_mag_max":      float(mag.max()),
    "flow_jac_min":      float(jac_det.min()),
    "flow_jac_max":      float(jac_det.max()),
}
print("\n[Metrics comparison]", flush=True)
for k, v in metrics.items():
    print(f"  {k:22s}: {v:.5f}", flush=True)

chosen_mode = "homog_plus_flow" if (metrics["flow_inner_mix"] > metrics["homog_inner_mix"] + 0.005 and metrics["flow_jac_min"] > 0.6) else "homog"
print(f">>> Auto-selected mode (pending visual review): {chosen_mode}", flush=True)

np.savez_compressed(
    os.path.join(WORK, "alignment_result.npz"),
    H_ply_to_dng=H_ply_to_dng,
    H_init=H_init,
    flow_dx=flow_dx,
    flow_dy=flow_dy,
    chosen_mode=np.array(chosen_mode),
    coarse_best_combo=np.array(best_lbl),
    coarse_flip=np.array(fine_c[1]),
    coarse_angle_deg=np.array(fine_c[2]),
    coarse_scale=np.array(fine_c[3]),
    coarse_top3_ncc=np.array([d[0] for d in best_dist]),
    metrics_json=np.array(json.dumps(metrics)),
)

# ---------------------------------------------------------------------------
# 6. Build Step D diagnostic: align_check.png + grid debug
# ---------------------------------------------------------------------------
def make_overlay_red(bgr, ply_edge_map, thr=0.14):
    out = bgr.astype(np.float32).copy()
    alpha = np.clip((ply_edge_map - thr) / 0.35, 0.0, 1.0)
    out[..., 0] = out[..., 0] * (1.0 - 0.85 * alpha) + 30.0 * (0.85 * alpha)
    out[..., 1] = out[..., 1] * (1.0 - 0.85 * alpha) + 30.0 * (0.85 * alpha)
    out[..., 2] = out[..., 2] * (1.0 - 0.85 * alpha) + 255.0 * (0.85 * alpha)
    return np.clip(out, 0, 255).astype(np.uint8)

def make_relief_shading(hp_map, nhf_map, mask):
    gx = cv2.Sobel(hp_map, cv2.CV_32F, 1, 0, ksize=3) * 18.0
    gy = cv2.Sobel(hp_map, cv2.CV_32F, 0, 1, ksize=3) * 18.0
    nz = np.ones_like(gx)
    ln = np.sqrt(gx * gx + gy * gy + nz * nz)
    nx, ny, nz = -gx / ln, -gy / ln, nz / ln
    lx, ly, lz = -0.55, -0.55, 0.63
    diff = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    ao = 1.0 - 0.38 * np.clip(nhf_map / 0.30, 0.0, 1.0)
    shade = (0.35 + 0.78 * diff) * ao
    shade = np.clip(shade, 0.25, 1.20)
    shade[~mask] = 1.0
    return shade

shade_map = make_relief_shading(height_hp, normal_hf, inner_clean)
final_bgr_preview = warped_srgb_flow if chosen_mode == "homog_plus_flow" else warped_srgb_homog
fused = np.clip(final_bgr_preview.astype(np.float32) * shade_map[..., None], 0, 255).astype(np.uint8)

ov_h = make_overlay_red(warped_srgb_homog, ply_sub, thr=0.14)
ov_f = make_overlay_red(warped_srgb_flow, ply_sub, thr=0.14)

emb_all = ((ply_sub > 0.15) | (warped_feat_flow > 0.15)) & inner_clean
ys, xs = np.where(cv2.GaussianBlur(emb_all.astype(np.float32), (0, 0), 5.0) > 0.15)
cy0 = max(0, int(ys.min()) - 80)
cy1 = min(H_p, int(ys.max()) + 80)
cx0 = max(0, int(xs.min()) - 80)
cx1 = min(W_p, int(xs.max()) + 80)
print(f"[Embroidery crop in PLY grid] x=[{cx0},{cx1}] y=[{cy0},{cy1}] ({cx1-cx0}x{cy1-cy0})", flush=True)

grid_vis = final_bgr_preview.copy()
for x in range(0, W_p, 200):
    cv2.line(grid_vis, (x, 0), (x, H_p), (180, 180, 255), 1)
    cv2.putText(grid_vis, str(x), (x + 4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
for y in range(0, H_p, 200):
    cv2.line(grid_vis, (0, y), (W_p, y), (180, 180, 255), 1)
    cv2.putText(grid_vis, str(y), (4, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
cv2.imwrite(os.path.join(WORK, "align_grid_debug.png"), cv2.resize(grid_vis, (1026, 934)))

p1 = ov_h[cy0:cy1, cx0:cx1]
p2 = ov_f[cy0:cy1, cx0:cx1]
p3 = fused[cy0:cy1, cx0:cx1]
pw_vis = 900
ph_vis = int(round(p1.shape[0] * pw_vis / p1.shape[1]))
p1 = cv2.resize(p1, (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
p2 = cv2.resize(p2, (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
p3 = cv2.resize(p3, (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)

bar_h = 64
canvas = np.full((ph_vis + bar_h, pw_vis * 3 + 20, 3), 24, dtype=np.uint8)
canvas[bar_h:, 0:pw_vis] = p1
canvas[bar_h:, pw_vis+10:pw_vis*2+10] = p2
canvas[bar_h:, pw_vis*2+20:pw_vis*3+20] = p3

t1 = f"1. Homog + normal_hf | mix={metrics['homog_inner_mix']:.4f} edge={metrics['homog_inner_edge']:.4f}"
t2 = f"2. Homog+Flow + normal_hf | mix={metrics['flow_inner_mix']:.4f} edge={metrics['flow_inner_edge']:.4f} max={metrics['flow_mag_max']:.1f}px"
t3 = f"3. Color x PLY Relief ({chosen_mode})"
cv2.putText(canvas, t1, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(canvas, t2, (pw_vis + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(canvas, t3, (pw_vis*2 + 34, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(os.path.join(QA_DIR, "align_check.png"), canvas)

np.save(os.path.join(WORK, "_tmp_warped_h.npy"), warped_srgb_homog)
np.save(os.path.join(WORK, "_tmp_warped_f.npy"), warped_srgb_flow)
np.save(os.path.join(WORK, "_tmp_ply_sub.npy"), ply_sub)
np.save(os.path.join(WORK, "_tmp_shade.npy"), shade_map)
print(f"\nDone Step A-C + align_check.png in {time.time()-t_start:.2f}s", flush=True)
