import argparse
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.interpolate import RBFInterpolator

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

def main() -> None:
    _parser = argparse.ArgumentParser(description="Step 3b: Finalize RBF alignment and map colors to full PLY")
    _parser.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    _parser.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    _args = _parser.parse_args()
    AP = ArtifactPaths(_args.artifact_dir, ply_path=_args.ply)
    AP.ensure_dirs()
    WORK = str(AP.cache)
    QA_DIR = str(AP.qa)
    PLY_IN = str(AP.raw_ply)
    PLY_OUT = str(AP.colored_ply)

    t0 = time.time()

    # ---------------------------------------------------------------------------
    # 1. Load upstream data & homography from Step A-B
    # ---------------------------------------------------------------------------
    al = np.load(os.path.join(WORK, "alignment_result.npz"), allow_pickle=True)
    H_ply_to_dng = al["H_ply_to_dng"].astype(np.float64)
    H_init = al["H_init"].astype(np.float64)
    frame = np.load(os.path.join(WORK, "ply_frame.npz"))

    dng_bgr = cv2.imread(os.path.join(WORK, "dng_srgb.png"))
    dng_rgb = np.ascontiguousarray(dng_bgr[..., ::-1])
    dng_feat = np.load(os.path.join(WORK, "dng_feat.npy")).astype(np.float32)

    m = np.load(os.path.join(WORK, "ply_maps.npz"))
    normal_hf = m["normal_hf"].astype(np.float32)
    inner_mask = m["inner_mask"].astype(bool)
    height_hp = m["height_hp"].astype(np.float32)

    H_d, W_d = dng_feat.shape
    H_p, W_p = normal_hf.shape
    print(f"[Load] DNG={W_d}x{H_d}, PLY grid={W_p}x{H_p} ({time.time()-t0:.2f}s)", flush=True)

    inner_clean = cv2.erode(
        inner_mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
    ).astype(bool)
    vals_in = normal_hf[inner_clean]
    p50 = float(np.percentile(vals_in, 50))
    p995 = float(np.percentile(vals_in, 99.5))
    ply_raw = np.where(inner_clean, normal_hf, 0.0).astype(np.float32)
    ply_sub = np.clip((ply_raw - p50) / max(p995 - p50, 1e-6), 0.0, 1.0).astype(np.float32)
    ply_sub[~inner_clean] = 0.0

    def norm_grad(img, sigma=2.0, ksize=5, pct=99.5):
        sm = cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=ksize)
        g = np.hypot(gx, gy)
        nz = g[g > 1e-4]
        denom = float(np.percentile(nz, pct)) if nz.size > 0 else 1.0
        return np.clip(g / max(denom, 1e-6), 0.0, 1.0).astype(np.float32)

    dng_edge = norm_grad(dng_feat, sigma=2.0, ksize=5, pct=99.5)
    dng_mix37 = (0.3 * dng_feat + 0.7 * dng_edge).astype(np.float32)
    dng_mix55 = (0.5 * dng_feat + 0.5 * dng_edge).astype(np.float32)

    def warp_h(src, border=0):
        return cv2.warpPerspective(
            src, H_ply_to_dng, (W_p, H_p),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderValue=border,
        )

    w_bgr_h = warp_h(dng_bgr, (240, 240, 240))
    w_s_h = warp_h(dng_feat, 0.0)
    w_e_h = warp_h(dng_edge, 0.0)
    w_m37_h = warp_h(dng_mix37, 0.0)
    w_m55_h = warp_h(dng_mix55, 0.0)

    def ncc(a, b, mask):
        va = a[mask].astype(np.float64)
        vb = b[mask].astype(np.float64)
        va -= va.mean()
        vb -= vb.mean()
        d = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(np.dot(va, vb) / d) if d > 1e-12 else 0.0

    # ---------------------------------------------------------------------------
    # 2. Sparse robust patch-NCC with neighbor outlier rejection -> smooth TPS RBF
    # ---------------------------------------------------------------------------
    patch_half = 90
    search_r = 22
    step = 90

    p_match = cv2.GaussianBlur(ply_sub, (0, 0), 1.0)
    d_match = cv2.GaussianBlur(w_m37_h, (0, 0), 1.0)

    pts_raw, shifts_raw, scores_raw = [], [], []
    for cy in range(search_r + patch_half, H_p - search_r - patch_half, step):
        for cx in range(search_r + patch_half, W_p - search_r - patch_half, step):
            tmpl = p_match[cy - patch_half:cy + patch_half, cx - patch_half:cx + patch_half]
            mask_p = inner_clean[cy - patch_half:cy + patch_half, cx - patch_half:cx + patch_half]
            if mask_p.mean() < 0.9 or float((tmpl > 0.14).mean()) < 0.05:
                continue
            win = d_match[cy - patch_half - search_r:cy + patch_half + search_r,
                          cx - patch_half - search_r:cx + patch_half + search_r]
            if float(win.std()) < 0.02 or float(tmpl.std()) < 0.02:
                continue
            res = np.nan_to_num(cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED), nan=-1.0)
            _, ncc_best, _, loc = cv2.minMaxLoc(res)
            lx, ly = loc
            sx = sy = 0.0
            if 0 < lx < res.shape[1] - 1:
                l, c, r = float(res[ly, lx - 1]), float(res[ly, lx]), float(res[ly, lx + 1])
                den = l - 2 * c + r
                if abs(den) > 1e-6:
                    sx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
            if 0 < ly < res.shape[0] - 1:
                u, c, d = float(res[ly - 1, lx]), float(res[ly, lx]), float(res[ly + 1, lx])
                den = u - 2 * c + d
                if abs(den) > 1e-6:
                    sy = float(np.clip(0.5 * (u - d) / den, -0.5, 0.5))
            dx = (lx + sx) - search_r
            dy = (ly + sy) - search_r
            if ncc_best < 0.35 or abs(dx) >= search_r - 1.5 or abs(dy) >= search_r - 1.5:
                continue
            pts_raw.append([float(cx), float(cy)])
            shifts_raw.append([float(dx), float(dy)])
            scores_raw.append(float(ncc_best))

    pts_raw = np.array(pts_raw, dtype=np.float64)
    shifts_raw = np.array(shifts_raw, dtype=np.float64)
    scores_raw = np.array(scores_raw, dtype=np.float64)

    # Reject isolated local outliers (keep patches within 8 px of median of their 6 nearest neighbors)
    keep = np.ones(len(pts_raw), dtype=bool)
    for i in range(len(pts_raw)):
        dists = np.linalg.norm(pts_raw - pts_raw[i], axis=1)
        nn = np.argsort(dists)[1:min(7, len(pts_raw))]
        med_shift = np.median(shifts_raw[nn], axis=0)
        if np.linalg.norm(shifts_raw[i] - med_shift) > 8.0:
            keep[i] = False

    pts = pts_raw[keep]
    shifts = shifts_raw[keep]
    mags_kept = np.hypot(shifts[:, 0], shifts[:, 1])
    print(f"[Patch-NCC] raw={len(pts_raw)}, kept_after_outlier_filter={len(pts)} (dropped {(~keep).sum()})", flush=True)
    print(f"  kept shift px: mean={mags_kept.mean():.2f}, median={np.median(mags_kept):.2f}, p90={np.percentile(mags_kept, 90):.2f}, max={mags_kept.max():.2f}", flush=True)

    # Fit smooth thin-plate-spline RBF with gentle smoothing & smooth radial decay outside embroidery
    s_q = 0.25
    qw, qh = int(round(W_p * s_q)), int(round(H_p * s_q))
    qx, qy = np.meshgrid(np.linspace(0, W_p - 1, qw), np.linspace(0, H_p - 1, qh))
    qpts = np.column_stack([qx.ravel(), qy.ravel()])

    rbf = RBFInterpolator(pts, shifts, kernel="thin_plate_spline", smoothing=400.0, degree=1)
    uv = rbf(qpts).reshape(qh, qw, 2).astype(np.float32)

    dist_mask = np.zeros((qh, qw), dtype=np.uint8)
    for px, py in pts:
        cv2.circle(dist_mask, (int(round(px * s_q)), int(round(py * s_q))), 1, 1, -1)
    dist_map = cv2.distanceTransform(1 - dist_mask, cv2.DIST_L2, 5) / s_q
    env = np.exp(-0.5 * (np.maximum(0.0, dist_map - 100.0) / 240.0) ** 2).astype(np.float32)

    flow_dx = cv2.resize(uv[..., 0] * env, (W_p, H_p), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    flow_dy = cv2.resize(uv[..., 1] * env, (W_p, H_p), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Hard safety cap <= 20 px (3.0 mm)
    mag = np.hypot(flow_dx, flow_dy)
    max_cap = 20.0
    scale_cap = np.where(mag > max_cap, max_cap / np.maximum(mag, 1e-6), 1.0).astype(np.float32)
    flow_dx *= scale_cap
    flow_dy *= scale_cap
    mag = np.hypot(flow_dx, flow_dy)

    ddx_dx = np.gradient(flow_dx, axis=1)
    ddx_dy = np.gradient(flow_dx, axis=0)
    ddy_dx = np.gradient(flow_dy, axis=1)
    ddy_dy = np.gradient(flow_dy, axis=0)
    jac = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx

    grid_x, grid_y = np.meshgrid(np.arange(W_p, dtype=np.float32), np.arange(H_p, dtype=np.float32))
    map_x = grid_x + flow_dx
    map_y = grid_y + flow_dy

    def warp_f(src, border=0):
        return cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    w_bgr_f = warp_f(w_bgr_h, (240, 240, 240))
    w_s_f = warp_f(w_s_h, 0.0)
    w_e_f = warp_f(w_e_h, 0.0)
    w_m37_f = warp_f(w_m37_h, 0.0)
    w_m55_f = warp_f(w_m55_h, 0.0)

    emb_u = ((ply_sub > 0.12) | (w_s_h > 0.12) | (w_s_f > 0.12)) & inner_clean
    metrics = {
        "homog_inner_solid": ncc(ply_sub, w_s_h, inner_clean),
        "rbf_inner_solid":   ncc(ply_sub, w_s_f, inner_clean),
        "homog_inner_mix55": ncc(ply_sub, w_m55_h, inner_clean),
        "rbf_inner_mix55":   ncc(ply_sub, w_m55_f, inner_clean),
        "homog_inner_mix37": ncc(ply_sub, w_m37_h, inner_clean),
        "rbf_inner_mix37":   ncc(ply_sub, w_m37_f, inner_clean),
        "homog_inner_edge":  ncc(ply_sub, w_e_h, inner_clean),
        "rbf_inner_edge":    ncc(ply_sub, w_e_f, inner_clean),
        "homog_emb_mix37":   ncc(ply_sub, w_m37_h, emb_u),
        "rbf_emb_mix37":     ncc(ply_sub, w_m37_f, emb_u),
        "homog_emb_edge":    ncc(ply_sub, w_e_h, emb_u),
        "rbf_emb_edge":      ncc(ply_sub, w_e_f, emb_u),
        "flow_mag_mean_emb": float(mag[emb_u].mean()),
        "flow_mag_p95_emb":  float(np.percentile(mag[emb_u], 95)),
        "flow_mag_max":      float(mag.max()),
        "flow_jac_min":      float(jac.min()),
        "flow_jac_max":      float(jac.max()),
        "n_patches_raw":     int(len(pts_raw)),
        "n_patches_kept":    int(len(pts)),
    }
    print("\n[Final Metrics: Pure Homography vs Homography + Smooth RBF (outlier-filtered)]", flush=True)
    for k, v in metrics.items():
        print(f"  {k:22s}: {v:.5f}" if isinstance(v, float) else f"  {k:22s}: {v}", flush=True)

    chosen_mode = "homog_plus_rbf"
    print(f">>> FINAL CHOSEN MODE: {chosen_mode}", flush=True)

    def auto_regions_from_dng_feat(dng_feat_arr, H_ply2dng, wp, hp):
        """Build 4 non-overlapping diagnostic ROIs in PLY grid space from aligned upright DNG bbox."""
        ys_d, xs_d = np.where(dng_feat_arr > 0.25)
        if xs_d.size < 200:
            ys_d, xs_d = np.where(dng_feat_arr > 0.10)
        dx0, dx1 = float(np.percentile(xs_d, 0.5)), float(np.percentile(xs_d, 99.5))
        dy0, dy1 = float(np.percentile(ys_d, 0.5)), float(np.percentile(ys_d, 99.5))
        H_inv = np.linalg.inv(H_ply2dng)

        def dng_to_ply(xd, yd):
            p = H_inv @ np.array([xd, yd, 1.0], dtype=np.float64)
            return float(p[0] / p[2]), float(p[1] / p[2])

        # Measure motif span in PLY grid to size square closeup windows nicely
        corners_p = np.array([
            dng_to_ply(dx0, dy0), dng_to_ply(dx1, dy0),
            dng_to_ply(dx1, dy1), dng_to_ply(dx0, dy1),
        ])
        span_p = float(max(corners_p[:, 0].max() - corners_p[:, 0].min(),
                           corners_p[:, 1].max() - corners_p[:, 1].min()))
        half = int(np.clip(round(0.28 * span_p), 180, 320))

        specs = [
            ("Motif center",         0.52, 0.44),
            ("Left stem & upper",    0.20, 0.44),
            ("Bottom-left detail",   0.22, 0.85),
            ("Right body & top",     0.78, 0.30),
        ]
        out = []
        for name, rx, ry in specs:
            cx_p, cy_p = dng_to_ply(dx0 + rx * (dx1 - dx0), dy0 + ry * (dy1 - dy0))
            x0 = int(np.clip(round(cx_p) - half, 0, max(0, wp - 2 * half)))
            y0 = int(np.clip(round(cy_p) - half, 0, max(0, hp - 2 * half)))
            x1 = min(wp, x0 + 2 * half)
            y1 = min(hp, y0 + 2 * half)
            out.append((name, x0, y0, x1, y1))
        return out


    regions = auto_regions_from_dng_feat(dng_feat, H_ply_to_dng, W_p, H_p)
    print("\n[Per-region edge NCC & mean shift]", flush=True)
    for rname, x0, y0, x1, y1 in regions:
        rm = inner_clean[y0:y1, x0:x1]
        ps = ply_sub[y0:y1, x0:x1]
        hm = ncc(ps, w_m37_h[y0:y1, x0:x1], rm)
        fm = ncc(ps, w_m37_f[y0:y1, x0:x1], rm)
        he = ncc(ps, w_e_h[y0:y1, x0:x1], rm)
        fe = ncc(ps, w_e_f[y0:y1, x0:x1], rm)
        md = float(mag[y0:y1, x0:x1].mean())
        print(f"  {rname:26s} | mix37: {hm:.4f}->{fm:.4f} ({fm-hm:+.4f}) | edge: {he:.4f}->{fe:.4f} ({fe-he:+.4f}) | mean|d|={md:.2f}px ({md*0.15:.2f}mm)", flush=True)

    np.savez_compressed(
        os.path.join(WORK, "alignment_result.npz"),
        H_ply_to_dng=H_ply_to_dng,
        H_init=H_init,
        flow_dx=flow_dx,
        flow_dy=flow_dy,
        chosen_mode=np.array(chosen_mode),
        coarse_best_combo=al["coarse_best_combo"],
        coarse_flip=al["coarse_flip"],
        coarse_angle_deg=al["coarse_angle_deg"],
        coarse_scale=al["coarse_scale"],
        coarse_top3_ncc=al["coarse_top3_ncc"],
        metrics_json=np.array(json.dumps(metrics)),
    )

    # ---------------------------------------------------------------------------
    # 3. Render final align_check.png and closeup_check.png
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
        shade = np.clip((0.35 + 0.78 * diff) * ao, 0.25, 1.20)
        shade[~mask] = 1.0
        return shade

    shade = make_relief_shading(height_hp, normal_hf, inner_clean)
    ov_h = make_overlay_red(w_bgr_h, ply_sub, thr=0.14)
    ov_f = make_overlay_red(w_bgr_f, ply_sub, thr=0.14)
    fused_f = np.clip(w_bgr_f.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)

    # Crop overview cleanly around active scan region
    emb_all = ((ply_sub > 0.15) | (w_s_f > 0.15)) & inner_clean
    ys, xs = np.where(cv2.GaussianBlur(emb_all.astype(np.float32), (0, 0), 5.0) > 0.15)
    cy0, cy1 = max(0, int(ys.min()) - 60), min(H_p, int(ys.max()) + 60)
    cx0, cx1 = max(0, int(xs.min()) - 60), min(W_p, int(xs.max()) + 60)

    pw_vis = 900
    ph_vis = int(round((cy1 - cy0) * pw_vis / (cx1 - cx0)))
    p1 = cv2.resize(ov_h[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(ov_f[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(fused_f[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)

    bar_h = 64
    canvas = np.full((ph_vis + bar_h, pw_vis * 3 + 20, 3), 24, dtype=np.uint8)
    canvas[bar_h:, 0:pw_vis] = p1
    canvas[bar_h:, pw_vis+10:pw_vis*2+10] = p2
    canvas[bar_h:, pw_vis*2+20:pw_vis*3+20] = p3
    cv2.putText(canvas, f"1. Pure Homog | mix37={metrics['homog_inner_mix37']:.4f} edge={metrics['homog_inner_edge']:.4f}",
                (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"2. Homog+SmoothRBF | mix37={metrics['rbf_inner_mix37']:.4f} edge={metrics['rbf_inner_edge']:.4f} p95={metrics['flow_mag_p95_emb']:.1f}px",
                (pw_vis + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (200, 255, 200), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"3. Color x PLY Relief (homog_plus_rbf | jac>={metrics['flow_jac_min']:.2f})",
                (pw_vis*2 + 34, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 235, 190), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(QA_DIR, "align_check.png"), canvas)

    # Render crisp closeup_check.png with non-overlapping titles
    cell_w, cell_h = 560, 560
    hdr_h, row_gap, col_gap, top_h = 48, 10, 10, 56
    sheet_w = cell_w * 3 + col_gap * 2
    sheet_h = top_h + len(regions) * (hdr_h + cell_h + row_gap)
    sheet = np.full((sheet_h, sheet_w, 3), 24, dtype=np.uint8)
    cv2.putText(sheet, f"Left: Pure Homography + normal_hf red  |  Mid: Homog+SmoothRBF + normal_hf red  |  Right: Final Color x Relief (homog_plus_rbf)",
                (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    for idx, (rname, x0, y0, x1, y1) in enumerate(regions):
        ry = top_h + idx * (hdr_h + cell_h + row_gap)
        rm = inner_clean[y0:y1, x0:x1]
        ps = ply_sub[y0:y1, x0:x1]
        hm = ncc(ps, w_m37_h[y0:y1, x0:x1], rm)
        fm = ncc(ps, w_m37_f[y0:y1, x0:x1], rm)
        he = ncc(ps, w_e_h[y0:y1, x0:x1], rm)
        fe = ncc(ps, w_e_f[y0:y1, x0:x1], rm)

        for ci, img in enumerate([ov_h[y0:y1, x0:x1], ov_f[y0:y1, x0:x1], fused_f[y0:y1, x0:x1]]):
            cx = ci * (cell_w + col_gap)
            ih, iw = img.shape[:2]
            sc = min(cell_w / iw, cell_h / ih)
            nw, nh = int(round(iw * sc)), int(round(ih * sc))
            res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
            ox = cx + (cell_w - nw) // 2
            oy = ry + hdr_h + (cell_h - nh) // 2
            sheet[oy:oy+nh, ox:ox+nw] = res

        cv2.putText(sheet, f"{idx+1}. {rname} | Homog edge={he:.3f}",
                    (10, ry + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"RBF mix={fm:.3f} edge={fe:.3f} ({fe-he:+.3f})",
                    (cell_w + col_gap + 10, ry + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 255, 200), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"Color x 3D Relief ({x1-x0}x{y1-y0} px)",
                    ((cell_w + col_gap) * 2 + 10, ry + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 235, 190), 1, cv2.LINE_AA)

    cv2.imwrite(os.path.join(QA_DIR, "closeup_check.png"), sheet)
    print(f"[Vis] Updated align_check.png & closeup_check.png ({time.time()-t0:.2f}s)", flush=True)

    # ---------------------------------------------------------------------------
    # 4. Step E: Streaming full 9,046,040-vertex PLY color mapping
    # ---------------------------------------------------------------------------
    t_ply = time.time()
    orig_size = os.path.getsize(PLY_IN)

    origin = frame["origin"].astype(np.float64)
    basis = frame["basis"].astype(np.float64)
    u_min = float(frame["u_min"])
    v_max = float(frame["v_max"])
    mm_per_px = float(frame["mm_per_px"])
    grid_w = int(frame["grid_w"])
    grid_h = int(frame["grid_h"])
    inv_res = 1.0 / mm_per_px

    b00, b01, b02 = float(basis[0, 0]), float(basis[0, 1]), float(basis[0, 2])
    b10, b11, b12 = float(basis[1, 0]), float(basis[1, 1]), float(basis[1, 2])
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

    H = H_ply_to_dng
    h00, h01, h02 = float(H[0, 0]), float(H[0, 1]), float(H[0, 2])
    h10, h11, h12 = float(H[1, 0]), float(H[1, 1]), float(H[1, 2])
    h20, h21, h22 = float(H[2, 0]), float(H[2, 1]), float(H[2, 2])

    v_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    assert v_dtype.itemsize == 27

    def bilinear_sample_f32(img2d, xs, ys):
        """Fast bilinear sampling of float32 2D array with boundary clamp."""
        h, w = img2d.shape
        xc = np.clip(xs, 0.0, w - 1.0001)
        yc = np.clip(ys, 0.0, h - 1.0001)
        x0 = xc.astype(np.int32)
        y0 = yc.astype(np.int32)
        wx = (xc - x0).astype(np.float32)
        wy = (yc - y0).astype(np.float32)
        v00 = img2d[y0, x0]
        v01 = img2d[y0, x0 + 1]
        v10 = img2d[y0 + 1, x0]
        v11 = img2d[y0 + 1, x0 + 1]
        return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy

    def bilinear_sample_rgb_u8(rgb_img, xs, ys):
        """Fast bilinear sampling of uint8 HxWx3 RGB array with boundary clamp."""
        h, w, _ = rgb_img.shape
        xc = np.clip(xs, 0.0, w - 1.0001)
        yc = np.clip(ys, 0.0, h - 1.0001)
        x0 = xc.astype(np.int32)
        y0 = yc.astype(np.int32)
        wx = (xc - x0).astype(np.float32)
        wy = (yc - y0).astype(np.float32)
        w00 = (1.0 - wx) * (1.0 - wy)
        w01 = wx * (1.0 - wy)
        w10 = (1.0 - wx) * wy
        w11 = wx * wy
        out = np.empty((xs.size, 3), dtype=np.uint8)
        for c in range(3):
            ch = rgb_img[..., c]
            val = (
                ch[y0, x0].astype(np.float32) * w00
                + ch[y0, x0 + 1].astype(np.float32) * w01
                + ch[y0 + 1, x0].astype(np.float32) * w10
                + ch[y0 + 1, x0 + 1].astype(np.float32) * w11
            )
            out[:, c] = np.clip(np.rint(val), 0, 255).astype(np.uint8)
        return out

    n_verts = 0
    chunk_size = 500_000
    n_oob = 0
    emb_rgb_sum = np.zeros(3, dtype=np.float64)
    emb_cnt = 0
    bg_rgb_sum = np.zeros(3, dtype=np.float64)
    bg_cnt = 0
    total_rgb_sum = np.zeros(3, dtype=np.float64)
    emb_samples = []
    bg_samples = []

    with open(PLY_IN, "rb") as fin, open(PLY_OUT, "wb") as fout:
        # Copy header verbatim and parse vertex count
        header_bytes = b""
        while True:
            line = fin.readline()
            if not line:
                raise RuntimeError("EOF before end_header")
            header_bytes += line
            if line.startswith(b"element vertex "):
                n_verts = int(line.split()[2])
            if line.strip() == b"end_header":
                break
        fout.write(header_bytes)
        print(f"[PLY] Header={len(header_bytes)} bytes, n_verts={n_verts:,}", flush=True)

        remaining = n_verts
        done = 0
        while remaining > 0:
            cnt = min(chunk_size, remaining)
            raw = fin.read(cnt * 27)
            if len(raw) != cnt * 27:
                raise RuntimeError(f"Short read: {len(raw)} vs {cnt*27}")
            # Copy into writable structured array
            arr = np.frombuffer(raw, dtype=v_dtype).copy()
            dx = arr["x"].astype(np.float64) - ox
            dy = arr["y"].astype(np.float64) - oy
            dz = arr["z"].astype(np.float64) - oz
            u = dx * b00 + dy * b01 + dz * b02
            v = dx * b10 + dy * b11 + dz * b12
            col = (u - u_min) * inv_res
            row = (v_max - v) * inv_res

            # Apply smooth RBF displacement field in PLY grid space
            dxf = bilinear_sample_f32(flow_dx, col, row)
            dyf = bilinear_sample_f32(flow_dy, col, row)
            col_s = col + dxf
            row_s = row + dyf

            # Project to DNG pixel coordinates via Homography
            hx = h00 * col_s + h01 * row_s + h02
            hy = h10 * col_s + h11 * row_s + h12
            hw = h20 * col_s + h21 * row_s + h22
            dng_x = hx / hw
            dng_y = hy / hw

            oob = (dng_x < 0.0) | (dng_x > W_d - 1.0) | (dng_y < 0.0) | (dng_y > H_d - 1.0)
            n_oob += int(oob.sum())

            rgb = bilinear_sample_rgb_u8(dng_rgb, dng_x, dng_y)
            arr["r"] = rgb[:, 0]
            arr["g"] = rgb[:, 1]
            arr["b"] = rgb[:, 2]
            fout.write(arr.tobytes())

            # Color sanity stats
            total_rgb_sum += rgb.sum(axis=0)
            dng_ix = np.clip(np.rint(dng_x).astype(np.int32), 0, W_d - 1)
            dng_iy = np.clip(np.rint(dng_y).astype(np.int32), 0, H_d - 1)
            fval = dng_feat[dng_iy, dng_ix]
            is_emb = fval > 0.55
            is_bg = (fval == 0.0) & (~oob)
            if is_emb.any():
                emb_rgb_sum += rgb[is_emb].sum(axis=0)
                emb_cnt += int(is_emb.sum())
                if len(emb_samples) < 50000:
                    emb_samples.append(rgb[is_emb][::max(1, int(is_emb.sum()) // 3000)])
            if is_bg.any():
                bg_rgb_sum += rgb[is_bg].sum(axis=0)
                bg_cnt += int(is_bg.sum())
                if len(bg_samples) < 50000:
                    bg_samples.append(rgb[is_bg][::max(1, int(is_bg.sum()) // 3000)])

            done += cnt
            remaining -= cnt

        # Stream-copy faces + trailing bytes verbatim
        copy_buf = 16 * 1024 * 1024
        face_bytes = 0
        while True:
            buf = fin.read(copy_buf)
            if not buf:
                break
            fout.write(buf)
            face_bytes += len(buf)

    t_ply_elapsed = time.time() - t_ply
    out_size = os.path.getsize(PLY_OUT)
    print(f"\n[PLY Verify] Done in {t_ply_elapsed:.2f}s", flush=True)
    print(f"  Input size : {orig_size:,} bytes", flush=True)
    print(f"  Output size: {out_size:,} bytes (exact match: {orig_size == out_size})", flush=True)
    print(f"  Tail bytes : {face_bytes:,} bytes (faces + vendor footer copied verbatim)", flush=True)
    print(f"  Clamped OOB: {n_oob:,} / {n_verts:,} ({100.0 * n_oob / n_verts:.4f}%)", flush=True)
    print(f"  Mean RGB overall   : {np.round(total_rgb_sum / n_verts, 2).tolist()}", flush=True)
    print(f"  Mean RGB white cloth: {np.round(bg_rgb_sum / max(bg_cnt, 1), 2).tolist()} (n={bg_cnt:,})", flush=True)
    print(f"  Mean RGB embroidery : {np.round(emb_rgb_sum / max(emb_cnt, 1), 2).tolist()} (n={emb_cnt:,})", flush=True)

    if emb_samples:
        es = np.vstack(emb_samples)
        print(f"  Emb RGB p10/p50/p90 : p10={np.percentile(es,10,axis=0).round(1).tolist()} p50={np.percentile(es,50,axis=0).round(1).tolist()} p90={np.percentile(es,90,axis=0).round(1).tolist()}", flush=True)
        # Check color diversity (G-R and B-R and channel std)
        print(f"  Emb R<G frac={float((es[:,1]>es[:,0]).mean()):.3f}, R<B frac={float((es[:,2]>es[:,0]).mean()):.3f}, G>B frac={float((es[:,1]>es[:,2]).mean()):.3f}", flush=True)
    if bg_samples:
        bs = np.vstack(bg_samples)
        sat = (bs.max(axis=1) - bs.min(axis=1)).astype(np.float32)
        print(f"  Cloth RGB p50={np.percentile(bs,50,axis=0).round(1).tolist()}, median(max-min)={float(np.median(sat)):.1f}", flush=True)

    assert orig_size == out_size, "Output PLY size mismatch!"

    # Remove temporary cache files created during iteration
    for fn in ["_tmp_warped_h.npy", "_tmp_warped_f.npy", "_tmp_ply_sub.npy", "_tmp_shade.npy", "align_grid_debug.png"]:
        p = os.path.join(WORK, fn)
        if os.path.exists(p):
            os.remove(p)

    print(f"\nALL DONE in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
