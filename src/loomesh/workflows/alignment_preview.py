"""Registration QA views. Display-only flow must never be used to color the surface."""

from pathlib import Path

import cv2
import numpy as np

from loomesh.core.imaging.features import detail_boxes
from loomesh.core.registration.local import (
    LocalAlignment,
)
from loomesh.core.registration.matching import (
    ScanFeatures,
    displace_features,
    displacement_grid,
    masked_ncc,
    project_to_scan,
)
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.textures import write_bgr


def _overlay(bgr, ply_edge_map, thr=0.14):
    out = bgr.astype(np.float32).copy()
    alpha = np.clip((ply_edge_map - thr) / 0.35, 0.0, 1.0)
    out[..., 0] = out[..., 0] * (1.0 - 0.85 * alpha) + 30.0 * (0.85 * alpha)
    out[..., 1] = out[..., 1] * (1.0 - 0.85 * alpha) + 30.0 * (0.85 * alpha)
    out[..., 2] = out[..., 2] * (1.0 - 0.85 * alpha) + 255.0 * (0.85 * alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def _shading(hp_map, nhf_map, mask):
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


def _overview_panels(scan, reference, candidate, features, final_bgr, padding):
    ply_sub, inner_clean, height_hp, normal_hf = scan
    H_p, W_p = ply_sub.shape
    shade = _shading(height_hp, normal_hf, inner_clean)
    fused = np.clip(final_bgr.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
    ov_h = _overlay(reference, ply_sub)
    ov_f = _overlay(candidate, ply_sub)
    emb_all = ((ply_sub > 0.15) | (features > 0.15)) & inner_clean
    ys, xs = np.where(cv2.GaussianBlur(emb_all.astype(np.float32), (0, 0), 5.0) > 0.15)
    cy0, cy1 = max(0, int(ys.min()) - padding), min(H_p, int(ys.max()) + padding)
    cx0, cx1 = max(0, int(xs.min()) - padding), min(W_p, int(xs.max()) + padding)

    pw_vis = 900
    ph_vis = round((cy1 - cy0) * pw_vis / (cx1 - cx0))
    p1 = cv2.resize(ov_h[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(ov_f[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(fused[cy0:cy1, cx0:cx1], (pw_vis, ph_vis), interpolation=cv2.INTER_AREA)

    bar_h = 64
    canvas = np.full((ph_vis + bar_h, pw_vis * 3 + 20, 3), 24, dtype=np.uint8)
    canvas[bar_h:, 0:pw_vis] = p1
    canvas[bar_h:, pw_vis + 10 : pw_vis * 2 + 10] = p2
    canvas[bar_h:, pw_vis * 2 + 20 : pw_vis * 3 + 20] = p3

    return canvas, (ov_h, ov_f, fused)


def render_coarse_preview(
    path: Path, scan: ScanFeatures, preview: tuple[np.ndarray, np.ndarray, np.ndarray], metrics: dict
) -> None:
    """Generate the diagnostic full-view overlay when invoked without --coarse-only."""
    canvas, _ = _overview_panels(scan, *preview, preview[0], 80)
    pw_vis = 900
    chosen_mode = "homog"
    t1 = f"1. Homog + normal_hf | mix={metrics['homog_inner_mix']:.4f} edge={metrics['homog_inner_edge']:.4f}"
    t2 = f"2. Homog+Flow + normal_hf | mix={metrics['flow_inner_mix']:.4f} edge={metrics['flow_inner_edge']:.4f} max={metrics['flow_mag_max']:.1f}px"
    t3 = f"3. Color x PLY Relief ({chosen_mode})"
    cv2.putText(canvas, t1, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas, t2, (pw_vis + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        t3,
        (pw_vis * 2 + 34, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    write_bgr(path, canvas)


def _label_final(canvas, metrics):
    pw_vis = 900
    chosen_mode = metrics["mode"]
    cv2.putText(
        canvas,
        f"1. Pure Homog | mix37={metrics['homog_inner_mix37']:.4f} edge={metrics['homog_inner_edge']:.4f}",
        (14, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"2. {chosen_mode} | mix37={metrics['rbf_inner_mix37']:.4f} edge={metrics['rbf_inner_edge']:.4f} p95={metrics['flow_mag_p95_emb']:.1f}px",
        (pw_vis + 24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (200, 255, 200),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"3. Color x PLY Relief ({chosen_mode} | jac>={metrics['flow_jac_min']:.2f})",
        (pw_vis * 2 + 34, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 235, 190),
        2,
        cv2.LINE_AA,
    )


def _closeups(panels, regions, scan, alignment, spacing):
    ov_h, ov_f, fused_f = panels
    chosen_mode = alignment.metrics["mode"]
    ply_sub, inner_clean, _, _ = scan
    _, w_e_h, w_m37_h, _ = alignment.projected
    _, w_e_f, w_m37_f, _ = alignment.corrected
    mag = np.hypot(alignment.dx, alignment.dy)
    # Render crisp closeup_check.png with non-overlapping titles
    cell_w, cell_h = 560, 560
    hdr_h, row_gap, col_gap, top_h = 48, 10, 10, 56
    sheet_w = cell_w * 3 + col_gap * 2
    sheet_h = top_h + len(regions) * (hdr_h + cell_h + row_gap)
    sheet = np.full((sheet_h, sheet_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        sheet,
        f"Left: Homography  |  Mid: {chosen_mode} + normal_hf red  |  Right: Final Color x Relief",
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for idx, (rname, x0, y0, x1, y1) in enumerate(regions):
        ry = top_h + idx * (hdr_h + cell_h + row_gap)
        rm = inner_clean[y0:y1, x0:x1]
        ps = ply_sub[y0:y1, x0:x1]
        hm = masked_ncc(ps, w_m37_h[y0:y1, x0:x1], rm)
        fm = masked_ncc(ps, w_m37_f[y0:y1, x0:x1], rm)
        he = masked_ncc(ps, w_e_h[y0:y1, x0:x1], rm)
        fe = masked_ncc(ps, w_e_f[y0:y1, x0:x1], rm)
        md = float(mag[y0:y1, x0:x1].mean())
        print(
            f"  {rname:26s} | mix37: {hm:.4f}->{fm:.4f} ({fm - hm:+.4f}) | edge: {he:.4f}->{fe:.4f} ({fe - he:+.4f}) | mean|d|={md:.2f}px ({md * spacing:.2f}mm)",
            flush=True,
        )
        for ci, img in enumerate([ov_h[y0:y1, x0:x1], ov_f[y0:y1, x0:x1], fused_f[y0:y1, x0:x1]]):
            cx = ci * (cell_w + col_gap)
            ih, iw = img.shape[:2]
            sc = min(cell_w / iw, cell_h / ih)
            nw, nh = round(iw * sc), round(ih * sc)
            res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
            ox = cx + (cell_w - nw) // 2
            oy = ry + hdr_h + (cell_h - nh) // 2
            sheet[oy : oy + nh, ox : ox + nw] = res

        _label_row(sheet, idx, ry, rname, he, fm, fe, (x1 - x0, y1 - y0))
    return sheet


def _label_row(sheet, idx, ry, rname, he, fm, fe, size):
    cell_w, col_gap = 560, 10
    cv2.putText(
        sheet,
        f"{idx + 1}. {rname} | Homog edge={he:.3f}",
        (10, ry + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (220, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        f"RBF mix={fm:.3f} edge={fe:.3f} ({fe - he:+.3f})",
        (cell_w + col_gap + 10, ry + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (200, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        f"Color x 3D Relief ({size[0]}x{size[1]} px)",
        ((cell_w + col_gap) * 2 + 10, ry + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 235, 190),
        1,
        cv2.LINE_AA,
    )


def render_alignment_preview(
    paths: ArtifactPaths,
    scan: ScanFeatures,
    bgr: np.ndarray,
    H: np.ndarray,
    alignment: LocalAlignment,
    spacing: float,
) -> None:
    rows, cols = scan.normalized.shape
    reference = project_to_scan(bgr, H, (rows, cols), (240, 240, 240))
    corrected = displace_features(
        reference, *displacement_grid(alignment.dx, alignment.dy), (240, 240, 240)
    )
    canvas, panels = _overview_panels(
        scan, reference, corrected, alignment.corrected.solid, corrected, 60
    )
    _label_final(canvas, alignment.metrics)
    write_bgr(paths.align_check, canvas)
    regions = [
        (f"Detail {i}", *box) for i, box in enumerate(detail_boxes(alignment.corrected.solid, 4), 1)
    ]
    write_bgr(paths.closeup_check, _closeups(panels, regions, scan, alignment, spacing))
