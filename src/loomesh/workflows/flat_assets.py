"""Bake and inspect the optional display surface after scientific flattening."""

import json
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from loomesh.core.assets.mesh import MESH_STEP, build_surface_mesh
from loomesh.core.assets.normals import bake_tangent_normals, normal_statistics, resolve_normals
from loomesh.core.raster import ScanAccumulator
from loomesh.core.surface.cloth import EMB_THRESH, GAP_EMB_THRESH
from loomesh.workflows.aligned_scan import AlignedScan
from loomesh.workflows.flatten_cloth import ClothFit
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_mesh import save_surface_mesh
from loomesh.workflows.textures import write_texture


def _sign_checks(scan, texture, high, mesh, height_flat):
    """Validate sign against both the full height gradient and microrelief."""
    mm_per_px = float(scan.frame["mm_per_px"])
    H_p, W_p = height_flat.shape
    tx, ty = texture.x, texture.y
    N_high = high.vectors
    chk_m = scan.inner & scan.observed & texture.valid & (scan.response > 0.35)
    if chk_m.sum() < 3:
        raise ValueError("insufficient normal verification support")
    neg_dh_du = -(np.gradient(height_flat, axis=1) / mm_per_px)
    neg_dh_dv = np.gradient(height_flat, axis=0) / mm_per_px  # -(-d/drow) = +d/drow
    h_low_on_full = cv2.resize(
        mesh.smoothed_mm[::MESH_STEP, ::MESH_STEP], (W_p, H_p), interpolation=cv2.INTER_LINEAR
    )
    res_micro = height_flat - h_low_on_full
    neg_dres_du = -(np.gradient(res_micro, axis=1) / mm_per_px)
    neg_dres_dv = np.gradient(res_micro, axis=0) / mm_per_px
    corr_tx_du = float(np.corrcoef(tx[chk_m], neg_dh_du[chk_m])[0, 1])
    corr_ty_dv = float(np.corrcoef(ty[chk_m], neg_dh_dv[chk_m])[0, 1])
    corr_micro_du = float(np.corrcoef(tx[chk_m], neg_dres_du[chk_m])[0, 1])
    corr_micro_dv = float(np.corrcoef(ty[chk_m], neg_dres_dv[chk_m])[0, 1])
    # Also check raw N_high (nu, nv) vs (-dh/du, -dh/dv) on total height_flat (both raw and s=1 smoothed for weave-grain robustness)!
    corr_nh_u = float(np.corrcoef(N_high[chk_m, 0], neg_dh_du[chk_m])[0, 1])
    corr_nh_v = float(np.corrcoef(N_high[chk_m, 1], neg_dh_dv[chk_m])[0, 1])
    hf_s1 = gaussian_filter(height_flat, 1.0)
    neg_dhs1_du = -(np.gradient(hf_s1, axis=1) / mm_per_px)
    neg_dhs1_dv = np.gradient(hf_s1, axis=0) / mm_per_px
    nu_s1 = gaussian_filter(N_high[..., 0], 1.0)
    nv_s1 = gaussian_filter(N_high[..., 1], 1.0)
    corr_nh_s1_u = float(np.corrcoef(nu_s1[chk_m], neg_dhs1_du[chk_m])[0, 1])
    corr_nh_s1_v = float(np.corrcoef(nv_s1[chk_m], neg_dhs1_dv[chk_m])[0, 1])
    if not (corr_nh_s1_u > 0.15 and corr_nh_s1_v > 0.15):
        raise ValueError(f"Flattened normal sign mismatch! s=1 u={corr_nh_s1_u}, v={corr_nh_s1_v}")
    return {
        "corr_N_high_vs_neg_grad_h_flat_u": round(corr_nh_u, 4),
        "corr_N_high_vs_neg_grad_h_flat_v": round(corr_nh_v, 4),
        "corr_N_high_s1_vs_neg_grad_h_flat_s1_u": round(corr_nh_s1_u, 4),
        "corr_N_high_s1_vs_neg_grad_h_flat_s1_v": round(corr_nh_s1_v, 4),
        "corr_tangent_vs_neg_grad_h_flat_u": round(corr_tx_du, 4),
        "corr_tangent_vs_neg_grad_h_flat_v": round(corr_ty_dv, 4),
        "corr_tangent_vs_neg_grad_micro_u": round(corr_micro_du, 4),
        "corr_tangent_vs_neg_grad_micro_v": round(corr_micro_dv, 4),
    }


def _flat_normals(ap, scan, high, mesh, height_flat):
    texture = bake_tangent_normals(mesh.grid_normals, high, scan.valid, scan.inner)
    checks = _sign_checks(scan, texture, high, mesh, height_flat)
    cloth = scan.inner & scan.observed & texture.valid & (scan.response < 0.05)
    embroidery = scan.inner & scan.observed & texture.valid & (scan.response > 0.55)
    if not cloth.any() or not embroidery.any():
        raise ValueError("insufficient cloth or embroidery normal samples")
    write_texture(ap.normal_flat_png, texture.rgb)
    stats = normal_statistics(texture, cloth, embroidery)
    return {
        "raw_mean_nw_before_flip": round(high.mean_w, 5),
        "flipped_to_plus_w": high.mean_w < 0,
        "tbn_handedness_dot": round(texture.handedness, 6),
        **stats,
        "emb_tilt_p95": round(stats["emb_tilt_p95"], 4),
        "cloth_tilt_p95": round(stats["cloth_tilt_p95"], 4),
        **checks,
    }


def _height_stats(scan, fit, height_flat):
    raw = scan.height_mm[fit.anchors]
    raw_p1, raw_p50, raw_p99 = np.percentile(raw, [1, 50, 99])
    raw_std = float(raw.std())
    raw_p99_p1 = float(raw_p99 - raw_p1)
    emb_eval_mask = scan.observed & (scan.response > 0.35)
    emb_eval_55 = scan.observed & (scan.response > 0.55)
    cf = height_flat[fit.anchors]
    cp = np.percentile(cf, [1, 50, 99])
    ef = height_flat[emb_eval_mask]
    ep = np.percentile(ef, [5, 10, 50, 90, 95, 99])
    ef55 = height_flat[emb_eval_55]
    ep55 = np.percentile(ef55, [5, 10, 50, 90, 95, 99])
    fl = height_flat[fit.motif]
    flp = np.percentile(fl, [5, 10, 50, 90, 95, 99])
    return {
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
            "main_motif_mean_mm": round(float(fl.mean()), 4),
            "main_motif_p5_10_50_90_95_99_mm": [round(float(x), 4) for x in flp],
        },
    }


def bake_flat_assets(
    ap: ArtifactPaths, scan: AlignedScan, fit: ClothFit, grid: ScanAccumulator, start: float
) -> None:
    high = resolve_normals(grid)
    flat = (scan.height_mm - fit.field.height_mm).astype(np.float32)
    mesh = build_surface_mesh(flat, scan.valid, scan.frame, scan.scan_to_image)
    mesh_meta, _ = save_surface_mesh(mesh, scan, ap.mesh_data_flat)
    normal_meta = _flat_normals(ap, scan, high, mesh, flat)
    support = fit.support
    selected = fit.chosen
    dilate_px = support["dilate_px"]
    mm_per_px = float(scan.frame["mm_per_px"])
    meta = {
        "source_ply": str(ap.colored_ply),
        "flattened_ply": str(ap.flattened_colored_ply),
        "flattened_ply_bytes": ap.flattened_colored_ply.stat().st_size,
        "albedo_path": str(ap.albedo_png),
        "roughness_path": str(ap.roughness_png),
        "normal_flat_path": str(ap.normal_flat_png),
        "mesh_flat_path": str(ap.mesh_data_flat),
        **mesh_meta,
        "normal_size": list(flat.shape[::-1]),
        "normal_bytes": ap.normal_flat_png.stat().st_size,
        "tps_params": {
            "grid_step": selected["step_px"],
            "grid_shape_wh": selected["grid_shape_wh"],
            "emb_thresh": EMB_THRESH,
            "emb_dilate_px": dilate_px,
            "emb_dilate_mm": round(dilate_px * mm_per_px, 3),
            "gap_emb_thresh": GAP_EMB_THRESH,
            "gap_nhf_p90": round(support["gap_nhf_p90"], 5),
            "lam2_chosen": selected["lam2"],
            "lam1": selected["lam1"],
            "effective_lam2": selected["effective_lam2"],
            "anchor_support": support,
            "sweep": fit.sweep,
        },
        **_height_stats(scan, fit, flat),
        "normal_stats": normal_meta,
        "elapsed_sec": round(time.perf_counter() - start, 2),
    }
    ap.assets_meta_flat.write_text(json.dumps(meta, indent=2), encoding="utf8")
    _plot_report(ap, scan, fit, flat, meta)


def _draw_profiles(fig, axes, scan, fit, flat, row, col):
    area = axes[1, 1]
    area.axis("off")
    subgrid = area.get_subplotspec().subgridspec(2, 1, hspace=0.40)
    spacing = float(scan.frame["mm_per_px"])
    labels = (
        f"4a. Horizontal Profile across Main Motif (row y={row})",
        f"4b. Vertical Profile across Main Motif (col x={col})",
    )
    for i, line in enumerate([(row, slice(None)), (slice(None), col)]):
        ax = fig.add_subplot(subgrid[i])
        valid = scan.observed[line]
        x_mm = np.arange(valid.size) * spacing
        raw = scan.height_mm[line]
        ax.plot(x_mm[valid], raw[valid], color="#1f77b4", lw=1.0, alpha=0.85, label="Raw h")
        ax.plot(
            x_mm[valid],
            fit.field.height_mm[line][valid],
            color="#ff7f0e",
            lw=1.2,
            ls="--",
            label="Fitted cloth f",
        )
        ax.plot(x_mm[valid], flat[line][valid], color="#d62728", lw=1.2, label="Flattened w_flat")
        ax.fill_between(
            x_mm,
            -4,
            6,
            where=scan.response[line] > EMB_THRESH,
            color="#999999",
            alpha=0.18,
            label="Embroidery",
        )
        ax.set_ylim(
            float(np.percentile(raw[valid], 1)) - 1.0, float(np.percentile(raw[valid], 99)) + 1.0
        )
        ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
        ax.set_title(labels[i], fontsize=10, fontweight="bold")
        if i == 1:
            ax.set_xlabel("Position (mm)")
        ax.set_ylabel("mm")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", ncol=4, fontsize=7.5)


def _plot_report(ap, scan, fit, height_flat, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    valid_mask = scan.valid
    height_map = scan.height_mm
    f_full = fit.field.height_mm
    emb_mask = scan.response > EMB_THRESH
    lam2_chosen = fit.chosen["lam2"]
    dilate_px = fit.support["dilate_px"]
    raw = height_map[fit.anchors]
    raw_std = float(raw.std())
    raw_p99_p1 = float(np.percentile(raw, 99) - np.percentile(raw, 1))
    cf = height_flat[fit.anchors]
    cp = np.percentile(cf, [1, 50, 99])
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
        fontsize=11,
        fontweight="bold",
    )
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.042, pad=0.02, label="w (mm)")
    axes[0, 0].axis("off")

    # Panel 2: Fitted TPS cloth surface f(u, v) + embroidery contour
    im1 = axes[0, 1].imshow(f_vis, cmap="viridis", vmin=vmin_r, vmax=vmax_r)
    axes[0, 1].contour(
        emb_mask.astype(np.uint8), levels=[0.5], colors="white", linewidths=0.55, alpha=0.85
    )
    axes[0, 1].set_title(
        f"2. Fitted Biharmonic TPS Cloth f(u,v) (lam2={lam2_chosen}, dil={dilate_px}px)\n"
        f"white contour = emb_raw > {EMB_THRESH} (with pure white gap anchors)",
        fontsize=11,
        fontweight="bold",
    )
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.042, pad=0.02, label="f (mm)")
    axes[0, 1].axis("off")

    # Panel 3: Flattened relative height [-0.5, +0.8] mm
    norm_f = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.8)
    im2 = axes[1, 0].imshow(h_flat_vis, cmap="RdBu_r", norm=norm_f)
    y, x = np.where(fit.motif)
    fl_row = round(float(y.mean()))
    fl_col = round(float(x.mean()))
    axes[1, 0].axhline(
        fl_row, color="#111111", linestyle="--", linewidth=0.9, alpha=0.75, label=f"H profile y={fl_row}"
    )
    axes[1, 0].axvline(
        fl_col, color="#006633", linestyle="--", linewidth=0.9, alpha=0.75, label=f"V profile x={fl_col}"
    )
    axes[1, 0].legend(loc="lower right", fontsize=8, framealpha=0.85)
    axes[1, 0].set_title(
        f"3. Flattened Relative Height (w_flat = w - f)\n"
        f"cloth std = {cf.std():.4f} mm ({meta['cloth_stats']['std_reduction_factor']:.1f}x) | "
        f"p99-p1 = {cp[2] - cp[0]:.4f} mm ({meta['cloth_stats']['p99_p1_reduction_factor']:.1f}x)",
        fontsize=11,
        fontweight="bold",
    )
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.042, pad=0.02, label="w_flat (mm)")
    axes[1, 0].axis("off")
    _draw_profiles(fig, axes, scan, fit, height_flat, fl_row, fl_col)
    fig.suptitle(
        "Suzhou Embroidery Cloth Flattening QA (Weighted Biharmonic TPS + Micro Stitch Preservation)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    plt.savefig(ap.flatten_check, dpi=120, bbox_inches="tight")
    plt.close(fig)
