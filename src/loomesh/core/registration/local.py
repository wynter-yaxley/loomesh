"""Evaluate the global fit before refining it with sparse local matches."""

from typing import NamedTuple

import numpy as np

from loomesh.core.registration.displacement import fit_displacement_rbf, jacobian
from loomesh.core.registration.homography import check_homography
from loomesh.core.registration.matching import (
    PhotoFeatures,
    ScanFeatures,
    displace_features,
    displacement_grid,
    masked_ncc,
    match_patches_ncc,
    patch_radii,
    project_to_scan,
)


class LocalAlignment(NamedTuple):
    dx: np.ndarray
    dy: np.ndarray
    metrics: dict
    projected: PhotoFeatures
    corrected: PhotoFeatures


def _metrics(scan, projected, corrected, dx, dy):
    ply_sub, inner_clean, _, _ = scan
    w_s_h, w_e_h, w_m37_h, w_m55_h = projected
    w_s_f, w_e_f, w_m37_f, w_m55_f = corrected
    jac = jacobian(dx, dy)
    mag = np.hypot(dx, dy)
    emb_u = ((ply_sub > 0.12) | (w_s_h > 0.12) | (w_s_f > 0.12)) & inner_clean
    return {
        "homog_inner_solid": masked_ncc(ply_sub, w_s_h, inner_clean),
        "rbf_inner_solid": masked_ncc(ply_sub, w_s_f, inner_clean),
        "homog_inner_mix55": masked_ncc(ply_sub, w_m55_h, inner_clean),
        "rbf_inner_mix55": masked_ncc(ply_sub, w_m55_f, inner_clean),
        "homog_inner_mix37": masked_ncc(ply_sub, w_m37_h, inner_clean),
        "rbf_inner_mix37": masked_ncc(ply_sub, w_m37_f, inner_clean),
        "homog_inner_edge": masked_ncc(ply_sub, w_e_h, inner_clean),
        "rbf_inner_edge": masked_ncc(ply_sub, w_e_f, inner_clean),
        "homog_emb_mix37": masked_ncc(ply_sub, w_m37_h, emb_u),
        "rbf_emb_mix37": masked_ncc(ply_sub, w_m37_f, emb_u),
        "homog_emb_edge": masked_ncc(ply_sub, w_e_h, emb_u),
        "rbf_emb_edge": masked_ncc(ply_sub, w_e_f, emb_u),
        "flow_mag_mean_emb": float(mag[emb_u].mean()),
        "flow_mag_p95_emb": float(np.percentile(mag[emb_u], 95)),
        "flow_mag_max": float(mag.max()),
        "flow_jac_min": float(jac.min()),
        "flow_jac_max": float(jac.max()),
    }


def refine_local_alignment(
    scan: ScanFeatures,
    photo: PhotoFeatures,
    H: np.ndarray,
    gap: float,
    smoothing: float,
    limit_px: float,
    spacing: float = 0.15,
) -> LocalAlignment:
    """Validate support, measure local shifts and select either a bounded field or zero displacement."""
    ply_sub, inner_clean, height_hp, normal_hf = scan
    projected = PhotoFeatures(*(project_to_scan(arr, H, normal_hf.shape) for arr in photo))
    w_s_h, w_e_h, w_m37_h, w_m55_h = projected
    relief = np.where(inner_clean, height_hp, 0).clip(0)
    score = max(
        masked_ncc(ply_sub, w_m55_h, inner_clean),
        masked_ncc(ply_sub, w_e_h, inner_clean),
        masked_ncc(relief, w_s_h, inner_clean),
    )

    quality = check_homography(H, normal_hf.shape, photo.solid.shape, score, gap)
    points, shifts = match_patches_ncc(ply_sub, w_m37_h, inner_clean, spacing)
    dx, dy, decision = fit_displacement_rbf(
        points,
        shifts,
        normal_hf.shape,
        smoothing,
        limit_px,
        trusted=bool(quality),
        spacing=spacing,
        footprint=2 * sum(patch_radii(spacing)),
    )
    corrected = projected
    if decision["mode"] == "homog_plus_rbf":
        x, y = displacement_grid(dx, dy)
        candidate = PhotoFeatures(*(displace_features(arr, x, y) for arr in projected))
        support = project_to_scan(np.ones(photo.solid.shape, "f4"), H, normal_hf.shape)
        common = inner_clean & (support == 1) & (displace_features(support, x, y) == 1)
        if masked_ncc(ply_sub, candidate.edge_mix, common) > masked_ncc(ply_sub, w_m37_h, common):
            corrected = candidate
        else:
            dx.fill(0)
            dy.fill(0)
            decision.update(mode="homog", reason="no_common_support_improvement")
    metrics = _metrics(scan, projected, corrected, dx, dy)
    metrics.update(quality)
    metrics.update(decision)
    return LocalAlignment(dx, dy, metrics, projected, corrected)
