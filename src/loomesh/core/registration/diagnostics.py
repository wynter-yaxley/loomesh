"""Farnebäck flow for diagnostic comparison only, never used for color mapping."""

import cv2
import numpy as np

from loomesh.core.registration.displacement import jacobian
from loomesh.core.registration.matching import (
    PhotoFeatures,
    ScanFeatures,
    displace_features,
    project_to_scan,
)
from loomesh.core.registration.refinement import _ncc_score


def _flow(ply_sub, warped_mix_homog):
    H_p, W_p = ply_sub.shape
    s_f = 0.5
    fw, fh = round(W_p * s_f), round(H_p * s_f)

    ply_fl = cv2.GaussianBlur(cv2.resize(ply_sub, (fw, fh), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    dng_fl = cv2.GaussianBlur(
        cv2.resize(warped_mix_homog, (fw, fh), interpolation=cv2.INTER_AREA), (0, 0), 1.5
    )

    p_u8 = np.clip(ply_fl * 255.0, 0, 255).astype(np.uint8)
    d_u8 = np.clip(dng_fl * 255.0, 0, 255).astype(np.uint8)

    flow_raw = cv2.calcOpticalFlowFarneback(
        p_u8,
        d_u8,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=41,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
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

    return flow_dx, flow_dy


def _signed_flow(ply_sub, warped_mix_homog, inner_clean):
    H_p, W_p = ply_sub.shape
    flow_dx, flow_dy = _flow(ply_sub, warped_mix_homog)
    grid_x, grid_y = np.meshgrid(np.arange(W_p, dtype=np.float32), np.arange(H_p, dtype=np.float32))

    def score(sign):
        warped = displace_features(warped_mix_homog, grid_x + sign * flow_dx, grid_y + sign * flow_dy)
        return _ncc_score(ply_sub, warped, inner_clean)

    sign = max((1, -1), key=score)
    return grid_x, grid_y, sign * flow_dx, sign * flow_dy


def compare_diagnostic_flow(
    scan: ScanFeatures, photo: PhotoFeatures, bgr: np.ndarray, H: np.ndarray
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Evaluate flow on projected features. Return scores and arrays for the diagnostic preview."""
    ply_sub, inner_clean, _, _ = scan

    def warp(src, border):
        return project_to_scan(src, H, ply_sub.shape, border)

    warped_srgb_homog = warp(bgr, (240, 240, 240))
    warped_feat_homog = warp(photo.solid, 0.0)
    warped_mix_homog = warp(photo.balanced_mix, 0.0)
    warped_edge_homog = warp(photo.edge, 0.0)
    grid_x, grid_y, flow_dx, flow_dy = _signed_flow(ply_sub, warped_mix_homog, inner_clean)
    mag = np.hypot(flow_dx, flow_dy)
    jac_det = jacobian(flow_dx, flow_dy)
    map_x = grid_x + flow_dx
    map_y = grid_y + flow_dy

    def warp_flow(src, border):
        return displace_features(src, map_x, map_y, border)

    warped_srgb_flow = warp_flow(warped_srgb_homog, (240, 240, 240))
    warped_feat_flow = warp_flow(warped_feat_homog, 0.0)
    warped_mix_flow = warp_flow(warped_mix_homog, 0.0)
    warped_edge_flow = warp_flow(warped_edge_homog, 0.0)

    emb_union = ((ply_sub > 0.12) | (warped_feat_homog > 0.12) | (warped_feat_flow > 0.12)) & inner_clean
    metrics = {
        "homog_inner_solid": _ncc_score(ply_sub, warped_feat_homog, inner_clean),
        "flow_inner_solid": _ncc_score(ply_sub, warped_feat_flow, inner_clean),
        "homog_inner_mix": _ncc_score(ply_sub, warped_mix_homog, inner_clean),
        "flow_inner_mix": _ncc_score(ply_sub, warped_mix_flow, inner_clean),
        "homog_inner_edge": _ncc_score(ply_sub, warped_edge_homog, inner_clean),
        "flow_inner_edge": _ncc_score(ply_sub, warped_edge_flow, inner_clean),
        "homog_emb_solid": _ncc_score(ply_sub, warped_feat_homog, emb_union),
        "flow_emb_solid": _ncc_score(ply_sub, warped_feat_flow, emb_union),
        "homog_emb_mix": _ncc_score(ply_sub, warped_mix_homog, emb_union),
        "flow_emb_mix": _ncc_score(ply_sub, warped_mix_flow, emb_union),
        "homog_emb_edge": _ncc_score(ply_sub, warped_edge_homog, emb_union),
        "flow_emb_edge": _ncc_score(ply_sub, warped_edge_flow, emb_union),
        "flow_mag_mean_emb": float(mag[emb_union].mean()),
        "flow_mag_p95_emb": float(np.percentile(mag[emb_union], 95)),
        "flow_mag_max": float(mag.max()),
        "flow_jac_min": float(jac_det.min()),
        "flow_jac_max": float(jac_det.max()),
    }

    return metrics, (warped_srgb_homog, warped_srgb_flow, warped_feat_flow)
