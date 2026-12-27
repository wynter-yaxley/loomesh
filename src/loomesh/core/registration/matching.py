"""Features and normalized cross-correlation in the scan grid."""

from typing import NamedTuple

import cv2
import numpy as np


class ScanFeatures(NamedTuple):
    normalized: np.ndarray
    interior: np.ndarray
    height: np.ndarray
    normals: np.ndarray


class PhotoFeatures(NamedTuple):
    solid: np.ndarray
    edge: np.ndarray
    edge_mix: np.ndarray
    balanced_mix: np.ndarray


def scan_interior(inner_mask: np.ndarray, photo: np.ndarray, spacing: float = 0.15) -> np.ndarray:
    diameter = 2 * round(1.5 / spacing) + 1
    inner_clean = cv2.erode(
        inner_mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)),
    ).astype(bool)
    if not inner_clean.any() or not (photo > 0.1).any():
        raise ValueError("no registration support")

    return inner_clean


def normalize_scan(normal_hf: np.ndarray, inner_clean: np.ndarray) -> np.ndarray:
    vals_in = normal_hf[inner_clean]
    p50 = float(np.percentile(vals_in, 50))
    p995 = float(np.percentile(vals_in, 99.5))
    ply_raw = np.where(inner_clean, normal_hf, 0.0).astype(np.float32)
    ply_sub = np.clip((ply_raw - p50) / max(p995 - p50, 1e-6), 0.0, 1.0).astype(np.float32)
    ply_sub[~inner_clean] = 0.0

    return ply_sub


def extract_photo_features(response: np.ndarray, sigma: float) -> PhotoFeatures:
    """Keep the historical smoothing scales distinct for global and local alignment."""
    sm = cv2.GaussianBlur(response, (0, 0), sigma)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=5)
    g = np.hypot(gx, gy)
    nz = g[g > 1e-4]
    denom = float(np.percentile(nz, 99.5)) if nz.size > 0 else 1.0
    edge = np.clip(g / max(denom, 1e-6), 0.0, 1.0).astype(np.float32)
    return PhotoFeatures(
        response,
        edge,
        (0.3 * response + 0.7 * edge).astype(np.float32),
        (0.5 * response + 0.5 * edge).astype(np.float32),
    )


def masked_ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    va -= va.mean()
    vb -= vb.mean()
    d = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / d) if d > 1e-12 else 0.0


def _subpixel_offset(line, center):
    if not 0 < center < len(line) - 1:
        return 0.0
    left, peak, right = map(float, line[center - 1 : center + 2])
    curvature = left - 2 * peak + right
    if abs(curvature) <= 1e-6:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def _match_window(tmpl, win, search_r):
    if float(win.std()) < 0.02 or float(tmpl.std()) < 0.02:
        return None
    res = np.nan_to_num(cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED), nan=-1.0)
    _, ncc_best, _, (lx, ly) = cv2.minMaxLoc(res)
    # Exclude the subpixel neighbourhood, not a second repeat of the motif.
    peaks = res == cv2.dilate(res, np.ones((3, 3), np.uint8))
    peaks[max(0, ly - 2) : ly + 3, max(0, lx - 2) : lx + 3] = False
    if np.any(peaks & (res >= ncc_best - 0.02)):
        return None
    dx = lx + _subpixel_offset(res[ly], lx) - search_r
    dy = ly + _subpixel_offset(res[:, lx], ly) - search_r
    if ncc_best < 0.35 or abs(dx) >= search_r - 1.5 or abs(dy) >= search_r - 1.5:
        return None
    return float(dx), float(dy)


def patch_radii(spacing: float) -> tuple[int, int]:
    return max(2, round(9.0 / spacing)), max(2, round(3.3 / spacing))


def match_patches_ncc(
    scan: np.ndarray, warped_photo: np.ndarray, interior: np.ndarray, spacing: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Find sparse correspondences with subpixel offsets in (column, row) order."""
    H_p, W_p = scan.shape
    patch_half, search_r = patch_radii(spacing)
    step = patch_half
    sigma = 0.15 / spacing

    p_match = cv2.GaussianBlur(scan, (0, 0), sigma)
    d_match = cv2.GaussianBlur(warped_photo, (0, 0), sigma)

    pts_raw, shifts_raw = [], []
    for cy in range(search_r + patch_half, H_p - search_r - patch_half, step):
        for cx in range(search_r + patch_half, W_p - search_r - patch_half, step):
            tmpl = p_match[cy - patch_half : cy + patch_half, cx - patch_half : cx + patch_half]
            mask_p = interior[cy - patch_half : cy + patch_half, cx - patch_half : cx + patch_half]
            if mask_p.mean() < 0.9 or float((tmpl > 0.14).mean()) < 0.05:
                continue
            win = d_match[
                cy - patch_half - search_r : cy + patch_half + search_r,
                cx - patch_half - search_r : cx + patch_half + search_r,
            ]

            shift = _match_window(tmpl, win, search_r)
            if shift is not None:
                pts_raw.append([float(cx), float(cy)])
                shifts_raw.append(shift)
    return np.asarray(pts_raw).reshape(-1, 2), np.asarray(shifts_raw).reshape(-1, 2)


def project_to_scan(
    src: np.ndarray, H: np.ndarray, shape: tuple[int, int], border: float | tuple[int, int, int] = 0.0
) -> np.ndarray:
    return cv2.warpPerspective(
        src,
        H,
        shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=border,
    )


def displace_features(
    src: np.ndarray, x: np.ndarray, y: np.ndarray, border: float | tuple[int, int, int] = 0.0
) -> np.ndarray:
    return cv2.remap(
        src,
        x,
        y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def displacement_grid(dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = dx.shape
    grid_x, grid_y = np.meshgrid(np.arange(cols, dtype=np.float32), np.arange(rows, dtype=np.float32))
    return grid_x + dx, grid_y + dy
