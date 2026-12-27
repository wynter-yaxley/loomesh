"""NumPy focus estimates for scan previews, independent of the renderer."""

import numpy as np


def chroma_selection(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Locate high-chroma vertices or corners, excluding neutral fabric."""
    chroma = np.ptp(rgb, axis=1)
    threshold = max(0.06, float(np.percentile(chroma, 95)))
    return chroma >= threshold, threshold


def relief_points(
    feature: np.ndarray, inner: np.ndarray, bounds: dict[str, float], z_mm: float
) -> tuple[np.ndarray, float]:
    """Select the strongest relief responses when vertex colors are unavailable."""
    threshold = float(np.nanpercentile(feature[inner], 97))
    rows, cols = np.where(inner & (feature >= threshold))
    u = bounds["u_min"] + cols * bounds["mm_per_px"]
    v = bounds["v_max"] - rows * bounds["mm_per_px"]
    return np.column_stack((u, v, np.full_like(u, z_mm))), threshold


def smooth_2d_box(arr: np.ndarray, radius: int = 1) -> np.ndarray:
    """Pure-numpy box smoothing for 2D density histogram."""
    if radius <= 0:
        return arr
    padded = np.pad(arr, radius, mode="constant", constant_values=0.0)
    out = np.zeros_like(arr, dtype=np.float64)
    k = 2 * radius + 1
    for dy in range(k):
        for dx in range(k):
            out += padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return out / (k * k)


def refine_centroid(
    col_pts: np.ndarray, cx: float, cy: float, radius: float, z_fallback: float
) -> np.ndarray:
    """Refine the target within a circular patch, using robust depth."""
    near = np.hypot(col_pts[:, 0] - cx, col_pts[:, 1] - cy) <= radius
    if int(near.sum()) < 5:
        return np.array((cx, cy, z_fallback), dtype=np.float32)
    sub = col_pts[near]
    return np.array((np.mean(sub[:, 0]), np.mean(sub[:, 1]), np.median(sub[:, 2])), dtype=np.float32)


def detail_centers(col_pts: np.ndarray, span: float, z_med: float) -> tuple[np.ndarray, np.ndarray]:
    """Center a view on the densest motif and find a separate detail elsewhere."""
    cu_lo, cu_hi = float(col_pts[:, 0].min()), float(col_pts[:, 0].max())
    cv_lo, cv_hi = float(col_pts[:, 1].min()), float(col_pts[:, 1].max())
    bins = 24
    hist, xe, ye = np.histogram2d(
        col_pts[:, 0],
        col_pts[:, 1],
        bins=bins,
        range=[[cu_lo, cu_hi + 1e-3], [cv_lo, cv_hi + 1e-3]],
    )
    hist_s = smooth_2d_box(hist, radius=2)
    bi, bj = np.unravel_index(int(np.argmax(hist_s)), hist_s.shape)
    fx_raw = 0.5 * (xe[bi] + xe[bi + 1])
    fy_raw = 0.5 * (ye[bj] + ye[bj + 1])
    refine_r = max(0.11 * span, 14.0)
    flower_pt = refine_centroid(col_pts, fx_raw, fy_raw, refine_r, z_med)

    # Secondary target: well-separated cluster favoring upper stem+bud or right leaf
    min_sep = max(0.20 * span, 30.0)
    centers = np.stack(
        [
            0.5 * (xe[:-1] + xe[1:])[:, None].repeat(bins, axis=1),
            0.5 * (ye[:-1] + ye[1:])[None, :].repeat(bins, axis=0),
        ],
        axis=-1,
    )
    dists = np.hypot(centers[:, :, 0] - float(flower_pt[0]), centers[:, :, 1] - float(flower_pt[1]))
    nz = hist[hist > 0]
    cand_mask = (hist >= max(2.0, float(np.percentile(nz, 40)))) & (dists >= min_sep)
    if np.any(cand_mask):
        ny = (centers[:, :, 1] - cv_lo) / max(cv_hi - cv_lo, 1.0)
        nx = (centers[:, :, 0] - cu_lo) / max(cu_hi - cu_lo, 1.0)
        score = np.where(cand_mask, hist_s * (0.5 + 0.7 * ny + 0.3 * nx), -1.0)
        si, sj = np.unravel_index(int(np.argmax(score)), score.shape)
        sx_raw = float(centers[si, sj, 0])
        sy_raw = float(centers[si, sj, 1])
        sec_pt = refine_centroid(col_pts, sx_raw, sy_raw, max(0.08 * span, 10.0), z_med)
    else:
        sec_pt = col_pts[int(np.argmax(col_pts[:, 1]))]
    return flower_pt, sec_pt
