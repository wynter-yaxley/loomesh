"""Bounded local displacement fitting in scan pixel units."""

import cv2
import numpy as np


def _spread(points, shape):
    hull = cv2.convexHull(points.astype("f4"))
    return cv2.contourArea(hull) / float(shape[0] * shape[1])


def _fit(points, values, smoothing, spacing):
    from scipy.interpolate import RBFInterpolator

    return RBFInterpolator(
        points, values, kernel="thin_plate_spline", degree=1, smoothing=smoothing * (0.15 / spacing) ** 2
    )


def _interpolate(points, values, shape, smoothing, limit, spacing):
    """Evaluate on quarter-scale pixel centers and taper far from measured support."""
    h, w = shape
    qh, qw = max(2, round(h / 4)), max(2, round(w / 4))
    y, x = np.indices((qh, qw))
    xy = np.column_stack(((x.ravel() + 0.5) * w / qw - 0.5, (y.ravel() + 0.5) * h / qh - 0.5))
    fit = _fit(points, values, smoothing, spacing)
    grid = fit(xy).reshape(qh, qw, 2).astype("f4")
    mask = np.ones((qh, qw), np.uint8)
    for px, py in points:
        cv2.circle(mask, (int(px * qw / w), int(py * qh / h)), 1, 0, -1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * (4 * spacing)
    grid *= np.exp(-0.5 * (np.maximum(distance - 15, 0) / 36) ** 2)[..., None]
    flow = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    flow *= np.minimum(1, limit / np.maximum(np.linalg.norm(flow, axis=2), 1e-6))[..., None]
    return flow[:, :, 0], flow[:, :, 1]


def jacobian(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    uy, ux = np.gradient(dx)
    vy, vx = np.gradient(dy)
    return (1.0 + ux) * (1.0 + vy) - uy * vx


def _inliers(p, v, spacing):
    keep = []
    for point, shift in zip(p, v, strict=True):
        nearest = np.argsort(np.linalg.norm(p - point, axis=1))[1:7]
        keep.append(np.linalg.norm(shift - np.median(v[nearest], axis=0)) <= 1.2 / spacing)
    return np.asarray(keep, dtype=bool)


def _invalid(p, v, shape, limit):
    if p.shape != v.shape or not np.isfinite([p, v]).all():
        return "invalid_matches"
    if len(p) < 10 or len(np.unique(p, axis=0)) != len(p):
        return "insufficient_distinct_matches"
    if (p < 0).any() or (p >= shape[::-1]).any() or (np.linalg.norm(v, axis=1) > limit).all():
        return "out_of_bounds"
    return None


def _split(p, footprint):
    if not footprint:  # Point correspondences without image windows.
        hold = np.arange(len(p)) % 5 == 2
        return ~hold, hold
    # A strip along the longer axis, with a full search-window guard band.
    axis = np.argmax(np.ptp(p, axis=0))
    coord = p[:, axis]
    positions = np.unique(coord)
    distance = np.abs(coord - positions[len(positions) // 2])
    return distance >= footprint, distance == 0


def _controls(p, v, spacing, limit):
    if len(p) < 6:
        return p, v
    keep = _inliers(p, v, spacing) & (np.linalg.norm(v, axis=1) <= limit)
    return p[keep], v[keep]


def _supported(train):
    return len(train) >= 6 and np.linalg.matrix_rank(train - train.mean(axis=0)) == 2


def fit_displacement_rbf(
    points: np.ndarray,
    shifts: np.ndarray,
    shape: tuple[int, int],
    smoothing: float,
    limit: float,
    *,
    trusted: bool,
    spacing: float = 0.15,
    footprint: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Only accept smooth residuals which improve independent development matches."""
    if not trusted:
        raise ValueError("no reliable homography")
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    v = np.asarray(shifts, dtype=float).reshape(-1, 2)
    report = {"n_patches_raw": len(p), "n_patches_kept": 0, "mode": "homog"}

    def fallback(reason):
        report["reason"] = reason
        return np.zeros(shape, "f4"), np.zeros(shape, "f4"), report

    reason = _invalid(p, v, shape, limit)
    if reason:
        return fallback(reason)
    # Split before neighborhood filtering so held-out displacements cannot influence the fit.
    fit, hold = _split(p, footprint)
    train, target = _controls(p[fit], v[fit], spacing, limit)
    report.update(n_patches_kept=len(train), n_validation=int(hold.sum()))
    if not _supported(train):
        return fallback("rank_or_support")
    area = _spread(train, shape)
    report["control_coverage"] = area
    if area < 0.02:
        return fallback("local_support")
    predicted = _fit(train, target, smoothing, spacing)(p[hold])
    predicted *= np.minimum(1, limit / np.maximum(np.linalg.norm(predicted, axis=1), 1e-6))[:, None]
    before = float(np.median(np.linalg.norm(v[hold], axis=1)))
    after = float(np.median(np.linalg.norm(predicted - v[hold], axis=1)))
    report.update(validation_before_px=before, validation_after_px=after)
    if before - after <= max(0.0075 / spacing, 0.05 * before):
        return fallback("no_heldout_improvement")
    if footprint:
        train, target = _controls(p, v, spacing, limit)
        if not _supported(train):
            return fallback("rank_or_support")
        report.update(n_patches_kept=len(train), control_coverage=_spread(train, shape))
    dx, dy = _interpolate(train, target, shape, smoothing, limit, spacing)
    minimum = float(jacobian(dx, dy).min())
    report["candidate_jac_min"] = minimum
    if not np.isfinite(minimum) or minimum <= 0:
        return fallback("foldover")
    report.update(mode="homog_plus_rbf", reason="heldout_improvement")
    return dx, dy, report
