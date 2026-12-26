"""Cross-modal homography checks and bounded residual fitting in scan pixel units."""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from .warp import bilinear_sample_f32


def check_homography(
    H: np.ndarray, shape: tuple[int, int], photo: tuple[int, int], score: float, gap: float
) -> dict:
    """Reject a projective pole anywhere in the scan rectangle, including between samples."""
    h, w = shape
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.cond(H) > 1e10:
        raise ValueError("singular homography")
    corners = H[2] @ np.array([[0, w - 1, 0, w - 1], [0, 0, h - 1, h - 1], [1] * 4])
    if np.min(corners) * np.max(corners) <= 0:
        raise ValueError("homography crosses infinity")
    y, x = np.mgrid[0 : h - 1 : 41j, 0 : w - 1 : 41j]
    p = H @ np.array([x.ravel(), y.ravel(), np.ones(x.size)])
    u, v = p[:2] / p[2]
    fraction = float(np.mean((u >= 0) & (u <= photo[1] - 1) & (v >= 0) & (v <= photo[0] - 1)))
    if fraction < 0.5 or not np.isfinite(score) or score < 0.15:
        raise ValueError("insufficient homography overlap or correlation")
    if not np.isfinite(gap) or gap < 0.01:
        raise ValueError("ambiguous homography")
    return {
        "overlap": fraction,
        "correlation": float(score),
        "gap": float(gap),
        "handedness": int(np.sign(np.linalg.det(H) * corners[0])),
    }


def _moments(image):
    m = cv2.moments(image)
    if m["m00"] <= 0:
        raise ValueError("empty registration feature")
    center = np.array([m["m10"], m["m01"]]) / m["m00"]
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    vals, vecs = np.linalg.eigh(cov)
    if vals.min() < 1:
        raise ValueError("degenerate registration feature")
    return center, vecs * np.sqrt(vals)


def _correlation(scan, photo, H):
    warped = cv2.warpPerspective(
        photo, H, scan.shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    )
    return float(cv2.matchTemplate(warped, scan, cv2.TM_CCOEFF_NORMED)[0, 0])


def _hypotheses(scan, photo):
    """Whiten the two motif distributions. The remaining affine freedom is orthogonal."""
    a, A = _moments(scan)
    b, B = _moments(photo)
    candidates = []
    for sign in (-1, 1):
        for angle in range(0, 360, 10):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            linear = B @ np.array([[c, -sign * s], [s, sign * c]]) @ np.linalg.inv(A)
            H = np.eye(3)
            H[:2, :2] = linear
            H[:2, 2] = b - linear @ a
            candidates.append((_correlation(scan, photo, H), sign, angle, H))
    candidates.sort(key=lambda item: -item[0])
    return candidates


def register_motifs(relief: np.ndarray, optical: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compact scans with positive relief, where fixed-size crop and NCC windows do not fit."""

    def feature(image):
        if not np.isfinite(image).all() or np.ptp(image) < 1e-6:
            raise ValueError("uninformative registration feature")
        scaled = np.maximum(image, 0) / max(float(np.percentile(image, 99.8)), 1e-6)
        return cv2.GaussianBlur(np.clip((scaled - 0.12) / 0.8, 0, 1).astype("f4"), (0, 0), 1.4)

    scan, photo = feature(relief), feature(optical)
    candidates = _hypotheses(scan, photo)
    score, sign, angle, initial = candidates[0]
    other = next(c[0] for c in candidates if c[1] != sign or 20 < abs(c[2] - angle) < 340)
    gap = score - other
    if score < 0.45:
        raise ValueError("insufficient motif correlation")
    H = initial
    # OpenCV's ECC warp maps template pixels to the input, including global reflections.
    for motion in (cv2.MOTION_AFFINE, cv2.MOTION_HOMOGRAPHY):
        n = 2 if motion == cv2.MOTION_AFFINE else 3
        try:
            _, matrix = cv2.findTransformECC(
                scan,
                photo,
                H[:n].astype("f4"),
                motion,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1e-7),
                np.ones(photo.shape, np.uint8),
                5,
            )
        except cv2.error:
            continue
        refined = H.copy()
        refined[:n] = matrix
        improved = _correlation(scan, photo, refined)
        if improved > score:
            H, score = refined, improved
    quality = check_homography(H, scan.shape, photo.shape, score, gap)
    return H, initial, quality


def resize_transform(source: tuple[int, int], target: tuple[int, int]) -> np.ndarray:
    """Pixel-center transform for the actual (rounded) OpenCV resize dimensions."""
    sy, sx = np.divide(target, source)
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def refine_affine(scan: np.ndarray, photo: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Offer a lower-variance edge fit when it improves whole-image agreement."""
    try:
        _, affine = cv2.findTransformECC(
            scan,
            photo,
            H[:2].astype("f4"),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-7),
            np.ones(photo.shape, np.uint8),
            5,
        )
    except cv2.error:
        return H
    candidate = np.vstack([affine, [0.0, 0.0, 1.0]])
    if _correlation(scan, photo, candidate) > _correlation(scan, photo, H):
        return candidate
    return H


def _spread(points, shape):
    hull = cv2.convexHull(points.astype("f4"))
    return cv2.contourArea(hull) / float(shape[0] * shape[1])


def _interpolate(points, values, shape, smoothing, limit):
    """Evaluate on quarter-scale pixel centers and taper far from measured support."""
    h, w = shape
    qh, qw = max(2, round(h / 4)), max(2, round(w / 4))
    y, x = np.indices((qh, qw))
    xy = np.column_stack(((x.ravel() + 0.5) * w / qw - 0.5, (y.ravel() + 0.5) * h / qh - 0.5))
    fit = RBFInterpolator(points, values, kernel="thin_plate_spline", degree=1, smoothing=smoothing)
    grid = fit(xy).reshape(qh, qw, 2).astype("f4")
    mask = np.ones((qh, qw), np.uint8)
    for px, py in points:
        cv2.circle(mask, (int(px * qw / w), int(py * qh / h)), 1, 0, -1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * 4
    grid *= np.exp(-0.5 * (np.maximum(distance - 100, 0) / 240) ** 2)[..., None]
    flow = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    flow *= np.minimum(1, limit / np.maximum(np.linalg.norm(flow, axis=2), 1e-6))[..., None]
    return flow[:, :, 0], flow[:, :, 1]


def jacobian(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    uy, ux = np.gradient(dx)
    vy, vx = np.gradient(dy)
    return (1.0 + ux) * (1.0 + vy) - uy * vx


def _inliers(p, v):
    keep = []
    for point, shift in zip(p, v, strict=True):
        nearest = np.argsort(np.linalg.norm(p - point, axis=1))[1:7]
        keep.append(np.linalg.norm(shift - np.median(v[nearest], axis=0)) <= 8)
    return np.asarray(keep, dtype=bool)


def _invalid(p, v, shape, limit):
    if p.shape != v.shape or not np.isfinite([p, v]).all():
        return "invalid_matches"
    if len(p) < 10 or len(np.unique(p, axis=0)) != len(p):
        return "insufficient_distinct_matches"
    if (p < 0).any() or (p >= shape[::-1]).any() or (np.linalg.norm(v, axis=1) > limit).all():
        return "out_of_bounds"
    return None


def fit_residual(
    points: np.ndarray,
    shifts: np.ndarray,
    shape: tuple[int, int],
    smoothing: float,
    limit: float,
    *,
    trusted: bool,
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
    hold = np.arange(len(p)) % 5 == 2
    train, target = p[~hold], v[~hold]
    keep = _inliers(train, target) & (np.linalg.norm(target, axis=1) <= limit)
    train, target = train[keep], target[keep]
    report.update(n_patches_kept=len(train), n_validation=int(hold.sum()))
    if len(train) < 6 or np.linalg.matrix_rank(train - train.mean(axis=0)) < 2:
        return fallback("rank_or_support")
    area = _spread(train, shape)
    report["control_coverage"] = area
    if area < 0.02:
        return fallback("local_support")
    dx, dy = _interpolate(train, target, shape, smoothing, limit)
    minimum = float(jacobian(dx, dy).min())
    if not np.isfinite(minimum) or minimum <= 0:
        return fallback("foldover")
    predicted = np.column_stack([bilinear_sample_f32(a, *p[hold].T) for a in (dx, dy)])
    before = float(np.median(np.linalg.norm(v[hold], axis=1)))
    after = float(np.median(np.linalg.norm(predicted - v[hold], axis=1)))
    report.update(validation_before_px=before, validation_after_px=after, candidate_jac_min=minimum)
    if before - after <= max(0.05, 0.05 * before):
        return fallback("no_heldout_improvement")
    report.update(mode="homog_plus_rbf", reason="heldout_improvement")
    return dx, dy, report
