"""Cross-modal homography checks and compact-scan estimation."""

import cv2
import numpy as np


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


def estimate_compact_alignment(
    relief: np.ndarray, optical: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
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
