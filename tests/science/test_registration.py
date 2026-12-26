"""Analytic multi-modal motif v1. Pixel units. Noise-free, independent validation seed 2381."""

import numpy as np
import pytest

from loomesh.registration import check_homography, fit_residual, jacobian, register_motifs
from loomesh.warp import bilinear_sample_f32


def _motif(x, y, *, camera):
    # Different optical edge response and intensity, independent of the scan raster.
    image = np.zeros_like(x, dtype=float)
    for i, (a, b, s) in enumerate(
        [
            (48, 52, 6),
            (175, 43, 8),
            (112, 66, 5),
            (62, 123, 9),
            (201, 125, 6),
            (148, 160, 7),
            (97, 151, 4),
            (188, 87, 4),
        ]
    ):
        radius = ((x - a) ** 2 + (y - b) ** 2) / (2 * s**2)
        image += (0.97 - 0.025 * (i % 3)) * np.exp(-(radius**1.2)) if camera else 0.45 * np.exp(-radius)
    return image.astype("f4")


def _project(H, pts):
    q = np.column_stack((pts, np.ones(len(pts)))) @ H.T
    return q[:, :2] / q[:, 2:]


@pytest.mark.parametrize("angle,sign,perspective", [(28, 1, 0), (-113, -1, 0), (157, 1, 0.00016)])
def test_heldout_registration(angle, sign, perspective):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    A = np.array([[c, -s], [s, c]]) @ np.array([[1.15 * sign, 0.09], [0, 1.08]])
    truth = np.eye(3)
    truth[:2, :2] = A
    truth[:2, 2] = 200 - A @ [120, 100]
    truth[2, :2] = [perspective, -perspective / 2]
    y, x = np.mgrid[:200, :240]
    scan = _motif(x, y, camera=False)
    u, v = _project(np.linalg.inv(truth), np.indices((400, 400))[::-1].reshape(2, -1).T).T
    photo = _motif(u, v, camera=True).reshape(400, 400)
    H, _, metrics = register_motifs(scan, photo)
    pts = np.random.default_rng(2381).uniform([30, 35], [210, 170], (256, 2))
    image = _project(H, pts)
    valid = np.isfinite(image).all(axis=1) & (image >= 0).all(axis=1) & (image <= 399).all(axis=1)
    err = np.linalg.norm(_project(np.linalg.inv(H), _project(truth, pts)) - pts, axis=1)
    stats = np.percentile(err, [50, 95, 100])
    print("registration median/p95/max (scan px)", stats, "valid", valid.mean(), metrics)
    assert valid.mean() >= 0.99 and metrics["handedness"] == sign
    assert np.isfinite(stats).all() and stats[1] <= 1


def _grid():
    return np.mgrid[10:191:20, 10:191:20].reshape(2, -1).T.astype(float)


def _fit(points, v, *, trusted=True):
    return fit_residual(points, v, (201, 201), 400, 20, trusted=trusted)


def test_reject_degenerate_rbf():
    p = _grid()
    for points in (p[:0], p[:1], p[:2], p[:10], p / 10, np.repeat(p[:1], 12, axis=0)):
        dx, dy, info = _fit(points, np.ones_like(points))
        assert info["mode"] == "homog" and info["reason"]
        assert not dx.any() and not dy.any()
        with pytest.raises(ValueError, match="reliable"):
            _fit(points, np.ones_like(points), trusted=False)
    for v in (p[:1], np.full_like(p, 300), np.full_like(p, np.nan)):
        assert _fit(p, v)[2]["mode"] == "homog"
    for H in (
        np.zeros((3, 3)),
        np.full((3, 3), np.inf),
        np.array([[1, 0, 0], [0, 1, 0], [0.01, 0, -1]]),
    ):
        with pytest.raises(ValueError):
            check_homography(H, (200, 200), (200, 200), 0.99, 0.3)


def test_deformation_must_improve():
    def deformation(q):
        return np.column_stack([2 * np.sin(q[:, 0] / 85), np.cos(q[:, 1] / 72)])

    p = _grid()
    dx, dy, info = _fit(p, np.zeros_like(p))
    assert info["reason"] == "no_heldout_improvement" and not dx.any() and not dy.any()
    v = deformation(p)
    v[::11] = [16, -10]
    dx, dy, info = _fit(p, v)
    assert info["mode"] == "homog_plus_rbf" and info["control_coverage"] > 0.5
    assert info["validation_after_px"] < info["validation_before_px"]
    assert jacobian(dx, dy).min() > 0 and np.hypot(dx, dy).max() <= 20
    q = np.random.default_rng(612).uniform(20, 180, (140, 2))
    pred = np.column_stack([bilinear_sample_f32(a, *q.T) for a in (dx, dy)])
    assert np.linalg.norm(pred - deformation(q)) < 0.1 * np.linalg.norm(deformation(q))
    for score, gap in ((0.6, 0.0001), (0.01, 0.3)):
        with pytest.raises(ValueError):
            check_homography(np.eye(3), (201, 201), (201, 201), score, gap)
    with pytest.raises(ValueError, match="overlap"):
        check_homography(np.eye(3), (201, 201), (10, 10), 0.9, 0.3)
    y, x = np.mgrid[-64:65, -64:65]
    symmetric = np.exp(-((np.abs(x) - 27) ** 2 + y**2) / 80)
    symmetric += 0.03 * np.exp(-((x - 35) ** 2 + (y - 4) ** 2) / 50)
    with pytest.raises(ValueError, match="ambiguous"):
        register_motifs(symmetric, symmetric)
    for bad in (np.zeros_like(x), -symmetric, (x == 0).astype(float)):
        with pytest.raises(ValueError):
            register_motifs(bad, symmetric)


def test_negative_local_jacobian_is_rejected():
    points = np.mgrid[5:29:2, 4:35:2].reshape(2, -1).T.astype(float)
    # Smooth linear shifts can predict withheld blocks exactly while reversing orientation.
    shifts = np.column_stack((-1.3 * (points[:, 0] - 16), np.zeros(len(points))))
    dx, dy, info = fit_residual(points, shifts, (40, 40), 0.1, 30, trusted=True)
    assert info["reason"] == "foldover"
    assert info["mode"] == "homog" and not dx.any() and not dy.any()
