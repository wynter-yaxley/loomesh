"""Analytic multi-modal motif v1. Pixel units. Noise-free, independent validation seed 2381."""

import numpy as np
import pytest

from loomesh.core.registration.displacement import fit_displacement_rbf, jacobian
from loomesh.core.registration.homography import check_homography, estimate_compact_alignment
from loomesh.core.registration.mapping import bilinear_sample_f32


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
    H, _, metrics = estimate_compact_alignment(scan, photo)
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
    return fit_displacement_rbf(points, v, (201, 201), 400, 20, trusted=trusted)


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
        estimate_compact_alignment(symmetric, symmetric)
    for bad in (np.zeros_like(x), -symmetric, (x == 0).astype(float)):
        with pytest.raises(ValueError):
            estimate_compact_alignment(bad, symmetric)


def test_negative_local_jacobian_is_rejected():
    points = np.mgrid[5:29:2, 4:35:2].reshape(2, -1).T.astype(float)
    # Smooth linear shifts can predict withheld blocks exactly while reversing orientation.
    shifts = np.column_stack((-1.3 * (points[:, 0] - 16), np.zeros(len(points))))
    dx, dy, info = fit_displacement_rbf(points, shifts, (40, 40), 0.1, 30, trusted=True)
    assert info["reason"] == "foldover"
    assert info["mode"] == "homog" and not dx.any() and not dy.any()


def test_pyramid_centers_and_affine_refinement():
    from loomesh.core.registration.homography import refine_affine, resize_transform

    points = np.array([[0.0, 0.0], [16.0, 12.0], [38.0, 29.0]])
    resized = _project(resize_transform((30, 39), (11, 14)), points)
    np.testing.assert_allclose(resized + 0.5, (points + 0.5) * [14 / 39, 11 / 30], rtol=0, atol=1e-12)
    y, x = np.mgrid[:200, :240]
    scan = _motif(x, y, camera=False)
    photo = _motif(x - 4, y + 2, camera=True)
    biased = np.array([[1.0, 0, 4], [0, 1, -2], [0.00008, -0.000025, 1]])
    refined = refine_affine(scan, photo, biased)
    held = np.random.default_rng(1903).uniform([10, 10], [220, 180], (256, 2))
    err = np.linalg.norm(_project(refined, held) - held - [4, -2], axis=1)
    assert np.percentile(err, 95) < 1 and np.array_equal(refined[2], [0, 0, 1])
    np.testing.assert_array_equal(refine_affine(scan, scan, np.eye(3)), np.eye(3))


def test_multiscale_affine_landmarks(tmp_path):
    """Large-grid v1. Synthetic optical discs and physical relief use distinct radial responses."""
    import os
    import subprocess
    import sys

    import cv2

    from loomesh import ArtifactPaths

    ap = ArtifactPaths(tmp_path)
    ap.ensure_dirs()
    y, x = np.indices((600, 800), dtype="f4")
    y2, x2 = np.indices((880, 1160), dtype="f4")
    h, d = np.zeros_like(y), np.zeros_like(y2)
    for a, b, r in (
        (190, 190, 22),
        (510, 215, 37),
        (370, 150, 21),
        (252, 388, 29),
        (470, 410, 31),
        (565, 318, 23),
        (360, 350, 17),
    ):
        h += 0.5 * np.exp(-((((x - a) ** 2 + (y - b) ** 2) / r**2) ** 2))
        d += np.exp(-((((x2 - 60 - a * 1.3) ** 2 + (y2 - 50 - b * 1.3) ** 2) / (r * 1.3) ** 2) ** 3))
    np.savez(
        ap.ply_maps, normal_hf=np.hypot(*np.gradient(h)), inner_mask=np.ones_like(h, bool), height_hp=h
    )
    np.savez(ap.ply_frame, mm_per_px=0.15)
    np.save(ap.dng_feat, d)
    assert cv2.imwrite(str(ap.dng_srgb), np.repeat((d * 255).astype("u1")[..., None], 3, axis=2))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "loomesh.applications.stages.estimate_global_alignment",
            "--artifact-dir",
            str(tmp_path),
        ],
        env={**os.environ, "OPENCV_FOR_THREADS_NUM": "1"},
        check=True,
        timeout=240,
    )
    assert ap.align_check.is_file()
    with np.load(ap.alignment_result) as archive:
        H = archive["H_ply_to_dng"]
        assert str(archive["chosen_mode"]) == "homog"
        assert not archive["flow_dx"].any() and not archive["flow_dy"].any()
    pts = np.mgrid[110:690:20, 70:550:20].reshape(2, -1).T
    matched = _project(np.linalg.inv(H), 1.3 * pts + [60, 50])
    error = np.linalg.norm(matched - pts, axis=1)
    print("multiscale median/p95/max (scan px)", np.percentile(error, [50, 95, 100]))
    assert np.isfinite(error).all() and np.percentile(error, 95) <= 1
    assert np.linalg.det(H) > 0


def test_sparse_matches_recover_offset_and_reject_boundary_peaks():
    from loomesh.core.registration.matching import match_patches_ncc

    image = np.random.default_rng(164).random((405, 405), dtype=np.float32)
    support = np.ones_like(image, bool)
    shifted = np.roll(image, (-2, 4), axis=(0, 1))
    points, shifts = match_patches_ncc(image, shifted, support)
    assert points.shape == (25, 2)
    np.testing.assert_allclose(shifts - [4, -2], 0, atol=0.05)
    half = image[::2, ::2].copy()
    centers, offsets = match_patches_ncc(
        half, np.roll(half, (-1, 2), axis=(0, 1)), support[::2, ::2], 0.30
    )
    np.testing.assert_array_equal(centers * 2, points)
    np.testing.assert_allclose(offsets * 2, [[4, -2]] * len(points), atol=0.1)
    for photo, mask in ((np.roll(image, 22, axis=1), support), (image * 0, support), (image, ~support)):
        assert not match_patches_ncc(image, photo, mask)[0].size


def test_alignment_rejects_absent_or_constant_evidence():
    from loomesh.core.registration.matching import (
        ScanFeatures,
        extract_photo_features,
        masked_ncc,
        scan_interior,
    )
    from loomesh.core.registration.refinement import refine_homography_ecc
    from loomesh.core.registration.search import estimate_coarse_alignment

    flat = np.zeros((16, 16), np.float32)
    support = np.ones_like(flat, bool)
    assert masked_ncc(flat, flat, ~support) == 0
    with pytest.raises(ValueError, match="no registration support"):
        scan_interior(support, flat)
    scan = ScanFeatures(flat, support, flat, flat)
    photo = extract_photo_features(flat + 1, sigma=2.5)
    with pytest.raises(ValueError, match="no valid coarse"):
        estimate_coarse_alignment(scan, photo)
    with pytest.raises(ValueError, match="overlap or correlation"):
        refine_homography_ecc(scan, photo, flat, np.eye(3), {"coarse_scale": 1.0, "gap": 0.3})


def test_compact_alignment_dim_photo(tmp_path):
    import json

    import cv2

    from loomesh import ArtifactPaths
    from loomesh.core.contracts import PipelineConfig
    from loomesh.workflows.global_alignment import estimate_global_alignment
    from loomesh.workflows.local_alignment import refine_and_colorize
    from tools.synthetic import scan

    ply = tmp_path / "input.ply"
    scan(ply)
    paths = ArtifactPaths(tmp_path, ply_path=ply)
    paths.ensure_dirs()
    y, x = np.indices((200, 240))
    relief = _motif(x, y, camera=False)
    response = 0.23 * _motif(x, y, camera=True) + 0.01
    np.savez(paths.ply_maps, normal_hf=relief, height_hp=relief, inner_mask=np.ones_like(x, bool))
    np.savez(paths.ply_frame, origin=np.zeros(3), basis=np.eye(3), u_min=0, v_max=0, mm_per_px=0.15)
    np.save(paths.dng_feat, response)
    estimate_global_alignment(paths, coarse_only=False)
    with pytest.raises(ValueError, match="sRGB"):
        refine_and_colorize(paths, PipelineConfig(), from_coarse=False)
    assert not paths.colored_ply.exists()
    assert cv2.imwrite(str(paths.dng_srgb), (response * 255).astype("u1"))
    refine_and_colorize(paths, PipelineConfig(), from_coarse=False)
    with np.load(paths.alignment_result) as archive:
        metrics = json.loads(str(archive["metrics_json"]))
    assert metrics["flow_jac_min"] == metrics["flow_jac_max"] == 1
    assert metrics["valid_fraction"] > 0.97 and paths.closeup_check.is_file()


def test_repeated_motif_rejects_two_equal_translations():
    from loomesh.core.registration.matching import ScanFeatures, extract_photo_features, normalize_scan
    from loomesh.core.registration.search import estimate_coarse_alignment

    y, x = np.indices((500, 600), dtype="f4")
    v, u = np.indices((800, 1800), dtype="f4")
    relief, image = np.zeros_like(x), np.zeros_like(u)
    for a, b, r in (
        (120, 120, 22),
        (450, 140, 37),
        (295, 92, 21),
        (190, 329, 29),
        (390, 346, 31),
        (475, 260, 23),
        (278, 285, 17),
    ):
        relief += 0.5 * np.exp(-((((x - a) ** 2 + (y - b) ** 2) / r**2) ** 2))
        image += np.exp(-((((u - 510 - a * 1.3) ** 2 + (v - 75 - b * 1.3) ** 2) / (r * 1.3) ** 2) ** 3))
    # Both x' = 1.3 x + 510 and x' = 1.3 x - 270 reproduce the photograph.
    relief = np.tile(relief, (1, 2))
    normals = np.hypot(*np.gradient(relief))
    interior = np.ones_like(relief, bool)
    scan = ScanFeatures(normalize_scan(normals, interior), interior, relief, normals)
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_coarse_alignment(scan, extract_photo_features(image, 2.5))
