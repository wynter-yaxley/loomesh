"""Public synthetic truths. No camera calibration or real-device accuracy is assumed."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from loomesh.core.registration.mapping import (
    bilinear_sample_f32,
    bilinear_sample_rgb_u8,
    map_scan_grid_to_image,
)


@settings(max_examples=48, deadline=None, derandomize=True)
@given(
    st.integers(1, 32),
    st.integers(1, 32),
    st.floats(-1, 2, allow_nan=False),
    st.floats(-1, 2, allow_nan=False),
)
def test_sampling_properties(w, h, x, y):
    from scipy.ndimage import map_coordinates

    rows, cols = np.indices((h, w))
    ramp = ((17 * rows + 23 * cols) % 251).astype(np.float32)
    rgb = np.stack((ramp, 255 - ramp, ramp // 3), axis=2).astype(np.uint8)
    xs, ys = np.array([x * w]), np.array([y * h])
    expected = map_coordinates(ramp, [ys, xs], order=1, mode="nearest")
    np.testing.assert_allclose(bilinear_sample_f32(ramp, xs, ys), expected, atol=5e-5, rtol=0)
    colors = np.stack(
        [
            map_coordinates(c.astype("f8"), [ys, xs], order=1, mode="nearest")
            for c in rgb.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    got = bilinear_sample_rgb_u8(rgb, xs, ys)
    assert got.dtype == np.uint8
    np.testing.assert_allclose(got, colors, atol=0.5001, rtol=0)


def test_affine_registration_and_color():
    """Landmarks independent of the correspondences used to estimate the transform."""
    import cv2

    def truth(u, v):
        return 2 * u - v + 40, u + 2 * v + 10

    u, v = np.array([0, 10, 0], dtype="f4"), np.array([0, 0, 10], dtype="f4")
    transform = cv2.getAffineTransform(np.column_stack((u, v)), np.column_stack(truth(u, v)))
    h = np.vstack((transform, [0, 0, 1]))
    row, col = np.indices((20, 20), dtype="f4")
    a = np.array([1.5, 5.25, 12.0, 15.5])
    b = np.array([3.5, 11.5, 10.5, 8.0])
    x, y = map_scan_grid_to_image(a, b, row / 4, -col / 8, h)
    expected_x, expected_y = truth(a + b / 4, b - a / 8)
    np.testing.assert_allclose([x, y], [expected_x, expected_y], atol=1e-5, rtol=0)
    r, c = np.indices((100, 100))
    image = np.stack((c, r, 200 - c - r), axis=2).astype("u1")
    expected = np.stack((expected_x, expected_y, 200 - expected_x - expected_y), axis=1)
    np.testing.assert_array_equal(bilinear_sample_rgb_u8(image, x, y), np.rint(expected))


def test_synthetic_relief():
    """Hold out a cloth patch and a Gaussian stitch before any block averaging."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    from loomesh.core.surface.cloth import CELL_MM, TPS_LAM1, build_tps_operators, downsample_weighted

    step = round(CELL_MM / 0.15)
    y, x = (np.indices((320, 384)) - np.array([159.5, 191.5])[:, None, None]) * 0.15
    base = np.sin(2 * np.pi * x / 48) + 0.2 * np.cos(2 * np.pi * y / 52)
    radius = (x - 3) ** 2 + (y + 1) ** 2
    stitches = 0.5 * np.exp(-radius / (2 * 0.8**2))
    z = base + stitches
    anchors = (radius > 3.5**2) & ((x + 8) ** 2 + (y - 6) ** 2 > 3.6**2)
    sampled, weights = downsample_weighted(z, anchors, step)
    g, b = build_tps_operators(*sampled.shape)
    fitted = spsolve(
        sparse.diags(weights.ravel()) + b + TPS_LAM1 * g, (sampled * weights).ravel()
    ).reshape(sampled.shape)
    # Compare at the actual cell centers using analytic truth, including a buffer.
    yc, xc = (np.indices(sampled.shape) - np.array([19.5, 23.5])[:, None, None]) * step * 0.15
    held_out = (xc + 8) ** 2 + (yc - 6) ** 2 < 2**2
    assert held_out.any() and not np.any(weights[held_out])
    truth = np.sin(2 * np.pi * xc / 48) + 0.2 * np.cos(2 * np.pi * yc / 52)
    error = np.sqrt(np.mean((fitted[held_out] - truth[held_out]) ** 2))
    assert error <= 0.05
    from scipy.interpolate import RectBivariateSpline

    surface = RectBivariateSpline(yc[:, 0], xc[0], fitted)(y[:, 0], x[0])
    peak = (z - surface)[radius < 1].max()
    assert abs(peak - 0.5) / 0.5 <= 0.1
    print(f"Held-out RMSE {error:.5f} mm, peak {peak:.5f} mm")
