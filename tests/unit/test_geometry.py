import numpy as np
import pytest

from loomesh.core.geometry import flatten_normals, pca_frame, pixel_uv


def test_pca_round_trip():
    rng = np.random.default_rng(112)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    y, x = np.mgrid[-8:9, -24:25]
    p = np.column_stack((x.ravel(), y.ravel(), np.sin(x.ravel()) * 0.1))
    p = p @ rotation.T + [7, 25, 13]
    origin, basis, _ = pca_frame(p, np.broadcast_to(rotation[:, 2], p.shape))
    assert np.linalg.det(basis) > 0 and basis[2] @ rotation[:, 2] > 0
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12, rtol=0)
    np.testing.assert_allclose((p - origin) @ basis.T @ basis + origin, p, atol=1e-9, rtol=0)


@pytest.mark.parametrize("w,h", [(2052, 1867), (7, 8), (1, 1), (4096, 4095)])
def test_uv_pixel_centers(w, h):
    col, row = np.meshgrid([0, (w - 1) / 2, w - 1], [0, (h - 1) / 2, h - 1])
    uv = pixel_uv(col, row, w, h)
    np.testing.assert_allclose(uv[..., 0] * w - 0.5, col, atol=5e-4, rtol=0)
    np.testing.assert_allclose((1 - uv[..., 1]) * h - 0.5, row, atol=5e-4, rtol=0)
    for positions, size in ((uv[..., 0], w), (1 - uv[..., 1], h)):
        high = round(1.5 * size)
        texels = positions * high - 0.5
        np.testing.assert_allclose((texels + 0.5) / high, positions, atol=1e-7)


def test_normal_inverse_transpose():
    corrected = flatten_normals(np.array([-0.4, 0]), np.array([0.6, 0]), np.array([2.0, 0]), 0.2, -0.3)
    np.testing.assert_allclose(corrected, [[0, 0], [0, 0], [1, 0]], atol=1e-12)


def test_frame_rejects_too_few_points_and_repairs_reflections():
    from loomesh.core.geometry import compute_upright_rotation_2d

    with pytest.raises(ValueError):
        pca_frame(np.zeros((2, 3)), np.ones((2, 3)))
    rotation, _ = compute_upright_rotation_2d(np.diag([-2.0, 1.0, 1.0]), 0.0, 0.0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(2))
    assert np.linalg.det(rotation) == pytest.approx(1)
