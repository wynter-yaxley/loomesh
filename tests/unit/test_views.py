import numpy as np

from loomesh.core.assets.views import (
    chroma_selection,
    detail_centers,
    refine_centroid,
    relief_points,
    smooth_2d_box,
)


def test_distinct_detail_centers_and_sparse_fallback():
    points = np.repeat([[0.0, 0.0, 1.0], [100.0, 60.0, 2.0]], [50, 50], axis=0)
    points[0, 2] = 100
    primary, secondary = detail_centers(points, 120, 0)
    np.testing.assert_allclose(primary, (0, 0, 1))
    np.testing.assert_allclose(secondary, (100, 60, 2))
    _, single = detail_centers(points[1:50], 120, 0)
    np.testing.assert_allclose(single, (0, 0, 1))
    np.testing.assert_allclose(refine_centroid(points, 20, 1, 5, 3), (20, 1, 3))


def test_preview_selects_color_and_ignores_outer_relief():
    mask, _ = chroma_selection(np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]))
    np.testing.assert_array_equal(mask, [False, True])
    feature = np.eye(3)
    feature[0, 0] = 10
    inner = np.zeros_like(feature, dtype=bool)
    inner[1, :] = True
    bounds = {"u_min": -1.0, "v_min": -1.0, "v_max": 1.0, "mm_per_px": 1.0}
    points, _ = relief_points(feature, inner, bounds, 0.5)
    np.testing.assert_array_equal(points, [[0.0, 0.0, 0.5]])
    np.testing.assert_array_equal(smooth_2d_box(feature, 0), feature)


def test_render_focus_descends_from_top_of_scan():
    # Top three rows are the only relief, enough samples for the actual fallback.
    feature = np.zeros((100, 20))
    feature[:3] = 1
    bounds = {"u_min": -5.0, "v_min": -26.25, "v_max": 23.25, "mm_per_px": 0.5}
    points, _ = relief_points(feature, np.ones_like(feature, dtype=bool), bounds, 0.75)
    assert len(points) == 60
    np.testing.assert_array_equal(points[[0, -1]], [[-5, 23.25, 0.75], [4.5, 22.25, 0.75]])
