import numpy as np
import pytest

from loomesh.core.geometry import project_grid
from loomesh.core.registration.mapping import sample_photo
from loomesh.core.scan import estimate_scan_frame, extract_relief_features, rasterize_scan


def test_flat_scan_fills_single_hole_without_creating_relief():
    y, x = np.indices((41, 61))
    points = np.zeros(x.shape, dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")])
    points["x"], points["y"], points["nz"] = x, y, 1
    vertices = points[(x != 30) | (y != 20)]
    frame = estimate_scan_frame(vertices, spacing_mm_per_px=1)
    grid = rasterize_scan(vertices, frame)
    assert frame.shape == points.shape and grid.measured_count == points.size - 1
    assert not grid.measured_mask[20, 30] and grid.measured_mask[20, 31]
    assert grid.valid_mask.all() and grid.filled_count == 1 and grid.valid_mask[20, 30]
    features = extract_relief_features(grid, spacing_mm_per_px=1, pre_sigma_mm=0.5)
    assert features.inner_mask[20, 30] and not features.inner_mask[0, 0]
    assert not features.response.any()


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_translated_scan_preserves_pixel_centers(dtype):
    y, x = np.indices((101, 768))
    vertices = np.zeros(x.size, dtype=[(k, dtype) for k in ("x", "y", "z", "nx", "ny", "nz")])
    vertices["nz"] = 1
    image = np.full((110, x.shape[1] + 9, 3), 200, "u1")
    H = np.array([[1.0, 0, 3], [0, 1.0, 3], [0, 0, 1.0]])
    for offset in (0, 0.2, 0.013, 55.123456):
        vertices["x"], vertices["y"] = x.ravel() * 0.15 + offset, y.ravel() * 0.15 + offset
        f = estimate_scan_frame(vertices, 0.15)
        assert f.shape == x.shape
        col, row = project_grid(vertices, {**vars(f), "mm_per_px": 0.15})
        np.testing.assert_allclose([col, row], [x.ravel(), 100 - y.ravel()], atol=6e-5, rtol=0)
        flow = np.zeros(f.shape, "f4")
        rgb, valid = sample_photo(image, col, row, flow, flow, H)
        assert valid.all() and np.all(rgb == 200)
        assert rasterize_scan(vertices, f).measured_count == x.size


def test_accumulate_dense_and_scattered_chunks():
    from loomesh.core.raster import ScanAccumulator

    grid = ScanAccumulator((11, 19), height=True)
    for ids in (np.array([10, 11, 11, 13]), np.array([1, 11, 208, 208])):
        grid.add(ids % 19, ids // 19, ids, ids, ids, ids)
    expected = np.bincount([10, 11, 11, 13, 1, 11, 208, 208])
    np.testing.assert_array_equal(grid.count.ravel(), expected)
    for plane in grid.sums:
        np.testing.assert_array_equal(plane.ravel(), expected * np.arange(209))


def test_float32_grid_keeps_real_overhang():
    y, x = np.indices((15, 768))
    vertices = np.zeros(x.size, dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")])
    vertices["x"], vertices["y"], vertices["nz"] = x.ravel() * 0.15, y.ravel() * 0.15, 1
    vertices["x"][x.ravel() == 767] += 0.001
    frame = estimate_scan_frame(vertices, 0.15)
    assert frame.shape == (15, 769)
    col, _ = project_grid(vertices, {**vars(frame), "mm_per_px": 0.15})
    assert col.max() > 767.006
