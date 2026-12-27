import numpy as np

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
    assert grid.filled_count == 1 and grid.valid_mask[20, 30]
    features = extract_relief_features(grid, spacing_mm_per_px=1, pre_sigma_mm=0.5)
    assert features.inner_mask[20, 30] and not features.inner_mask[0, 0]
    assert not features.response.any()
