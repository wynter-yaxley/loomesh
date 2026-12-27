import numpy as np
import pytest

from loomesh.core.registration.mapping import map_scan_grid_to_image, sample_photo, selected_flow


def test_flow_homography_order():
    y, x = np.mgrid[:24, :32].astype("f4")
    rgb = np.stack([4 * x, 4 * y, x + y], axis=-1).astype("u1")
    dx, dy = y * 0.25, x * 0.125
    H = np.array([[1.2, 0.25, 2], [-0.3, 0.9, 4], [0.02, 0.01, 1]])
    col, row = np.array([0.0, 2.5, 10.0, 15.0]), np.array([1.0, 5.0, 11.5, 7.0])
    p = np.column_stack((col + 0.25 * row, row + 0.125 * col, np.ones(4))) @ H.T
    target = p[:, :2] / p[:, 2:]
    coords = map_scan_grid_to_image(col, row, dx, dy, H)
    np.testing.assert_allclose(np.column_stack(coords), target, rtol=0, atol=1e-5)
    colors, valid = sample_photo(rgb, col, row, dx, dy, H)
    values, mask = sample_photo(x + y, col, row, dx, dy, H)
    assert valid.all() and mask.all()
    np.testing.assert_array_equal(colors[:, :2], np.rint(target * 4))
    np.testing.assert_allclose(values, target.sum(axis=1), rtol=0, atol=1e-5)
    H[2] = [1, 0, -2 + 1e-13]
    bad = np.array([2.0, -1, np.inf, np.nan, 1.0, 3.0, 33])
    for image in (rgb, x):
        values, mask = sample_photo(image, bad, np.zeros_like(bad), dx, dy, H)
        assert mask.tolist() == [False] * 5 + [True, False]
        assert not values[~mask].any()


def test_selected_flow():
    flow = np.ones((4, 4))
    archive = {"flow_dx": flow, "flow_dy": flow, "chosen_mode": "homog"}
    assert not np.any(selected_flow(archive, flow.shape))
    archive["chosen_mode"] = "homog_plus_rbf"
    assert np.all(selected_flow(archive, flow.shape))
    with pytest.raises(ValueError, match="incompatible"):
        selected_flow(archive, (4, 3))
    for mode in ({"chosen_mode": "rejected"}, {"flow_dx": flow, "flow_dy": flow}):
        with pytest.raises(ValueError, match="unknown"):
            selected_flow(mode, flow.shape)


def test_tiled_grid_matches_direct_samples(monkeypatch):
    from loomesh.core.registration import mapping

    y, x = np.indices((17, 29), dtype="f4")
    dx, dy = y / 12, x / 18
    H = np.array([[1, 0, -1.25], [0.02, 1, 0.5], [0, 0, 1]])
    monkeypatch.setattr(mapping, "GRID_TILE_PIXELS", 97)
    for image, shape in ((x + y, x.shape), (np.stack([x, y, x + y], axis=-1).astype("u1"), (26, 44))):
        row, col = np.indices(shape)
        a, b = sample_photo(
            image, (col + 0.5) * 29 / shape[1] - 0.5, (row + 0.5) * 17 / shape[0] - 0.5, dx, dy, H
        )
        values, mask = mapping.sample_photo_grid(image, dx, dy, H, shape)
        np.testing.assert_array_equal(mask, b)
        np.testing.assert_array_equal(values, a)
