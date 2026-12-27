"""Continuous cloth v1, in mm. The validation disc and stitch truth never enter the solve."""

import numpy as np
import pytest

from loomesh.core.surface.cloth import iter_cloth_surface_fits, select_cloth_anchors


def _truth(pitch):
    y, x = np.mgrid[-24:24:pitch, -30:30:pitch]
    cloth = np.sin(2 * np.pi * x / 48) + 0.2 * np.cos(2 * np.pi * y / 52)
    radius = np.hypot(x - 3, y + 1.2)
    stitch = 0.5 * np.exp(-0.5 * (radius / 0.8) ** 2)
    hold = np.hypot(x + 8, y - 6)
    anchors = (radius > 3.5) & (hold > 3.6)
    return cloth, stitch, anchors, hold < 2.4, radius < 2.4


def test_wrinkle_and_stitch_truth():
    spacing = 0.15
    cloth, stitch, anchors, held, roi = _truth(spacing)
    height = cloth + stitch
    surface, record = next(iter_cloth_surface_fits(height, anchors, spacing, (1.0,)))
    assert np.isfinite(surface).all() and record["step_px"] == 8
    residual = height - surface
    error = surface[held] - cloth[held]
    peak = abs(residual[roi].max() / 0.5 - 1)
    volume = abs(residual[roi].sum() / stitch[roi].sum() - 1)

    def maximum(field):
        return np.array(np.unravel_index(np.argmax(np.where(roi, field, -np.inf)), field.shape))

    offset = np.linalg.norm(maximum(stitch) - maximum(residual)) * spacing
    rmse = np.mean(error**2) ** 0.5
    print(
        "holdout RMSE/max mm",
        rmse,
        np.max(abs(error)),
        "peak/volume relative",
        peak,
        volume,
        "offset mm",
        offset,
    )
    assert rmse <= 0.05 and abs(error).max() < 0.08
    assert peak <= 0.1 and offset <= spacing and volume <= 0.2
    # An arbitrarily large contaminant in either reserved region cannot leak via averaging.
    height[~anchors] = 500
    replay, _ = next(iter_cloth_surface_fits(height, anchors, spacing, (1.0,), chunk_rows=17))
    np.testing.assert_array_equal(surface, replay)


def test_mask_holes_and_noise():
    y, x = np.mgrid[:140, :180]
    r = np.hypot(x - 55, y - 70)
    stitches = ((r > 20) & (r < 26)) | ((x < 8) & (y < 30))
    valid = np.ones_like(stitches)
    valid[58:65, 52:60] = False
    noise = np.random.default_rng(516).random(x.shape) * np.where(y < 70, 0.003, 0.15)
    plain, metrics = select_cloth_anchors(stitches, valid, noise, 0.15, fill_holes=False)
    filled, info = select_cloth_anchors(stitches, valid, noise, 0.15)
    assert plain[70, 55] and not filled[70, 55]
    assert metrics["filled_pixels"] == 0 and info["filled_pixels"] > 1000
    for mask in (plain, filled):
        assert not (mask & ~valid).any()
        assert not (mask & stitches).any()
    assert 0.7 < info["anchor_fraction"] < metrics["anchor_fraction"]
    empty = np.zeros_like(stitches)
    assert np.array_equal(select_cloth_anchors(empty, valid, noise, 0.15)[0], valid)
    empty[1, 1] = True
    assert not select_cloth_anchors(empty, valid, noise, 0.15)[0][1, 1]
    for invalid in (np.ones_like(stitches), ~empty):
        with pytest.raises(ValueError, match="insufficient"):
            select_cloth_anchors(invalid, valid, noise, 0.15)
    with pytest.raises(ValueError, match="spacing"):
        select_cloth_anchors(empty, valid, noise, 0)


def test_resolution_invariance():
    common = []
    for pitch, step, rows in ((0.15, None, 23), (0.1, None, 64), (0.15, 6, 137)):
        cloth, stitch, anchors, held, _ = _truth(pitch)
        surface, meta = next(
            iter_cloth_surface_fits(
                cloth + stitch, anchors, pitch, (1.0,), step_px=step, chunk_rows=rows
            )
        )
        assert meta["cell_mm"] == pytest.approx(1.2 if step is None else 0.9)
        assert meta["effective_lam2"] == pytest.approx((1.2 / meta["cell_mm"]) ** 4)
        assert np.mean((cloth[held] - surface[held]) ** 2) ** 0.5 <= 0.05
        stride = round(0.3 / pitch)
        common.append(surface[::stride, ::stride][14:-14, 14:-14])
    for grid in common[1:]:
        assert np.max(abs(grid - common[0])) < 0.05


def test_invalid_fit_support():
    a = np.ones((50, 60))
    for spacing, step, lam, mask in (
        (0, 8, 1, a > 0),
        (0.15, 0, 1, a > 0),
        (0.15, 8, -1, a > 0),
        (0.15, 8, 1, a < 0),
    ):
        with pytest.raises(ValueError):
            next(iter_cloth_surface_fits(a, mask, spacing, (lam,), step_px=step))


def test_analytic_cloth_edges_and_interior():
    from loomesh.core.contracts import PipelineConfig
    from loomesh.core.scan import estimate_scan_frame, rasterize_scan
    from loomesh.core.surface.flattening import flatten_vertices
    from loomesh.workflows.aligned_scan import AlignedScan
    from loomesh.workflows.flatten_cloth import _fit_cloth

    for width, phase in ((241, 0), (245, 0), (248, 0), (241, np.pi / 2), (248, 3 * np.pi / 4)):
        y, x = np.indices((201, width))
        vertices = np.zeros(x.size, dtype=[(k, "f8") for k in ("x", "y", "z", "nx", "ny", "nz")])
        vertices["x"] = (x.ravel() - (width - 1) / 2) * 0.15
        vertices["y"] = (y.ravel() - 100) * 0.15
        freq = 2 * np.pi / 50
        vertices["z"] = 1.7 * np.cos(vertices["x"] * freq + phase)
        slope = 1.7 * freq * np.sin(vertices["x"] * freq + phase)
        vertices["nz"] = 1 / np.hypot(slope, 1)
        vertices["nx"] = slope * vertices["nz"]
        if phase:
            # Rotate the wave with its normal, keeping the truth in the scan frame.
            vertices["x"], vertices["y"] = -vertices["y"], vertices["x"].copy()
            vertices["ny"], vertices["nx"] = vertices["nx"].copy(), 0
        f = estimate_scan_frame(vertices, 0.15)
        grid = rasterize_scan(vertices, f)
        frame = {**vars(f), "mm_per_px": 0.15}
        valid = grid.valid_mask
        zero = np.zeros(f.shape, "f4")
        scan = AlignedScan(
            frame, grid.height_mm, valid, valid, np.eye(3), zero, valid, grid.measured_mask & valid
        )
        fit = _fit_cloth(scan, zero, PipelineConfig())
        flat, _ = flatten_vertices(vertices, frame, fit.field)
        xyz = np.column_stack([flat[k] for k in "xyz"])
        residual = np.abs((xyz - f.origin) @ f.basis[2]).reshape(x.shape)
        edge = (x < 12) | (x >= width - 12)
        errors = residual[edge].max(), residual[~edge].max(), np.sqrt(np.mean(residual**2))
        print("cloth width, edge max, interior max, RMS (mm)", width, *errors)
        assert errors[0] < 0.08 and errors[1] < 0.03 and errors[2] < 0.015
