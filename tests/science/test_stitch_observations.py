"""R2.1. Start with sampled observations and check the delivered geometry."""

import numpy as np
import pytest

from loomesh.core.stitches.chart import metric_grid
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.model import BODY, Guide, Stitches
from loomesh.core.stitches.orientation import orientation
from loomesh.core.stitches.ridges import ridges
from loomesh.workflows.reconstruction import reconstruct
from loomesh.workflows.textures import write_bgr


def _stripes(period, pitch=0.05):
    y, x = np.indices((361, 361))
    v = np.rint(128 + 90 * np.cos(2 * np.pi * y * pitch / period))
    bgr = np.repeat(v[..., None], 3, 2).astype("u1")
    patch = (abs(x - 180) < 154) & (abs(y - 180) < 154)
    return metric_grid(bgr, None, np.ones_like(patch), patch.astype("f4"), pitch, "")


def _guide(chart):
    y, x = np.indices(chart.valid.shape)
    active = (abs(x - chart.origin[0]) < 48) & (abs(y - chart.origin[1]) < 48)
    return Guide(active.astype("u1"), np.array([0, BODY], "u1"))


def test_antialias():
    for period in (0.20, 0.60):
        chart = _stripes(period)
        assert chart.color_pitch_mm == 0.05
        field = orientation(chart, _guide(chart))
        p = ridges(chart, field)
        if period == 0.20:
            assert not len(p.xy)
        else:
            assert len(p.xy) > 100
            assert np.median(p.spacing_mm) == pytest.approx(period, rel=0.20)


def _cross(chart):
    g = _guide(chart)
    xyz = np.array([[-3, 0, 0.45], [3, 0, 0.45], [0, -3, 0.45], [0, 3, 0.45]])
    s = Stitches(np.ones(2, "u1"), xyz, np.full(4, 0.075), np.full(2, 2), np.full((2, 3), 128))
    c, _ = resolve(s, chart, g, np.zeros_like(g.labels))
    return s, c


def test_observation_support(tmp_path):
    chart = _stripes(0.6)
    chart.bgr[:] = 128
    y, x = np.indices(chart.valid.shape) - int(chart.origin[0])
    hole = (x >= 2) & (y >= 2) & (x < 10) & (y < 10)
    chart.valid[hole] = False
    for axis in (x, y):
        chart.bgr[hole] = (128 + 100 * np.sin(1.3 * axis[hole]))[:, None]
        _, c = _cross(chart)
        assert c["upper"].tolist() == [-1]
        assert not c["support_difference"].any()

    photo = tmp_path / "swatch.png"
    for period in (0, 0.6):
        patch = (abs(x) < 70) & (abs(y) < 70)
        color = np.full(x.shape, 220, "u1")
        color[patch] = 85 if not period else 85 + 45 * np.cos(2 * np.pi * y[patch] * 0.15 / period)
        write_bgr(photo, np.repeat(color[..., None], 3, axis=2))
        out = tmp_path / str(period)
        r = reconstruct(photo, out, method="experimental", mm_per_pixel=0.15, analysis_only=True)
        with np.load(out / "stitches.npz") as data:
            assert len(data["support"]) == r["stitches"]
            if not period:
                assert r["support"]["profile"] == 0
                assert r["support"]["generated"] > 0
                continue
            assert r["support"]["profile"] > 0 and r["study"]["visible_spans"] > 0
            ends = data["offsets"]
            v = data["xyz_mm"][ends[1:] - 1] - data["xyz_mm"][ends[:-1]]
            assert np.median(abs(np.arctan2(v[:, 1], v[:, 0]))) < np.deg2rad(5)


def test_conflicting_channels():
    from loomesh.core.stitches.layers import refine_layers

    chart = _stripes(0.6)
    chart.height_pitch_mm = 0.15
    y, x = np.indices(chart.valid.shape) - chart.origin[0]
    chart.bgr[:] = (128 + 80 * np.sin(y * 1.3))[..., None]
    chart.slopes[:, :, 0] = 0.35 * np.sin(x * 1.3)
    strokes, c = _cross(chart)
    assert c["accepted"][0]
    result = refine_layers(strokes, chart, c)
    assert result["resolved"] == 0 and result["review"] == 1
    assert c["channel_conflict"][0] and c["upper"][0] == -1
    np.testing.assert_allclose(strokes.xyz[:, 2], 0.45)


def test_delivered_geometry(tmp_path):
    from tools.asset_fixture import crossing_patch

    src, guide = crossing_patch(tmp_path)
    out = tmp_path / "out"
    stats = reconstruct(src, out, guide=guide, method="experimental", analysis_only=True)["contacts"]
    with np.load(out / "contacts.npz") as c, np.load(out / "stitches.npz") as data:
        xyz = data["xyz_mm"].astype(float)
        off = data["offsets"]
        radius = data["radius_mm"]

        def sample(i, t):
            seg = slice(off[i], off[i + 1])
            points = xyz[seg]
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
            return np.array([np.interp(t * length[-1], length, v) for v in (points[:, 2], radius[seg])])

        k = c["accepted"]
        a, b = c["a"][k], c["b"][k]
        assert len(a) > 0
        starts = xyz[off[:-1], :2]
        vectors = xyz[off[1:] - 1, :2] - starts
        mat = np.stack([vectors[a], -vectors[b]], axis=2)
        t = np.linalg.solve(mat, (starts[b] - starts[a])[..., None])[..., 0]
        za, ra = np.array([sample(i, x) for i, x in zip(a, t[:, 0], strict=True)]).T
        zb, rb = np.array([sample(i, x) for i, x in zip(b, t[:, 1], strict=True)]).T
        gap = np.where(c["upper"][k] == a, za - zb, zb - za) - ra - rb
        np.testing.assert_allclose(c["clearance_after_mm"], gap, atol=1e-9, rtol=0)
        assert stats["clearance"]["maximum_mm"] == pytest.approx(max(0, -gap.min()))
        assert stats["clearance"]["total_mm"] == pytest.approx(np.maximum(-gap, 0).sum())
        assert stats["retained_after"]["maximum_mm"] <= stats["retained_before"]["maximum_mm"] + 1e-5


def test_quantized_topology():
    from loomesh.core.stitches.routing import preview_route

    # After rounding the first intersection touches a tip. The second moves
    # from the excluded tip neighbourhood to the interior.
    xy = np.array([[0, 0], [1, 0], [0.968, -1], [0.968, 1], [0, 3], [0.951, 3], [0.949, 2], [0.949, 4]])
    strokes = Stitches(np.ones(4), np.c_[xy, np.ones(8)], np.ones(8), np.full(4, 2), np.zeros((4, 3)))
    c = {
        "a": np.array([0]),
        "b": np.array([1]),
        "upper": np.array([0]),
        "accepted": np.ones(1, bool),
        "z_shift_mm": np.zeros(4),
    }
    route = preview_route(strokes, np.zeros(4, int), c, (0.0, 0.0, 10.0, 10.0))
    assert route["known"] == 0 and route["unknown"] == 1
    assert route["removed_contacts"] == route["new_contacts"] == 1
    assert route["removed_known"] == 1
