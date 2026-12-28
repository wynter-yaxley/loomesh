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
