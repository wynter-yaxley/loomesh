"""R2.1. Start with sampled observations and check the delivered geometry."""

import numpy as np
import pytest

from loomesh.core.stitches.chart import metric_grid
from loomesh.core.stitches.model import BODY, Guide
from loomesh.core.stitches.orientation import orientation
from loomesh.core.stitches.ridges import ridges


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
