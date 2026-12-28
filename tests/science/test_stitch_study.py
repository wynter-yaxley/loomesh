"""Independent answers and rejection cases for the explicitly selected stitch prototypes."""

import json

import numpy as np
import pytest

from loomesh.applications.cli import main
from loomesh.core.files import digest
from loomesh.core.stitches.bundles import _arrangement, visible_bundles
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.layers import refine_layers
from loomesh.core.stitches.lighting import light_axes
from loomesh.core.stitches.model import PITCH, Chart, Field, Guide, Stitches
from loomesh.core.stitches.ridges import Ridges
from loomesh.core.stitches.routing import preview_route
from loomesh.workflows.reconstruction import reconstruct
from loomesh.workflows.stitch_study import StudyOptions
from tools.asset_fixture import stitch_chart


def _chart():
    zero = np.zeros((101, 101), "f4")
    return Chart(
        np.zeros((101, 101, 3), "u1"),
        zero,
        np.zeros((101, 101, 2), "f4"),
        zero,
        zero == 0,
        np.array([50.0, 50.0]),
        "",
        0.0,
        PITCH,
        PITCH,
    )


def test_visible_spans():
    chart = _chart()
    y, x = np.indices(chart.valid.shape)
    chart.bgr[:] = (180 * np.exp(-0.5 * ((y - 50.2) / 0.8) ** 2) * (abs(x - 50) <= 16))[..., None]
    direction = np.zeros_like(chart.slopes)
    direction[:, :, 0] = 1
    label = np.ones_like(x, "u1")
    field = Field(label, label, chart.bgr, direction, chart.height, chart.height, chart.origin)
    peaks = Ridges(np.array([[49, 50], [51, 50]]), np.ones(2), np.ones(2), np.ones(2))
    result = visible_bundles(chart, field, peaks)
    assert result["observed"].tolist() == [[True, True]]
    np.testing.assert_allclose(
        result["xy_mm"][0], np.array([[-16.5, -0.2], [16.5, -0.2]]) * PITCH, atol=0.16
    )
    chart.valid[:, 66:] = False
    truncated = visible_bundles(chart, field, peaks)
    assert truncated["observed"].tolist() == [[True, False]]
    chart.color_pitch_mm = None
    assert visible_bundles(chart, field, peaks)["xy_mm"].shape == (0, 2, 2)

    spans = np.array([[[0.0, v], [2.0, v]] for v in (0, 0.3, 0.6)])
    spans[1] = spans[1, ::-1]
    observed = np.ones((3, 2), bool)
    assert _arrangement(spans, np.ones(3), observed).tolist() == [1, 1, 1]
    spans[1, 0, 0] += 1
    assert _arrangement(spans, np.ones(3), observed)[1] == 2
    assert not _arrangement(spans, np.arange(3), observed).any()


def _stitches(points):
    xyz = np.column_stack((points, np.full(len(points), 0.45)))
    n = len(points) // 2
    return Stitches(np.ones(n, "u1"), xyz, np.full(2 * n, 0.075), np.full(n, 2), np.zeros((n, 3)))


def _crossing():
    chart = _chart()
    guide = Guide(np.ones_like(chart.valid, "u1"), np.array([0, 4]))
    s = _stitches([[-3, 0], [3, 0], [0, -3], [0, 3]])
    c, _ = resolve(s, chart, guide, np.zeros_like(guide.labels))
    assert c["upper"].tolist() == [-1]
    return s, chart, c


def test_layer_evidence():
    for vertical in (False, True):
        s, chart, c = _crossing()
        axis = int(not vertical)
        wave = np.sin(1.3 * np.indices(chart.valid.shape)[1 - axis])
        chart.bgr[:] = (120 + 60 * wave)[..., None]
        chart.slopes[:, :, axis] = wave
        xy = s.xyz[:, :2].copy()
        stats = refine_layers(s, chart, c)
        assert stats["added"] == 1 and c["upper"][0] == int(vertical)
        assert stats["max_vertical_adjustment_mm"] <= 0.14
        np.testing.assert_array_equal(xy, s.xyz[:, :2])
        assert s.xyz[2 * int(vertical), 2] > s.xyz[2 * int(not vertical), 2]
        np.testing.assert_allclose(c["final_dz_mm"], abs(s.xyz[0, 2] - s.xyz[2, 2]))
    for case in ("conflict", "absent", "infeasible", "review", "hole"):
        s, chart, c = _crossing()
        wave = np.sin(1.3 * np.indices(chart.valid.shape)[0])
        chart.bgr[:] = (120 + 60 * wave)[..., None]
        chart.slopes[:, :, 1] = wave
        if case == "conflict":
            chart.slopes[:] = chart.slopes.transpose(1, 0, 2)[:, :, ::-1].copy()
        if case == "absent":
            chart.height_pitch_mm = None
        if case == "infeasible":
            s.xyz[2:, 2] += 1
        if case == "review":
            c["accepted"][:] = True
            c["upper"][:] = 1
        if case == "hole":
            chart.valid[40:60, 40:60] = False
        stats = refine_layers(s, chart, c)
        assert c["upper"].tolist() == [-1] and stats["uncertain"] == 1
        assert stats["rejected"] == int(case == "infeasible")
        assert stats["review"] == int(case == "review")
        if case == "review":
            assert stats["fixed_count"] == 1 and stats["fixed_order_after"] == 0
            np.testing.assert_array_equal(c["z_shift_mm"], 0)
    # The initial height cannot clear the cloth within the allowed translation.
    s, chart, c = _crossing()
    c["accepted"][:] = True
    c["upper"][:] = 0
    s.widths[:] = 1
    with pytest.raises(RuntimeError, match="Layer optimization failed"):
        refine_layers(s, chart, c)


def test_opposing_lights():
    y, x = np.indices((64, 64))
    for pattern, expected in ((x, -1), (y, 1)):
        wave = 0.2 * np.sin(pattern)
        planes = np.full((4, 64, 64), 0.5)
        k = int(expected == 1)
        planes[k] += wave
        planes[k + 2] -= wave
        direction, strength = light_axes(planes)
        assert strength[32, 32] > 0.001
        np.testing.assert_allclose(direction[32, 32], [expected, 0], atol=0.001)
    assert not light_axes(np.ones((4, 20, 20)))[0].any()
    for bad in (planes[:3], planes * np.nan, planes + 1):
        with pytest.raises(ValueError):
            light_axes(bad)


def test_virtual_route():
    s = _stitches([[1, 1], [1, -1], [-1.5, 0], [2, 0], [-1, -1], [-1, 1], [8, 0], [10, 0]])
    labels = np.array([0, 1, 1, 2])
    edge = {
        "a": np.array([0, 1]),
        "b": np.array([1, 2]),
        "accepted": np.array([True, False]),
        "upper": np.array([0, -1]),
        "z_shift_mm": np.zeros(4),
    }
    window = (0.23, 0.12, 6.0, 4.0)
    plan = preview_route(s, labels, edge, window)
    assert plan["simulation_only"] and plan["known"] == plan["unknown"] == 1
    ids = [row["stroke"] for row in plan["segments"]]
    assert sorted(ids) == [0, 1, 2] and ids.index(1) < ids.index(0)
    for seg in plan["segments"]:
        idx = seg["stroke"]
        xy = np.array(seg["xy_ticks"]) * plan["step_mm"] + window[:2]
        expected = s.xyz[2 * idx : 2 * idx + 2, :2]
        assert min(abs(xy - expected).max(), abs(xy[::-1] - expected).max()) <= 0.05 + 1e-10
    for box in ((0.0, 0.0, -1.0, 3.0), (0.0, 0.0, 0.1, 0.1), (0.03, 0.0, 3.95, 4.0)):
        with pytest.raises(ValueError):
            preview_route(s, labels, edge, box)
    edge.update(
        a=np.array([0, 0]), b=np.array([1, 1]), upper=np.array([0, 1]), accepted=np.ones(2, bool)
    )
    with pytest.raises(ValueError, match="Cyclic"):
        preview_route(s, labels, edge, window)


def test_study_cli(tmp_path):
    source = stitch_chart(tmp_path)
    out = tmp_path / "study"
    frames = [tmp_path / name for name in ("color.png", "rough.png", "normal.png", "color.png")]
    main(
        [
            "reconstruct",
            str(source),
            "--output",
            str(out),
            "--method",
            "experimental",
            "--analysis-only",
            "--light-frames",
            *map(str, frames),
            "--preview-window",
            "0",
            "0",
            "10",
            "10",
        ]
    )
    report = json.loads((out / "report.json").read_bytes())
    assert report["method"] == "experimental-stitches-v2"
    assert report["study"]["lighting"]["sha256"] == list(map(digest, frames))
    for name, value in report["outputs"].items():
        assert digest(out / name) == value
    assert {"bundles.npz", "light_axes.npz", "preview_path.json"} <= report["outputs"].keys()
    assert json.loads((out / "preview_path.json").read_bytes())["simulation_only"]
    plain = reconstruct(source, tmp_path / "plain", method="experimental", analysis_only=True)
    assert "preview" not in plain["study"] and "lighting" not in plain["study"]
    for name in ("contacts.npz", "stitches.npz", "bundles.npz"):
        assert plain["outputs"][name] == report["outputs"][name]
    old = tmp_path / "old"
    evidence = reconstruct(source, old, method="evidence", analysis_only=True)
    assert evidence["method"] == "evidence-stitches-v3" and "study" not in evidence
    with np.load(old / "stitches.npz") as baseline, np.load(out / "stitches.npz") as result:
        for key in ("offsets", "radius_mm", "ids", "colors"):
            np.testing.assert_array_equal(baseline[key], result[key])
        np.testing.assert_array_equal(baseline["xyz_mm"][:, :2], result["xyz_mm"][:, :2])
    bad = tmp_path / "bad"
    for method in ("classic", "evidence", "experimental"):
        with pytest.raises(ValueError):
            reconstruct(
                source, bad, method=method, study=StudyOptions(tuple(frames[:2])), analysis_only=True
            )
        assert not bad.exists()
