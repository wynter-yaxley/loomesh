"""Independent metric fixtures for the opt-in evidence path."""

import json

import numpy as np
import pytest

from loomesh.applications.cli import main
from loomesh.core.stitches.boundaries import boundary_owner, split_regions
from loomesh.core.stitches.chart import metric_grid
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.model import PITCH, Chart, Field, Guide, Stitches
from loomesh.core.stitches.ridges import Ridges, ridges
from loomesh.core.stitches.topology import local_order, polish
from loomesh.core.stitches.tracing import _distribute, trace
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.reconstruction import reconstruct
from loomesh.workflows.stitch_inputs import observations
from loomesh.workflows.textures import write_bgr
from tools.asset_fixture import stitch_chart
from tools.synthetic import scan


def test_metric_observations(tmp_path):
    ap = ArtifactPaths(tmp_path)
    ap.ensure_dirs()
    color = np.full((63, 81, 3), 200, "u1")
    color[10:53, 18:63] = [20, 80, 150]
    write_bgr(ap.dng_srgb, color)
    out = tmp_path / "photo"
    main(
        [
            "reconstruct",
            str(ap.dng_srgb),
            "--method",
            "evidence",
            "--mm-per-pixel",
            "0.15",
            "--analysis-only",
            "--output",
            str(out),
        ]
    )
    report = json.loads((out / "report.json").read_bytes())
    assert report["height_pitch_mm"] is None and report["stitches"] > 0
    for scale in (None, -1, np.nan, 1e5):
        with pytest.raises(ValueError):
            observations(ap.dng_srgb, "evidence", scale)
    valid = np.ones(color.shape[:2], bool)
    valid[31, 38] = False
    h = np.zeros(valid.shape, "f4")
    h[31, 40] = 0.25
    np.savez(ap.ply_frame, grid_h=63, grid_w=81, mm_per_px=0.3)
    np.savez(ap.ply_maps, height_map=h + 1, valid_mask=valid, measured_mask=valid, inner_mask=valid)
    np.savez(ap.alignment_result, chosen_mode="homog", H_ply_to_dng=np.eye(3))
    np.save(ap.dng_feat, h)
    np.savez(ap.flatten_surface, f_full=np.ones_like(h))
    chart = observations(tmp_path, "evidence", None)
    x, y = chart.origin.astype(int)
    assert chart.height[y, x] == 0.25 and not chart.valid[y, x - 3]
    np.testing.assert_array_equal(chart.bgr[y, x], color[31, 40])
    assert chart.valid[y, x - 2]
    with pytest.raises(ValueError):
        metric_grid(color, h[:2], valid, h, PITCH, "")
    ply = tmp_path / "scan.ply"
    scan(ply)
    raw = observations(ply, "evidence", None)
    assert raw.color_pitch_mm is None and np.ptp(raw.height[raw.valid]) > 0.01
    for src, method, scale in [
        (ply, "classic", None),
        (ply, "evidence", 1),
        (tmp_path / "etc", "evidence", None),
    ]:
        with pytest.raises(ValueError):
            observations(src, method, scale)


def _patch(z):
    shape = z.shape
    return Chart(
        np.full((*shape, 3), 140, "u1"),
        np.zeros(shape, "u1"),
        np.zeros((*shape, 2), "f4"),
        z.astype("f4"),
        np.ones(shape, bool),
        np.zeros(2),
        "",
        0,
    )


def test_boundary_ownership():
    y, x = np.mgrid[:70, :120]
    mask = (x > 9) & (x < 110) & (y > 9) & (y < 60)
    guide = Guide(mask.astype("u1"), np.array([0, 4], "u1"))
    for sign in (-1, 1, 0):
        chart = _patch(sign * 0.25 * (x >= 60))
        labels = split_regions(chart, guide, chart.slopes).labels
        assert np.array_equal(labels > 0, mask)
        owner = boundary_owner(chart, labels)
        if sign:
            cuts = np.where(np.diff(labels[35]) != 0)[0]
            assert len(cuts) == 3 and abs(cuts[1] + 1 - 60) <= 2
            assert owner[35, 59] == owner[35, 60] == labels[35, 60 + sign * 8]
        else:
            assert labels.max() == 1 and not owner.any()
            assert not boundary_owner(chart, np.where(mask & (x >= 60), 2, labels).astype("u1")).any()


def _field(line, labels):
    z = np.zeros_like(labels, dtype="f4")
    return Field(
        labels, labels * 4, np.full((*z.shape, 3), 130, "f4"), line, z + 8, z + 0.3, np.zeros(2)
    )


def test_bundle_profiles():
    y, _ = np.mgrid[:90, :110]
    error = (y - 0.3 + 4) % 8 - 4
    z = 0.25 * np.exp(-0.5 * (error / 1.2) ** 2)
    chart = _patch(z)
    line = np.stack((np.ones_like(z), np.zeros_like(z)), axis=2).astype("f4")
    field = _field(line, np.ones_like(y, "u1"))
    for photo in (False, True):
        if photo:
            chart.bgr[:] = (z[..., None] * 800).astype("u1")
            chart.color_pitch_mm = PITCH
        result = ridges(chart, field)
        assert len(result.xy) > 500
        assert np.abs((result.xy[:, 1] - 0.3 + 4) % 8 - 4).max() < 0.5
        assert abs(np.median(result.width_mm) / (2.355 * 1.2 * PITCH) - 1) < 0.2
        assert abs(np.median(result.spacing_mm) / (8 * PITCH) - 1) < 0.2
    chart.color_pitch_mm = 4 * PITCH
    assert not len(ridges(chart, field).xy)
    assert not len(ridges(_patch(z * 0), field).xy)
    field.labels[::10] = 0
    assert not len(ridges(chart, field).xy)


def test_density_and_axes(tmp_path):
    y, x = np.mgrid[-105:106, -105:106]
    mask = (np.hypot(x, y) < 55) & (np.hypot(x, y) > 16)
    empty = Ridges(np.empty((0, 2)), *(np.empty(0) for _ in range(3)))
    for theta in (np.zeros_like(x), np.arctan2(y, x)):
        line = np.stack((np.cos(2 * theta), np.sin(2 * theta)), axis=-1).astype("f4")
        field = _field(line, mask.astype("u1"))
        s = trace(field, empty)
        np.testing.assert_array_equal(s.xyz, trace(field, empty).xyz)
        a, b = s.xyz[s.offsets[:-1]], s.xyz[s.offsets[1:] - 1]
        u, v = ((a + b)[:, :2] / [2 * PITCH, -2 * PITCH]).round().astype(int).T
        difference = np.arctan2(a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]) - theta[v, u]
        assert np.median(abs(np.sin(difference))) <= np.sin(np.deg2rad(5))
        sid = np.repeat(np.arange(len(a)), s.lengths)
        residual = np.linalg.norm(np.cross(s.xyz - a[sid], (b - a)[sid]), axis=1)
        assert (residual / np.linalg.norm((b - a)[sid], axis=1)).max() < 0.0001
    y, x = np.nonzero(mask)
    weights = np.ones(mask.shape, "f4")
    weights[:, :105] = 2
    pick = _distribute(x, y, weights, 180, np.random.default_rng(12))
    assert (x[pick] < 105).mean() > 0.58
    source = stitch_chart(tmp_path)
    report = reconstruct(source, tmp_path / "auto", method="evidence", analysis_only=True)
    assert report["stitches"] > 100


def test_contact_topology(tmp_path):
    _, x = np.mgrid[:90, :100]
    chart = _patch(0.24 * (x >= 40))
    chart.origin = np.array([50, 45])
    guide = Guide(np.where(x < 40, 1, 2).astype("u1"), np.array([0, 4, 4], "u1"))
    xy = np.array([[-3, 0], [3, 0], [-1.5, -2], [-1.5, 2], [1, -2], [1, 2]])
    xyz = np.column_stack((xy, np.full(6, 0.35)))
    strokes = Stitches(np.array([1, 2, 1]), xyz, np.full(6, 0.07), np.full(3, 2), np.full((3, 3), 140))
    data, _ = resolve(strokes, chart, guide, boundary_owner(chart, guide.labels))
    np.testing.assert_array_equal(data["upper"], [1, -1])
    np.testing.assert_array_equal(data["indptr"], [0, 2, 3, 4])
    np.testing.assert_array_equal(data["neighbor"], [1, 2, 0, 0])
    assert abs(data["z_shift_mm"]).max() <= 0.14
    _, keep, conflict = local_order(np.array([0.3, 0]), np.array([0, -0.34]), np.array([-1, 1]))
    assert not keep.any() and conflict.all()
    moved = polish(
        np.array([0]),
        np.array([1]),
        np.array([0.19]),
        np.array([-0.14, -0.08]),
        np.zeros(1),
        np.zeros(2),
    )
    assert 0.14 >= moved[0] >= 0.11 and moved[1] >= -0.08
    out = tmp_path / "result"
    reconstruct(stitch_chart(tmp_path), out, method="evidence", analysis_only=True)
    with np.load(out / "contacts.npz") as contacts, np.load(out / "stitches.npz") as lines:
        assert len(contacts["indptr"]) == len(lines["offsets"])
        np.testing.assert_array_equal(
            np.bincount(contacts["contact_index"]), np.full(len(contacts["a"]), 2)
        )
        assert len(contacts["profile_index"]) == len(lines["xyz_mm"])
