"""Known axes and crossing decisions independent of actual works and artist hints."""

import json
import subprocess
import sys

import numpy as np
import pytest

from loomesh.applications.cli import main
from loomesh.core.files import digest
from loomesh.core.stitches.chart import read_chart
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.model import Chart, Guide, Stitches
from loomesh.workflows.reconstruction import reconstruct
from tools.asset_fixture import stitch_chart


def test_straight_spans(tmp_path):
    source = stitch_chart(tmp_path)
    out = tmp_path / "inferred"
    main(["reconstruct", str(source), "--output", str(out), "--analysis-only"])
    report = json.loads((out / "report.json").read_bytes())
    assert report["source_sha256"] == digest(source)
    assert set(report["outputs"]) == {"stitches.npz", "contacts.npz", "regions.npz"}
    for name, sha in report["outputs"].items():
        assert sha == digest(out / name)
    with np.load(out / "stitches.npz") as data:
        xyz = data["xyz_mm"].astype(float)
        off = data["offsets"]
        radius = data["radius_mm"]
    assert report["stitches"] == len(off) - 1 > 100
    start = xyz[off[:-1]]
    axes = xyz[off[1:] - 1] - start
    # Horizontal synthetic ridges should also dominate near the silhouette.
    assert np.mean(abs(axes[:, 1]) < 0.1 * abs(axes[:, 0])) > 0.9
    assert abs(xyz[:, 0]).max() < 7.5 and abs(xyz[:, 1]).max() < 5.6
    sid = np.repeat(np.arange(len(start)), np.diff(off))
    miss = np.linalg.norm(np.cross(xyz - start[sid], axes[sid]), axis=1) / np.linalg.norm(
        axes[sid], axis=1
    )
    assert miss.max() < 2e-5
    assert radius.std() > 0.005 and np.all(xyz[:, 2] >= radius)
    assert np.all(radius[off[:-1]] < np.maximum.reduceat(radius, off[:-1]))
    with pytest.raises(SystemExit) as failure:
        main(["reconstruct", str(source), "--output", str(out)])
    assert failure.value.code == 2


def test_guided_layers(tmp_path):
    source = stitch_chart(tmp_path)
    chart = read_chart(source)
    x, y = chart.origin.astype(int)
    assert chart.height[y, x + 32] == pytest.approx(0.144, abs=1e-5)
    assert not chart.valid[y - 62, x + 62]
    labels = np.zeros_like(chart.valid, "u1")
    labels[y - 30 : y + 30, x - 44 : x + 44] = 1
    labels[y - 8 : y + 8, x - 42 : x - 25] = 2
    guide = tmp_path / "guide.npz"
    hints = {
        "labels": labels,
        "source_sha256": chart.sha256,
        "families": np.array([0, 4, 2, 3], "u1"),
        "outline": np.array([[0, -14], [22, -14], [22, 14], [0, 14]]) + chart.origin,
        "fold_label": 3,
        "angles": np.zeros_like(chart.height),
        "palette": np.array([[0.2, 0.4, 0.7]]),
    }
    np.savez(guide, **hints)
    out = tmp_path / "layers"
    report = reconstruct(source, out, guide=guide, analysis_only=True)
    assert report["guide_sha256"] == digest(guide) and report["layers"] == 3
    with np.load(out / "stitches.npz") as data:
        assert set(data["groups"]) == {1, 2, 3}
        np.testing.assert_allclose(data["colors"], hints["palette"])
    with np.load(out / "regions.npz") as data:
        assert data["labels"][y, x + 10] == 3 and data["labels"][y, x - 33] == 2
    for key, value in [
        ("source_sha256", "other"),
        ("families", np.array([0, 4], "u1")),
        ("angles", np.zeros((3, 2))),
        ("palette", np.array([[0, 0, 3]])),
        ("labels", np.ones_like(labels)),
        ("labels", np.zeros_like(labels)),
        ("fold_label", 1),
        ("outline", np.array([[-1, -1]])),
    ]:
        np.savez(guide, **{**hints, key: value})
        with pytest.raises(ValueError):
            reconstruct(source, tmp_path / "bad", guide=guide, analysis_only=True)
        assert not (tmp_path / "bad").exists()
    # A one-pixel region has no supported penetration pair.
    labels.fill(0)
    labels[y, x] = 1
    np.savez(guide, source_sha256=chart.sha256, labels=labels, families=hints["families"])
    with pytest.raises(ValueError, match="No supported"):
        reconstruct(source, tmp_path / "tiny", guide=guide, analysis_only=True)


def test_crossing_order():
    # A horizontal stroke and two vertical strokes. Equal visual evidence at the
    # second crossing must not inherit the explicit overlay at the first one.
    h = np.zeros((65, 65), "f4")
    chart = Chart(
        np.full((65, 65, 3), 128, "u1"),
        h,
        np.zeros((65, 65, 2), "f4"),
        h,
        np.ones_like(h, bool),
        np.array([32, 32]),
        "",
        0.0,
    )
    guide = Guide(np.ones_like(h, "u1"), np.array([0, 4, 3], "u1"))
    guide.labels[32, 22] = 2
    xy = np.array([[-3, 0], [3, 0], [-1.5, -2], [-1.5, 2], [1.5, -2], [1.5, 2]])
    xyz = np.column_stack((xy, [0.4, 0.4, 0.36, 0.36, 0.4, 0.4]))
    strokes = Stitches(
        np.array([1, 2, 1]), xyz.copy(), np.full(6, 0.07), np.array([2, 2, 2]), np.full((3, 3), 128)
    )
    contacts, report = resolve(strokes, chart, guide)
    assert report["candidates"] == 2 and report["uncertain"] == 1
    np.testing.assert_array_equal(contacts["upper"], [1, -1])
    assert contacts["clearance_after_mm"][0] >= 0
    assert np.max(abs(contacts["z_shift_mm"])) <= 0.14
    np.testing.assert_allclose(strokes.xyz[1::2] - strokes.xyz[::2], xyz[1::2] - xyz[::2])
    # An impossible height ordering must remain visible as a failed constraint.
    strokes.xyz[2:4, 2] += 1.0
    guide.labels[32, 22] = 1
    guide.families[1] = 3
    _, report = resolve(strokes, chart, guide)
    assert report["resolved"] == 1 and report["predicted_order_met_after"] == 0


def test_metric_chart_contract(tmp_path):
    source = stitch_chart(tmp_path)
    raw = source.read_bytes()
    length = int.from_bytes(raw[12:16], "little")
    doc = json.loads(raw[20 : 20 + length])
    base = 28 + length
    pos = base + doc["bufferViews"][0]["byteOffset"]
    uv = base + doc["bufferViews"][3]["byteOffset"]

    def check(data, match):
        source.write_bytes(data)
        with pytest.raises(ValueError, match=match):
            read_chart(source)

    bad = bytearray(raw)
    np.frombuffer(bad, "<f4", 1, pos)[0] += 0.001
    check(bad, "affine")
    bad = bytearray(raw)
    np.frombuffer(bad, "<f4", 1, uv)[0] = -0.1
    check(bad, "geometry")
    bad = bytearray(raw)
    bad[pos : pos + 12] = raw[pos + 12 : pos + 24]
    bad[uv : uv + 8] = raw[uv + 8 : uv + 16]
    check(bad, "Overlapping")
    bad = bytearray(raw)
    np.frombuffer(bad, "<f4", 80 * 3, pos)[:] *= 100
    check(bad, "budget")
    bad = bytearray(raw)
    np.frombuffer(bad, "<f4", 1, pos)[0] += 0.0192 * 0.02
    np.frombuffer(bad, "<f4", 1, uv)[0] += 0.02
    check(bad, "regular UV")
    check(raw.replace(b"PNG", b"bad", 1), "texture")


def test_failed_reconstruction(tmp_path, monkeypatch):
    source = stitch_chart(tmp_path)
    out = tmp_path / "out"
    raw = source.read_bytes()
    for old, new in [
        (b"glTF", b"nope"),
        (b"BIN", b"XXX"),
        (b'"mode":4', b'"mode":1'),
        (b'"componentType":5126', b'"componentType":5123'),
        (b'"buffer":0', b'"buffer":1'),
        (b'"TEXCOORD_0"', b'"TEXCOORD_1"'),
    ]:
        source.write_bytes(raw.replace(old, new, 1))
        with pytest.raises(ValueError, match="GLB"):
            reconstruct(source, out, analysis_only=True)
    source.write_bytes(raw)
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: subprocess.CompletedProcess(cmd, 1))
    with pytest.raises(RuntimeError, match="Blender"):
        reconstruct(source, out, blender=sys.executable)
    assert not out.exists()


def test_publish_transient_handle(tmp_path, monkeypatch):
    from loomesh.workflows.reconstruction import _publish

    folder = tmp_path / "pending"
    folder.mkdir()
    out = tmp_path / "published"
    original = type(folder).rename
    errors = [32]

    def rename(path, target):
        if errors:
            exc = PermissionError()
            exc.winerror = errors.pop()
            raise exc
        return original(path, target)

    monkeypatch.setattr(type(folder), "rename", rename)
    _publish(folder, out)
    assert out.is_dir()
    errors.append(5)
    with pytest.raises(PermissionError):
        _publish(folder, out)
