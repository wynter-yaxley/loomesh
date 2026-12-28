"""Joint CPU, memory and geometric guardrails on two isolated synthetic sizes."""

import json
import sys

import numpy as np
from PIL import Image

from tools.profile_run import profile


def _case(folder, side):
    folder.mkdir()
    y, x = np.indices((side, side))
    inside = (abs(x - side // 2) < side * 0.4) & (abs(y - side // 2) < side * 0.4)
    gray = np.where(inside, 90 + 45 * np.cos(y * np.pi / 2), 225).astype("u1")
    source = folder / "photo.png"
    Image.fromarray(gray).convert("RGB").save(source)
    out = folder / "study"
    cmd = [
        sys.executable,
        "-I",
        "-m",
        "loomesh",
        "reconstruct",
        str(source),
        "--method",
        "experimental",
        "--analysis-only",
        "--mm-per-pixel",
        "0.15",
        "--output",
        str(out),
    ]
    cost = profile(cmd, folder, folder / "profile.log")
    report = json.loads((out / "report.json").read_bytes())
    with np.load(out / "stitches.npz") as data:
        off = data["offsets"]
        delta = data["xyz_mm"][off[1:] - 1] - data["xyz_mm"][off[:-1]]
        error = float(np.median(np.degrees(np.arctan2(abs(delta[:, 1]), abs(delta[:, 0])))))
        assert 0 <= error <= 5
        assert report["stitches"] == len(off) - 1 == sum(report["support"].values())
        assert report["support"]["profile"] > 0
    gap = report["contacts"]["clearance"]
    assert 0 <= gap["maximum_mm"] <= gap["total_mm"]
    assert 0 < cost["peak_tree_bytes"] < 2**30 and 0 < cost["wall_s"] < 120
    return {
        "side": side,
        "stitches": report["stitches"],
        "axis_median_deg": error,
        "peak_bytes": cost["peak_tree_bytes"],
        "seconds": cost["wall_s"],
        "support": report["support"],
        "clearance": gap,
    }


def test_stitch_resources(tmp_path):
    rows = [_case(tmp_path / str(size), size) for size in (128, 256)]
    assert rows[1]["stitches"] > rows[0]["stitches"]
    (tmp_path / "stitch-scale.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf8")
