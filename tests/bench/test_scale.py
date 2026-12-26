"""Cold pipeline, verified cache, read-only input and repeated process resource checks."""

import json
import os
import platform
import statistics
import sys
from dataclasses import replace
from importlib.metadata import version

import numpy as np
import psutil
import pytest

from loomesh import pipeline
from loomesh.io_ply import exclusive, inspect_ply
from loomesh.manifest import read_current
from tools.profile_run import profile
from tools.synthetic import SPOTS, make_pair


def _cli(root, spacing):
    return [
        sys.executable,
        "-I",
        "-m",
        "loomesh.run_pipeline",
        "--artifact-dir",
        str(root),
        "--flatten-ply",
        "--grid-spacing-mm",
        str(spacing),
    ]


def _accuracy(ap, points):
    layout = inspect_ply(ap.flattened_colored_ply)
    assert layout.n_verts == points
    with ap.flattened_colored_ply.open("rb") as stream:
        stream.seek(len(layout.header))
        block = np.fromfile(stream, dtype=layout.dtype, count=48000)
        for _ in range(points // len(block) - 1):
            more = np.fromfile(stream, dtype=layout.dtype, count=len(block))
            np.testing.assert_array_equal(more, block)
    ids = [b * 240 + a for a, b, _ in SPOTS]
    rgb = np.column_stack([block[c][ids] for c in ("red", "green", "blue")])
    color_error = np.max(abs(rgb.astype(float) - [31, 140, 190]))
    height_error = np.max(abs(block["z"][ids] - 0.5))
    assert height_error < 0.05 and color_error <= 1
    return {"max_color_error_u8": float(color_error), "max_stitch_error_mm": float(height_error)}


def _case(tmp_path, repeats, spacing):
    root = tmp_path / f"case-{repeats}-{spacing}"
    make_pair(root, repeats)
    points = 48000 * repeats
    cmd = _cli(root, spacing)
    times = []
    for state in ("cold", "cached"):
        result = profile(cmd, root, root.with_suffix(f".{spacing}-{state}.log"))
        stages = read_current(root)["stages"]
        assert all(r["cached"] == (state == "cached") for r in stages.values())
        assert min(result["peak_tree_bytes"], result["peak_disk_bytes"], result["wall_s"]) > 0
        times.append(
            {
                **result,
                "state": state,
                "points_s": points / result["wall_s"],
                "stage_s": {k: round(v["elapsed_sec"], 4) for k, v in stages.items()},
            }
        )
    ap = pipeline.plan(root).paths
    with np.load(ap.flatten_surface) as f:
        meta = json.loads(str(f["diagnostics_json"]))
        pixels = f["f_full"].size
    with np.load(ap.alignment_result) as a:
        matches = json.loads(str(a["metrics_json"]))["n_patches_raw"]
    return {
        "points": points,
        "grid_pixels": pixels,
        "mm_per_px": spacing,
        "matches": matches,
        "photo_pixels": np.load(ap.dng_feat, mmap_mode="r").size,
        "tps_unknowns": int(np.prod(meta["grid_shape_wh"])),
        "runs": times,
        **_accuracy(ap, points),
    }


def test_scaling_and_peak_memory(tmp_path):
    mode = os.environ.get("LOOMESH_SCALE", "quick")
    repeats = {"quick": 2, "extended": 21, "workstation": 209}[mode]
    system = {
        "python": platform.python_version(),
        "os": platform.system(),
        "cores": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "libraries": {k: version(k) for k in ("numpy", "scipy", "opencv-python", "rawpy")},
        "threads": {
            k: os.getenv(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM")
        },
    }
    print("environment", json.dumps(system))
    samples = []
    for n, spacing in [(1, 0.2), (repeats, 0.2), (1, 0.15)]:
        result = _case(tmp_path, n, spacing)
        samples.append(result)
        print("scale", json.dumps(result, allow_nan=False), flush=True)
    (tmp_path / "scale.json").write_text(
        json.dumps({"environment": system, "samples": samples}, allow_nan=False), encoding="utf8"
    )
    a, b, c = samples
    assert a["grid_pixels"] == b["grid_pixels"] and a["points"] < b["points"]
    assert a["points"] == c["points"] and a["grid_pixels"] < c["grid_pixels"]


def _read_resources(process):
    count = process.num_handles() if os.name == "nt" else process.num_fds()
    return count, process.memory_info().rss


def test_repeat_and_recover(tmp_path):
    root = tmp_path / "recovery"
    make_pair(root)
    task = pipeline.plan(root, targets=["flattened_ply"])
    proc = psutil.Process()
    baseline = pipeline.run(task)
    state = root / ".loomesh"
    before = set((state / "runs").iterdir())
    bad = tmp_path / "invalid.dng"
    bad.write_bytes(b"invalid input")
    broken = pipeline.plan(root, dng=bad, targets=["flattened_ply"])
    with pytest.raises(RuntimeError, match="stage 1"):
        pipeline.run(broken)
    assert read_current(root)["run_id"] == baseline["run_id"]
    assert set((state / "runs").iterdir()) == before
    # The inode must survive release to prevent two writers locking different files.
    with exclusive(state / "writer.lock"):
        assert read_current(root)["run_id"] == baseline["run_id"]
    # Exercise actual memmaps on retry. The subsequent runs measure the warm API.
    recovered = pipeline.run(replace(task, force=True))
    key = task.paths.flattened_colored_ply.relative_to(root).as_posix()
    assert recovered["stages"]["6a"]["outputs"][key] == baseline["stages"]["6a"]["outputs"][key]
    _accuracy(task.paths, 48000)
    readings = []
    for _ in range(8):
        assert all(r["cached"] for r in pipeline.run(task)["stages"].values())
        readings.append(_read_resources(proc))
    handles, rss = map(list, zip(*readings, strict=True))
    for values, budget in ((handles, 4), (rss, 128 * 2**20)):
        assert statistics.median(values[-3:]) - statistics.median(values[1:4]) <= budget
    standalone = profile(_cli(root, 0.15), root, tmp_path / "cli.log")
    assert all(r["cached"] for r in read_current(root)["stages"].values())
    assert not list(root.rglob("*.tmp")) and not list(root.rglob("*.part"))
    assert len(list((state / "runs").iterdir())) == len(before) + 10
    scan = task.paths.raw_ply
    scan.rename(scan.with_suffix(".closed")).rename(scan)
    print("warm API handles/RSS", readings, "CLI", json.dumps(standalone))
