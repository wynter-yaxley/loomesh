"""Profile a cold and cached CLI pair. No timing of input synthesis or accuracy checks."""

import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from loomesh.core.files import digest
from loomesh.core.io_ply import inspect_ply
from loomesh.workflows.manifest import read_current
from loomesh.workflows.paths import ArtifactPaths

from .profile_run import profile
from .synthetic import SPOTS, make_pair

STAGES = {"1", "2", "3a", "3b", "5a", "6a", "5c", "6c", "display"}
FLAGS = [
    "--assets",
    "--flatten",
    "--glb-backend",
    "python",
    "--denoise-cloth",
    "--deshadow",
    "--grid-spacing-mm",
    "0.15",
]


def accuracy(ap: ArtifactPaths, points: int) -> dict:
    """Check every duplicate scan block, plus known interior summit colors and heights."""
    path = ap.flattened_colored_ply
    layout = inspect_ply(path)
    if layout.n_verts != points or points < 48000 or points % 48000:
        raise ValueError("incorrect vertex count")
    with path.open("rb") as stream:
        stream.seek(len(layout.header))
        block = np.fromfile(stream, dtype=layout.dtype, count=48000)
        for _ in range(points // len(block) - 1):
            more = np.fromfile(stream, dtype=layout.dtype, count=len(block))
            np.testing.assert_array_equal(more, block)
    ids = [b * 240 + a for a, b, _ in SPOTS]
    rgb = np.column_stack([block[c][ids] for c in ("red", "green", "blue")])
    color = float(np.max(abs(rgb.astype(float) - [31, 140, 190])))
    height = float(np.max(abs(block["z"][ids] - 0.5)))
    if not (0 <= height < 0.05 and 0 <= color <= 1):
        raise ValueError("incorrect synthetic height or color")
    return {"max_color_error_u8": color, "max_stitch_error_mm": height}


def _run(root, log, points, cached):
    cmd = [sys.executable, "-I", "-m", "loomesh", "--artifact-dir", str(root), *FLAGS]
    result = profile(cmd, root, log)
    stages = read_current(root)["stages"]
    if set(stages) != STAGES or any(stage["cached"] is not cached for stage in stages.values()):
        raise ValueError("incomplete run or mixed cache state")
    result.update(
        cached=cached,
        points_s=points / result["wall_s"],
        stage_s={k: s["elapsed_sec"] for k, s in stages.items()},
    )
    return result


def _web(files):
    viewer = Path(__file__).with_name("webgl.cjs")
    data = json.loads(subprocess.check_output(["node", str(viewer), *files], timeout=180))
    for row, path in zip(data["results"], files, strict=True):
        if row["bytes"] != path.stat().st_size or row["triangles"] <= 0:
            raise ValueError("browser loaded wrong asset")
        for metric in ("decode_ms", "first_frame_ms"):
            if not 0 <= row[metric] < math.inf:
                raise ValueError("invalid browser timing")
    return data


def validate_pair(pair: dict) -> None:
    json.dumps(pair, allow_nan=False)
    for state in ("cold", "cached"):
        run = pair[state]
        if run["cached"] is not (state == "cached") or run["return_code"] != 0:
            raise ValueError("unexpected state")
        if set(run["stage_s"]) != STAGES or min(run["stage_s"].values()) < 0:
            raise ValueError("invalid stages")
        if min(run[k] for k in ("peak_tree_bytes", "peak_disk_bytes", "wall_s", "points_s")) <= 0:
            raise ValueError("invalid resource result")
        if not math.isclose(run["wall_s"] * run["points_s"], pair["points"]):
            raise ValueError("inconsistent throughput")
    if set(pair["glb_bytes"]) != {"regular", "flat"} or min(pair["glb_bytes"].values()) <= 0:
        raise ValueError("missing asset")
    if not (0 <= pair["max_stitch_error_mm"] < 0.05 and 0 <= pair["max_color_error_u8"] <= 1):
        raise ValueError("accuracy budget")


def measure_pair(parent: Path, repeats: int, *, browser: bool = False) -> dict:
    with TemporaryDirectory(dir=parent) as temp:
        root = Path(temp) / "case"
        make_pair(root, repeats)
        ap = ArtifactPaths(root)
        points = 48000 * repeats
        inputs = [ap.raw_ply, ap.raw_dng]
        originals = [digest(p) for p in inputs]
        cold = _run(root, root.with_suffix(".cold.log"), points, False)
        cached = _run(root, root.with_suffix(".cached.log"), points, True)
        if originals != [digest(p) for p in inputs]:
            raise ValueError("changed inputs")
        files = {"regular": ap.web_glb, "flat": ap.web_flat_glb}
        with np.load(ap.flatten_surface) as surface:
            grid = surface["f_full"].size
        result = {
            "points": points,
            "inputs": originals,
            "grid_pixels": grid,
            "cold": cold,
            "cached": cached,
            "glb_bytes": {k: p.stat().st_size for k, p in files.items()},
            **accuracy(ap, points),
        }
        if browser:
            result["webgl"] = _web(list(files.values()))
        validate_pair(result)
        return result
