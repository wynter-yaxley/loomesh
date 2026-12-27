"""Repeat a bounded synthetic workload. Use a fresh interpreter for timings."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import psutil

from loomesh.core.assets.textures import bake_albedo
from loomesh.core.geometry import pca_frame
from loomesh.core.io_ply import inspect_ply, write_colors
from loomesh.core.registration.mapping import bilinear_sample_f32
from loomesh.core.scan import ScanFrame, rasterize_scan


def _peak(process):
    if os.name == "nt":
        return process.memory_info().peak_wset
    import resource
    import sys

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb if sys.platform == "darwin" else kb * 1024


def _work(folder, size):
    rows, cols = np.indices((size, size), dtype=np.float64)
    points = np.column_stack((cols.ravel(), rows.ravel(), np.zeros(rows.size)))
    normals = np.broadcast_to([0.0, 0.0, 1.0], points.shape)
    origin, basis, _ = pca_frame(points, normals)
    recovered = ((points - origin) @ basis.T) @ basis + origin
    error = float(np.max(np.abs(points - recovered)))
    grid = (rows + 2 * cols).astype("f4")
    got = bilinear_sample_f32(grid, cols[:-1, :-1] + 0.25, rows[:-1, :-1] + 0.5)
    np.testing.assert_allclose(got, grid[:-1, :-1] + 1, rtol=0, atol=1e-5)
    src, dst = folder / "scan.ply", folder / "out.ply"
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
    header += "".join(f"property float {field}\n" for field in ("x", "y", "z", "nx", "ny", "nz"))
    src.write_bytes(
        (header + "end_header\n").encode() + np.hstack((points, normals)).astype("<f4").tobytes()
    )
    n = write_colors(src, dst, lambda block: np.full((len(block), 3), 127, dtype="u1"), chunk_size=8192)
    if n != len(points) or dst.stat().st_size <= src.stat().st_size:
        raise ValueError("wrong PLY output size")
    return error, sum(f.stat().st_size for f in folder.iterdir())


def measure(parent, size=128, repeats=4):
    process = psutil.Process()
    handles = process.num_handles if os.name == "nt" else process.num_fds
    with TemporaryDirectory(dir=parent) as directory:
        root = Path(directory)
        with TemporaryDirectory(dir=root) as warmup:
            _work(Path(warmup), size)
        initial, start_handles = process.memory_info().rss, handles()
        cpu, start = process_time(), perf_counter()
        peak_disk, error = 0, 0.0
        for _ in range(repeats):
            with TemporaryDirectory(dir=root) as case:
                diff, disk = _work(Path(case), size)
                peak_disk, error = max(disk, peak_disk), max(error, diff)
        result = {
            "points": size**2,
            "repeats": repeats,
            "cpu_s": process_time() - cpu,
            "wall_s": perf_counter() - start,
            "peak_rss_bytes": _peak(process),
            "rss_delta_bytes": process.memory_info().rss - initial,
            "handle_delta": handles() - start_handles,
            "peak_disk_bytes": peak_disk,
            "max_error_mm": error,
        }
        if any(root.iterdir()):
            raise RuntimeError("temporary output leaked")
    validate(result)
    return result


def validate(result):
    if not all(math.isfinite(v) for v in result.values()) or result["max_error_mm"] > 1e-9:
        raise ValueError("invalid benchmark result")
    if result["handle_delta"] > 4 or result["rss_delta_bytes"] > 128 * 2**20:
        raise RuntimeError("resource growth exceeded the smoke budget")


def _grid_file(path, side):
    """One distinct sample per cell, two CCW triangles per quad."""
    y, x = np.indices((side, side), dtype=np.float32)
    vertices = np.zeros((side, side, 6), "<f4")
    vertices[..., 0], vertices[..., 1], vertices[..., 5] = x, -y, 1
    corners = np.arange(side * side, dtype="<i4").reshape(side, side)[:-1, :-1].ravel()
    faces = np.empty((corners.size, 2), dtype=[("count", "u1"), ("vertices", "<i4", 3)])
    faces["count"] = 3
    faces["vertices"] = corners[:, None, None] + np.array([[0, side, 1], [1, side, side + 1]], "<i4")
    with path.open("wb") as stream:
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {x.size}\n"
        header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
        header += f"element face {faces.size}\nproperty list uchar int vertex_indices\nend_header\n"
        stream.write(header.encode())
        vertices.tofile(stream)
        faces.tofile(stream)
    return faces.size


def dense_surface(folder, side):
    """Separately exercise large grids, full face tails and texture tiles outside frozen v1."""
    src, dst = folder / "dense.ply", folder / "colored.ply"
    triangles = _grid_file(src, side)
    start = perf_counter()
    layout = inspect_ply(src)
    inspected = perf_counter()
    frame = ScanFrame(np.zeros(3), np.eye(3), np.ones(3), 0, side - 1, 1 - side, 0, 0, 0, 1, np.zeros(2))
    points = np.memmap(src, layout.dtype, "r", len(layout.header), shape=(layout.n_verts,))
    grid = rasterize_scan(points, frame)
    projected = perf_counter()
    if not grid.valid_mask.all() or grid.height_mm.any() or grid.normal_u.any() or grid.normal_v.any():
        raise ValueError("changed plane geometry or boundary support")
    write_colors(src, dst, lambda chunk: np.full((len(chunk), 3), 127, "u1"))
    output = inspect_ply(dst)
    if grid.measured_count != side**2 or output.n_faces != triangles:
        raise ValueError("dropped vertices or faces")
    with src.open("rb") as before, dst.open("rb") as after:
        before.seek(layout.tail)
        after.seek(output.tail)
        while block := before.read(1 << 20):
            if block != after.read(len(block)):
                raise ValueError("changed face indices")
    verified = perf_counter()
    photo = np.full((side, side, 3), 127, "u1")
    zero = np.zeros((side, side), "f4")
    texture, valid, measured = bake_albedo(photo, grid.valid_mask, zero, zero, np.eye(3))
    if not np.all(texture[valid & measured] == 127) or not measured[1:-1, 1:-1].all():
        raise ValueError("invalid texture sample")
    return {
        "points": side**2,
        "triangles": triangles,
        "grid_pixels": grid.valid_mask.size,
        "texture_pixels": measured.size,
        "inspect_s": inspected - start,
        "rasterize_s": projected - inspected,
        "color_and_verify_s": verified - projected,
        "texture_and_verify_s": perf_counter() - verified,
        "wall_s": perf_counter() - start,
        "process_peak_bytes": _peak(psutil.Process()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--workstation", action="store_true", help="Run 10,240,000 distinct vertices")
    args = parser.parse_args()
    report = measure(None, size=512 if args.extended else 256, repeats=10 if args.extended else 4)
    with TemporaryDirectory() as tmp:
        report["dense_surface"] = dense_surface(
            Path(tmp), 3200 if args.workstation else (1024 if args.extended else 512)
        )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
