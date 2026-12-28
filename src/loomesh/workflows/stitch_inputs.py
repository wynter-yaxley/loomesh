"""Read observations without changing any acquisition or fusion artifacts."""

import hashlib
from pathlib import Path

import numpy as np

from loomesh.core.files import digest
from loomesh.core.io_ply import vertex_layout
from loomesh.core.registration.mapping import map_scan_grid_to_image, sample_photo_grid
from loomesh.core.scan import estimate_scan_frame, extract_relief_features, rasterize_scan
from loomesh.core.stitches.chart import lowpass, metric_grid, read_chart
from loomesh.core.stitches.model import PITCH, Chart
from loomesh.workflows.aligned_scan import prepare_aligned_scan
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.textures import read_bgr


def _photo_scale(dx, dy, transform):
    # Estimate the photo footprint of a scan cell across the registered field.
    h, w = dx.shape
    y, x = np.mgrid[0 : h - 1 : 32j, 0 : w - 1 : 32j]
    x = np.minimum(x, w - 2)
    y = np.minimum(y, h - 2)

    def project(i, j):
        return np.stack(map_scan_grid_to_image(x + i, y + j, dx, dy, transform), -1)

    center = project(0, 0)
    jac = np.stack([project(1, 0) - center, project(0, 1) - center], -1)
    lengths = np.linalg.norm(jac, axis=-1)
    return np.nanmax(lengths, axis=(0, 1)), float(np.nanmedian(lengths))


def _aligned(ap: ArtifactPaths) -> Chart:
    scan, dx, dy = prepare_aligned_scan(ap)
    with np.load(ap.flatten_surface) as fit:
        base = fit["f_full"]
    if base.shape != scan.height_mm.shape:
        raise ValueError("Inconsistent cloth fit dimensions")
    ratios, scale = _photo_scale(dx, dy, scan.scan_to_image)
    photo = lowpass(read_bgr(ap.dng_srgb), ratios)
    bgr, seen = sample_photo_grid(photo, dx, dy, scan.scan_to_image, base.shape)
    paths = [
        ap.ply_frame,
        ap.ply_maps,
        ap.alignment_result,
        ap.dng_feat,
        ap.dng_srgb,
        ap.flatten_surface,
    ]
    sha = hashlib.sha256("".join(map(digest, paths)).encode()).hexdigest()
    chart = metric_grid(
        bgr,
        scan.height_mm - base,
        scan.observed & seen,
        scan.response,
        float(scan.frame["mm_per_px"]),
        sha,
    )
    chart.photo_pitch_mm = float(scan.frame["mm_per_px"]) / scale
    return chart


def observations(source: Path, method: str, scale: float | None) -> Chart:
    """Read registered artifacts, a metric GLB, rectified photo or an oriented scan."""
    kind = source.suffix.lower()
    if method not in ("classic", "evidence") or (method == "classic" and kind != ".glb"):
        raise ValueError("Use classic with GLB or choose evidence")
    if kind == ".png":
        if scale is None:
            raise ValueError("Supply --mm-per-pixel for PNG")
        image = read_bgr(source)
        border = np.vstack((image[0], image[-1], image[:, 0], image[:, -1]))
        deviation = np.linalg.norm(image - np.median(border, axis=0).astype("f4"), axis=2)
        response = np.clip((deviation - 15) / 55, 0, 1)
        sha = hashlib.sha256(f"{digest(source)}@{float(scale).hex()}".encode()).hexdigest()
        return metric_grid(image, None, np.ones(response.shape, bool), response, scale, sha)
    if scale is not None:
        raise ValueError("Only PNG accepts --mm-per-pixel")
    if kind == ".glb":
        return read_chart(source, antialias=method != "classic")
    if kind == ".ply":
        n, dtype, offset = vertex_layout(source)
        points = np.memmap(source, dtype, mode="r", offset=offset, shape=(n,))
        frame = estimate_scan_frame(points, PITCH)
        grid = rasterize_scan(points, frame)
        relief = extract_relief_features(grid, PITCH, PITCH)
        return metric_grid(
            None,
            relief.height_hp,
            grid.measured_mask & grid.valid_mask,
            relief.response,
            PITCH,
            digest(source),
        )
    if source.is_dir():
        return _aligned(ArtifactPaths(source))
    raise ValueError("Expected GLB, PNG, PLY or an aligned artifact directory")
