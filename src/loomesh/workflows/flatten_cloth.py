"""Fit the cloth, stream a corrected scan and save its fitted field."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass

import cv2
import numpy as np

from loomesh.core.contracts import PipelineConfig
from loomesh.core.io_ply import atomic_output, inspect_ply
from loomesh.core.raster import CHUNK_SIZE, ScanAccumulator
from loomesh.core.surface.cloth import (
    EMB_THRESH,
    iter_cloth_surface_fits,
    select_cloth_anchors,
)
from loomesh.core.surface.flattening import ClothField, differentiate_cloth, flatten_vertices
from loomesh.workflows.aligned_scan import AlignedScan, prepare_aligned_scan
from loomesh.workflows.paths import ArtifactPaths


@dataclass(frozen=True)
class ClothFit:
    field: ClothField
    anchors: np.ndarray
    motif: np.ndarray
    support: dict
    chosen: dict
    sweep: list[dict]


def _relief_stats(values, levels):
    if values.size == 0:
        return None, []
    return round(float(values.mean()), 4), [round(float(x), 4) for x in np.percentile(values, levels)]


def _sweep_record(hf, anchors, regions, elapsed, fit):
    cf = hf[anchors]
    cp = np.percentile(cf, [1, 99])
    record = {
        **fit,
        "solve_sec": round(elapsed, 2),
        "cloth_std_mm": round(float(cf.std()), 5),
        "cloth_p99_p1_mm": round(float(cp[1] - cp[0]), 5),
    }
    for name, mask in regions.items():
        avg, levels = _relief_stats(hf[mask], [10, 50, 90, 95])
        record[name + "_mean_mm"] = avg
        record[name + "_p10_50_90_95_mm"] = levels
    return record


def _fit_cloth(scan, normal_hf, config):
    spacing = float(scan.frame["mm_per_px"])
    anchors, support = select_cloth_anchors(
        scan.response, scan.valid & scan.photo_valid, normal_hf, spacing
    )
    embroidery = scan.valid & (scan.response > 0.35)
    dense = scan.valid & (scan.response > 0.55)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        embroidery.astype(np.uint8), connectivity=8
    )
    motif = embroidery
    if count > 1:
        motif = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    regions = {"emb35": embroidery, "emb55": dense, "motif": motif}
    sweep = []
    selected = None
    started = time.perf_counter()
    for surface, fit in iter_cloth_surface_fits(scan.height_mm, anchors, spacing, config.candidates):
        elapsed = time.perf_counter() - started
        rec = _sweep_record(scan.height_mm - surface, anchors, regions, elapsed, fit)
        sweep.append(rec)
        print(
            f"  lam2={fit['lam2']:.2f} | cloth std={rec['cloth_std_mm']:.5f} mm | embroidery mean={rec['emb35_mean_mm']} mm",
            flush=True,
        )
        if fit["lam2"] == config.lam2:
            selected = surface, fit
        started = time.perf_counter()
    if selected is None or not np.isfinite(selected[0]).all():
        raise ValueError("Invalid fitted TPS surface")
    return ClothFit(
        differentiate_cloth(selected[0], spacing), anchors, motif, support, selected[1], sweep
    )


def _write_flattened_scan(ap, scan, fit, *, bake):
    """Copy every non-geometry field and the full face/tail block unchanged."""
    source = ap.colored_ply
    target = ap.flattened_colored_ply
    layout = inspect_ply(source)
    grid = ScanAccumulator(scan.height_mm.shape) if bake else None
    vertices = np.memmap(
        source, dtype=layout.dtype, mode="r", offset=len(layout.header), shape=(layout.n_verts,)
    )
    with atomic_output(source, target) as staged:
        with staged.open("wb") as output:
            output.write(layout.header)
            for start in range(0, layout.n_verts, CHUNK_SIZE):
                chunk, samples = flatten_vertices(
                    vertices[start : start + CHUNK_SIZE], scan.frame, fit.field
                )
                output.write(chunk.tobytes())
                if grid is not None:
                    grid.add(*samples)
                del chunk, samples
            with source.open("rb") as original:
                original.seek(layout.tail)
                shutil.copyfileobj(original, output, length=64 * 1024 * 1024)
        if staged.stat().st_size != source.stat().st_size:
            raise ValueError("Flattened PLY size mismatch")
    print(f"[PLY] Wrote {target} ({layout.n_verts:,} vertices)", flush=True)
    return grid


def _save_field(ap, scan, fit):
    np.savez_compressed(
        ap.flatten_surface,
        f_full=fit.field.height_mm,
        fu=fit.field.du,
        fv=fit.field.dv,
        cloth_fit_mask=fit.anchors,
        emb_mask=scan.response > EMB_THRESH,
        photo_valid=scan.photo_valid,
        diagnostics_json=json.dumps({**fit.support, **fit.chosen, "sweep": fit.sweep}, allow_nan=False),
    )


def flatten_scan(
    ap: ArtifactPaths, config: PipelineConfig, *, collect_normals: bool = False
) -> tuple[AlignedScan, ClothFit, ScanAccumulator | None]:
    """Apply the selected base cloth fit, preserving scan topology and vertex order."""
    started = time.perf_counter()
    scan = prepare_aligned_scan(ap)[0]
    basis = scan.frame["basis"].astype(np.float64)
    error = float(np.max(np.abs(basis @ basis.T - np.eye(3))))
    if not error < 1e-6:
        raise ValueError(f"basis not orthonormal: {error}")
    if collect_normals and not (scan.valid & (scan.response > 0.55)).any():
        raise ValueError("insufficient embroidery support for normal verification")
    with np.load(ap.ply_maps) as archive:
        fit = _fit_cloth(scan, archive["normal_hf"].astype(np.float32), config)
    print(f"[TPS] chosen lam2={config.lam2}", flush=True)
    normals = _write_flattened_scan(ap, scan, fit, bake=collect_normals)
    _save_field(ap, scan, fit)
    print(f"[Flatten] Completed in {time.perf_counter() - started:.2f}s", flush=True)
    return scan, fit, normals
