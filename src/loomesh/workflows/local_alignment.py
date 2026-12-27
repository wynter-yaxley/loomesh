"""Refine and colorize the original PLY stream, preserving its vertex order."""

import json

import numpy as np

from loomesh.core.contracts import PipelineConfig
from loomesh.core.io_ply import write_colors
from loomesh.core.registration.local import refine_local_alignment
from loomesh.core.registration.mapping import map_scan_grid_to_image, sample_image
from loomesh.core.registration.matching import (
    ScanFeatures,
    extract_photo_features,
    normalize_scan,
)
from loomesh.workflows.alignment_inputs import load_alignment_inputs, load_srgb
from loomesh.workflows.alignment_preview import render_alignment_preview
from loomesh.workflows.paths import ArtifactPaths


def _write_colors(paths, frame, dng_rgb, dng_feat, alignment, H_ply_to_dng):
    PLY_IN, PLY_OUT = paths.raw_ply, paths.colored_ply
    flow_dx, flow_dy = alignment.dx, alignment.dy
    origin = frame["origin"].astype(np.float64)
    basis = frame["basis"].astype(np.float64)
    u_min = float(frame["u_min"])
    v_max = float(frame["v_max"])
    mm_per_px = float(frame["mm_per_px"])
    inv_res = 1.0 / mm_per_px

    b00, b01, b02 = float(basis[0, 0]), float(basis[0, 1]), float(basis[0, 2])
    b10, b11, b12 = float(basis[1, 0]), float(basis[1, 1]), float(basis[1, 2])
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

    vertex_masks = []
    chunk_size = 500_000
    n_oob = 0
    emb_rgb_sum = np.zeros(3, dtype=np.float64)
    emb_cnt = 0
    bg_rgb_sum = np.zeros(3, dtype=np.float64)
    bg_cnt = 0
    total_rgb_sum = np.zeros(3, dtype=np.float64)

    emb_samples = []
    remaining = 50_000

    def sample_colors(arr):
        nonlocal remaining, n_oob, emb_rgb_sum, emb_cnt, bg_rgb_sum, bg_cnt, total_rgb_sum
        dx = arr["x"].astype(np.float64) - ox
        dy = arr["y"].astype(np.float64) - oy
        dz = arr["z"].astype(np.float64) - oz
        u = dx * b00 + dy * b01 + dz * b02
        v = dx * b10 + dy * b11 + dz * b12
        col = (u - u_min) * inv_res
        row = (v_max - v) * inv_res

        x, y = map_scan_grid_to_image(col, row, flow_dx, flow_dy, H_ply_to_dng)
        rgb, valid = sample_image(dng_rgb, x, y)
        vertex_masks.append(valid)
        n_oob += len(valid) - int(valid.sum())
        total_rgb_sum += rgb.sum(axis=0)
        fval, _ = sample_image(dng_feat, x, y)
        is_emb = fval > 0.55
        is_bg = (fval == 0.0) & valid
        if is_emb.any():
            colors = rgb[is_emb]
            emb_rgb_sum += colors.sum(axis=0)
            emb_cnt += len(colors)
            if remaining:
                sample = colors[:: max(1, len(colors) // 3000)][:remaining].copy()
                emb_samples.append(sample)
                remaining -= len(sample)
        if is_bg.any():
            bg_rgb_sum += rgb[is_bg].sum(axis=0)
            bg_cnt += int(is_bg.sum())
        return rgb

    n_verts = write_colors(PLY_IN, PLY_OUT, sample_colors, chunk_size=chunk_size)

    print(
        f"[PLY Verify] Invalid vertices: {n_oob:,} / {n_verts:,} ({100.0 * n_oob / n_verts:.4f}%)",
        flush=True,
    )
    print(
        f"  Mean RGB valid   : {np.round(total_rgb_sum / max(n_verts - n_oob, 1), 2).tolist()}",
        flush=True,
    )
    print(
        f"  Mean RGB white cloth: {np.round(bg_rgb_sum / max(bg_cnt, 1), 2).tolist()} (n={bg_cnt:,})",
        flush=True,
    )
    print(
        f"  Mean RGB embroidery : {np.round(emb_rgb_sum / max(emb_cnt, 1), 2).tolist()} (n={emb_cnt:,})",
        flush=True,
    )

    if emb_samples:
        es = np.vstack(emb_samples)
        print(
            f"  Emb RGB p10/p50/p90 : p10={np.percentile(es, 10, axis=0).round(1).tolist()} p50={np.percentile(es, 50, axis=0).round(1).tolist()} p90={np.percentile(es, 90, axis=0).round(1).tolist()}",
            flush=True,
        )
    alignment.metrics.update(
        invalid_vertices=n_oob, valid_fraction=1 - n_oob / n_verts, invalid_color="zero"
    )
    return np.concatenate(vertex_masks)


def _save_alignment(path, al, H, alignment, vertex_valid):
    np.savez_compressed(
        path,
        H_ply_to_dng=H,
        H_init=al["H_init"].astype(np.float64),
        vertex_valid=vertex_valid,
        flow_dx=alignment.dx,
        flow_dy=alignment.dy,
        chosen_mode=np.array(alignment.metrics["mode"]),
        coarse_best_combo=al["coarse_best_combo"],
        coarse_flip=al["coarse_flip"],
        coarse_angle_deg=al["coarse_angle_deg"],
        coarse_scale=al["coarse_scale"],
        coarse_top3_ncc=al["coarse_top3_ncc"],
        metrics_json=np.array(json.dumps(alignment.metrics)),
    )


def refine_and_colorize(paths: ArtifactPaths, config: PipelineConfig, *, from_coarse: bool) -> None:
    """Re-check the global transform before applying the accepted field to each vertex."""
    paths.ensure_dirs()
    with np.load(paths.coarse_alignment if from_coarse else paths.alignment_result) as archive:
        al = {k: archive[k] for k in archive.files if k.startswith(("H_", "coarse_", "metrics_"))}
    H = al["H_ply_to_dng"].astype(np.float64)
    coarse = json.loads(str(al["metrics_json"]))
    scores = al["coarse_top3_ncc"]
    gap = float(scores[0] - scores[1]) if len(scores) >= 2 else 0.0
    bgr = load_srgb(paths)
    response, normals, height, interior = load_alignment_inputs(paths)
    scan = ScanFeatures(normalize_scan(normals, interior), interior, height, normals)
    with np.load(paths.ply_frame) as frame:
        spacing = float(frame["mm_per_px"])
        photo = extract_photo_features(response, sigma=2.0)
        alignment = refine_local_alignment(
            scan, photo, H, coarse.get("gap", gap), config.rbf_smoothing, config.rbf_max_mm / spacing
        )
        print("[Alignment]", alignment.metrics, flush=True)
        render_alignment_preview(paths, scan, bgr, H, alignment, spacing)
        vertex_valid = _write_colors(
            paths, frame, np.ascontiguousarray(bgr[..., ::-1]), response, alignment, H
        )
    _save_alignment(paths.alignment_result, al, H, alignment, vertex_valid)
