"""Estimate the scan-to-photo transform and save v1 global alignment records."""

import json

import numpy as np

from loomesh.core.registration.homography import estimate_compact_alignment
from loomesh.core.registration.matching import (
    ScanFeatures,
    extract_photo_features,
    normalize_scan,
)
from loomesh.core.registration.refinement import refine_homography_ecc
from loomesh.core.registration.search import estimate_coarse_alignment
from loomesh.workflows.alignment_inputs import load_alignment_inputs, load_srgb
from loomesh.workflows.paths import ArtifactPaths


def _compact_diagnostics(initial, quality):
    score = quality["correlation"]
    return {
        "coarse_best_combo": "positive_relief",
        "coarse_flip": quality["handedness"] < 0,
        "coarse_angle_deg": np.degrees(np.arctan2(initial[1, 0], initial[0, 0])),
        "coarse_scale": np.sqrt(abs(np.linalg.det(initial))),
        "coarse_ncc_scores": [score, score - quality["gap"]],
    }


def estimate_global_alignment(paths: ArtifactPaths, *, coarse_only: bool) -> None:
    """Run the compact or large-grid estimator, leaving the local decision to stage 3b."""
    paths.ensure_dirs()
    response, normals, height, interior = load_alignment_inputs(paths)
    preview = None
    if max(normals.shape) <= 768:
        H, initial, metrics = estimate_compact_alignment(np.where(interior, height, 0), response)
        diagnostics = _compact_diagnostics(initial, metrics)
    else:
        scan = ScanFeatures(normalize_scan(normals, interior), interior, height, normals)
        photo = extract_photo_features(response, sigma=2.5)
        initial, coarse, diagnostics = estimate_coarse_alignment(scan, photo)
        H, quality = refine_homography_ecc(scan, photo, coarse, initial, diagnostics)
        metrics = quality
        diagnostics.pop("gap")
        if not coarse_only:
            from loomesh.core.registration.diagnostics import compare_diagnostic_flow

            scores, images = compare_diagnostic_flow(scan, photo, load_srgb(paths), H)
            metrics.update(scores)
            preview = scan, images

    # Both estimators publish the same score vector. Diagnostic flow never colors a surface.
    zeros = np.zeros_like(normals)
    np.savez_compressed(
        paths.coarse_alignment if coarse_only else paths.alignment_result,
        H_ply_to_dng=H,
        H_init=initial,
        flow_dx=zeros,
        flow_dy=zeros,
        chosen_mode="homog",
        **diagnostics,
        metrics_json=json.dumps(metrics),
    )
    if not coarse_only and preview is not None:
        from loomesh.workflows.alignment_preview import render_coarse_preview

        render_coarse_preview(paths.align_check, *preview, metrics)
