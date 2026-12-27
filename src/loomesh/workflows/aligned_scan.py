"""Read scan and photo evidence in one coordinate system."""

from dataclasses import dataclass

import numpy as np

from loomesh.core.registration.mapping import sample_photo, selected_flow
from loomesh.workflows.paths import ArtifactPaths


@dataclass(frozen=True)
class AlignedScan:
    frame: dict
    height_mm: np.ndarray
    valid: np.ndarray
    inner: np.ndarray
    scan_to_image: np.ndarray
    response: np.ndarray
    photo_valid: np.ndarray


def prepare_aligned_scan(ap: ArtifactPaths) -> tuple[AlignedScan, np.ndarray, np.ndarray]:
    """Return aligned measurements and the selected flow for optional color sampling."""
    with np.load(ap.ply_frame) as archive:
        frame = dict(archive)
    with np.load(ap.ply_maps) as maps:
        height = maps["height_map"].astype(np.float32)
        valid = maps["valid_mask"].astype(bool)
        inner = maps["inner_mask"].astype(bool)
    if height.shape != (int(frame["grid_h"]), int(frame["grid_w"])):
        raise ValueError("Unexpected shape for input data")
    with np.load(ap.alignment_result) as alignment:
        transform = alignment["H_ply_to_dng"].astype(np.float64)
        dx, dy = selected_flow(alignment, height.shape)
    photo = np.load(ap.dng_feat).astype(np.float32)
    row, col = np.indices(height.shape, dtype=np.float32)
    response, measured = sample_photo(photo, col, row, dx, dy, transform)
    return AlignedScan(frame, height, valid, inner, transform, response, measured), dx, dy
