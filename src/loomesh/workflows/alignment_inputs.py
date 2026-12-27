"""Read and validate the shared photo and scan inputs for both registration stages."""

import cv2
import numpy as np

from loomesh.core.registration.matching import scan_interior
from loomesh.workflows.paths import ArtifactPaths


def load_alignment_inputs(paths: ArtifactPaths) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    response = np.load(paths.dng_feat).astype(np.float32)
    with np.load(paths.ply_maps) as maps, np.load(paths.ply_frame) as frame:
        normals = maps["normal_hf"].astype(np.float32)
        height = maps["height_hp"].astype(np.float32)
        interior = scan_interior(maps["inner_mask"].astype(bool), response, float(frame["mm_per_px"]))
    return response, normals, height, interior


def load_srgb(paths: ArtifactPaths) -> np.ndarray:
    bgr = cv2.imread(str(paths.dng_srgb))
    if bgr is None:
        raise ValueError("Cannot read the sRGB photograph")
    return bgr
