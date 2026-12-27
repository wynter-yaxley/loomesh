"""Read and validate the shared photo and scan inputs for both registration stages."""

import numpy as np

from loomesh.core.registration.matching import scan_interior
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.textures import read_bgr


def load_alignment_inputs(paths: ArtifactPaths) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    response = np.load(paths.dng_feat).astype(np.float32)
    with np.load(paths.ply_maps) as maps, np.load(paths.ply_frame) as frame:
        normals = maps["normal_hf"].astype(np.float32)
        height = maps["height_hp"].astype(np.float32)
        interior = scan_interior(maps["inner_mask"].astype(bool), response, float(frame["mm_per_px"]))
    return response, normals, height, interior


def load_srgb(paths: ArtifactPaths) -> np.ndarray:
    try:
        return read_bgr(paths.dng_srgb)
    except (OSError, ValueError) as error:
        raise ValueError("Cannot read the sRGB photograph") from error
