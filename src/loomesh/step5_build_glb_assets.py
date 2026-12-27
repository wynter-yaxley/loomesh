"""Compatibility entry point for producing UV textures and an upright regular mesh."""

import argparse
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.core.assets.mesh import HEIGHT_PRE_SIGMA_PX, MESH_STEP
from loomesh.core.assets.textures import (
    ALBEDO_SCALE,
    ROUGH_CLOTH,
    ROUGH_SILK,
    ROUGH_SMOOTH_SIGMA_PX,
    dilate_outside_mask_rgb,
)
from loomesh.core.filters import masked_gaussian_filter as norm_gaussian_filter
from loomesh.core.surface.cloth import EMB_THRESH
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_assets import CHUNK_SIZE, bake_surface_assets, read_scan_normals

__all__ = [
    "ALBEDO_SCALE",
    "CHUNK_SIZE",
    "EMB_THRESH",
    "HEIGHT_PRE_SIGMA_PX",
    "MESH_STEP",
    "ROUGH_CLOTH",
    "ROUGH_SILK",
    "ROUGH_SMOOTH_SIGMA_PX",
    "aggregate_high_res_normals",
    "dilate_outside_mask_rgb",
    "main",
    "norm_gaussian_filter",
]


def aggregate_high_res_normals(
    PLY_PATH: Path, frame: dict, grid_h: int, grid_w: int
) -> tuple[np.ndarray, np.ndarray]:
    result = read_scan_normals(PLY_PATH, frame, grid_h, grid_w)
    return result.vectors, result.valid


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 5a: Build high-res PBR textures and regular mesh for GLB"
    )
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    p.add_argument("--textures-only", action="store_true")
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    bake_surface_assets(ap, textures_only=args.textures_only)


if __name__ == "__main__":
    main()
