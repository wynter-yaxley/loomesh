"""Compatibility entry point for scientific cloth flattening and optional assets."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.options import add_flatten_options
from loomesh.core.assets.mesh import HEIGHT_PRE_SIGMA_PX, MESH_STEP
from loomesh.core.contracts import PipelineConfig
from loomesh.core.filters import masked_gaussian_filter as norm_gaussian_filter
from loomesh.core.surface.cloth import (
    EMB_THRESH,
    GAP_EMB_THRESH,
    TPS_LAM1,
    build_tps_operators,
    downsample_weighted,
)
from loomesh.core.surface.cloth import iter_cloth_surface_fits as fit_surfaces
from loomesh.core.surface.cloth import select_cloth_anchors as cloth_anchors
from loomesh.workflows.flatten_cloth import flatten_surface
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_assets import CHUNK_SIZE

TPS_STEP = 8

__all__ = [
    "CHUNK_SIZE",
    "EMB_THRESH",
    "GAP_EMB_THRESH",
    "HEIGHT_PRE_SIGMA_PX",
    "MESH_STEP",
    "TPS_LAM1",
    "TPS_STEP",
    "build_tps_operators",
    "cloth_anchors",
    "downsample_weighted",
    "fit_surfaces",
    "main",
    "norm_gaussian_filter",
]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 6a: Flatten macro cloth wrinkles and build flat PBR assets"
    )
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, help="Original scan used for naming")
    p.add_argument("--ply-only", action="store_true", help="Skip mesh and texture construction")
    add_flatten_options(p)
    args = p.parse_args()
    config = PipelineConfig(args.lam2, tuple(args.lam2_sweep))
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    flatten_surface(ap, config, ply_only=args.ply_only)


if __name__ == "__main__":
    main()
