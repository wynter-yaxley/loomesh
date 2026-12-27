"""Flatten the cloth and optionally build display assets."""

import argparse
import time
from pathlib import Path

from loomesh.applications.options import add_flatten_options
from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.flatten_cloth import flatten_scan
from loomesh.workflows.paths import ArtifactPaths


def main() -> None:
    p = argparse.ArgumentParser(description="Flatten macro cloth wrinkles and build flat PBR assets")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, help="Original scan used for naming")
    p.add_argument("--ply-only", action="store_true", help="Skip mesh and texture construction")
    add_flatten_options(p)
    args = p.parse_args()
    config = PipelineConfig(args.lam2, tuple(args.lam2_sweep))
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    started = time.perf_counter()
    scan, fit, grid = flatten_scan(ap, config, collect_normals=not args.ply_only)
    if grid is not None:
        from loomesh.workflows.flat_assets import bake_flat_assets

        bake_flat_assets(ap, scan, fit, grid, started)


if __name__ == "__main__":
    main()
