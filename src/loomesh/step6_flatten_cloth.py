"""Compatibility entry point for scientific cloth flattening and optional assets."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.options import add_flatten_options
from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.flatten_cloth import flatten_surface
from loomesh.workflows.paths import ArtifactPaths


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
