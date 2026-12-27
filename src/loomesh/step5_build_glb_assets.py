"""Compatibility entry point for producing UV textures and an upright regular mesh."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_assets import bake_surface_assets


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
