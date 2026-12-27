"""Prepare the scan frame, relief maps and projection diagnostics."""

import argparse
from pathlib import Path

from loomesh.applications.options import add_projection_options
from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.prepare_scan import prepare_scan


def main() -> None:
    p = argparse.ArgumentParser(description="Build PLY canonical local frame and relief feature maps")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    add_projection_options(p)
    args = p.parse_args()
    cfg = PipelineConfig(grid_spacing_mm=args.grid_spacing_mm, pre_sigma_mm=args.pre_sigma_mm)
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    prepare_scan(ap, cfg)


if __name__ == "__main__":
    main()
