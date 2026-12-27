"""Legacy step 3b command for local refinement and full PLY color mapping."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.options import add_rbf_options
from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.local_alignment import refine_and_colorize
from loomesh.workflows.paths import ArtifactPaths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 3b: Finalize RBF alignment and map colors to full PLY"
    )
    parser.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    parser.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    parser.add_argument("--from-coarse", action="store_true")
    add_rbf_options(parser)
    args = parser.parse_args()
    config = PipelineConfig(rbf_smoothing=args.rbf_smoothing, rbf_max_mm=args.rbf_max_mm)
    paths = ArtifactPaths(args.artifact_dir, ply_path=args.ply)

    refine_and_colorize(paths, config, from_coarse=args.from_coarse)


if __name__ == "__main__":
    main()
