"""Legacy step 3a command for global scan-to-image alignment."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.workflows.global_alignment import estimate_global_alignment
from loomesh.workflows.paths import ArtifactPaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3a: estimate global scan-to-image alignment")
    parser.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    parser.add_argument("--coarse-only", action="store_true")
    args = parser.parse_args()
    estimate_global_alignment(ArtifactPaths(args.artifact_dir), coarse_only=args.coarse_only)


if __name__ == "__main__":
    main()
