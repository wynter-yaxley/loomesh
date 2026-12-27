"""Step 1: Decode DNG and prepare the image features used by registration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.prepare_photo import prepare_photo


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 1: Decode DNG to flat-field sRGB and extract feature map"
    )
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--dng", type=Path, default=None, help="Optional override for input DNG file")
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, dng_path=args.dng)
    prepare_photo(ap)


if __name__ == "__main__":
    main()
