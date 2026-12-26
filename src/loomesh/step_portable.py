"""Export a baked LooMesh asset with Python only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.options import add_display_options, add_texture_limit
from loomesh.paths import ArtifactPaths
from loomesh.portable import write_glb


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack a self-contained GLB without Blender")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--ply", type=Path)
    parser.add_argument("--flat", action="store_true")
    add_display_options(parser)
    add_texture_limit(parser)
    args = parser.parse_args()
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    target = ap.web_flat_glb if args.flat else ap.web_glb
    report = ap.web_flat_report if args.flat else ap.web_report
    textures = ap.pbr_textures(args.flat, args.denoise_cloth, args.deshadow)
    with np.load(ap.mesh_data_flat if args.flat else ap.mesh_data) as mesh:
        data = write_glb(target, mesh, textures, args.web_max_texture)
    data.update(denoise_cloth=args.denoise_cloth, deshadow=args.deshadow, flat=args.flat)
    report.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
