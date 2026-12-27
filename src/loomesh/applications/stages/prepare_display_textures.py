"""Derive optional display maps without editing baked textures or scientific outputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from loomesh.applications.options import add_display_options
from loomesh.core.assets.display import denoise_cloth_normals, estimate_illumination_gain, relight
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.textures import read_texture, write_texture


def main() -> None:
    parser = argparse.ArgumentParser(description="Derive display textures from verified bakes")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--ply", type=Path)
    parser.add_argument("--regular", action="store_true")
    parser.add_argument("--flat", action="store_true")
    add_display_options(parser)
    args = parser.parse_args()
    if not (args.denoise_cloth or args.deshadow):
        parser.error("choose --denoise-cloth or --deshadow")
    if args.denoise_cloth and not (args.regular or args.flat):
        parser.error("choose --regular and/or --flat")
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    with np.load(ap.ply_frame) as frame, np.load(ap.texture_validity) as masks:
        spacing = float(frame["mm_per_px"])
        valid = masks["feature"]
        embroidery = masks["embroidery"]
        if args.denoise_cloth:
            for enabled, src, dst in (
                (args.regular, ap.normal_png, ap.display_normal_png),
                (args.flat, ap.normal_flat_png, ap.display_normal_flat_png),
            ):
                if enabled:
                    write_texture(
                        dst, denoise_cloth_normals(read_texture(src), valid, embroidery, spacing)
                    )
        if args.deshadow:
            rgb = read_texture(ap.albedo_png)
            albedo = masks["albedo"]
            size = albedo.shape[::-1]

            def up(mask):
                return cv2.resize(mask.astype("u1"), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(
                    bool
                )

            mm = spacing * valid.shape[1] / size[0]
            gain = estimate_illumination_gain(rgb, albedo & up(valid), up(embroidery), mm)
            np.save(ap.illumination_gain, gain)
            write_texture(ap.display_albedo_png, relight(rgb, gain))


if __name__ == "__main__":
    main()
