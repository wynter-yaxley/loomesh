"""Exercise actual camera targeting after rendering, inside the same Blender session."""

import sys
from pathlib import Path

import bpy
import numpy as np

from loomesh.applications import render_scan
from loomesh.workflows.paths import ArtifactPaths


def main():
    paths = ArtifactPaths(Path(sys.argv[sys.argv.index("--artifact-dir") + 1]))
    render_scan.clear_scene()
    render_scan.configure_render("BLENDER_EEVEE", 2, 192, 144, "CPU")
    assert bpy.context.scene.render.engine.startswith("BLENDER_EEVEE")
    obj = render_scan.import_colored_ply(paths.colored_ply, "SRGB", 1.0)
    bounds = render_scan.align_to_frame(obj, paths.ply_frame)
    obj.data.color_attributes.remove(obj.data.color_attributes[0])
    assert render_scan.setup_material(obj) is None
    # Top-edge relief in an otherwise uncolored scan must point the camera upward.
    feature = np.zeros((91, 121))
    feature[:6, :] = 1
    np.savez(paths.ply_maps, ply_feat=feature, inner_mask=np.ones_like(feature, bool))
    targets = render_scan.find_view_targets(obj, None, bounds, paths.ply_maps)
    assert targets["motif"][0].y > 35
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=15, y_subdivisions=15, size=100)
    grid = bpy.context.object
    for domain in ("POINT", "CORNER"):
        colors = grid.data.color_attributes.new(name=domain, type="FLOAT_COLOR", domain=domain)
        for item in colors.data:
            item.color = (1, 0, 0, 1)
        result = render_scan.find_view_targets(grid, domain, bounds, None)
        assert np.isfinite(result["motif"][0]).all()


if __name__ == "__main__":
    main()
