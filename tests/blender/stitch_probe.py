"""Independently inspect saved geometry with Blender's embedded interpreter."""

from importlib import import_module
from pathlib import Path

import numpy as np

bpy = import_module("bpy")
with np.load(Path(bpy.data.filepath).with_suffix(".npz")) as f:
    labels = f["groups"]
    xyz = f["xyz_mm"]
    off = f["offsets"]
    radii = f["radius_mm"]
curves = [ob for ob in bpy.context.scene.objects if ob.type == "CURVE"]
assert len(curves) == len(np.unique(labels))
assert bpy.data.objects["Source reference"].hide_render
assert sum(1 for i in bpy.data.images if i.packed_file) >= 3
worst = 0.0
for ob in curves:
    indices = np.flatnonzero(labels == ob["region_id"])
    for spline, i in zip(ob.data.splines, indices, strict=True):
        assert spline.type == "POLY"
        pts = np.empty((len(spline.points), 4), "f4")
        spline.points.foreach_get("co", pts.ravel())
        p = (pts[:, :3] + np.array(ob.location)) * 1000
        axis = p[-1] - p[0]
        worst = max(
            worst, float(np.linalg.norm(np.cross(p - p[0], axis), axis=1).max() / np.linalg.norm(axis))
        )
        assert np.max(np.abs(p - xyz[off[i] : off[i + 1]])) < 0.0001
        assert abs(spline.points[0].radius * ob.data.bevel_depth * 1000 - radii[off[i]]) < 1e-6
assert worst < 0.0001
print("verified", len(curves), len(labels), len(xyz), worst)
