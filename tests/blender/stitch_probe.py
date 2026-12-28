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
    levels = f.get("support", np.zeros_like(labels))
curves = [ob for ob in bpy.context.scene.objects if "region_id" in ob]
bundles = Path(bpy.data.filepath).with_name("bundles.npz")
if bundles.exists():
    evidence = bpy.data.collections["Experimental observations"]
    rig = bpy.data.collections["Simulated side lights"]
    assert evidence.hide_viewport and evidence.hide_render and rig.hide_render
    assert len(rig.objects) == 4
    with np.load(bundles) as f:
        assert len(evidence.objects[0].data.splines) == len(f["xy_mm"]) > 0
else:
    assert "Experimental observations" not in bpy.data.collections
    assert len(curves) == len([ob for ob in bpy.context.scene.objects if ob.type == "CURVE"])
assert sorted((ob["region_id"], ob.get("support", 0)) for ob in curves) == [
    tuple(row) for row in np.unique(np.column_stack((labels, levels)), axis=0)
]
assert bpy.data.objects["Source reference"].hide_render
assert sum(1 for i in bpy.data.images if i.packed_file) >= 3
reopened = np.empty_like(xyz, dtype=float)
widths = np.empty_like(radii, dtype=float)
worst = 0.0
for ob in curves:
    indices = np.flatnonzero((labels == ob["region_id"]) & (levels == ob.get("support", 0)))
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
        segment = slice(off[i], off[i + 1])
        reopened[segment] = p
        widths[segment] = [point.radius * ob.data.bevel_depth * 1000 for point in spline.points]
np.testing.assert_allclose(widths, radii, atol=1e-6, rtol=0)


def at(index, t):
    sl = slice(off[index], off[index + 1])
    pts = reopened[sl]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    return np.interp(t * s[-1], s, pts[:, 2]), np.interp(t * s[-1], s, widths[sl])


if bundles.exists():
    with np.load(bundles.with_name("contacts.npz")) as c:
        k = c["accepted"]
        assert k.any()
        starts = reopened[off[:-1], :2]
        vectors = reopened[off[1:] - 1, :2] - starts
        for a, b, upper, gap in zip(
            c["a"][k], c["b"][k], c["upper"][k], c["clearance_after_mm"], strict=True
        ):
            ta, tb = np.linalg.solve(np.column_stack((vectors[a], -vectors[b])), starts[b] - starts[a])
            assert 0 < ta < 1 and 0 < tb < 1
            za, ra = at(a, ta)
            zb, rb = at(b, tb)
            assert abs((za - zb if upper == a else zb - za) - ra - rb - gap) < 1e-4
assert worst < 0.0001
print("verified", len(curves), len(labels), len(xyz), worst)
