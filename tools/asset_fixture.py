"""Synthetic metric meshes, orientation markers and OpenGL normal test patches."""

import json

import cv2
import numpy as np

from loomesh import ArtifactPaths
from loomesh.core.assets.gltf import write_glb


def stitch_chart(folder):
    """A 19.2 mm patch with horizontal ridges, cloth border and a clipped corner."""
    mesh = _grid(9, True)
    mesh["vertices"] *= 0.12
    mesh["vertices"][:, 2] = mesh["vertices"][:, 0] * 0.03
    mesh["vertices"] = mesh["vertices"][:-1]
    mesh["uvs"] = mesh["uvs"][:-1]
    mesh["faces"] = mesh["faces"][:-2]
    y, x = np.indices((128, 128))
    patch = (abs(x - 64) < 48) & (abs(y - 64) < 36)
    albedo = np.full((128, 128, 3), 225, "u1")
    albedo[patch] = np.array([160, 110, 70]) + np.rint(20 * np.sin(1.6 * y[patch, None]))
    normal = np.full_like(albedo, [255, 128, 128])
    normal[patch, 1] = 128 + 40 * np.sin(1.6 * y[patch])
    rough = np.full_like(albedo, [0, 225, 0])
    rough[patch, 1] = 130
    paths = tuple(folder / f"{name}.png" for name in ("color", "rough", "normal"))
    for path, pixels in zip(paths, (albedo, rough, normal), strict=True):
        cv2.imencode(".png", pixels)[1].tofile(path)
    source = folder / "patch.glb"
    write_glb(source, mesh, paths)
    return source


def _grid(n, flat):
    y, x = np.indices((n, n), dtype=np.float32) / (n - 1)
    z = np.zeros_like(x) if flat else 0.001 * np.cos(2 * np.pi * x)
    vertices = np.stack(((x - 0.5) * 0.16, (y - 0.5) * 0.16, z), axis=2).reshape(-1, 3)
    ids = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = (ids[:, None] + [0, 1, n + 1, 0, n + 1, n]).reshape(-1, 3)
    return {"vertices": vertices, "faces": faces, "uvs": np.stack((x, y), axis=2).reshape(-1, 2)}


def make_assets(folder):
    ap = ArtifactPaths(folder)
    ap.ensure_dirs()
    albedo = np.full((128, 128, 3), 160, "u1")
    albedo[:40, :40] = [240, 10, 10]
    albedo[:40, -40:] = [10, 240, 10]
    albedo[-40:, :40] = [10, 10, 240]
    albedo[-40:, -40:] = [240, 240, 10]
    normal = np.full_like(albedo, [128, 128, 255])
    normal[45:83, :64] = [128, 217, 218]
    normal[45:83, 64:] = [128, 38, 218]
    rough = np.full_like(albedo, [0, 185, 0])
    rough[:32, :, 1] = 102
    for key, image in (
        (ap.albedo_png, albedo),
        (ap.roughness_png, rough),
        (ap.normal_png, normal),
        (ap.normal_flat_png, normal),
    ):
        if not cv2.imwrite(str(key), image[:, :, ::-1]):
            raise OSError("cannot write synthetic texture")
    for count, mesh, meta in (
        (9, ap.mesh_data, ap.assets_meta),
        (129, ap.mesh_data_flat, ap.assets_meta_flat),
    ):
        data = _grid(count, mesh == ap.mesh_data_flat)
        np.savez(mesh, **data)
        settings = {
            "mesh_tris": len(data["faces"]),
            "bbox_size_m": np.ptp(data["vertices"], axis=0).tolist(),
            "roi_motif_m": [-0.03, 0, 0],
            "roi_detail_m": [0.03, 0, 0],
        }
        meta.write_text(json.dumps(settings), encoding="utf8")
    return ap
