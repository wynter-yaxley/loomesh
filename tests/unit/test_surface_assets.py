"""Analytic checks for both surface products, independent of a camera and Blender."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loomesh.core.assets.mesh import build_surface_mesh
from loomesh.core.assets.normals import ScanNormals, bake_tangent_normals, resolve_normals
from loomesh.core.assets.textures import dilate_outside_mask_rgb
from loomesh.core.contracts import PipelineConfig
from loomesh.core.imaging.features import detail_boxes
from loomesh.core.raster import ScanAccumulator
from loomesh.core.surface.flattening import differentiate_cloth, flatten_vertices
from loomesh.workflows.flat_assets import _flat_normals
from loomesh.workflows.flatten_cloth import flatten_scan
from loomesh.workflows.paths import ArtifactPaths
from loomesh.workflows.surface_assets import bake_surface_assets
from loomesh.workflows.textures import read_texture, write_texture


def test_inclined_cloth_in_rotated_frame():
    # World (x,y,z) = local (v,w,u). f = 0.2u - 0.3v, v falls with image row.
    row, col = np.indices((9, 13))
    field = differentiate_cloth(0.2 * col + 0.3 * row, 1.0)
    frame = {
        "basis": np.eye(3)[[2, 0, 1]],
        "origin": np.zeros(3),
        "mm_per_px": 1.0,
        "u_min": 0,
        "v_max": 0,
    }
    vertices = np.array(
        [(-3, 2.4, 5, 0.3, 1, -0.2, 71)],
        dtype=[(k, "f8") for k in ("x", "y", "z", "nx", "ny", "nz")] + [("tag", "u1")],
    )
    result, _ = flatten_vertices(vertices, frame, field)
    np.testing.assert_allclose(result[0].tolist(), [-3, 0.5, 5, 0, 1, 0, 71], atol=1e-7)


def test_flat_mesh_reversed_normals_and_enclosed_gap():
    valid = np.ones((13, 17), bool)
    frame = {"mm_per_px": 1.0, "u_min": 0, "v_max": 0}
    mesh = build_surface_mesh(np.zeros(valid.shape), valid, frame, np.eye(3))
    np.testing.assert_allclose(mesh.uvs[0], (0.5 / 17, 1 - 0.5 / 13))
    assert len(mesh.faces) == 24 and np.all(mesh.grid_normals[..., 2] == 1)
    measured = valid.copy()
    measured[6, 8] = False
    row, col = np.where(measured)
    grid = ScanAccumulator(valid.shape)
    assert not resolve_normals(grid).valid.any()
    grid.add(col, row, col * 0, row * 0, -np.ones_like(row))
    normals = resolve_normals(grid)
    assert normals.mean_w < 0 and normals.valid[6, 8]
    texture = bake_tangent_normals(mesh.grid_normals, normals, valid, valid)
    assert texture.handedness == pytest.approx(1)
    np.testing.assert_array_equal(texture.rgb[6, 8], [128, 128, 255])
    assert detail_boxes(valid * 0.15, 2)[0] == (0, 0, 17, 13)
    np.testing.assert_array_equal(dilate_outside_mask_rgb(texture.rgb, ~valid), texture.rgb)


def test_plain_cloth_can_be_flattened_without_baking(tmp_path):
    ap = ArtifactPaths(tmp_path)
    ap.ensure_dirs()
    values = np.zeros((24, 32), "f4")
    valid = np.ones_like(values, bool)
    measured = valid.copy()
    measured[12, 16] = False
    np.savez(
        ap.ply_maps,
        height_map=values,
        normal_hf=values,
        inner_mask=valid,
        valid_mask=valid,
        measured_mask=measured,
    )
    np.save(ap.dng_feat, values)
    np.savez(ap.alignment_result, H_ply_to_dng=np.eye(3), chosen_mode="homog")
    frame = {"grid_w": 32, "origin": np.zeros(3), "mm_per_px": 0.15, "u_min": 0, "v_max": 0}
    config = PipelineConfig(lam2_sweep=(2.0,))
    np.savez(ap.ply_frame, **frame, grid_h=23, basis=np.eye(3))
    with pytest.raises(ValueError, match="shape"):
        bake_surface_assets(ap)
    np.savez(ap.ply_frame, **frame, grid_h=24, basis=np.eye(3) * 2)
    with pytest.raises(ValueError, match="orthonormal"):
        flatten_scan(ap, config, collect_normals=True)
    np.savez(ap.ply_frame, **frame, grid_h=24, basis=np.eye(3))
    with pytest.raises(FileNotFoundError):
        bake_surface_assets(ap)
    with pytest.raises(ValueError, match="embroidery support"):
        flatten_scan(ap, config, collect_normals=True)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
    header += "".join(f"property float {key}\n" for key in ("x", "y", "z", "nx", "ny", "nz"))
    ap.colored_ply.write_bytes((header + "end_header\n").encode() + bytes(24))
    flatten_scan(ap, config)
    assert ap.flattened_colored_ply.read_bytes() == ap.colored_ply.read_bytes()
    assert not ap.mesh_data_flat.exists()
    with np.load(ap.flatten_surface) as archive:
        np.testing.assert_array_equal(archive["cloth_fit_mask"], measured)
        diagnostics = json.loads(str(archive["diagnostics_json"]))
    assert [r["lam2"] for r in diagnostics["sweep"]] == [1.0, 2.0]
    assert diagnostics["sweep"][0]["emb35_mean_mm"] is None


def test_flat_bake_rejects_reversed_slopes_and_missing_support(tmp_path):
    y, x = np.mgrid[-8:9, -8:9]
    height = (x * x + y * y) * 0.01
    frame = {"mm_per_px": 1.0, "u_min": 0, "v_max": 0}
    valid = np.ones_like(x, bool)
    mesh = build_surface_mesh(height, valid, frame, np.eye(3))
    scan = SimpleNamespace(
        frame=frame, inner=valid, valid=valid, observed=valid, photo_valid=valid, response=valid
    )
    vectors = np.stack((-0.02 * x, 0.02 * y, np.ones_like(x)), axis=-1)
    ap = ArtifactPaths(tmp_path)
    for direction, mask, reason in (
        (-1, valid, "sign mismatch"),
        (1, ~valid, "support"),
        (1, valid, "insufficient cloth"),
    ):
        scan.response = mask
        high = ScanNormals(direction * vectors, valid, 1.0)
        with pytest.raises(ValueError, match=reason):
            _flat_normals(ap, scan, high, mesh, height)
    assert not ap.normal_flat_png.exists()


def test_texture_io_rejects_corruption_and_failed_encoding(tmp_path, monkeypatch):
    path = tmp_path / "法线.png"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="undecodable"):
        read_texture(path)
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(OSError, match="encode"):
        write_texture(path, np.ones((2, 2, 3), "u1"))
    assert path.read_bytes() == b"invalid"


def test_albedo_mask_uses_nearest_pixel_centers():
    from loomesh.core.assets.textures import bake_albedo

    y, x = np.indices((33, 33))
    valid = (x >= 9) & (x <= 25) & (y > 5) & (y < 28)
    zero = np.zeros_like(x, "f4")
    rgb = np.zeros((*x.shape, 3), "u1")
    _, result, _ = bake_albedo(rgb, valid, zero, zero, np.eye(3))
    indices = np.floor((np.arange(50) + 0.5) * 33 / 50).astype(int)
    np.testing.assert_array_equal(result, valid[np.ix_(indices, indices)])


def test_sloped_uv_normal_roundtrip(monkeypatch):
    from loomesh.core.assets import normals as baker
    from loomesh.core.assets.gltf import _attributes

    row, col = np.indices((41, 41))
    valid = np.ones_like(row, bool)
    frame = {"mm_per_px": 1.0, "u_min": 0, "v_max": 0}
    mesh = build_surface_mesh(0.5 * (col - row), valid, frame, np.eye(3))
    _, normals, tangents, _, _ = _attributes(
        {"vertices": mesh.vertices_m, "uvs": mesh.uvs, "faces": mesh.faces}
    )
    angle = np.deg2rad(20)
    micro = np.cos(angle) * np.array([-1, -1, 2]) / np.sqrt(6) + np.sin(angle) * np.array(
        [2, 0, 1]
    ) / np.sqrt(5)
    scan = ScanNormals(np.broadcast_to(micro, (*valid.shape, 3)), valid, micro[2])
    texture = bake_tangent_normals(mesh.grid_normals, scan, valid, valid)
    monkeypatch.setattr(baker, "GRID_TILE_PIXELS", 7 * 41)
    tiled = bake_tangent_normals(mesh.grid_normals, scan, valid, valid)
    np.testing.assert_array_equal(tiled.rgb, texture.rgb)
    n, t = normals[60], tangents[60, :3]
    decoded = (texture.rgb[20, 20] / 127.5 - 1) @ np.stack([t, np.cross(n, t), n])
    u, v = mesh.rotation @ micro[:2]
    error = np.rad2deg(np.arccos(np.dot(decoded, [u, micro[2], -v]) / np.linalg.norm(decoded)))
    print("normal round trip degrees", error)
    assert error < 1
