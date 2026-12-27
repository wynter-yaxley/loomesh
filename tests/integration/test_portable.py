"""Decode portable output independently of the exporter, without external applications."""

import json

import cv2
import numpy as np
import pytest

from loomesh.core.assets.gltf import write_glb
from loomesh.workflows.manifest import digest
from tools.asset_fixture import make_assets
from tools.gltf import _array, _texture, read_glb, verify_mesh


def test_portable_glb(tmp_path):
    ap = make_assets(tmp_path)
    for source, normal in [(ap.mesh_data, ap.normal_png), (ap.mesh_data_flat, ap.normal_flat_png)]:
        target = tmp_path / (source.stem + ".glb")
        maps = (ap.albedo_png, ap.roughness_png, normal)
        with np.load(source) as mesh:
            report = write_glb(target, mesh, maps, 0)
            assert report["glb_bytes"] == target.stat().st_size and report["sha256"] == digest(target)
            doc, buf = read_glb(target)
            verify_mesh(doc, buf, mesh, [cv2.imread(str(p)) for p in maps])
            assert all(v.get("byteOffset", 0) % 4 == 0 for v in doc["bufferViews"])
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            n, t = (_array(doc, buf, attrs[key]) for key in ("NORMAL", "TANGENT"))
            assert (n[:, 1] > 0.99).all() and (t[:, 0] > 0.99).all() and (t[:, 3] == 1).all()
            assert all(t["rmse_u8"] == 0 for t in report["textures"])
            assert (np.cross(n, t[:, :3])[:, 2] < -0.99).all()
            short = write_glb(tmp_path / "small.glb", mesh, maps, 63)
            assert short["glb_bytes"] < report["glb_bytes"]
            assert short["textures"][0]["rmse_u8"] > 0
            doc, buf = read_glb(tmp_path / "small.glb")
            material = doc["materials"][0]
            pixels = _texture(doc, buf, material["normalTexture"])
            assert pixels.shape == (63, 63, 3)
            np.testing.assert_allclose(np.linalg.norm(pixels / 127.5 - 1, axis=-1), 1, atol=0.008)
            assert short["geometry_bytes"] == report["geometry_bytes"]
            assert write_glb(tmp_path / "again.glb", mesh, maps, 0) == report
            assert str(tmp_path) not in json.dumps(doc)


def test_reject_malformed_geometry(tmp_path):
    ap = make_assets(tmp_path)
    files = (ap.albedo_png, ap.roughness_png, ap.normal_png)
    with np.load(ap.mesh_data) as data:
        mesh = dict(data)
    dst = tmp_path / "unpublished.glb"
    for changes in (
        {"vertices": mesh["vertices"] * np.nan},
        {"uvs": mesh["uvs"][:2]},
        {"faces": np.array([[0, 1, 999]])},
        {"faces": np.array([[0, 1, 1]])},
        {"faces": mesh["faces"].astype(float)},
        {"uvs": np.zeros_like(mesh["uvs"])},
        {"vertices": np.zeros_like(mesh["vertices"])},
        {"faces": mesh["faces"][:0]},
        {"faces": mesh["faces"][:1]},
    ):
        with pytest.raises(ValueError):
            write_glb(dst, mesh | changes, files, 0)
    with pytest.raises(ValueError):
        write_glb(dst, mesh, files, -1)
    ap.normal_png.write_bytes(b"bad png")
    with pytest.raises(ValueError):
        write_glb(dst, mesh, files, 0)
    assert not dst.exists()
