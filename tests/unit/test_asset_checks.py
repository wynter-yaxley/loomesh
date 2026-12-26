from copy import deepcopy

import pytest

from loomesh.asset_checks import verify_import


def test_reimport_report():
    expected = {"mesh_tris": 2, "bbox_size_m": [0.16, 0.16, 0.002]}
    images = [
        {"packed": True, "size": [64, 64], "colorspace": s} for s in ("sRGB", "Non-Color", "Non-Color")
    ]
    material = {"nodes": ["BSDF_PRINCIPLED", "NORMAL_MAP"], "images": images}
    info = {
        "mesh_count": 1,
        "verts": 6,
        "faces": 2,
        "uv_layers": ["uv"],
        "bbox_size_m": [0.16, 0.16, 0.002],
        "materials": [material],
    }
    verify_import(info, expected)
    for invalid in (
        {"mesh_count": 2},
        {"faces": 1},
        {"uv_layers": []},
        {"materials": []},
        {"bbox_size_m": [160, 160, 2]},
        {"bbox_size_m": [0.16, 0.16]},
        {"materials": [material | {"images": images[:2]}]},
    ):
        with pytest.raises(ValueError):
            verify_import(info | invalid, expected)
    unpacked = deepcopy(info)
    unpacked["materials"][0]["images"][0]["packed"] = False
    with pytest.raises(ValueError, match="textures"):
        verify_import(unpacked, expected)
