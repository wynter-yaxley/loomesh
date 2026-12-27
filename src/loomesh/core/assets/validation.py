"""Shared verification of the Blender re-import report, in world meters."""

from math import isclose


def verify_import(info: dict, expected: dict) -> None:
    """Use face count, metric extents and PBR inputs. A UV seam may split vertices."""
    if (
        info["mesh_count"] != 1
        or info["verts"] < 3
        or info["faces"] != expected["mesh_tris"]
        or info["faces"] < 1
    ):
        raise ValueError("unexpected geometry after GLB re-import")
    if not info["uv_layers"]:
        raise ValueError("missing UV layer")
    actual = info["bbox_size_m"]
    target = expected["bbox_size_m"]
    if (
        len(actual) != 3
        or len(target) != 3
        or not all(
            isclose(a, b, rel_tol=1e-5, abs_tol=6e-6) for a, b in zip(actual, target, strict=True)
        )
    ):
        raise ValueError("wrong GLB bounds in meters")
    materials = info["materials"]
    if len(materials) != 1 or not {"NORMAL_MAP", "BSDF_PRINCIPLED"}.issubset(materials[0]["nodes"]):
        raise ValueError("missing PBR material")
    images = materials[0]["images"]
    if sorted(i["colorspace"] for i in images) != ["Non-Color", "Non-Color", "sRGB"] or not all(
        i["packed"] and min(i["size"]) > 0 for i in images
    ):
        raise ValueError("missing, external or misinterpreted GLB textures")
