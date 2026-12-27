"""Self-contained glTF 2.0 binary export for LooMesh's metric UV grid."""

import json
import struct
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from loomesh.core.files import digest
from loomesh.core.io_ply import atomic_output, check_distinct


def _unit(v: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-14):
        raise ValueError("invalid or degenerate direction")
    return v / lengths


def _attributes(mesh: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    p = np.asarray(mesh["vertices"], dtype=np.float64)
    uv = np.asarray(mesh["uvs"], dtype=np.float64)
    faces = np.asarray(mesh["faces"])
    if (
        p.shape != (len(p), 3)
        or uv.shape != (len(p), 2)
        or not np.isfinite(p).all()
        or not np.isfinite(uv).all()
        or np.any((uv < 0) | (uv > 1))
    ):
        raise ValueError("invalid positions or UVs")
    if (
        faces.shape != (len(faces), 3)
        or not faces.size
        or faces.dtype.kind not in "ui"
        or faces.min() < 0
        or faces.max() >= len(p)
    ):
        raise ValueError("invalid triangle indices")
    # A proper rotation (x,y,z) -> (x,z,-y) preserves winding. Positions are already in meters.
    xyz = p[:, [0, 2, 1]]
    xyz[:, 2] *= -1
    a, b, c = faces.T
    e1, e2 = xyz[b] - xyz[a], xyz[c] - xyz[a]
    du, dv = uv[b] - uv[a], uv[c] - uv[a]
    det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
    if np.any(det <= 0):
        raise ValueError("degenerate or mirrored grid UVs")
    area = np.cross(e1, e2)
    if np.any(np.linalg.norm(area, axis=1) < 1e-14):
        raise ValueError("degenerate geometry")
    u = (e1 * dv[:, 1, None] - e2 * du[:, 1, None]) / det[:, None]
    normal = np.zeros_like(xyz)
    tangent = np.zeros_like(xyz)
    for ids in faces.T:
        np.add.at(normal, ids, area)
        np.add.at(tangent, ids, u)
    n = _unit(normal)
    t = _unit(tangent - n * np.sum(n * tangent, axis=1, keepdims=True))
    # Keep the baked OpenGL +Y bitangent, as in the Blender export.
    texcoord = uv.copy()
    texcoord[:, 1] = 1 - texcoord[:, 1]
    return xyz, n, np.column_stack((t, np.ones(len(p)))), texcoord, faces.ravel()


def _resize(pixels: np.ndarray, kind: str, limit: int) -> np.ndarray:
    h, w = pixels.shape[:2]
    if not limit or max(h, w) <= limit:
        return pixels
    scale = limit / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    x = pixels.astype(np.float32) / 255
    if kind == "albedo":
        x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    out = cv2.resize(x, size, interpolation=cv2.INTER_AREA)
    if kind == "normal":
        out = (_unit(out * 2 - 1) + 1) / 2
    elif kind == "albedo":
        out = np.where(out <= 0.0031308, 12.92 * out, 1.055 * out ** (1 / 2.4) - 0.055)
    return np.rint(out * 255).clip(0, 255).astype(np.uint8)


def _texture(path: Path, kind: str, limit: int) -> tuple[bytes, dict]:
    # Decode and encode without copying input metadata or source filenames.
    src = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if src is None or src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
        raise ValueError(f"expected RGB8 {kind} texture")
    image = _resize(src, kind, limit)
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise OSError("PNG encoding failed")
    residual = 0.0
    if image is not src:
        approx = cv2.resize(image, src.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        residual = cv2.norm(src, approx, cv2.NORM_L2) / np.sqrt(src.size)
    return buf.tobytes(), {
        "kind": kind,
        "source_wh": list(src.shape[1::-1]),
        "output_wh": list(image.shape[1::-1]),
        "rmse_u8": float(residual),
        "png_bytes": int(buf.size),
        "color_space": "sRGB" if kind == "albedo" else "linear",
    }


def _pad(data: bytes, char: bytes = b"\0") -> bytes:
    return data + char * ((-len(data)) % 4)


def _geometry(attributes: tuple[np.ndarray, ...], binary: bytearray, views: list) -> list:
    accessors = []
    for i, (values, kind) in enumerate(
        zip(attributes, ("VEC3", "VEC3", "VEC4", "VEC2", "SCALAR"), strict=True)
    ):
        component = 5126
        if kind == "SCALAR":
            component = 5123 if values.max() < 65535 else 5125
        data = np.ascontiguousarray(values, dtype={5126: "<f4", 5123: "<u2", 5125: "<u4"}[component])
        if not np.isfinite(data).all():
            raise ValueError("value exceeds glTF float range")
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(binary),
                "byteLength": data.nbytes,
                "target": 34963 if kind == "SCALAR" else 34962,
            }
        )
        binary.extend(_pad(data.tobytes()))
        row = {"bufferView": i, "count": len(data), "componentType": component, "type": kind}
        if i == 0:
            row.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        accessors.append(row)
    return accessors


def _header(views: list, accessors: list, size: int) -> bytes:
    primitive = {
        "attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3},
        "indices": 4,
        "material": 0,
        "mode": 4,
    }
    pbr = {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}
    doc = {
        "asset": {"version": "2.0", "generator": "LooMesh"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": pbr, "normalTexture": {"index": 2}}],
        "textures": [{"source": i, "sampler": 0} for i in range(3)],
        "samplers": [{"wrapS": 33071, "wrapT": 33071, "magFilter": 9729, "minFilter": 9987}],
        "images": [{"bufferView": i + 5, "mimeType": "image/png"} for i in range(3)],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": size}],
    }
    return _pad(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), b" ")


def write_glb(
    target: Path, mesh: Mapping[str, np.ndarray], textures: tuple[Path, Path, Path], limit: int = 0
) -> dict:
    """Write one validated indexed mesh and three embedded PNGs. Return measurement metadata."""
    if type(limit) is not int or limit < 0:
        raise ValueError("texture limit must be a non-negative integer")
    attrs = _attributes(mesh)
    views: list[dict] = []
    binary = bytearray()
    accessors = _geometry(attrs, binary, views)
    geometry_bytes = len(binary)
    stats = []
    for kind, path in zip(("albedo", "roughness", "normal"), textures, strict=True):
        check_distinct(path, target)
        data, info = _texture(path, kind, limit)
        stats.append(info)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(_pad(data))
    header = _header(views, accessors, len(binary))
    length = 28 + len(header) + len(binary)
    with atomic_output(textures[0], target) as tmp:
        with tmp.open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, length, len(header), b"JSON"))
            f.write(header)
            f.write(struct.pack("<I4s", len(binary), b"BIN\0"))
            f.write(binary)
        if tmp.stat().st_size != length:
            raise OSError("truncated GLB")
        checksum = digest(tmp)
    return {
        "glb_bytes": length,
        "sha256": checksum,
        "faces": len(attrs[4]) // 3,
        "vertices": len(attrs[0]),
        "geometry_bytes": geometry_bytes,
        "bbox_size_m": np.ptp(attrs[0], axis=0).tolist(),
        "textures": stats,
        "max_texture": limit,
        "uv_origin": "top-left",
        "tangent_w": 1,
    }
