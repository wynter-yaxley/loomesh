"""Decode the self-contained metric UV lattice produced by LooMesh."""

import hashlib
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from loomesh.core.assets.textures import ROUGH_CLOTH, ROUGH_SILK

from .model import PITCH, Chart

# Keep enough space for the longest straight candidate and its look-ahead.
_MARGIN = 48
_MAX_PIXELS = 6_000_000


def _chunks(data: bytes) -> tuple[dict, memoryview]:
    magic, version, total, n, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected binary glTF 2.0")
    size, kind = struct.unpack_from("<I4s", data, 20 + n)
    doc = json.loads(data[20 : 20 + n])
    (buf,) = doc["buffers"]
    if (
        kind != b"BIN\0"
        or size != len(data) - 28 - n
        or "uri" in buf
        or not 0 <= size - buf["byteLength"] < 4
    ):
        raise ValueError("Expected a single embedded binary buffer")
    return doc, memoryview(data)[28 + n : 28 + n + buf["byteLength"]]


def _decode(data: bytes) -> tuple[np.ndarray, ...]:
    doc, blob = _chunks(data)
    (node,) = doc["nodes"]
    (mesh,) = doc["meshes"]
    (prim,) = mesh["primitives"]
    if (
        node["mesh"] != 0
        or set(node) - {"name", "mesh", "extras"}
        or prim.get("mode", 4) != 4
        or doc.get("extensionsRequired")
        or any("uri" in img for img in doc["images"])
    ):
        raise ValueError("Expected one untransformed triangle mesh")

    def view(i: int) -> memoryview:
        d = doc["bufferViews"][i]
        start, size = d.get("byteOffset", 0), d["byteLength"]
        if d["buffer"] != 0 or start < 0 or size <= 0 or start + size > len(blob) or "byteStride" in d:
            raise ValueError("Invalid or interleaved buffer view")
        return blob[start : start + size]

    def array(i: int, width: int) -> np.ndarray:
        a = doc["accessors"][i]
        dtype = {5121: "u1", 5123: "<u2", 5125: "<u4"}[a["componentType"]] if width == 1 else "<f4"
        if (
            (width > 1 and a["componentType"] != 5126)
            or a["type"] != {1: "SCALAR", 2: "VEC2", 3: "VEC3"}[width]
            or "sparse" in a
        ):
            raise ValueError("Expected packed float geometry and unsigned indices")
        return np.frombuffer(
            view(a["bufferView"]), dtype, count=width * a["count"], offset=a.get("byteOffset", 0)
        ).reshape(-1, width)

    def texture(info: dict) -> np.ndarray:
        image = doc["images"][doc["textures"][info["index"]]["source"]]
        if info.get("texCoord", 0) != 0 or "extensions" in info:
            raise ValueError("Expected embedded textures on TEXCOORD_0")
        pixels = cv2.imdecode(np.frombuffer(view(image["bufferView"]), np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError("Unreadable embedded texture")
        return pixels

    mat = doc["materials"][prim["material"]]
    pbr = mat["pbrMetallicRoughness"]
    attr = prim["attributes"]
    uv = array(attr["TEXCOORD_0"], 2).astype(float)
    vertices = array(attr["POSITION"], 3).astype(float)[:, [0, 2, 1]] * 1000
    faces = array(prim["indices"], 1).reshape(-1, 3)
    return (
        uv,
        vertices,
        faces,
        texture(pbr["baseColorTexture"]),
        texture(pbr["metallicRoughnessTexture"])[..., 1],
        texture(mat["normalTexture"])[..., ::-1],
    )


def _fit(uv: np.ndarray, v: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, float]:
    if (
        len(uv) != len(v)
        or not np.isfinite(v).all()
        or not np.all((uv >= 0) & (uv <= 1))
        or faces.max() >= len(v)
    ):
        raise ValueError("Invalid metric chart geometry")
    design = np.c_[uv, np.ones(len(v))]
    affine, _, rank, _ = np.linalg.lstsq(design, v[:, :2], rcond=None)
    err = float(np.abs(design @ affine - v[:, :2]).max())
    if rank != 3 or np.linalg.det(affine[:2]) <= 0 or err > 0.02:
        raise ValueError("Expected a single non-mirrored affine metric UV chart")
    return affine, err


def _height(
    uv: np.ndarray, heights: np.ndarray, transform: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    # Infer both mesh strides independently of any downscaled texture resolution.
    step = np.array([np.median(np.diff(np.unique(axis)).astype(float)) for axis in uv.T])
    origin = uv.min(axis=0)
    lattice = (uv - origin) / step
    if (
        np.max(np.abs(lattice - np.rint(lattice))) > 0.01
        or np.prod(lattice.max(axis=0) + 1) > _MAX_PIXELS
    ):
        raise ValueError("Expected a regular UV grid")
    x, y = np.rint(lattice).astype(int).T
    z = np.full((y.max() + 1, x.max() + 1), np.nan, "f4")
    z[y, x] = heights
    good = np.isfinite(z)
    if good.sum() != len(uv):
        raise ValueError("Overlapping UV samples")
    if not good.all():
        indices = np.empty((2, *z.shape), dtype=np.int32)
        distance_transform_edt(~good, return_distances=False, return_indices=True, indices=indices)
        z = z[tuple(indices)]
    xy = transform.copy()
    xy[:, 2] += xy[:, :2] @ origin
    xy[:, :2] *= step
    return cv2.warpAffine(z, xy, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _kernel(ratio: float, size: int) -> np.ndarray:
    if ratio <= 1.00001:
        return np.ones(1, "f4")
    # Symmetric windowed sinc, centred on the original pixel. Keep the pass band
    # below the new Nyquist limit without moving the first or last sample.
    radius = min(size, int(np.ceil(4 * min(ratio, size))))
    taps = np.sinc(np.arange(-radius, radius + 1) * 0.88 / ratio) * np.hanning(2 * radius + 1)
    return (taps / taps.sum()).astype("f4")


def lowpass(image: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """Filter only axes being decimated, in source pixels per output sample."""
    if np.max(ratios) <= 1.00001:
        return image
    kx, ky = (_kernel(r, n) for r, n in zip(ratios, image.shape[1::-1], strict=True))
    return cv2.sepFilter2D(image, -1, kx, ky, borderType=cv2.BORDER_REFLECT)


def read_chart(source: Path, *, antialias: bool = True) -> Chart:
    """Sample glTF X,Z in millimetres on a downward-positive raster. Height is glTF Y."""
    data = source.read_bytes()
    try:
        uv, v, faces, color, rough, normal = _decode(data)
    except (struct.error, KeyError, TypeError, IndexError, AttributeError, ValueError, cv2.error) as exc:
        raise ValueError(f"Unsupported LooMesh GLB: {exc}") from exc
    affine, err = _fit(uv, v, faces)
    origin = _MARGIN - np.floor(v[:, :2].min(axis=0) / PITCH)
    extent = np.ceil(v[:, :2].max(axis=0) / PITCH) + origin + _MARGIN + 1
    if np.prod(extent) > _MAX_PIXELS or extent.max() >= 32767:
        raise ValueError("Chart exceeds the reconstruction grid budget")
    size = (int(extent[0]), int(extent[1]))
    transform = affine.T.copy() / PITCH
    transform[:, 2] += origin

    def warp(src: np.ndarray) -> np.ndarray:
        m = transform.copy()
        m[:, :2] /= src.shape[1::-1]
        m[:, 2] += 0.5 * (m[:, 0] + m[:, 1])
        if antialias:
            src = lowpass(src, np.linalg.norm(np.linalg.inv(m[:, :2]), axis=1))
        return cv2.warpAffine(src, m, size, borderMode=cv2.BORDER_REPLICATE)

    # Interpolated heights outside triangle support cannot create foreground.
    valid = np.zeros(size[::-1], "u1")
    pixels = np.rint(v[:, :2] / PITCH + origin).astype("i4")
    for triangle in pixels[faces]:
        cv2.fillConvexPoly(valid, triangle, 1)
    height = _height(uv, v[:, 2], transform, size)
    rotate = affine[:2] / np.linalg.norm(affine[:2], axis=1, keepdims=True)
    slopes = (warp(normal)[..., :2].astype("f4") - 127.5) / 127.5
    slopes = slopes @ np.float32(rotate * [[1], [-1]])
    bgr = warp(color)
    if antialias:
        _extend((bgr, slopes, height), valid.astype(bool))
    return Chart(
        bgr,
        (ROUGH_CLOTH - warp(rough).astype("f4") / 255) / (ROUGH_CLOTH - ROUGH_SILK),
        slopes,
        height,
        valid.astype(bool),
        origin,
        hashlib.sha256(data).hexdigest(),
        err,
        float(np.max(np.linalg.norm(affine[:2], axis=1) / color.shape[1::-1])),
        float(
            np.max(
                np.linalg.norm(affine[:2], axis=1)
                * [np.median(np.diff(np.unique(u)).astype(float)) for u in uv.T]
            )
        ),
    )


def _extend(data, valid):
    # Only supply finite values to stencils. The observation mask remains separate.
    if not valid.all():
        y, x = np.nonzero(~valid)
        near = np.empty((2, *valid.shape), dtype=np.int32)
        distance_transform_edt(~valid, return_distances=False, return_indices=True, indices=near)
        rows, cols = near[:, y, x]
        for a in data:
            a[y, x] = a[rows, cols]


def metric_grid(
    bgr: np.ndarray | None,
    height: np.ndarray | None,
    valid: np.ndarray,
    response: np.ndarray,
    pitch: float,
    sha: str,
) -> Chart:
    """Resample registered pixel centres. Only fully supported footprints are valid."""
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected a positive finite scale in mm/px")
    if response.shape != valid.shape or any(
        a is not None and a.shape[:2] != valid.shape for a in (bgr, height)
    ):
        raise ValueError("Inconsistent observation shapes")
    extent = np.rint((np.array(valid.shape[::-1]) - 1) * pitch / PITCH) + 1 + 2 * _MARGIN
    if extent.max() >= 32767 or extent.prod() > _MAX_PIXELS:
        raise ValueError("Chart exceeds the reconstruction grid budget")
    size = (int(extent[0]), int(extent[1]))
    scale = pitch / PITCH
    matrix = np.array([[scale, 0, _MARGIN], [0, scale, _MARGIN]])

    ratios = np.full(2, 1 / scale)
    kernel = _kernel(ratios[0], max(valid.shape))
    support = valid.astype("f4")
    if len(kernel) > 1:
        # No sample in the complete filter footprint may be missing.
        line = np.ones((1, len(kernel)), "u1")
        support = cv2.erode(cv2.erode(support, line), line.T)

    def sample(a):
        return cv2.warpAffine(lowpass(a, ratios), matrix, size, borderMode=cv2.BORDER_REPLICATE)

    mask = cv2.warpAffine(support, matrix, size) == 1
    color = sample(bgr) if bgr is not None else np.full((*mask.shape, 3), 174, "u1")
    z = sample(height.astype("f4")) if height is not None else np.zeros(mask.shape, "f4")
    response_grid = sample(response.astype("f4"))
    _extend((z, color, response_grid), mask)
    dy, dx = np.gradient(z, PITCH)
    slopes = -np.stack((dx, dy), axis=-1)
    feature = cv2.GaussianBlur(response_grid, (0, 0), 0.8)
    feature[~mask] = 0
    return Chart(
        color,
        feature,
        slopes,
        z,
        mask,
        (extent - 1) / 2,
        sha,
        0.0,
        pitch if bgr is not None else None,
        pitch if height is not None else None,
    )
