"""Accumulate scan normals and bake microrelief in the mesh tangent frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from loomesh.core.assets.mesh import MESH_STEP
from loomesh.core.raster import ScanAccumulator
from loomesh.core.registration.mapping import GRID_TILE_PIXELS, bilinear_sample_f32


@dataclass(frozen=True)
class ScanNormals:
    vectors: np.ndarray
    valid: np.ndarray
    mean_w: float


def resolve_normals(grid: ScanAccumulator) -> ScanNormals:
    """Orient valid normals towards +w for the tangent-space bake only."""
    components, _, _, good = grid.resolve()
    mean_w = float(components[2][good].mean()) if good.any() else 0.0
    field = np.moveaxis(components, 0, -1)
    if mean_w < 0.0:
        field[good] *= -1
    field[~good] = (0, 0, 1)
    return ScanNormals(field, good, mean_w)


@dataclass(frozen=True)
class TangentMap:
    rgb: np.ndarray
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    handedness: float


def _tangent_frame(grid_normals, shape, start):
    row, col = np.indices(shape, dtype=np.float32)
    col /= float(MESH_STEP)
    row += start
    row /= float(MESH_STEP)
    normal = np.empty((*shape, 3), dtype=np.float32)
    for k in range(3):
        normal[..., k] = bilinear_sample_f32(grid_normals[..., k], col, row)
    nl_len = np.linalg.norm(normal, axis=-1, keepdims=True)
    nl_good = nl_len[..., 0] > 1e-6
    np.divide(normal, nl_len, out=normal, where=nl_good[..., None])
    normal[~nl_good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # On a height grid the UV derivative along +u has zero v component.
    tangent = np.zeros_like(normal)
    tangent[..., 0] = normal[..., 2]
    tangent[..., 2] = -normal[..., 0]
    tl_len = np.linalg.norm(tangent, axis=-1, keepdims=True)
    tl_good = tl_len[..., 0] > 1e-6
    np.divide(tangent, tl_len, out=tangent, where=tl_good[..., None])
    tangent[~tl_good] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    bitangent = np.cross(normal, tangent)
    return tangent, bitangent, normal


def bake_tangent_normals(
    grid_normals: np.ndarray, scan: ScanNormals, valid: np.ndarray, inner: np.ndarray
) -> TangentMap:
    """Remove the triangle surface tilt and encode a right-handed OpenGL normal map."""
    h, w = valid.shape
    rows = max(1, GRID_TILE_PIXELS // w)
    normal_rgb = np.empty((h, w, 3), dtype=np.uint8)
    tx, ty = np.empty((2, h, w), dtype=np.float32)
    n_safe = cv2.erode((valid & scan.valid).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(
        bool
    )
    handed = 0.0
    for start in range(0, h, rows):
        tile = slice(start, start + rows)
        rgb, x, y, score = _encode_tile(
            grid_normals, scan.vectors[tile], n_safe[tile], inner[tile], start
        )
        normal_rgb[tile], tx[tile], ty[tile] = rgb, x, y
        handed += score
    hand_dot = float(handed / max(1, inner.sum()))
    return TangentMap(normal_rgb, tx, ty, n_safe, hand_dot)


def _encode_tile(grid_normals, vectors, safe, inner, start):
    tangent, bitangent, normal = _tangent_frame(grid_normals, safe.shape, start)
    score = np.sum(np.cross(tangent, bitangent) * normal, axis=-1)[inner].sum(dtype=np.float64)
    tx, ty, tz = (np.einsum("...i,...i->...", vectors, axis) for axis in (tangent, bitangent, normal))
    np.maximum(tz, 0.25, out=tz)
    length = np.sqrt(tx * tx + ty * ty + tz * tz)
    rgb = np.empty((*safe.shape, 3), dtype=np.uint8)
    for channel, component in enumerate((tx, ty, tz)):
        component /= length
        component[~safe] = float(channel == 2)
        rgb[..., channel] = np.clip(np.rint((component * 0.5 + 0.5) * 255.0), 0, 255)
    return rgb, tx, ty, score


def normal_statistics(texture: TangentMap, cloth: np.ndarray, embroidery: np.ndarray) -> dict:
    """Summarize tilt and encoded RGB using each product's own region masks."""
    rgb = texture.rgb

    def tilt(mask):
        return float(np.percentile(np.hypot(texture.x[mask], texture.y[mask]), 95))

    return {
        "cloth_rgb_mean": np.round(rgb[cloth].mean(axis=0), 2).tolist(),
        "cloth_rgb_std": np.round(rgb[cloth].std(axis=0), 2).tolist(),
        "emb_rgb_std": np.round(rgb[embroidery].std(axis=0), 2).tolist(),
        "emb_tilt_p95": tilt(embroidery),
        "cloth_tilt_p95": tilt(cloth),
    }
