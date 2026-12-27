"""Accumulate scan normals and bake microrelief in the mesh tangent frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from loomesh.core.assets.mesh import MESH_STEP
from loomesh.core.raster import ScanAccumulator
from loomesh.core.registration.mapping import bilinear_sample_f32


@dataclass(frozen=True)
class ScanNormals:
    vectors: np.ndarray
    valid: np.ndarray
    mean_w: float


def resolve_normals(grid: ScanAccumulator) -> ScanNormals:
    """Orient valid normals towards +w for the tangent-space bake only."""
    components, _, closed, good = grid.resolve()
    mean_w = float(components[2][good].mean())
    field = np.moveaxis(components, 0, -1)
    if mean_w < 0.0:
        field[good] *= -1
    field[~good] = (0, 0, 1)
    return ScanNormals(field, closed, mean_w)


@dataclass(frozen=True)
class TangentMap:
    rgb: np.ndarray
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    handedness: float


def _tangent_frame(grid_normals, shape):
    row, col = np.indices(shape, dtype=np.float32)
    col /= float(MESH_STEP)
    row /= float(MESH_STEP)
    normal = np.empty((*shape, 3), dtype=np.float32)
    for k in range(3):
        normal[..., k] = bilinear_sample_f32(grid_normals[..., k], col, row)
    nl_len = np.linalg.norm(normal, axis=-1, keepdims=True)
    nl_good = nl_len[..., 0] > 1e-6
    normal[nl_good] /= nl_len[nl_good]
    normal[~nl_good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    eu_dot_n = normal[..., 0]
    tangent = np.empty_like(normal)
    tangent[..., 0] = 1.0 - eu_dot_n * normal[..., 0]
    tangent[..., 1] = -eu_dot_n * normal[..., 1]
    tangent[..., 2] = -eu_dot_n * normal[..., 2]
    tl_len = np.linalg.norm(tangent, axis=-1, keepdims=True)
    tl_good = tl_len[..., 0] > 1e-6
    tangent[tl_good] /= tl_len[tl_good]
    tangent[~tl_good] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    bitangent = np.cross(normal, tangent)
    return tangent, bitangent, normal


def bake_tangent_normals(
    grid_normals: np.ndarray, scan: ScanNormals, valid: np.ndarray, inner: np.ndarray
) -> TangentMap:
    """Remove the triangle surface tilt and encode a right-handed OpenGL normal map."""
    tangent, bitangent, normal = _tangent_frame(grid_normals, valid.shape)
    hand_dot = float(np.sum(np.cross(tangent, bitangent) * normal, axis=-1)[inner].mean())

    tx = np.sum(scan.vectors * tangent, axis=-1)
    ty = np.sum(scan.vectors * bitangent, axis=-1)
    tz = np.sum(scan.vectors * normal, axis=-1)
    tz = np.maximum(tz, 0.25)
    t_len = np.sqrt(tx * tx + ty * ty + tz * tz)
    tx /= t_len
    ty /= t_len
    tz /= t_len

    n_safe = cv2.erode((valid & scan.valid).astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(
        bool
    )
    tx[~n_safe] = 0.0
    ty[~n_safe] = 0.0
    tz[~n_safe] = 1.0
    normal_rgb = np.stack(
        [
            np.clip(np.rint((tx * 0.5 + 0.5) * 255.0), 0, 255),
            np.clip(np.rint((ty * 0.5 + 0.5) * 255.0), 0, 255),
            np.clip(np.rint((tz * 0.5 + 0.5) * 255.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return TangentMap(normal_rgb, tx, ty, n_safe, hand_dot)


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
