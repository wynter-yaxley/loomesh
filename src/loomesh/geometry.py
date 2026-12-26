"""Geometry in millimetres. Basis vectors are rows, image rows increase down."""

import numpy as np


def pca_frame(points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return centroid, right-handed basis and descending eigenvalues."""
    if len(points) < 3 or points.shape != normals.shape:
        raise ValueError("Expected matching point and normal arrays with at least three samples")
    origin = points.mean(axis=0, dtype=np.float64)
    local = points - origin
    values, vectors = np.linalg.eigh((local.T @ local) / (len(points) - 1))
    u, w = vectors[:, 2].copy(), vectors[:, 0].copy()
    if w @ normals.mean(axis=0) < 0:
        w *= -1
    if u[np.argmax(np.abs(u))] < 0:
        u *= -1
    v = np.cross(w, u)
    return origin, np.stack((u, v / np.linalg.norm(v), w)), values[::-1]


def pixel_uv(col, row, width, height):
    return np.stack(((col + 0.5) / width, 1.0 - (row + 0.5) / height), axis=-1).astype(np.float32)


def flatten_normals(nu, nv, nw, fu, fv):
    """Inverse transpose for w' = w - f(u,v). Preserve absent (zero) normals."""
    x, y = nu + fu * nw, nv + fv * nw
    length = np.sqrt(x * x + y * y + nw * nw)
    scale = np.where(length > 1e-12, length, 1.0)
    return x / scale, y / scale, nw / scale
