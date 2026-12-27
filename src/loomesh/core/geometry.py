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


def project_local(vertices: np.ndarray, origin: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, ...]:
    """Use the same arithmetic for bounds and samples, even for float32 PLY fields."""
    x, y, z = (
        np.subtract(vertices[k], offset, dtype=np.float64)
        for k, offset in zip(("x", "y", "z"), origin, strict=True)
    )
    return tuple(x * a + y * b + z * c for a, b, c in axes)


def project_normals(
    vertices: np.ndarray, basis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = (vertices[k].astype(np.float64, copy=False) for k in ("nx", "ny", "nz"))

    def component(axis):
        return x * axis[0] + y * axis[1] + z * axis[2]

    return component(basis[0]), component(basis[1]), component(basis[2])


def grid_coordinates(
    u: np.ndarray,
    v: np.ndarray,
    u_min: float,
    v_max: float,
    spacing: float,
    edge_snap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Divide as in ScanFrame.shape so the last pixel center stays in bounds."""

    def pixels(delta, axis):
        value = delta / spacing
        nearest = np.rint(value)
        # Only the measured endpoint can fall beyond its rounded last center.
        if edge_snap is not None:
            last = edge_snap[axis]
            value = np.where((value > np.rint(last)) & (value <= last), np.rint(last), value)
        return np.where(
            np.abs(value - nearest) <= (8 * np.finfo(float).eps) * np.abs(nearest), nearest, value
        )

    return pixels(u - u_min, 0), pixels(v_max - v, 1)


def project_grid(vertices: np.ndarray, frame: dict) -> tuple[np.ndarray, np.ndarray]:
    u, v = project_local(vertices, frame["origin"], frame["basis"][:2])
    return grid_coordinates(
        u, v, frame["u_min"], frame["v_max"], frame["mm_per_px"], frame.get("edge_snap")
    )


def pixel_uv(col: np.ndarray, row: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.stack(((col + 0.5) / width, 1.0 - (row + 0.5) / height), axis=-1).astype(np.float32)


def flatten_normals(
    nu: np.ndarray, nv: np.ndarray, nw: np.ndarray, fu: np.ndarray | float, fv: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse transpose for w' = w - f(u,v). Preserve absent (zero) normals."""
    x, y = nu + fu * nw, nv + fv * nw
    length = np.sqrt(x * x + y * y + nw * nw)
    scale = np.where(length > 1e-12, length, 1.0)
    return x / scale, y / scale, nw / scale


def compute_upright_rotation_2d(
    H_ply_to_dng: np.ndarray, cx: float, cy: float
) -> tuple[np.ndarray, float]:
    """Compute exact 2D proper rotation R (det=+1) mapping local PLY (u, v) to upright DNG (right, up)."""
    eps = 1.0

    def proj(x, y):
        hx = H_ply_to_dng[0, 0] * x + H_ply_to_dng[0, 1] * y + H_ply_to_dng[0, 2]
        hy = H_ply_to_dng[1, 0] * x + H_ply_to_dng[1, 1] * y + H_ply_to_dng[1, 2]
        hw = H_ply_to_dng[2, 0] * x + H_ply_to_dng[2, 1] * y + H_ply_to_dng[2, 2]
        return np.array([hx / hw, hy / hw], dtype=np.float64)

    # dcol=+1 -> +u; drow=-1 -> +v
    d_dng_du = (proj(cx + eps, cy) - proj(cx - eps, cy)) / (2.0 * eps)
    d_dng_dv = (proj(cx, cy - eps) - proj(cx, cy + eps)) / (2.0 * eps)

    # Convert DNG (x right, y down) -> upright (X right, Y up = -y)
    M = np.array(
        [
            [d_dng_du[0], d_dng_dv[0]],
            [-d_dng_du[1], -d_dng_dv[1]],
        ],
        dtype=np.float64,
    )

    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt

    angle_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return R, angle_deg
