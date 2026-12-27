"""Correct positions and normals in a scan's right-handed local grid."""

from dataclasses import dataclass

import numpy as np

from loomesh.core.geometry import flatten_normals
from loomesh.core.registration.mapping import bilinear_sample_f32


@dataclass(frozen=True)
class ClothField:
    height_mm: np.ndarray
    du: np.ndarray
    dv: np.ndarray


def differentiate_cloth(height_mm: np.ndarray, spacing_mm_per_px: float) -> ClothField:
    """Increasing rows point toward -v in the surface frame."""
    return ClothField(
        height_mm,
        (np.gradient(height_mm, axis=1) / spacing_mm_per_px).astype(np.float32),
        (-np.gradient(height_mm, axis=0) / spacing_mm_per_px).astype(np.float32),
    )


def project_vertices(
    vertices: np.ndarray, frame: dict, *, precise: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project one vertex block. Preserve the original float32 bake and float64 flatten arithmetic."""
    dtype = np.float64 if precise else np.float32
    eu, ev, ew = frame["basis"].astype(dtype)
    origin = frame["origin"].astype(dtype)

    def component(name):
        values = vertices[name]
        return values.astype(np.float64) if precise else values

    dx = component("x") - origin[0]
    dy = component("y") - origin[1]
    dz = component("z") - origin[2]
    u = dx * eu[0] + dy * eu[1] + dz * eu[2]
    v = dx * ev[0] + dy * ev[1] + dz * ev[2]
    inverse = dtype(1.0 / float(frame["mm_per_px"]))
    col = (u - dtype(float(frame["u_min"]))) * inverse
    row = (dtype(float(frame["v_max"])) - v) * inverse
    nx, ny, nz = component("nx"), component("ny"), component("nz")
    nu = nx * eu[0] + ny * eu[1] + nz * eu[2]
    nv = nx * ev[0] + ny * ev[1] + nz * ev[2]
    nw = nx * ew[0] + ny * ew[1] + nz * ew[2]
    return col, row, nu, nv, nw


def flatten_vertices(
    vertices: np.ndarray, frame: dict, field: ClothField
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return corrected vertices and local samples for optional texture baking."""
    col, row, nu, nv, nw = project_vertices(vertices, frame, precise=True)
    eu, ev, ew = frame["basis"].astype(np.float64)

    def sample(values):
        return bilinear_sample_f32(values, col, row).astype(np.float64)

    height = sample(field.height_mm)
    nu, nv, nw = flatten_normals(nu, nv, nw, sample(field.du), sample(field.dv))
    output = np.array(vertices, copy=True)
    for axis, name in enumerate(("x", "y", "z")):
        output[name] = vertices[name].astype(np.float64) - height * ew[axis]
        output["n" + name] = nu * eu[axis] + nv * ev[axis] + nw * ew[axis]
    return output, (col, row, nu, nv, nw)
