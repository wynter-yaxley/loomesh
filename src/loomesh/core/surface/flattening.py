"""Correct positions and normals in a scan's right-handed local grid."""

from dataclasses import dataclass

import numpy as np

from loomesh.core.geometry import flatten_normals, project_grid, project_normals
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


def flatten_vertices(
    vertices: np.ndarray, frame: dict, field: ClothField
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return corrected vertices and local samples for optional texture baking."""
    col, row = project_grid(vertices, frame)
    nu, nv, nw = project_normals(vertices, frame["basis"])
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
