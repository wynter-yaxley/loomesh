"""Unoriented texture axes from opposing registered illumination, independent of stitch fitting."""

import numpy as np

from .orientation import gaussian


def light_axes(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use four linear luminance planes (right, top, left, bottom) in [0, 1].

    Return double angles in image coordinates and local directional contrast.
    Zero contrast means unknown. The result is not a calibrated normal map.
    """
    if frames.ndim != 3 or len(frames) != 4 or frames.size == 0:
        raise ValueError("Expected four nonempty registered luminance planes")
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
        raise ValueError("Expected finite linear luminance in [0, 1]")
    right, top, left, bottom = frames.astype("f4", copy=False)

    def difference(a, b):
        d = (a - b) / (a + b + 0.02)
        return d - gaussian(d, 5)

    x, y = difference(right, left), difference(bottom, top)
    axis = gaussian(np.stack([y * y - x * x, -2 * x * y], axis=2), 4.5)
    strength = np.linalg.norm(axis, axis=2)
    axis /= np.maximum(strength[..., None], 1e-9)
    axis[strength < 1e-9] = 0
    return axis, strength
