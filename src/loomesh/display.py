"""Compatibility imports for loomesh.core.assets.display."""

from loomesh.core.assets.display import (
    denoise_cloth_normals as cloth_normals,
)
from loomesh.core.assets.display import (
    estimate_illumination_gain as illumination,
)
from loomesh.core.assets.display import (
    relight as relight,
)

__all__ = ["cloth_normals", "illumination", "relight"]
