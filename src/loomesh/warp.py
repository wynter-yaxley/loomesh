"""Compatibility imports for the original scan-to-photo mapping API."""

from loomesh.core.registration.mapping import (
    bilinear_sample_f32,
    bilinear_sample_rgb_u8,
    map_ply_grid_to_dng,
    sample_photo,
    selected_flow,
)

__all__ = [
    "bilinear_sample_f32",
    "bilinear_sample_rgb_u8",
    "map_ply_grid_to_dng",
    "sample_photo",
    "selected_flow",
]
