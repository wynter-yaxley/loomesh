"""Compatibility exports for the original surface analysis API."""

from loomesh.core.surface.cloth import (
    CELL_MM,
    EMB_THRESH,
    GAP_EMB_THRESH,
    MARGIN_MM,
    TPS_LAM1,
    build_tps_operators,
    downsample_weighted,
)
from loomesh.core.surface.cloth import (
    iter_cloth_surface_fits as fit_surfaces,
)
from loomesh.core.surface.cloth import (
    select_cloth_anchors as cloth_anchors,
)

__all__ = [
    "CELL_MM",
    "EMB_THRESH",
    "GAP_EMB_THRESH",
    "MARGIN_MM",
    "TPS_LAM1",
    "build_tps_operators",
    "cloth_anchors",
    "downsample_weighted",
    "fit_surfaces",
]
