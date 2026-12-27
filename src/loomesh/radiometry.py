"""Compatibility imports for the original color calibration API."""

from loomesh.core.imaging.radiometry import (
    adjust_neutral_balance_inplace as calibrate,
)
from loomesh.core.imaging.radiometry import (
    color_record,
    supports_gainmap,
)

__all__ = ["calibrate", "color_record", "supports_gainmap"]
