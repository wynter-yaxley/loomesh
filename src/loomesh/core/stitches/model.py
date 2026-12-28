"""Shared millimetre coordinates and layer semantics for stitch inference."""

from dataclasses import dataclass

import numpy as np

PITCH = 0.15
MAX_SHIFT = 0.14
MIN_ORDER = 0.006
CLOTH_GAP = 0.004
RADIUS_SCALE = 1.12
# Region IDs identify editable objects. Regions of one family share a tracing surface.
NARROW, ACCENT, FOLD, BODY = 1, 2, 3, 4


@dataclass
class Chart:
    bgr: np.ndarray
    response: np.ndarray
    slopes: np.ndarray
    height: np.ndarray
    valid: np.ndarray
    origin: np.ndarray
    sha256: str
    fit_mm: float
    color_pitch_mm: float | None = None
    height_pitch_mm: float | None = None
    photo_pitch_mm: float | None = None


@dataclass
class Guide:
    labels: np.ndarray
    families: np.ndarray
    angles: np.ndarray | None = None
    palette: np.ndarray | None = None


@dataclass
class Field:
    labels: np.ndarray
    family: np.ndarray
    colors: np.ndarray
    line: np.ndarray
    edge: np.ndarray
    surface: np.ndarray
    origin: np.ndarray
    owner: np.ndarray | None = None
    axis_supported: np.ndarray | None = None


@dataclass
class Stitches:
    labels: np.ndarray
    xyz: np.ndarray
    widths: np.ndarray
    lengths: np.ndarray
    bgr: np.ndarray

    @property
    def offsets(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.lengths)]
