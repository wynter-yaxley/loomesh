"""Local cross-sections of visible bundles, independent of generated spline widths."""

from dataclasses import dataclass

import cv2
import numpy as np

from .model import PITCH, Chart, Field


@dataclass
class Ridges:
    xy: np.ndarray
    width_mm: np.ndarray
    spacing_mm: np.ndarray
    contrast: np.ndarray


def _half(profile, half):
    hit = profile <= half[:, None]
    i = hit.argmax(axis=1)
    j = np.arange(len(i))
    left, right = profile[j, i - 1], profile[j, i]
    return np.where(i > 0, i - 1 + (left - half) / np.maximum(left - right, 1e-6), np.nan)


def _measure(profiles, resolution):
    mid = profiles.shape[1] // 2
    left, top, right = profiles[:, mid - 1 : mid + 2].T
    curvature = 2 * top - left - right
    shift = (right - left) / (2 * np.maximum(curvature, 1e-6))
    peaks = (profiles[:, 1:-1] > profiles[:, :-2]) & (profiles[:, 1:-1] >= profiles[:, 2:])
    columns = np.arange(1, 2 * mid)
    delta = np.abs(columns - mid)
    # A second crest must be separated by a visible valley on that side.
    valley = np.minimum.accumulate(profiles[:, mid:], axis=1)
    floor = np.minimum.accumulate(profiles[:, mid::-1], axis=1)
    minima = np.column_stack((floor[:, 1:][:, ::-1], valley))
    peaks &= (delta >= 3) & (profiles[:, 1:-1] - minima[:, 1:-1] > 0.03)
    index = np.where(peaks, delta, mid).argmin(axis=1) + 1
    rows = np.arange(len(index))
    contrast = top - minima[rows, index]
    half = top - 0.5 * contrast
    width = _half(profiles[:, mid::-1], half) + _half(profiles[:, mid:], half)
    ok = (top > left) & (top >= right) & (contrast > 0.03) & peaks.any(axis=1)
    ok &= (width >= 1.6 * resolution) & (width < np.abs(index - mid))
    return ok, shift, width, np.abs(index - mid - shift), contrast


def ridges(chart: Chart, field: Field) -> Ridges:
    """Locate a crest and its transverse half-height crossings in one visible region."""
    if chart.color_pitch_mm is None:
        image = chart.height
        pitch = chart.height_pitch_mm
    else:
        image = cv2.cvtColor(chart.bgr, cv2.COLOR_BGR2GRAY).astype("f4") / 255
        pitch = chart.color_pitch_mm
    resolution = max(1.0, (pitch or PITCH) / PITCH)
    y, x = np.nonzero(field.labels)
    support = chart.valid.astype("f4")
    parts = [np.empty((0, 5), "f4")]
    steps = np.arange(-12, 13, dtype="f4")
    for block in range(0, len(y), 24000):
        rows = slice(block, block + 24000)
        p = np.column_stack((x[rows], y[rows])).astype("f4")
        a, b = field.line[y[rows], x[rows]].T
        angle = 0.5 * np.arctan2(b, a)
        normal = np.column_stack((-np.sin(angle), np.cos(angle))).astype("f4")
        grid = p[:, None, :] + steps[None, :, None] * normal[:, None, :]
        ids = cv2.remap(field.labels, grid, None, cv2.INTER_NEAREST)
        profile = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
        good, shift, width, spacing, strength = _measure(profile, resolution)
        good &= np.all(ids == ids[:, 12:13], axis=1)
        good &= (cv2.remap(support, grid, None, cv2.INTER_LINEAR) == 1).all(1)
        centers = p[good] + shift[good, None] * normal[good]
        parts.append(
            np.column_stack((centers, width[good] * PITCH, spacing[good] * PITCH, strength[good]))
        )
    values = np.concatenate(parts).astype("f4")
    return Ridges(values[:, :2], values[:, 2], values[:, 3], values[:, 4])
