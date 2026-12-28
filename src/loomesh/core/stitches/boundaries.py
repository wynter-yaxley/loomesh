"""Separate touching regions and compare the two sides of internal boundaries."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .model import BODY, Chart, Guide
from .orientation import gaussian, interior_support


def split_regions(chart: Chart, guide: Guide, line: np.ndarray) -> Guide:
    """Split only if a contrast band separates two substantial interior cores."""
    labels = guide.labels.copy()
    lab = cv2.cvtColor(chart.bgr.astype("f4") / 255, cv2.COLOR_BGR2Lab)
    channels = [lab / 23, chart.height[..., None] / 0.11, chart.slopes / 0.32, line / 1.3]
    active = labels > 0
    contrast = np.zeros_like(chart.height)
    for values in channels:
        blurred = gaussian(values, 1.35)
        dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, scale=0.5)
        dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, scale=0.5)
        energy = dx * dx + dy * dy
        contrast += energy if energy.ndim == 2 else energy.sum(axis=2)
    interiors = active & (contrast < 1)
    n, cores, stats, _ = cv2.connectedComponentsWithStats(interiors.astype("u1"))
    next_id = len(guide.families)
    for region in np.unique(labels[active]):
        x, y, w, h = cv2.boundingRect((labels == region).astype("u1"))
        box = np.s_[y : y + h, x : x + w]
        mask = labels[box] == region
        ids = np.unique(cores[box][mask])
        ids = ids[(ids != 0) & (stats[ids, 4] >= max(64, 0.06 * mask.sum()))]
        ids = ids[np.argsort(-stats[ids, 4])][: max(1, 257 - next_id)]
        if len(ids) < 2:
            continue
        lut = np.zeros(n, "u1")
        lut[ids[0]] = region
        lut[ids[1:]] = np.arange(next_id, next_id + len(ids) - 1)
        next_id += len(ids) - 1
        seeds = lut[cores[box]] * mask
        nearest = np.empty((2, *seeds.shape), dtype=np.int32)
        distance_transform_edt(seeds == 0, return_distances=False, return_indices=True, indices=nearest)
        labels[box][mask] = seeds[tuple(nearest)][mask]
    return Guide(
        labels, np.pad(guide.families, (0, next_id - len(guide.families)), constant_values=BODY)
    )


def boundary_owner(chart: Chart, labels: np.ndarray) -> np.ndarray:
    """Return the locally raised label, leaving flat or conflicting votes at zero."""
    high = np.zeros_like(labels)
    low = np.full_like(labels, 255)
    height = gaussian(chart.height, 1)
    # Compare both sides across 0.9 mm. Do not infer occlusion from color alone.
    for dy, dx in ((0, 6), (6, 0), (4, 4), (4, -4)):
        left = np.s_[0 : labels.shape[0] - dy, max(0, -dx) : labels.shape[1] - max(0, dx)]
        right = np.s_[dy:, max(0, dx) : labels.shape[1] - max(0, -dx)]
        a, b = labels[left], labels[right]
        dz = height[left] - height[right]
        ok = (a != 0) & (b != 0) & (a != b) & (np.abs(dz) > 0.055)
        winner = np.where(dz > 0, a, b)
        for box in (left, right):
            np.maximum(high[box], winner, out=high[box], where=ok)
            np.minimum(low[box], winner, out=low[box], where=ok)
    high[(low != high) | ~interior_support(chart.valid)] = 0
    return high
