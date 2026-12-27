"""Initial foreground and optional source-bound artwork guides."""

from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from loomesh.core.assets.textures import ROUGH_CLOTH, ROUGH_SILK

from .model import ACCENT, BODY, FOLD, Chart, Guide
from .orientation import gaussian


def _segment(chart: Chart) -> Guide:
    # LooMesh roughness encodes the silk response. Limit expansion to nearby
    # high-frequency support, so the unmeasured cloth cannot become a stitch.
    threshold = 255 * (ROUGH_CLOTH - 0.15 * (ROUGH_CLOTH - ROUGH_SILK))
    tissue = ((chart.roughness < threshold) & chart.valid).astype("u1")
    tissue = cv2.morphologyEx(
        tissue, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    _, lab, stats, _ = cv2.connectedComponentsWithStats(tissue)
    lab = np.asarray(lab, dtype=np.int32)
    tissue = (lab != 0) & (np.asarray(stats)[lab, 4] > 90)
    tilt = gaussian(np.linalg.norm(chart.slopes, axis=2), 2)
    near = cv2.dilate(tissue.astype("u1"), np.ones((17, 17), "u1")) > 0
    tissue |= near & (tilt > 0.19)
    tissue = cv2.morphologyEx(tissue.astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(tissue * chart.valid)
    # Keep the largest editable components separate, with a shared overflow group.
    order = np.argsort(-stats[1:, 4]) + 1
    mapping = np.zeros(len(stats), "u1")
    mapping[order] = np.minimum(255, np.arange(1, len(stats)))
    mapping[stats[:, 4] < 90] = 0
    labels = mapping[np.asarray(lab, dtype=np.int32)]
    return Guide(labels, np.array([0] + [BODY] * int(labels.max()), "u1"))


def _refine(chart: Chart, guide: Guide, anchors: np.ndarray, label: int) -> None:
    """Refine a closed fold outline against independent color and relief steps."""
    if not 0 < label < len(guide.families) or guide.families[label] != FOLD:
        raise ValueError("Expected a fold family for the outline")
    color, norm, height, labels = chart.bgr, chart.slopes, chart.height, guide.labels
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 2
        or not np.all((anchors >= 0) & (anchors < height.shape[::-1]))
    ):
        raise ValueError("Expected fold coordinates inside the chart")
    anchors = np.vstack((anchors, anchors[:1])).astype(float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(anchors, axis=0), axis=1))]
    spline = CubicSpline(s, anchors, bc_type="periodic")
    at = np.linspace(0, s[-1], max(4, int(s[-1])), endpoint=False)
    center = spline(at)
    normal = spline(at, 1)[:, ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    disp = np.arange(-5, 6)
    grid = (center[:, None, :] + disp[None, :, None] * normal[:, None, :]).astype("f4")
    contrast = cv2.remap(gaussian(color.astype("f4"), 1.5), grid, None, cv2.INTER_LINEAR)
    # Refine the overlap boundary using three complementary source channels.
    terrain = cv2.remap(gaussian(height, 1.7), grid, None, cv2.INTER_LINEAR)
    slope = cv2.remap(gaussian(norm, 1.0), grid, None, cv2.INTER_LINEAR)
    step = np.linalg.norm(contrast[:, 4:] - contrast[:, :-4], axis=2)
    relief = np.abs(terrain[:, 4:] - terrain[:, :-4])
    ridge = np.linalg.norm(slope[:, 4:] - slope[:, :-4], axis=2)
    score = (
        step + 12 * np.tanh(relief / 0.09) + 13 * np.tanh(ridge / 0.14) - 1.15 * disp[None, 2:-2] ** 2
    )
    shifts = gaussian_filter1d(disp[2:-2][np.argmax(score, axis=1)].astype(float), 4, mode="wrap")
    curve = center + shifts[:, None] * normal
    fg = np.zeros_like(labels)
    cv2.fillPoly(fg, [np.rint(curve).astype("i4")], 1)
    labels[(fg != 0) & (labels != 0) & (guide.families[labels] != ACCENT)] = label


def _validate(chart: Chart, guide: Guide) -> None:
    labels, families = guide.labels, guide.families
    if labels.shape != chart.valid.shape or labels.dtype != np.uint8 or np.any(labels[~chart.valid]):
        raise ValueError("Expected uint8 region IDs within the source mesh")
    if (
        families.ndim != 1
        or families.dtype != np.uint8
        or len(families) <= labels.max()
        or families[0] != 0
        or not families[1:].all()
    ):
        raise ValueError("Expected one nonzero family per region and zero for background")
    if not labels.any() or not np.any(chart.valid & (labels == 0)):
        raise ValueError("Need both embroidery and cloth in the chart")
    if guide.angles is not None and (
        guide.angles.shape != labels.shape or not np.isfinite(guide.angles).all()
    ):
        raise ValueError("Expected finite angle raster")
    rgb = guide.palette
    if rgb is not None and (
        rgb.ndim != 2
        or rgb.shape[1] != 3
        or not 1 <= len(rgb) <= 256
        or not np.all((rgb >= 0) & (rgb <= 1))
    ):
        raise ValueError("Expected 1 to 256 normalized sRGB colors")


def regions(chart: Chart, path: Path | None) -> Guide:
    """Load a chart-aligned guide or derive editable components from roughness."""
    if path is None:
        guide = _segment(chart)
        _validate(chart, guide)
        return guide
    with np.load(path, allow_pickle=False) as data:
        if str(data.get("source_sha256", "")) != chart.sha256:
            raise ValueError("Guide belongs to another GLB")
        guide = Guide(
            data.get("labels", np.array([])),
            data.get("families", np.array([])),
            data.get("angles"),
            data.get("palette"),
        )
        _validate(chart, guide)
        if "outline" in data:
            _refine(chart, guide, data["outline"], int(data.get("fold_label", 0)))
    return guide
