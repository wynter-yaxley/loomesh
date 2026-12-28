"""Extract half-turn periodic stitch axes without following silhouette edges."""

import cv2
import numpy as np

from .model import ACCENT, FOLD, NARROW, Chart, Field, Guide


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def ramp(x: np.ndarray) -> np.ndarray:
    f = np.clip(x, 0, 1)
    return f * f * (3 - 2 * f)


def _restore_rim(gray, slopes, group, theta, prior, confidence, colors, families):
    """Estimate rim directions using only texture supported inside the same layer.

    Angles live on a half-circle. Average their doubled vectors, never the
    angles themselves. A coherent tangent supported by interior detail is valid.
    """
    dist = cv2.distanceTransform((group != 0).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Remove the slow variation across the raised shape and bound strong
    # responses. High-contrast silhouette gradients otherwise swamp fibers.
    band = gaussian(gray, 0.6) - gaussian(gray, 2.2)
    dx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
    p, q = cv2.split(slopes - gaussian(slopes, 2.4))
    xx = dx * dx + 0.65 * p * p
    yy = dy * dy + 0.65 * q * q
    xy = dx * dy + 0.65 * p * q
    energy = xx + yy
    signal = np.dstack((yy - xx, -2 * xy, energy)) / (energy + 0.015)[..., None]
    for idx in np.unique(group):
        if families[idx] in (0, NARROW, ACCENT):
            continue
        x, y, w, h = cv2.boundingRect((group == idx).astype("u1"))
        # Crop for speed. Zero support at the boundaries of the padded crop.
        box = np.s_[max(0, y - 36) : y + h + 36, max(0, x - 36) : x + w + 36]
        region = group[box] == idx
        depth = dist[box]
        use = region & (depth < 23)
        interior = region * ramp((depth - 7.0) / 5.0)
        kernel = signal[box] * interior[..., None]
        fine = gaussian(kernel, 3.2)
        broad = gaussian(kernel, 8.5)
        # At the silhouette only the broad field has reliable support.
        combined = 0.68 * fine + 0.32 * broad
        a, b, total = cv2.split(combined)
        a /= total + 1e-6
        b /= total + 1e-6
        quality = np.hypot(a, b) * ramp(total / 0.003)
        # Use the existing anatomical guide weakly and only where evidence fades.
        guide = 0.025 + 0.20 * ramp((0.43 - quality) / 0.43)
        ax = a + guide * np.cos(2 * prior[box])
        ay = b + guide * np.sin(2 * prior[box])
        scale = 1 / np.maximum(np.hypot(ax, ay), 1e-6)
        keep = ramp((depth - 11) / 12)
        original = 2 * theta[box]
        revised = 0.5 * np.arctan2(
            (1 - keep) * ay * scale + keep * np.sin(original),
            (1 - keep) * ax * scale + keep * np.cos(original),
        )
        theta[box][use] = revised[use]
        confidence[box][use] = (keep * confidence[box] + (1 - keep) * quality)[use]

        # Avoid sampling beige silk in a partially covered last texel. Use
        # this guide both for the tracing color check and thread assignment.
        valid = region * ramp((depth - 3) / 3)
        support = gaussian(valid, 3.2)
        mean = gaussian(colors[box] * valid[..., None], 3.2) / np.maximum(support, 1e-6)[..., None]
        use = region & (depth < 7) & (support > 0.0005)
        wmix = ramp((7 - depth[use]) / 4)[:, None]
        colors[box][use] += (mean[use] - colors[box][use]) * wmix
    dist[np.isin(families[group], [NARROW, ACCENT])] = 1000
    return dist


def distance(binary: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(binary.astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _directors(directions, groups, colors, quality, prior):
    """Spatial consensus in doubled angles, limited to the same physical layer."""
    xx, yy = cv2.split(directions)
    old = np.dstack((xx * xx - yy * yy, 2 * xx * yy))
    line = old.copy()
    fold = groups == FOLD
    accent = groups == ACCENT
    signed = distance(fold) - distance(~fold)
    # Smooth locally across editor partitions. Exclude the contrast step on either side
    # of the folded edge, then extrapolate from the interior of the same surface.
    for region in ((groups > 0) & ~fold & ~accent, fold, accent):
        x, y, w, h = cv2.boundingRect(region.astype("u1"))
        if not w:
            continue
        box = np.s_[y - 20 : y + h + 20, x - 20 : x + w + 20]
        use = region[box]
        weight = (0.42 + 0.58 * quality[box]) * use
        if region is not accent:
            weight *= ramp((np.abs(signed[box]) - 3) / 8)
        raw = old[box]
        trust = np.clip(quality[box] * 0.38, 0.04, 0.34)
        guide = raw
        if region is fold:
            # The exposed underside has a second direction family. Use high-frequency
            # texture inside the lobe plus a soft local guide for the turn.
            mono = cv2.cvtColor(colors[box], cv2.COLOR_BGR2GRAY) / 255
            band = gaussian(mono, 0.6) - gaussian(mono, 3.0)
            dx = cv2.Sobel(band, cv2.CV_32F, 1, 0)
            dy = cv2.Sobel(band, cv2.CV_32F, 0, 1)
            hf = np.dstack((dy * dy - dx * dx, -2 * dx * dy)) / (dx * dx + dy * dy + 0.0015)[..., None]
            angle = prior[box]
            guide = np.float32(np.dstack((np.cos(2 * angle), np.sin(2 * angle))))
            raw = 0.7 * hf + 0.32 * guide
            trust = 0.0
        if region is accent:
            avg = gaussian(raw * weight[..., None], 1.65)
        else:
            avg = 0.62 * gaussian(raw * weight[..., None], 3.4) + 0.38 * gaussian(
                raw * weight[..., None], 7.5
            )
        avg /= np.maximum(np.linalg.norm(avg, axis=-1, keepdims=True), 1e-8)
        if region is fold:
            avg = 0.58 * avg + 0.42 * guide
        else:
            alpha = (trust * ramp((np.abs(signed[box]) - 4) / 7))[..., None]
            avg = (1 - alpha) * avg + alpha * raw
        line[box][use] = avg[use]
    line /= np.maximum(np.linalg.norm(line, axis=-1, keepdims=True), 1e-8)
    return line


def orientation(chart: Chart, guide: Guide) -> Field:
    color, slopes, height, group = chart.bgr, chart.slopes, chart.height, guide.labels
    family = guide.families[group]
    # Gradient structure tensor. Averaging doubled angles avoids a directional seam.
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype("f4") / 255
    dx = cv2.Sobel(gaussian(gray, 0.65), cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gaussian(gray, 0.65), cv2.CV_32F, 0, 1, ksize=3)
    p, q = cv2.split(slopes)
    p, q = p - gaussian(p, 5), q - gaussian(q, 5)
    ax = gaussian(dx * dx + 0.65 * p * p, 3.2)
    ay = gaussian(dy * dy + 0.65 * q * q, 3.2)
    off = gaussian(dx * dy + 0.65 * p * q, 3.2)
    a, b = ay - ax, -2 * off
    conf = np.hypot(a, b) / (ax + ay + 1e-6)
    # Confidence is measured before any guide or extrapolation. A uniform patch
    # can still receive display strokes, but has no measured orientation.
    supported = (conf >= 0.4) & (ax + ay > 0.0015) & interior_support(chart.valid)
    angle = 0.5 * np.arctan2(b, a)
    prior = angle if guide.angles is None else guide.angles.astype("f4")
    bias = np.clip(0.66 - 1.2 * conf, 0, 0.66)
    theta = 0.5 * np.arctan2(
        np.sin(2 * angle) + bias * np.sin(2 * prior),
        np.cos(2 * angle) + bias * np.cos(2 * prior),
    )
    colors = gaussian(color.astype("f4"), 1.2)
    depth = _restore_rim(gray, slopes, group, theta, prior, conf, colors, guide.families)
    # Low-frequency envelope only. The scan has both raised and recessed stitches.
    zero = float(np.median(height[(group == 0) & chart.valid]))
    h = gaussian(height - zero, 2.0)
    z = (
        0.155
        + np.clip(0.6 * h, -0.07, 0.65)
        + 0.16 * np.clip(cv2.distanceTransform((group > 0).astype("u1"), cv2.DIST_L2, 5) / 22, 0, 1)
    )
    line = _directors(np.dstack((np.cos(theta), np.sin(theta))), family, colors, conf, prior)
    return Field(
        group, family, colors, line, depth, gaussian(z, 4.5), chart.origin, axis_supported=supported
    )


def interior_support(valid: np.ndarray) -> np.ndarray:
    """Reserve the two arms of a local probe and its derivative footprint."""
    return cv2.erode(valid.astype("u1"), np.ones((11, 11), "u1"), borderValue=0).astype(bool)
