"""Optional, non-destructive display corrections in texture pixel coordinates."""

from math import isfinite

import cv2
import numpy as np

_GUARD_MM = 0.45
_CODES = np.arange(256, dtype=np.float32) / 255
_LINEAR = np.where(_CODES <= 0.04045, _CODES / 12.92, ((_CODES + 0.055) / 1.055) ** 2.4)


def _weight(image: np.ndarray, valid: np.ndarray, embroidery: np.ndarray, spacing: float) -> np.ndarray:
    if (
        not isfinite(spacing)
        or spacing <= 0
        or image.dtype != np.uint8
        or valid.ndim != 2
        or valid.dtype != np.bool_
        or embroidery.dtype != np.bool_
        or valid.shape != embroidery.shape
        or image.shape != (*valid.shape, 3)
        or not valid.size
    ):
        raise ValueError("expected RGB8, aligned boolean masks and positive mm per texel")
    # Treat the border and gaps as unmeasured. Never smooth across a protected pixel.
    cloth = np.pad((valid & ~embroidery).astype(np.uint8), 1)
    d = cv2.distanceTransform(cloth, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    # Include the half diagonal of the boundary texel to cover oblique edges.
    return np.clip(((d - 2**-0.5) * spacing - _GUARD_MM) / 0.9, 0, 1)


def _blur(field: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(field, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def denoise_cloth_normals(
    rgb: np.ndarray, valid: np.ndarray, embroidery: np.ndarray, spacing: float
) -> np.ndarray:
    """Smooth only measured cloth vectors, preserving original codes in the guard band."""
    w = _weight(rgb, valid, embroidery, spacing)
    sigma = float(np.clip(0.18 / spacing, 0.6, 4))
    vec = rgb.astype(np.float32) / 127.5 - 1
    den = _blur(w, sigma)
    avg = _blur(vec * w[..., None], sigma) / np.maximum(den[..., None], 1e-8)
    smooth = vec + (avg - vec) * w[..., None]
    norm = np.linalg.norm(smooth, axis=2)
    changed = (w > 0) & (norm > 1e-6)
    out = rgb.copy()
    out[changed] = (
        np.rint((smooth[changed] / norm[changed, None] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    )
    return out


def estimate_illumination_gain(
    rgb: np.ndarray, valid: np.ndarray, embroidery: np.ndarray, spacing: float
) -> np.ndarray:
    """Estimate a bounded linear-light gain. No reliable cloth support means unity."""
    w = _weight(rgb, valid, embroidery, spacing)
    luminance = _LINEAR[rgb[..., 0]] * 0.2126
    luminance += _LINEAR[rgb[..., 1]] * 0.7152
    luminance += _LINEAR[rgb[..., 2]] * 0.0722
    support = w * ((luminance > 0.005) & (rgb.max(axis=-1) < 254))
    if not np.any(support):
        return np.ones(valid.shape, np.float32)
    # Area reduction before filtering keeps the physical kernel affordable at high resolution.
    h, width = valid.shape
    sigma = min(float(max(h, width)), 4 / spacing)
    step = max(1, int(sigma / 3))
    small = (max(1, width // step), max(1, h // step))

    def lowpass(field):
        low = cv2.resize(field, small, interpolation=cv2.INTER_AREA)
        return _blur(low, max(0.5, sigma / step))

    den = lowpass(support)
    lamp = lowpass(luminance * support) / np.maximum(den, 1e-8)
    target = float(np.median(luminance[support > 0]))
    correction = np.clip(target / np.maximum(lamp, 0.005), 0.75, 4 / 3) - 1
    correction *= np.clip((den - 0.05) / 0.2, 0, 1)
    return (1 + w * cv2.resize(correction, (width, h), interpolation=cv2.INTER_LINEAR)).astype(
        np.float32
    )


def relight(rgb: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Apply a saved linear-light scalar gain to the original sRGB albedo."""
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (*gain.shape, 3)
        or gain.ndim != 2
        or not np.isfinite(gain).all()
        or np.any(gain <= 0)
    ):
        raise ValueError("expected RGB8 and a positive finite gain field")
    out = rgb.copy()
    for i in range(3):
        x = np.minimum(_LINEAR[rgb[..., i]] * gain, 1)
        srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
        out[..., i] = np.rint(255 * srgb).astype(np.uint8)
    return out
