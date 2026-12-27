"""Mask-aware filtering shared by scan projection, baking and flattening."""

import numpy as np
from scipy.ndimage import gaussian_filter


def masked_gaussian_filter(arr: np.ndarray, mask_f: np.ndarray, sigma: float) -> np.ndarray:
    """Normalize by filtered support and leave unsupported pixels zero."""
    num = gaussian_filter(arr * mask_f, sigma=sigma, mode="nearest")
    den = gaussian_filter(mask_f, sigma=sigma, mode="nearest")
    out = np.zeros_like(arr, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-6)
    return out
