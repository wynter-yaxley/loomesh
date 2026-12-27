"""Photo resampling and glTF material channels on a measured UV grid."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from loomesh.core.registration.mapping import sample_photo

ALBEDO_SCALE = 1.5
ROUGH_CLOTH = 0.88
ROUGH_SILK = 0.48
ROUGH_SMOOTH_SIGMA_PX = 0.8


def dilate_outside_mask_rgb(img: np.ndarray, mask: np.ndarray, radius_px: int = 4) -> np.ndarray:
    """Fill pixels outside mask (within radius_px) with nearest valid pixel color to prevent dark seams."""
    out = img.copy()
    inv = ~mask
    if not inv.any() or not mask.any():
        return out
    dist = np.empty(mask.shape, np.float64)
    indices = np.empty((2, *mask.shape), np.int32)
    distance_transform_edt(inv, return_indices=True, distances=dist, indices=indices)
    fill_zone = inv & (dist <= radius_px)
    out[fill_zone] = img[indices[0][fill_zone], indices[1][fill_zone]]
    return out


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest scan center, choosing the higher index at exact half-pixel ties."""
    axes = [
        (2 * np.arange(count, dtype=np.int64) + 1) * size // (2 * count)
        for count, size in zip(shape, mask.shape, strict=True)
    ]
    return mask[np.ix_(*axes)]


def bake_albedo(
    rgb: np.ndarray,
    valid: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    scan_to_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample at texture pixel centers. Padding never counts as measured color."""
    height, width = valid.shape
    W_a = round(width * ALBEDO_SCALE)
    H_a = round(height * ALBEDO_SCALE)
    ix = np.arange(W_a, dtype=np.float32)
    iy = np.arange(H_a, dtype=np.float32)
    u_uv_a = (ix + 0.5) / float(W_a)
    v_uv_a = 1.0 - (iy + 0.5) / float(H_a)
    col_1d = u_uv_a * float(width) - 0.5
    row_1d = (1.0 - v_uv_a) * float(height) - 0.5
    albedo_rgb = np.empty((H_a, W_a, 3), np.uint8)
    measured = np.empty((H_a, W_a), bool)
    # Only sampling is pointwise. Apply padding once on the full image, across tile seams.
    rows = max(1, 262144 // W_a)
    for start in range(0, H_a, rows):
        tile = slice(start, start + rows)
        col_a, row_a = np.meshgrid(col_1d, row_1d[tile])
        albedo_rgb[tile], measured[tile] = sample_photo(
            rgb, col_a, row_a, flow_dx, flow_dy, scan_to_image
        )
    # Dilate valid cloth edge 6 px outward on supersampled albedo to eliminate seam bleeding
    valid_hr = resize_mask(valid, (H_a, W_a))
    albedo_rgb = dilate_outside_mask_rgb(albedo_rgb, valid_hr & measured, radius_px=6)
    return albedo_rgb, valid_hr, measured


def bake_roughness(response: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """glTF metallic-roughness stores roughness in G, zero metallic in B."""
    feature = gaussian_filter(np.clip(response, 0, 1), sigma=ROUGH_SMOOTH_SIGMA_PX, mode="nearest")
    feature = np.clip(feature, 0.0, 1.0)
    feature[~valid] = 0.0
    roughness = ROUGH_CLOTH - (ROUGH_CLOTH - ROUGH_SILK) * feature
    texture = np.zeros((*valid.shape, 3), dtype=np.uint8)
    texture[..., 1] = np.clip(np.rint(roughness * 255.0), 0, 255).astype(np.uint8)
    return texture, feature
