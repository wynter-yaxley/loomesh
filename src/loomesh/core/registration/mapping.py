"""Shared pixel-center sampling and displacement in scan grid coordinates."""

import numpy as np


def _bilinear_indices(shape, xs, ys):
    h, w = shape[:2]
    xc = np.clip(xs.astype(np.float64, copy=False), 0.0, w - 1.0)
    yc = np.clip(ys.astype(np.float64, copy=False), 0.0, h - 1.0)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    return x0, y0, x1, y1, wx, wy


def bilinear_sample_f32(img2d: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return _interpolate(img2d, *_bilinear_indices(img2d.shape, xs, ys))


def _interpolate(img2d, x0, y0, x1, y1, wx, wy):
    v00 = img2d[y0, x0]
    v01 = img2d[y0, x1]
    v10 = img2d[y1, x0]
    v11 = img2d[y1, x1]
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


def bilinear_sample_rgb_u8(rgb_img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1, wx, wy = _bilinear_indices(rgb_img.shape, xs, ys)
    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy
    out = np.empty((*xs.shape, 3), dtype=np.uint8)
    for c in range(3):
        ch = rgb_img[..., c]
        val = (
            ch[y0, x0].astype(np.float32) * w00
            + ch[y0, x1].astype(np.float32) * w01
            + ch[y1, x0].astype(np.float32) * w10
            + ch[y1, x1].astype(np.float32) * w11
        )
        out[..., c] = np.clip(np.rint(val), 0, 255).astype(np.uint8)
    return out


def map_scan_grid_to_image(
    col: np.ndarray,
    row: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    H_ply_to_dng: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Displace on the scan grid before projection. Invalid projections return NaN."""
    valid = _inside(col, row, flow_dx.shape)
    x, y = np.where(valid, col, 0.0), np.where(valid, row, 0.0)
    weights = _bilinear_indices(flow_dx.shape, x, y)
    x1 = x.astype(np.float64, copy=False) + _interpolate(flow_dx, *weights)
    y1 = y.astype(np.float64, copy=False) + _interpolate(flow_dy, *weights)
    del weights
    H = H_ply_to_dng
    with np.errstate(invalid="ignore", over="ignore"):
        den = H[2, 0] * x1 + H[2, 1] * y1 + H[2, 2]
        valid &= np.isfinite(den) & (np.abs(den) > 1e-10)

        def project(i):
            v = H[i, 0] * x1 + H[i, 1] * y1 + H[i, 2]
            return np.divide(v, den, where=valid, out=np.full_like(den, np.nan))

        return project(0), project(1)


def _inside(x, y, shape):
    h, w = shape[:2]
    return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def sample_photo(
    image: np.ndarray,
    col: np.ndarray,
    row: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    H: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear RGB or scalar samples and a measurement mask. Fill invalid samples with zero."""
    x, y = map_scan_grid_to_image(col, row, flow_dx, flow_dy, H)
    return sample_image(image, x, y)


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest scan center, choosing the higher index at exact half-pixel ties."""
    axes = [
        (2 * np.arange(count, dtype=np.int64) + 1) * size // (2 * count)
        for count, size in zip(shape, mask.shape, strict=True)
    ]
    return mask[np.ix_(*axes)]


GRID_TILE_PIXELS = 262144


def sample_photo_grid(
    image: np.ndarray, flow_dx: np.ndarray, flow_dy: np.ndarray, H: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a regular scan or UV grid at texel centers, keeping weights local to a tile."""
    h, w = shape
    x = (np.arange(w) + 0.5) * flow_dx.shape[1] / w - 0.5
    y = (np.arange(h) + 0.5) * flow_dx.shape[0] / h - 0.5
    out = np.empty((*shape, *image.shape[2:]), dtype=image.dtype)
    valid = np.empty(shape, bool)
    rows = max(1, GRID_TILE_PIXELS // w)
    for start in range(0, h, rows):
        tile = slice(start, start + rows)
        out[tile], valid[tile] = sample_photo(image, x[None, :], y[tile, None], flow_dx, flow_dy, H)
    return out, valid


def sample_image(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample precomputed photo coordinates, checking each image's actual extent."""
    valid = _inside(x, y, image.shape)
    sample = bilinear_sample_rgb_u8 if image.ndim == 3 else bilinear_sample_f32
    values = sample(image, np.where(valid, x, 0.0), np.where(valid, y, 0.0))
    values[~valid] = 0
    return values, valid


def selected_flow(alignment: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Never apply diagnostic flow without an explicit registration decision."""
    mode = str(alignment.get("chosen_mode", ""))
    if mode == "homog":
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    if mode != "homog_plus_rbf":
        raise ValueError("unknown alignment mode")
    dx, dy = alignment["flow_dx"], alignment["flow_dy"]
    if dx.shape != shape or dy.shape != shape:
        raise ValueError("incompatible flow grid")
    return dx, dy
