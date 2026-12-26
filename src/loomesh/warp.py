"""Shared pixel-center sampling and displacement in scan grid coordinates."""

import numpy as np


def bilinear_sample_f32(img2d: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = img2d.shape
    xc = np.clip(xs.astype(np.float64), 0.0, w - 1.0)
    yc = np.clip(ys.astype(np.float64), 0.0, h - 1.0)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    v00 = img2d[y0, x0]
    v01 = img2d[y0, x1]
    v10 = img2d[y1, x0]
    v11 = img2d[y1, x1]
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


def bilinear_sample_rgb_u8(rgb_img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w, _ = rgb_img.shape
    xc = np.clip(xs.astype(np.float64), 0.0, w - 1.0)
    yc = np.clip(ys.astype(np.float64), 0.0, h - 1.0)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy
    out = np.empty(xs.shape + (3,), dtype=np.uint8)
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


def map_ply_grid_to_dng(
    col: np.ndarray,
    row: np.ndarray,
    flow_dx: np.ndarray,
    flow_dy: np.ndarray,
    H_ply_to_dng: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact same mapping as step3_finalize_and_map.py:
    (col, row) -> +(flow_dx, flow_dy) -> H_ply_to_dng -> (dng_x, dng_y)
    """
    dxf = bilinear_sample_f32(flow_dx, col, row)
    dyf = bilinear_sample_f32(flow_dy, col, row)
    col_s = col.astype(np.float64) + dxf.astype(np.float64)
    row_s = row.astype(np.float64) + dyf.astype(np.float64)

    H = H_ply_to_dng
    hx = H[0, 0] * col_s + H[0, 1] * row_s + H[0, 2]
    hy = H[1, 0] * col_s + H[1, 1] * row_s + H[1, 2]
    hw = H[2, 0] * col_s + H[2, 1] * row_s + H[2, 2]
    dng_x = hx / hw
    dng_y = hy / hw
    return dng_x, dng_y
