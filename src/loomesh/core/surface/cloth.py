"""Physically scaled weighted biharmonic cloth estimation on pixel-center grids."""

from collections.abc import Iterator

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_fill_holes
from scipy.sparse.linalg import spsolve

CELL_MM = 1.2
MARGIN_MM = 1.5
TPS_LAM1 = 1e-4
EMB_THRESH = 0.08
GAP_EMB_THRESH = 0.03


def select_cloth_anchors(
    feature: np.ndarray,
    measured: np.ndarray,
    normal_hf: np.ndarray,
    spacing: float,
    *,
    fill_holes: bool = True,
) -> tuple[np.ndarray, dict]:
    """Exclude unknown samples, embroidery and conservatively protected interiors."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("invalid grid spacing")
    measured = measured & np.isfinite(feature) & np.isfinite(normal_hf)
    embroidery = feature > EMB_THRESH
    filled = np.asarray(binary_fill_holes(embroidery) if fill_holes else embroidery, dtype=bool)
    radius = max(1, round(MARGIN_MM / spacing))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    exclude = cv2.dilate(filled.astype("u1"), kernel).astype(bool)
    outside = measured & ~exclude
    if outside.sum() < max(9, measured.size * 0.01):
        raise ValueError("insufficient cloth anchors")
    threshold = float(np.percentile(normal_hf[outside], 90))
    gap = measured & ~filled & (feature < GAP_EMB_THRESH) & (normal_hf < threshold)
    anchors = outside | gap
    return anchors, {
        "anchor_fraction": float(anchors.mean()),
        "measured_fraction": float(measured.mean()),
        "gap_count": int((gap & exclude).sum()),
        "gap_nhf_p90": threshold,
        "filled_pixels": int((filled & ~embroidery).sum()),
        "fill_holes": fill_holes,
        "dilate_px": radius,
        "dilate_mm": radius * spacing,
    }


def build_tps_operators(gh: int, gw: int) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Build sparse 1st-order gradient energy G and 2nd-order thin-plate bending energy B."""
    n = gh * gw
    idx = np.arange(n, dtype=np.int32).reshape(gh, gw)

    r_x = np.repeat(np.arange(gh * (gw - 1)), 2)
    c_x = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1).ravel()
    Dx = sparse.csr_matrix((np.tile([-1.0, 1.0], gh * (gw - 1)), (r_x, c_x)), shape=(gh * (gw - 1), n))

    r_y = np.repeat(np.arange((gh - 1) * gw), 2)
    c_y = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1).ravel()
    Dy = sparse.csr_matrix((np.tile([-1.0, 1.0], (gh - 1) * gw), (r_y, c_y)), shape=((gh - 1) * gw, n))
    G = (Dx.T @ Dx + Dy.T @ Dy).tocsc()

    r_xx = np.repeat(np.arange(gh * (gw - 2)), 3)
    c_xx = np.stack([idx[:, :-2].ravel(), idx[:, 1:-1].ravel(), idx[:, 2:].ravel()], axis=1).ravel()
    Dxx = sparse.csr_matrix(
        (np.tile([1.0, -2.0, 1.0], gh * (gw - 2)), (r_xx, c_xx)), shape=(gh * (gw - 2), n)
    )

    r_yy = np.repeat(np.arange((gh - 2) * gw), 3)
    c_yy = np.stack([idx[:-2, :].ravel(), idx[1:-1, :].ravel(), idx[2:, :].ravel()], axis=1).ravel()
    Dyy = sparse.csr_matrix(
        (np.tile([1.0, -2.0, 1.0], (gh - 2) * gw), (r_yy, c_yy)), shape=((gh - 2) * gw, n)
    )

    r_xy = np.repeat(np.arange((gh - 1) * (gw - 1)), 4)
    c_xy = np.stack(
        [idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()],
        axis=1,
    ).ravel()
    Dxy = sparse.csr_matrix(
        (np.tile([1.0, -1.0, -1.0, 1.0], (gh - 1) * (gw - 1)), (r_xy, c_xy)),
        shape=((gh - 1) * (gw - 1), n),
    )
    B = (Dxx.T @ Dxx + 2.0 * (Dxy.T @ Dxy) + Dyy.T @ Dyy).tocsc()
    return G, B


def downsample_weighted(arr: np.ndarray, mask: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    H_p, W_p = arr.shape
    gh = (H_p + step - 1) // step
    gw = (W_p + step - 1) // step
    rr = np.arange(H_p) * gh // H_p
    cc = np.arange(W_p) * gw // W_p
    gidx = (rr[:, None] * gw + cc[None, :]).ravel()
    m = mask.ravel()
    tot = np.bincount(gidx, minlength=gh * gw)
    cnt = np.bincount(gidx[m], minlength=gh * gw)
    sh = np.bincount(gidx[m], weights=arr.ravel()[m].astype(np.float64), minlength=gh * gw)
    h_ds = np.zeros(gh * gw, dtype=np.float64)
    w_ds = np.zeros(gh * gw, dtype=np.float64)
    ok = cnt > 0
    h_ds[ok] = sh[ok] / cnt[ok]
    w_ds[ok] = cnt[ok] / tot[ok]
    return h_ds.reshape(gh, gw), w_ds.reshape(gh, gw)


def _reconstruct(grid, shape, step, rows):
    h, w = shape

    def coordinates(n, cells):
        # Distribute a partial cell over the axis and interpolate at actual bin centers.
        indices = np.arange(n) * cells // n
        centers = np.bincount(indices, np.arange(n)) / np.bincount(indices)
        extended = np.r_[centers[0] - step, centers, centers[-1] + step]
        return np.interp(np.arange(n), extended, np.arange(cells + 2) + 1).astype("f4")

    x, y = coordinates(w, grid.shape[1]), coordinates(h, grid.shape[0])
    grid = np.pad(grid, 2, mode="reflect", reflect_type="odd")
    surface = np.empty(shape, "f4")
    for start in range(0, h, rows):
        stop = min(start + rows, h)
        mx, my = np.meshgrid(x, y[start:stop])
        surface[start:stop] = cv2.remap(
            grid, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return surface


def iter_cloth_surface_fits(
    height: np.ndarray,
    anchors: np.ndarray,
    spacing: float,
    candidates: tuple[float, ...],
    *,
    step_px: int | None = None,
    chunk_rows: int = 512,
) -> Iterator[tuple[np.ndarray, dict]]:
    """One operator build per sweep. Regularization uses the original 1.2 mm reference cell."""
    if not np.isfinite(spacing) or spacing <= 0 or chunk_rows < 1:
        raise ValueError("invalid fit spacing or chunk")
    step = max(1, round(CELL_MM / spacing)) if step_px is None else step_px
    if step < 1 or not np.isfinite(height[anchors]).all():
        raise ValueError("invalid fit support")
    sampled, weights = downsample_weighted(height, anchors, step)
    cells = np.argwhere(weights > 0)
    if min(weights.shape) < 3 or len(cells) < 6 or np.linalg.matrix_rank(cells - cells.mean(axis=0)) < 2:
        raise ValueError("insufficient distributed cloth anchors")
    G, B = build_tps_operators(*weights.shape)
    rhs = (sampled * weights).ravel()
    scale = CELL_MM / (spacing * step)
    lam1 = TPS_LAM1 * scale**2
    base = sparse.diags(weights.ravel(), format="csc") + lam1 * G
    for value in candidates:
        if not np.isfinite(value) or value <= 0:
            raise ValueError("invalid bending penalty")
        lam2 = value * scale**4
        A = (base + lam2 * B).tocsc()
        grid = spsolve(A, rhs, permc_spec="MMD_AT_PLUS_A").reshape(weights.shape).astype("f4")
        if not np.isfinite(grid).all():
            raise ValueError("non-finite TPS fit")
        yield (
            _reconstruct(grid, height.shape, step, chunk_rows),
            {
                "mm_per_px": spacing,
                "step_px": step,
                "cell_mm": step * spacing,
                "grid_shape_wh": list(weights.shape[::-1]),
                "lam1": lam1,
                "lam2": value,
                "effective_lam2": lam2,
                "reference_cell_mm": CELL_MM,
                "occupied_fraction": float((weights > 0).mean()),
            },
        )
