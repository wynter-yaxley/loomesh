"""Project structured scan vertices onto a local grid and extract relief cues."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion

from loomesh.core.filters import masked_gaussian_filter
from loomesh.core.geometry import pca_frame

SAMPLE_COUNT = 250_000
CHUNK_SIZE = 2_000_000

# Band-pass scales (tuned to suppress ~15-25mm cloth folds & 1px scan speckle while preserving 0.2-3mm embroidery relief)
SIGMA_HEIGHT_MM = 2.0  # ~13.3 px high-pass cutoff for height relief
SIGMA_HEIGHT_CHECK_MM = 3.0
SIGMA_HEIGHT_WIDE_MM = 5.0
SIGMA_NORMAL_MM = 2.0  # ~13.3 px high-pass cutoff for local normals
ERODE_MM = 2.0  # ~13 px inward margin to avoid cloth-edge artifacts


@dataclass(frozen=True)
class ScanFrame:
    """Rows of basis give u/v/w axes. Image rows descend from v_max."""

    origin: np.ndarray
    basis: np.ndarray
    eigenvalues: np.ndarray
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    w_min: float
    w_max: float
    spacing_mm_per_px: float

    @property
    def shape(self) -> tuple[int, int]:
        return (
            int(np.ceil((self.v_max - self.v_min) / self.spacing_mm_per_px)) + 1,
            int(np.ceil((self.u_max - self.u_min) / self.spacing_mm_per_px)) + 1,
        )


@dataclass(frozen=True)
class ScanGrid:
    height_mm: np.ndarray
    normal_u: np.ndarray
    normal_v: np.ndarray
    valid_mask: np.ndarray
    measured_mask: np.ndarray
    measured_count: int
    filled_count: int


@dataclass(frozen=True)
class ReliefFeatures:
    height_hp: np.ndarray
    normal_hf: np.ndarray
    inner_mask: np.ndarray
    response: np.ndarray
    height_hp_3mm: np.ndarray
    height_hp_5mm: np.ndarray


def _project_chunk(vc, origin, basis):
    dx = vc["x"] - origin[0]
    dy = vc["y"] - origin[1]
    dz = vc["z"] - origin[2]
    return _rotate(dx, dy, dz, basis)


def _rotate(x, y, z, basis):
    return tuple(x * axis[0] + y * axis[1] + z * axis[2] for axis in basis)


def estimate_scan_frame(vertices: np.ndarray, spacing_mm_per_px: float) -> ScanFrame:
    """Estimate PCA on a sample, then measure exact bounds across all points."""
    vs = vertices[:: max(1, len(vertices) // SAMPLE_COUNT)]
    p_s = np.column_stack((vs["x"], vs["y"], vs["z"])).astype(np.float64)
    n_s = np.column_stack((vs["nx"], vs["ny"], vs["nz"])).astype(np.float64)

    origin, basis, eigvals = pca_frame(p_s, n_s)

    basis_f32 = basis.astype(np.float32)
    origin_f32 = origin.astype(np.float32)
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for start in range(0, len(vertices), CHUNK_SIZE):
        coords = _project_chunk(vertices[start : start + CHUNK_SIZE], origin_f32, basis_f32)
        for i, component in enumerate(coords):
            lower[i] = min(lower[i], float(component.min()))
            upper[i] = max(upper[i], float(component.max()))
    return ScanFrame(
        origin,
        basis,
        eigvals,
        lower[0],
        upper[0],
        lower[1],
        upper[1],
        lower[2],
        upper[2],
        spacing_mm_per_px,
    )


def rasterize_scan(vertices: np.ndarray, frame: ScanFrame) -> ScanGrid:
    """Average the projected height and normals in each observed raster cell."""
    grid_h, grid_w = frame.shape
    n_pix = grid_h * grid_w
    count = np.zeros(n_pix, dtype=np.int32)
    sums = np.zeros((4, n_pix), dtype=np.float64)
    basis = frame.basis.astype(np.float32)
    origin = frame.origin.astype(np.float32)
    inv_res = np.float32(1.0 / frame.spacing_mm_per_px)
    for start in range(0, len(vertices), CHUNK_SIZE):
        chunk = vertices[start : start + CHUNK_SIZE]
        u, v, w = _project_chunk(chunk, origin, basis)
        col = np.clip(np.rint((u - np.float32(frame.u_min)) * inv_res).astype(np.int32), 0, grid_w - 1)
        row = np.clip(np.rint((np.float32(frame.v_max) - v) * inv_res).astype(np.int32), 0, grid_h - 1)
        idx = row * grid_w + col
        count += np.bincount(idx, minlength=n_pix).astype(np.int32)
        normals = _rotate(chunk["nx"], chunk["ny"], chunk["nz"], basis)
        for channel, weights in enumerate((w, *normals)):
            sums[channel] += np.bincount(idx, weights=weights, minlength=n_pix)

    count = count.reshape(frame.shape)
    raw_valid = count > 0
    inv_cnt = np.zeros(frame.shape, dtype=np.float64)
    inv_cnt[raw_valid] = 1.0 / count[raw_valid]
    maps = [(s.reshape(frame.shape) * inv_cnt).astype(np.float32) for s in sums]
    return _fill_scan_grid(maps, raw_valid)


def _fill_scan_grid(maps, raw_valid):
    height_map, nu_map, nv_map, nw_map = maps
    # Lightweight fill for isolated 1-2 px interior holes
    closed_mask = binary_closing(raw_valid, structure=np.ones((5, 5), dtype=bool))
    hole_mask = closed_mask & (~raw_valid)
    hole_n = int(hole_mask.sum())
    raw_mask_f = raw_valid.astype(np.float32)
    if hole_n > 0:
        for arr in (height_map, nu_map, nv_map, nw_map):
            filled = masked_gaussian_filter(arr, raw_mask_f, sigma=1.2)
            arr[hole_mask] = filled[hole_mask]

    valid_mask = closed_mask
    n_len = np.sqrt(nu_map**2 + nv_map**2 + nw_map**2)
    good_n = valid_mask & (n_len > 1e-6)
    nu_map[good_n] /= n_len[good_n]
    nv_map[good_n] /= n_len[good_n]
    nw_map[good_n] /= n_len[good_n]

    return ScanGrid(height_map, nu_map, nv_map, valid_mask, raw_valid, int(raw_valid.sum()), hole_n)


def normalize_percentiles(arr: np.ndarray, mask: np.ndarray, lo_p: float, hi_p: float) -> np.ndarray:
    vals = arr[mask]
    lo = float(np.percentile(vals, lo_p))
    hi = float(np.percentile(vals, hi_p))
    if hi <= lo + 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def extract_relief_features(
    grid: ScanGrid,
    spacing_mm_per_px: float,
    pre_sigma_mm: float,
) -> ReliefFeatures:
    """Suppress cloth-scale folds before blending height and local normal changes."""
    nu_map, nv_map = grid.normal_u, grid.normal_v
    height_map, valid_mask = grid.height_mm, grid.valid_mask

    mask_f = valid_mask.astype(np.float32)
    sigma_pre = pre_sigma_mm / spacing_mm_per_px  # 1.0 px
    sigma_h = SIGMA_HEIGHT_MM / spacing_mm_per_px  # 13.3 px (2.0 mm)
    sigma_h_3 = SIGMA_HEIGHT_CHECK_MM / spacing_mm_per_px
    sigma_h_5 = SIGMA_HEIGHT_WIDE_MM / spacing_mm_per_px
    sigma_n = SIGMA_NORMAL_MM / spacing_mm_per_px  # 13.3 px (2.0 mm)

    # Multi-scale height high-pass diagnostics
    h_pre = masked_gaussian_filter(height_map, mask_f, sigma=sigma_pre)
    height_hp = (h_pre - masked_gaussian_filter(height_map, mask_f, sigma=sigma_h)) * mask_f
    h_hp_3 = (h_pre - masked_gaussian_filter(height_map, mask_f, sigma=sigma_h_3)) * mask_f
    h_hp_5 = (h_pre - masked_gaussian_filter(height_map, mask_f, sigma=sigma_h_5)) * mask_f

    # Band-pass high-frequency normal tilt (suppresses both 1px mesh speckle and wide cloth folds)
    nu_pre = masked_gaussian_filter(nu_map, mask_f, sigma=sigma_pre)
    nv_pre = masked_gaussian_filter(nv_map, mask_f, sigma=sigma_pre)
    nu_bg = masked_gaussian_filter(nu_map, mask_f, sigma=sigma_n)
    nv_bg = masked_gaussian_filter(nv_map, mask_f, sigma=sigma_n)
    normal_hf = np.sqrt((nu_pre - nu_bg) ** 2 + (nv_pre - nv_bg) ** 2).astype(np.float32) * mask_f

    # Erode valid_mask inward by ~2 mm (13 px) to suppress cloth-edge artifacts
    erode_px = max(1, round(ERODE_MM / spacing_mm_per_px))
    y_e, x_e = np.ogrid[-erode_px : erode_px + 1, -erode_px : erode_px + 1]
    disk = (x_e * x_e + y_e * y_e) <= erode_px * erode_px
    inner_mask = binary_erosion(valid_mask, structure=disk)
    # Combine positive relative height (30%) and band-pass normal change (70%)
    pos_h = np.maximum(height_hp, 0.0).astype(np.float32)
    pos_h_norm = normalize_percentiles(pos_h, inner_mask, lo_p=50.0, hi_p=99.5)
    norm_hf_norm = normalize_percentiles(normal_hf, inner_mask, lo_p=30.0, hi_p=99.6)
    ply_feat = np.clip(0.30 * pos_h_norm + 0.70 * norm_hf_norm, 0.0, 1.0).astype(np.float32)
    ply_feat *= inner_mask.astype(np.float32)

    return ReliefFeatures(height_hp, normal_hf, inner_mask, ply_feat, h_hp_3, h_hp_5)
