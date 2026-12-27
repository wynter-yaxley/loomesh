"""Project structured scan vertices onto a local grid and extract relief cues."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion

from loomesh.core.filters import masked_gaussian_filter
from loomesh.core.geometry import grid_coordinates, pca_frame, project_local, project_normals
from loomesh.core.raster import CHUNK_SIZE, ScanAccumulator

SAMPLE_COUNT = 250_000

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
    edge_snap: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        col, row = grid_coordinates(
            np.asarray(self.u_max),
            np.asarray(self.v_min),
            self.u_min,
            self.v_max,
            self.spacing_mm_per_px,
            self.edge_snap,
        )
        return int(np.ceil(row)) + 1, int(np.ceil(col)) + 1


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


def estimate_scan_frame(vertices: np.ndarray, spacing_mm_per_px: float) -> ScanFrame:
    """Estimate PCA on a sample, then measure exact bounds across all points."""
    vs = vertices[:: max(1, len(vertices) // SAMPLE_COUNT)]
    p_s = np.column_stack((vs["x"], vs["y"], vs["z"])).astype(np.float64)
    n_s = np.column_stack((vs["nx"], vs["ny"], vs["nz"])).astype(np.float64)

    origin, basis, eigvals = pca_frame(p_s, n_s)

    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for start in range(0, len(vertices), CHUNK_SIZE):
        coords = project_local(vertices[start : start + CHUNK_SIZE], origin, basis)
        for i, component in enumerate(coords):
            lower[i] = min(lower[i], float(component.min()))
            upper[i] = max(upper[i], float(component.max()))
    # Sum the two endpoint rounding bounds in the projected PLY coordinate system.
    span = (upper[:2] - lower[:2]) / spacing_mm_per_px
    bound = np.abs(origin) + np.maximum(abs(lower), abs(upper)) @ abs(basis)
    ulps = np.array([np.spacing(vertices.dtype[k].type(x)) for k, x in zip("xyz", bound, strict=True)])
    tolerance = np.minimum(abs(basis[:2]) @ ulps / spacing_mm_per_px, 1e-3)
    edge_snap = np.where(np.abs(span - np.rint(span)) <= tolerance, span, 0.0)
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
        edge_snap,
    )


def rasterize_scan(vertices: np.ndarray, frame: ScanFrame) -> ScanGrid:
    """Average the projected height and normals in each observed raster cell."""
    grid = ScanAccumulator(frame.shape, height=True)
    for start in range(0, len(vertices), CHUNK_SIZE):
        chunk = vertices[start : start + CHUNK_SIZE]
        u, v, w = project_local(chunk, frame.origin, frame.basis)
        col, row = grid_coordinates(
            u, v, frame.u_min, frame.v_max, frame.spacing_mm_per_px, frame.edge_snap
        )
        grid.add(col, row, *project_normals(chunk, frame.basis), w)
    maps, measured, valid, _ = grid.resolve()
    return ScanGrid(
        maps[3], maps[0], maps[1], valid, measured, int(measured.sum()), int((valid & ~measured).sum())
    )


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
