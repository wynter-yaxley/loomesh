"""Step 2: Prepare the scan frame, relief maps and projection diagnostics."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.options import add_projection_options
from loomesh.core.contracts import PipelineConfig
from loomesh.core.filters import masked_gaussian_filter as norm_gaussian_filter
from loomesh.core.io_ply import vertex_layout
from loomesh.core.scan import (
    ERODE_MM,
    SIGMA_HEIGHT_MM,
    SIGMA_NORMAL_MM,
    ReliefFeatures,
    ScanFrame,
    ScanGrid,
    estimate_scan_frame,
    extract_relief_features,
    rasterize_scan,
)
from loomesh.core.scan import (
    normalize_percentiles as robust_norm,
)
from loomesh.workflows.paths import ArtifactPaths

__all__ = ["main", "norm_gaussian_filter", "robust_norm"]


def _log_features(grid: ScanGrid, features: ReliefFeatures, config: PipelineConfig) -> None:
    spacing = config.grid_spacing_mm
    sigma_pre = config.pre_sigma_mm / spacing
    sigma_h = SIGMA_HEIGHT_MM / spacing
    sigma_n = SIGMA_NORMAL_MM / spacing
    erode_px = max(1, round(ERODE_MM / spacing))

    def stats(name, arr, m):
        vals = arr[m]
        p = np.percentile(vals, [0.5, 5, 50, 95, 99, 99.5])
        print(
            f"  {name}: min={vals.min():.4f}, max={vals.max():.4f}, std={vals.std():.4f}, "
            f"p[0.5,5,50,95,99,99.5]={np.round(p, 4)}"
        )

    print(
        f"Band-pass sigmas: pre={sigma_pre:.1f}px ({config.pre_sigma_mm}mm), "
        f"h_main={sigma_h:.1f}px ({SIGMA_HEIGHT_MM}mm), n_hf={sigma_n:.1f}px ({SIGMA_NORMAL_MM}mm), "
        f"erode={erode_px}px ({ERODE_MM}mm)"
    )

    stats("height_map(valid)", grid.height_mm, grid.valid_mask)
    stats("height_hp_2mm(inner)", features.height_hp, features.inner_mask)
    stats("height_hp_3mm(inner)", features.height_hp_3mm, features.inner_mask)
    stats("height_hp_5mm(inner)", features.height_hp_5mm, features.inner_mask)
    stats("normal_hf_bp(inner)", features.normal_hf, features.inner_mask)
    stats("ply_feat(inner)", features.response, features.inner_mask)


def _save_artifacts(
    ap: ArtifactPaths, frame: ScanFrame, grid: ScanGrid, features: ReliefFeatures
) -> None:
    grid_h, grid_w = frame.shape
    np.savez(
        ap.ply_frame,
        origin=frame.origin.astype(np.float64),
        basis=frame.basis.astype(np.float64),
        u_min=np.float64(frame.u_min),
        u_max=np.float64(frame.u_max),
        v_min=np.float64(frame.v_min),
        v_max=np.float64(frame.v_max),
        mm_per_px=np.float64(frame.spacing_mm_per_px),
        grid_h=np.int32(grid_h),
        grid_w=np.int32(grid_w),
    )
    np.savez_compressed(
        ap.ply_maps,
        height_map=grid.height_mm,
        height_hp=features.height_hp,
        normal_hf=features.normal_hf,
        valid_mask=grid.valid_mask,
        measured_mask=grid.measured_mask,
        inner_mask=features.inner_mask,
        ply_feat=features.response,
    )


def _save_preview(vis_path: Path, grid: ScanGrid, features: ReliefFeatures, pre_sigma_mm: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_mask, height_map = grid.valid_mask, grid.height_mm
    inner_mask, height_hp = features.inner_mask, features.height_hp
    normal_hf, ply_feat = features.normal_hf, features.response
    # 7. Quad visualization (~1800 px wide)
    h_vis = np.where(valid_mask, height_map, np.nan)
    hp_vis = np.where(inner_mask, height_hp, np.nan)
    nhf_vis = np.where(inner_mask, normal_hf, np.nan)
    feat_vis = np.where(inner_mask, ply_feat, np.nan)

    h_lo, h_hi = np.percentile(height_map[valid_mask], [1, 99])
    hp_abs = float(np.percentile(np.abs(height_hp[inner_mask]), 99.5))
    nhf_hi = float(np.percentile(normal_hf[inner_mask], 99.6))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.9), dpi=100, constrained_layout=True)
    fig.patch.set_facecolor("#111111")

    panels = [
        (axes[0], h_vis, "viridis", h_lo, h_hi, "1. Raw height_map (mm)"),
        (
            axes[1],
            hp_vis,
            "RdBu_r",
            -hp_abs,
            hp_abs,
            f"2. height_hp ({pre_sigma_mm:.2f}-{SIGMA_HEIGHT_MM:.1f}mm)",
        ),
        (
            axes[2],
            nhf_vis,
            "inferno",
            0.0,
            nhf_hi,
            f"3. normal_hf ({pre_sigma_mm:.2f}-{SIGMA_NORMAL_MM:.1f}mm)",
        ),
        (axes[3], feat_vis, "gray", 0.0, 1.0, "4. ply_feat (combined [0,1])"),
    ]
    for ax, img, cmap_name, vmin, vmax, title in panels:
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#1a1a1a")
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cbar.ax.yaxis.set_tick_params(color="#cccccc", labelsize=8)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cccccc")

    fig.savefig(vis_path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 2: Build PLY canonical local frame and relief feature maps"
    )
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    add_projection_options(p)
    args = p.parse_args()
    cfg = PipelineConfig(grid_spacing_mm=args.grid_spacing_mm, pre_sigma_mm=args.pre_sigma_mm)
    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    ply_path = ap.raw_ply

    t0 = time.perf_counter()

    # 1. Parse header & memory-map vertices
    n_verts, v_dtype, data_offset = vertex_layout(ply_path)
    verts = np.memmap(ply_path, dtype=v_dtype, mode="r", offset=data_offset, shape=(n_verts,))
    t_map = time.perf_counter()
    print(
        f"PLY vertices={n_verts:,}, dtype_size={v_dtype.itemsize}B, data_offset={data_offset} ({t_map - t0:.2f}s)"
    )

    frame = estimate_scan_frame(verts, cfg.grid_spacing_mm)
    print(
        f"PCA origin={np.round(frame.origin, 4)}, eigvals={np.round(frame.eigenvalues, 2)}, det={np.linalg.det(frame.basis):.6f}"
    )
    print(
        f"Bounds u=[{frame.u_min:.3f}, {frame.u_max:.3f}], v=[{frame.v_min:.3f}, {frame.v_max:.3f}], w=[{frame.w_min:.3f}, {frame.w_max:.3f}]"
    )
    print(f"Grid: {frame.shape[1]} x {frame.shape[0]} (W x H) at {cfg.grid_spacing_mm} mm/px")
    t_bnds = time.perf_counter()
    grid = rasterize_scan(verts, frame)
    t_proj = time.perf_counter()
    print(
        f"Projection done ({t_proj - t_bnds:.2f}s): raw_valid={grid.measured_count:,} ({100 * grid.measured_count / grid.valid_mask.size:.1f}%), "
        f"mean_verts/px={n_verts / grid.measured_count:.2f}, filled_holes={grid.filled_count:,}"
    )

    features = extract_relief_features(grid, cfg.grid_spacing_mm, cfg.pre_sigma_mm)
    _log_features(grid, features, cfg)
    print(f"Feature extraction done ({time.perf_counter() - t_proj:.2f}s)")
    _save_artifacts(ap, frame, grid, features)
    _save_preview(ap.ply_feat_vis, grid, features, cfg.pre_sigma_mm)
    frame_path, maps_path, vis_path = ap.ply_frame, ap.ply_maps, ap.ply_feat_vis
    t_end = time.perf_counter()
    print(
        f"Saved: {frame_path.name} ({frame_path.stat().st_size:,} B), "
        f"{maps_path.name} ({maps_path.stat().st_size:,} B), "
        f"{vis_path.name} ({vis_path.stat().st_size:,} B)"
    )
    print(f"TOTAL_ELAPSED: {t_end - t0:.2f}s")


if __name__ == "__main__":
    main()
