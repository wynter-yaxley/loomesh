import argparse
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, binary_closing, binary_erosion
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

MM_PER_PX = 0.15
SAMPLE_COUNT = 250_000
CHUNK_SIZE = 2_000_000

# Band-pass scales (tuned to suppress ~15-25mm cloth folds & 1px scan speckle while preserving 0.2-3mm embroidery relief)
SIGMA_PRE_MM = 0.15      # 1.0 px gentle denoising
SIGMA_HEIGHT_MM = 2.0    # ~13.3 px high-pass cutoff for height relief
SIGMA_HEIGHT_CHECK_MM = 3.0
SIGMA_HEIGHT_WIDE_MM = 5.0
SIGMA_NORMAL_MM = 2.0    # ~13.3 px high-pass cutoff for local normals
ERODE_MM = 2.0           # ~13 px inward margin to avoid cloth-edge artifacts

PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def parse_ply_vertex_layout(path: Path):
    """Parse binary_little_endian PLY header to get vertex count, dtype, and data offset."""
    n_verts = None
    in_vertex = False
    is_little = False
    props = []
    with open(path, "rb") as f:
        while True:
            line_b = f.readline()
            if not line_b:
                raise ValueError("Unexpected EOF before end_header")
            line = line_b.decode("ascii").strip()
            if line == "end_header":
                data_offset = f.tell()
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                if parts[1] != "binary_little_endian":
                    raise ValueError(f"Unsupported PLY format: {line}")
                is_little = True
            elif parts[0] == "element":
                if parts[1] == "vertex":
                    n_verts = int(parts[2])
                    in_vertex = True
                else:
                    in_vertex = False
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List property not supported for vertex: {line}")
                t_code = "<" + PLY_TYPE_MAP[parts[1]]
                props.append((parts[2], t_code))
    if not is_little or n_verts is None or not props:
        raise ValueError("Failed to parse valid binary_little_endian vertex layout")
    return n_verts, np.dtype(props), data_offset


def norm_gaussian_filter(arr: np.ndarray, mask_f: np.ndarray, sigma: float) -> np.ndarray:
    num = gaussian_filter(arr * mask_f, sigma=sigma, mode="nearest")
    den = gaussian_filter(mask_f, sigma=sigma, mode="nearest")
    out = np.zeros_like(arr, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-6)
    return out


def robust_norm(arr: np.ndarray, mask: np.ndarray, lo_p: float, hi_p: float) -> np.ndarray:
    vals = arr[mask]
    lo = float(np.percentile(vals, lo_p))
    hi = float(np.percentile(vals, hi_p))
    if hi <= lo + 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description="Step 2: Build PLY canonical local frame and relief feature maps")
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--ply", type=Path, default=None, help="Optional override for input PLY file")
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply)
    ap.ensure_dirs()
    ply_path = ap.raw_ply

    t0 = time.perf_counter()

    # 1. Parse header & memory-map vertices
    n_verts, v_dtype, data_offset = parse_ply_vertex_layout(ply_path)
    verts = np.memmap(ply_path, dtype=v_dtype, mode="r", offset=data_offset, shape=(n_verts,))
    t_map = time.perf_counter()
    print(f"PLY vertices={n_verts:,}, dtype_size={v_dtype.itemsize}B, data_offset={data_offset} ({t_map - t0:.2f}s)")

    # 2. Sampled PCA for canonical right-handed local frame
    step = max(1, n_verts // SAMPLE_COUNT)
    vs = verts[::step]
    p_s = np.column_stack((vs["x"], vs["y"], vs["z"])).astype(np.float64)
    n_s = np.column_stack((vs["nx"], vs["ny"], vs["nz"])).astype(np.float64)

    origin = p_s.mean(axis=0)
    pc = p_s - origin
    cov = (pc.T @ pc) / max(1, len(pc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pc1 = eigvecs[:, 0] / np.linalg.norm(eigvecs[:, 0])
    pc3 = eigvecs[:, 2] / np.linalg.norm(eigvecs[:, 2])

    # Align PC3 with mean vertex normal
    n_mean = n_s.mean(axis=0)
    if np.dot(pc3, n_mean) < 0.0:
        pc3 = -pc3

    # Canonical sign for PC1
    if pc1[int(np.argmax(np.abs(pc1)))] < 0.0:
        pc1 = -pc1

    # Right-handed basis: PC1 x PC2 = PC3 <=> PC2 = PC3 x PC1
    pc2 = np.cross(pc3, pc1)
    pc2 /= np.linalg.norm(pc2)
    basis = np.vstack((pc1, pc2, pc3)).astype(np.float64)  # rows = [PC1, PC2, PC3]
    det = float(np.linalg.det(basis))
    t_pca = time.perf_counter()
    print(f"PCA origin={np.round(origin, 4)}, eigvals={np.round(eigvals, 2)}, det={det:.6f} ({t_pca - t_map:.2f}s)")
    print(f"  PC1={np.round(pc1, 6)}")
    print(f"  PC2={np.round(pc2, 6)}")
    print(f"  PC3={np.round(pc3, 6)}  dot(PC3, mean_n)={np.dot(pc3, n_mean / np.linalg.norm(n_mean)):.4f}")

    # 3. Pass 1: exact (u, v, w) bounds across all vertices
    basis_f32 = basis.astype(np.float32)
    origin_f32 = origin.astype(np.float32)
    u_min = v_min = w_min = np.inf
    u_max = v_max = w_max = -np.inf

    for start in range(0, n_verts, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_verts)
        vc = verts[start:end]
        dx = vc["x"] - origin_f32[0]
        dy = vc["y"] - origin_f32[1]
        dz = vc["z"] - origin_f32[2]
        u = dx * basis_f32[0, 0] + dy * basis_f32[0, 1] + dz * basis_f32[0, 2]
        v = dx * basis_f32[1, 0] + dy * basis_f32[1, 1] + dz * basis_f32[1, 2]
        w = dx * basis_f32[2, 0] + dy * basis_f32[2, 1] + dz * basis_f32[2, 2]
        u_min = min(u_min, float(u.min()))
        u_max = max(u_max, float(u.max()))
        v_min = min(v_min, float(v.min()))
        v_max = max(v_max, float(v.max()))
        w_min = min(w_min, float(w.min()))
        w_max = max(w_max, float(w.max()))

    grid_w = int(np.ceil((u_max - u_min) / MM_PER_PX)) + 1
    grid_h = int(np.ceil((v_max - v_min) / MM_PER_PX)) + 1
    n_pix = grid_h * grid_w
    t_bnds = time.perf_counter()
    print(f"Bounds u=[{u_min:.3f}, {u_max:.3f}] ({u_max-u_min:.2f} mm), "
          f"v=[{v_min:.3f}, {v_max:.3f}] ({v_max-v_min:.2f} mm), "
          f"w=[{w_min:.3f}, {w_max:.3f}] ({w_max-w_min:.2f} mm)")
    print(f"Grid: {grid_w} x {grid_h} (W x H) at {MM_PER_PX} mm/px ({t_bnds - t_pca:.2f}s)")

    # 4. Pass 2: project all vertices and accumulate height + local normals
    count = np.zeros(n_pix, dtype=np.int32)
    sum_w = np.zeros(n_pix, dtype=np.float64)
    sum_nu = np.zeros(n_pix, dtype=np.float64)
    sum_nv = np.zeros(n_pix, dtype=np.float64)
    sum_nw = np.zeros(n_pix, dtype=np.float64)
    inv_res = np.float32(1.0 / MM_PER_PX)

    for start in range(0, n_verts, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_verts)
        vc = verts[start:end]
        dx = vc["x"] - origin_f32[0]
        dy = vc["y"] - origin_f32[1]
        dz = vc["z"] - origin_f32[2]
        u = dx * basis_f32[0, 0] + dy * basis_f32[0, 1] + dz * basis_f32[0, 2]
        v = dx * basis_f32[1, 0] + dy * basis_f32[1, 1] + dz * basis_f32[1, 2]
        w = dx * basis_f32[2, 0] + dy * basis_f32[2, 1] + dz * basis_f32[2, 2]

        col = np.clip(np.rint((u - np.float32(u_min)) * inv_res).astype(np.int32), 0, grid_w - 1)
        row = np.clip(np.rint((np.float32(v_max) - v) * inv_res).astype(np.int32), 0, grid_h - 1)
        idx = row * grid_w + col

        nx = vc["nx"]
        ny = vc["ny"]
        nz = vc["nz"]
        nu = nx * basis_f32[0, 0] + ny * basis_f32[0, 1] + nz * basis_f32[0, 2]
        nv = nx * basis_f32[1, 0] + ny * basis_f32[1, 1] + nz * basis_f32[1, 2]
        nw = nx * basis_f32[2, 0] + ny * basis_f32[2, 1] + nz * basis_f32[2, 2]

        count += np.bincount(idx, minlength=n_pix).astype(np.int32)
        sum_w += np.bincount(idx, weights=w, minlength=n_pix)
        sum_nu += np.bincount(idx, weights=nu, minlength=n_pix)
        sum_nv += np.bincount(idx, weights=nv, minlength=n_pix)
        sum_nw += np.bincount(idx, weights=nw, minlength=n_pix)

    count = count.reshape(grid_h, grid_w)
    raw_valid = count > 0
    raw_valid_n = int(raw_valid.sum())
    mean_v_per_px = float(count[raw_valid].mean())

    height_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    nu_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    nv_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    nw_map = np.zeros((grid_h, grid_w), dtype=np.float32)

    inv_cnt = np.zeros((grid_h, grid_w), dtype=np.float64)
    inv_cnt[raw_valid] = 1.0 / count[raw_valid]
    height_map[raw_valid] = (sum_w.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid])
    nu_map[raw_valid] = (sum_nu.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid])
    nv_map[raw_valid] = (sum_nv.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid])
    nw_map[raw_valid] = (sum_nw.reshape(grid_h, grid_w)[raw_valid] * inv_cnt[raw_valid])

    # Lightweight fill for isolated 1-2 px interior holes
    closed_mask = binary_closing(raw_valid, structure=np.ones((5, 5), dtype=bool))
    hole_mask = closed_mask & (~raw_valid)
    hole_n = int(hole_mask.sum())
    raw_mask_f = raw_valid.astype(np.float32)
    if hole_n > 0:
        for arr in (height_map, nu_map, nv_map, nw_map):
            filled = norm_gaussian_filter(arr, raw_mask_f, sigma=1.2)
            arr[hole_mask] = filled[hole_mask]

    valid_mask = closed_mask
    n_len = np.sqrt(nu_map ** 2 + nv_map ** 2 + nw_map ** 2)
    good_n = valid_mask & (n_len > 1e-6)
    nu_map[good_n] /= n_len[good_n]
    nv_map[good_n] /= n_len[good_n]
    nw_map[good_n] /= n_len[good_n]

    t_proj = time.perf_counter()
    print(f"Projection done ({t_proj - t_bnds:.2f}s): raw_valid={raw_valid_n:,} ({100*raw_valid_n/n_pix:.1f}%), "
          f"mean_verts/px={mean_v_per_px:.2f}, filled_holes={hole_n:,}")

    # 5. Band-pass wrinkle removal + embroidery relief feature extraction
    mask_f = valid_mask.astype(np.float32)
    sigma_pre = SIGMA_PRE_MM / MM_PER_PX        # 1.0 px
    sigma_h = SIGMA_HEIGHT_MM / MM_PER_PX       # 13.3 px (2.0 mm)
    sigma_h_3 = SIGMA_HEIGHT_CHECK_MM / MM_PER_PX
    sigma_h_5 = SIGMA_HEIGHT_WIDE_MM / MM_PER_PX
    sigma_n = SIGMA_NORMAL_MM / MM_PER_PX       # 13.3 px (2.0 mm)

    # Multi-scale height high-pass diagnostics
    h_pre = norm_gaussian_filter(height_map, mask_f, sigma=sigma_pre)
    height_hp = (h_pre - norm_gaussian_filter(height_map, mask_f, sigma=sigma_h)) * mask_f
    h_hp_3 = (h_pre - norm_gaussian_filter(height_map, mask_f, sigma=sigma_h_3)) * mask_f
    h_hp_5 = (h_pre - norm_gaussian_filter(height_map, mask_f, sigma=sigma_h_5)) * mask_f

    # Band-pass high-frequency normal tilt (suppresses both 1px mesh speckle and wide cloth folds)
    nu_pre = norm_gaussian_filter(nu_map, mask_f, sigma=sigma_pre)
    nv_pre = norm_gaussian_filter(nv_map, mask_f, sigma=sigma_pre)
    nu_bg = norm_gaussian_filter(nu_map, mask_f, sigma=sigma_n)
    nv_bg = norm_gaussian_filter(nv_map, mask_f, sigma=sigma_n)
    normal_hf = np.sqrt((nu_pre - nu_bg) ** 2 + (nv_pre - nv_bg) ** 2).astype(np.float32) * mask_f

    # Erode valid_mask inward by ~2 mm (13 px) to suppress cloth-edge artifacts
    erode_px = max(1, int(round(ERODE_MM / MM_PER_PX)))
    y_e, x_e = np.ogrid[-erode_px:erode_px + 1, -erode_px:erode_px + 1]
    disk = (x_e * x_e + y_e * y_e) <= erode_px * erode_px
    inner_mask = binary_erosion(valid_mask, structure=disk)

    def stats(name, arr, m):
        vals = arr[m]
        p = np.percentile(vals, [0.5, 5, 50, 95, 99, 99.5])
        print(f"  {name}: min={vals.min():.4f}, max={vals.max():.4f}, std={vals.std():.4f}, "
              f"p[0.5,5,50,95,99,99.5]={np.round(p, 4)}")

    print(f"Band-pass sigmas: pre={sigma_pre:.1f}px ({SIGMA_PRE_MM}mm), "
          f"h_main={sigma_h:.1f}px ({SIGMA_HEIGHT_MM}mm), n_hf={sigma_n:.1f}px ({SIGMA_NORMAL_MM}mm), "
          f"erode={erode_px}px ({ERODE_MM}mm)")
    stats("height_map(valid)", height_map, valid_mask)
    stats("height_hp_2mm(inner)", height_hp, inner_mask)
    stats("height_hp_3mm(inner)", h_hp_3, inner_mask)
    stats("height_hp_5mm(inner)", h_hp_5, inner_mask)
    stats("normal_hf_bp(inner)", normal_hf, inner_mask)

    # Combine positive relative height (30%) and band-pass normal change (70%)
    pos_h = np.maximum(height_hp, 0.0).astype(np.float32)
    pos_h_norm = robust_norm(pos_h, inner_mask, lo_p=50.0, hi_p=99.5)
    norm_hf_norm = robust_norm(normal_hf, inner_mask, lo_p=30.0, hi_p=99.6)
    ply_feat = np.clip(0.30 * pos_h_norm + 0.70 * norm_hf_norm, 0.0, 1.0).astype(np.float32)
    ply_feat *= inner_mask.astype(np.float32)
    stats("ply_feat(inner)", ply_feat, inner_mask)

    t_feat = time.perf_counter()
    print(f"Feature extraction done ({t_feat - t_proj:.2f}s)")

    # 6. Save canonical artifacts
    frame_path = ap.ply_frame
    maps_path = ap.ply_maps
    vis_path = ap.ply_feat_vis

    np.savez(
        frame_path,
        origin=origin.astype(np.float64),
        basis=basis.astype(np.float64),
        u_min=np.float64(u_min),
        u_max=np.float64(u_max),
        v_min=np.float64(v_min),
        v_max=np.float64(v_max),
        mm_per_px=np.float64(MM_PER_PX),
        grid_h=np.int32(grid_h),
        grid_w=np.int32(grid_w),
    )
    np.savez_compressed(
        maps_path,
        height_map=height_map.astype(np.float32),
        height_hp=height_hp.astype(np.float32),
        normal_hf=normal_hf.astype(np.float32),
        valid_mask=valid_mask.astype(bool),
        inner_mask=inner_mask.astype(bool),
        ply_feat=ply_feat.astype(np.float32),
    )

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
        (axes[1], hp_vis, "RdBu_r", -hp_abs, hp_abs, f"2. height_hp ({SIGMA_PRE_MM:.2f}-{SIGMA_HEIGHT_MM:.1f}mm)"),
        (axes[2], nhf_vis, "inferno", 0.0, nhf_hi, f"3. normal_hf ({SIGMA_PRE_MM:.2f}-{SIGMA_NORMAL_MM:.1f}mm)"),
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

    t_end = time.perf_counter()
    print(f"Saved: {frame_path.name} ({frame_path.stat().st_size:,} B), "
          f"{maps_path.name} ({maps_path.stat().st_size:,} B), "
          f"{vis_path.name} ({vis_path.stat().st_size:,} B)")
    print(f"TOTAL_ELAPSED: {t_end - t0:.2f}s")


if __name__ == "__main__":
    main()

