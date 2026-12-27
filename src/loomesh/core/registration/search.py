"""Coarse-to-fine rotation, handedness and scale search by template correlation."""

import cv2
import numpy as np

from loomesh.core.registration.matching import PhotoFeatures, ScanFeatures, masked_ncc


def _motif_bounds(arr):
    sm = cv2.GaussianBlur(arr, (0, 0), 6.0)
    mx = float(sm.max())
    bw = (sm > 0.12 * mx).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= 2000:
            keep[lbl == i] = 1
    if keep.sum() == 0:
        keep = bw
    ys, xs = np.where(keep > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _rotate(img, angle_deg):
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(np.ceil(h * sin + w * cos))
    nh = int(np.ceil(h * cos + w * sin))
    M[0, 2] += (nw - 1) / 2.0 - cx
    M[1, 2] += (nh - 1) / 2.0 - cy
    rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return rot


def _window_sums(integral, rh, rw):
    return integral[rh:, rw:] - integral[:-rh, rw:] - integral[rh:, :-rw] + integral[:-rh, :-rw]


def _score_rotation(p_small, rot, integrals):
    rh, rw = rot.shape
    if rh >= p_small.shape[0] or rw >= p_small.shape[1] or float(np.std(rot)) < 1e-4:
        return []
    res = cv2.matchTemplate(p_small, rot, cv2.TM_CCOEFF_NORMED)
    s1, s2, m_sum = (_window_sums(arr, rh, rw) for arr in integrals)
    area = float(rw * rh)
    std = np.sqrt(np.maximum(0.0, s2 / area - (s1 / area) ** 2))
    valid = (m_sum >= 0.70 * area) & (std > 0.04)
    sub = np.where(valid, np.nan_to_num(res, nan=-1.0), -1.0).astype(np.float32)
    # A second copy can have the same handedness, angle and scale.
    peaks = []
    radius = max(2, round(min(rh, rw) * 0.2))
    for _ in range(2):
        _, score, _, (x, y) = cv2.minMaxLoc(sub)
        if score < 0:
            break
        peaks.append((score, x + (rw - 1) / 2, y + (rh - 1) / 2))
        sub[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = -1
    return peaks


def _distinct(a, b, span):
    distance = max(abs(a[4] - b[4]), abs(a[5] - b[5]))
    return (
        a[1] != b[1]
        or abs((a[2] - b[2] + 180) % 360 - 180) > 20
        or max(a[3], b[3]) > 1.2 * min(a[3], b[3])
        or distance > 0.2 * span / min(a[3], b[3])
    )


def _rank_hypotheses(results, span):
    results.sort(key=lambda x: x[0], reverse=True)
    distinct = []
    for r in results:
        if all(_distinct(r, d, span) for d in distinct):
            distinct.append(r)
        if len(distinct) >= 3:
            break
    gap = distinct[0][0] - distinct[1][0] if len(distinct) >= 2 else 0.0

    return distinct, gap


def _resize(image, scale):
    h, w = image.shape
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _prepare_search(ply_f, inner_clean, p_s):
    p_small = cv2.GaussianBlur(
        _resize(ply_f, p_s),
        (0, 0),
        1.0,
    ).astype(np.float32)
    inn_s = (
        cv2.resize(
            inner_clean.astype(np.float32),
            (p_small.shape[1], p_small.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        > 0.9
    )
    ii_s = cv2.integral(p_small, sdepth=cv2.CV_64F)
    ii_sq = cv2.integral(p_small * p_small, sdepth=cv2.CV_64F)
    ii_m = cv2.integral(inn_s.astype(np.float64), sdepth=cv2.CV_64F)

    return p_small, (ii_s, ii_sq, ii_m)


def _search_rotations(d_crop, center, p_small, integrals, scan_shape):
    sy, sx = np.divide(p_small.shape, scan_shape)
    dng_cx, dng_cy = center
    d_sb = _resize(d_crop, 0.18).astype(np.float32)

    # Broad physical scale sweep (dng_px / ply_px) covering typical macro & telephoto rigs
    scales = np.geomspace(0.65, 2.20, 26)
    angles = np.arange(0, 360, 5, dtype=np.float32)

    results = []
    for flip in [False, True]:
        base = cv2.flip(d_sb, 1) if flip else d_sb
        for sc in scales:
            f_inv = 1.0 / float(sc)
            tw = max(16, round(base.shape[1] * f_inv))
            th = max(16, round(base.shape[0] * f_inv))
            if tw >= p_small.shape[1] or th >= p_small.shape[0]:
                continue
            tmpl0 = cv2.GaussianBlur(
                cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA),
                (0, 0),
                1.0,
            ).astype(np.float32)
            for ang in angles:
                rot = _rotate(tmpl0, float(ang))

                for score, x, y in _score_rotation(p_small, rot, integrals):
                    results.append(
                        (
                            float(score),
                            flip,
                            float(ang),
                            float(sc),
                            (x + 0.5) / sx - 0.5,
                            (y + 0.5) / sy - 0.5,
                            dng_cx,
                            dng_cy,
                        )
                    )
    return _rank_hypotheses(results, min(d_crop.shape))


def _search_channels(scan, photo, ply_coarse):
    dng_feat = photo.solid
    H_d, W_d = dng_feat.shape
    db = _motif_bounds(dng_feat)
    # Crop tightly around DNG motif using robust bbox of dng_feat (not the edge/noise map)
    pad_d = 40
    dx0 = max(0, db[0] - pad_d)
    dy0 = max(0, db[1] - pad_d)
    dx1 = min(W_d, db[2] + pad_d)
    dy1 = min(H_d, db[3] + pad_d)

    # The scan and support integrals are identical for all four optical candidates.
    p_small, integrals = _prepare_search(ply_coarse, scan.interior, 0.18)
    candidates = [
        ("dng_mix37 vs ply_nhf_hhp", photo.edge_mix),
        ("dng_mix55 vs ply_nhf_hhp", photo.balanced_mix),
        ("dng_solid vs ply_nhf_hhp", photo.solid),
        ("dng_edge vs ply_nhf_hhp", photo.edge),
    ]
    best = None
    for label, channel in candidates:
        crop = channel[dy0:dy1, dx0:dx1].astype(np.float32)
        center = (dx0 + (crop.shape[1] - 1) / 2.0, dy0 + (crop.shape[0] - 1) / 2.0)
        distinct, gap = _search_rotations(crop, center, p_small, integrals, ply_coarse.shape)
        if distinct and (best is None or distinct[0][0] > best[1][0][0]):
            best = label, distinct, gap, crop
    if best is None:
        raise ValueError("no valid coarse alignment")
    return best


def _refine_position(rot, p_small, pcx0, pcy0, scales, win_r):
    sy, sx = scales
    rh, rw = rot.shape
    if rh >= p_small.shape[0] or rw >= p_small.shape[1]:
        return None
    res = cv2.matchTemplate(p_small, rot, cv2.TM_CCOEFF_NORMED)
    r_h, r_w = res.shape
    cx_exp = (pcx0 + 0.5) * sx - rw / 2
    cy_exp = (pcy0 + 0.5) * sy - rh / 2
    x_lo = max(0, int(cx_exp - win_r))
    x_hi = min(r_w, int(cx_exp + win_r) + 1)
    y_lo = max(0, int(cy_exp - win_r))
    y_hi = min(r_h, int(cy_exp + win_r) + 1)
    if x_hi <= x_lo or y_hi <= y_lo:
        return None
    sub = np.nan_to_num(res[y_lo:y_hi, x_lo:x_hi], nan=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(sub)
    gx = max_loc[0] + x_lo
    gy = max_loc[1] + y_lo
    pcx = (gx + rw / 2) / sx - 0.5
    pcy = (gy + rh / 2) / sy - 0.5

    return float(max_val), pcx, pcy


def _refine_coarse(d_crop, ply_f, top_cand, p_s=0.30):
    _, flip, ang0, sc0, pcx0, pcy0, dng_cx, dng_cy = top_cand
    base = cv2.flip(d_crop, 1) if flip else d_crop

    p_small = cv2.GaussianBlur(
        _resize(ply_f, p_s),
        (0, 0),
        1.2,
    ).astype(np.float32)
    d_sb = _resize(base, p_s).astype(np.float32)
    scales = sc0 * np.linspace(0.90, 1.12, 12)
    angles = ang0 + np.arange(-8, 9, 1, dtype=np.float32)
    ratios = np.divide(p_small.shape, ply_f.shape)
    win_r = min(round(120 * p_s) + 10, max(3, round(0.09 * min(d_sb.shape) / sc0)))

    best = None
    for sc in scales:
        f_inv = 1.0 / float(sc)
        tw = max(16, round(d_sb.shape[1] * f_inv))
        th = max(16, round(d_sb.shape[0] * f_inv))
        if tw >= p_small.shape[1] or th >= p_small.shape[0]:
            continue
        tmpl0 = cv2.GaussianBlur(
            cv2.resize(d_sb, (tw, th), interpolation=cv2.INTER_AREA),
            (0, 0),
            1.2,
        ).astype(np.float32)
        for ang in angles:
            rot = _rotate(tmpl0, float(ang) % 360.0)

            result = _refine_position(rot, p_small, pcx0, pcy0, ratios, win_r)
            if result is not None and (best is None or result[0] > best[0]):
                best = (
                    result[0],
                    flip,
                    float(ang) % 360.0,
                    float(sc),
                    result[1],
                    result[2],
                    dng_cx,
                    dng_cy,
                )
    if best is None:
        raise ValueError("no valid fine alignment")
    return best


def _initial_homography(cand):
    _, flip, ang_d2p, sc, pcx, pcy, dng_cx, dng_cy = cand
    T1 = np.array([[1, 0, -dng_cx], [0, 1, -dng_cy], [0, 0, 1]], dtype=np.float64)
    F = np.array([[-1 if flip else 1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    S = np.array([[1.0 / sc, 0, 0], [0, 1.0 / sc, 0], [0, 0, 1]], dtype=np.float64)
    M2 = cv2.getRotationMatrix2D((0.0, 0.0), ang_d2p, 1.0)
    R = np.vstack([M2, [0, 0, 1]])
    T2 = np.array([[1, 0, pcx], [0, 1, pcy], [0, 0, 1]], dtype=np.float64)
    H_d2p = T2 @ R @ S @ F @ T1
    H_p2d = np.linalg.inv(H_d2p)
    return H_p2d / H_p2d[2, 2]


def _regional_advantage(scan, photo, shape, best, rival):
    """Compare four disjoint optical regions where both mappings have scan support."""
    h, w = shape
    stride = max(1, int(np.ceil(max(shape) / 512)))
    x, y = best[6:]
    left, top = round(x - (w - 1) / 2), round(y - (h - 1) / 2)
    edge = photo.edge[top : top + h : stride, left : left + w : stride]
    crop = np.array([[1, 0, -left], [0, 1, -top], [0, 0, stride]]) / stride
    valid = np.ones(edge.shape, bool)
    projections = []
    for peak in (best, rival):
        H = crop @ _initial_homography(peak)
        projections.append(cv2.warpPerspective(scan.normalized, H, edge.shape[::-1]))
        valid &= cv2.warpPerspective(
            scan.interior.astype("u1"), H, edge.shape[::-1], flags=cv2.INTER_NEAREST
        ).astype(bool)
    v, u = np.divide(edge.shape, 2).astype(int)
    differences = []
    for row in (slice(None, v), slice(v, None)):
        for col in (slice(None, u), slice(u, None)):
            region = row, col
            a, b = (masked_ncc(p[region], edge[region], valid[region]) for p in projections)
            differences.append(a - b)
    return np.median(differences)


def estimate_coarse_alignment(
    scan: ScanFeatures, photo: PhotoFeatures
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Initialize scan-to-image projection and retain diagnostics for ambiguity checks."""
    ply_sub, inner_clean, height_hp, _ = scan
    # Combine normal_hf with |height_hp| to suppress flat cloth-weave noise during coarse search
    # (weave noise has high normal_hf variance but ~5x smaller |height_hp| than real embroidery stitches)
    hhp_abs = np.abs(np.where(inner_clean, height_hp, 0.0)).astype(np.float32)
    hhp_p99 = float(np.percentile(hhp_abs[inner_clean], 99.5))
    ply_hhp = np.clip(hhp_abs / max(hhp_p99, 1e-6), 0.0, 1.0).astype(np.float32)
    ply_coarse = np.clip(0.45 * ply_sub + 0.55 * ply_hhp, 0.0, 1.0).astype(np.float32)

    label, distinct, gap, crop = _search_channels(scan, photo, ply_coarse)
    fine = _refine_coarse(crop, ply_coarse, distinct[0])
    if gap < 0.03:
        for other in distinct[1:]:
            if distinct[0][0] - other[0] >= 0.03:
                break
            rival = _refine_coarse(crop, ply_coarse, other)
            if _regional_advantage(scan, photo, crop.shape, fine, rival) < 0.01:
                raise ValueError("ambiguous homography across motif regions")
        if gap < 0.01:
            raise ValueError("ambiguous homography")
    return (
        _initial_homography(fine),
        ply_coarse,
        {
            "coarse_best_combo": label,
            "coarse_flip": fine[1],
            "coarse_angle_deg": fine[2],
            "coarse_scale": fine[3],
            "coarse_ncc_scores": [d[0] for d in distinct],
            "gap": gap,
        },
    )
