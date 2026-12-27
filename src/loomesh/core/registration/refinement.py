"""Global homography refinement and independent diagnostic residuals."""

import cv2
import numpy as np

from loomesh.core.registration.homography import check_homography, refine_affine, resize_transform
from loomesh.core.registration.matching import PhotoFeatures, ScanFeatures, project_to_scan


def _ncc_score(a, b, mask):
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _refine_pyramid(ply_f, dng_f, dng_feat, H_start, scale, label):
    H_p, W_p = ply_f.shape
    H_d, W_d = dng_f.shape
    H_cur = H_start.copy().astype(np.float64)
    levels = [
        (512, 4.0, cv2.MOTION_AFFINE, 80, 1e-5),
        (512, 3.0, cv2.MOTION_HOMOGRAPHY, 80, 1e-5),
        (1024, 1.8, cv2.MOTION_HOMOGRAPHY, 60, 1e-5),
        (W_p, 1.0, cv2.MOTION_HOMOGRAPHY, 40, 1e-5),
    ]
    for pw, sigma, mtype, iters, eps in levels:
        s_p = pw / float(W_p)
        ph = round(H_p * s_p)
        s_d = min(1.0, max(0.15, (s_p / max(scale, 0.1)) * 1.1))
        dw = round(W_d * s_d)
        dh = round(H_d * s_d)

        p_lvl = cv2.resize(
            ply_f, (pw, ph), interpolation=cv2.INTER_AREA if s_p < 1 else cv2.INTER_LINEAR
        )
        d_lvl = cv2.resize(
            dng_f, (dw, dh), interpolation=cv2.INTER_AREA if s_d < 1 else cv2.INTER_LINEAR
        )
        p_lvl = cv2.GaussianBlur(p_lvl, (0, 0), sigma)
        d_lvl = cv2.GaussianBlur(d_lvl, (0, 0), sigma)

        Sp = resize_transform(ply_f.shape, p_lvl.shape)
        Sd = resize_transform(dng_f.shape, d_lvl.shape)
        H_lvl = Sd @ H_cur @ np.linalg.inv(Sp)
        H_lvl /= H_lvl[2, 2]

        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
        # In OpenCV 5.1, findTransformECC inputMask has the shape of inputImage (d_lvl), NOT templateImage (p_lvl).
        # Also soft-mask p_lvl to the warped motif ROI so flat cloth-weave noise cannot pull the homography.
        d_mask_lvl = cv2.resize(
            (dng_feat > 0.08).astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST
        )
        r_d = max(12, round(65 * s_d))
        d_mask_dil = cv2.dilate(
            d_mask_lvl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_d + 1, 2 * r_d + 1))
        )
        ecc_mask = (d_mask_dil > 0).astype(np.uint8) * 255
        w_dng_m = cv2.warpPerspective(
            d_mask_dil,
            H_lvl,
            (pw, ph),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderValue=0,
        )
        p_lvl_ecc = p_lvl * (w_dng_m > 0).astype(np.float32)
        try:
            rows = 2 if mtype == cv2.MOTION_AFFINE else 3
            W_mat = H_lvl[:rows].astype(np.float32)
            if (ecc_mask > 0).sum() < 500:
                cc, W_out = cv2.findTransformECC(p_lvl_ecc, d_lvl, W_mat, mtype, crit)
            else:
                cc, W_out = cv2.findTransformECC(p_lvl_ecc, d_lvl, W_mat, mtype, crit, ecc_mask, 5)
            H_new_lvl = np.eye(3)
            H_new_lvl[:rows] = W_out
            H_cand = np.linalg.inv(Sd) @ H_new_lvl @ Sp
            H_cand /= H_cand[2, 2]
            mname = "AFF" if mtype == cv2.MOTION_AFFINE else "HOM"
            print(f"  [ECC {label}] w={pw:4d} s={sigma:.1f} {mname}: ecc={cc:.5f}", flush=True)
            H_cur = H_cand
        except cv2.error as e:
            print(f"  [ECC {label}] w={pw:4d} failed: {e}", flush=True)
    return H_cur


def _evaluate_projection(H, name, scan, photo):
    ply_sub, inner_clean, _, _ = scan
    size = ply_sub.shape
    w_s = project_to_scan(photo.solid, H, size)
    w_m = project_to_scan(photo.balanced_mix, H, size)
    w_e = project_to_scan(photo.edge, H, size)
    emb = (
        cv2.dilate(
            (w_s > 0.12).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        ).astype(bool)
        & inner_clean
    )
    n_solid = _ncc_score(ply_sub, w_s, inner_clean)
    n_mix = _ncc_score(ply_sub, w_m, inner_clean)
    n_edge = _ncc_score(ply_sub, w_e, inner_clean)
    n_emb_mix = _ncc_score(ply_sub, w_m, emb)
    n_emb_edge = _ncc_score(ply_sub, w_e, emb)
    print(
        f"[Eval {name}] inner: solid={n_solid:.4f} mix={n_mix:.4f} edge={n_edge:.4f} | emb: mix={n_emb_mix:.4f} edge={n_emb_edge:.4f}",
        flush=True,
    )
    return {
        "n_solid": n_solid,
        "n_mix": n_mix,
        "n_edge": n_edge,
        "n_emb_mix": n_emb_mix,
        "n_emb_edge": n_emb_edge,
    }


def refine_homography_ecc(
    scan: ScanFeatures, photo: PhotoFeatures, coarse: np.ndarray, initial: np.ndarray, diagnostics: dict
) -> tuple[np.ndarray, dict]:
    """Compare three photometric channels under the same support and scan coordinates."""

    def merit(scan_f, photo_f, label):
        H = _refine_pyramid(scan_f, photo_f, photo.solid, initial, diagnostics["coarse_scale"], label)
        scores = _evaluate_projection(H, label, scan, photo)
        return scores["n_emb_mix"] + scores["n_emb_edge"], H

    options = [
        merit(coarse, photo.balanced_mix, "mix55/ply_nhf_hhp"),
        merit(coarse, photo.edge_mix, "mix37/ply_nhf_hhp"),
        merit(scan.normalized, photo.solid, "solid/ply_sub"),
    ]
    _, best = max(options, key=lambda x: x[0])
    H = refine_affine(scan.normalized, photo.edge, best)
    scores = _evaluate_projection(H, "final", scan, photo)
    quality = check_homography(
        H,
        scan.normalized.shape,
        photo.solid.shape,
        max(scores["n_mix"], scores["n_edge"]),
        diagnostics["gap"],
    )
    return H, quality
