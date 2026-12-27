"""DNG fast-path eligibility and scene-linear calibration shared by both decoders."""

import logging

import cv2
import numpy as np


def _layout(tags: dict, size: int) -> bool:
    w, h = tags[256], tags[257]
    x, y = tags[50719]
    cw, ch = tags[50720]
    required = {258: 16, 259: 1, 262: 32803, 33421: [2, 2], 33422: [0, 1, 1, 2], 279: 2 * w * h}
    bounds = (
        0 <= x <= w - cw,
        0 <= y <= h - ch,
        min(cw, ch) >= 4,
        8 <= tags[273] <= size - 2 * w * h,
        tags.get(278, h) >= h,
    )
    return (
        all(bounds)
        and all(tags.get(k) == v for k, v in required.items())
        and all(int(v) == v for v in (x, y, cw, ch))
    )


def supports_gainmap(tags: dict, size: int) -> bool:
    """Only a single little-endian, unrotated RGGB strip is read directly."""
    try:
        black = np.asarray(tags[50714])
        neutral = np.asarray(tags[50728])
        matrix = np.asarray(tags[50964]).reshape(3, 3)
        return all(
            (
                tags["byte_order"] == "<",
                330 not in tags,
                tags.get(274, 1) == 1,
                tags.get(277, 1) == 1,
                tags.get(317, 1) == 1,
                bool(tags[51009]),
                tags.get(50829, [0, 0, tags[257], tags[256]]) == [0, 0, tags[257], tags[256]],
                not {322, 323, 324, 325, 50712, 50715, 50716}.intersection(tags),
                _layout(tags, size),
                np.ptp(black) == 0,
                0 <= black.min() < tags[50717] <= 65535,
                neutral.shape == (3,),
                np.all(np.isfinite(neutral) & (neutral > 0)),
                np.isfinite(matrix).all(),
                abs(np.linalg.det(matrix)) > 1e-10,
            )
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def adjust_neutral_balance_inplace(rgb: np.ndarray, *, rawpy: bool) -> dict:
    """Adjust linear sRGB in place only with sufficient unclipped neutral support."""
    if not np.isfinite(rgb).all():
        raise ValueError("non-finite linear RGB")
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mx = rgb.max(axis=2)
    saturation = (mx - rgb.min(axis=2)) / np.maximum(mx, 1e-4)
    lo, hi, peak = np.percentile(lum, [20 if rawpy else 25, 97, 99.9])
    candidates = (lum > max(0.02, lo)) & (lum < hi) & (mx < 0.99)
    white = candidates & (saturation < (0.12 if rawpy else 0.14))
    if rawpy and white.sum() < 1000:
        white = candidates & (saturation < 0.18)
    count = int(white.sum())
    gain, trim = 1.0, np.ones(3)
    status = "insufficient_neutral"
    if count >= max(64, lum.size // 1000):
        ref = np.median(rgb[white], axis=0)
        gain = ((228 / 255 + 0.055) / 1.055) ** 2.4 / float(ref @ [0.2126, 0.7152, 0.0722])
        if rawpy:
            gain = min(gain, 0.96 / peak)
        trim = np.clip(ref.mean() / ref, *((0.94, 1.06) if rawpy else (0.90, 1.12)))
        rgb *= gain
        rgb *= trim
        status = "neutral_median"
    return {
        "calibration": status,
        "neutral_pixels": count,
        "exposure_gain": float(gain),
        "wb_trim": trim.tolist(),
    }


def color_record(
    rgb: np.ndarray, crop: tuple[int, int, int, int], orientation: int, backend: str
) -> dict:
    """Record decoded dimensions after rotation, including odd-size crop rounding."""
    h, w = rgb.shape[:2]
    cw, ch = crop[2:]
    if orientation & 4:
        cw, ch = ch, cw
    return {
        "crop_xywh": list(crop),
        "orientation_libraw": orientation,
        "scale_xy": [w / cw, h / ch],
        "linear_dtype": str(rgb.dtype),
        "color_space": "sRGB",
        "linear_transfer": "linear",
        "preview_transfer": "sRGB",
        "preview_bits": 8,
        "decode_backend": backend,
    }


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _estimate_white_bg_field(lin_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate smooth illumination field strictly from neutral white fabric pixels."""
    h, w, _ = lin_rgb.shape
    scale = 8
    sh, sw = max(1, h // scale), max(1, w // scale)
    small = cv2.resize(lin_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    # Luminance proxy and simple saturation proxy
    mx = small.max(axis=2)
    mn = small.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    lum = 0.2126 * small[:, :, 0] + 0.7152 * small[:, :, 1] + 0.0722 * small[:, :, 2]

    # Neutral bright pixels exclude colorful threads and black T-marks/text
    p15, p85 = np.percentile(lum, [15, 85])
    valid = (sat < 0.14) & (lum > max(p15, 0.35 * np.median(lum))) & (lum < p85 * 1.4)
    # Erode away from embroidery edges slightly
    valid_u8 = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8))

    # Fit a smooth quadratic surface per channel using robust IRLS-like masked median grid
    gh, gw = 16, 20
    pts_x, pts_y, pts_rgb = [], [], []
    for iy in range(gh):
        y0 = int(iy * sh / gh)
        y1 = int((iy + 1) * sh / gh)
        for ix in range(gw):
            x0 = int(ix * sw / gw)
            x1 = int((ix + 1) * sw / gw)
            m = valid_u8[y0:y1, x0:x1] > 0
            if m.sum() >= 60:
                vals = small[y0:y1, x0:x1][m]
                pts_x.append(((x0 + x1) * 0.5) / sw * 2.0 - 1.0)
                pts_y.append(((y0 + y1) * 0.5) / sh * 2.0 - 1.0)
                pts_rgb.append(np.median(vals, axis=0))

    if len(pts_rgb) < 12:
        return np.ones((h, w), np.float32), None
    pts_x = np.asarray(pts_x, dtype=np.float32)
    pts_y = np.asarray(pts_y, dtype=np.float32)
    pts_rgb = np.asarray(pts_rgb, dtype=np.float32)

    # 2D quadratic polynomial basis: [1, x, y, x^2, xy, y^2]
    A = np.column_stack([np.ones_like(pts_x), pts_x, pts_y, pts_x**2, pts_x * pts_y, pts_y**2])
    lum_pts = 0.2126 * pts_rgb[:, 0] + 0.7152 * pts_rgb[:, 1] + 0.0722 * pts_rgb[:, 2]
    coef, _, _, _ = np.linalg.lstsq(A, lum_pts, rcond=None)
    # 1 robust refit rejecting outliers (e.g. faint shadow pockets)
    pred = A @ coef
    resid = np.abs(lum_pts - pred)
    keep = resid <= max(1e-3, np.percentile(resid, 85))
    coef, _, rank, _ = np.linalg.lstsq(A[keep], lum_pts[keep], rcond=None)
    if rank < 6:
        return np.ones((h, w), np.float32), None

    # Evaluate smooth field at small res then upsample
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xn = xx / sw * 2.0 - 1.0
    yn = yy / sh * 2.0 - 1.0
    field_small = (
        coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn**2 + coef[4] * xn * yn + coef[5] * yn**2
    )
    field_small = np.clip(field_small, np.median(field_small) * 0.45, None)
    field = cv2.resize(field_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_color = np.median(pts_rgb[keep], axis=0)
    return field, bg_color


def measure_color_stats(srgb_u8: np.ndarray) -> dict:
    """Compute white fabric center/corner stats and colorful silk thread stats."""
    h, w, _ = srgb_u8.shape
    lab = cv2.cvtColor(srgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
    luma = lab[:, :, 0]

    white_mask = (chroma < 6.0) & (luma > 70.0)
    cy, cx = h // 2, w // 2
    border_band = np.zeros((h, w), dtype=bool)
    by, bx = int(h * 0.14), int(w * 0.14)
    border_band[:by, :bx] = True
    border_band[:by, -bx:] = True
    border_band[-by:, :bx] = True
    border_band[-by:, -bx:] = True

    center_white = np.zeros((h, w), dtype=bool)
    center_white[cy - h // 4 : cy + h // 4, cx - w // 4 : cx + w // 4] = True
    center_white &= white_mask
    corner_white = border_band & white_mask
    thread_mask = chroma > 18.0

    def _med_rgb(mask: np.ndarray) -> list[float]:
        if mask.sum() == 0:
            return [0.0, 0.0, 0.0]
        vals = srgb_u8[mask]
        return [round(float(x), 1) for x in np.median(vals, axis=0)]

    return {
        "white_global_median_rgb": _med_rgb(white_mask),
        "white_center_median_rgb": _med_rgb(center_white),
        "white_corner_median_rgb": _med_rgb(corner_white),
        "white_global_p10_p90_gray": [
            round(float(x), 1) for x in np.percentile(srgb_u8[white_mask].mean(axis=1), [10, 90])
        ]
        if white_mask.sum()
        else [0.0, 0.0],
        "white_global_lab_median": [round(float(x), 2) for x in np.median(lab[white_mask], axis=0)]
        if white_mask.sum()
        else [0.0, 0.0, 0.0],
        "thread_pixel_frac": round(float(thread_mask.mean()), 4),
        "thread_chroma_p50_p95": [
            round(float(x), 2) for x in np.percentile(chroma[thread_mask], [50, 95])
        ]
        if thread_mask.sum()
        else [0.0, 0.0],
        "thread_rgb_median": _med_rgb(thread_mask),
        "clip_255_frac": round(float((srgb_u8 == 255).all(axis=2).mean()), 6),
    }


def correct_flat_field(lin_rgb: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Correct shading only where a fitted background and sufficient falloff support it."""
    out_h, out_w = lin_rgb.shape[:2]
    # Measure corner vs center luminance after DNG GainMap alone
    lum_raw = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]
    cy, cx = out_h // 2, out_w // 2
    by, bx = max(1, int(out_h * 0.14)), max(1, int(out_w * 0.14))
    c_med = float(np.median(lum_raw[cy - 200 : cy + 200, cx - 200 : cx + 200]))
    corner_med = float(
        np.median(
            np.concatenate(
                [
                    lum_raw[:by, :bx].ravel(),
                    lum_raw[:by, -bx:].ravel(),
                    lum_raw[-by:, :bx].ravel(),
                    lum_raw[-by:, -bx:].ravel(),
                ]
            )
        )
    )
    ratio_after_gm = corner_med / max(c_med, 1e-6)

    # Smooth quadratic flat-field flattening strictly from neutral white fabric
    field, _bg_rgb = _estimate_white_bg_field(lin_rgb)
    # Normalize each pixel by the estimated background field luminance
    field_norm = field / float(np.median(field))
    flat_applied = False
    if _bg_rgb is not None and (
        abs(1.0 - ratio_after_gm) > 0.04 or float(field_norm.max() / field_norm.min()) > 1.08
    ):
        # Clamp extreme correction factors safely
        corr = np.clip(1.0 / field_norm, 0.45, 2.2)
        lin_rgb = lin_rgb * corr[:, :, None]
        flat_applied = True
        logging.getLogger(__name__).debug("Flat-field gain range %.3f..%.3f", corr.min(), corr.max())

    return lin_rgb, flat_applied, ratio_after_gm
