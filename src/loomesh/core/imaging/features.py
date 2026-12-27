"""Continuous embroidery response on white cloth or an inset tinted panel."""

import cv2
import numpy as np


def _components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the 8-connected label image as a lookup into the component statistics."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return np.asarray(labels, dtype=np.int32), np.asarray(stats, dtype=np.int32)


def _corner_peak(response):
    h, w = response.shape
    y, x = int(h * 0.14), int(w * 0.14)
    return round(
        float(
            max(
                response[:y, :x].max(),
                response[:y, -x:].max(),
                response[-y:, :x].max(),
                response[-y:, -x:].max(),
            )
        ),
        5,
    )


def _panel_region(lab):
    """Find the dominant tinted component and mask its interior, away from the seam."""
    from scipy.ndimage import binary_fill_holes

    h, w = lab.shape[:2]
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.sqrt(a * a + b * b)

    # Outer white cloth is nearly neutral (chroma < 5.5). A tinted/cream silk panel sits at
    # moderate chroma (5.5..24) and high luminance (L > 74).
    panel_cand = ((chroma > 5.5) & (chroma < 24.0) & (L > 74.0)).astype(np.uint8)
    panel_cand = cv2.morphologyEx(
        panel_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    panel_cand = cv2.morphologyEx(
        panel_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    )

    labels, stats = _components(panel_cand)
    if len(stats) == 1:
        return None
    best_cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    best_area = int(stats[best_cid, cv2.CC_STAT_AREA])
    if best_area < int(0.06 * h * w):
        return None

    # Fill holes so the embroidery motif inside the tinted panel is included in the panel ROI
    panel_raw = labels == best_cid
    panel_filled = np.asarray(binary_fill_holes(panel_raw), dtype=np.uint8)

    # Verify this really is an inner panel surrounded by brighter/neutral outer cloth
    outer_frac = float((panel_filled == 0).mean())
    if outer_frac < 0.15:
        return None

    px = int(stats[best_cid, cv2.CC_STAT_LEFT])
    py = int(stats[best_cid, cv2.CC_STAT_TOP])
    pw = int(stats[best_cid, cv2.CC_STAT_WIDTH])
    ph = int(stats[best_cid, cv2.CC_STAT_HEIGHT])

    # Erode inward ~3.5% of panel size to exclude outer cloth seam and 4 thin corner L-marks
    erode_r = max(18, round(0.035 * min(pw, ph)))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
    panel_interior = cv2.erode(panel_filled, erode_k)
    if panel_interior.sum() < int(0.03 * h * w):
        return None

    # Reference background Lab = median of the panel cloth pixels (excluding motif)
    ref_mask = panel_raw & (panel_interior > 0)
    if ref_mask.sum() < 1000:
        ref_mask = panel_interior > 0
    bg_lab = np.median(lab[ref_mask], axis=0).astype(np.float32)

    return (
        panel_interior,
        ref_mask,
        bg_lab,
        {
            "feature_mode": "inner_panel_lab_delta_e",
            "panel_bbox_xywh": [px, py, pw, ph],
            "panel_area_frac": round(float(best_area / (h * w)), 4),
            "panel_erode_px": erode_r,
            "panel_bg_lab_median": [round(float(x), 2) for x in bg_lab],
        },
    )


def _panel_response(lab):
    region = _panel_region(lab)
    if region is None:
        return None
    panel_interior, ref_mask, bg_lab, metadata = region
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    # Euclidean Lab ΔE relative to the cream silk panel cloth
    dL = L - bg_lab[0]
    da = a - bg_lab[1]
    db = b - bg_lab[2]
    de = np.sqrt(dL * dL + da * da + db * db)

    # Also measure residual panel noise stats for transparency
    cloth_de_p95 = float(np.percentile(de[ref_mask], 95))
    cloth_de_p99 = float(np.percentile(de[ref_mask], 99))
    thr_seed = max(11.0, cloth_de_p99 + 4.0)

    # Binary seed inside panel interior (captures colored motif, seals, dark lines/calligraphy)
    seed = ((de > thr_seed) & (panel_interior > 0)).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    labels, stats = _components(seed)
    # Ignore background and tiny lint specks; lookup once per pixel regardless of component count.
    keep = stats[:, cv2.CC_STAT_AREA] >= 120
    keep[0] = False
    kept_cc = int(keep.sum())
    if not kept_cc:
        return None
    kept_mask = keep[labels].astype(np.uint8) * 255

    # Soft support slightly dilated around kept embroidery elements so edges stay crisp & smooth
    soft_support = cv2.GaussianBlur(
        cv2.dilate(kept_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
        / 255.0,
        (0, 0),
        1.5,
    )
    de_lo = max(6.0, cloth_de_p95 + 1.5)
    de_hi = de_lo + 22.0
    de_resp = np.clip((de - de_lo) / (de_hi - de_lo), 0.0, 1.0)
    feat = np.clip(de_resp * soft_support, 0.0, 1.0)
    feat = cv2.GaussianBlur(feat.astype(np.float32), (0, 0), 0.6)
    feat = np.clip(feat, 0.0, 1.0).astype(np.float32)

    ys, xs = np.where(kept_mask > 0)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    info = {
        **metadata,
        "panel_cloth_de_p95_p99": [round(cloth_de_p95, 2), round(cloth_de_p99, 2)],
        "de_seed_thresh": round(thr_seed, 2),
        "de_ramp_lo_hi": [round(de_lo, 2), round(de_hi, 2)],
        "color_components_kept": kept_cc,
        "detail_components_kept": 0,
        "color_bbox_xyxy": [x_min, y_min, x_max, y_max],
        "feat_nonzero_frac_gt_01": round(float((feat > 0.1).mean()), 4),
        "feat_strong_frac_gt_05": round(float((feat > 0.5).mean()), 4),
        "outer_corner_max": _corner_peak(feat),
        "bottom_right_text_zone_max": 0.0,
        "detail_only_frac": 0.0,
    }
    return feat, info


def _color_components(chroma):
    h, w = chroma.shape
    # 1. Color seed mask from silk thread chroma (cyan/green/blue/sage are chromatic;
    # bare white fabric, T-marks and Job Name text all have C < 5)
    color_seed = (chroma > 8.5).astype(np.uint8)
    # Remove tiny noise specks
    color_seed = cv2.morphologyEx(
        color_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    # Keep only significant chromatic components
    labels, stats = _components(color_seed)
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right = x + stats[:, cv2.CC_STAT_WIDTH]
    bottom = y + stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    at_margin = (x < w * 0.08) | (right > w * 0.92) | (y < h * 0.08) | (bottom > h * 0.92)
    keep = (area >= 400) & (~at_margin | (area >= 20000))
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255, int(keep.sum())


def _motif_roi(main_color):
    """Asymmetric margins exclude frame text without cutting off dark contours."""
    h, w = main_color.shape
    ys, xs = np.where(main_color > 0)
    if len(xs) == 0:
        raise RuntimeError("No chromatic embroidery pixels detected!")
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    pad_left = int(w * 0.045)
    pad_right = int(w * 0.016)
    pad_top = int(h * 0.060)
    pad_bot = int(h * 0.045)
    box_guard = np.zeros((h, w), dtype=np.uint8)
    box_guard[
        max(int(h * 0.08), y_min - pad_top) : min(int(h * 0.90), y_max + pad_bot),
        max(int(w * 0.08), x_min - pad_left) : min(int(w * 0.92), x_max + pad_right),
    ] = 255

    return box_guard, [x_min, y_min, x_max, y_max]


def _dark_details(L, roi_mask, main_color):
    h, w = L.shape
    # 3. Local background luminance to detect low-chroma details cleanly
    # Downsample 4x for fast large-scale local white estimation via morphological closing
    sh, sw = h // 4, w // 4
    L_small = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
    L_bg_small = cv2.morphologyEx(
        L_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    L_bg_small = cv2.GaussianBlur(L_bg_small, (0, 0), 3.0)
    L_bg = cv2.resize(L_bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    dark_delta = np.maximum(0.0, L_bg - L)

    # 4. Dark detail mask strictly inside ROI
    # Bare fabric & hoop shadow: dd p90 <= 3.1, L p10 >= 88.8; dark details sit well beyond that
    detail_raw = ((dark_delta > 8.5) & (L < 83.0) & (roi_mask > 0)).astype(np.uint8)
    # Remove tiny lint/noise specks
    detail_raw = cv2.morphologyEx(
        detail_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    # Keep dark components that are either substantial (>=140 px) OR touch/lie near the chromatic mask
    near_color = cv2.dilate(main_color, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    s_labels, s_stats = _components(detail_raw)
    areas = s_stats[:, cv2.CC_STAT_AREA]
    touches = np.zeros(len(s_stats), dtype=bool)
    touches[s_labels[near_color > 0]] = True
    keep = (areas >= 140) | ((areas >= 45) & touches)
    keep[0] = False
    return dark_delta, keep[s_labels].astype(np.uint8) * 255, int(keep.sum())


def _connected_zone(combined_bin):
    bridged = cv2.dilate(combined_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    labels, stats = _components(bridged)
    areas = stats[:, cv2.CC_STAT_AREA]
    max_area = int(areas[1:].max(initial=0))
    keep = areas >= max(5000, int(0.015 * max_area))
    keep[0] = False
    motif_keep = keep[labels].astype(np.uint8) * 255
    return cv2.dilate(motif_keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))


def extract_embroidery_response(srgb_u8: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return soft optical response in [0,1] with component diagnostics for registration."""
    h, w = srgb_u8.shape[:2]
    lab = cv2.cvtColor(srgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    panel_res = _panel_response(lab)
    if panel_res is not None:
        return panel_res
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.sqrt(a * a + b * b)
    main_color, kept_cc = _color_components(chroma)
    roi_mask, bbox = _motif_roi(main_color)
    dark_delta, detail_keep, kept_details = _dark_details(L, roi_mask, main_color)
    combined_bin = cv2.bitwise_or(main_color, detail_keep)
    valid_zone = _connected_zone(combined_bin)

    # 5. Build clean soft float32 [0,1] response
    # Chroma ramp: [4.8 -> 0.0, 20.8 -> 1.0] (bare fabric noise < 4.7; preserves pale cyan & sage)
    chroma_resp = np.clip((chroma - 4.8) / 16.0, 0.0, 1.0)
    # Dark/contrast ramp: [6.0 -> 0.0, 28.0 -> 1.0] (captures fine low-chroma details)
    detail_resp = np.clip((dark_delta - 6.0) / 22.0, 0.0, 1.0)
    # Weight strictly to valid embroidery zone + soft edge dilation around kept structures
    soft_support = cv2.GaussianBlur(
        cv2.dilate(
            cv2.bitwise_and(combined_bin, valid_zone),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        ).astype(np.float32)
        / 255.0,
        (0, 0),
        2.0,
    )
    feat = np.maximum(chroma_resp, detail_resp) * soft_support
    feat = cv2.GaussianBlur(feat.astype(np.float32), (0, 0), 0.7)
    feat = np.clip(feat, 0.0, 1.0).astype(np.float32)
    text_zone_max = float(feat[int(h * 0.54) :, int(w * 0.70) :].max())
    info = {
        "color_components_kept": kept_cc,
        "detail_components_kept": kept_details,
        "color_bbox_xyxy": bbox,
        "feat_nonzero_frac_gt_01": round(float((feat > 0.1).mean()), 4),
        "feat_strong_frac_gt_05": round(float((feat > 0.5).mean()), 4),
        "outer_corner_max": _corner_peak(feat),
        "bottom_right_text_zone_max": round(text_zone_max, 5),
        "detail_only_frac": round(
            float(((detail_keep > 0) & (main_color == 0) & (valid_zone > 0)).mean()), 5
        ),
    }
    return feat, info


def detail_boxes(response: np.ndarray, count: int) -> list[tuple[int, int, int, int]]:
    """Rank local feature density on a small grid and suppress nearby repeats."""
    h, w = response.shape
    rows, cols = min(64, h), min(64, w)
    density = cv2.resize(response, (cols, rows), interpolation=cv2.INTER_AREA)
    if np.ptp(density) == 0:
        return [(0, 0, w, h)] * count
    density = cv2.GaussianBlur(density, (5, 5), 1)
    width, height = max(1, w // 3), max(1, h // 3)
    boxes = []
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(density), density.shape)
        left = int(np.clip(round((x + 0.5) * w / cols - width / 2), 0, w - width))
        top = int(np.clip(round((y + 0.5) * h / rows - height / 2), 0, h - height))
        boxes.append((left, top, left + width, top + height))
        cv2.circle(density, (int(x), int(y)), min(rows, cols) // 4, -1, -1)
    return boxes
