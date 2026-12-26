"""Step 1: Decode Redmi K70 Ultra DNG to flat-field sRGB and extract embroidery feature map."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from .paths import ArtifactPaths
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paths import ArtifactPaths

# Target output resolution: half of DefaultCropSize (8176 x 6128) -> (4088 x 3064)
DOWNSAMPLE = 2

# Bradford D50 -> D65 chromatic adaptation matrix
M_D50_TO_D65 = np.array(
    [
        [0.9555766, -0.0230393, 0.0631636],
        [-0.0282895, 1.0099416, 0.0210077],
        [0.0122982, -0.0204830, 1.3299098],
    ],
    dtype=np.float32,
)

# Linear XYZ (D65) -> linear sRGB
M_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)


def _read_dng_tags(path: Path) -> dict:
    """Parse minimal TIFF/DNG IFD0 tags required for accurate raw decoding."""
    type_info = {
        1: ("B", 1),
        2: ("c", 1),
        3: ("H", 2),
        4: ("I", 4),
        5: ("II", 8),
        6: ("b", 1),
        7: ("B", 1),
        8: ("h", 2),
        9: ("i", 4),
        10: ("ii", 8),
        11: ("f", 4),
        12: ("d", 8),
    }
    tags: dict[int, object] = {}
    with open(path, "rb") as f:
        hdr = f.read(8)
        endian = "<" if hdr[:2] == b"II" else ">"
        ifd_off = struct.unpack(endian + "I", hdr[4:8])[0]
        f.seek(ifd_off)
        count = struct.unpack(endian + "H", f.read(2))[0]
        for _ in range(count):
            tag, typ, cnt = struct.unpack(endian + "HHI", f.read(8))
            val_raw = f.read(4)
            if typ not in type_info:
                continue
            fmt, sz = type_info[typ]
            total = cnt * sz
            cur = f.tell()
            if total <= 4:
                raw = val_raw[:total]
            else:
                ptr = struct.unpack(endian + "I", val_raw)[0]
                f.seek(ptr)
                raw = f.read(total)
            f.seek(cur)
            if tag in (51009, 51022):
                tags[tag] = raw
            elif typ == 2:
                tags[tag] = raw.rstrip(b"\x00").decode("ascii", errors="replace")
            elif typ in (5, 10):
                pairs = struct.unpack(endian + fmt * cnt, raw)
                tags[tag] = [
                    pairs[j] / pairs[j + 1] if pairs[j + 1] else 0.0 for j in range(0, len(pairs), 2)
                ]
            else:
                vals = list(struct.unpack(endian + fmt * cnt, raw))
                tags[tag] = vals[0] if cnt == 1 else vals
    return tags


def _parse_gain_maps(op2_bytes: bytes | None) -> list[dict]:
    """Parse DNG OpcodeList2 GainMap entries (opcode id=9)."""
    if not op2_bytes:
        return []
    num = struct.unpack_from(">I", op2_bytes, 0)[0]
    pos = 4
    maps = []
    for _ in range(num):
        op_id, _ver, _flags, size = struct.unpack_from(">IIII", op2_bytes, pos)
        pos += 16
        body = op2_bytes[pos : pos + size]
        pos += size
        if op_id != 9:
            continue
        (
            top,
            left,
            bottom,
            right,
            plane,
            _planes,
            row_pitch,
            col_pitch,
            map_pts_v,
            map_pts_h,
        ) = struct.unpack_from(">IIIIIIIIII", body, 0)
        sp_v, sp_h, orig_v, orig_h = struct.unpack_from(">dddd", body, 40)
        map_planes = struct.unpack_from(">I", body, 72)[0]
        gains = np.frombuffer(body[76:], dtype=">f4").reshape(map_pts_v, map_pts_h, map_planes)
        maps.append(
            {
                "top": top,
                "left": left,
                "bottom": bottom,
                "right": right,
                "plane": plane,
                "row_pitch": row_pitch,
                "col_pitch": col_pitch,
                "sp_v": sp_v,
                "sp_h": sp_h,
                "orig_v": orig_v,
                "orig_h": orig_h,
                "gains": gains[:, :, 0].astype(np.float32),
            }
        )
    return maps


def _apply_gain_maps(raw_f: np.ndarray, maps: list[dict]) -> None:
    """Apply DNG GainMap opcode bilinearly in-place on normalized raw image."""
    for gm in maps:
        top, left, bottom, right = gm["top"], gm["left"], gm["right"], gm["bottom"]
        bottom = gm["bottom"]
        right = gm["right"]
        rp, cp = gm["row_pitch"], gm["col_pitch"]
        g = gm["gains"]
        mv, mh = g.shape
        sub_h = len(range(top, bottom, rp))
        sub_w = len(range(left, right, cp))
        # Normalized coordinates inside the active rectangle per DNG spec
        rect_h = max(1, bottom - top)
        rect_w = max(1, right - left)
        ys = (np.arange(top, bottom, rp, dtype=np.float32) - top) / float(rect_h)
        xs = (np.arange(left, right, cp, dtype=np.float32) - left) / float(rect_w)
        # Map normalized coords into gain grid coordinates
        gy = np.clip((ys - gm["orig_v"]) / gm["sp_v"], 0.0, mv - 1.0)
        gx = np.clip((xs - gm["orig_h"]) / gm["sp_h"], 0.0, mh - 1.0)
        map_x, map_y = np.meshgrid(gx, gy)
        gain_plane = cv2.remap(
            g,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if not (gain_plane.shape == (sub_h, sub_w)):
            raise ValueError("Unexpected shape for input data")
        raw_f[top:bottom:rp, left:right:cp] *= gain_plane


def _verify_bayer_code_rggb() -> int:
    """Programmatically verify OpenCV demosaic constant for RGGB (R,G / G,B)."""
    test = np.array(
        [
            [1000, 500, 1000, 500],
            [500, 100, 500, 100],
            [1000, 500, 1000, 500],
            [500, 100, 500, 100],
        ],
        dtype=np.uint16,
    )
    for name in ("COLOR_BayerBG2RGB", "COLOR_BayerRG2RGB", "COLOR_BayerGR2RGB", "COLOR_BayerGB2RGB"):
        code = getattr(cv2, name)
        rgb = cv2.cvtColor(test, code)
        r_m, g_m, b_m = rgb[1:3, 1:3, 0].mean(), rgb[1:3, 1:3, 1].mean(), rgb[1:3, 1:3, 2].mean()
        if r_m > 800 and 400 < g_m < 600 and b_m < 250:
            # Prefer edge-aware if available
            ea_name = name + "_EA"
            if hasattr(cv2, ea_name):
                print(
                    f"[check] Verified RGGB OpenCV code: {ea_name} (test RGB={r_m:.0f},{g_m:.0f},{b_m:.0f})"
                )
                return getattr(cv2, ea_name)
            print(f"[check] Verified RGGB OpenCV code: {name} (test RGB={r_m:.0f},{g_m:.0f},{b_m:.0f})")
            return code
    raise RuntimeError("Failed to verify OpenCV RGGB Bayer demosaic code")


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _estimate_white_bg_field(lin_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth illumination field strictly from neutral white fabric pixels."""
    h, w, _ = lin_rgb.shape
    scale = 8
    sh, sw = h // scale, w // scale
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
    coef, _, _, _ = np.linalg.lstsq(A[keep], lum_pts[keep], rcond=None)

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


def _color_stats(srgb_u8: np.ndarray) -> dict:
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


def decode_dng_rawpy(dng_path: Path) -> tuple[np.ndarray, dict]:
    """Decode computational/linear DNG without OpcodeList2 GainMap via rawpy."""
    import rawpy

    t0 = time.perf_counter()
    with rawpy.imread(str(dng_path)) as r:
        rgb16 = r.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
        )
    lin_rgb = np.clip(rgb16.astype(np.float32) / 65535.0, 0.0, 1.0)
    out_h, out_w, _ = lin_rgb.shape

    # Measure outer neutral white fabric luminance & gentle flat-field check
    lum = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]
    mx = lin_rgb.max(axis=2)
    mn = lin_rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    p20, p97 = np.percentile(lum, [20, 97])
    white_m = (sat < 0.12) & (lum > p20) & (lum < p97)
    if white_m.sum() < 1000:
        white_m = (sat < 0.18) & (lum > p20) & (lum < p97)

    # Normalize so median outer neutral white lands cleanly at ~sRGB 228 (linear ~0.776)
    # without blowing out any slightly warmer/brighter inner cream silk panel
    white_med_rgb = np.median(lin_rgb[white_m], axis=0)
    white_med_lum = float(
        0.2126 * white_med_rgb[0] + 0.7152 * white_med_rgb[1] + 0.0722 * white_med_rgb[2]
    )
    target_lin = ((226.0 / 255.0 + 0.055) / 1.055) ** 2.4  # ~0.761 -> sRGB ~226
    exp_gain = target_lin / max(white_med_lum, 1e-4)

    # Safety cap: keep 99.9th percentile of bright cloth below 0.985 linear so cream silk never clips
    p999_lum = float(np.percentile(lum, 99.9))
    max_safe_gain = 0.96 / max(p999_lum, 1e-4)
    if exp_gain > max_safe_gain:
        print(
            f"[decode-rawpy] Clamping exp_gain {exp_gain:.3f} -> {max_safe_gain:.3f} to protect highlights (p99.9={p999_lum:.3f})"
        )
        exp_gain = max_safe_gain

    lin_rgb *= exp_gain
    print(
        f"[decode-rawpy] shape={out_w}x{out_h}, exp_gain={exp_gain:.3f} "
        f"(pre-gain white RGB={np.round(white_med_rgb, 4)})"
    )

    # Gentle WB trim strictly on neutral outer white fabric (clamped tightly to preserve warm silk tones)
    post_white_rgb = np.median(lin_rgb[white_m], axis=0)
    wb_trim = np.mean(post_white_rgb) / np.maximum(post_white_rgb, 1e-4)
    wb_trim = np.clip(wb_trim, 0.94, 1.06)
    lin_rgb *= wb_trim[None, None, :]
    print(f"[decode-rawpy] Gentle white-fabric WB trim={np.round(wb_trim, 4)}")

    srgb_u8 = _linear_to_srgb_u8(lin_rgb)
    stats = _color_stats(srgb_u8)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["decode_backend"] = "rawpy_linear16_srgb"
    stats["gain_map_count"] = 0
    stats["flat_field_applied"] = False
    stats["exposure_gain"] = round(float(exp_gain), 4)
    stats["wb_trim"] = [round(float(x), 4) for x in wb_trim]
    return srgb_u8, stats


def decode_dng(dng_path: Path) -> tuple[np.ndarray, dict]:
    """Decode DNG to flat-field sRGB uint8.

    Auto-detects OpcodeList2 GainMap DNGs (e.g. Xiaomi/Redmi RGGB) vs computational/SubIFD0
    DNGs (e.g. Huawei Pura GBRG) decoded via rawpy.
    """
    t0 = time.perf_counter()
    tags = _read_dng_tags(dng_path)
    if 51009 not in tags or 50964 not in tags:
        print(
            f"[decode] OpcodeList2(51009)={'yes' if 51009 in tags else 'no'}, "
            f"ForwardMatrix1(50964)={'yes' if 50964 in tags else 'no'} -> using rawpy backend"
        )
        return decode_dng_rawpy(dng_path)
    w = int(tags[256])
    h = int(tags[257])
    strip_off = int(tags[273])
    black = float(tags[50714][0]) if isinstance(tags[50714], list) else float(tags[50714])
    white = float(tags[50717])
    crop_x, crop_y = [int(v) for v in tags[50719]]
    crop_w, crop_h = [int(v) for v in tags[50720]]
    as_shot = np.array(tags[50728], dtype=np.float32)
    # Tag 50964 is ForwardMatrix1 (D65, Illuminant 21)
    fm1 = np.array(tags[50964], dtype=np.float32).reshape(3, 3)

    # Read 16-bit uncompressed Bayer raw
    raw = np.fromfile(dng_path, dtype="<u2", offset=strip_off, count=h * w).reshape(h, w)
    raw_f = (raw.astype(np.float32) - black) / (white - black)
    np.clip(raw_f, 0.0, 1.0, out=raw_f)

    # Apply DNG OpcodeList2 GainMaps (lens shading correction)
    gain_maps = _parse_gain_maps(tags.get(51009))
    if gain_maps:
        _apply_gain_maps(raw_f, gain_maps)
        print(f"[decode] Applied {len(gain_maps)} DNG OpcodeList2 GainMaps (raw max={raw_f.max():.3f})")

    # Demosaic at full resolution using verified OpenCV RGGB code (edge-aware)
    # Scale into uint16 preserving full precision above 1.0 if GainMap boosted highlights
    scale_u16 = 16384.0
    raw_u16 = np.clip(raw_f * scale_u16, 0, 65535).astype(np.uint16)
    bayer_code = _verify_bayer_code_rggb()
    rgb_full_u16 = cv2.cvtColor(raw_u16, bayer_code)

    # Crop to DefaultCrop and downsample cleanly to half resolution
    rgb_crop = rgb_full_u16[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
    out_w, out_h = crop_w // DOWNSAMPLE, crop_h // DOWNSAMPLE
    rgb_half = (
        cv2.resize(rgb_crop, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32) / scale_u16
    )

    # Camera WB -> ForwardMatrix1 (XYZ D50) -> Bradford (XYZ D65) -> linear sRGB
    wb_gains = (1.0 / as_shot).astype(np.float32)
    cam_to_srgb = M_XYZ_TO_SRGB @ M_D50_TO_D65 @ fm1 @ np.diag(wb_gains)
    lin_rgb = rgb_half @ cam_to_srgb.T
    np.clip(lin_rgb, 0.0, None, out=lin_rgb)

    # Measure corner vs center luminance after DNG GainMap alone
    lum_raw = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]
    cy, cx = out_h // 2, out_w // 2
    by, bx = int(out_h * 0.14), int(out_w * 0.14)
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
    print(f"[decode] After GainMap corner/center lum ratio = {ratio_after_gm:.3f}")

    # Smooth quadratic flat-field flattening strictly from neutral white fabric
    field, _bg_rgb = _estimate_white_bg_field(lin_rgb)
    # Normalize each pixel by the estimated background field luminance
    field_norm = field / float(np.median(field))
    flat_applied = False
    if abs(1.0 - ratio_after_gm) > 0.04 or float(field_norm.max() / field_norm.min()) > 1.08:
        # Clamp extreme correction factors safely
        corr = np.clip(1.0 / field_norm, 0.45, 2.2)
        lin_rgb = lin_rgb * corr[:, :, None]
        flat_applied = True
        print(
            f"[decode] Applied smooth flat-field correction (gain range {corr.min():.3f}..{corr.max():.3f})"
        )

    # Exposure normalize so median white fabric lands cleanly at linear ~0.77 (~sRGB 228)
    lum_flat = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]
    mx = lin_rgb.max(axis=2)
    mn = lin_rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    white_m = (
        (sat < 0.14)
        & (lum_flat > np.percentile(lum_flat, 25))
        & (lum_flat < np.percentile(lum_flat, 97))
    )
    white_med_rgb = np.median(lin_rgb[white_m], axis=0)
    white_med_lum = float(
        0.2126 * white_med_rgb[0] + 0.7152 * white_med_rgb[1] + 0.0722 * white_med_rgb[2]
    )
    target_lin = ((228.0 / 255.0 + 0.055) / 1.055) ** 2.4  # ~0.776
    exp_gain = target_lin / max(white_med_lum, 1e-4)
    lin_rgb *= exp_gain
    print(f"[decode] Exposure gain={exp_gain:.3f} (pre-gain white RGB={np.round(white_med_rgb, 3)})")

    # Gentle chroma-neutral check: if white fabric has a tiny residual color cast, balance it slightly
    post_white_rgb = np.median(lin_rgb[white_m], axis=0)
    wb_trim = np.mean(post_white_rgb) / np.maximum(post_white_rgb, 1e-4)
    wb_trim = np.clip(wb_trim, 0.90, 1.12)
    lin_rgb *= wb_trim[None, None, :]
    print(f"[decode] Residual white-fabric WB trim={np.round(wb_trim, 4)}")

    srgb_u8 = _linear_to_srgb_u8(lin_rgb)
    stats = _color_stats(srgb_u8)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["gain_map_count"] = len(gain_maps)
    stats["flat_field_applied"] = flat_applied
    stats["exposure_gain"] = round(float(exp_gain), 4)
    stats["wb_trim"] = [round(float(x), 4) for x in wb_trim]
    stats["corner_center_ratio_after_gm"] = round(ratio_after_gm, 4)
    return srgb_u8, stats


def _extract_panel_feature(srgb_u8: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, dict] | None:
    """Detect an inner cream/tinted silk panel inside outer white cloth and extract ΔE embroidery map.

    Returns None when no inner tinted silk panel is present (e.g., motif directly on white cloth).
    """
    from scipy.ndimage import binary_fill_holes

    h, w, _ = srgb_u8.shape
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

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(panel_cand, connectivity=8)
    best_cid, best_area = -1, 0
    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_cid = cid

    if best_cid < 0 or best_area < int(0.06 * h * w):
        return None

    # Fill holes so the embroidery motif inside the tinted panel is included in the panel ROI
    panel_raw = labels == best_cid
    panel_filled = binary_fill_holes(panel_raw).astype(np.uint8)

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

    n_e, e_lbl, e_stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    kept_mask = np.zeros((h, w), dtype=np.uint8)
    kept_cc = 0
    for eid in range(1, n_e):
        area = int(e_stats[eid, cv2.CC_STAT_AREA])
        # Exclude tiny lint specks and ultra-thin stray marks; keep main motif elements
        if area < 120:
            continue
        kept_mask[e_lbl == eid] = 255
        kept_cc += 1

    if kept_mask.sum() < 500:
        return None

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
    corner_max = float(
        max(
            feat[: int(h * 0.14), : int(w * 0.14)].max(),
            feat[: int(h * 0.14), -int(w * 0.14) :].max(),
            feat[-int(h * 0.14) :, : int(w * 0.14)].max(),
            feat[-int(h * 0.14) :, -int(w * 0.14) :].max(),
        )
    )
    info = {
        "feature_mode": "inner_panel_lab_delta_e",
        "panel_bbox_xywh": [px, py, pw, ph],
        "panel_area_frac": round(float(best_area / (h * w)), 4),
        "panel_erode_px": erode_r,
        "panel_bg_lab_median": [round(float(x), 2) for x in bg_lab],
        "panel_cloth_de_p95_p99": [round(cloth_de_p95, 2), round(cloth_de_p99, 2)],
        "de_seed_thresh": round(thr_seed, 2),
        "de_ramp_lo_hi": [round(de_lo, 2), round(de_hi, 2)],
        "color_components_kept": kept_cc,
        "stem_components_kept": 0,
        "color_bbox_xyxy": [x_min, y_min, x_max, y_max],
        "feat_nonzero_frac_gt_01": round(float((feat > 0.1).mean()), 4),
        "feat_strong_frac_gt_05": round(float((feat > 0.5).mean()), 4),
        "outer_corner_max": round(corner_max, 5),
        "bottom_right_text_zone_max": 0.0,
        "stem_only_frac": 0.0,
    }
    return feat, info


def extract_embroidery_feature(srgb_u8: np.ndarray) -> tuple[np.ndarray, dict]:
    """Extract clean float32 [0,1] embroidery response including dark fine stems."""
    h, w, _ = srgb_u8.shape
    lab = cv2.cvtColor(srgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    panel_res = _extract_panel_feature(srgb_u8, lab)
    if panel_res is not None:
        print("[feat] Detected inner tinted silk panel -> using Lab Delta-E extractor")
        return panel_res
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    chroma = np.sqrt(a * a + b * b)

    # 1. Color seed mask from silk thread chroma (cyan/green/blue/sage are chromatic;
    # bare white fabric, T-marks and Job Name text all have C < 5)
    color_seed = (chroma > 8.5).astype(np.uint8)
    # Remove tiny noise specks
    color_seed = cv2.morphologyEx(
        color_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    # Keep only significant chromatic components (flowers, buds, leaves)
    num_cc, labels, cc_stats, _ = cv2.connectedComponentsWithStats(color_seed, connectivity=8)
    main_color = np.zeros((h, w), dtype=np.uint8)
    kept_cc = 0
    for cid in range(1, num_cc):
        area = cc_stats[cid, cv2.CC_STAT_AREA]
        if area < 400:
            continue
        x, y, cw, ch = (
            cc_stats[cid, cv2.CC_STAT_LEFT],
            cc_stats[cid, cv2.CC_STAT_TOP],
            cc_stats[cid, cv2.CC_STAT_WIDTH],
            cc_stats[cid, cv2.CC_STAT_HEIGHT],
        )
        # Exclude extreme image margin artifacts (outside embroidery frame)
        at_margin = x < w * 0.08 or (x + cw) > w * 0.92 or y < h * 0.08 or (y + ch) > h * 0.92
        if at_margin and area < 20000:
            continue
        main_color[labels == cid] = 255
        kept_cc += 1

    # 2. Build buffered embroidery ROI around the main colorful embroidery cluster
    # Close large gaps between leaves/flowers/stems, then expand to include outer curved dark stems
    ys, xs = np.where(main_color > 0)
    if len(xs) == 0:
        raise RuntimeError("No chromatic embroidery pixels detected!")
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    # Close large gaps between leaves/flowers/stems, then expand to include outer curved dark stems
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))
    roi_closed = cv2.morphologyEx(main_color, cv2.MORPH_CLOSE, close_k)
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (161, 161))
    roi_mask = cv2.dilate(roi_closed, dilate_k)

    # Guard strictly around the floral cluster (+pad top/left/bottom, tighter right pad
    # so Job Name text outside the embroidery stays completely excluded)
    pad_left = int(w * 0.045)
    pad_right = int(w * 0.016)
    pad_top = int(h * 0.060)
    pad_bot = int(h * 0.045)
    box_guard = np.zeros((h, w), dtype=np.uint8)
    box_guard[
        max(int(h * 0.08), y_min - pad_top) : min(int(h * 0.90), y_max + pad_bot),
        max(int(w * 0.08), x_min - pad_left) : min(int(w * 0.92), x_max + pad_right),
    ] = 255
    # Use the tight rectangular box_guard around the floral cluster as ROI so the
    # curving top arch stem (bridging wide white cloth above the leaves) is never carved out.
    # All 4 black T-marks and Job Name text lie well outside this box.
    roi_mask = box_guard

    # 3. Local background luminance to detect dark fine stems & silvery sage leaves cleanly
    # Downsample 4x for fast large-scale local white estimation via morphological closing
    sh, sw = h // 4, w // 4
    L_small = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
    L_bg_small = cv2.morphologyEx(
        L_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    L_bg_small = cv2.GaussianBlur(L_bg_small, (0, 0), 3.0)
    L_bg = cv2.resize(L_bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    dark_delta = np.maximum(0.0, L_bg - L)

    # 4. Dark stem & low-chroma sage leaf mask strictly inside ROI
    # Bare fabric & hoop shadow: dd p90 <= 3.1, L p10 >= 88.8; stems/leaves sit well beyond that
    stem_raw = ((dark_delta > 8.5) & (L < 83.0) & (roi_mask > 0)).astype(np.uint8)
    # Remove tiny lint/noise specks
    stem_raw = cv2.morphologyEx(
        stem_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    # Keep dark components that are either substantial (>=140 px) OR touch/lie near the chromatic mask
    near_color = cv2.dilate(main_color, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    num_s, s_labels, s_stats, _ = cv2.connectedComponentsWithStats(stem_raw, connectivity=8)
    stem_keep = np.zeros((h, w), dtype=np.uint8)
    kept_stems = 0
    for sid in range(1, num_s):
        area = s_stats[sid, cv2.CC_STAT_AREA]
        if area < 45:
            continue
        comp = s_labels == sid
        if area >= 140 or np.any(near_color[comp] > 0):
            stem_keep[comp] = 255
            kept_stems += 1

    # Restrict strictly to clusters connected to the main embroidery motif
    combined_bin = cv2.bitwise_or(main_color, stem_keep)
    bridged = cv2.dilate(combined_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    num_m, m_labels, m_stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    motif_keep = np.zeros((h, w), dtype=np.uint8)
    if num_m > 1:
        max_area = int(m_stats[1:, cv2.CC_STAT_AREA].max())
        for mid in range(1, num_m):
            if m_stats[mid, cv2.CC_STAT_AREA] >= max(5000, int(0.015 * max_area)):
                motif_keep[m_labels == mid] = 255
    valid_zone = cv2.dilate(motif_keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    # 5. Build clean soft float32 [0,1] response
    # Chroma ramp: [4.8 -> 0.0, 20.8 -> 1.0] (bare fabric noise < 4.7; preserves pale cyan & sage)
    chroma_resp = np.clip((chroma - 4.8) / 16.0, 0.0, 1.0)
    # Dark/contrast ramp: [6.0 -> 0.0, 28.0 -> 1.0] (captures fine black-green stems & silvery leaves)
    stem_resp = np.clip((dark_delta - 6.0) / 22.0, 0.0, 1.0)
    # Weight strictly to valid embroidery zone + soft edge dilation around kept structures
    soft_support = cv2.GaussianBlur(
        cv2.dilate(
            combined_bin & valid_zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        ).astype(np.float32)
        / 255.0,
        (0, 0),
        2.0,
    )
    feat = np.maximum(chroma_resp, stem_resp) * soft_support
    feat = cv2.GaussianBlur(feat.astype(np.float32), (0, 0), 0.7)
    feat = np.clip(feat, 0.0, 1.0).astype(np.float32)

    # Stats for self-check
    # Check outer corners & bottom-right text zone leakage
    corner_max = float(
        max(
            feat[: int(h * 0.14), : int(w * 0.14)].max(),
            feat[: int(h * 0.14), -int(w * 0.14) :].max(),
            feat[-int(h * 0.14) :, : int(w * 0.14)].max(),
            feat[-int(h * 0.14) :, -int(w * 0.14) :].max(),
        )
    )
    # Job Name text lives at x >= 2891 (~0.707*w), y in [1700, 2350] (~0.55..0.77*h)
    text_zone_max = float(feat[int(h * 0.54) :, int(w * 0.70) :].max())
    info = {
        "color_components_kept": kept_cc,
        "stem_components_kept": kept_stems,
        "color_bbox_xyxy": [x_min, y_min, x_max, y_max],
        "feat_nonzero_frac_gt_01": round(float((feat > 0.1).mean()), 4),
        "feat_strong_frac_gt_05": round(float((feat > 0.5).mean()), 4),
        "outer_corner_max": round(corner_max, 5),
        "bottom_right_text_zone_max": round(text_zone_max, 5),
        "stem_only_frac": round(
            float(((stem_keep > 0) & (main_color == 0) & (valid_zone > 0)).mean()), 5
        ),
    }
    return feat, info


def save_visualization(srgb_u8: np.ndarray, feat: np.ndarray, feat_info: dict, out_path: Path) -> None:
    """Create ~1800px wide QC image: top side-by-side overview, bottom zoomed center crop for fine stems."""
    h, w, _ = srgb_u8.shape
    panel_w = 900
    panel_h = round(h * panel_w / w)

    left = cv2.resize(srgb_u8, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    feat_u8 = np.clip(np.rint(feat * 255.0), 0, 255).astype(np.uint8)
    right_gray = cv2.resize(feat_u8, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    # Show heatmap (INFERNO) for instant clarity of soft values & stem continuity
    right_bgr = cv2.applyColorMap(right_gray, cv2.COLORMAP_INFERNO)
    right = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)

    # Draw ROI bbox on left & right for reference
    x0, y0, x1, y1 = feat_info["color_bbox_xyxy"]
    sx, sy = panel_w / w, panel_h / h
    cv2.rectangle(left, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (255, 80, 0), 2)
    cv2.rectangle(right, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (0, 255, 180), 2)

    # Middle strip: zoomed crop covering flower + silvery sage leaf
    cw = min(int(w * 0.34), int((x1 - x0) * 0.58))
    ch = round(cw * 0.52)
    cx = int(x0 * 0.42 + x1 * 0.58)
    cy = int(y0 * 0.36 + y1 * 0.64)
    cx0 = max(0, min(w - cw, cx - cw // 2))
    cy0 = max(0, min(h - ch, cy - ch // 2))

    # Show crop box in overview
    cv2.rectangle(
        left,
        (int(cx0 * sx), int(cy0 * sy)),
        (int((cx0 + cw) * sx), int((cy0 + ch) * sy)),
        (0, 220, 255),
        2,
    )
    cv2.rectangle(
        right,
        (int(cx0 * sx), int(cy0 * sy)),
        (int((cx0 + cw) * sx), int((cy0 + ch) * sy)),
        (0, 220, 255),
        2,
    )

    crop_h = 420
    crop_left = cv2.resize(
        srgb_u8[cy0 : cy0 + ch, cx0 : cx0 + cw], (panel_w, crop_h), interpolation=cv2.INTER_AREA
    )
    crop_feat = cv2.resize(
        feat_u8[cy0 : cy0 + ch, cx0 : cx0 + cw], (panel_w, crop_h), interpolation=cv2.INTER_AREA
    )
    crop_right = np.repeat(crop_feat[:, :, None], 3, axis=2)

    # Bottom strip: check lower-left detail (for panel mode) or top arch stem (for white-cloth mode)
    if feat_info.get("feature_mode") == "inner_panel_lab_delta_e":
        tx0 = max(0, x0 - int(0.04 * (x1 - x0)))
        tx1 = min(w, x0 + int((x1 - x0) * 0.45))
        ty0 = max(0, y0 + int((y1 - y0) * 0.62))
        ty1 = min(h, y1 + int(0.05 * (y1 - y0)))
        bot_label_l = "Detail crop (bottom-left): sRGB"
        bot_label_r = "Detail crop (bottom-left): dng_feat"
        mid_label_l = "Main motif crop: sRGB"
        mid_label_r = "Main motif crop: dng_feat (grayscale)"
    else:
        tx0, ty0 = max(0, x0 + int((x1 - x0) * 0.08)), max(0, y0 - int(h * 0.055))
        tx1, ty1 = min(w, x0 + int((x1 - x0) * 0.62)), min(h, y0 + int(h * 0.085))
        bot_label_l = "Top arch stem: sRGB"
        bot_label_r = "Top arch stem: dng_feat"
        mid_label_l = "Zoom crop: sRGB (flower & sage leaf)"
        mid_label_r = "Zoom crop: dng_feat (grayscale)"
    cv2.rectangle(left, (int(tx0 * sx), int(ty0 * sy)), (int(tx1 * sx), int(ty1 * sy)), (255, 220, 0), 2)
    cv2.rectangle(
        right, (int(tx0 * sx), int(ty0 * sy)), (int(tx1 * sx), int(ty1 * sy)), (255, 220, 0), 2
    )
    stem_h = 300
    stem_left = cv2.resize(srgb_u8[ty0:ty1, tx0:tx1], (panel_w, stem_h), interpolation=cv2.INTER_AREA)
    stem_feat = cv2.resize(feat_u8[ty0:ty1, tx0:tx1], (panel_w, stem_h), interpolation=cv2.INTER_AREA)
    stem_right = np.repeat(stem_feat[:, :, None], 3, axis=2)

    # Labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(left, f"dng_srgb ({w}x{h})", (16, 36), font, 0.9, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(left, f"dng_srgb ({w}x{h})", (16, 36), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "dng_feat (INFERNO, [0,1])", (16, 36), font, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(right, "dng_feat (INFERNO, [0,1])", (16, 36), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(crop_left, mid_label_l, (16, 34), font, 0.85, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(crop_left, mid_label_l, (16, 34), font, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(crop_right, mid_label_r, (16, 34), font, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(crop_right, mid_label_r, (16, 34), font, 0.85, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(stem_left, bot_label_l, (16, 32), font, 0.8, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(stem_left, bot_label_l, (16, 32), font, 0.8, (255, 220, 0), 2, cv2.LINE_AA)
    cv2.putText(stem_right, bot_label_r, (16, 32), font, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(stem_right, bot_label_r, (16, 32), font, 0.8, (255, 220, 0), 2, cv2.LINE_AA)

    top = np.hstack([left, right])
    mid = np.hstack([crop_left, crop_right])
    bot = np.hstack([stem_left, stem_right])
    canvas = np.vstack([top, mid, bot])
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Step 1: Decode DNG to flat-field sRGB and extract feature map"
    )
    p.add_argument("--artifact-dir", type=Path, default=None, help="Artifact root directory")
    p.add_argument("--dng", type=Path, default=None, help="Optional override for input DNG file")
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, dng_path=args.dng)
    ap.ensure_dirs()
    dng_path = ap.raw_dng
    srgb_path = ap.dng_srgb
    feat_path = ap.dng_feat
    meta_path = ap.dng_meta
    vis_path = ap.dng_feat_vis

    srgb_u8, color_stats = decode_dng(dng_path)
    cv2.imwrite(str(srgb_path), cv2.cvtColor(srgb_u8, cv2.COLOR_RGB2BGR))
    print("[save]", srgb_path, srgb_u8.shape)
    print("[stats]", json.dumps(color_stats, indent=2))

    feat, feat_info = extract_embroidery_feature(srgb_u8)
    np.save(str(feat_path), feat)
    print("[save]", feat_path, feat.shape, feat.dtype)
    print("[feat]", json.dumps(feat_info, indent=2))

    save_visualization(srgb_u8, feat, feat_info, vis_path)
    print("[save]", vis_path)

    meta = {
        "dng_path": str(dng_path),
        "srgb_path": str(srgb_path),
        "srgb_shape": list(srgb_u8.shape),
        "feat_path": str(feat_path),
        "feat_shape": list(feat.shape),
        "feat_dtype": str(feat.dtype),
        "feat_scale": 1.0,
        "downsample_from_default_crop": DOWNSAMPLE,
        "decode_method": color_stats.get(
            "decode_backend",
            "dng_gainmap_cv2_bayer_ea_forwardmatrix1_bradford_srgb_flatfield",
        ),
        "color_stats": color_stats,
        "feat_stats": feat_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[save]", meta_path)


if __name__ == "__main__":
    main()
