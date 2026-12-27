"""DNG metadata, GainMap correction and Bayer-to-linear RGB conversion."""

import logging
import struct
from pathlib import Path

import cv2
import numpy as np

# Target half of the DNG DefaultCropSize in each axis.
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


def read_dng_tags(path: Path) -> dict:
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
    tags: dict = {}
    with open(path, "rb") as f:
        hdr = f.read(8)
        endian = "<" if hdr[:2] == b"II" else ">"
        if hdr[:2] not in (b"II", b"MM") or struct.unpack(endian + "H", hdr[2:4])[0] != 42:
            raise ValueError("invalid TIFF header")
        tags["byte_order"] = endian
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
            tags[tag] = _decode_tag(tag, typ, fmt, cnt, endian, raw)
    return tags


def _decode_tag(tag, typ, fmt, cnt, endian, raw):
    if tag in (51009, 51022):
        return raw
    elif typ == 2:
        return raw.rstrip(b"\x00").decode("ascii", errors="replace")
    elif typ in (5, 10):
        pairs = struct.unpack(endian + fmt * cnt, raw)
        return [pairs[j] / pairs[j + 1] if pairs[j + 1] else 0.0 for j in range(0, len(pairs), 2)]
    else:
        vals = list(struct.unpack(endian + fmt * cnt, raw))
        return vals[0] if cnt == 1 else vals


def parse_gain_maps(op2_bytes: bytes | None) -> list[dict]:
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
            return []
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
        if (
            map_planes != 1
            or not np.all(np.isfinite(gains) & (gains > 0))
            or min(sp_v, sp_h, row_pitch, col_pitch) <= 0
        ):
            raise ValueError("invalid GainMap")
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
        top, left, bottom, right = gm["top"], gm["left"], gm["bottom"], gm["right"]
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
            # Prefer edge-aware when the installed OpenCV supports it.
            code = getattr(cv2, name + "_EA", code)
            logging.getLogger(__name__).debug("Verified RGGB demosaic code %d", code)
            return code
    raise RuntimeError("Failed to verify OpenCV RGGB Bayer demosaic code")


def demosaic_gainmap(
    raw: np.ndarray, tags: dict, gain_maps: list[dict]
) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
    """Demosaic an uncompressed RGGB strip and return linear sRGB, crop and levels."""
    black = float(tags[50714][0]) if isinstance(tags[50714], list) else float(tags[50714])
    white = float(tags[50717])
    crop_x, crop_y = [int(v) for v in tags[50719]]
    crop_w, crop_h = [int(v) for v in tags[50720]]
    as_shot = np.array(tags[50728], dtype=np.float32)
    # Tag 50964 is ForwardMatrix1 (D65, Illuminant 21)
    fm1 = np.array(tags[50964], dtype=np.float32).reshape(3, 3)
    raw_f = (raw.astype(np.float32) - black) / (white - black)
    np.clip(raw_f, 0.0, 1.0, out=raw_f)

    # Apply DNG OpcodeList2 GainMaps (lens shading correction)
    _apply_gain_maps(raw_f, gain_maps)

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

    return lin_rgb, (crop_x, crop_y, crop_w, crop_h), black, white
