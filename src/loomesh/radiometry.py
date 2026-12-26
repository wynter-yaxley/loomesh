"""DNG fast-path eligibility and scene-linear calibration shared by both decoders."""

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


def calibrate(rgb: np.ndarray, *, rawpy: bool) -> dict:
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
