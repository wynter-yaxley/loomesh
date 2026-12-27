"""Step 1: Decode DNG and prepare the image features used by registration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.core.imaging.dng import M_D50_TO_D65 as M_D50_TO_D65
from loomesh.core.imaging.dng import M_XYZ_TO_SRGB as M_XYZ_TO_SRGB
from loomesh.core.imaging.dng import demosaic_gainmap, parse_gain_maps
from loomesh.core.imaging.dng import read_dng_tags as _read_dng_tags
from loomesh.core.imaging.features import extract_embroidery_response
from loomesh.core.imaging.radiometry import (
    adjust_neutral_balance_inplace,
    color_record,
    correct_flat_field,
    linear_to_srgb_u8,
    measure_color_stats,
    supports_gainmap,
)
from loomesh.workflows.paths import ArtifactPaths


def decode_dng_rawpy(dng_path: Path, linear_path: Path | None = None) -> tuple[np.ndarray, dict]:
    """Decode computational/linear DNG without OpcodeList2 GainMap via rawpy."""
    import rawpy

    t0 = time.perf_counter()
    with rawpy.imread(str(dng_path)) as r:
        sizes = r.sizes
        crop = (sizes.left_margin, sizes.top_margin, sizes.width, sizes.height)
        flip = sizes.flip
        rgb16 = r.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
        )
    lin_rgb = np.clip(rgb16.astype(np.float32) / 65535.0, 0.0, 1.0)
    stats = color_record(lin_rgb, crop, flip, "rawpy_linear16_srgb")
    srgb_u8 = _finish(lin_rgb, stats, linear_path, rawpy=True)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats.update(gain_map_count=0, flat_field_applied=False)
    return srgb_u8, stats


def _finish(rgb, stats, path, *, rawpy):
    stats.update(adjust_neutral_balance_inplace(rgb, rawpy=rawpy))
    if path is not None:
        np.save(path, rgb)
    preview = linear_to_srgb_u8(rgb)
    stats.update(measure_color_stats(preview))
    return preview


def decode_dng(dng_path: Path, linear_path: Path | None = None) -> tuple[np.ndarray, dict]:
    """Decode DNG to flat-field sRGB uint8.

    Auto-detects OpcodeList2 GainMap DNGs (e.g. Xiaomi/Redmi RGGB) vs computational/SubIFD0
    DNGs (e.g. Huawei Pura GBRG) decoded via rawpy.
    """
    t0 = time.perf_counter()
    tags = _read_dng_tags(dng_path)
    if not supports_gainmap(tags, dng_path.stat().st_size):
        return decode_dng_rawpy(dng_path, linear_path)
    gain_maps = parse_gain_maps(tags[51009])
    if not gain_maps:
        return decode_dng_rawpy(dng_path, linear_path)
    w = int(tags[256])
    h = int(tags[257])
    strip_off = int(tags[273])

    raw = np.fromfile(dng_path, dtype="<u2", offset=strip_off, count=h * w).reshape(h, w)
    lin_rgb, crop, black, white = demosaic_gainmap(raw, tags, gain_maps)
    lin_rgb, flat_applied, ratio_after_gm = correct_flat_field(lin_rgb)
    print(f"[decode] After GainMap corner/center lum ratio = {ratio_after_gm:.3f}")
    stats = color_record(
        lin_rgb,
        crop,
        0,
        "dng_gainmap_cv2_bayer_ea_forwardmatrix1_bradford_srgb_flatfield",
    )
    stats.update(black_level=black, white_level=white)
    srgb_u8 = _finish(lin_rgb, stats, linear_path, rawpy=False)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["gain_map_count"] = len(gain_maps)
    stats["flat_field_applied"] = flat_applied
    stats["corner_center_ratio_after_gm"] = round(ratio_after_gm, 4)
    return srgb_u8, stats


def extract_embroidery_feature(srgb_u8: np.ndarray) -> tuple[np.ndarray, dict]:
    response, info = extract_embroidery_response(srgb_u8)
    if info.get("feature_mode") == "inner_panel_lab_delta_e":
        print("[feat] Detected inner tinted silk panel -> using Lab Delta-E extractor")
    return response, info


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

    # Show the same crop box on both overviews.
    for panel in (left, right):
        cv2.rectangle(
            panel,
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

    def label(panel, title, y, scale, color, outline=(20, 20, 20)):
        for ink, thickness in ((outline, 4), (color, 2)):
            cv2.putText(
                panel, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA
            )

    label(left, f"dng_srgb ({w}x{h})", 36, 0.9, (255, 255, 255))
    label(right, "dng_feat (INFERNO, [0,1])", 36, 0.9, (255, 255, 255), (0, 0, 0))
    label(crop_left, mid_label_l, 34, 0.85, (0, 230, 255))
    label(crop_right, mid_label_r, 34, 0.85, (0, 230, 255), (0, 0, 0))
    label(stem_left, bot_label_l, 32, 0.8, (255, 220, 0))
    label(stem_right, bot_label_r, 32, 0.8, (255, 220, 0), (0, 0, 0))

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

    srgb_u8, color_stats = decode_dng(dng_path, ap.dng_linear)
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
        "downsample_from_default_crop": 1 / color_stats["scale_xy"][0],
        "decode_method": color_stats["decode_backend"],
        "linear_path": str(ap.dng_linear),
        "color_stats": color_stats,
        "feat_stats": feat_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[save]", meta_path)


if __name__ == "__main__":
    main()
