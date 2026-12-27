import struct
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import rawpy

from loomesh.core.imaging.dng import M_D50_TO_D65, M_XYZ_TO_SRGB, parse_gain_maps
from loomesh.core.imaging.features import extract_embroidery_response
from loomesh.core.imaging.radiometry import (
    adjust_neutral_balance_inplace,
    color_record,
    correct_flat_field,
    supports_gainmap,
)
from loomesh.workflows import prepare_photo as dng


def _tags():
    body = struct.pack(">10I4dI4f", 0, 0, 32, 40, 0, 1, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1)
    matrix = np.linalg.inv(M_XYZ_TO_SRGB @ M_D50_TO_D65)
    return {
        "byte_order": "<",
        256: 40,
        257: 32,
        258: 16,
        259: 1,
        262: 32803,
        273: 8,
        279: 2560,
        33421: [2, 2],
        33422: [0, 1, 1, 2],
        50714: [64] * 4,
        50717: 16448,
        50719: [2, 2],
        50720: [35, 27],
        50728: [1] * 3,
        50964: matrix.ravel().tolist(),
        51009: struct.pack(">5I", 1, 9, 1, 0, len(body)) + body,
    }


def test_decode_dispatch(tmp_path, monkeypatch):
    tags = _tags()
    assert supports_gainmap(tags, 2568)
    assert not supports_gainmap({}, 2568)
    assert not supports_gainmap(tags, 2567)
    path = tmp_path / "ifd.dng"
    for endian, marker in (("<", b"II"), (">", b"MM")):
        path.write_bytes(marker + struct.pack(endian + "HIHHHI4B", 42, 8, 1, 33422, 1, 4, 0, 1, 1, 2))
        header = dng.read_dng_tags(path)
        assert header["byte_order"] == endian and header[33422] == tags[33422]
    path.write_bytes(bytes(2568))
    monkeypatch.setattr(dng, "decode_dng_rawpy", lambda *_: "fallback")
    for change in (
        {"byte_order": ">"},
        {259: 7},
        {273: [8, 80]},
        {279: [30, 30]},
        {330: 16},
        {258: 12},
        {33422: [1, 2, 0, 1]},
        {50728: [0] * 3},
        {50714: [1, 2]},
        {50717: 64},
        {50720: [40, 32]},
        {50964: [0] * 9},
        {51009: bytes(4)},
        {274: 6},
    ):

        def header_for_file(_, change=change):
            return tags | change

        monkeypatch.setattr(dng, "read_dng_tags", header_for_file)
        assert dng.decode_dng(path) == "fallback"


@pytest.mark.parametrize("raw_backend", [False, True])
def test_no_neutral_reference(raw_backend):
    for color in ([0.8, 0.1, 0.01], [0.002] * 3, [0.51] * 3, [1.0] * 3):
        image = np.full((100, 100, 3), color, np.float32)
        image[0, :3] = 0.4
        before = image.copy()
        result = adjust_neutral_balance_inplace(image, rawpy=raw_backend)
        assert result["calibration"] == "insufficient_neutral"
        assert result["exposure_gain"] == 1 and result["wb_trim"] == [1] * 3
        np.testing.assert_array_equal(image, before)
    with pytest.raises(ValueError, match="non-finite"):
        adjust_neutral_balance_inplace(np.full_like(image, np.nan), rawpy=raw_backend)
    neutral = np.repeat(np.linspace(0.2, 0.8, 10000).reshape(100, 100, 1), 3, axis=2)
    status = adjust_neutral_balance_inplace(neutral, rawpy=raw_backend)
    assert status["calibration"] == "neutral_median" and np.isfinite(neutral).all()


def test_linear_color_and_scale(tmp_path, monkeypatch):
    path = tmp_path / "source.dng"
    linear = tmp_path / "color.npy"
    ramp = np.repeat(np.arange(10000, 12048, dtype=np.uint16).reshape(32, 64, 1), 3, axis=2)
    ramp[:, 0] = [40111, 24567, 201]

    def postprocess(**kw):
        assert kw["output_bps"] == 16 and kw["gamma"] == (1, 1) and kw["no_auto_bright"]
        return ramp

    sizes = SimpleNamespace(left_margin=7, top_margin=4, width=64, height=32, flip=0)
    obj = SimpleNamespace(postprocess=postprocess, sizes=sizes)
    monkeypatch.setattr(rawpy, "imread", lambda _: nullcontext(obj))
    preview, record = dng.decode_dng_rawpy(path, linear)
    rgb = np.load(linear)
    assert rgb.dtype == np.float32 and preview.dtype == np.uint8
    assert record["crop_xywh"] == [7, 4, 64, 32] and record["scale_xy"] == [1, 1]
    assert record["color_space"] == "sRGB" and record["preview_bits"] == 8
    assert color_record(rgb, (7, 4, 32, 64), 6, "rawpy")["scale_xy"] == [1, 1]
    np.testing.assert_allclose(rgb, ramp.astype(float) / 65535 * record["exposure_gain"], rtol=3e-7)
    assert np.unique(rgb[:, 1:, 0]).size > 1000
    # Independent RGGB mosaic, unity gain map and neutral camera transform.
    raw = np.tile([[8064, 4064], [4064, 2064]], (16, 20)).astype("<u2")
    path.write_bytes(bytes(8) + raw.tobytes())
    monkeypatch.setattr(dng, "read_dng_tags", lambda _: _tags())
    preview, record = dng.decode_dng(path, linear)
    assert record["crop_xywh"] == [2, 2, 35, 27] and record["scale_xy"] == [17 / 35, 13 / 27]
    assert record["gain_map_count"] == 1 and record["linear_dtype"] == "float32"
    assert preview.shape == (13, 17, 3) and record["calibration"] == "insufficient_neutral"
    np.testing.assert_allclose(np.load(linear)[5, 5], np.array([8000, 4000, 2000]) / 16384, atol=1e-6)


def test_panel_response_excludes_seam_and_lint():
    photo = np.full((400, 500, 3), 240, "u1")
    photo[30:380, 30:490] = (240, 224, 192)
    photo[200:300, 105:210] = (186, 12, 1)
    photo[150:156, 150:156] = 0
    response, info = extract_embroidery_response(photo)
    assert info["feature_mode"] == "inner_panel_lab_delta_e"
    assert info["color_bbox_xyxy"] == [105, 200, 209, 299]
    assert response[250, 155] > 0.95
    assert response[30, 155] == response[153, 153] == 0


@pytest.mark.parametrize("side", [48, 80, 200, 290])
def test_unembroidered_patch_is_not_an_inner_panel(side):
    # Too small, no interior after eroding, empty interior, and no outer cloth.
    photo = np.full((300, 300, 3), 240, "u1")
    start = (300 - side) // 2
    photo[start : start + side, start : start + side] = (240, 224, 192)
    _, info = extract_embroidery_response(photo)
    assert "feature_mode" not in info


def test_neutral_fabric_rejects_margins_and_keeps_dark_lines():
    photo = np.full((320, 400, 3), 230, "u1")
    photo[:25, :25] = (20, 80, 200)
    photo[60:70, 90:100] = (20, 80, 200)
    with pytest.raises(RuntimeError, match="No chromatic"):
        extract_embroidery_response(photo)
    photo[90:170, 120:220] = (20, 80, 200)
    photo[170:183, 120:185] = 25
    response, info = extract_embroidery_response(photo)
    assert info["color_components_kept"] == info["detail_components_kept"] == 1
    assert response[10, 10] == 0 and response[175, 150] > 0.9


def test_flat_field_preserves_neutrality():
    # A known quadratic luminance fall-off on neutral cloth.
    y, x = np.ogrid[-1:1:1024j, -1:1:1280j]
    intensity = (0.7 - 0.14 * (x * x + y * y)).astype("f4")
    rgb = np.repeat(intensity[:, :, None], 3, axis=2)
    corrected, applied, ratio = correct_flat_field(rgb)
    assert applied and ratio < 0.85
    assert corrected.std() < intensity.std() * 0.1
    np.testing.assert_array_equal(corrected[:, :, 0], corrected[:, :, 2])


def test_gainmap_opcode_and_tiff_types(tmp_path):
    assert parse_gain_maps(None) == []
    assert parse_gain_maps(struct.pack(">5I", 1, 8, 1, 0, 0)) == []
    with pytest.raises(ValueError, match="invalid GainMap"):
        parse_gain_maps(_tags()[51009][:-4] + bytes(4))
    path = tmp_path / "tags.dng"
    path.write_bytes(b"no image")
    with pytest.raises(ValueError, match="invalid TIFF header"):
        dng.read_dng_tags(path)
    path.write_bytes(
        b"II"
        + struct.pack("<HIH", 42, 8, 4)
        + struct.pack("<HHI4s", 271, 2, 4, b"ABC")
        + struct.pack("<HHII", 282, 5, 1, 58)
        + struct.pack("<HHII", 51009, 7, 4, 0)
        + struct.pack("<HHII", 1, 55, 1, 0)
        + struct.pack("<II", 3, 2)
    )
    tags = dng.read_dng_tags(path)
    assert tags[271] == "ABC" and tags[282] == [1.5] and tags[51009] == bytes(4)
    assert 1 not in tags
