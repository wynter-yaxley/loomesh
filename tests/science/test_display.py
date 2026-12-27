"""Independent physical reference fields for the optional display maps."""

import numpy as np
import pytest

from loomesh.core.assets.display import denoise_cloth_normals, estimate_illumination_gain, relight


def _encode(linear):
    return np.rint(
        255 * np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    ).astype("u1")


def test_cloth_only_denoising():
    y, x = np.indices((180, 240))
    stitch = (x - 100) ** 2 + (y - 90) ** 2 <= 25**2
    valid = (x > 10) & (y != 45)
    rng = np.random.default_rng(810)
    for tilt in (0, 0.15):
        truth = np.array([tilt, 0, np.sqrt(1 - tilt**2)])
        v = np.broadcast_to(truth, (*x.shape, 3)).copy()
        v[y > 70, :2] += rng.normal(0, 0.12, (np.count_nonzero(y > 70), 2))
        v[stitch] = [0.7, 0.4, 0.2]
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        raw = np.rint((v + 1) * 127.5).astype("u1")
        saved = raw.copy()
        out = denoise_cloth_normals(raw, valid, stitch, 0.15)
        protected = ((x - 100) ** 2 + (y - 90) ** 2 <= 28**2) | (x <= 13) | (abs(y - 45) <= 3)
        np.testing.assert_array_equal(raw, saved)
        np.testing.assert_array_equal(out[protected], raw[protected])

        def error(image, reference=truth):
            n = image[(x > 160) & (y > 80)].astype(float) / 127.5 - 1
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            return np.degrees(np.arccos(np.clip(n @ reference, -1, 1))).mean()

        assert error(out) < 0.45 * error(raw)
        np.testing.assert_array_equal(
            denoise_cloth_normals(raw, valid, ~np.zeros_like(valid), 0.15), raw
        )


def test_illumination_compensation():
    y, x = np.indices((320, 480))
    stitch = (x - 150) ** 2 + (y - 160) ** 2 < 32**2
    valid = x > 8
    cloth = np.broadcast_to([0.19, 0.37, 0.52], (*x.shape, 3)).copy()
    cloth[stitch] = [0.64, 0.035, 0.09]
    light = 1 + 0.17 * np.cos(2 * np.pi * x / 480) + 0.03 * (y / 160 - 1)
    raw = _encode(cloth * light[..., None])
    raw[~valid] = 0
    source = raw.copy()
    gain = estimate_illumination_gain(raw, valid, stitch, 0.15)
    out = relight(raw, gain)
    np.testing.assert_array_equal(raw, source)
    protected = (~valid) | stitch
    np.testing.assert_array_equal(out[protected], raw[protected])
    assert np.isfinite(gain).all() and gain.min() >= 0.75 and gain.max() <= 1.334
    target = _encode(cloth).astype(float)
    zone = (x > 30) & ((x - 150) ** 2 + (y - 160) ** 2 > 50**2)

    def rms(a):
        return np.sqrt(np.mean((a[zone] - target[zone]) ** 2))

    assert rms(out) < 0.35 * rms(raw)
    residual = out.astype(float) - target
    assert np.ptp(residual[zone].mean(axis=0)) < 1.0
    assert (
        np.abs(residual[valid & ~stitch]).max()
        <= np.abs(raw[valid & ~stitch] - target[valid & ~stitch]).max() + 1
    )
    ring = ((x - 150) ** 2 + (y - 160) ** 2 < 50**2) & ~stitch
    alternate = source.copy()
    alternate[stitch] = [255, 255, 255]
    np.testing.assert_array_equal(
        estimate_illumination_gain(alternate, valid, stitch, 0.15)[ring], gain[ring]
    )
    np.testing.assert_array_equal(
        estimate_illumination_gain(raw, valid, valid, 0.15), np.ones_like(gain)
    )
    np.testing.assert_array_equal(relight(raw, np.ones_like(gain)), raw)


def test_invalid_display_inputs():
    rgb = np.zeros((8, 9, 3), dtype="u1")
    keep = np.ones((8, 9), bool)
    for func in [estimate_illumination_gain, denoise_cloth_normals]:
        for image, mask, spacing in [
            (rgb[:2], keep, 0.15),
            (rgb.astype(float), keep, 0.15),
            (rgb, keep, 0),
            (rgb, keep[:2], 0.15),
        ]:
            with pytest.raises(ValueError):
                func(image, keep, mask, spacing)
    for gain in [np.full(keep.shape, np.nan), np.zeros((4, 4)), np.full(keep.shape, -1)]:
        with pytest.raises(ValueError):
            relight(rgb, gain)
