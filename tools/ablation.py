"""Frozen paired comparisons. All reference fields are independent of the estimators."""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from loomesh.core.assets.display import denoise_cloth_normals, estimate_illumination_gain, relight
from loomesh.core.registration.displacement import fit_displacement_rbf
from loomesh.core.registration.homography import estimate_compact_alignment
from loomesh.core.surface.cloth import iter_cloth_surface_fits

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "docs/benchmark-v1.json").read_bytes())


def _project(matrix, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def _motif(points, camera):
    image = np.zeros(len(points))
    for i, (x, y, radius) in enumerate(
        [
            (48, 52, 6),
            (175, 43, 8),
            (112, 66, 5),
            (62, 123, 9),
            (201, 125, 6),
            (148, 160, 7),
            (97, 151, 4),
            (188, 87, 4),
        ]
    ):
        d = np.sum((points - [x, y]) ** 2, axis=1) / (2 * radius**2)
        image += (0.97 - 0.025 * (i % 3)) * np.exp(-(d**1.2)) if camera else 0.45 * np.exp(-d)
    return image.astype("f4")


def _field(points, amplitude):
    return amplitude * np.sin((points - [40, 30]) / [39, 32])


def _registration_pair(amplitude):
    c, s = np.cos(np.radians(28)), np.sin(np.radians(28))
    truth = np.eye(3)
    truth[:2, :2] = np.array([[c, -s], [s, c]]) @ np.array([[1.15, 0.09], [0, 1.08]])
    truth[:2, 2] = 200 - truth[:2, :2] @ [120, 100]
    scan = _motif(np.indices((200, 240))[::-1].reshape(2, -1).T, False)
    target = _project(np.linalg.inv(truth), np.indices((400, 400))[::-1].reshape(2, -1).T)
    source = target.copy()
    for _ in range(10):
        source = target - _field(source, amplitude)
    photo = _motif(source, True)
    return scan.reshape(200, 240), photo.reshape(400, 400), truth


def registration(amplitude: float) -> dict:
    """Compare transforms in the same reference scan frame, including failed image bounds."""
    spec = PROTOCOL["registration"]
    scan, photo, truth = _registration_pair(amplitude)
    ecc, coarse, quality = estimate_compact_alignment(scan, photo)
    rng = np.random.default_rng(spec["seed"])
    held = rng.uniform([30, 35], [210, 170], (spec["points"], 2))
    train = np.mgrid[10:200:20, 10:240:20][::-1].reshape(2, -1).T.astype(float)
    targets = _project(truth, train + _field(train, amplitude))
    matches = _project(np.linalg.inv(ecc), targets) - train
    matches += np.random.default_rng(901).normal(0, 0.04, matches.shape)
    dx, dy, info = fit_displacement_rbf(
        train, matches, scan.shape, spec["smoothing"], spec["limit_px"], trusted=True
    )
    offsets = np.column_stack([map_coordinates(a, held.T[::-1], order=1) for a in (dx, dy)])
    answer = held + _field(held, amplitude)
    result = {}
    for label, model, q in (("coarse", coarse, held), ("ecc", ecc, held), ("rbf", ecc, held + offsets)):
        image = _project(model, q)
        valid = np.all((image >= 0) & (image <= 399), axis=1)
        error = np.linalg.norm(_project(np.linalg.inv(truth), image) - answer, axis=1)
        median, p95, maximum = np.percentile(error, [50, 95, 100])
        result[label] = {
            "median_px": float(median),
            "p95_px": float(p95),
            "max_px": float(maximum),
            "valid_fraction": float(valid.mean()),
            "handedness": int(np.sign(np.linalg.det(model))),
        }
    return {
        "n": len(held),
        "controls": len(train),
        "mode": info["mode"],
        "reason": info.get("reason"),
        "overlap": quality["overlap"],
        "methods": result,
    }


def _bases(x, y, z, held_out, embroidery):
    spec = PROTOCOL["cloth"]
    pitch = spec["spacing_mm"]
    yield "none", np.zeros_like(z)
    # Every baseline excludes the entire holdout before fitting or convolution.
    sigma = spec["lowpass_mm"] / pitch
    valid = ~held_out
    yield "gaussian", gaussian_filter(z * valid, sigma) / gaussian_filter(valid.astype(float), sigma)
    design = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    coeff = np.linalg.lstsq(design[valid], z[valid], rcond=None)[0]
    yield "quadratic", design @ coeff
    for name, mask in (("tps", valid), ("masked_tps", valid & ~embroidery)):
        yield name, next(iter_cloth_surface_fits(z, mask, pitch, (spec["lam2"],)))[0]


def cloth() -> dict:
    pitch = PROTOCOL["cloth"]["spacing_mm"]
    y, x = np.mgrid[-24:24:pitch, -30:30:pitch]
    base = np.sin(2 * np.pi * x / 48) + 0.2 * np.cos(2 * np.pi * y / 52)
    radius = np.hypot(x - 3, y + 1.2)
    stitch = 0.5 * np.exp(-0.5 * (radius / 0.8) ** 2)
    hold = np.hypot(x + 8, y - 6)
    roi = radius < 2.4
    z = base + stitch
    rows = {}
    for name, estimate in _bases(x, y, z, hold <= 3.6, radius <= 3.5):
        residual = (z - estimate)[roi]
        errors = (estimate - base)[hold < 2.4]
        rows[name] = {
            "rmse_mm": float(np.sqrt(np.mean(errors**2))),
            "max_mm": float(np.max(abs(errors))),
            "peak_relative": float(abs(residual.max() / stitch[roi].max() - 1)),
            "volume_relative": float(abs(residual.sum() / stitch[roi].sum() - 1)),
            "offset_mm": float(radius[roi][np.argmax(residual)]),
        }
    return rows


def _rgb(linear):
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(255 * srgb).astype("u1")


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _encode(v):
    return np.rint((_unit(v) + 1) * 127.5).astype("u1")


def display() -> dict:
    spec = PROTOCOL["display"]
    pitch = PROTOCOL["cloth"]["spacing_mm"]
    y, x = np.indices((320, 480))
    radius = np.hypot(x - 150, y - 160)
    mask = radius < 32
    guard = distance_transform_edt(~mask) <= 0.45 / pitch + 2**-0.5
    zone = (x > 30) & (radius > 50)
    valid = np.ones_like(mask)
    cloth_color = np.broadcast_to([0.19, 0.37, 0.52], (*x.shape, 3)).copy()
    cloth_color[mask] = [0.64, 0.035, 0.09]
    light = 1 + 0.17 * np.cos(2 * np.pi * x / 480) + 0.03 * (y / 160 - 1)
    raw = _rgb(cloth_color * light[..., None])
    target = _rgb(cloth_color).astype(float)
    normals = np.zeros_like(cloth_color)
    normals[..., 2] = 1
    normals[..., :2] = np.random.default_rng(spec["seed"]).normal(0, 0.12, (*x.shape, 2))
    normals[mask] = [0.7, 0.4, 0.2]
    original = _encode(normals)
    sigma = spec["sigma_mm"] / pitch
    smooth = _encode(cv2.GaussianBlur(original.astype(float) / 127.5 - 1, (0, 0), sigma))
    local = denoise_cloth_normals(original, valid, mask, pitch)
    corrected = relight(raw, estimate_illumination_gain(raw, valid, mask, pitch))
    rows = {}
    for name, n, rgb in (
        ("raw", original, raw),
        ("global", smooth, raw),
        ("local", local, raw),
        ("both", local, corrected),
    ):
        cosine = _unit(n[zone].astype(float) / 127.5 - 1)[:, 2]
        changed = np.any((original != n) | (raw != rgb), axis=-1)
        rows[name] = {
            "angle_deg": float(np.mean(np.degrees(np.arccos(np.clip(cosine, -1, 1))))),
            "rmse_u8": float(np.sqrt(np.mean((rgb[zone] - target[zone]) ** 2))),
            "protected_changed": int(changed[guard].sum()),
        }
    return rows


def revision() -> str:
    """Refuse to associate modified or separately installed code with a clean Git commit."""
    from loomesh.workflows.paths import PACKAGE_DIR

    if Path(PACKAGE_DIR).resolve() != (ROOT / "src/loomesh").resolve():
        raise ValueError("use this checkout's editable installation")
    dirty = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "src",
            "tools",
            "docs/benchmark-v1.json",
            "pyproject.toml",
        ],
        cwd=ROOT,
    )
    if dirty:
        raise ValueError("benchmark requires clean sources and tools")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def report() -> dict:
    import scipy

    sha = revision()
    return {
        "protocol": PROTOCOL["protocol"],
        "sha": sha,
        "spec_sha256": hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "affine": registration(0),
        "deformed": registration(2),
        "cloth": cloth(),
        "display": display(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
