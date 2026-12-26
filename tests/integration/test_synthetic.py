"""PIPE-01. Deterministic analytic scan and a separate 5x optical rendition, v1."""

import json
import sys
from dataclasses import replace

import cv2
import numpy as np

from loomesh import pipeline, step1_decode_dng
from loomesh.manifest import read_current

SPOTS = [
    (48, 52, 7),
    (175, 43, 9),
    (112, 66, 6),
    (62, 123, 10),
    (201, 125, 7),
    (148, 160, 8),
    (97, 151, 6),
    (188, 87, 6),
]


def _scan(path):
    row, col = np.indices((200, 240))
    z = 0.08 * np.cos(2 * np.pi * col / 270)
    for a, b, r in SPOTS:
        z += 0.5 * np.exp(-((((col - a) ** 2 + (row - b) ** 2) / r**2) ** 2))
    dy, dx = np.gradient(z, 0.15)
    normal = np.stack((-dx, dy, np.ones_like(z)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    xyz = np.stack((col * 0.15, -row * 0.15, z), axis=2)
    vertices = np.concatenate((xyz, normal), axis=2).astype("<f4")
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {z.size}\n"
    header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
    header += "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    path.write_bytes(
        header.encode() + vertices.tobytes() + b"\x03" + np.array([0, 240, 1], "<i4").tobytes()
    )


def _camera(path, linear):
    rgb = np.full((1100, 1300, 3), 228, "u1")
    for a, b, r in SPOTS:
        cv2.circle(rgb, (50 + 5 * a, 50 + 5 * b), 5 * r, (31, 140, 190), -1, cv2.LINE_AA)
    np.save(linear, ((rgb.astype("f4") / 255 + 0.055) / 1.055) ** 2.4)
    return rgb, {"scale_xy": [1, 1], "decode_backend": "synthetic"}


def _read_ply(path):
    header, data = path.read_bytes().split(b"end_header\n", 1)
    assert b"element vertex 48000" in header
    assert data[-13:] == b"\x03" + np.array([0, 240, 1], "<i4").tobytes()
    return np.frombuffer(
        data[:-13], dtype=[("xyz", "<f4", 3), ("n", "<f4", 3), ("rgb", "u1", 3)]
    ).reshape(200, 240)


def test_synthetic_pipeline(tmp_path, monkeypatch):
    ply = tmp_path / "surface.ply"
    photo = tmp_path / "optical.dng"
    photo.write_bytes(b"synthetic camera input")
    _scan(ply)
    task = pipeline.plan(tmp_path / "art", ply=ply, dng=photo, targets=["flatten"])
    task = replace(task, stages=tuple(s for s in task.stages if not s.blender))
    run_stage = pipeline.execute

    def execute(stage, cmd, work):
        if stage.name == "1":
            with monkeypatch.context() as patch:
                patch.setattr(step1_decode_dng, "decode_dng", _camera)
                patch.setattr(sys, "argv", cmd[1:])
                step1_decode_dng.main()
        else:
            run_stage(stage, cmd, work)

    monkeypatch.setattr(pipeline, "execute", execute)
    ap = task.paths
    result = pipeline.run(task)
    assert read_current(ap.root) == json.loads(json.dumps(result))
    assert set(result["stages"]) == {"1", "2", "3a", "3b", "5a", "6a"}
    with np.load(ap.alignment_result) as registration:
        info = json.loads(str(registration["metrics_json"]))
        assert info["mode"] == "homog" and info["reason"] == "insufficient_distinct_matches"
        assert not registration["flow_dx"].any() and not registration["flow_dy"].any()
        assert info["invalid_vertices"] == np.count_nonzero(~registration["vertex_valid"])
        assert info["valid_fraction"] > 0.97
    colored = _read_ply(ap.colored_ply)
    flat = _read_ply(ap.flattened_colored_ply)
    np.testing.assert_array_equal(flat["rgb"], colored["rgb"])
    for a, b, _ in SPOTS:
        np.testing.assert_allclose(flat["rgb"][b, a], [31, 140, 190], atol=1)
        assert 0.4 < flat["xyz"][b, a, 2] < 0.6
    np.testing.assert_array_equal(flat["rgb"][95, 120], [228] * 3)
    with np.load(ap.flatten_surface) as surface:
        diagnostics = json.loads(str(surface["diagnostics_json"]))
        assert diagnostics["cell_mm"] == 1.2 and diagnostics["anchor_fraction"] > 0.5
        assert not (surface["cloth_fit_mask"] & ~surface["photo_valid"]).any()
        assert surface["emb_mask"].any() and np.isfinite(surface["f_full"]).all()
        assert not (surface["cloth_fit_mask"] & surface["emb_mask"]).any()
    with np.load(ap.texture_validity) as validity:
        albedo = cv2.imread(str(ap.albedo_png))
        assert albedo.shape[:2] == validity["albedo"].shape
        assert np.count_nonzero(albedo[:, :, 2] < 60) > 100
        assert validity["feature"].shape == cv2.imread(str(ap.roughness_png)).shape[:2]
    assert cv2.imread(str(ap.normal_flat_png)).std() > 1
    assert all(s["cached"] for s in pipeline.run(task)["stages"].values())
