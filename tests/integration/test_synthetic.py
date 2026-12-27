"""PIPE-01. Deterministic analytic scan and a separate 5x optical rendition, v1."""

import json
import sys
from dataclasses import replace

import cv2
import numpy as np

from loomesh import pipeline, step1_decode_dng
from loomesh.workflows import prepare_photo
from loomesh.workflows.manifest import digest, read_current
from tools.synthetic import SPOTS, photo, scan


def _camera(path, linear):
    rgb = photo()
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
    scan(ply)
    task = pipeline.plan(tmp_path / "art", ply=ply, dng=photo, targets=["flatten"])
    task = replace(task, stages=tuple(s for s in task.stages if not s.blender))
    run_stage = pipeline.execute

    def execute(stage, cmd, work):
        if stage.name == "1":
            with monkeypatch.context() as patch:
                patch.setattr(prepare_photo, "decode_dng", _camera)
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

    _verify_display(ap, ply, photo)


def _verify_display(ap, ply, photo):
    from loomesh import PipelineConfig
    from loomesh.core.assets.display import relight
    from tools.gltf import read_glb, verify_mesh

    config = PipelineConfig(denoise_cloth=True, deshadow=True, glb_backend="python")

    def task(settings):
        return pipeline.plan(
            ap.root,
            ply=ply,
            dng=photo,
            targets=["assets", "flatten"],
            config=settings,
            blender="missing-blender",
        )

    preserved = {
        p: digest(p)
        for p in (
            ply,
            photo,
            ap.dng_linear,
            ap.dng_srgb,
            ap.albedo_png,
            ap.normal_flat_png,
            ap.colored_ply,
            ap.flattened_colored_ply,
        )
    }
    result = pipeline.run(task(config))
    assert set(result["stages"]) == {"1", "2", "3a", "3b", "5a", "6a", "display", "5c", "6c"}
    assert result["stages"]["6a"]["cached"]
    assert all(digest(p) == sha for p, sha in preserved.items())

    def image(path):
        return cv2.imread(str(path))

    with np.load(ap.texture_validity) as mask:
        protected = cv2.dilate(mask["embroidery"].astype("u1"), np.ones((5, 5), np.uint8)).astype(bool)
    assert protected.any()
    for flat, glb, source in [
        (False, ap.web_glb, ap.mesh_data),
        (True, ap.web_flat_glb, ap.mesh_data_flat),
    ]:
        textures = ap.pbr_textures(flat, True, True)
        reference = ap.pbr_textures(flat, False, False)
        np.testing.assert_array_equal(image(textures[2])[protected], image(reference[2])[protected])
        with np.load(source) as mesh:
            verify_mesh(*read_glb(glb), mesh, [image(p) for p in textures])
    source = image(ap.albedo_png)[:, :, ::-1]
    np.testing.assert_array_equal(
        relight(source, np.load(ap.illumination_gain)), image(ap.display_albedo_png)[:, :, ::-1]
    )
    assert all(s["cached"] for s in pipeline.run(task(config))["stages"].values())
    limited = pipeline.run(task(replace(config, web_max_texture=96)))
    assert {k for k, v in limited["stages"].items() if not v["cached"]} == {"5c", "6c"}
    assert all(digest(p) == sha for p, sha in preserved.items())
    assert not ap.blend.exists() and not ap.glb.exists()
