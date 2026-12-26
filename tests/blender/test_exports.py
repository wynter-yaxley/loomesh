"""Real Blender exports and independent GLB checks. Explicit external suite."""

import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from loomesh import pipeline
from tools.asset_fixture import make_assets
from tools.gltf import read_glb, validate_format, verify_mesh


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    ap = make_assets(tmp_path_factory.mktemp("model"))
    task = pipeline.plan(ap.root, targets=["assets", "flatten"])
    for stage in task.stages:
        if stage.name in {"5b", "6b"}:
            cmd = pipeline.command(task, stage, ap)
            pipeline.execute(stage, [*cmd[:1], "--factory-startup", *cmd[1:]], ap)
            report = json.loads((ap.root / stage.outputs[2]).read_bytes())
            assert report["verify_info"]["faces"] > 0
            sheet = cv2.imread(str(ap.root / stage.outputs[3]))
            assert sheet is not None and sheet.std() > 10
    return ap


def _negative_cases(doc, buf, mesh, images):
    for key, reason in (("material", "material"), ("TEXCOORD_0", "UVs")):
        bad = deepcopy(doc)
        primitive = bad["meshes"][0]["primitives"][0]
        del (primitive if key == "material" else primitive["attributes"])[key]
        with pytest.raises(ValueError, match=reason):
            verify_mesh(bad, buf, mesh, images)
    with pytest.raises(ValueError, match="units"):
        verify_mesh(doc, buf, {**mesh, "vertices": mesh["vertices"] * 1000}, images)
    reversed_y = images[-1].copy()
    reversed_y[:, :, 1] = 255 - reversed_y[:, :, 1]
    with pytest.raises(ValueError, match="normal"):
        verify_mesh(doc, buf, mesh, [*images[:2], reversed_y])


def test_gltf_semantics(assets):
    for path, mesh, normal in (
        (assets.glb, assets.mesh_data, assets.normal_png),
        (assets.flattened_glb, assets.mesh_data_flat, assets.normal_flat_png),
    ):
        warnings = validate_format(path)
        print("Khronos errors=0 warnings=", warnings)
        doc, buf = read_glb(path)
        images = [cv2.imread(str(p)) for p in (assets.albedo_png, assets.roughness_png, normal)]
        with np.load(mesh) as data:
            verify_mesh(doc, buf, data, images)
            _negative_cases(doc, buf, data, images)


def _check_render(path):
    image = cv2.imread(str(path.with_name(path.name + ".png")))[:, :, ::-1]

    def patch(y, x):
        return image[y - 3 : y + 4, x - 3 : x + 4].mean(axis=(0, 1))

    observed = [patch(i, j) for i in (24, 104) for j in (24, 104)]
    np.testing.assert_array_equal(np.array(observed) > 100, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    assert patch(64, 32).mean() > patch(64, 96).mean() + 50


def test_blender_roundtrip(assets, tmp_path):
    # Only copy self-contained assets into a clean directory. Remove access to source textures.
    blender = pipeline.plan(assets.root, targets=["assets"]).blender
    base = [blender, "--background", "--factory-startup", "--python-exit-code", "1"]
    paths = [
        shutil.copy2(p, tmp_path)
        for p in (assets.glb, assets.blend, assets.flattened_glb, assets.flattened_blend)
    ]
    textures = assets.textures
    isolated = textures.rename(assets.root / "detached")
    try:
        subprocess.run(
            [*base, "--python", str(Path(__file__).with_name("probe.py")), "--", *paths],
            check=True,
            cwd=tmp_path,
            timeout=240,
        )
        for path in paths:
            _check_render(Path(path))
    finally:
        isolated.rename(textures)
    failing = tmp_path / "failure.py"
    failing.write_text('raise RuntimeError("intentional M4 failure")', encoding="utf8")
    result = subprocess.run([*base, "--python", failing], capture_output=True, timeout=90)
    assert result.returncode != 0 and b"intentional M4 failure" in result.stdout + result.stderr
