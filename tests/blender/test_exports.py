"""Real Blender exports and independent GLB checks. Explicit external suite."""

import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import coverage
import cv2
import numpy as np
import pytest

from loomesh import pipeline
from loomesh.core.assets.gltf import write_glb
from tools.asset_fixture import make_assets
from tools.coverage_gate import BLENDER_EXPORT, checked_hits
from tools.gltf import read_glb, validate_format, verify_mesh


def _instrument(cmd, folder):
    # Blender embeds its own Python version. Use coverage's portable Python tracer.
    library = str(Path(coverage.__file__).resolve().parents[1])
    script = str(Path(__file__).resolve().parents[2] / BLENDER_EXPORT)
    filename = str(folder / "export.cov")
    start = (
        f"import sys; sys.path.append({library!r}); import coverage; sys.path.pop(); "
        f"sys._loomesh_cov=coverage.Coverage(config_file=False,timid=True,branch=True,"
        f"include=[{script!r}],data_file={filename!r},data_suffix=True); sys._loomesh_cov.start()"
    )
    stop = "import sys; sys._loomesh_cov.stop(); sys._loomesh_cov.save()"
    i, j = cmd.index("--python"), cmd.index("--")
    return [
        cmd[0],
        "--factory-startup",
        *cmd[1:i],
        "--python-expr",
        start,
        *cmd[i:j],
        "--python-expr",
        stop,
        *cmd[j:],
    ]


def _check_export_coverage(folder):
    cov = coverage.Coverage(config_file=False, branch=True, data_file=str(folder / "export.cov"))
    cov.combine(strict=True)
    report = folder / "export.json"
    cov.json_report(outfile=str(report))
    (data,) = json.loads(report.read_bytes())["files"].values()
    lines = set(data["executed_lines"] + data["missing_lines"])
    print("Blender coverage", data["summary"], data["missing_branches"])
    checked_hits({BLENDER_EXPORT: data}, {BLENDER_EXPORT: lines}, {BLENDER_EXPORT})


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    ap = make_assets(tmp_path_factory.mktemp("model"))
    task = pipeline.plan(ap.root, targets=["assets", "flatten"])
    for stage in task.stages:
        if stage.name in {"5b", "6b"}:
            cmd = pipeline.command(task, stage, ap)
            pipeline.execute(stage, _instrument(cmd, ap.root), ap)
            report = json.loads((ap.root / stage.outputs[2]).read_bytes())
            assert report["verify_info"]["faces"] > 0
            sheet = cv2.imread(str(ap.root / stage.outputs[3]))
            assert sheet is not None and sheet.std() > 10
    _check_export_coverage(ap.root)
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


def _web_variants(assets, folder, flat):
    files = [assets.flattened_glb if flat else assets.glb]
    textures = assets.pbr_textures(flat, False, False)
    with np.load(assets.mesh_data_flat if flat else assets.mesh_data) as grid:
        for limit in (0, 64):
            path = folder / f"web-{flat}-{limit}.glb"
            report = write_glb(path, grid, textures, limit)
            assert validate_format(path) >= 0
            files.append(path)
            print("texture RMSE", [t["rmse_u8"] for t in report["textures"]])
        return files, len(grid["faces"]), np.ptp(grid["vertices"], axis=0)[[0, 2, 1]]


def _check_webgl(rows, files, faces, bounds):
    assert len(rows) == 3
    for row, path in zip(rows, files, strict=True):
        assert row["bytes"] == path.stat().st_size
        assert row["triangles"] == faces
        assert row["decode_ms"] >= 0 and row["first_frame_ms"] >= 0
        assert min(row["estimated_texture_bytes"], row["geometry_bytes"]) > 0
        np.testing.assert_allclose(row["bounds_m"], bounds, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(
            np.asarray(row["corners"]) > 100, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]]
        )
        assert np.mean(row["lighting"][0]) > np.mean(row["lighting"][1]) + 50
        np.testing.assert_allclose(row["corners"], rows[0]["corners"], atol=5, rtol=0)
        np.testing.assert_allclose(row["lighting"], rows[0]["lighting"], atol=5, rtol=0)
    assert rows[2]["estimated_texture_bytes"] < rows[1]["estimated_texture_bytes"]


def test_browser_materials(assets, tmp_path):
    viewer = Path(__file__).resolve().parents[2] / "tools/webgl.cjs"
    variants = [_web_variants(assets, tmp_path, flat) for flat in (False, True)]
    sources = [p for files, _, _ in variants for p in files]
    raw = subprocess.check_output(["node", str(viewer), *sources], timeout=180)
    report = json.loads(raw)
    results = report["results"]
    assert len(results) == 6
    for i, (files, faces, bounds) in enumerate(variants):
        _check_webgl(results[3 * i : 3 * i + 3], files, faces, bounds)
    print("WebGL", json.dumps(report))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as summary:
            print("### WebGL / Chromium", report["browser"], file=summary)
            for kind, row in zip(["reference", "python", "limited"] * 2, results, strict=True):
                print(
                    f"- {kind} {row['triangles']} triangles, {row['bytes']} B, "
                    f"decode {row['decode_ms']:.2f} ms, draw {row['first_frame_ms']:.2f} ms, "
                    f"estimated textures {row['estimated_texture_bytes']} B",
                    file=summary,
                )
