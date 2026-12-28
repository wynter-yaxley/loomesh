import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from loomesh import pipeline
from loomesh.core.files import digest
from loomesh.workflows import runner
from loomesh.workflows.manifest import key_for
from loomesh.workflows.paths import PACKAGE_DIR
from tools.real_evidence import (
    _observed_heights,
    _profile,
    check_inventory,
    compare_baseline,
    evaluate,
    landmark_errors,
)


def _capture(work, device, dng, split="development"):
    return {"work": work, "device": device, "inputs": {"ply": work, "dng": dng}, "split": split}


def test_reject_aliases_and_split_leakage():
    dev = [_capture("a", "x", "a1"), _capture("b", "y", "b1")]
    held = _capture("c", "z", "c1", "holdout")
    check_inventory([*dev, held, _capture("a", "x", "a2")])
    for extra in (
        [],
        [held, held],
        [held, _capture("b", "y", "a1")],
        [{**held, "device": "y"}],
        [{**held, "work": "a"}],
        [_capture("c", "z", "a1", "holdout")],
    ):
        with pytest.raises(ValueError):
            check_inventory([*dev, *extra])


def test_landmarks_invert_both_transforms():
    y, x = np.indices((20, 20), dtype=float)
    al = {"H_ply_to_dng": np.diag([3, 2, 1]), "flow_dx": 0.1 * x, "flow_dy": 0.2 * y}
    # Photo (19.8,19.2) maps back to grid (6,8), five grid cells from (3,4).
    measured = np.ones(x.shape, bool)

    def errors(pairs):
        return landmark_errors(al, pairs, 0.15, measured, (24, 24))

    np.testing.assert_allclose(errors([[3, 4, 19.8, 19.2]]), [0.75])
    for pairs in ([], [[1, 2, np.nan, 0]], [[1, 2, 500, 500]]):
        with pytest.raises(ValueError):
            errors(pairs)
    measured[8, 6] = False
    with pytest.raises(ValueError, match="unmeasured"):
        errors([[3, 4, 19.8, 19.2]])
    al["H_ply_to_dng"] = np.array([[1.0, 0, -3], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="outside photo"):
        errors([[1, 5, -1.9, 6]])
    with pytest.raises(ValueError, match="duplicate"):
        errors([[3, 4, 3, 4]] * 2)


def _simulate(stage, cmd, work):
    for name in stage.outputs:
        path = work.root / name
        path.write_bytes(
            b'{"glb_bytes":1,"blend_bytes":1,"verify_info":{"faces":1}}'
            if name.endswith(".json")
            else b"x"
        )
    cache = work.cache
    qa = work.qa
    grid = np.ones((10, 10))
    if stage.name == "1":
        np.save(work.dng_feat, grid)
        (qa / "dng_meta.json").write_text('{"decode_method":"synthetic"}')
    if stage.name == "2":
        np.savez(
            cache / "ply_maps.npz", height_map=grid * 2, valid_mask=grid > 0, measured_mask=grid > 0
        )
        np.savez(
            cache / "ply_frame.npz",
            mm_per_px=0.15,
            origin=np.zeros(3),
            basis=np.eye(3),
            u_min=0,
            v_max=0,
        )
    if stage.name == "3b":
        np.savez(
            cache / "alignment_result.npz",
            H_ply_to_dng=np.eye(3),
            flow_dx=grid * 0,
            flow_dy=grid * 0,
            vertex_valid=grid.ravel() > 0,
        )
    if stage.name == "6a":
        np.savez(cache / "flatten_surface.npz", f_full=grid, photo_valid=grid > 0)
        _write_flat(work.flattened_colored_ply, 1.0)
        stats = {
            "cloth_stats": {"raw_std_mm": 2, "flat_std_mm": 0.1, "flat_p99_p1_mm": 0.2},
            "embroidery_stats": {"main_motif_mean_mm": 1},
        }
        work.assets_meta_flat.write_text(json.dumps(stats))


def _write_flat(path, height):
    y, x = np.indices((10, 10))
    vertices = np.zeros((100, 6), "<f4")
    vertices[:, 0], vertices[:, 1] = x.ravel() * 0.15, -y.ravel() * 0.15
    vertices[:, 2], vertices[:, 5] = height, 1
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 100\n"
    header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
    path.write_bytes((header + "end_header\n").encode() + vertices.tobytes())


def _fake_run(folder, capture):
    task = pipeline.plan(folder, targets=["assets", "flatten"], blender=sys.executable)
    task.paths.raw.mkdir(parents=True)
    for k, path in task.inputs.items():
        path.write_text(capture["inputs"][k])
    report = pipeline.run(task)
    capture["inputs"] = report["inputs"]
    baseline = folder.with_suffix(".json")
    baseline.write_text(
        json.dumps(
            {
                "revision": "a" * 40,
                "inputs": report["inputs"],
                "metrics": {
                    "cloth_stats": {"raw_std_mm": 2, "flat_std_mm": 0.1, "flat_p99_p1_mm": 0.2},
                    "embroidery_stats": {"main_flower_mean_mm": 1},
                },
            }
        )
    )
    metrics = "raw_std_mm flat_std_mm flat_p99_p1_mm motif_mm landmark_p95_mm stitch_max_mm invalid_fraction annotation_mm"
    capture.update(
        folder=folder,
        raw=task.inputs,
        config={},
        baseline=baseline,
        baseline_sha256=digest(baseline),
        annotation_mm=0.0,
        decoder="synthetic",
        qa_approved=True,
        landmarks=[[x, y, x, y] for x in (1, 3, 5, 7, 8) for y in (1, 3, 5, 8)],
        profiles=[
            {"profile_id": name, "point_ids": ["a", "b"], "samples": [[4, row, 1], [5, row, 1]]}
            for row, name in enumerate(("thin", "dense", "edge"))
        ],
        limits=dict.fromkeys(metrics.split(), 0),
    )


def test_controlled_evidence_rejects_missing_and_stale_results(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "execute", _simulate)
    wheel = tmp_path / "fixture.whl"
    with ZipFile(wheel, "w") as z:
        for p in PACKAGE_DIR.rglob("*.py"):
            z.write(p, p.relative_to(PACKAGE_DIR.parent))
    captures = [
        _capture("a", "x", "a1"),
        _capture("b", "y", "b1"),
        _capture("a", "x", "a2"),
        _capture("c", "z", "c1", "holdout"),
        _capture("c", "z", "c2", "holdout"),
        _capture("b", "y", "b2"),
    ]
    for i in (0, 1, 3):
        source = captures[i]
        captures.append({**source, "inputs": {**source["inputs"], "ply": source["work"] + "-rescan"}})
    data = {"wheel": wheel, "sha256": digest(wheel), "captures": captures}
    for i, c in enumerate(captures):
        _fake_run(tmp_path / str(i), c)
    profiles = captures[2]["profiles"]
    profiles.reverse()
    profiles[0]["samples"][0][0] = 3
    result = evaluate(data)
    assert result["passed"] and result["repeat_complete"]
    assert result["repeat_ranges_mm"] == {k: [0.0] * 9 for k in ("photo", "scan", "combined")}
    only_photo = evaluate({**data, "captures": captures[:6]})
    assert not only_photo["repeat_complete"] and not only_photo["repeat_ranges_mm"]["scan"]
    _check_baseline(captures[0])

    profiles[-1]["samples"][1][2] = 1.2
    assert not evaluate(data)["passed"]
    profiles[-1]["samples"][1][2] = 1
    for invalid in (
        [],
        profiles[1:],
        [*profiles, profiles[0]],
        [*profiles[:2], dict(profiles[2], samples=profiles[0]["samples"][::-1])],
        [*profiles[:2], dict(profiles[2], point_ids=["b", "a"])],
    ):
        captures[2]["profiles"] = invalid
        with pytest.raises(ValueError, match="profile"):
            evaluate(data)
    captures[2]["profiles"] = profiles
    captures[-1]["qa_approved"] = False
    assert not evaluate(data)["passed"]
    captures.pop(2)
    assert not evaluate(data)["repeat_complete"]
    captures[-1].pop("folder")
    assert not evaluate(data)["passed"]
    with pytest.raises(ValueError, match="candidate"):
        evaluate({**data, "sha256": "stale"})
    folder = tmp_path / "0"
    (folder / "qa/dng_meta.json").write_text("{}")
    evaluate(data)
    snapshot = next((folder / ".loomesh/runs").iterdir())
    pointer = folder / ".loomesh/current.json"
    original = pointer.read_bytes()
    saved = snapshot / "manifest.json"
    _reject_incomplete_export(original, pointer, saved, data)
    _reject_wrong_height(snapshot, original, pointer, saved, data)
    record = json.loads(original)
    helpers = record["stages"]["2"]["parameters"]["helpers"]
    assert "core/scan.py" in helpers
    helpers.pop("core/scan.py")
    pointer.write_text(json.dumps(record))
    saved.write_bytes(pointer.read_bytes())
    with pytest.raises(ValueError, match="dependencies"):
        evaluate(data)
    pointer.write_bytes(original)
    saved.write_bytes(original)
    (snapshot / "qa/dng_meta.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        evaluate(data)


def _reject_wrong_height(snapshot, original, pointer, saved, data):
    # A fully checksummed but geometrically incorrect PLY must fail even with a perfect cache.
    record = json.loads(original)
    stage = record["stages"]["6a"]
    name = next(k for k in stage["outputs"] if k.endswith(".ply"))
    _write_flat(snapshot / name, 1.25)
    stage["outputs"][name] = digest(snapshot / name)
    export = record["stages"]["6b"]
    params = export["parameters"]
    params["upstream"]["6a"][1] = stage["outputs"]
    export["key"] = key_for(params)
    pointer.write_text(json.dumps(record))
    saved.write_bytes(pointer.read_bytes())
    assert not evaluate(data)["passed"]
    _write_flat(snapshot / name, 1.0)
    pointer.write_bytes(original)
    saved.write_bytes(original)


def _reject_incomplete_export(original, pointer, saved, data):
    for change in ("outputs", "upstream", "revision", "flags"):
        record = json.loads(original)
        stage = record["stages"]["6b"]
        params = stage["parameters"]
        if change == "outputs":
            params["outputs"] = []
            stage["outputs"] = {}
        elif change == "upstream":
            params["upstream"].pop("6a")
        elif change == "revision":
            params["revision"] += 1
        else:
            params["flags"] = []
        stage["key"] = key_for(params)
        pointer.write_text(json.dumps(record))
        saved.write_bytes(pointer.read_bytes())
        with pytest.raises(ValueError, match="contract"):
            evaluate(data)
    pointer.write_bytes(original)
    saved.write_bytes(original)


def _check_baseline(capture):
    folder = capture["folder"]
    for change in (
        {"baseline": folder / "qa/assets_meta_flat.json"},
        {"baseline_sha256": "wrong"},
        {"inputs": {"dng": "different"}},
    ):
        with pytest.raises(ValueError, match="baseline"):
            compare_baseline(folder, {**capture, **change})


def test_interpolated_grid_is_not_an_observation(tmp_path):
    np.savez(
        tmp_path / "flatten_surface.npz", f_full=np.zeros((1, 3)), photo_valid=[[True, True, False]]
    )
    np.savez(
        tmp_path / "ply_maps.npz",
        height_map=[[1, 1, 1]],
        valid_mask=[[True, False, True]],
        measured_mask=[[False, True, True]],
    )
    for col, error in ((0, "unmeasured"), (1, "unmeasured"), (2, "unmeasured"), (3, "centers")):
        with pytest.raises(ValueError, match=error):
            _profile(*_observed_heights(tmp_path), [[col, 0, 1]])
    with pytest.raises(ValueError, match="duplicate"):
        _profile(*_observed_heights(tmp_path), [[0, 0, 1], [0, 0, 2]])
