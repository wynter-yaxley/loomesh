import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from loomesh import pipeline
from loomesh.workflows import runner
from loomesh.workflows.manifest import digest
from loomesh.workflows.paths import PACKAGE_DIR
from tools.real_evidence import _measure_profiles, check_inventory, evaluate, landmark_errors


def _capture(work, device, dng, split="development"):
    return {"work": work, "device": device, "inputs": {"ply": work, "dng": dng}, "split": split}


def test_reject_aliases_and_split_leakage():
    dev = [_capture("a", "x", "a1"), _capture("b", "y", "b1")]
    held = _capture("c", "z", "c1", "holdout")
    check_inventory([*dev, held, _capture("a", "x", "a2")])
    for extra in (
        [],
        [held, held],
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
    np.testing.assert_allclose(landmark_errors(al, [[3, 4, 19.8, 19.2]], 0.15), [0.75])
    for pairs in ([], [[1, 2, np.nan, 0]], [[1, 2, 500, 500]]):
        with pytest.raises(ValueError):
            landmark_errors(al, pairs, 0.15)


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
        (qa / "dng_meta.json").write_text('{"decode_method":"synthetic"}')
    if stage.name == "2":
        np.savez(
            cache / "ply_maps.npz", height_map=grid * 2, valid_mask=grid > 0, measured_mask=grid > 0
        )
        np.savez(cache / "ply_frame.npz", mm_per_px=0.15)
    if stage.name == "3b":
        np.savez(
            cache / "alignment_result.npz",
            H_ply_to_dng=np.eye(3),
            flow_dx=grid * 0,
            flow_dy=grid * 0,
            vertex_valid=grid > 0,
        )
    if stage.name == "6a":
        np.savez(cache / "flatten_surface.npz", f_full=grid)
        stats = {
            "cloth_stats": {"raw_std_mm": 2, "flat_std_mm": 0.1, "flat_p99_p1_mm": 0.2},
            "embroidery_stats": {"main_motif_mean_mm": 1},
        }
        work.assets_meta_flat.write_text(json.dumps(stats))


def _fake_run(folder, capture):
    task = pipeline.plan(folder, targets=["assets", "flatten"], blender=sys.executable)
    task.paths.raw.mkdir(parents=True)
    for k, path in task.inputs.items():
        path.write_text(capture["inputs"][k])
    report = pipeline.run(task)
    capture["inputs"] = report["inputs"]
    (folder / "baseline.json").write_bytes(
        task.paths.assets_meta_flat.read_bytes().replace(b"main_motif", b"main_flower")
    )
    metrics = "raw_std_mm flat_std_mm flat_p99_p1_mm motif_mm landmark_p95_mm stitch_max_mm invalid_fraction annotation_mm"
    capture.update(
        folder=folder,
        baseline=folder / "baseline.json",
        annotation_mm=0.0,
        decoder="synthetic",
        qa_approved=True,
        landmarks=[[3, 4, 3, 4]],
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
    data = {"wheel": wheel, "sha256": digest(wheel), "captures": captures}
    for i, c in enumerate(captures):
        _fake_run(tmp_path / str(i), c)
    profiles = captures[2]["profiles"]
    profiles.reverse()
    profiles[0]["samples"][0][0] = 3
    assert evaluate(data) == {"passed": True, "repeat_ranges_mm": [0.0] * 9}
    profiles[-1]["samples"][1][2] = 1.2
    assert not evaluate(data)["passed"]
    profiles[-1]["samples"][1][2] = 1
    for invalid in (
        [],
        profiles[1:],
        [*profiles, profiles[0]],
        [*profiles[:2], dict(profiles[2], point_ids=["b", "a"])],
    ):
        captures[2]["profiles"] = invalid
        with pytest.raises(ValueError, match="profile"):
            evaluate(data)
    captures[2]["profiles"] = profiles
    captures[-1]["qa_approved"] = False
    assert not evaluate(data)["passed"]
    captures.pop(2)
    assert not evaluate(data)["repeat_ranges_mm"]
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


def test_interpolated_grid_is_not_an_observation(tmp_path):
    np.savez(tmp_path / "flatten_surface.npz", f_full=np.zeros((1, 2)))
    np.savez(
        tmp_path / "ply_maps.npz",
        height_map=[[1, 1]],
        valid_mask=[[True, False]],
        measured_mask=[[False, True]],
    )
    for col, error in ((0, "unmeasured"), (1, "unmeasured"), (2, "centers")):
        with pytest.raises(ValueError, match=error):
            _measure_profiles(tmp_path, [{"profile_id": "line", "samples": [[col, 0, 1]]}])
