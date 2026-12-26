import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pytest

from loomesh.manifest import digest
from tools.real_evidence import check_inventory, evaluate, landmark_errors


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


def _fake_run(folder, capture):
    cache = folder / "cache"
    qa = folder / "qa"
    state = folder / ".loomesh"
    for path in [cache, qa, state]:
        path.mkdir(parents=True)
    grid = np.ones((10, 10))
    np.savez(cache / "ply_maps.npz", height_map=grid * 2, valid_mask=grid > 0)
    np.savez(cache / "flatten_surface.npz", f_full=grid)
    np.savez(cache / "ply_frame.npz", mm_per_px=0.15)
    np.savez(
        cache / "alignment_result.npz",
        H_ply_to_dng=np.eye(3),
        flow_dx=grid * 0,
        flow_dy=grid * 0,
        vertex_valid=grid > 0,
    )
    stats = {
        "cloth_stats": {"raw_std_mm": 2, "flat_std_mm": 0.1, "flat_p99_p1_mm": 0.2},
        "embroidery_stats": {"main_flower_mean_mm": 1},
    }
    (qa / "assets_meta_flat.json").write_text(json.dumps(stats))
    (folder / "baseline.json").write_text(json.dumps(stats))
    (qa / "dng_meta.json").write_text('{"decode_method":"synthetic"}')
    record = {
        "parameters": {"script": hashlib.sha256(b"stage").hexdigest(), "helpers": {}},
        "outputs": {
            p.relative_to(folder).as_posix(): digest(p) for p in [*cache.iterdir(), *qa.iterdir()]
        },
    }
    state_data = {
        "schema": 1,
        "inputs": capture["inputs"],
        "stages": dict.fromkeys(["1", "2", "3a", "3b", "5a", "5b", "6a", "6b"], record),
    }
    (state / "current.json").write_text(json.dumps(state_data))
    metrics = "raw_std_mm flat_std_mm flat_p99_p1_mm motif_mm landmark_p95_mm stitch_max_mm invalid_fraction annotation_mm"
    capture.update(
        folder=folder,
        baseline=folder / "baseline.json",
        annotation_mm=0.0,
        decoder="synthetic",
        qa_approved=True,
        landmarks=[[3, 4, 3, 4]],
        profile_id="one",
        profile=[[4, 6, 1]],
        limits=dict.fromkeys(metrics.split(), 0),
    )


def test_controlled_evidence_rejects_missing_and_stale_results(tmp_path):
    wheel = tmp_path / "fixture.whl"
    with ZipFile(wheel, "w") as z:
        z.writestr("loomesh/stage.py", b"stage")
    captures = [
        _capture("a", "x", "a1"),
        _capture("b", "y", "b1"),
        _capture("a", "x", "a2"),
        _capture("c", "z", "c1", "holdout"),
    ]
    data = {"wheel": wheel, "sha256": digest(wheel), "captures": captures}
    for i, c in enumerate(captures):
        _fake_run(tmp_path / str(i), c)
    assert evaluate(data) == {"passed": True, "repeat_ranges_mm": [0.0]}
    captures[-1]["qa_approved"] = False
    assert not evaluate(data)["passed"]
    captures.pop(2)
    assert not evaluate(data)["repeat_ranges_mm"]
    captures[-1].pop("folder")
    assert not evaluate(data)["passed"]
    with pytest.raises(ValueError, match="candidate"):
        evaluate({**data, "sha256": "stale"})
    (tmp_path / "0/qa/dng_meta.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        evaluate(data)
