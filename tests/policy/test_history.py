"""History must be selective, replayable and immune to a single noisy measurement."""

import json

import pytest

from tools.bench_history import compare, fingerprint, read_history, record
from tools.workload import STAGES

MIB = 2**20
CONTEXT = {"points": 48000, "grid_pixels": 50000, "inputs": ["dng", "ply"], "browser": None}
SHA = "a" * 40


def _pair(seconds=10, rss=500):
    def run(cached):
        return {
            "stage_s": dict.fromkeys(STAGES, 0.1),
            "wall_s": seconds,
            "points_s": 48000 / seconds,
            "peak_tree_bytes": rss * MIB,
            "return_code": 0,
            "peak_disk_bytes": 1000,
            "cached": cached,
        }

    return {
        **CONTEXT,
        "cold": run(False),
        "cached": run(True),
        "glb_bytes": {"regular": 1000, "flat": 1000},
        "max_stitch_error_mm": 0.01,
        "max_color_error_u8": 1,
    }


def test_benchmark_history(tmp_path):
    first = record(tmp_path, CONTEXT, SHA, _pair)
    assert first["decision"]["status"] == "building"
    path = next(tmp_path.glob("*.json"))
    assert read_history(tmp_path, CONTEXT) == [first]
    other = {**CONTEXT, "threads": 4}
    assert fingerprint(other) != fingerprint(CONTEXT)
    with pytest.raises(ValueError, match="mixed"):
        read_history(tmp_path, other)
    with pytest.raises(ValueError, match="workload"):
        record(tmp_path, CONTEXT, SHA, lambda: {**_pair(), "inputs": ["foreign"]})
    with pytest.raises(ValueError):
        record(tmp_path, CONTEXT, SHA, lambda: _pair(float("nan")))
    with pytest.raises(RuntimeError):
        record(tmp_path, CONTEXT, SHA, _fail)
    assert read_history(tmp_path, CONTEXT) == [first]
    copy = tmp_path / "duplicate.json"
    copy.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="digest"):
        read_history(tmp_path, CONTEXT)
    copy.unlink()
    first["trials"][0]["cold"]["wall_s"] = 1
    path.write_text(json.dumps(first))
    with pytest.raises(ValueError, match="digest"):
        read_history(tmp_path, CONTEXT)


def _fail():
    raise RuntimeError("child failed")


def test_benchmark_alerts(tmp_path):
    for n in range(1, 7):
        row = record(tmp_path, CONTEXT, SHA, _pair)
        assert row["decision"]["status"] == ("building" if n <= 3 else "ok")
    rows = read_history(tmp_path, CONTEXT)
    below = compare(rows, [_pair(11.5, 628)])
    assert below["status"] == "ok" and below["basis"] == [2, 3, 4, 5, 6]
    assert compare(rows, [_pair(11.6)])["status"] == "retest"
    assert compare(rows, [_pair(10, 629)])["status"] == "retest"
    slow = iter([_pair(15), _pair(10), _pair(14)])
    alarm = record(tmp_path, CONTEXT, SHA, lambda: next(slow))
    assert alarm["decision"]["status"] == "alert"
    assert alarm["decision"]["metrics"]["cold"]["wall_s"] == 14
    jitter = iter([_pair(10, 800), _pair(10, 509), _pair()])
    good = record(tmp_path, CONTEXT, SHA, lambda: next(jitter))
    assert good["decision"]["status"] == "ok" and len(good["trials"]) == 3
    assert good["decision"]["basis"] == [2, 3, 4, 5, 6]
    assert read_history(tmp_path, CONTEXT)[-1] == good


def test_relative_and_absolute_limits(tmp_path):
    for _ in range(3):
        record(tmp_path, CONTEXT, SHA, lambda: _pair(1, 2000))
    rows = read_history(tmp_path, CONTEXT)
    assert compare(rows, [_pair(1.49, 2299)])["status"] == "ok"
    assert compare(rows, [_pair(1.51, 2301)])["status"] == "retest"


def test_session_discards_warmup_and_isolates_environments(tmp_path, monkeypatch):
    import os

    from tools import workstation

    for key in list(os.environ):
        if key.startswith(("COV_CORE_", "COVERAGE_")):
            monkeypatch.delenv(key)
    for key in workstation.THREADS:
        monkeypatch.setenv(key, "2")
    monkeypatch.setattr(workstation, "HISTORY", tmp_path)
    monkeypatch.setattr(workstation, "ROOT", tmp_path)
    monkeypatch.setattr(workstation, "revision", lambda: SHA)
    samples = iter([_pair(999), _pair(), _pair(), _pair(), _pair(15), _pair(15), _pair(15)])
    monkeypatch.setattr(workstation, "measure_pair", lambda *args, **kwargs: next(samples))
    assert workstation.collect("small", 4, browser=False) == 1
    folder = next(tmp_path.glob("small-*"))
    context = workstation.environment(_pair())
    rows = read_history(folder, context)
    assert len(rows) == 4 and rows[0]["decision"]["metrics"]["cold"]["wall_s"] == 10
    assert rows[3]["decision"]["status"] == "alert"
    assert set(context["threads"].values()) == {"1"}
    monkeypatch.setenv("COVERAGE_FILE", "covered")
    with pytest.raises(ValueError, match="coverage"):
        workstation.collect("small", 1, browser=False)
