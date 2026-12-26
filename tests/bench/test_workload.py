"""A real cold/cached pair outside coverage. Speed itself is not a cloud gate."""

import json

import pytest

from tools.workload import measure_pair, validate_pair


def test_benchmark_pipeline(tmp_path):
    result = measure_pair(tmp_path, 1)
    assert result["points"] == 48000 and result["grid_pixels"] > 0
    assert result["cold"]["peaks"] and result["cached"]["peaks"]
    print("pair", json.dumps(result, allow_nan=False))
    for wrong in (
        {"stage_s": {}},
        {"peak_tree_bytes": 0},
        {"wall_s": float("nan")},
        {"cached": True},
        {"points_s": 10},
    ):
        with pytest.raises(ValueError):
            validate_pair({**result, "cold": {**result["cold"], **wrong}})
    for wrong in ({"glb_bytes": {}}, {"max_stitch_error_mm": 0.1}):
        with pytest.raises(ValueError):
            validate_pair({**result, **wrong})
