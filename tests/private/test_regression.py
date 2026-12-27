"""Opt-in controlled evidence only. Missing evidence is a failure on explicit invocation."""

import json
import os
from pathlib import Path

import pytest

from tools.real_evidence import evaluate


@pytest.fixture(scope="module")
def evidence():
    if os.getenv("CI") or not os.getenv("LOOMESH_PRIVATE_MANIFEST"):
        pytest.fail("run outside public CI with LOOMESH_PRIVATE_MANIFEST")
    data = json.loads(Path(os.environ["LOOMESH_PRIVATE_MANIFEST"]).read_bytes())
    return evaluate(data), data["repeat_limit_mm"]


def test_camera_scan_regression(evidence):
    result, _ = evidence
    assert result["passed"]


def test_repeatability_transfer(evidence):
    result, limit = evidence
    ranges = result["repeat_ranges_mm"]
    print("repeat_ranges_mm", ranges)
    assert result["passed"] and result["repeat_complete"]
    assert all(0 <= v <= limit for group in ranges.values() for v in group)
