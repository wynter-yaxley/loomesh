import subprocess

import pytest

from loomesh.workflows.fusion import OPERATIONS
from tools.coverage_gate import (
    BLENDER_EXPORT,
    BLENDER_PREVIEW,
    STAGES,
    checked_hits,
    comparison_base,
    diff_lines,
    entry_line,
    stage_coverage,
)


def test_coverage_gate():
    path = "src/loomesh/sample.py"
    files = {
        path: {
            "executed_lines": list(range(1, 10)),
            "missing_lines": [10, 11],
            "summary": {"num_branches": 20, "covered_branches": 17},
        }
    }
    changes = diff_lines(f"+++ b/{path}\n@@ -1 +1,9 @@\n@@ -17 +10 @@\n@@ -20 +15,0 @@")
    assert checked_hits(files, changes, {path}) == (9, 10)
    files[path]["summary"]["covered_branches"] -= 1
    with pytest.raises(ValueError, match="branch"):
        checked_hits(files, changes, {path})
    changes[path].add(11)
    with pytest.raises(ValueError, match="90%"):
        checked_hits(files, changes, set())
    assert set(STAGES) == {"src/loomesh/" + op.script for op in OPERATIONS.values() if not op.blender}
    assert {BLENDER_EXPORT, BLENDER_PREVIEW} == {
        "src/loomesh/" + op.script for op in OPERATIONS.values() if op.blender
    }
    data = {
        n: {
            "executed_lines": [entry_line(n)],
            "functions": {"main": {"executed_lines": [18]}},
            "summary": {"covered_lines": 25, "num_statements": 100},
        }
        for n in STAGES
    }
    stage_coverage(data)
    for path, evidence in data.items():
        evidence["summary"]["covered_lines"] = 24
        with pytest.raises(ValueError, match="subprocess") as error:
            stage_coverage(data)
        assert path.split("/")[-1] in str(error.value)
        evidence["summary"]["covered_lines"] = 25
        evidence["functions"]["main"]["executed_lines"] = []
        with pytest.raises(ValueError, match="subprocess"):
            stage_coverage(data)
        evidence["functions"]["main"]["executed_lines"] = [18]
        evidence["executed_lines"] = []
        with pytest.raises(ValueError, match="subprocess"):
            stage_coverage(data)
        evidence["executed_lines"] = [entry_line(path)]


def test_comparison_base_excludes_self_and_untrusted_refs():
    def revision(ref):
        return subprocess.check_output(["git", "rev-parse", ref], text=True).strip()

    parent = revision("HEAD^")
    assert comparison_base("") == comparison_base(parent) == parent
    for invalid in ("--stat", "HEAD", revision("HEAD")):
        with pytest.raises(ValueError):
            comparison_base(invalid)
