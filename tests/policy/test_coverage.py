import pytest

from tools.coverage_gate import STAGES, checked_hits, diff_lines, stage_coverage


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
    data = {"src/loomesh/" + n: {"summary": {"covered_lines": 5, "num_statements": 100}} for n in STAGES}
    with pytest.raises(ValueError, match="subprocess"):
        stage_coverage(data)
