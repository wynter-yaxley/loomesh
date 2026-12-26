import json

import pytest

from tools.security import check_sarif


def test_security_gate(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        check_sarif(tmp_path)
    report = tmp_path / "result.sarif"
    rule = {"id": "example", "properties": {"security-severity": "7.1"}}
    run = {"tool": {"driver": {"name": "CodeQL", "rules": [rule]}}, "results": []}

    def write():
        report.write_text(json.dumps({"runs": [run]}), encoding="utf8")

    write()
    check_sarif(tmp_path)
    run["results"].append({"ruleId": "example", "level": "warning"})
    write()
    with pytest.raises(ValueError, match="blocking"):
        check_sarif(tmp_path)
    run["results"].clear()
    run["invocations"] = [{"executionSuccessful": False}]
    write()
    with pytest.raises(ValueError, match="failed"):
        check_sarif(tmp_path)
