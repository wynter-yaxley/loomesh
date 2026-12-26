from datetime import date

import pytest

from tools.audit import ADVISORY, EXPIRES, classify


def test_advisory_scope(tmp_path):
    pins = {("pillow", "13.0.0")}
    today = date(2026, 12, 26)
    source = tmp_path / "plot.py"
    source.write_text("import matplotlib", encoding="utf8")
    issue = {"id": ADVISORY, "fix_versions": []}
    package = {"name": "pillow", "version": "13.0.0", "vulns": []}
    data = {"dependencies": [package]}
    assert classify(data, 0, pins, today, [tmp_path]) is None
    package["vulns"].append(issue)
    assert ADVISORY in classify(data, 1, pins, today, [tmp_path])
    for status, req, day in [(0, pins, today), (2, pins, today), (1, set(), today), (1, pins, EXPIRES)]:
        with pytest.raises(ValueError):
            classify(data, status, req, day, [tmp_path])
    for bad in ({"id": "unrelated", "fix_versions": []}, {"id": ADVISORY, "fix_versions": ["13.1.0"]}):
        package["vulns"] = [bad]
        with pytest.raises(ValueError):
            classify(data, 1, pins, today, [tmp_path])
    package["vulns"] = [issue, issue]
    with pytest.raises(ValueError):
        classify(data, 1, pins, today, [tmp_path])
    package["vulns"] = [issue]
    source.write_text("from PIL import ImageMath", encoding="utf8")
    with pytest.raises(ValueError, match="ImageMath"):
        classify(data, 1, pins, today, [tmp_path])
