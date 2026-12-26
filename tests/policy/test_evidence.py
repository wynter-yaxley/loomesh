import pytest

from tools.quality import fingerprint, matrix, required_cases, verify
from tools.quality import test_evidence as read_cases


def test_required_evidence(tmp_path):
    catalog = required_cases()
    jobs = matrix(False)
    assert len(matrix(True)) == 12
    assert set(jobs) == {"linux", "linux-min", "windows", "linux-311"}
    rows = [
        {
            "job": name,
            "sha": "abcd",
            "result": "success",
            "tests": len(catalog),
            "catalog": fingerprint(catalog),
            "suite": "a" * 64,
            "python": env["python"],
            "platform": "linux" if name.startswith("linux") else "win32",
            "minimum": env["minimum"],
        }
        for name, env in jobs.items()
    ]
    verify(rows, jobs, "abcd")
    for field, bad in (
        ("job", "unknown"),
        ("python", "2.7"),
        ("platform", "other"),
        ("minimum", None),
        ("catalog", "stale"),
        ("suite", "missing"),
        ("tests", 1),
        ("sha", "old"),
        ("result", "skipped"),
    ):
        with pytest.raises(ValueError):
            verify([{**rows[0], field: bad}, *rows[1:]], jobs, "abcd")
    xml = tmp_path / "test.xml"
    case = '<testcase classname="small" name="probe">{}</testcase>'
    for inner in ("", case.format("") * 2, case.format("<skipped/>"), case.format("<error/>")):
        xml.write_text(f"<testsuite>{inner}</testsuite>")
        with pytest.raises(ValueError):
            read_cases(xml, [("ID", "probe")])
    xml.write_text(f"<testsuite>{case.format('')}</testsuite>")
    with pytest.raises(ValueError, match="missing"):
        read_cases(xml, [("ID", "other")])
