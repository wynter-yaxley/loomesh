import json
import re

import pytest

from tools.quality import ROOT, _catalog, fingerprint, matrix, required_cases, verify, verify_all
from tools.quality import test_evidence as read_cases


def test_catalog_uses_explicit_gates():
    cases = json.loads((ROOT / "docs/test-catalog.json").read_bytes())["cases"]
    cases[0]["milestone"] = "future"
    assert _catalog(cases)["core"] == required_cases()
    for missing in ("STITCH-16", "STITCH-21", "PERF-05"):
        with pytest.raises(ValueError, match="missing active"):
            _catalog([case for case in cases if case["id"] != missing])
    cases[0]["gates"] = {"bench": cases[0]["gates"]["core"]}
    with pytest.raises(ValueError, match="gate"):
        _catalog(cases)


def test_required_evidence(tmp_path):
    catalog = required_cases()
    variants = [row for row in catalog if row[0] == "GEO-04"]
    xml = tmp_path / "missing_variant.xml"
    xml.write_text(
        '<testsuite><testcase classname="tests.unit.test_scan" name="test_translated_scan_preserves_pixel_centers[f4]"/></testsuite>'
    )
    with pytest.raises(ValueError, match="f8"):
        read_cases(xml, variants)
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
    case = '<testcase classname="tests.policy.test_evidence" name="test_required_evidence">{}</testcase>'
    for inner in ("", case.format("") * 2, case.format("<skipped/>"), case.format("<error/>")):
        xml.write_text(f"<testsuite>{inner}</testsuite>")
        with pytest.raises(ValueError):
            read_cases(xml, [("ID", ("tests.policy.test_evidence", "test_required_evidence"))])
    xml.write_text(f"<testsuite>{case.format('')}</testsuite>")
    with pytest.raises(ValueError, match="missing"):
        read_cases(xml, [("ID", ("tests.policy.test_evidence", "other"))])


def test_m3_evidence_cannot_omit_any_group(tmp_path):
    catalog = required_cases()
    ids = {
        f"{prefix}-{i:02d}"
        for prefix, n in (("RAW", 3), ("MAP", 1), ("REG", 3), ("TPS", 3), ("PIPE", 1))
        for i in range(1, n + 1)
    }
    assert ids <= set(dict(catalog))
    xml = tmp_path / "incomplete.xml"
    fake = "".join(f'<testcase classname="tests.unrelated" name="{name}"/>' for _, (_, name) in catalog)
    xml.write_text(f"<testsuite>{fake}</testsuite>")
    with pytest.raises(ValueError, match="missing"):
        read_cases(xml, catalog)
    for missing in sorted(ids):
        rows = "".join(
            f'<testcase classname="{module}" name="{name}"/>'
            for key, (module, name) in catalog
            if key != missing
        )
        xml.write_text(f"<testsuite>{rows}</testsuite>")
        with pytest.raises(ValueError, match=re.escape(dict(catalog)[missing][1])):
            read_cases(xml, catalog)


def test_required_m4_suites(tmp_path):
    assert "PKG-02" in dict(required_cases())
    assert set(dict(required_cases("private"))) == {"REAL-01", "REAL-02"}
    jobs = matrix(False)

    def summary(job, cases, suite):
        return {
            "job": job,
            "tests": len(cases),
            "sha": "new",
            "result": "success",
            "suite": suite,
            "catalog": fingerprint(cases),
            "platform": "linux",
            "python": "3.12",
            "minimum": False,
        }

    rows = [
        {
            **summary(k, required_cases(), "core"),
            "python": v["python"],
            "minimum": v["minimum"],
            "platform": "linux" if k.startswith("linux") else "win32",
        }
        for k, v in jobs.items()
    ]
    for group, identifiers in (
        ("bench", {"PERF-02", "PERF-03", "PERF-05", "BENCH-06"}),
        ("blender", {"GLB-01", "GLB-02", "WEB-01", "PLY-RENDER-01", "STITCH-06"}),
    ):
        cases = required_cases(group)
        assert set(dict(cases)) == identifiers
        xml = tmp_path / "test.xml"
        items = [f'<testcase classname="{module}" name="{name}"/>' for _, (module, name) in cases]
        xml.write_text("<testsuite>" + items[0] + "</testsuite>")
        with pytest.raises(ValueError, match="missing"):
            read_cases(xml, cases)
        xml.write_text("<testsuite>" + "".join(items) + "</testsuite>")
        xml.with_suffix(".collected.json").write_text(json.dumps([pair for _, pair in cases]))
        rows.append(summary(group, cases, read_cases(xml, cases)[1]))
    states = ["success"] * 7
    verify_all(rows, jobs, "new", states)
    # A passing test with the correct name but the wrong source module is not valid evidence.
    old = fingerprint([("tests.bench.test_scale", name) for _, (_, name) in required_cases("bench")])
    with pytest.raises(ValueError, match="external evidence"):
        verify_all([*rows[:-2], {**rows[-2], "suite": old}, rows[-1]], jobs, "new", states)
    for key, value in (("sha", "old"), ("suite", "other"), ("catalog", "old"), ("tests", 1)):
        with pytest.raises(ValueError):
            verify_all([*rows[:-1], {**rows[-1], key: value}], jobs, "new", states)
    with pytest.raises(ValueError):
        verify_all(rows[:-2], jobs, "new", states)
    with pytest.raises(ValueError):
        verify_all(rows, jobs, "new", [*states[:-1], "skipped"])


def test_m5_and_benchmarks_require_all_evidence(tmp_path):
    xml = tmp_path / "missing.xml"
    for group, ids in [
        (
            "core",
            ("PBR-01", "PBR-02", "WEB-01", "BENCH-01", "BENCH-02", "BENCH-03", "BENCH-04", "BENCH-05"),
        ),
        ("bench", ("BENCH-06", "PERF-05")),
        ("blender", ("WEB-01", "STITCH-06")),
    ]:
        cases = required_cases(group)
        for missing in ids:
            rows = "".join(
                f'<testcase classname="{module}" name="{name}"/>'
                for key, (module, name) in cases
                if key != missing
            )
            xml.write_text(f"<testsuite>{rows}</testsuite>")
            with pytest.raises(ValueError, match=re.escape(dict(cases)[missing][1])):
                read_cases(xml, cases)


def test_collection_cannot_lose_uncatalogued_test(tmp_path):
    xml = tmp_path / "core.xml"
    xml.write_text('<testsuite><testcase classname="tests.synthetic" name="test_a"/></testsuite>')
    required = [("ID", ("tests.synthetic", "test_a"))]
    captured = [["tests.synthetic", "test_a"], ["tests.synthetic", "test_b[1]"]]
    xml.with_suffix(".collected.json").write_text(json.dumps(captured))
    with pytest.raises(ValueError, match="collection"):
        read_cases(xml, required)
