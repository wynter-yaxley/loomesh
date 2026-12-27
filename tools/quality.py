"""CI policy, independent of the package being tested."""

import ast
import hashlib
import json
import os
import re
import sys
import zipfile
from functools import cache
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = {"bench", "blender"}
MINIMUM_CASES = {"core": 79, "bench": 3, "blender": 5, "private": 2}
FIELDS = {"job", "sha", "result", "tests", "suite", "catalog", "python", "platform", "minimum"}


def check_jobs(results, expected, sha):
    if not expected or len(results) != len(expected) or {r["job"] for r in results} != expected:
        raise ValueError("missing or duplicated jobs")
    if any(r["sha"] != sha or r["result"] != "success" or r["tests"] <= 0 for r in results):
        raise ValueError("required job failed, skipped, empty or stale")


def matrix(extended):
    jobs = {}
    for system in ("linux", "windows"):
        for py in ("3.10", "3.11", "3.12"):
            for minimum in (True, False):
                suffix = "" if py == "3.12" and not minimum else "-" + py.replace(".", "")
                name = system + suffix + ("-min" if minimum else "")
                if name == "linux-310-min":
                    name = "linux-min"
                if extended or name in {"linux-min", "linux-311", "linux", "windows"}:
                    jobs[name] = {
                        "name": name,
                        "os": "ubuntu-latest" if system == "linux" else "windows-latest",
                        "python": py,
                        "minimum": minimum,
                    }
    return jobs


def fingerprint(values):
    return hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest()


@cache
def _test_nodes():
    return {
        (path.relative_to(ROOT).as_posix(), node.name)
        for path in (ROOT / "tests").rglob("test_*.py")
        for node in ast.parse(path.read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }


def _catalog(cases):
    groups = {name: [] for name in MINIMUM_CASES}
    used = set()
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate catalog ID")
    for case in cases:
        for gate, node in case["gates"].items():
            path, name = node.split("::")
            suite = Path(path).parts[1]
            expected = suite if suite in EXTERNAL or suite == "private" else "core"
            if gate != expected or (path, name) not in _test_nodes() or node in used:
                raise ValueError(f"invalid catalog gate or node: {gate} {node}")
            used.add(node)
            module = ".".join(Path(path).with_suffix("").parts)
            variants = case.get("variants", [None])
            if not variants or len(set(variants)) != len(variants):
                raise ValueError("missing or duplicated variants")
            for variant in variants:
                test = name if variant is None else f"{name}[{variant}]"
                groups[gate].append((case["id"], (module, test)))
    if any(len(dict(groups[k])) < n for k, n in MINIMUM_CASES.items()):
        raise ValueError("missing active catalog entry")
    return groups


def required_cases(group="core"):
    cases = json.loads((ROOT / "docs/test-catalog.json").read_bytes())["cases"]
    return _catalog(cases)[group]


def test_evidence(xml, required):
    cases = ET.parse(xml).findall(".//testcase")
    identities = [(c.attrib["classname"], c.attrib["name"]) for c in cases]
    if not identities or len(identities) != len(set(identities)):
        raise ValueError("empty or duplicated test evidence")
    actual = set(identities)
    missing = {name for _, name in required} - actual
    if missing or any(c.find(k) is not None for c in cases for k in ("skipped", "error", "failure")):
        raise ValueError(f"missing {sorted(missing)} or non-passing cases")
    collected = json.loads(Path(xml).with_suffix(".collected.json").read_bytes())
    if sorted(collected) != sorted(map(list, identities)):
        raise ValueError("collection and executed tests disagree")
    return len(identities), fingerprint(identities)


def report(xml, job, sha):
    required = required_cases(job if job in EXTERNAL else "core")
    count, suite = test_evidence(xml, required)
    minimum = os.environ.get("LOOMESH_MINIMUM") == "true"
    if minimum:
        pins = (ROOT / "ci/minimum.txt").read_text(encoding="utf8")
        for library, expected in re.findall(r"^([\w-]+)==([\d.]+)$", pins, re.M):
            if version(library) != expected:
                raise ValueError(f"unexpected minimum version: {library}")
    return {
        "job": job,
        "sha": sha,
        "result": "success",
        "tests": count,
        "suite": suite,
        "catalog": fingerprint(required),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": sys.platform,
        "minimum": minimum,
    }


def verify(results, jobs, sha):
    check_jobs(results, set(jobs), sha)
    expected = required_cases()
    if len({(r["tests"], r["suite"]) for r in results}) != 1:
        raise ValueError("test suites disagree")
    for row in results:
        job = jobs[row["job"]]
        if (
            row["catalog"] != fingerprint(expected)
            or row["tests"] < len(expected)
            or row["python"] != job["python"]
            or row["minimum"] is not job["minimum"]
            or row["platform"] != ("linux" if job["os"] == "ubuntu-latest" else "win32")
        ):
            raise ValueError(f"wrong evidence for {job['name']}")


def external_identities(group, cases):
    """Bind each required external test to its unique module without importing its dependencies."""
    names = [
        (".".join(Path(path).with_suffix("").parts), name)
        for path, name in _test_nodes()
        if path.startswith(f"tests/{group}/")
    ]
    if set(names) != set(dict(cases).values()):
        raise ValueError("external source and catalog disagree")
    return names


def verify_all(rows, jobs, sha, statuses):
    if statuses != ["success"] * 7:
        raise ValueError("required upstream job did not succeed")
    check_jobs(rows, set(jobs) | EXTERNAL, sha)
    verify([r for r in rows if r["job"] in jobs], jobs, sha)
    for row in rows:
        if row["job"] not in EXTERNAL:
            continue
        cases = required_cases(row["job"])
        names = external_identities(row["job"], cases)
        if (
            row["catalog"] != fingerprint(cases)
            or row["tests"] != len(cases)
            or row["suite"] != fingerprint(names)
            or row["platform"] != "linux"
            or row["python"] != "3.12"
            or row["minimum"] is not False
        ):
            raise ValueError("incorrect external evidence")


def _check_sdist(path, scan):
    import tarfile

    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or not re.fullmatch(
                r"loomesh-[\w.]+/(?:LICENSE|README\.md|PKG-INFO|pyproject\.toml|setup\.cfg|"
                r"src/loomesh/py\.typed|src/loomesh/(?:[a-z][a-z0-9_]*/)*(?:[a-z][a-z0-9_]*|__init__|__main__)\.py|src/loomesh\.egg-info/(?:PKG-INFO|[a-zA-Z_]+\.txt))",
                member.name,
            ):
                raise ValueError("unexpected source distribution member")
            with archive.extractfile(member) as stream:
                scan(stream.read(), member.name)


def check_public(path):
    """Only allow aggregate JSON as public CI evidence. Inspect wheel member names and text."""

    def scan(data, name=""):
        # The four-part OpenCV version resembles an address. Only match dependency lines.
        if Path(name).name in {"METADATA", "PKG-INFO", "requires.txt", "pyproject.toml"}:
            data = re.sub(
                rb'(?m)^(?:Requires-Dist: |[ \t]*")?opencv-python>=[0-9.]+(?:",)?\r?$', b"", data
            )
        if re.search(rb"(?i)(?:\b[a-z]:[\\/]|/(?:home|Users)/|(?:\d{1,3}\.){3}\d{1,3}\b)", data):
            raise ValueError("private path or address")

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if (
                    ".." in Path(name).parts
                    or name.startswith("/")
                    or not re.fullmatch(
                        r"loomesh/py\.typed|loomesh/(?:[a-z][a-z0-9_]*/)*(?:[a-z][a-z0-9_]*|__init__|__main__)\.py|loomesh-[^/]+\.dist-info/(?:METADATA|WHEEL|RECORD|entry_points.txt|top_level.txt|licenses/LICENSE|LICENSE)",
                        name,
                    )
                ):
                    raise ValueError("unexpected package member")
                scan(archive.read(name), name)
    elif path.name.endswith(".tar.gz"):
        _check_sdist(path, scan)
    elif path.suffix == ".json":
        scan(path.read_bytes())
        if set(json.loads(path.read_bytes())) != FIELDS:
            raise ValueError("unexpected public fields")
    else:
        raise ValueError("only CI summaries and validated packages may be shared")


def summarize(job, sha):
    from coverage_gate import measure

    xml = job if job in EXTERNAL else "tests"
    summary = report(f"reports/{xml}.xml", job, sha)
    record = f"{job}: {summary['tests']} tests"
    if job not in EXTERNAL:
        stats = measure(os.environ["BASE_SHA"] if job == "linux" else None)
        record += f", coverage {stats}"
    print(record)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as stream:
            print(record, file=stream)
    target = Path("reports") / f"{job}.json"
    target.write_text(json.dumps(summary), encoding="utf8")
    check_public(target)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    jobs = matrix(os.environ.get("GITHUB_EVENT_NAME") in ("schedule", "workflow_dispatch"))
    if mode == "matrix":
        print(json.dumps({"include": list(jobs.values())}, separators=(",", ":")))
    elif mode in {"report", "suite"}:
        sha, job = args
        if (job in EXTERNAL) != (mode == "suite"):
            raise SystemExit("unexpected suite")
        summarize(job, sha)
    elif mode == "gate":
        sha, *statuses = args
        files = list(Path("results").rglob("*.json"))
        for f in files:
            check_public(f)
        verify_all([json.loads(p.read_bytes()) for p in files], jobs, sha, statuses)
        print("Verified Blender and resource suites")
        print(f"Verified all {len(jobs)} environments at {sha}")
    else:
        raise SystemExit("unknown mode")
