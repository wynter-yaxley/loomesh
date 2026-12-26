"""CI policy, independent of the package being tested."""

import ast
import hashlib
import json
import os
import re
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = {"M0", "M1", "M2", "M2.5", "M3", "M5", "M5.5-A"}
EXTERNAL = {"bench", "blender"}
MINIMUM_CASES = {"core": 53, "bench": 3, "blender": 2, "private": 2}
FIELDS = {"job", "sha", "result", "tests", "suite", "catalog", "python", "platform", "minimum"}
LEVEL = {
    "contracts": 0,
    "paths": 0,
    "geometry": 1,
    "warp": 1,
    "io_ply": 1,
    "manifest": 2,
    "options": 2,
    "pipeline": 4,
    "run_pipeline": 5,
    "cli": 6,
    "__init__": 7,
}


def check_layers(sources):
    graph = {name: set() for name in sources}
    for name, code in sources.items():
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom):
                imports = (
                    [node.module]
                    if node.module not in (None, "loomesh")
                    else [a.name for a in node.names]
                )
            elif isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            else:
                continue
            for module in imports:
                dep = module.removeprefix("loomesh.").split(".")[0]
                if dep in graph:
                    graph[name].add(dep)
                if LEVEL.get(name, 3) <= 1 and dep in {"bpy", "torch", "subprocess", "argparse"}:
                    raise ValueError(f"{name} imports {dep}")
    done = set()

    def visit(name, stack):
        if name in stack:
            raise ValueError(f"cycle involving {name}")
        if name in done:
            return
        for dep in graph[name]:
            if LEVEL.get(dep, 3) > LEVEL.get(name, 3):
                raise ValueError(f"{name} imports higher-level {dep}")
            visit(dep, stack | {name})
        done.add(name)

    for name in graph:
        visit(name, set())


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


def required_cases(group="core"):
    cases = json.loads((ROOT / "docs/test-catalog.json").read_bytes())["cases"]
    groups = {name: [] for name in MINIMUM_CASES}
    for case in cases:
        if case["milestone"] in ACTIVE:
            group_name = "core"
        elif case["milestone"] == "M5.5-B":
            group_name = "bench" if case["suite"] == "bench" else "core"
        elif case["milestone"] == "M4":
            group_name = "core" if case["suite"] == "package" else case["suite"]
        else:
            continue
        groups[group_name].append((case["id"], case["test"]))
    pairs = [entry for entries in groups.values() for entry in entries]
    if (
        len(dict(pairs)) != len(pairs)
        or len(set(dict(pairs).values())) != len(pairs)
        or any(len(groups[k]) < n for k, n in MINIMUM_CASES.items())
    ):
        raise ValueError("missing or duplicate active catalog entry")
    # WEB-01 needs an independent browser render in addition to the core binary checks.
    groups["blender"].append(("WEB-01", "test_browser_materials"))
    return groups[group]


def test_evidence(xml, required):
    cases = ET.parse(xml).findall(".//testcase")
    identities = [(c.attrib["classname"], c.attrib["name"]) for c in cases]
    if not identities or len(identities) != len(set(identities)):
        raise ValueError("empty or duplicated test evidence")
    actual = {name.split("[")[0] for _, name in identities}
    missing = {name for _, name in required} - actual
    if missing or any(c.find(k) is not None for c in cases for k in ("skipped", "error", "failure")):
        raise ValueError(f"missing {sorted(missing)} or non-passing cases")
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
        (f"tests.{group}.{path.stem}", node.name)
        for path in (ROOT / "tests" / group).glob("test_*.py")
        for node in ast.parse(path.read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    if sorted(name for _, name in names) != sorted(name for _, name in cases):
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
                r"src/loomesh/\w+\.py|src/loomesh\.egg-info/(?:PKG-INFO|[a-zA-Z_]+\.txt))",
                member.name,
            ):
                raise ValueError("unexpected source distribution member")
            with archive.extractfile(member) as stream:
                scan(stream.read())


def check_public(path):
    """Only allow aggregate JSON as public CI evidence. Inspect wheel member names and text."""

    def scan(data):
        if re.search(rb"(?i)(?:\b[a-z]:[\\/]|/(?:home|Users)/|(?:\d{1,3}\.){3}\d{1,3}\b)", data):
            raise ValueError("private path or address")

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if (
                    ".." in Path(name).parts
                    or name.startswith("/")
                    or not re.fullmatch(
                        r"loomesh/[\w/]+\.py|loomesh-[^/]+\.dist-info/(?:METADATA|WHEEL|RECORD|entry_points.txt|top_level.txt|licenses/LICENSE|LICENSE)",
                        name,
                    )
                ):
                    raise ValueError("unexpected package member")
                scan(archive.read(name))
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
        stats = measure(os.environ.get("BASE_SHA") if job == "linux" else None)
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
