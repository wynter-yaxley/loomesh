"""CI policy, independent of the package being tested."""

import ast
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = {"M0", "M1", "M2"}
JOBS = {"linux-min", "linux-311", "windows", "linux"}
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


def report(xml, job, sha):
    cases = ET.parse(xml).findall(".//testcase")
    catalog = json.loads((ROOT / "docs/test-catalog.json").read_text(encoding="utf8"))
    required = {
        c["test"]
        for c in catalog["cases"]
        if c["milestone"] in ACTIVE or c["id"] in {"DEBT-01", "DEBT-02", "SEC-01"}
    }
    actual = {c.attrib["name"].split("[")[0] for c in cases}
    if required - actual or any(
        c.find(k) is not None for c in cases for k in ("skipped", "error", "failure")
    ):
        raise ValueError(f"missing {sorted(required - actual)} or non-passing cases")
    return {"job": job, "sha": sha, "result": "success", "tests": len(cases)}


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
    elif path.suffix == ".json":
        scan(path.read_bytes())
        if set(json.loads(path.read_bytes())) != {"job", "sha", "result", "tests"}:
            raise ValueError("unexpected public fields")
    else:
        raise ValueError("only CI summaries and validated wheels may be shared")


if __name__ == "__main__":
    mode, sha, *args = sys.argv[1:]
    if mode == "report":
        (job,) = args
        summary = report("reports/tests.xml", job, sha)
        target = Path("reports") / f"{job}.json"
        target.write_text(json.dumps(summary), encoding="utf8")
        check_public(target)
    elif mode == "gate":
        if args != ["success"] * 4:
            raise SystemExit("required upstream job did not succeed")
        check_jobs([json.loads(p.read_bytes()) for p in Path("results").glob("*.json")], JOBS, sha)
    else:
        raise SystemExit("unknown mode")
