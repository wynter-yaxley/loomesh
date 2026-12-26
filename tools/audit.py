"""Evaluate pip-audit JSON without suppressing findings in the scanner."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ADVISORY = "CVE-2026-137940"
EXPIRES = date(2027, 1, 15)


def check_usage(roots):
    # Fail closed on references, including use through literal dynamic imports.
    for root in roots:
        files = list(root.rglob("*.py"))
        if not files:
            raise ValueError("missing sources for advisory review")
        for path in files:
            if re.search(rb"ImageMath|_imagingmath", path.read_bytes(), re.I):
                raise ValueError(f"ImageMath usage requires review: {path.name}")


def classify(data, code, pins, today, roots):
    packages = data["dependencies"]
    found = {(p["name"].lower(), p["version"]) for p in packages}
    if not pins or found != pins or len(packages) != len(pins):
        raise ValueError("dependency audit did not cover the resolved environment")
    issues = [(p, v) for p in packages for v in p["vulns"]]
    if code == 0 and not issues:
        return None
    if code != 1 or len(issues) != 1:
        raise ValueError("audit failed or found additional vulnerabilities")
    package, issue = issues[0]
    if (
        package["name"].lower() != "pillow"
        or package["version"] != "13.0.0"
        or ADVISORY not in {issue["id"], *issue.get("aliases", [])}
        or issue["fix_versions"]
        or today >= EXPIRES
    ):
        raise ValueError("unassessed, fixable or expired dependency finding")
    check_usage(roots)
    return f"{ADVISORY} Pillow 13.0.0 remains installed. No ImageMath references detected in LooMesh or matplotlib. Review by {EXPIRES}."


def main(requirements):
    pins = {tuple(row.lower().split("==")) for row in requirements.read_text().splitlines() if row}
    path = requirements.with_suffix(".json")
    cmd = [
        sys.executable,
        "-m",
        "pip_audit",
        "--strict",
        "--no-deps",
        "--disable-pip",
        "-r",
        str(requirements),
        "-f",
        "json",
        "-o",
        str(path),
    ]
    result = subprocess.run(cmd, check=False)
    data = json.loads(path.read_bytes())
    for package in data["dependencies"]:
        for issue in package["vulns"]:
            print(package["name"], package["version"], issue["id"], issue["fix_versions"])
    mpl = importlib.util.find_spec("matplotlib")
    if not mpl or not mpl.origin:
        raise ValueError("matplotlib is missing")
    roots = [Path("src/loomesh"), Path(mpl.origin).parent]
    warning = classify(data, result.returncode, pins, datetime.now(timezone.utc).date(), roots)
    if warning:
        print(f"::warning::{warning}")
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as stream:
                print(warning, file=stream)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
