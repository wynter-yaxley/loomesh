"""Block incomplete CodeQL runs and high-severity findings on the current tree."""

import json
import sys
from pathlib import Path


def check_run(run):
    driver = run["tool"]["driver"]
    if driver.get("name") != "CodeQL" or not isinstance(run.get("results"), list):
        raise ValueError("missing CodeQL analysis")
    if any(not call.get("executionSuccessful") for call in run.get("invocations", [])):
        raise ValueError("failed CodeQL invocation")
    components = [driver, *run["tool"].get("extensions", [])]
    rules = {r["id"]: r for component in components for r in component.get("rules", [])}
    if not rules:
        raise ValueError("no CodeQL rules")
    for result in run["results"]:
        rule = rules[result["ruleId"]]
        score = float(rule.get("properties", {}).get("security-severity", 0))
        level = result.get("level", rule.get("defaultConfiguration", {}).get("level"))
        if level == "error" or score >= 7:
            raise ValueError(f"blocking CodeQL alert: {rule['id']}")


def check_sarif(directory):
    files = list(directory.rglob("*.sarif"))
    if not files:
        raise ValueError("missing SARIF")
    for path in files:
        runs = json.loads(path.read_bytes())["runs"]
        if not runs:
            raise ValueError("empty SARIF")
        for run in runs:
            check_run(run)


if __name__ == "__main__":
    check_sarif(Path(sys.argv[1]))
