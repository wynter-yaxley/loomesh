"""Same-machine benchmark history. Each decision can be replayed from its raw observations."""

import hashlib
import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from .workload import validate_pair

LIMITS = {"wall_s": 0.5, "peak_tree_bytes": 128 * 2**20}
STATES = ("cold", "cached")


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measurements(trials: list[dict]) -> dict:
    return {state: {key: median(t[state][key] for t in trials) for key in LIMITS} for state in STATES}


def _alerts(current, reference):
    alerts = []
    for state in STATES:
        for key, margin in LIMITS.items():
            baseline = reference[state][key]
            change = current[state][key] - baseline
            if change > max(margin, 0.15 * baseline):
                alerts.append(f"{state}.{key}")
    return alerts


def compare(history: list[dict], trials: list[dict]) -> dict:
    accepted = [row for row in history if row["decision"]["status"] != "alert"][-5:]
    stats = measurements(trials)
    baseline = measurements([row["decision"]["metrics"] for row in accepted]) if accepted else None
    alerts = _alerts(stats, baseline) if len(accepted) >= 3 else []
    status = "building" if len(accepted) < 3 else "ok"
    if alerts:
        status = "retest" if len(trials) == 1 else "alert"
    return {
        "status": status,
        "alerts": alerts,
        "metrics": stats,
        "basis": [row["index"] for row in accepted],
        "reference": baseline,
    }


def _check_trial(context, trial):
    validate_pair(trial)
    for key in ("inputs", "points", "grid_pixels"):
        if trial[key] != context[key]:
            raise ValueError(f"workload mismatch: {key}")
    if trial.get("webgl", {}).get("browser") != context["browser"]:
        raise ValueError("browser mismatch")


def _verify(row, history, context):
    if row["index"] != len(history) + 1 or row["environment"] != context:
        raise ValueError("duplicate, missing or mixed history")
    if not re.fullmatch("[a-f0-9]{40}", row["sha"]):
        raise ValueError("invalid commit")
    trials = row["trials"]
    for trial in trials:
        _check_trial(context, trial)
    if not trials:
        raise ValueError("missing trials")
    need = compare(history, trials[:1])["status"] == "retest"
    if len(trials) != (3 if need else 1) or compare(history, trials) != row["decision"]:
        raise ValueError("inconsistent retest evidence")


def read_history(folder: Path, context: dict) -> list[dict]:
    history = []
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_bytes())
        if path.name != _filename(row):
            raise ValueError("benchmark digest mismatch")
        _verify(row, history, context)
        history.append(row)
    return history


def _filename(row):
    return f"{row['index']:08d}-{fingerprint(row)}.json"


def record(folder: Path, context: dict, sha: str, measure: Callable[[], dict]) -> dict:
    """The caller holds the writer lock. Failed runs never replace completed records."""
    history = read_history(folder, context)
    trials = [measure()]
    _check_trial(context, trials[0])
    if compare(history, trials)["status"] == "retest":
        trials.extend([measure(), measure()])
    row = {
        "index": len(history) + 1,
        "created": datetime.now(timezone.utc).isoformat(),
        "environment": context,
        "sha": sha,
        "trials": trials,
        "decision": compare(history, trials),
    }
    _verify(row, history, context)
    target = folder / _filename(row)
    temporary = target.with_suffix(".part")
    with temporary.open("x", encoding="utf8") as stream:
        json.dump(row, stream, indent=2, allow_nan=False)
    temporary.rename(target)
    return row
