"""Measure all sources and enforce coverage on new shared-core code."""

import ast
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = "src/loomesh/applications/stages"
BLENDER_SCENE = "src/loomesh/applications/blender_scene.py"
BLENDER_STITCHES = "src/loomesh/applications/stitch_scene.py"
BLENDER_EXPORT = f"{STAGE_DIR}/export_blender_assets.py"
BLENDER_PREVIEW = f"{STAGE_DIR}/render_scan_preview.py"
STAGES = sorted(
    path.relative_to(ROOT).as_posix()
    for path in (ROOT / STAGE_DIR).glob("*.py")
    if path.stem not in {"__init__", "export_blender_assets", "render_scan_preview"}
)


def diff_lines(diff):
    """Parse the new side of zero-context git hunks. Ignore pure deletions."""
    changed = {}
    for line in diff.splitlines():
        if line.startswith("+++ b/src/loomesh/"):
            path = line[6:]
            changed[path] = set()
        elif line.startswith("@@ "):
            match = re.search(r"\+(\d+)(?:,(\d+))? @@", line)
            if not match:
                raise ValueError("invalid diff")
            first, count = int(match[1]), int(match[2] or 1)
            changed[path].update(range(first, first + count))
    return changed


def checked_hits(files, changes, added):
    hit, total = 0, 0
    for path, lines in changes.items():
        data = files[path]
        covered = len(lines.intersection(data["executed_lines"]))
        hit += covered
        total += covered + len(lines.intersection(data["missing_lines"]))
        summary = data["summary"]
        if path in added and summary["covered_branches"] * 100 < 85 * summary["num_branches"]:
            raise ValueError(f"new core branch coverage below 85%: {path}")
    if hit * 100 < 90 * total:
        raise ValueError(f"core change coverage below 90%: {hit}/{total}")
    return hit, total


def entry_line(name):
    """Locate the invocation under the module guard, distinct from calls by importers."""
    guard = ast.parse((ROOT / name).read_bytes()).body[-1]
    if (
        not isinstance(guard, ast.If)
        or ast.unparse(guard.test) != "__name__ == '__main__'"
        or ast.unparse(guard.body[-1]) != "main()"
    ):
        raise ValueError(f"missing module entry point: {name}")
    return guard.body[-1].lineno


def stage_coverage(files, stages=STAGES):
    for name in stages:
        data = files[name]
        summary = data["summary"]
        if (
            summary["covered_lines"] < 0.25 * summary["num_statements"]
            or not data["functions"]["main"]["executed_lines"]
            or entry_line(name) not in data["executed_lines"]
        ):
            raise ValueError(f"missing subprocess coverage: {name}")


def comparison_base(requested: str) -> str:
    """Use the first parent for scheduled or manual runs without an explicit SHA."""
    if requested and not re.fullmatch("[0-9a-f]{7,40}", requested):
        raise ValueError("invalid comparison SHA")

    def revision(ref):
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=ROOT, text=True
        ).strip()

    base = revision(requested or "HEAD^")
    if base == revision("HEAD"):
        raise ValueError("cannot measure coverage against the same commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=ROOT, check=True)
    return base


def measure(base):
    report = json.loads(Path("reports/coverage.json").read_bytes())
    if not report["meta"]["branch_coverage"]:
        raise ValueError("missing branch data")
    files = {Path(p).as_posix(): record for p, record in report["files"].items()}
    sources = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src/loomesh").rglob("*.py")}
    if sources != set(files):
        raise ValueError(f"wrong source inventory: {sources ^ set(files)}")
    stage_coverage(files)
    changes, added = {}, set()
    if base:
        base = comparison_base(base)

        def diff(*args):
            cmd = ["git", "diff", "--no-renames", *args, base, "HEAD", "--", "src/loomesh/*.py"]
            return subprocess.check_output(cmd, cwd=ROOT, text=True, encoding="utf8")

        changes = diff_lines(diff("-U0", "--diff-filter=AM"))
        added = set(diff("--name-only", "--diff-filter=A").splitlines())
    # These files are measured by Blender's embedded interpreter and gated there.
    for path in (BLENDER_EXPORT, BLENDER_PREVIEW, BLENDER_SCENE, BLENDER_STITCHES):
        changes.pop(path, None)
    hit, total = checked_hits(files, changes, added)
    summary = report["totals"]
    return {
        "lines": summary["covered_lines"],
        "statements": summary["num_statements"],
        "branches": summary["covered_branches"],
        "decisions": summary["num_branches"],
        "comparison": base if base else "not requested",
        "change_status": "measured" if total else ("no executable changes" if base else "not requested"),
        "changed_hit": hit,
        "changed_total": total,
    }


if __name__ == "__main__":
    print("base=" + comparison_base(os.environ["COMPARISON_BASE"]))
