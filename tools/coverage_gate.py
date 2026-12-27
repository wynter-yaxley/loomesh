"""Measure all sources and enforce coverage on new shared-core code."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER_EXPORT = "src/loomesh/applications/blender.py"
BLENDER_PREVIEW = "src/loomesh/applications/render_scan.py"
BLENDER_STEPS = (
    "step4_render_3d.py",
    "step5_pack_and_verify_glb.py",
    "step6_pack_and_verify_flat_glb.py",
)
STAGES = (
    "step1_decode_dng.py",
    "step2_ply_features.py",
    "step3_align_and_map.py",
    "step3_finalize_and_map.py",
    "step5_build_glb_assets.py",
    "step6_flatten_cloth.py",
    "step_display.py",
    "step_portable.py",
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


def stage_coverage(files, stages=STAGES):
    for name in stages:
        data = files["src/loomesh/" + name]
        summary = data["summary"]
        if (
            summary["covered_lines"] < 0.25 * summary["num_statements"]
            or not data["functions"]["main"]["executed_lines"]
        ):
            raise ValueError(f"missing subprocess coverage: {name}")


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

        def diff(*args):
            cmd = ["git", "diff", "--no-renames", *args, base, "HEAD", "--", "src/loomesh/*.py"]
            return subprocess.check_output(cmd, cwd=ROOT, text=True, encoding="utf8")

        changes = diff_lines(diff("-U0", "--diff-filter=AM"))
        added = set(diff("--name-only", "--diff-filter=A").splitlines())
    # These files are measured by Blender's embedded interpreter and gated there.
    for path in (BLENDER_EXPORT, BLENDER_PREVIEW, *("src/loomesh/" + name for name in BLENDER_STEPS)):
        changes.pop(path, None)
    hit, total = checked_hits(files, changes, added)
    summary = report["totals"]
    return {
        "lines": summary["covered_lines"],
        "statements": summary["num_statements"],
        "branches": summary["covered_branches"],
        "decisions": summary["num_branches"],
        "changed_hit": hit,
        "changed_total": total,
    }
