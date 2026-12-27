"""Measure coverage using the Python interpreter embedded in Blender."""

import json
from pathlib import Path

import coverage

from tools.coverage_gate import ROOT, checked_hits, stage_coverage


def instrument(cmd, folder, adapter, steps, probe=None):
    # Blender embeds its own Python version. Use coverage's portable Python tracer.
    library = str(Path(coverage.__file__).resolve().parents[1])
    files = [str(ROOT / name) for name in (adapter, *("src/loomesh/" + s for s in steps))]
    filename = str(folder / "export.cov")
    start = (
        f"import sys; sys.path.append({library!r}); import coverage; sys.path.pop(); "
        f"sys._loomesh_cov=coverage.Coverage(config_file=False,timid=True,branch=True,"
        f"include={files!r},data_file={filename!r},data_suffix=True); sys._loomesh_cov.start()"
    )
    stop = "import sys; sys._loomesh_cov.stop(); sys._loomesh_cov.save()"
    i, j = cmd.index("--python"), cmd.index("--")
    return [
        cmd[0],
        "--factory-startup",
        *cmd[1:i],
        "--python-expr",
        start,
        *cmd[i:j],
        *(["--python", str(probe)] if probe else []),
        "--python-expr",
        stop,
        *cmd[j:],
    ]


def check_coverage(folder, adapter, steps):
    cov = coverage.Coverage(config_file=False, branch=True, data_file=str(folder / "export.cov"))
    cov.combine(strict=True)
    report = folder / "export.json"
    cov.json_report(outfile=str(report))
    records = json.loads(report.read_bytes())["files"]
    files = {Path(path).resolve().relative_to(ROOT).as_posix(): data for path, data in records.items()}
    stage_coverage(files, steps)
    changes = {name: set(data["executed_lines"] + data["missing_lines"]) for name, data in files.items()}
    print("Blender coverage", adapter, files[adapter]["summary"], files[adapter]["missing_branches"])
    checked_hits(files, changes, {adapter})
