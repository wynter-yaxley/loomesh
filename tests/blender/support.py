"""Measure coverage using the Python interpreter embedded in Blender."""

import json
from pathlib import Path

import coverage

from tools.coverage_gate import BLENDER_SCENE, BLENDER_STITCHES, ROOT, checked_hits, stage_coverage


def _modules(adapter):
    return (adapter,) if adapter == BLENDER_STITCHES else (adapter, BLENDER_SCENE)


def instrument(cmd, folder, adapter, probe=None):
    # Blender embeds its own Python version. Use coverage's portable Python tracer.
    library = str(Path(coverage.__file__).resolve().parents[1])
    files = [str(ROOT / module) for module in _modules(adapter)]
    filename = str(folder / "export.cov")
    start = (
        f"import sys; sys.path.append({library!r}); import coverage; sys.path.pop(); "
        f"sys._loomesh_cov=coverage.Coverage(config_file=False,timid=True,branch=True,"
        f"include={files!r},data_file={filename!r},data_suffix=True); sys._loomesh_cov.start()"
    )
    # A normal module import in an active Blender session must leave the scene intact.
    module = ".".join(Path(adapter).with_suffix("").parts[1:])
    stop = (
        "import sys, bpy, importlib; scene = bpy.context.scene; "
        f"importlib.import_module({module!r}); assert bpy.context.scene == scene; "
        "sys._loomesh_cov.stop(); sys._loomesh_cov.save()"
    )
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


def check_coverage(folder, adapter):
    cov = coverage.Coverage(config_file=False, branch=True, data_file=str(folder / "export.cov"))
    cov.combine(strict=True)
    report = folder / "export.json"
    cov.json_report(outfile=str(report))
    records = json.loads(report.read_bytes())["files"]
    files = {Path(path).resolve().relative_to(ROOT).as_posix(): data for path, data in records.items()}
    stage_coverage(files, [adapter])
    changes = {name: set(data["executed_lines"] + data["missing_lines"]) for name, data in files.items()}
    print("Blender coverage", adapter, files[adapter]["summary"], files[adapter]["missing_branches"])
    for module in _modules(adapter):
        checked_hits(files, {module: changes[module]}, {module})
