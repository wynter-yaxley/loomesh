"""Execute a plan in isolation and publish after verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from loomesh.core.files import digest
from loomesh.core.io_ply import check_distinct, exclusive
from loomesh.workflows.fusion import Plan, Stage
from loomesh.workflows.manifest import (
    SCHEMA,
    checked_outputs,
    key_for,
    publish,
    publish_hit,
    read_current,
    reusable,
)
from loomesh.workflows.paths import PACKAGE_DIR, ArtifactPaths
from loomesh.workflows.sources import source_digests


def _python(executable):
    # An alternate environment must resolve its own installed wheel and dependencies.
    return [executable] if executable == sys.executable else [executable, "-I"]


def command(task: Plan, stage: Stage, work: ArtifactPaths) -> list[str]:
    op = stage.operation
    cmd = (
        [
            task.blender,
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(PACKAGE_DIR / op.script),
            "--",
        ]
        if op.blender
        else [*_python(task.python), "-m", f"loomesh.applications.stages.{op.module}"]
    )
    cmd.extend(["--artifact-dir", str(work.root)])
    if op.source == "dng":
        cmd.extend(["--dng", str(work.raw_dng)])
    if op.ply:
        cmd.extend(["--ply", str(getattr(work, op.ply))])
    return [*cmd, *stage.flags]


def preview(task: Plan) -> None:
    print("=== PATH CHECK (DRY RUN) ===")
    for name in (
        "root",
        "raw_dng",
        "raw_ply",
        "colored_ply",
        "flattened_colored_ply",
        "glb",
        "flattened_glb",
        "web_glb",
        "web_flat_glb",
    ):
        path = getattr(task.paths, name)
        print(f"{name}: {path} (exists={path.exists()})")
    print(f"blender: {task.blender} (available={bool(shutil.which(task.blender))})")
    for stage in task.stages:
        label = "REQUIRE CACHE:" if stage.name in task.skip else "CMD:"
        print(label, stage.operation.module, subprocess.list2cmdline(command(task, stage, task.paths)))


def execute(stage: Stage, cmd: list[str], work: ArtifactPaths) -> None:
    print(f"[{stage.name}] {stage.operation.module}: {subprocess.list2cmdline(cmd)}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode:
        raise RuntimeError(f"stage {stage.name} failed with exit code {result.returncode}")


def _validate_report(stage, folder):
    if not stage.operation.export:
        return
    if not stage.operation.blender:
        glb, report = stage.outputs
        data = json.loads((folder / report).read_bytes())
        if (
            data.get("glb_bytes") != (folder / glb).stat().st_size
            or data.get("sha256") != digest(folder / glb)
            or not data.get("faces")
        ):
            raise RuntimeError(f"{stage.name}: incomplete Python GLB verification")
        return
    glb, blend, report, _ = stage.outputs
    data = json.loads((folder / report).read_bytes())
    if (
        data.get("glb_bytes") != (folder / glb).stat().st_size
        or data.get("blend_bytes") != (folder / blend).stat().st_size
        or not data.get("verify_info", {}).get("faces")
    ):
        raise RuntimeError(f"{stage.name}: incomplete Blender verification")


def _package_files(package):
    return {p.relative_to(package): digest(p) for p in package.rglob("*.py")}


def _backend(blender, task):
    from importlib.metadata import version

    if blender:
        exe = shutil.which(task.blender)
        if not exe:
            raise FileNotFoundError(f"Blender executable not found: {task.blender}")
        stat = Path(exe).stat()
        return {"blender": key_for([exe, stat.st_size, stat.st_mtime_ns])}

    libraries = ("numpy", "scipy", "opencv-python", "rawpy", "matplotlib", "pillow")
    if task.python == sys.executable:
        runtime = sys.version
        packages = {lib: version(lib) for lib in libraries}
    else:
        probe = (
            "import sys,json\nfrom importlib.metadata import version\n"
            "from loomesh.workflows.paths import PACKAGE_DIR\n"
            "print(json.dumps([sys.version, str(PACKAGE_DIR), {k:version(k) for k in sys.argv[1:]}]))"
        )
        runtime, package, packages = json.loads(
            subprocess.check_output([*_python(task.python), "-c", probe, *libraries])
        )
        if Path(package) != PACKAGE_DIR and _package_files(Path(package)) != _package_files(PACKAGE_DIR):
            raise ValueError("selected Python has different LooMesh sources")
    return {"python": key_for([task.python, runtime]), **packages}


def run_plan(task: Plan) -> dict[str, Any]:
    """Validate the selected inputs, then run under the artifact writer lock."""
    ap = task.paths
    raw = task.inputs
    state = ap.root / ".loomesh"
    for p in raw.values():
        if not p.is_file():
            raise FileNotFoundError(p)
        check_distinct(p, state / "current.json")
        for stage in task.stages:
            for output in stage.outputs:
                target = ap.root / output
                if not target.resolve().is_relative_to(ap.root):
                    raise ValueError(f"outside artifact: {output}")
                check_distinct(p, target)
    state.mkdir(parents=True, exist_ok=True)
    with exclusive(state / "writer.lock"):
        return _run_locked(task, raw, state)


def _run_locked(task, raw, state):
    ap = task.paths
    old_manifest = read_current(ap.root)
    previous = old_manifest.get("stages", {})
    old_id = old_manifest.get("run_id", "")
    snapshot = state / "runs" / old_id if len(old_id) == 32 and old_id.isalnum() else None
    identity = {k: digest(v) for k, v in raw.items()}
    run_id = uuid4().hex
    work = task.workspace(state / "runs" / run_id)
    records = {}
    manifest = {
        "schema": SCHEMA,
        "run_id": run_id,
        "inputs": identity,
        "config": asdict(task.config),
        "stages": records,
    }
    backends = {
        external: _backend(external, task) for external in {s.operation.blender for s in task.stages}
    }
    dependencies = source_digests(PACKAGE_DIR)
    pending = []
    try:
        for stage in task.stages:
            start = time.perf_counter()
            name = stage.name
            op = stage.operation
            params = {
                "stage": name,
                "revision": op.revision,
                "script": digest(PACKAGE_DIR / op.script),
                "helpers": dependencies(op.script, stage.flags),
                "backend": backends[op.blender],
                "flags": list(stage.flags),
                "outputs": stage.outputs,
                "upstream": {n: [records[n]["key"], records[n]["outputs"]] for n in stage.needs},
            }
            if op.source:
                params["source"] = identity[op.source]
            key = key_for(params)
            old = previous.get(name, {})
            hit = _can_reuse(task, stage, snapshot, old, key)
            if hit:
                pending.append(stage)
                outputs = old["outputs"]
                print(f"[{name}] verified cache")
            else:
                if name in task.skip:
                    raise ValueError(f"stage {name}: stale or missing cache, rerun without --skip")
                _prepare_workspace(pending, snapshot, work)
                execute(stage, command(task, stage, work), work)
                outputs = checked_outputs(work.root, stage.outputs)
                _validate_report(stage, work.root)
            records[name] = {
                "key": key,
                "cached": hit,
                "outputs": outputs,
                "parameters": params,
                "elapsed_sec": round(time.perf_counter() - start, 4),
            }
        if (
            snapshot is not None
            and len(pending) == len(task.stages)
            and publish_hit(ap.root, snapshot, manifest)
        ):
            return manifest
        _prepare_workspace(pending, snapshot, work)
        publish(ap.root, work.root, manifest)
    except BaseException:
        # Only this invocation's unpublished workspace belongs to the failed attempt.
        if not (work.root / "manifest.json").exists():
            shutil.rmtree(work.root, ignore_errors=True)
        raise
    return manifest


def _can_reuse(task, stage, snapshot, old, key):
    return (
        snapshot is not None
        and (not task.force or stage.name in task.skip)
        and reusable(task.paths.root, old, key, stage.outputs)
        and reusable(snapshot, old, key, stage.outputs)
    )


def _prepare_workspace(pending, snapshot, work):
    work.ensure_dirs()
    for stage in pending:
        _reuse_outputs(stage, snapshot, work)
    pending.clear()


def _reuse_outputs(stage, snapshot, work):
    for path in stage.outputs:
        source = snapshot / path
        # A snapshot has independent bytes from the editable compatibility paths.
        try:
            os.link(source, work.root / path)
        except OSError:
            shutil.copyfile(source, work.root / path)
