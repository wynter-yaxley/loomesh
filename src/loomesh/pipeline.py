"""One plan for the Python API, CLI, cache and external processes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from .contracts import PipelineConfig
from .manifest import SCHEMA, checked_outputs, digest, key_for, publish, read_current, reusable
from .paths import PACKAGE_DIR, ArtifactPaths, resolve_blender

HELPERS = {
    "5b": ("asset_checks", "paths", "options", "contracts"),
    "6b": ("asset_checks", "paths", "options", "contracts"),
    "display": ("display", "paths", "options", "contracts"),
    "5c": ("portable", "io_ply", "paths", "options", "contracts", "manifest"),
    "6c": ("portable", "io_ply", "paths", "options", "contracts", "manifest"),
    "1": ("radiometry",),
    "2": ("geometry", "io_ply"),
    "3a": ("registration", "warp"),
    "3b": ("warp", "io_ply", "registration"),
    "5a": ("geometry", "warp", "io_ply", "surface"),
    "6a": ("geometry", "warp", "io_ply", "surface"),
}
REVISIONS = {"5b": 3, "6b": 3, "1": 2, "3a": 4, "3b": 3, "5a": 3, "6a": 3}


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    needs: tuple[str, ...]
    outputs: tuple[str, ...]
    flags: tuple[str, ...] = ()
    blender: bool = False
    revision: int = 1


@dataclass(frozen=True)
class Plan:
    paths: ArtifactPaths
    config: PipelineConfig
    stages: tuple[Stage, ...]
    skip: frozenset[str]
    python: str
    blender: str
    force: bool


def _stage(name, script, needs, names, flags, external):
    return Stage(
        name, script + ".py", tuple(needs.split()), names, tuple(flags), external, REVISIONS.get(name, 1)
    )


def plan(
    artifact_dir: str | Path | None = None,
    *,
    ply: str | Path | None = None,
    dng: str | Path | None = None,
    targets: Collection[str] = ("colored_ply",),
    config: PipelineConfig | None = None,
    skip: Collection[str] = (),
    python: str | Path = sys.executable,
    blender: str | Path | None = None,
    force: bool = False,
) -> Plan:
    """Select only requested dependencies. This function never creates directories."""
    ap = ArtifactPaths(artifact_dir, ply, dng)
    cfg = config or PipelineConfig()
    wanted = set(targets)
    unknown = wanted - {"colored_ply", "render", "assets", "flatten", "flattened_ply"}
    if unknown:
        raise ValueError(f"unknown targets: {sorted(unknown)}")
    stages = []

    def add(name, script, needs, outputs, flags=(), external=False):
        names = tuple(getattr(ap, k).relative_to(ap.root).as_posix() for k in outputs.split())
        stages.append(_stage(name, script, needs, names, flags, external))

    add("1", "step1_decode_dng", "", "dng_srgb dng_linear dng_feat dng_meta dng_feat_vis")
    add(
        "2",
        "step2_ply_features",
        "",
        "ply_frame ply_maps ply_feat_vis",
        ["--grid-spacing-mm", str(cfg.grid_spacing_mm), "--pre-sigma-mm", str(cfg.pre_sigma_mm)],
    )
    add("3a", "step3_align_and_map", "1 2", "coarse_alignment", ["--coarse-only"])
    add(
        "3b",
        "step3_finalize_and_map",
        "1 2 3a",
        "alignment_result colored_ply align_check closeup_check",
        [
            "--from-coarse",
            "--rbf-smoothing",
            str(cfg.rbf_smoothing),
            "--rbf-max-mm",
            str(cfg.rbf_max_mm),
        ],
    )
    if "render" in wanted:
        add(
            "4",
            "step4_render_3d",
            "2 3b",
            "render_3d_check",
            [
                "--engine",
                cfg.engine,
                "--samples",
                str(cfg.samples),
                "--decimate-ratio",
                str(cfg.decimate_ratio),
            ],
            True,
        )
    _asset_stages(add, cfg, wanted)
    if set(skip) - {"1", "2", "3a", "3b"}:
        raise ValueError("invalid stage to skip")
    return Plan(
        ap, cfg, tuple(stages), frozenset(skip), str(python), str(blender or resolve_blender()), force
    )


def _asset_stages(add, cfg, wanted):
    if wanted & {"assets", "flatten"}:
        full = "assets" in wanted
        add(
            "5a",
            "step5_build_glb_assets",
            "1 2 3b",
            "albedo_png roughness_png texture_validity"
            + (" mesh_data normal_png assets_meta glb_normal_preview" if full else ""),
            [] if full else ["--textures-only"],
        )
    if wanted & {"flatten", "flattened_ply"}:
        flags = ["--lam2", str(cfg.lam2)]
        if cfg.lam2_sweep:
            flags.extend(["--lam2-sweep", *map(str, cfg.lam2_sweep)])
        fields = "flattened_colored_ply flatten_surface"
        if "flatten" in wanted:
            fields += " mesh_data_flat normal_flat_png assets_meta_flat flatten_check"
        else:
            flags.append("--ply-only")
        add("6a", "step6_flatten_cloth", "1 2 3b", fields, flags)

    _export_stages(add, cfg, wanted)


def _export_stages(add, cfg, wanted):
    if not wanted & {"assets", "flatten"}:
        if cfg.denoise_cloth or cfg.deshadow or cfg.glb_backend != "blender":
            raise ValueError("display options require --assets or --flatten")
        return
    flags = []
    if cfg.denoise_cloth:
        flags.append("--denoise-cloth")
    if cfg.deshadow:
        flags.append("--deshadow")
    if flags:
        _display_stage(add, cfg, wanted, flags)
    if "assets" in wanted:
        _pack(add, cfg, False, flags)
    if "flatten" in wanted:
        _pack(add, cfg, True, flags)


def _display_stage(add, cfg, wanted, flags):
    deps = "2 5a"
    outputs = []
    options = flags.copy()
    if cfg.deshadow:
        outputs.extend(["display_albedo_png", "illumination_gain"])
    if cfg.denoise_cloth:
        if "assets" in wanted:
            options.append("--regular")
            outputs.append("display_normal_png")
        if "flatten" in wanted:
            options.append("--flat")
            outputs.append("display_normal_flat_png")
            deps += " 6a"
    add("display", "step_display", deps, " ".join(outputs), options)


def _pack(add, cfg, flat, flags):
    needs = ("5a 6a" if flat else "5a") + (" display" if flags else "")
    if cfg.glb_backend == "python":
        opts = [*flags, "--web-max-texture", str(cfg.web_max_texture)]
        if flat:
            opts.append("--flat")
        outputs = "web_flat_glb web_flat_report" if flat else "web_glb web_report"
        add("6c" if flat else "5c", "step_portable", needs, outputs, opts)
    elif flat:
        add(
            "6b",
            "step6_pack_and_verify_flat_glb",
            needs,
            "flattened_glb flattened_blend flattened_glb_verify_report flattened_glb_render_check",
            flags,
            external=True,
        )
    else:
        add(
            "5b",
            "step5_pack_and_verify_glb",
            needs,
            "glb blend glb_verify_report glb_render_check",
            flags,
            external=True,
        )


def command(task: Plan, stage: Stage, work: ArtifactPaths) -> list[str]:
    script = str(PACKAGE_DIR / stage.script)
    cmd = (
        [task.blender, "--background", "--python-exit-code", "1", "--python", script, "--"]
        if stage.blender
        else [task.python, script]
    )
    cmd.extend(["--artifact-dir", str(work.root)])
    if stage.name == "1":
        cmd.extend(["--dng", str(work.raw_dng)])
    elif stage.name == "4":
        cmd.extend(["--ply", str(work.colored_ply)])
    elif stage.name != "3a":
        cmd.extend(["--ply", str(work.raw_ply)])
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
        print(label, subprocess.list2cmdline(command(task, stage, task.paths)))


def execute(stage: Stage, cmd: list[str], work: ArtifactPaths) -> None:
    print(f"[{stage.name}] {subprocess.list2cmdline(cmd)}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode:
        raise RuntimeError(f"stage {stage.name} failed with exit code {result.returncode}")


def _validate_report(stage, folder):
    if stage.name in {"5c", "6c"}:
        glb, report = stage.outputs
        data = json.loads((folder / report).read_bytes())
        if (
            data.get("glb_bytes") != (folder / glb).stat().st_size
            or data.get("sha256") != digest(folder / glb)
            or not data.get("faces")
        ):
            raise RuntimeError(f"{stage.name}: incomplete Python GLB verification")
        return
    if stage.name not in {"5b", "6b"}:
        return
    glb, blend, report, _ = stage.outputs
    data = json.loads((folder / report).read_bytes())
    if (
        data.get("glb_bytes") != (folder / glb).stat().st_size
        or data.get("blend_bytes") != (folder / blend).stat().st_size
        or not data.get("verify_info", {}).get("faces")
    ):
        raise RuntimeError(f"{stage.name}: incomplete Blender verification")


def _backend(stage, task):
    from importlib.metadata import PackageNotFoundError, version

    if stage.blender:
        exe = shutil.which(task.blender)
        if not exe:
            raise FileNotFoundError(f"Blender executable not found: {task.blender}")
        stat = Path(exe).stat()
        return {"blender": key_for([exe, stat.st_size, stat.st_mtime_ns])}

    def installed(library: str) -> str:
        try:
            return version(library)
        except PackageNotFoundError:
            return "unknown"

    packages = {
        lib: installed(lib) for lib in ("numpy", "scipy", "opencv-python", "rawpy", "matplotlib")
    }
    return {"python": key_for([task.python, sys.version]), **packages}


def run(task: Plan, *, dry_run: bool = False) -> dict[str, Any] | None:
    """Execute a planned run. A failed attempt never publishes a successful snapshot."""
    if dry_run:
        return preview(task)
    from .io_ply import check_distinct, exclusive

    ap = task.paths
    raw = {"ply": ap.raw_ply, "dng": ap.raw_dng}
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
    work = ArtifactPaths(state / "runs" / run_id, ap.raw_ply, ap.raw_dng)
    records = {}
    manifest = {
        "schema": SCHEMA,
        "run_id": run_id,
        "inputs": identity,
        "config": asdict(task.config),
        "stages": records,
    }
    backends = {
        external: _backend(next(s for s in task.stages if s.blender == external), task)
        for external in {s.blender for s in task.stages}
    }
    work.ensure_dirs()
    try:
        for stage in task.stages:
            start = time.perf_counter()
            name = stage.name
            params = {
                "stage": name,
                "revision": stage.revision,
                "script": digest(PACKAGE_DIR / stage.script),
                "helpers": {p: digest(PACKAGE_DIR / (p + ".py")) for p in HELPERS.get(name, ())},
                "backend": backends[stage.blender],
                "flags": list(stage.flags),
                "outputs": stage.outputs,
                "upstream": {n: [records[n]["key"], records[n]["outputs"]] for n in stage.needs},
            }
            if name == "1":
                params["source"] = identity["dng"]
            if name == "2":
                params["source"] = identity["ply"]
            key = key_for(params)
            old = previous.get(name, {})
            hit = (not task.force or name in task.skip) and reusable(ap.root, old, key, stage.outputs)
            if hit:
                hit = snapshot is not None and reusable(snapshot, old, key, stage.outputs)
            if hit:
                for path in stage.outputs:
                    source = snapshot / path
                    # A snapshot has independent bytes from the editable compatibility paths.
                    try:
                        os.link(source, work.root / path)
                    except OSError:
                        shutil.copyfile(source, work.root / path)
                outputs = old["outputs"]
                print(f"[{name}] verified cache")
            else:
                if name in task.skip:
                    raise ValueError(
                        f"stage {name}: stale or missing cache, rerun without --skip-step{name}"
                    )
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
        publish(ap.root, work.root, manifest)
    except BaseException:
        # Only this invocation's unpublished workspace belongs to the failed attempt.
        if not (work.root / "manifest.json").exists():
            shutil.rmtree(work.root, ignore_errors=True)
        raise
    return manifest
