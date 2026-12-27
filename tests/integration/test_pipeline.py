"""Process-boundary fault injection. The separate stage tests run production NumPy/SciPy."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from loomesh import ArtifactPaths, PipelineConfig, plan, run
from loomesh.applications.cli import from_args, parser
from loomesh.workflows import runner
from tools.quality import ROOT


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "作品 with spaces"
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / "a.ply").write_bytes(b"default")
    ply = tmp_path / "external scan.ply"
    ply.write_bytes(b"scanA")
    dng = raw / "source.dng"
    dng.write_bytes(b"photo")
    return {"artifact_dir": root, "ply": ply, "dng": dng}


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def execute(stage, cmd, work):
        calls.append(stage.name)
        for name in stage.outputs:
            output = work.root / name
            if output.suffix == ".json":
                output.write_text(
                    json.dumps({"glb_bytes": 5, "blend_bytes": 5, "verify_info": {"faces": 2}})
                )
            else:
                output.write_bytes(b"asset")

    monkeypatch.setattr(runner, "execute", execute)
    return calls


def test_ambiguous_raw_inputs_require_explicit_pair(inputs):
    root = inputs["artifact_dir"]
    (root / "raw/extra.ply").touch()
    (root / "raw/extra.dng").touch()
    with pytest.raises(ValueError, match="--ply"):
        plan(root)
    with pytest.raises(ValueError, match="--dng"):
        plan(root, ply=inputs["ply"])
    assert plan(**inputs).inputs == {"ply": inputs["ply"], "dng": inputs["dng"]}


def test_override_propagates(inputs, fake):
    task = plan(**inputs, targets=["assets", "render", "flatten"], blender=sys.executable)
    for stage in task.stages:
        args = runner.command(task, stage, task.paths)
        if stage.name not in ("1", "3a"):
            path = Path(args[args.index("--ply") + 1])
            assert path == (task.paths.colored_ply if stage.name == "4" else inputs["ply"])
        if stage.operation.blender:
            assert args.index("--python-exit-code") < args.index("--python")
    run(task)
    assert task.paths.flattened_glb.name == "external scan_flattened.glb"
    assert task.paths.flattened_glb.read_bytes() == b"asset"
    assert not ArtifactPaths(inputs["artifact_dir"]).glb.exists()


def test_flatten_dependency_closure(inputs, fake):
    task = plan(**inputs, targets=["flatten"], blender=sys.executable)
    run(task)
    assert fake == ["1", "2", "3a", "3b", "5a", "6a", "6b"]
    assert task.paths.albedo_png.exists() and task.paths.roughness_png.exists()
    assert not task.paths.glb.exists()
    assert "--textures-only" in task.stages[4].flags
    full = plan(**inputs, targets=["assets", "flatten"], blender=sys.executable)
    assert [s.name for s in full.stages].count("5a") == 1


def test_skip_rejects_stale_cache(inputs, fake):
    task = plan(**inputs)
    with pytest.raises(ValueError, match="stage 1"):
        run(plan(**inputs, skip=["1"]))
    run(task)
    fake.clear()
    run(plan(**inputs, skip=["1", "2", "3a", "3b"]))
    assert not fake
    inputs["ply"].write_bytes(b"scanB")
    with pytest.raises(ValueError, match="stage 2"):
        run(plan(**inputs, skip=["2"]))
    run(task)
    assert fake == ["2", "3a", "3b"]
    fake.clear()
    task.paths.alignment_result.write_bytes(b"stale")
    with pytest.raises(ValueError, match="stage 3b"):
        run(plan(**inputs, skip=["3b"]))
    inputs["dng"].write_bytes(b"other")
    run(task)
    assert fake == ["1", "3a", "3b"]
    fake.clear()
    run(plan(**inputs, targets=["flattened_ply"]))
    run(plan(**inputs, targets=["flattened_ply"], config=PipelineConfig(lam2=4)))
    assert fake == ["6a", "6a"]


def test_api_cli_step_parity(inputs, capsys):
    flags = [
        "--artifact-dir",
        str(inputs["artifact_dir"]),
        "--ply",
        str(inputs["ply"]),
        "--dng",
        str(inputs["dng"]),
        "--flatten-ply",
        "--lam2",
        "4",
        "--dry-run",
    ]
    cli = from_args(parser().parse_args(flags))
    api = plan(**inputs, targets=["flattened_ply"], config=PipelineConfig(lam2=4.0))
    assert api.stages == cli.stages
    run(api, dry_run=True)
    commands = capsys.readouterr().out
    assert "--ply-only" in commands and "--lam2 4.0" in commands
    assert not api.paths.cache.exists() and not (api.paths.root / ".loomesh").exists()
    proc = subprocess.run(
        [sys.executable, "-m", "loomesh", *flags],
        capture_output=True,
        check=True,
    )
    assert b"--ply-only" in proc.stdout


def test_lam2_validation():
    for value in [1, 4, 8]:
        assert PipelineConfig(value).candidates == (value,)
    assert PipelineConfig(4, (1, 4, 8)).candidates == (4, 1, 8)
    for value in [-1, 0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="lam2"):
            PipelineConfig(value)
        with pytest.raises(ValueError, match="lam2"):
            PipelineConfig(1, (value,))


def test_blender_failure_propagates(inputs, monkeypatch, fake):
    task = plan(**inputs, targets=["assets"], blender=sys.executable)
    run(task)
    current = task.paths.root / ".loomesh/current.json"
    before = current.read_bytes()
    mocked = runner.execute
    real = execute_real

    def broken(stage, cmd, work):
        if not stage.operation.blender:
            mocked(stage, cmd, work)
        else:
            real(stage, cmd, work)

    monkeypatch.setattr(runner, "execute", broken)
    real_run = subprocess.run
    for code in [1, 0]:
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, code=code, **kwargs: SimpleNamespace(returncode=code)
            if "--background" in cmd
            else real_run(cmd, **kwargs),
        )
        with pytest.raises(RuntimeError, match="exit code" if code else "missing"):
            run(plan(**inputs, targets=["assets"], blender=sys.executable, force=True))
        assert current.read_bytes() == before
        assert task.paths.glb.read_bytes() == b"asset"


execute_real = runner.execute


def test_clean_and_resumed_runs_agree(inputs, fake, monkeypatch):
    task = plan(**inputs)
    first = run(task)
    snapshot = task.paths.root / ".loomesh/runs" / first["run_id"]
    original_manifest = (snapshot / "manifest.json").read_bytes()
    second = run(task)
    assert first["run_id"] == second["run_id"]
    assert (snapshot / "manifest.json").read_bytes() == original_manifest
    (snapshot / "manifest.json").unlink()
    assert run(task)["run_id"] != first["run_id"]
    assert all(s["cached"] for s in second["stages"].values())
    force = plan(**inputs, force=True)
    with monkeypatch.context() as patch:
        original = runner.execute

        def interrupt(stage, cmd, work):
            if stage.name == "3b":
                raise RuntimeError("interrupt")
            original(stage, cmd, work)

        patch.setattr(runner, "execute", interrupt)
        with pytest.raises(RuntimeError, match="interrupt"):
            run(force)
    for report in (run(task), run(force)):
        assert {n: r["outputs"] for n, r in report["stages"].items()} == {
            n: r["outputs"] for n, r in first["stages"].items()
        }
    proc = subprocess.run(
        [sys.executable, "-O", "-m", "loomesh", "--lam2", "nan", "--dry-run"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
    )
    assert proc.returncode == 2 and b"lam2" in proc.stderr


def test_config_contract_parity(inputs, fake):
    from dataclasses import asdict

    defaults = asdict(PipelineConfig())
    parsed = vars(parser().parse_args([]))
    assert {k: parsed[k] for k in defaults} == defaults
    for doc in ["README.md", "README.zh-CN.md"]:
        text = (ROOT / doc).read_text(encoding="utf8")
        for key, val in defaults.items():
            assert f"| `--{key.replace('_', '-')}` | `{val}` |" in text
    assert run(plan(**inputs))["config"] == defaults
    with pytest.raises(TypeError):
        PipelineConfig(unknown_setting=True)


def test_algorithm_and_grid_invalidation(inputs, fake, monkeypatch):
    from loomesh.workflows.fusion import OPERATIONS

    task = plan(**inputs)
    run(task)
    fake.clear()
    op = OPERATIONS["3a"]
    monkeypatch.setitem(OPERATIONS, "3a", op._replace(revision=op.revision + 1))
    run(plan(**inputs))
    assert fake == ["3a", "3b"]
    fake.clear()
    run(plan(**inputs, config=PipelineConfig(grid_spacing_mm=0.2)))
    assert fake == ["2", "3a", "3b"]


def test_publish_failure_restores_compatibility_paths(inputs, fake, monkeypatch):
    task = plan(**inputs)
    run(task)
    ap = task.paths
    current = ap.root / ".loomesh/current.json"
    before = current.read_bytes()
    ap.colored_ply.write_bytes(b"previous result")
    original = os.replace

    def fail_pointer(source, target):
        if Path(target) == current:
            assert ap.colored_ply.read_bytes() == b"asset"
            assert ap.flattened_colored_ply.exists()
            raise OSError("pointer write failed")
        original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pointer)
        with pytest.raises(OSError, match="pointer write failed"):
            run(plan(**inputs, targets=["flattened_ply"], force=True))
    assert current.read_bytes() == before
    assert ap.colored_ply.read_bytes() == b"previous result"
    assert not ap.flattened_colored_ply.exists()
    assert not list((current.parent / "runs").glob("*/current.part"))
    fake.clear()
    run(task)
    assert fake == ["3b"]


def test_manifest_cannot_replace_source(inputs, fake):
    task = plan(**inputs)
    run(task)
    current = task.paths.root / ".loomesh/current.json"
    saved = current.read_bytes()
    with pytest.raises(ValueError, match="aliases input"):
        run(plan(**{**inputs, "dng": current}))
    assert current.read_bytes() == saved


def test_export_options_and_failure(inputs, fake):
    for kw in (
        {"denoise_cloth": 1},
        {"deshadow": "yes"},
        {"glb_backend": "other"},
        {"web_max_texture": -2},
        {"web_max_texture": True},
        {"web_max_texture": 64},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**kw)
    with pytest.raises(ValueError, match="require"):
        plan(**inputs, config=PipelineConfig(deshadow=True))
    task = plan(
        **inputs, targets=["assets", "flatten"], config=PipelineConfig(deshadow=True, denoise_cloth=True)
    )
    assert [s.name for s in task.stages][-3:] == ["display", "5b", "6b"]
    for stage in task.stages[-2:]:
        assert stage.operation.blender and "display" in stage.needs
        assert {"--denoise-cloth", "--deshadow"} <= set(stage.flags)
    flags = ["--assets", "--glb-backend", "python", "--deshadow", "--web-max-texture", "512"]
    portable = from_args(parser().parse_args(flags))
    expected = plan(
        targets=["assets"],
        config=PipelineConfig(deshadow=True, glb_backend="python", web_max_texture=512),
    )
    assert portable.stages == expected.stages
    assert not any(s.operation.blender for s in portable.stages)
    assert portable.stages[-2].outputs == (
        "processed/textures/albedo_display.png",
        "cache/illumination_gain.npy",
    )
    flat = plan(
        **inputs, targets=["flatten"], config=PipelineConfig(denoise_cloth=True, glb_backend="python")
    )
    assert flat.stages[-2].outputs == ("processed/textures/normal_flat_display.png",)
    with pytest.raises(RuntimeError, match="incomplete Python GLB"):
        run(flat)
    assert not (flat.paths.root / ".loomesh/current.json").exists()


def test_source_invalidation(inputs, fake, monkeypatch, tmp_path):
    package = tmp_path / "loomesh"
    shutil.copytree(runner.PACKAGE_DIR, package, ignore=shutil.ignore_patterns("__pycache__"))
    # The executor is simulated with this source tree, including its installation probe.
    monkeypatch.setattr(
        subprocess, "check_output", lambda cmd: json.dumps([sys.version, str(package), {}])
    )
    monkeypatch.setattr(runner, "PACKAGE_DIR", package)
    # Exercise both package-relative and absolute imports without editing product code.
    scan = package / "core/scan.py"
    helper = package / "core/fixture.py"
    helper.write_text("LIMIT = 1")
    with scan.open("a", encoding="utf8") as source:
        source.write("\nfrom .fixture import LIMIT\n")
    task = plan(**inputs)
    result = run(task)
    assert "applications/__init__.py" in result["stages"]["1"]["parameters"]["helpers"]
    fake.clear()
    with (package / "core/registration/diagnostics.py").open("a") as diagnostic:
        diagnostic.write("\n# not used during coarse alignment\n")
    (package / "unused.py").write_text("VALUE = 1")
    with (package / "workflows/runner.py").open("a") as driver:
        driver.write("\n# driver only\n")
    run(task)
    assert not fake
    helper.write_text("LIMIT = 2")
    run(task)
    assert fake == ["2", "3a", "3b"]
    scientific = plan(**inputs, targets=["flattened_ply"])
    result = run(scientific)
    helpers = result["stages"]["6a"]["parameters"]["helpers"]
    assert "workflows/aligned_scan.py" in helpers
    assert not any(k.startswith("core/assets/") for k in helpers)
    fake.clear()
    with (package / "workflows/flat_assets.py").open("a") as assets:
        assets.write("\n# display only\n")
    run(scientific)
    assert not fake
    full = run(plan(**inputs, targets=["flatten"], blender=sys.executable))
    assert "workflows/flat_assets.py" in full["stages"]["6a"]["parameters"]["helpers"]


def test_cli_verified_summary(inputs, fake, capsys, monkeypatch):
    from loomesh.applications.cli import main
    from loomesh.workflows.paths import resolve_blender

    monkeypatch.setenv("LOOMESH_ARTIFACT_DIR", str(inputs["artifact_dir"]))
    monkeypatch.delenv("BLENDER_BIN", raising=False)
    assert resolve_blender()
    main(["--check-paths"])
    listing = capsys.readouterr().out
    assert "stem: a" in listing and "ply_maps:" in listing and not fake
    main(["--flatten-ply"])
    main(["--flatten-ply", "--skip", "3a", "3b"])
    assert fake == ["1", "2", "3a", "3b", "6a"]
    assert capsys.readouterr().out.count("(cached)") == 5
    with pytest.raises(SystemExit) as exc:
        main(["--ply", "absent.ply"])
    assert exc.value.code == 2


def test_plan_constraints(inputs):
    with pytest.raises(ValueError, match="unknown targets"):
        plan(**inputs, targets=["unknown"])
    with pytest.raises(ValueError, match="skip"):
        plan(**inputs, skip=["unknown"])
    for options in [{"engine": "test"}, {"samples": 0}, {"decimate_ratio": 2}]:
        with pytest.raises(ValueError):
            PipelineConfig(**options)
    for target, flag in [("assets", "--regular"), ("flatten", "--flat")]:
        task = plan(**inputs, targets=[target], config=PipelineConfig(denoise_cloth=True))
        display = next(s for s in task.stages if s.name == "display")
        assert flag in display.flags and len(display.outputs) == 1


def test_selected_interpreter_identity(inputs, fake, monkeypatch):
    with pytest.raises(FileNotFoundError):
        run(plan(**inputs, python="absent-python-executable"))
    relative = Path("venv") / "python"
    assert plan(**inputs, python=relative).python == str(relative.absolute())
    calls = []

    def probe(command, **kwargs):
        calls.append(command[:2])
        package = runner.PACKAGE_DIR if command[0] == "alternate" else inputs["artifact_dir"]
        return json.dumps(["other-version", str(package), {"pillow": "other"}])

    monkeypatch.setattr(subprocess, "check_output", probe)
    result = run(plan(**inputs, python="alternate"))
    assert calls == [["alternate", "-I"]]
    with pytest.raises(ValueError, match="different LooMesh"):
        run(plan(**inputs))
    with pytest.raises(ValueError, match="different LooMesh"):
        run(plan(**inputs, python="wrong"))
    assert result["stages"]["1"]["parameters"]["backend"]["pillow"] == "other"
