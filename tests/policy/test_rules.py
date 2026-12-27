import subprocess
import sys
import zipfile

import pytest

from tools.architecture import check_filenames, check_layers, sources, tracked_paths
from tools.quality import check_jobs, check_public


def test_import_is_quiet(tmp_path):
    modules = sorted(sources())
    code = f"""
import importlib, sys
sys.argv = ['fake', '--unrelated-option']
for name in {modules!r}:
    importlib.import_module('loomesh.'+name)
assert not ({{'bpy','torch'}} & sys.modules.keys())
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=tmp_path, check=True, timeout=90)
    assert not list(tmp_path.iterdir())


def test_layers_are_acyclic():
    check_layers(sources())
    for example in [
        {"pipeline": "from .applications.cli import main", "applications.cli": ""},
        {"a": "from .b import x", "b": "import loomesh.a"},
        {"core.geometry": "import bpy"},
        {"core.geometry": "from tools import workload"},
        {"core.geometry": "from .scan import project", "core.scan": ""},
        {
            "applications.stages.bake": "from .export import main",
            "applications.stages.export": "",
        },
        {"core.math": "from ..workflows import run", "workflows.run": ""},
        {"core.one.a": "from .b import go", "core.one.b": "import loomesh.core.one.a"},
        {"workflows.tasks": "from loomesh.applications.cli import parser", "applications.cli": ""},
        {"core.io": "from subprocess import run"},
        {"core.inner": "from loomesh import pipeline", "pipeline": ""},
    ]:
        with pytest.raises(ValueError):
            check_layers(example)


def test_required_jobs_cannot_skip():
    ok = {"job": "linux", "sha": "abc", "result": "success", "tests": 20}
    check_jobs([ok], {"linux"}, "abc")
    for bad in [[], [ok, ok], [dict(ok, sha="wrong")], [dict(ok, tests=0)]] + [
        [dict(ok, result=status)] for status in ("skipped", "failure", "cancelled")
    ]:
        with pytest.raises(ValueError):
            check_jobs(bad, {"linux"}, "abc")


def test_public_artifacts_clean(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text('{"job":"/home/example","sha":"a","result":"success","tests":1}', encoding="utf8")
    wheel = tmp_path / "bad.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("raw/input.dng", b"sample")
    image = tmp_path / "private.png"
    image.write_bytes(b"EXIF")
    for f in [path, wheel, image]:
        with pytest.raises(ValueError):
            check_public(f)


def test_version_does_not_hide_an_address(tmp_path):
    wheel = tmp_path / "metadata.whl"
    version = b"4.10.0.84"
    for name, data in (
        ("loomesh/__init__.py", b"opencv-python>=" + version),
        (
            "loomesh-1.dist-info/METADATA",
            b"Requires-Dist: opencv-python>=" + version + b"\nHost: " + version,
        ),
    ):
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(name, data)
        with pytest.raises(ValueError, match="address"):
            check_public(wheel)


def test_private_sdist_rejected(tmp_path):
    import tarfile
    from io import BytesIO

    archive = tmp_path / "source.tar.gz"
    for name in ("loomesh-1/raw/scan.ply", "loomesh-1/README.md"):
        data = b"/home/example"
        with tarfile.open(archive, "w:gz") as stream:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            stream.addfile(entry, BytesIO(data))
        with pytest.raises(ValueError):
            check_public(archive)


def test_repository_filenames():
    check_filenames(tracked_paths())
    check_filenames(
        [
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            "tests/unit/support.py",
            "src/loomesh/core/step_size.py",
            "src/loomesh/core/__init__.py",
            "tests/unit/test_new.py",
            "docs/test-plan.md",
        ]
    )
    for path in (
        "src/loomesh/geometry.py",
        "src/loomesh/applications/stages/step7_bake.py",
        "src/loomesh/core/align_final.py",
        "src/loomesh/core/utils.py",
        "src/loomesh/core/utils/geometry.py",
        "src/loomesh/core/v2.py",
        "src/loomesh/core/geometry_v2.py",
        "src/loomesh/alignment.py",
        "src/loomesh/feature/scan.py",
        "tests/unit/new_test.py",
        "src/loomesh/core/BadName.py",
        "src/loomesh/NewPkg/helpers.py",
        "tools/Try.PY",
        "docs/tmp_file.md",
    ):
        with pytest.raises(ValueError, match="invalid repository names"):
            check_filenames([path])
