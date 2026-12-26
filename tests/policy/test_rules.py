import subprocess
import sys
import zipfile

import pytest

from tools.quality import ROOT, check_jobs, check_layers, check_public

SOURCE = ROOT / "src" / "loomesh"


def test_import_is_quiet(tmp_path):
    modules = [p.stem for p in SOURCE.glob("*.py")]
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
    check_layers({p.stem: p.read_text(encoding="utf-8-sig") for p in SOURCE.glob("*.py")})
    for sources in [
        {"geometry": "from . import cli", "cli": ""},
        {"a": "from .b import x", "b": "import loomesh.a"},
        {"warp": "import bpy"},
    ]:
        with pytest.raises(ValueError):
            check_layers(sources)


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
