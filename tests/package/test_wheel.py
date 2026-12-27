import hashlib
import json
import os
import subprocess
import sys
import venv
import zipfile
from email.parser import BytesParser
from importlib.metadata import version

import numpy as np
import pytest

from tools.quality import ROOT, check_public
from tools.synthetic import make_pair


@pytest.fixture(scope="module")
def installs(tmp_path_factory):
    return [build(tmp_path_factory.mktemp(name), name) for name in ("wheel", "sdist")]


def build(tmp_path, kind):
    options = ["--wheel"] if kind == "wheel" else []

    subprocess.run(
        [sys.executable, "-m", "build", *options, "--no-isolation", "-o", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    if kind == "sdist":
        (distribution,) = tmp_path.glob("*.tar.gz")
        check_public(distribution)
    return verify_install(tmp_path)


def test_installed_wheel_cli(installs):
    assert installs[0][0].is_file()


def test_sdist_wheel_install(installs):
    assert installs[1][0].is_file()


def _check_minimum(requirements):
    pins = (ROOT / "ci/minimum.txt").read_text(encoding="utf8").splitlines()
    expected = {line.replace("==", ">=") for line in pins if line and not line.startswith("#")}
    direct = {item.replace(" ", "") for item in requirements if "extra==" not in item.replace(" ", "")}
    if direct != expected:
        raise ValueError(f"minimum dependencies disagree with built wheel: {direct ^ expected}")


def test_minimum_drift():
    with pytest.raises(ValueError, match="minimum"):
        _check_minimum(["numpy>=0"])


def verify_install(tmp_path):
    (wheel,) = tmp_path.glob("*.whl")
    check_public(wheel)
    # A stale build tree can put deleted modules back into a wheel.
    with zipfile.ZipFile(wheel) as archive:
        assert "loomesh/py.typed" in archive.namelist()
        modules = {n for n in archive.namelist() if n.endswith(".py")}
        metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        declared = BytesParser().parsebytes(archive.read(metadata)).get_all("Requires-Dist")
        _check_minimum(declared)
    assert modules == {
        p.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src/loomesh").rglob("*.py")
    }
    env = tmp_path / "测试 wheel env"
    venv.EnvBuilder(with_pip=False).create(env)
    scripts = env / ("Scripts" if os.name == "nt" else "bin")
    py = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("loomesh.exe" if os.name == "nt" else "loomesh")
    pip = [sys.executable, "-m", "pip", "--python", str(py)]
    options = ["--no-compile"]
    if os.environ.get("LOOMESH_MINIMUM") == "true":
        options.extend(["-c", str(ROOT / "ci/minimum.txt")])
    subprocess.run([*pip, "install", *options, str(wheel)], cwd=tmp_path, check=True)
    subprocess.run([*pip, "check"], cwd=tmp_path, check=True)
    program = f"""
from pathlib import Path
import sys
import loomesh
assert Path(loomesh.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert loomesh.__version__ == '{version("loomesh")}'
"""
    program += "import numpy, scipy, cv2, PIL, matplotlib, rawpy, loomesh.core.registration.mapping"
    subprocess.run([py, "-I", "-c", program], cwd=tmp_path, check=True)
    subprocess.run([py, "-I", "-m", "loomesh", "--check-paths"], cwd=tmp_path, check=True)
    for flags in [["--help"], ["--dry-run", "--assets", "--render", "--flatten"]]:
        subprocess.run([cli, *flags], cwd=tmp_path, check=True)
    assert not (tmp_path / "artifact").exists()

    return cli, wheel


def test_sdist_to_wheel(installs):
    outputs = []
    for cli, wheel in installs:
        # The first CLI drives both Python installations. Verify each produces the same scan.
        interpreter = cli.with_name("python.exe" if os.name == "nt" else "python")
        args = ["--python", str(interpreter)] if cli != installs[0][0] else []
        folder = wheel.parent / "synthetic run"
        make_pair(folder)
        # A module left in the artifact directory must never shadow the installed stage.
        (folder / "loomesh.py").write_text("raise RuntimeError('shadowed wheel')")
        subprocess.run(
            [installs[0][0], *args, "--artifact-dir", folder, "--flatten-ply"],
            cwd=folder,
            check=True,
            timeout=300,
        )
        report = json.loads((folder / ".loomesh/current.json").read_bytes())
        assert set(report["stages"]) == {"1", "2", "3a", "3b", "6a"}
        assert all(not stage["cached"] for stage in report["stages"].values())
        data = (
            (folder / "processed/surface_flattened_colored.ply")
            .read_bytes()
            .split(b"end_header\n", 1)[1]
        )
        points = np.frombuffer(
            data, dtype=[("xyz", "<f4", 3), ("n", "<f4", 3), ("rgb", "u1", 3)], count=48000
        )
        center = points[52 * 240 + 48]
        assert 0.4 < center["xyz"][2] < 0.6
        np.testing.assert_allclose(center["rgb"], [31, 140, 190], atol=1)
        outputs.append(points.copy())
        print("tested wheel SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
    np.testing.assert_array_equal(outputs[0]["rgb"], outputs[1]["rgb"])
    np.testing.assert_allclose(outputs[0]["xyz"], outputs[1]["xyz"], rtol=0, atol=1e-5)

    # Reuse the verified research stages in the sdist install with a missing Blender executable.
    cli, wheel = installs[1]
    folder = wheel.parent / "synthetic run"
    previous = (folder / "processed/surface_flattened_colored.ply").read_bytes()
    subprocess.run(
        [
            cli,
            "--artifact-dir",
            folder,
            "--assets",
            "--flatten",
            "--glb-backend",
            "python",
            "--denoise-cloth",
            "--deshadow",
            "--blender",
            "absent-blender",
        ],
        cwd=folder,
        check=True,
        timeout=300,
    )
    for asset in ("surface_web.glb", "surface_flattened_web.glb"):
        assert (folder / "preview" / asset).read_bytes()[:4] == b"glTF"
    assert (folder / "processed/surface_flattened_colored.ply").read_bytes() == previous
