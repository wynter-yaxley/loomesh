import os
import subprocess
import sys
import venv
from importlib.metadata import version

from tools.quality import ROOT, check_public


def test_installed_wheel_cli(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "-o", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    verify_install(tmp_path)


def test_sdist_wheel_install(tmp_path):
    # build's default flow creates an sdist then builds the wheel FROM that archive.
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "-o", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    (distribution,) = tmp_path.glob("*.tar.gz")
    assert distribution.stat().st_size > 0
    verify_install(tmp_path)


def verify_install(tmp_path):
    (wheel,) = tmp_path.glob("*.whl")
    check_public(wheel)
    env = tmp_path / "测试 wheel env"
    venv.EnvBuilder(with_pip=False).create(env)
    scripts = env / ("Scripts" if os.name == "nt" else "bin")
    py = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("loomesh.exe" if os.name == "nt" else "loomesh")
    pip = [sys.executable, "-m", "pip", "--python", str(py)]
    full = os.environ.get("LOOMESH_WHEEL_DEPS") == "1"
    options = [] if full else ["--no-deps"]
    if full and os.environ.get("LOOMESH_MINIMUM") == "true":
        options.extend(["-c", str(ROOT / "ci/minimum.txt")])
    subprocess.run([*pip, "install", *options, str(wheel)], cwd=tmp_path, check=True)
    if full:
        subprocess.run([*pip, "check"], cwd=tmp_path, check=True)
    program = f"""
from pathlib import Path
import sys
import loomesh
assert Path(loomesh.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert loomesh.__version__ == '{version("loomesh")}'
"""
    if full:
        program += "import numpy, scipy, cv2, PIL, matplotlib, rawpy, loomesh.warp"
    subprocess.run([py, "-I", "-c", program], cwd=tmp_path, check=True)
    for flags in [["--help"], ["--dry-run", "--assets", "--render", "--flatten"]]:
        subprocess.run([cli, *flags], cwd=tmp_path, check=True)
    assert not (tmp_path / "artifact").exists()
