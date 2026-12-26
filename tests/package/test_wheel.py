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
    (wheel,) = tmp_path.glob("*.whl")
    check_public(wheel)
    env = tmp_path / "wheel env"
    venv.EnvBuilder(with_pip=False).create(env)
    scripts = env / ("Scripts" if os.name == "nt" else "bin")
    py = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("loomesh.exe" if os.name == "nt" else "loomesh")
    subprocess.run(
        [sys.executable, "-m", "pip", "--python", str(py), "install", "--no-deps", str(wheel)],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [py, "-I", "-c", f"import loomesh; assert loomesh.__version__ == '{version('loomesh')}'"],
        cwd=tmp_path,
        check=True,
    )
    for flags in [["--help"], ["--dry-run", "--assets", "--render", "--flatten"]]:
        subprocess.run([cli, *flags], cwd=tmp_path, check=True)
    assert not (tmp_path / "artifact").exists()
