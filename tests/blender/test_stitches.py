"""Round-trip inference through a real, isolated Blender instance."""

import subprocess
from pathlib import Path

from loomesh.workflows.paths import resolve_blender
from loomesh.workflows.reconstruction import reconstruct
from tests.blender.support import check_coverage, instrument
from tools.asset_fixture import crossing_patch, stitch_chart
from tools.coverage_gate import BLENDER_STITCHES


def test_reopen_stitches(tmp_path, monkeypatch):
    run = subprocess.run

    def measured(cmd, check):
        return run(instrument(cmd, tmp_path, BLENDER_STITCHES), check=check)

    for method in ("classic", "experimental"):
        source, guide = (
            crossing_patch(tmp_path) if method == "experimental" else (stitch_chart(tmp_path), None)
        )
        out = tmp_path / method
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", measured)
            report = reconstruct(source, out, method=method, guide=guide)
        assert report["outputs"]["stitches.blend"]
        _reopen(out)
    check_coverage(tmp_path, BLENDER_STITCHES)


def _reopen(out):
    subprocess.run(
        [
            resolve_blender(),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            str(out / "stitches.blend"),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("stitch_probe.py")),
        ],
        check=True,
    )
