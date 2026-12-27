"""Opt-in GLB to straight, editable Blender stitches. Independent of the scan cache."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from loomesh.core.files import digest
from loomesh.core.stitches.chart import read_chart
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.model import PITCH
from loomesh.core.stitches.orientation import orientation
from loomesh.core.stitches.regions import regions
from loomesh.core.stitches.tracing import trace
from loomesh.workflows.paths import resolve_blender


def _palette(bgr: np.ndarray, swatches: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    # Deterministic median cut when no artist palette is supplied.
    luma = bgr @ np.array([0.114, 0.587, 0.299])
    colors = np.clip(luma[:, None] + (bgr - luma[:, None]) * 1.14, 0, 255)
    if swatches is None:
        image = Image.fromarray(np.rint(colors[:, ::-1]).astype("u1")[:, None, :])
        reduced = image.quantize(colors=64).convert("RGB")
        swatches = np.unique(np.asarray(reduced)[:, 0], axis=0) / 255
    rgb = np.asarray(swatches, dtype="f4")
    palette = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2Lab)[0]
    lab = cv2.cvtColor(colors.astype("f4")[None] / 255, cv2.COLOR_BGR2Lab)[0]
    _, ids = cv2.batchDistance(lab, palette, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    return ids.ravel(), rgb


def _analyze(source: Path, folder: Path, guide: Path | None) -> dict:
    chart = read_chart(source)
    hints = regions(chart, guide)
    field = orientation(chart, hints)
    stitches = trace(field)
    contacts, order = resolve(stitches, chart, hints)
    ids, colors = _palette(stitches.bgr, hints.palette)
    np.savez_compressed(folder / "contacts.npz", **contacts)
    np.savez_compressed(
        folder / "regions.npz",
        source_sha256=chart.sha256,
        labels=hints.labels,
        families=hints.families,
        origin_px=chart.origin,
        valid=chart.valid,
    )
    np.savez(
        folder / "stitches.npz",
        xyz_mm=stitches.xyz.astype("f4"),
        offsets=stitches.offsets,
        radius_mm=stitches.widths.astype("f4"),
        groups=stitches.labels,
        ids=ids,
        colors=colors,
    )
    return {
        "method": "straight-stitches-v1",
        "experimental": True,
        "source_sha256": chart.sha256,
        "guide_sha256": digest(guide) if guide else None,
        "pitch_mm": PITCH,
        "uv_fit_max_mm": chart.fit_mm,
        "stitches": len(stitches.lengths),
        "points": len(stitches.xyz),
        "layers": len(np.unique(stitches.labels)),
        "contacts": order,
    }


def _export(source: Path, folder: Path, blender: Path | None) -> None:
    adapter = Path(__file__).resolve().parents[1] / "applications" / "stitch_scene.py"
    cmd = [
        str(blender or resolve_blender()),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(adapter),
        "--",
        str(source),
        str(folder),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode or not (folder / "stitches.blend").stat().st_size:
        raise RuntimeError(f"Stitch export failed (Blender exit {result.returncode})")


def reconstruct(
    source: Path,
    output: Path,
    *,
    guide: Path | None = None,
    analysis_only: bool = False,
    blender: Path | None = None,
) -> dict:
    """Create a new directory of inferred geometry, evidence and optionally a .blend."""
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        report = _analyze(source, folder, guide)
        if not analysis_only:
            _export(source, folder, blender)
        report["outputs"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        folder.rename(output)
    return report
