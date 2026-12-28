"""Infer straight, editable Blender stitches from read-only observations."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import KDTree

from loomesh.core.files import digest
from loomesh.core.stitches.boundaries import boundary_owner, split_regions
from loomesh.core.stitches.bundles import visible_bundles
from loomesh.core.stitches.crossings import resolve
from loomesh.core.stitches.layers import refine_layers
from loomesh.core.stitches.model import PITCH
from loomesh.core.stitches.orientation import orientation
from loomesh.core.stitches.regions import regions
from loomesh.core.stitches.ridges import ridges
from loomesh.core.stitches.tracing import trace
from loomesh.workflows.paths import resolve_blender
from loomesh.workflows.stitch_inputs import observations
from loomesh.workflows.stitch_study import StudyOptions, study_outputs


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


def _analyze(
    source: Path,
    folder: Path,
    guide: Path | None,
    method: str,
    scale: float | None,
    options: StudyOptions | None,
) -> dict:
    chart = observations(source, "evidence" if method == "experimental" else method, scale)
    hints = regions(chart, guide)
    field = orientation(chart, hints)
    profiles = None
    evidence = {}
    if method != "classic":
        if guide is None:
            hints = split_regions(chart, hints, field.line)
            field = orientation(chart, hints)
        field.owner = boundary_owner(chart, hints.labels)
        profiles = ridges(chart, field)
        np.savez_compressed(
            folder / "evidence.npz",
            owner=field.owner,
            axis2=field.line,
            center_px=profiles.xy,
            width_mm=profiles.width_mm,
            spacing_mm=profiles.spacing_mm,
            contrast=profiles.contrast,
        )
        evidence["profile_samples"] = len(profiles.xy)
    stitches = trace(field, profiles)
    contacts, order = resolve(stitches, chart, hints, field.owner)
    ids, colors = _palette(stitches.bgr, hints.palette)
    if profiles is not None:
        if method == "experimental":
            bundles = visible_bundles(chart, field, profiles)
            order = refine_layers(stitches, chart, contacts)
            evidence["study"] = study_outputs(
                folder, options or StudyOptions(), stitches, ids, contacts, bundles
            )
        _match_profiles(stitches, chart, profiles, hints, contacts, evidence)
    _save(folder, chart, hints, stitches, ids, colors, contacts)
    revisions = {
        "classic": "straight-stitches-v1",
        "evidence": "evidence-stitches-v3",
        "experimental": "experimental-stitches-v2",
    }
    return {
        "method": revisions[method],
        "input": "aligned" if source.is_dir() else source.suffix.lower()[1:],
        "color_pitch_mm": chart.color_pitch_mm,
        "height_pitch_mm": chart.height_pitch_mm,
        "registered_photo_pitch_mm": chart.photo_pitch_mm,
        "experimental": True,
        "source_sha256": chart.sha256,
        "guide_sha256": digest(guide) if guide else None,
        "pitch_mm": PITCH,
        "uv_fit_max_mm": chart.fit_mm,
        "stitches": len(stitches.lengths),
        "points": len(stitches.xyz),
        "layers": len(np.unique(stitches.labels)),
        "contacts": order,
        **evidence,
    }


def _match_profiles(stitches, chart, profiles, hints, contacts, evidence):
    xy = stitches.xyz[:, :2] / [PITCH, -PITCH] + chart.origin
    _, match = KDTree(profiles.xy).query(xy, distance_upper_bound=1)
    index = np.asarray(match)
    index[index == len(profiles.xy)] = -1
    supported = np.logical_or.reduceat(index >= 0, stitches.offsets[:-1])
    evidence["near_profile"] = int(supported.sum())
    evidence["conflicts"] = int(contacts["conflict"].sum())
    contacts["profile_index"] = index
    contacts["near_profile"] = supported
    ends = np.column_stack((stitches.offsets[:-1], stitches.offsets[1:] - 1))
    x, y = np.rint(xy[ends]).astype(int).transpose(2, 0, 1)
    contacts["end_in_region"] = hints.labels[y, x] == stitches.labels[:, None]


def _save(folder, chart, hints, stitches, ids, colors, contacts):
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
    method: str = "classic",
    mm_per_pixel: float | None = None,
    analysis_only: bool = False,
    blender: Path | None = None,
    study: StudyOptions | None = None,
) -> dict:
    """Create a new directory of inferred geometry, evidence and optionally a .blend."""
    if study is not None and method != "experimental":
        raise ValueError("Study options require --method experimental")
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        report = _analyze(source, folder, guide, method, mm_per_pixel, study)
        if not analysis_only:
            _export(source, folder, blender)
        report["outputs"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        folder.rename(output)
    return report
