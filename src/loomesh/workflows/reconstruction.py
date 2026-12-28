"""Infer straight, editable Blender stitches from read-only observations."""

import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import KDTree

from loomesh.core.files import digest
from loomesh.core.stitches.boundaries import boundary_owner, split_regions
from loomesh.core.stitches.bundles import visible_bundles
from loomesh.core.stitches.crossings import measure_delivery, resolve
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
            axis_supported=field.axis_supported,
            center_px=profiles.xy,
            width_mm=profiles.width_mm,
            spacing_mm=profiles.spacing_mm,
            contrast=profiles.contrast,
        )
        evidence["profile_samples"] = len(profiles.xy)
    stitches = trace(field, profiles)
    if profiles is not None:
        # Freeze the only coordinates affecting the intersection set before fitting Z.
        stitches.xyz[:, :2] = stitches.xyz[:, :2].astype("f4")
        stitches.widths = stitches.widths.astype("f4").astype(float)
    contacts, order = resolve(stitches, chart, hints, field.owner)
    ids, colors = _palette(stitches.bgr, hints.palette)
    support = None
    if profiles is not None:
        if method == "experimental":
            bundles = visible_bundles(chart, field, profiles)
            order = refine_layers(stitches, chart, contacts)
            evidence["study"] = study_outputs(
                folder, options or StudyOptions(), stitches, ids, contacts, bundles
            )
        support = _match_profiles(stitches, chart, profiles, field, contacts, evidence)
    _save(folder, chart, hints, stitches, ids, colors, support)
    if profiles is not None:
        with np.load(folder / "stitches.npz") as data:
            stitches.xyz = data["xyz_mm"].astype(float)
            stitches.widths = data["radius_mm"].astype(float)
        measure_delivery(stitches, contacts, order)
    np.savez_compressed(folder / "contacts.npz", **contacts)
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


def _match_profiles(stitches, chart, profiles, field, contacts, evidence):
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
    contacts["end_in_region"] = field.labels[y, x] == stitches.labels[:, None]
    return _support_class(stitches, xy, field, profiles, index, contacts, evidence)


def _support_class(stitches, xy, field, profiles, index, contacts, evidence):
    # Compare the unoriented axis in image coordinates, before reporting proximity
    # as support. An entire generated stroke is never a measured penetration pair.
    offsets = stitches.offsets
    v = xy[offsets[1:] - 1] - xy[offsets[:-1]]
    angle = 2 * np.arctan2(v[:, 1], v[:, 0])
    axes = np.repeat(np.column_stack((np.cos(angle), np.sin(angle))), stitches.lengths, axis=0)
    labels = np.repeat(stitches.labels, stitches.lengths)
    x, y = np.rint(xy).astype(int).T

    def supported(x, y, axis, group):
        return (
            field.axis_supported[y, x]
            & (field.labels[y, x] == group)
            & ((field.line[y, x] * axis).sum(1) >= np.cos(np.deg2rad(30)))
        )

    directed = supported(x, y, axes, labels)
    j = np.flatnonzero(index >= 0)
    u, v = np.rint(profiles.xy[index[j]]).astype(int).T
    matched = np.zeros(len(x), bool)
    matched[j] = directed[j] & supported(u, v, axes[j], labels[j])

    def fraction(mask):
        return (np.add.reduceat(mask.astype(int), offsets[:-1]) / stitches.lengths).astype("f4")

    contacts["profile_fraction"] = fraction(matched)
    contacts["axis_fraction"] = fraction(directed)
    level = (contacts["axis_fraction"] >= 0.5).astype("u1") + (contacts["profile_fraction"] >= 0.5)
    evidence["support"] = dict(
        zip(("generated", "direction", "profile"), np.bincount(level, minlength=3).tolist(), strict=True)
    )
    return level


def _save(folder, chart, hints, stitches, ids, colors, support):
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
        **({} if support is None else {"support": support}),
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


def _publish(folder, output):
    # Windows can briefly deny directory rename while another handle is open.
    try:
        folder.rename(output)
    except PermissionError as exc:
        if getattr(exc, "winerror", None) not in (5, 32) or output.exists():
            raise
        time.sleep(0.2)
        folder.rename(output)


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
        _publish(folder, output)
    return report
