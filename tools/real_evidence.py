"""Read only an explicit, controlled capture inventory. Never use CI artifacts as real evidence."""

import hashlib
import json
import re
import zipfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import root

from loomesh import ArtifactPaths, PipelineConfig, plan
from loomesh.core.files import digest
from loomesh.core.io_ply import vertex_layout
from loomesh.workflows.fusion import OPERATIONS
from loomesh.workflows.manifest import key_for, read_current, snapshot_matches
from loomesh.workflows.sources import dependency_index


def _load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check_inventory(captures: list[dict]) -> None:
    """Keep capture identities and development/transfer groups independent."""
    seen = set()
    owners = {}
    groups = {"development": set(), "holdout": set()}
    devices = {"development": set(), "holdout": set()}
    for capture in captures:
        key = capture["inputs"]["ply"], capture["inputs"]["dng"]
        if key in seen or not all(key):
            raise ValueError("duplicate or empty scan and photo pair")
        for identity in key:
            if owners.setdefault(identity, capture["work"]) != capture["work"]:
                raise ValueError("input reused across works")
        seen.add(key)
        groups[capture["split"]].add(capture["work"])
        devices[capture["split"]].add(capture["device"])
    if len(groups["development"]) < 2 or not groups["holdout"]:
        raise ValueError("need two development works and an independent holdout")
    if groups["development"] & groups["holdout"] or devices["development"] & devices["holdout"]:
        raise ValueError("work or device leaks into holdout")


def _check_support(xy, measured):
    if (xy < 0).any() or (xy > np.array(measured.shape[::-1]) - 1).any():
        raise ValueError("landmark outside scan")
    x, y = np.floor(xy).astype(int).T
    u, v = np.ceil(xy).astype(int).T
    if not (measured[y, x] & measured[y, u] & measured[v, x] & measured[v, u]).all():
        raise ValueError("unmeasured landmark")


def landmark_errors(
    alignment: dict, pairs: list, spacing: float, measured: np.ndarray, photo_shape: tuple[int, int]
) -> np.ndarray:
    """Invert photo = H(grid + flow(grid)) locally, then measure Euclidean millimeters."""
    points = np.asarray(pairs, dtype=float)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("independent grid/photo landmark pairs required")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("invalid landmark spacing")
    grid, photo = points[:, :2], points[:, 2:]
    if any(len(np.unique(coords, axis=0)) != len(points) for coords in (grid, photo)):
        raise ValueError("duplicate landmark")
    _check_support(grid, measured)
    if (photo < 0).any() or (photo > np.array(photo_shape[::-1]) - 1).any():
        raise ValueError("landmark outside photo")
    inverse = np.linalg.inv(alignment["H_ply_to_dng"])
    flow = [alignment["flow_dx"], alignment["flow_dy"]]

    if any(f.shape != measured.shape for f in flow):
        raise ValueError("inconsistent landmark grid")

    def project(xy):
        delta = [map_coordinates(f, xy[::-1, None], order=1, cval=np.nan)[0] for f in flow]
        return xy + delta

    def distance(pair):
        x, y, u, v = pair
        target = inverse @ [u, v, 1.0]
        start = np.array([x, y])
        result = root(lambda xy: project(xy) - target[:2] / target[2], start)
        if not result.success or not np.allclose(result.fun, 0, atol=1e-6):
            raise ValueError("unresolved inverse landmark")
        _check_support(result.x, measured)
        return np.linalg.norm(result.x - start) * spacing

    return np.array([distance(pair) for pair in points])


def _profile(heights, measured, samples):
    """Reference samples are hand-matched grid centers and heights above independent cloth."""
    points = np.asarray(samples, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("independent stitch profile required")
    xy = points[:, :2].astype(int)
    if np.any(xy < 0) or np.any(xy >= heights.shape[::-1]) or not np.array_equal(xy, points[:, :2]):
        raise ValueError("invalid sample centers")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("duplicate profile center")
    col, row = xy.T
    if not measured[row, col].all():
        raise ValueError("unmeasured stitch sample")
    observed = heights[row, col]
    return observed, np.abs(observed - points[:, 2])


def _profile_layout(profiles):
    if not isinstance(profiles, list) or len(profiles) < 3:
        raise ValueError("capture requires profiles")
    layout = {}
    footprints = set()
    for entry in profiles:
        name = entry["profile_id"]
        ids = entry["point_ids"]
        if not name or name in layout:
            raise ValueError("missing or duplicate profile ID")
        if (
            len(ids) < 2
            or not all(ids)
            or len(set(ids)) != len(ids)
            or len(ids) != len(entry["samples"])
        ):
            raise ValueError("profile point IDs must uniquely identify samples in order")
        footprint = frozenset(tuple(sample[:2]) for sample in entry["samples"])
        if footprint in footprints:
            raise ValueError("duplicate profile sample centers")
        footprints.add(footprint)
        layout[name] = ids
    return layout


def _observed_heights(cache):
    with np.load(cache / "ply_maps.npz") as maps, np.load(cache / "flatten_surface.npz") as surface:
        measured = maps["valid_mask"].astype(bool) & maps["measured_mask"].astype(bool)
        measured &= surface["photo_valid"].astype(bool)
        heights = maps["height_map"] - surface["f_full"]
    return heights, measured


def _wheel_sources(wheel):
    with zipfile.ZipFile(wheel) as archive:
        files = {
            name.removeprefix("loomesh/"): archive.read(name)
            for name in archive.namelist()
            if name.startswith("loomesh/") and name.endswith(".py")
        }
    helpers = dependency_index(files)

    def lookup(name, flags):
        script = OPERATIONS[name].script
        return hashlib.sha256(files[script]).hexdigest(), helpers(script, tuple(flags))

    return lookup


def _verify_stage(snapshot, expected, stage, sources):
    name = expected.name
    params = stage["parameters"]
    if (
        tuple(params["outputs"]) != expected.outputs
        or tuple(params["flags"]) != expected.flags
        or set(params["upstream"]) != set(expected.needs)
        or params["revision"] != expected.operation.revision
    ):
        raise ValueError(f"stage {name} violates frozen export contract")
    if params["stage"] != name or (params["script"], params["helpers"]) != sources(
        name, params["flags"]
    ):
        raise ValueError("stage script or dependencies differ from wheel")
    if key_for(params) != stage["key"] or set(stage["outputs"]) != set(params["outputs"]):
        raise ValueError("inconsistent stage manifest")
    for path, sha in stage["outputs"].items():
        if not (snapshot / path).stat().st_size or digest(snapshot / path) != sha:
            raise ValueError("stale run output")


def verify_run(capture: dict, sources: Callable[[str, list[str]], tuple[str, dict]]) -> Path:
    """Pin one published snapshot before verifying and measuring any output."""
    folder, inputs = Path(capture["folder"]), capture["inputs"]
    cfg = PipelineConfig(**capture["config"])
    raw = capture["raw"]
    task = plan(folder, ply=raw["ply"], dng=raw["dng"], config=cfg, targets=("assets", "flatten"))
    if {k: digest(v) for k, v in task.inputs.items()} != inputs:
        raise ValueError("raw input digest mismatch")
    manifest = read_current(folder)
    if cfg.glb_backend != "blender" or key_for(manifest.get("config")) != key_for(asdict(cfg)):
        raise ValueError("unexpected export configuration")
    run_id = manifest.get("run_id", "")
    if len(run_id) != 32 or not run_id.isalnum() or manifest.get("inputs") != inputs:
        raise ValueError("missing current snapshot or wrong raw pair")
    snapshot = folder / ".loomesh/runs" / run_id
    if not snapshot_matches(snapshot, manifest):
        raise ValueError("snapshot mismatch")
    stages = manifest["stages"]
    if {s.name for s in task.stages} != stages.keys():
        raise ValueError("incomplete export")
    for expected in task.stages:
        stage = stages[expected.name]
        _verify_stage(snapshot, expected, stage, sources)
        params = stage["parameters"]
        raw = expected.operation.source
        if raw and params["source"] != inputs[raw]:
            raise ValueError("stage input mismatch")
        for parent, identity in params["upstream"].items():
            if identity != [stages[parent]["key"], stages[parent]["outputs"]]:
                raise ValueError("stage upstream mismatch")
    return snapshot


def compare_baseline(folder: Path, capture: dict) -> dict:
    reference = Path(capture["baseline"])
    candidate = folder / "qa/assets_meta_flat.json"
    if reference.resolve().is_relative_to(Path(capture["folder"]).resolve()) or reference.samefile(
        candidate
    ):
        raise ValueError("baseline must be separate from candidate")
    payload = reference.read_bytes()
    if hashlib.sha256(payload).hexdigest() != capture["baseline_sha256"]:
        raise ValueError("baseline digest mismatch")
    frozen = json.loads(payload)
    if frozen.get("inputs") != capture["inputs"] or not re.fullmatch(
        "[0-9a-f]{40}", frozen.get("revision", "")
    ):
        raise ValueError("baseline inputs or source revision mismatch")
    before = frozen["metrics"]
    after = _load(candidate)
    metrics = ["raw_std_mm", "flat_std_mm", "flat_p99_p1_mm"]
    delta = {k: after["cloth_stats"][k] - before["cloth_stats"][k] for k in metrics}
    old = before["embroidery_stats"]
    reference_mean = (
        old["main_motif_mean_mm"] if "main_motif_mean_mm" in old else old["main_flower_mean_mm"]
    )
    delta["motif_mm"] = after["embroidery_stats"]["main_motif_mean_mm"] - reference_mean
    if not np.isfinite(list(delta.values())).all():
        raise ValueError("non-finite baseline comparison")
    return delta


def _delivered_heights(path, frame, shape, vertex_valid):
    """Average final PLY samples per measured cell in the original local frame."""
    count, dtype, offset = vertex_layout(path)
    if vertex_valid.shape != (count,):
        raise ValueError("inconsistent delivered vertex count")
    total = np.zeros(shape)
    samples = np.zeros(shape, dtype=np.int32)
    basis, origin = frame["basis"], frame["origin"]
    step = float(frame["mm_per_px"])
    with path.open("rb") as stream:
        stream.seek(offset)
        for start in range(0, count, 250_000):
            valid = vertex_valid[start : start + 250_000]
            block = np.fromfile(stream, dtype, len(valid))[valid]
            xyz = np.column_stack([block[k] for k in "xyz"])
            u, v, z = ((xyz - origin) @ basis.T).T
            col = np.rint((u - frame["u_min"]) / step).astype(int)
            row = np.rint((frame["v_max"] - v) / step).astype(int)
            if np.any(col < 0) or np.any(row < 0) or not np.isfinite(z).all():
                raise ValueError("invalid delivered coordinates")
            np.add.at(total, (row, col), z)
            np.add.at(samples, (row, col), 1)
    observed = samples > 0
    np.divide(total, samples, where=observed, out=total)
    return total, observed


def _check_distribution(pairs, shape):
    xy = np.asarray(pairs)[:, :2] / (np.asarray(shape[::-1]) - 1)
    quadrants = np.unique(xy >= 0.5, axis=0)
    center = (np.abs(xy - 0.5) <= 0.25).all(axis=1)
    if len(xy) < 20 or len(quadrants) != 4 or not center.any():
        raise ValueError("need 20 distributed landmarks including center and all quadrants")


def _observe(folder, capture):
    cache = folder / "cache"
    heights, measured = _observed_heights(cache)
    photo_shape = np.load(cache / "dng_feat.npy", mmap_mode="r").shape
    with np.load(cache / "alignment_result.npz") as al, np.load(cache / "ply_frame.npz") as frame:
        distances = landmark_errors(
            al, capture["landmarks"], float(frame["mm_per_px"]), measured, photo_shape
        )
        _check_distribution(capture["landmarks"], measured.shape)
        vertex_valid = al["vertex_valid"].astype(bool)
        valid = float(vertex_valid.mean())
        raw = capture["raw"]
        paths = ArtifactPaths(folder, raw["ply"], raw["dng"])
        delivered, present = _delivered_heights(
            paths.flattened_colored_ply, frame, measured.shape, vertex_valid
        )
    observations = {}
    raster_errors = []
    for profile in capture["profiles"]:
        samples = profile["samples"]
        raster_errors.extend(_profile(heights, measured, samples)[1])
        observations[profile["profile_id"]] = _profile(delivered, measured & present, samples)
    print("raster_stitch_max_mm", float(np.max(raster_errors)))
    camera = _load(folder / "qa/dng_meta.json")
    delta = compare_baseline(folder, capture)
    metrics = {k: abs(v) for k, v in delta.items()}
    metrics.update(
        landmark_p95_mm=float(np.percentile(distances, 95)),
        stitch_max_mm=max(float(errors.max()) for _, errors in observations.values()),
        invalid_fraction=1 - valid,
        annotation_mm=capture["annotation_mm"],
    )
    print(
        "errors",
        metrics,
        "landmarks_mm",
        distances.tolist(),
        "stitches_mm",
        {k: e.tolist() for k, (_, e) in observations.items()},
    )
    good = camera["decode_method"] == capture["decoder"] and capture["qa_approved"] is True
    return observations, good and all(
        np.isfinite([v, capture["limits"][k]]).all() and 0 <= v <= capture["limits"][k]
        for k, v in metrics.items()
    )


def _repeat_ranges(profiles):
    """Keep each physical profile and each change of acquisition separate."""
    ranges = {"photo": [], "scan": [], "combined": []}
    complete = bool(profiles)
    for key, rows in profiles.items():
        inputs = [row[0] for row in rows]
        # A shared capture anchors both single-factor comparisons.
        complete &= any(
            all(sum(b[k] == a[k] for b in inputs) > 1 for k in ("ply", "dng")) for a in inputs
        )
        worst = {}
        for (a, x), (b, y) in combinations(rows, 2):
            if a["ply"] == b["ply"]:
                kind = "photo"
            elif a["dng"] == b["dng"]:
                kind = "scan"
            else:
                kind = "combined"
            worst[kind] = max(worst.get(kind, 0.0), float(np.max(np.abs(x - y))))
        print("repeat_ranges_mm", key, worst)
        for kind, value in worst.items():
            ranges[kind].append(value)
    return ranges, complete


def evaluate(data: dict) -> dict:
    """Report rejected captures by group. A rejected or missing run cannot count as a pass."""
    check_inventory(data["captures"])
    wheel = Path(data["wheel"])
    if digest(wheel) != data["sha256"]:
        raise ValueError("candidate mismatch")
    sources = _wheel_sources(wheel)
    groups = defaultdict(list)
    profiles = defaultdict(list)
    layouts = {}
    for c in data["captures"]:
        group = c["split"], c["work"], c["device"]
        ok = False
        if c.get("folder"):
            snapshot = verify_run(c, sources)
            layout = _profile_layout(c.get("profiles"))
            if layouts.setdefault(c["work"], layout) != layout:
                raise ValueError("profile set or physical point order changed across captures")
            observations, ok = _observe(snapshot, c)
            for name, (heights, _) in observations.items():
                profiles[group, name].append((c["inputs"], heights))
        groups[group].append(ok)
    for group, results in groups.items():
        print(group, "n", len(results), "failure_fraction", results.count(False) / len(results))
    ranges, complete = _repeat_ranges(profiles)
    return {
        "passed": all(all(values) for values in groups.values()),
        "repeat_ranges_mm": ranges,
        "repeat_complete": complete,
    }
