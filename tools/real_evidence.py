"""Read only an explicit, controlled capture inventory. Never use CI artifacts as real evidence."""

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import root

from loomesh.manifest import digest, read_current


def _load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check_inventory(captures: list[dict]) -> None:
    """Keep capture identities and development/transfer groups independent."""
    seen = set()
    groups = {"development": set(), "holdout": set()}
    devices = {"development": set(), "holdout": set()}
    for capture in captures:
        key = capture["inputs"]["ply"], capture["inputs"]["dng"]
        if key in seen or not all(key):
            raise ValueError("duplicate or empty scan and photo pair")
        seen.add(key)
        groups[capture["split"]].add(capture["work"])
        devices[capture["split"]].add(capture["device"])
    if len(groups["development"]) < 2 or not groups["holdout"]:
        raise ValueError("need two development works and an independent holdout")
    if groups["development"] & groups["holdout"] or devices["development"] & devices["holdout"]:
        raise ValueError("work or device leaks into holdout")
    for kind in ("ply", "dng"):
        ids = {c["inputs"][kind] for c in captures if c["split"] == "development"}
        if any(c["inputs"][kind] in ids for c in captures if c["split"] == "holdout"):
            raise ValueError("input reused across splits")


def landmark_errors(alignment: dict, pairs: list, spacing: float) -> np.ndarray:
    """Invert photo = H(grid + flow(grid)) locally, then measure Euclidean millimeters."""
    points = np.asarray(pairs, dtype=float)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("independent grid/photo landmark pairs required")
    inverse = np.linalg.inv(alignment["H_ply_to_dng"])
    flow = [alignment["flow_dx"], alignment["flow_dy"]]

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
        return np.linalg.norm(result.x - start) * spacing

    return np.array([distance(pair) for pair in points])


def _profile(cache, samples):
    """Reference samples are hand-matched grid centers and heights above independent cloth."""
    points = np.asarray(samples, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("independent stitch profile required")
    xy = points[:, :2].astype(int)
    if np.any(xy < 0) or not np.array_equal(xy, points[:, :2]):
        raise ValueError("invalid sample centers")
    col, row = xy.T
    with np.load(cache / "ply_maps.npz") as maps, np.load(cache / "flatten_surface.npz") as surface:
        if not maps["valid_mask"][row, col].all():
            raise ValueError("unmeasured stitch sample")
        observed = maps["height_map"][row, col] - surface["f_full"][row, col]
    return observed, np.abs(observed - points[:, 2])


def verify_run(folder: Path, inputs: dict, wheel: Path) -> dict:
    """Bind stages to the wheel and re-hash every published output before reading it."""
    manifest = read_current(folder)
    if manifest.get("inputs") != inputs:
        raise ValueError("wrong raw pair")
    stages = manifest["stages"]
    if not {"1", "2", "3a", "3b", "5a", "5b", "6a", "6b"} <= stages.keys():
        raise ValueError("incomplete export")
    with zipfile.ZipFile(wheel) as archive:
        hashes = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if name.endswith(".py")
        }
    for stage in stages.values():
        params = stage["parameters"]
        if params["script"] not in hashes.values():
            raise ValueError("stage script differs from wheel")
        for name, sha in params["helpers"].items():
            if hashes[f"loomesh/{name}.py"] != sha:
                raise ValueError("helper differs from wheel")
        for name, sha in stage["outputs"].items():
            if digest(folder / name) != sha:
                raise ValueError("stale run output")
    return manifest


def compare_baseline(folder: Path, reference: Path) -> dict:
    before = _load(reference)
    after = _load(folder / "qa/assets_meta_flat.json")
    metrics = ["raw_std_mm", "flat_std_mm", "flat_p99_p1_mm"]
    delta = {k: after["cloth_stats"][k] - before["cloth_stats"][k] for k in metrics}
    delta["motif_mm"] = (
        after["embroidery_stats"]["main_flower_mean_mm"]
        - before["embroidery_stats"]["main_flower_mean_mm"]
    )
    if not np.isfinite(list(delta.values())).all():
        raise ValueError("non-finite baseline comparison")
    return delta


def _observe(folder, capture):
    cache = folder / "cache"
    with np.load(cache / "alignment_result.npz") as al, np.load(cache / "ply_frame.npz") as frame:
        distances = landmark_errors(al, capture["landmarks"], float(frame["mm_per_px"]))
        valid = float(al["vertex_valid"].mean())
    heights, errors = _profile(cache, capture["profile"])
    camera = _load(folder / "qa/dng_meta.json")
    delta = compare_baseline(folder, Path(capture["baseline"]))
    metrics = {k: abs(v) for k, v in delta.items()}
    metrics.update(
        landmark_p95_mm=float(np.percentile(distances, 95)),
        stitch_max_mm=float(errors.max()),
        invalid_fraction=1 - valid,
        annotation_mm=capture["annotation_mm"],
    )
    print("errors", metrics, "landmarks_mm", distances.tolist(), "stitches_mm", errors.tolist())
    good = camera["decode_method"] == capture["decoder"] and capture["qa_approved"] is True
    return heights, good and all(0 <= v <= capture["limits"][k] for k, v in metrics.items())


def evaluate(data: dict) -> dict:
    """Report rejected captures by group. A rejected or missing run cannot count as a pass."""
    check_inventory(data["captures"])
    wheel = Path(data["wheel"])
    if digest(wheel) != data["sha256"]:
        raise ValueError("candidate mismatch")
    groups = defaultdict(list)
    profiles = defaultdict(list)
    for c in data["captures"]:
        group = c["split"], c["work"], c["device"]
        ok = False
        if c.get("folder"):
            folder = Path(c["folder"])
            verify_run(folder, c["inputs"], wheel)
            profile, ok = _observe(folder, c)
            profiles[c["work"], c["profile_id"]].append(profile)
        groups[group].append(ok)
    for group, results in groups.items():
        print(group, "n", len(results), "failure_fraction", results.count(False) / len(results))
    ranges = [float(np.ptp(np.stack(p), axis=0).max()) for p in profiles.values() if len(p) > 1]
    return {"passed": all(all(values) for values in groups.values()), "repeat_ranges_mm": ranges}
