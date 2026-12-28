"""Resolve supported crossing orders without curving the straight spans."""

import cv2
import numpy as np
from scipy.spatial import KDTree

from .model import ACCENT, CLOTH_GAP, FOLD, MAX_SHIFT, MIN_ORDER, PITCH, Chart, Guide, Stitches
from .orientation import gaussian as blur
from .orientation import interior_support
from .topology import adjacency, local_order, polish


def intersections(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, ...]:
    # Any two intersecting segments have at least one pair of samples within
    # a single sampling interval. Refine broad-phase candidates analytically.
    v = end - start
    span = np.linalg.norm(v, axis=1)
    count = np.maximum(1, np.ceil(span / 1.2).astype(int))
    sid = np.repeat(np.arange(len(v)), count + 1)
    stop = np.cumsum(count + 1)
    t = (np.arange(len(sid)) - (stop - count - 1)[sid]) / count[sid]
    points = start[sid] + t[:, None] * v[sid]
    sample_pairs = KDTree(points).query_pairs(1.20001, output_type="ndarray")
    first, second = sid[sample_pairs].T
    del sample_pairs, points
    distinct = first != second
    codes = np.unique(first[distinct] * len(v) + second[distinct])
    del first, second, distinct
    a, b = np.divmod(codes, len(v))

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    det = cross(v[a], v[b])
    keep = np.abs(det) > np.sin(np.deg2rad(18)) * span[a] * span[b]
    a, b, det = a[keep], b[keep], det[keep]
    diff = start[b] - start[a]
    ta = cross(diff, v[b]) / det
    tb = cross(diff, v[a]) / det
    keep = (ta > 0.005) & (ta < 0.995) & (tb > 0.005) & (tb < 0.995)
    return a[keep], b[keep], ta[keep], tb[keep]


def _evidence(tex, norm, height):
    # Compare local orientation evidence with each candidate axis. This
    # tensor does not use the inpainted guide that generated the stitches.

    mono = cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY).astype("f4") / 255
    band = blur(mono, 0.6) - blur(mono, 2.5)
    dx = cv2.Sobel(band, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(band, cv2.CV_32F, 0, 1)
    u, v = cv2.split(norm - blur(norm, 2.2))
    xx = dx**2 + 0.8 * u**2
    yy = dy**2 + 0.8 * v**2
    xy = dx * dy + 0.8 * u * v
    director = blur(np.dstack((yy - xx, -2 * xy)), 2.0) / (blur(xx + yy, 2.0)[..., None] + 0.002)
    return director, blur(tex.astype("f4"), 0.8), blur(height, 1.2)


def _support(centre, axis, bgr, fields):
    director, tex, h = fields

    def at(xy):
        x, y = np.rint(xy).astype(int).T
        return y, x

    pos = at(centre)
    double = np.column_stack((axis[:, 0] ** 2 - axis[:, 1] ** 2, 2 * axis[:, 0] * axis[:, 1]))
    matching = np.sum(director[pos] * double, axis=1)
    # A visible surface tends to have a consistent color and a continuous
    # height profile through a crossing, even if depth itself is biased.
    error = np.linalg.norm(tex[pos] - bgr, axis=1)
    m, p = at(centre - 3 * axis), at(centre + 3 * axis)
    miss = np.abs(2 * h[pos] - h[m] - h[p])
    color_fit = np.exp(-error / 42.0)
    height_fit = np.exp(-miss / 0.07)
    return 0.42 * matching + 0.42 * color_fit + 0.16 * height_fit


def _project(first, second, gap, weight, lower, upper):
    # Relax all competing inequalities together. Every correction is a
    # single vertical translation for a complete stitch, never a local kink.
    offsets = np.zeros_like(lower)
    n = len(lower)
    wsum = np.bincount(first, weight, minlength=n) + np.bincount(second, weight, minlength=n)
    for _ in range(28):
        need = weight * np.maximum(gap - offsets[first] + offsets[second], 0)
        force = np.bincount(first, need, minlength=n) - np.bincount(second, need, minlength=n)
        offsets = np.clip(offsets + 0.75 * force / np.maximum(wsum, 0.01), lower, upper)
    return offsets


def _solve(first, second, gap, w, floor, dz):
    offset = _project(first, second, gap + 0.005, w, floor, MAX_SHIFT)
    # A least-squares compromise on clearance can still reverse a crossing.
    # Prioritize order over thickness for the remaining violations. Maintain
    # the same full-stitch displacement and cloth-plane limits.
    provisional = dz + offset[first] - offset[second]
    for _ in range(6):
        conflicts = np.flatnonzero(dz + offset[first] - offset[second] < MIN_ORDER)
        if not len(conflicts):
            break
        for j in conflicts[np.argsort(-w[conflicts])]:
            u, v = first[j], second[j]
            deficit = max(0.0, MIN_ORDER - dz[j] - offset[u] + offset[v])
            rise = min(MAX_SHIFT - offset[u], 0.5 * deficit)
            drop = min(offset[v] - floor[v], deficit - rise)
            offset[u] += min(MAX_SHIFT - offset[u], deficit - drop)
            offset[v] -= drop

    return offset, provisional


def contact_geometry(
    stitches: Stitches, a: np.ndarray, b: np.ndarray, ta: np.ndarray, tb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signed A minus B elevation, radius sum and point-to-stroke indices."""
    xyz, widths, lengths = stitches.xyz, stitches.widths, stitches.lengths
    lo, hi = stitches.offsets[:-1], stitches.offsets[1:] - 1
    # Radius is piecewise linear along each saved poly spline, including tips.
    p = xyz[:, :2]
    unit = p[hi] - p[lo]
    sid = np.repeat(np.arange(len(lo)), lengths)
    param = np.sum((p - p[lo[sid]]) * unit[sid], axis=1) / np.sum(unit**2, axis=1)[sid]

    distance = sid * 2 + param

    def at(values, index, t):
        return np.interp(index * 2 + t, distance, values)

    z = xyz[:, 2]
    return at(z, a, ta) - at(z, b, tb), at(widths, a, ta) + at(widths, b, tb), sid


def _clearance(gaps):
    deficit = np.maximum(0.0, -gaps)
    return {
        "count": len(gaps),
        "short": int((gaps < 0).sum()),
        "near_zero": int((abs(gaps) <= 1e-6).sum()),
        "total_mm": float(deficit.sum()),
        "p95_mm": float(np.percentile(deficit, 95)) if len(deficit) else 0.0,
        "maximum_mm": float(deficit.max(initial=0.0)),
    }


def measure_delivery(strokes: Stitches, c: dict, report: dict) -> None:
    """Measure the saved piecewise-linear spans. XY was frozen at file precision before detection."""
    a, b = c["a"], c["b"]
    dz, radius, _ = contact_geometry(strokes, a, b, c["ta"], c["tb"])
    keep = c["accepted"]
    final = np.where(c["upper"] == a, dz, -dz)[keep]
    gap = final - radius[keep]
    c.update(final_dz_mm=final, clearance_after_mm=gap)
    report.update(
        predicted_order_met_after=int((final > 0).sum()),
        full_clearance_after=int((gap >= 0).sum()),
        clearance=_clearance(gap),
    )
    if "baseline_accepted" in c:
        fixed = c["baseline_accepted"]
        retained = fixed & keep
        after = np.where(c["baseline_upper"] == a, dz, -dz)
        report.update(
            fixed_order_after=int((after[fixed] > 0).sum()),
            fixed_clearance_after=int((after[fixed] >= radius[fixed]).sum()),
            retained_before=_clearance((c["baseline_dz_mm"] - radius)[retained]),
            retained_after=_clearance((after - radius)[retained]),
            added_clearance=_clearance((np.where(c["upper"] == a, dz, -dz) - radius)[c["added"]]),
        )


def directions(stitches: Stitches) -> np.ndarray:
    off = stitches.offsets
    axis = (stitches.xyz[off[1:] - 1, :2] - stitches.xyz[off[:-1], :2]) * [1.0, -1.0]
    return axis / np.linalg.norm(axis, axis=1, keepdims=True)


def resolve(
    stitches: Stitches, chart: Chart, guide: Guide, owner: np.ndarray | None = None
) -> tuple[dict, dict]:
    """Assign supported orders and translate each whole stitch in place."""
    xyz, widths = stitches.xyz, stitches.widths
    labels, bgr = stitches.labels, stitches.bgr
    off = stitches.offsets
    lo, hi = off[:-1], off[1:] - 1
    start, end = xyz[lo], xyz[hi]
    a, b, ta, tb = intersections(start[:, :2], end[:, :2])
    axis = directions(stitches)
    centre = (start[a] + ta[:, None] * (end[a] - start[a]))[:, :2] / [
        PITCH,
        -PITCH,
    ] + chart.origin
    px, py = np.rint(centre).astype(int).T
    valid = interior_support(chart.valid)[py, px] if owner is not None else np.ones(len(a), bool)
    cues = _evidence(chart.bgr, chart.slopes, chart.height)
    raw = np.where(
        valid, _support(centre, axis[a], bgr[a], cues) - _support(centre, axis[b], bgr[b], cues), 0.0
    )
    face = guide.labels[py, px]
    # Folds and accents have an explicit foreground hypothesis. Elsewhere
    # the same direction, color and relief tests apply without a layer bonus.
    special = np.isin(guide.families[face], [FOLD, ACCENT]) & (labels[a] != labels[b])
    prior = 0.34 * special * ((labels[a] == face).astype(float) - (labels[b] == face))
    margin = raw + prior
    keep = (np.abs(margin) > 0.185) & ~((raw * prior < 0) & (np.abs(raw) > 0.24))
    extra = {}
    if owner is not None:
        raised = owner[py, px]
        vote = (labels[a] == raised).astype("i1") - (labels[b] == raised)
        margin, keep, conflict = local_order(raw, prior, vote)
        extra = dict(boundary_vote=vote, conflict=conflict, **adjacency(len(labels), a, b))
    keep &= valid
    ready = np.flatnonzero(keep)
    first = np.where(margin > 0, a, b)[keep]
    second = np.where(margin > 0, b, a)[keep]

    dz, radius, sid = contact_geometry(stitches, a, b, ta, tb)
    dz *= np.sign(margin)
    gap = radius - dz
    # Use the intersection's priority only after the support check.
    w = np.abs(margin[keep])
    floor = np.maximum(-MAX_SHIFT, np.maximum.reduceat(widths - xyz[:, 2], lo) + CLOTH_GAP)
    offset, provisional = _solve(first, second, gap[keep], w, floor, dz[keep])
    if owner is not None:
        offset = polish(first, second, gap[keep], floor, dz[keep], offset)
    xyz[:, 2] += offset[sid]
    after = dz[keep] + offset[first] - offset[second]
    # Keep low support candidates in the report, without assigning an order.
    contacts = {
        **extra,
        "a": a,
        "b": b,
        "ta": ta,
        "tb": tb,
        "uv_grid": centre,
        "support_difference": raw,
        "supported": valid,
        "region_bonus": prior,
        "accepted": keep,
        "upper": np.where(keep, np.where(margin > 0, a, b), -1),
        "z_shift_mm": offset,
        "provisional_dz_mm": provisional,
        "final_dz_mm": after,
        "clearance_before_mm": -gap[keep],
        "clearance_after_mm": after - radius[keep],
    }
    report = {
        "candidates": len(a),
        "resolved": len(ready),
        "uncertain": int((~keep).sum()),
        "with_region_hint": int(np.count_nonzero(keep & (prior != 0))),
        "predicted_order_met_before": int(np.sum(dz[keep] > 0)),
        "predicted_order_met_after": int(np.sum(after > 0)),
        "full_clearance_before": int(np.sum(gap[keep] <= 0)),
        "full_clearance_after": int(np.sum(after >= radius[keep])),
        "max_vertical_adjustment_mm": round(float(np.abs(offset).max()), 6),
    }
    return contacts, report
