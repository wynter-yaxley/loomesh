"""Experimental crossing support and constrained whole-stitch elevation."""

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .crossings import contact_geometry, directions
from .model import CLOTH_GAP, MAX_SHIFT, MIN_ORDER, Chart, Stitches
from .orientation import gaussian

# Allow for float32 rounding on export to millimetres and local Blender coordinates.
_LIMIT = MAX_SHIFT - 1e-6


def _axis(x, y, weight):
    energy = gaussian((x * x + y * y) * weight, 1.2)
    moment = np.stack([y * y - x * x, -2 * x * y], 2) * weight[..., None]
    return gaussian(moment, 1.2) / (energy[..., None] + 0.00015)


def _support(field, center, vector):
    # Both arms must support the direction through the crossing.
    x, y = vector.T
    direction = np.column_stack((x * x - y * y, 2 * x * y))
    xy = center[:, None] + vector[:, None] * np.arange(-2, 3)[None, :, None]
    samples = cv2.remap(field, xy.astype("f4"), None, cv2.INTER_LINEAR)
    match = (samples * direction[:, None]).sum(2)
    return 0.5 * (match[:, 2] + np.minimum(match[:, :2].mean(1), match[:, 3:].mean(1)))


def _votes(chart, vector, c):
    n = len(c["a"])
    if not n or chart.color_pitch_mm is None or chart.height_pitch_mm is None:
        return np.zeros(n), np.zeros(n)
    gray = cv2.cvtColor(chart.bgr, cv2.COLOR_BGR2GRAY).astype("f4") / 255
    band = gaussian(gray, 0.65) - gaussian(gray, 1.9)
    valid = chart.valid.astype("f4")
    mask = cv2.erode(valid, np.ones((5, 5), "u1"), borderValue=0)
    image = _axis(cv2.Sobel(band, -1, 1, 0), cv2.Sobel(band, -1, 0, 1), mask)
    mean = gaussian(chart.slopes * valid[..., None], 3) / np.maximum(gaussian(valid, 3)[..., None], 1e-6)
    x, y = cv2.split(chart.slopes - mean)
    scan = _axis(x, y, valid)
    support = gaussian(mask, 1.2)

    # OpenCV remap limits both dimensions to signed short range.
    def margin(field):
        out = np.empty(n)
        for start in range(0, n, 16000):
            ii = slice(start, start + 16000)
            xy = c["uv_grid"][ii]
            score_a = _support(field, xy, vector[c["a"][ii]])
            score_b = _support(field, xy, vector[c["b"][ii]])
            col, row = np.rint(xy).astype(int).T
            out[ii] = np.where(support[row, col] >= 0.5, score_a - score_b, 0.0)
        return out

    return margin(image) * c["supported"], margin(scan) * c["supported"]


def _decide(photo, normal, c):
    strong = (abs(photo) > 0.24) & (abs(normal) > 0.18) & c["supported"]
    conflict = strong & (photo * normal < 0)
    c["channel_conflict"] = conflict
    consensus = strong & ~conflict
    old = np.where(c["upper"] == c["a"], 1, -1)
    review = c["accepted"] & (conflict | (consensus & (old * photo < 0)))
    agree = (
        consensus & (photo * c["region_bonus"] >= 0) & (photo * c["boundary_vote"] >= 0) & ~c["conflict"]
    )
    extra = ~c["accepted"] & agree & (photo * c["support_difference"] >= 0)
    return np.where(extra, np.sign(photo), old).astype("i1"), extra, review


def _solve(edges, delta, radius, baseline, bounds, previous):
    """Penalize order violations before thickness deficits, then total movement."""
    upper, lower = edges
    n, m = len(bounds), len(delta)
    rows = np.repeat(np.arange(m), 2)
    cols = np.column_stack((upper, lower)).ravel()
    incidence = sparse.coo_matrix((np.tile([-1.0, 1.0], m), (rows, cols)), shape=(m, n)).tocsr()
    eye = sparse.eye(n)
    slack = sparse.eye(m)
    gap = delta - radius
    # Retain satisfied relations and cap worst penetration on the same retained set.
    worst = np.minimum(previous[baseline] - radius[baseline], 0).min(initial=0)
    floor = np.where(previous >= radius, radius, radius + worst)
    floor = np.where(previous > 0, np.maximum(floor, np.minimum(previous, MIN_ORDER / 2)), floor)
    # Variables: signed displacement, absolute displacement, order and clearance slacks.
    matrix = sparse.bmat(
        [
            [incidence, None, -slack, None],
            [incidence, None, None, -slack],
            [eye, -eye, None, None],
            [-eye, -eye, None, None],
            [incidence[baseline], None, None, None],
        ],
        format="csr",
    )
    rhs = np.concatenate((delta - MIN_ORDER, gap - 0.0005, np.zeros(2 * n), (delta - floor)[baseline]))
    cost = np.concatenate(
        (np.zeros(n), np.full(n, 0.04), np.where(baseline, 10000.0, 10.0), np.where(baseline, 1.0, 0.15))
    )
    limits = np.vstack([bounds, np.tile([0.0, np.inf], (n + 2 * m, 1))])
    result = linprog(cost, A_ub=matrix, b_ub=rhs, bounds=limits, method="highs")
    if not result.success:
        raise RuntimeError(f"Layer optimization failed: {result.message}")
    return result.x[:n]


def _adjust(c, sign, extra, dz, radius, bounds, previous, retained):
    a, b = c["a"], c["b"]
    first, second = np.where(sign > 0, a, b), np.where(sign > 0, b, a)
    movement = np.zeros(len(bounds))
    # Remove unsupported proposals together. The last pass falls back to fixed edges only.
    for attempt in range(3):
        movement[:] = np.clip(0.0, bounds[:, 0], bounds[:, 1])
        used = retained | extra
        if not used.any():
            break
        active, idx = np.unique(np.concatenate((first[used], second[used])), return_inverse=True)
        movement[active] = _solve(
            np.split(idx, 2), dz[used], radius[used], retained[used], bounds[active], previous[used]
        )
        fail = extra & (dz + movement[first] - movement[second] < MIN_ORDER - 0.0001)
        if not fail.any():
            break
        extra &= ~fail if attempt == 0 else False
    return movement


def refine_layers(stitches: Stitches, chart: Chart, contacts: dict) -> dict:
    """Update R2 geometry and contact arrays together. Preserve fixed candidates for comparison."""
    c = contacts
    off = stitches.offsets
    photo, normal = _votes(chart, directions(stitches), c)
    sign, extra, review = _decide(photo, normal, c)
    proposed = extra.copy()
    a, b, ta, tb = (c[k] for k in ("a", "b", "ta", "tb"))
    delta, radius, sid = contact_geometry(stitches, a, b, ta, tb)
    dz = sign * delta
    old_shift = c["z_shift_mm"]
    initial = dz - sign * (old_shift[a] - old_shift[b])
    fixed = c["accepted"]
    retained = fixed & ~review
    # Solve from the original straight strokes. A withdrawn constraint must not
    # survive as an inherited offset, including on disconnected components.
    floor = CLOTH_GAP + np.maximum.reduceat(stitches.widths - stitches.xyz[:, 2], off[:-1]) + old_shift
    bounds = np.column_stack((np.maximum(-MAX_SHIFT, floor), np.full_like(floor, MAX_SHIFT)))
    total = np.clip(_adjust(c, sign, extra, initial, radius, bounds, dz, retained), -_LIMIT, _LIMIT)
    stitches.xyz[:, 2] += (total - old_shift)[sid]
    after = initial + sign * (total[a] - total[b])
    keep = retained | extra
    c.update(
        photo_vote=photo,
        normal_vote=normal,
        baseline_accepted=fixed,
        baseline_dz_mm=np.where(fixed, dz, 0.0),
        baseline_upper=c["upper"],
        review=review,
        added=extra,
        rejected=proposed & ~extra,
        accepted=keep,
        upper=np.where(keep, np.where(sign > 0, a, b), -1),
        z_shift_mm=total,
        provisional_dz_mm=dz[keep],
        final_dz_mm=after[keep],
        clearance_before_mm=(initial - radius)[keep],
        clearance_after_mm=(after - radius)[keep],
    )
    return {
        "candidates": len(a),
        "resolved": int(keep.sum()),
        "uncertain": int((~keep).sum()),
        "added": int(extra.sum()),
        "rejected": int((proposed & ~extra).sum()),
        "review": int(review.sum()),
        "channel_conflicts": int(c["channel_conflict"].sum()),
        "retained": int(retained.sum()),
        "fixed_count": int(fixed.sum()),
        "fixed_order_before": int((dz[fixed] > 0).sum()),
        "fixed_order_after": int((after[fixed] > 0).sum()),
        "fixed_clearance_before": int((dz[fixed] >= radius[fixed]).sum()),
        "fixed_clearance_after": int((after[fixed] >= radius[fixed]).sum()),
        "with_region_hint": int((keep & (c["region_bonus"] != 0)).sum()),
        "predicted_order_met_before": int((initial[keep] > 0).sum()),
        "predicted_order_met_after": int((after[keep] > 0).sum()),
        "full_clearance_before": int((initial[keep] >= radius[keep]).sum()),
        "full_clearance_after": int((after[keep] >= radius[keep]).sum()),
        "max_vertical_adjustment_mm": float(abs(total).max()),
    }
