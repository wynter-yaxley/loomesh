"""Local face-segment simulation only. Never emits machine instructions."""

import numpy as np

from .crossings import intersections
from .model import Stitches

Window = tuple[float, float, float, float]
_STEP = 0.1
_COLOR_PENALTY = 6.0


def _sequence(points, colors, edges, greedy):
    # A Kahn traversal keeps every known lower strand before its upper strand.
    remaining = np.bincount(edges[:, 1], minlength=len(points))
    successors = [[] for _ in points]
    for lo, hi in edges:
        successors[lo].append(hi)
    ready = set(np.flatnonzero(remaining == 0).tolist())
    cursor = np.zeros(2)
    color = -1
    travel = 0.0
    changes = 0
    order = []
    while ready:
        candidates = np.array(sorted(ready) if greedy else [min(ready)])
        distance = np.linalg.norm(points[candidates] - cursor, axis=2)
        cost = distance + _COLOR_PENALTY * (colors[candidates, None] != color)
        row, side = divmod(int(cost.argmin()), 2) if greedy else (0, 0)
        i = int(candidates[row])
        ready.remove(i)
        travel += float(distance[row, side])
        changes += int(color >= 0 and color != colors[i])
        color = colors[i]
        cursor = points[i, 1 - side]
        order.append((i, side))
        for j in successors[i]:
            remaining[j] -= 1
            if not remaining[j]:
                ready.add(j)
    if len(order) != len(points):
        raise ValueError("Cyclic local crossing order. No complete preview is possible")
    return travel + changes * _COLOR_PENALTY, order, {"travel_mm": travel, "color_changes": changes}


def _local_edges(indices, c, rounded):
    lookup = np.full(len(c["z_shift_mm"]), -1, int)
    lookup[indices] = np.arange(len(indices))
    a, b = lookup[c["a"]], lookup[c["b"]]
    inside = (a >= 0) & (b >= 0)
    # Retain the same pair identities and angle/tip criteria as the geometric fit.
    i, j, _, _ = intersections(rounded[:, 0], rounded[:, 1])
    current = i * len(indices) + j
    previous = a * len(indices) + b
    survives = inside & np.isin(previous, current)
    use = survives & c["accepted"]
    upper = c["upper"] == c["a"]
    edges = np.column_stack((np.where(upper, b, a), np.where(upper, a, b)))[use]
    return edges, {
        "unknown": int(len(i) - len(np.unique(previous[use]))),
        "removed_contacts": int((inside & ~survives).sum()),
        "removed_known": int((inside & ~survives & c["accepted"]).sum()),
        "new_contacts": int((~np.isin(current, previous[inside])).sum()),
    }


def preview_route(stitches: Stitches, colors: np.ndarray, contacts: dict, window: Window) -> dict:
    """Schedule only complete straight spans inside an explicit centre/extent window in mm."""
    bounds = np.asarray(window, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or (bounds[2:] <= 0).any():
        raise ValueError("Preview window requires finite X Y and positive width height in mm")
    center, half = bounds[:2], bounds[2:] / 2
    off = stitches.offsets
    points = stitches.xyz[np.column_stack((off[:-1], off[1:] - 1)), :2] - center
    indices = np.flatnonzero((abs(points) <= half).all(axis=(1, 2)))
    if not len(indices):
        raise ValueError("No complete stitches in preview window")
    local = points[indices]
    ticks = np.rint(local / _STEP).astype(np.int64)
    rounded = ticks * _STEP
    if (abs(rounded) > half + 1e-9).any() or (ticks[:, 0] == ticks[:, 1]).all(1).any():
        raise ValueError("Preview quantization crosses the window or collapses a span")
    edges, changes = _local_edges(indices, contacts, rounded)
    baseline = _sequence(rounded, colors[indices], edges, False)
    candidate = _sequence(rounded, colors[indices], edges, True)
    _, order, metrics = min((candidate, baseline), key=lambda result: result[0])
    return {
        "simulation_only": True,
        "window_mm": bounds.tolist(),
        "step_mm": _STEP,
        "color_penalty_mm": _COLOR_PENALTY,
        "known": len(edges),
        **changes,
        "baseline": baseline[2],
        "planned": metrics,
        "segments": [
            {
                "stroke": int(indices[i]),
                "palette": int(colors[indices[i]]),
                "xy_ticks": ticks[i, :: 1 - 2 * side].tolist(),
            }
            for i, side in order
        ],
    }
