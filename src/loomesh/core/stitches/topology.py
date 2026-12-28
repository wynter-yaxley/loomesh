"""Local crossing constraints. No global manufacturing sequence is inferred."""

import numpy as np

from .model import MAX_SHIFT


def local_order(
    raw: np.ndarray, prior: np.ndarray, raised: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Let a measured step break weak ties. Reject opposing strong cues."""
    conflict = (
        ((raw * prior < 0) & (np.abs(raw) > 0.24))
        | ((raw * raised < 0) & (np.abs(raw) > 0.185))
        | (prior * raised < 0)
    )
    margin = raw + np.where(raised == 0, prior, 0.26 * raised)
    keep = (np.abs(margin) > 0.185) & ~conflict
    return margin, keep, conflict


def polish(
    first: np.ndarray,
    second: np.ndarray,
    gap: np.ndarray,
    floor: np.ndarray,
    dz: np.ndarray,
    start: np.ndarray,
) -> np.ndarray:
    """Redistribute feasible deficits at saturated strands. Keep the best complete pass."""
    current = start.copy()
    best = start

    def score(offset):
        lift = offset[first] - offset[second]
        return (np.count_nonzero(lift + dz <= 0), np.count_nonzero(lift < gap))

    quality = score(best)
    for _ in range(10):
        missing = gap - current[first] + current[second]
        active = np.flatnonzero(missing > 0)
        if not len(active):
            break
        # Reserve half the slack for each end of all competing order constraints.
        slack = np.maximum(0, (dz + current[first] - current[second] - 0.002) * 0.5)
        ceiling = np.full_like(current, MAX_SHIFT)
        lower = floor.copy()
        np.minimum.at(ceiling, second, current[second] + slack)
        np.maximum.at(lower, first, current[first] - slack)
        for i in active[np.argsort(missing[active])]:
            u, v = first[i], second[i]
            deficit = max(0.0, gap[i] + 0.001 - current[u] + current[v])
            head = ceiling[u] - current[u]
            foot = current[v] - lower[v]
            rise = min(head, max(deficit * 0.5, deficit - foot))
            current[u] += rise
            current[v] -= min(foot, deficit - rise)
        value = score(current)
        if value < quality:
            best, quality = current.copy(), value
    return best


def adjacency(count: int, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Index all projected contacts, including unresolved ones, by incident stitch."""
    nodes = np.r_[a, b]
    permutation = np.argsort(nodes, kind="stable")
    indices = np.arange(len(a))
    return {
        "indptr": np.r_[0, np.bincount(nodes, minlength=count).cumsum()],
        "neighbor": np.r_[b, a][permutation],
        "contact_index": np.r_[indices, indices][permutation],
    }
