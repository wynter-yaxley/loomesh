"""Trace visible crests along unoriented axes, independently of the generated stitches."""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import KDTree

from .model import PITCH, Chart, Field
from .ridges import Ridges


def _limit(signal, valid, threshold):
    # A sustained loss of contrast ends a visible span. A hole or search limit censors it.
    low = signal < threshold
    end = low[:, :-2] & low[:, 1:-1] & low[:, 2:]
    length = signal.shape[1]
    first = np.where(end.any(1), end.argmax(1), length)
    stop = np.where(valid.all(1), length, (~valid).argmax(1))
    observed = first + 2 < stop
    k = np.minimum(first, stop)
    rows = np.arange(len(k))
    high = signal[rows, np.maximum(k - 1, 0)]
    low_value = signal[rows, np.minimum(k, length - 1)]
    frac = np.clip((high - threshold[:, 0]) / np.maximum(high - low_value, 1e-6), 0, 1)
    return np.maximum(0, k - 1 + observed * frac), observed


def _follow(image, valid, seeds, unit):
    steps = np.arange(-40, 41, dtype="f4")
    normal = unit[:, None, ::-1] * [-1, 1]
    xy = seeds[:, None] + steps[None, :, None] * unit[:, None]

    def at(points, offset=0.0):
        pos = (points + offset * normal).astype("f4")
        return cv2.remap(image, pos, None, cv2.INTER_LINEAR)

    left, peak, right = (at(xy, j) for j in (-1, 0, 1))
    shift = np.clip(0.5 * (right - left) / np.maximum(2 * peak - left - right, 0.001), -0.65, 0.65)
    ridge = xy + shift[..., None] * normal
    strength = at(ridge) - np.maximum(at(ridge, -1.5), at(ridge, 1.5))
    strength = uniform_filter1d(strength, 3, axis=1)
    support = cv2.remap(valid, xy.astype("f4"), None, cv2.INTER_LINEAR) == 1
    threshold = np.maximum(0.015, 0.32 * strength[:, 40:41])
    a, seen_a = _limit(strength[:, 40::-1], support[:, 40::-1], threshold)
    b, seen_b = _limit(strength[:, 40:], support[:, 40:], threshold)
    inside = (steps >= -a[:, None]) & (steps <= b[:, None])
    count = inside.sum(1)
    center = seeds + (shift * inside).sum(1)[:, None] / count[:, None] * normal[:, 0]
    ends = center[:, None] + unit[:, None] * np.stack([-a, b], 1)[..., None]
    score = (np.maximum(strength, 0) * inside).sum(1) / count
    keep = (strength[:, 40] > 0.023) & (np.minimum(a, b) >= 1) & (a + b >= 5) & (score > 0.018)
    return ends[keep], np.column_stack((seen_a, seen_b))[keep], score[keep], keep


def _distinct(lines, scores, groups):
    mid = lines.mean(1)
    vector = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(vector, axis=1)
    unit = vector / length[:, None]
    tree = KDTree(mid)
    largest = length.max(initial=0)
    keep = []
    covered = np.zeros(len(lines), bool)
    for i in np.argsort(-scores * np.sqrt(length), kind="stable"):
        if covered[i]:
            continue
        keep.append(i)
        j = np.asarray(tree.query_ball_point(mid[i], (length[i] + largest) / 2))
        delta = mid[j] - mid[i]
        shared = (length[j] + length[i]) / 2 - abs(delta @ unit[i])
        transverse = abs(delta @ (unit[i, ::-1] * [-1, 1]))
        same = (groups[i] == groups[j]) & (abs(unit[j] @ unit[i]) > 0.975)
        covered[j[same & (transverse < 0.1425) & (shared > np.minimum(length[j], length[i]) / 2)]] = True
    return np.asarray(keep, dtype=int)


def _arrangement(lines, groups, observed):
    # 0 insufficient, 1 aligned, 2 staggered, 3 mixed. These are not stitch types.
    mid = lines.mean(1)
    v = lines[:, 1] - lines[:, 0]
    unit = v / np.linalg.norm(v, axis=1)[:, None]
    labels = np.zeros(len(mid), "u1")
    tree = KDTree(mid)
    complete = observed.all(1)
    for i in np.flatnonzero(complete):
        j = np.asarray(tree.query_ball_point(mid[i], 1.65))
        axis = unit[i]
        across = abs((mid[j] - mid[i]) @ (axis[::-1] * [-1, 1]))
        near = (across > 0.14) & (across < 1.25) & (abs(unit[j] @ axis) > 0.966)
        j = j[near & complete[j] & (groups[j] == groups[i])]
        along = np.sort((lines[j] - mid[i]) @ axis, axis=1)
        ref = np.sort((lines[i] - mid[i]) @ axis)
        overlap = np.minimum(along[:, 1], ref[1]) - np.maximum(along[:, 0], ref[0])
        spread = abs(along[overlap > 0.45] - ref).max(1)
        if len(spread) >= 2:
            labels[i] = 1 if (spread < 0.32).mean() >= 0.6 else 2 if (spread > 0.55).mean() >= 0.6 else 3
    return labels


def visible_bundles(chart: Chart, field: Field, profiles: Ridges) -> dict[str, np.ndarray]:
    """Follow measured photo ridges up to 6 mm each way. Neither end implies a needle hole."""
    seeds = profiles.xy[:0] if chart.color_pitch_mm is None else profiles.xy
    gray = cv2.cvtColor(chart.bgr, cv2.COLOR_BGR2GRAY).astype("f4") / 255
    image = cv2.GaussianBlur(gray, (5, 5), 0.65)
    # Reserve the transverse probe and smoothing footprint around missing samples.
    valid = cv2.erode(chart.valid.astype("f4"), np.ones((11, 11), "u1"), borderValue=0)
    x, y = np.rint(seeds).astype(int).T
    u, v = field.line[y, x].T
    theta = np.arctan2(v, u) / 2
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    parts = []
    for start in range(0, len(seeds), 2048):
        chunk = slice(start, start + 2048)
        line, seen, score, good = _follow(image, valid, seeds[chunk], unit[chunk])
        parts.append((line, seen, score, start + np.flatnonzero(good)))
    empty = (np.empty((0, 2, 2)), np.empty((0, 2), bool), np.empty(0), np.empty(0, int))
    line, seen, score, index = (np.concatenate(a) for a in zip(empty, *parts, strict=True))
    mm = (line - chart.origin) * [PITCH, -PITCH]
    group = field.labels[y[index], x[index]]
    keep = _distinct(mm, score, group)
    return {
        "xy_mm": mm[keep],
        "observed": seen[keep],
        "profile_index": index[keep],
        "contrast": score[keep],
        "group": group[keep],
        "arrangement": _arrangement(mm[keep], group[keep], seen[keep]),
    }
