"""Place straight spans, then seek uncovered interstices on a finer grid."""

import cv2
import numpy as np

from .model import ACCENT, BODY, FOLD, NARROW, PITCH, RADIUS_SCALE, Field, Stitches
from .orientation import distance, ramp
from .ridges import Ridges


def _sample(arr, xy):
    return np.concatenate(
        [
            cv2.remap(arr, part.astype("f4").reshape(-1, 1, 2), None, cv2.INTER_LINEAR)[:, 0]
            for part in np.array_split(xy, 1 + len(xy) // 30000)
        ]
    )


def _straight_paths(seeds, data: Field, length, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fix one axis per penetration pair. Turns shorten stitches, never bend them."""
    ix, iy = np.rint(seeds).astype(int).T
    field, family, color, edge = data.line, data.family, data.colors, data.edge
    anchor = color[iy, ix]
    source = family[iy, ix]
    local = _sample(field, seeds)
    angle = 0.5 * np.arctan2(local[:, 1], local[:, 0])
    e = np.column_stack((np.cos(angle), np.sin(angle)))
    # Average along the candidate, using the same layer at both ends.
    for delta in (-4, 4, -8, 8):
        point = seeds + e * delta
        u, v = np.rint(point).astype(int).T
        test = _sample(field, point)
        accept = (family[v, u] == source) & ((test * field[iy, ix]).sum(1) > 0.80)
        local[accept] += test[accept] * (0.34 if abs(delta) == 4 else 0.13)
    angle = 0.5 * np.arctan2(local[:, 1], local[:, 0]) + rng.normal(0, 0.006, len(ix))
    axis = np.column_stack((np.cos(angle), np.sin(angle))).astype("f4")
    double = np.column_stack((np.cos(2 * angle), np.sin(2 * angle)))
    # The two ends have staggered lengths. At the rim, an extra short
    # run may finish a straight stitch, but cannot follow the outline.
    overlap = rng.integers(3, 8, len(ix))
    limit = np.where(source == ACCENT, 25, np.where(source == NARROW, 21, 16))
    cosine = np.cos(2 * np.deg2rad(limit))
    count = []
    for sign in [-1, 1]:
        active = np.ones(len(ix), bool)
        covered = np.zeros(len(ix), "i4")
        lengths = rng.integers(*length, len(ix))
        lengths[source == ACCENT] = np.minimum(lengths[source == ACCENT], 10)
        steps = np.zeros(len(ix), "i4")
        previous = anchor
        before = edge[iy, ix]
        for k in range(1, length[1] + 5):
            at = seeds + axis * (sign * 1.08 * k)
            x, y = np.rint(at).astype(int).T
            target = family[y, x]
            under = ((source >= BODY) & (target == FOLD)) | ((source >= FOLD) & (target == ACCENT))
            # An occluding boundary often has mixed pixels. If the next few
            # samples enter the foreground, let the base color reach underneath.
            ax, ay = np.rint(at + axis * (sign * 3.24)).astype(int).T
            ahead = family[ay, ax]
            approach = (source >= BODY) & (target == source) & ((ahead == FOLD) | (ahead == ACCENT))
            covered += under
            under &= covered <= overlap
            active &= ((source == target) & (covered == 0)) | under
            if data.owner is not None:
                # A raised region stops at its own boundary. The lower one may tuck under.
                crossing = data.labels[y, x] != data.labels[iy, ix]
                active &= ~(crossing & ~under & (data.owner[y, x] == data.labels[iy, ix]))
            now = edge[y, x]
            finish = (now < before) & (now <= 4)
            active &= (k <= lengths) | under | finish | approach
            colors = color[y, x]
            drift = np.max(np.abs(colors - anchor), axis=1)
            jump = np.max(np.abs(colors - previous), axis=1)
            active &= (
                ((drift < 75) & (jump < 38))
                | under
                | (finish & (drift < 88))
                | (approach & (drift < 100))
            )
            fit = (_sample(field, at) * double).sum(1)
            active &= (
                (fit > cosine)
                | under
                | (finish & (fit > 0.4))
                | (approach & (fit > -0.05))
                | ((k < 4) & (fit > 0.51))
            )
            steps += active
            previous = colors
            before = now
        count.append(steps)
    return axis, count[0], count[1]


def _support_line(z, xy, position, path, count, ids, layer, rng):
    # Fit one straight line in height per strand. A long chord must not
    # inherit the waviness of the source height mesh or intersect the base.
    offsets = np.r_[0, np.cumsum(count)]
    height = _sample(z, xy)

    def average(a):
        return np.add.reduceat(a, offsets[:-1]) / count

    mean = average(height)
    along = position - average(position)[path]
    grade = average(along * (height - mean[path])) / (average(along**2) + 1.0e-8)
    grade = np.clip(grade, -0.055, 0.055)
    level = mean + rng.normal(0, 0.011, len(ids)) - layer * 0.023
    level += 0.115 * (ids == FOLD) + 0.13 * (ids == ACCENT)
    out = level[path] + grade[path] * along
    return out + np.maximum(0.12 - np.minimum.reduceat(out, offsets[:-1]), 0)[path]


def _lay(data, seeds, lengths, layer, rng, width_scale=None):
    axis, nl, nr = _straight_paths(seeds, data, lengths, rng)
    ix, iy = np.rint(seeds).astype(int).T
    ids = data.family[iy, ix]
    keep = nl + nr >= np.where((ids == ACCENT) | (ids == NARROW), 3, 5)
    if data.owner is not None and layer < 3:
        # Save short broad-surface spans for gaps that survived the long passes.
        keep &= (ids == ACCENT) | (ids == NARROW) | (nl + nr >= 7)
    if not keep.any():
        return None
    labels = data.labels[iy, ix][keep]
    ids = ids[keep]
    nl, nr = nl[keep], nr[keep]
    max_n = lengths[1] + 4
    k = np.arange(-max_n, max_n + 1)
    good = (k >= -nl[:, None]) & (k <= nr[:, None])
    ends = (k == -nl[:, None]) | (k == nr[:, None])
    # Retain both end points and samples at about 0.32 mm spacing.
    path, step = np.nonzero(good & ((k % 2 == 0) | ends))
    rows = np.flatnonzero(keep)[path]
    j = k[step]
    xy = seeds[rows] + axis[rows] * (j * 1.08)[:, None]
    count = np.bincount(path)
    offsets = np.r_[0, np.cumsum(count)]
    p = (j + nl[path]) / (nl + nr)[path]
    t = np.minimum(j + nl[path], nr[path] - j)
    # Soft tip insertion, with independent varying filament bundles.
    u, v = np.rint(xy).astype(int).T
    observed = data.family[v, u]
    folded = ids[path] == FOLD
    accent = ids[path] == ACCENT
    hidden = ((observed == FOLD) & ~folded) | ((observed == ACCENT) & ~accent)
    radius = 0.084 * np.clip(rng.lognormal(0, 0.215, len(ids)), 0.66, 1.54)
    if width_scale is not None:
        radius *= width_scale[iy[keep], ix[keep]]
    radius *= np.where(ids == ACCENT, 0.87, np.where(ids == NARROW, 1.07, 1.0))
    phase = rng.uniform(0, 2 * np.pi, len(ids))[path]
    swell = 1 + 0.055 * np.sin(2 * np.pi * p + phase) + 0.015 * np.sin(5 * np.pi * p + 2 * phase)
    tucked = (data.edge[v, u] <= 4.5) | folded | accent
    tip = np.where(tucked, 0.61, 0.39)
    taper = tip + (1 - tip) * ramp(t / np.where(tucked, 2.7, 4.3))
    widths = radius[path] * swell * taper
    levels = _support_line(data.surface, xy, j * 1.08 * PITCH, path, count, ids, layer, rng)
    points = np.column_stack(((xy - data.origin) * [PITCH, -PITCH], levels))
    # Ignore hidden samples when picking a color. Preserve the visible transition
    # per strand, with higher weight near the seed.
    weight = np.asarray((0.22 + 0.78 * np.exp(-0.005 * j * j)) * (~hidden), dtype="f4")
    denom = np.add.reduceat(weight, offsets[:-1])
    col = np.add.reduceat(data.colors[v, u] * weight[:, None], offsets[:-1], axis=0) / np.maximum(
        denom[:, None], 1.0e-5
    )
    return Stitches(labels, points, widths * RADIUS_SCALE, count, col), xy


def _deposit(footprint, xy, count, widths):
    """Rasterize the variable radius on a grid finer than the source texture."""
    index = np.arange(len(xy) - 1)
    valid = np.ones(len(index), bool)
    valid[np.cumsum(count)[:-1] - 1] = False
    index = index[valid]
    r = np.asarray(3 * widths / PITCH, dtype="f4")
    # At most 2.16 analysis pixels between control points.
    for fraction in np.linspace(0, 1, 8, dtype="f4"):
        x, y = np.rint(3 * ((1 - fraction) * xy[index] + fraction * xy[index + 1])).astype("i4").T
        radius = (1 - fraction) * r[index] + fraction * r[index + 1]
        np.maximum.at(footprint, (y, x), radius)


def _open_sites(footprint, group, budget, rng, priority=None):
    """Pick remaining holes, including narrow strips between texture pixel centers."""
    # At 3x there are only a few relevant offsets per strand. Compute the
    # local margin with small circular max filters, in subpixel units.
    # Only a 3-pixel filter plus a 1-pixel sampling halo can reach a site.
    y, x = np.nonzero(group)
    x0, y0 = 3 * x.min() - 4, 3 * y.min() - 4
    footprint = footprint[y0 : 3 * y.max() + 5, x0 : 3 * x.max() + 5]
    margin = footprint.copy()
    neighbor = np.empty_like(margin)
    for square in [1, 2, 4, 5, 8, 9, 10]:
        sz = int(np.sqrt(square))
        row, col = np.ogrid[-sz : sz + 1, -sz : sz + 1]
        kernel = np.asarray(row * row + col * col <= square, dtype="u1")
        cv2.dilate(footprint, kernel, dst=neighbor)
        neighbor -= np.float32(np.sqrt(square))
        np.maximum(margin, neighbor, out=margin)
    # One local candidate per analysis pixel, placed at its most exposed site.
    delta = np.array([(a, b) for a in range(-1, 2) for b in range(-1, 2)])
    samples = margin[3 * y[:, None] - y0 + delta[:, 1], 3 * x[:, None] - x0 + delta[:, 0]]
    choose = (samples + rng.uniform(-0.04, 0.04, samples.shape)).argmin(1)
    worst = samples[np.arange(len(y)), choose]
    scores = np.clip(0.46 - worst, 0, 2.5) ** 1.6
    # Prioritize enclosed gaps over missing coverage on the outside of the mask.
    scores[distance(group > 0)[y, x] <= 2] *= 0.25
    if priority is not None:
        scores *= priority[y, x]
    size = min(budget, np.count_nonzero(scores))
    if not size:
        return np.empty((0, 2), "f4")
    weights = scores.astype(np.float64)
    pick = rng.choice(len(y), size, replace=False, p=weights / weights.sum())
    return (np.column_stack((x[pick], y[pick])) + delta[choose[pick]] / 3).astype("f4")


def _density(field, profiles):
    """Estimate relative width and density only where resolved bundles support them."""
    x, y = np.rint(profiles.xy).astype(int).T
    shape = field.labels.shape
    weight = np.zeros(shape, "f4")
    weight[y, x] = np.minimum(profiles.contrast * 6, 1)
    support = cv2.GaussianBlur(weight, (0, 0), 2)

    def ratio(values):
        samples = np.zeros(shape, "f4")
        samples[y, x] = (values / np.median(values) - 1) * weight[y, x]
        smooth = cv2.GaussianBlur(samples, (0, 0), 2)
        return np.clip(smooth / np.maximum(support, 0.06), -0.4, 0.4)

    width = 1 + 0.32 * ratio(profiles.width_mm)
    density = (1 - ratio(profiles.spacing_mm)) * (1 + 2 * weight)
    return width, density


def _distribute(x, y, density, budget, rng):
    # Weighted draws without replacement. First cover distinct 4x4 cells, then
    # admit secondary sites. A smaller observed bundle pitch gets more seeds.
    keys = rng.exponential(size=len(x)) / density[y, x]
    cells = (y // 4) * density.shape[1] + x // 4
    rank = np.lexsort((keys, cells))
    extra = np.r_[False, np.diff(cells[rank]) == 0]
    keys[rank[extra]] += 1
    return np.argsort(keys)[:budget]


def trace(field: Field, profiles: Ridges | None = None) -> Stitches:
    """Use repeatable seed jitter and progressively shorter gap-filling passes."""
    random = np.random.default_rng(117)
    group = field.labels
    footprint = np.full((3 * group.shape[0], 3 * group.shape[1]), -4, "f4")
    y, x = np.where(group > 0)
    batches = []
    passes = [
        (0.060, (14, 31)),
        (0.022, (12, 23)),
        (0.0155, (10, 19)),
        (0.011, (9, 17)),
        (0.0063, (8, 16)),
    ]
    width = density = priority = None
    if profiles is not None:
        if len(profiles.xy):
            width, density = _density(field, profiles)
        else:
            density = np.ones(group.shape, "f4")
        # Prioritize internal seams. Silhouette pixels are often mixed with cloth.
        priority = 1 + 2.5 * (
            cv2.dilate(group, np.ones((7, 7), "u1")) != cv2.erode(group, np.ones((7, 7), "u1"))
        )
        priority[distance(group > 0) <= 2] = 0.32
        passes = [
            (0.053, (15, 31)),
            (0.022, (14, 25)),
            (0.016, (12, 22)),
            (0.012, (11, 20)),
            (0.009, (10, 18)),
            (0.006, (9, 17)),
        ]
    for i, (fraction, limits) in enumerate(passes):
        budget = min(len(y), max(1, round(fraction * len(y))))
        if i:
            seeds = _open_sites(footprint, group, budget, random, priority)
            if len(seeds) == 0:
                break
        else:
            pick = (
                random.choice(len(y), budget, replace=False)
                if density is None
                else _distribute(x, y, density, budget, random)
            )
            seeds = np.column_stack((x[pick], y[pick])) + random.uniform(-0.27, 0.27, (len(pick), 2))
        batch = _lay(field, seeds.astype("f4"), limits, i, random, width)
        if batch is None:
            continue
        strokes, xy = batch
        batches.append(strokes)
        if i < len(passes) - 1:
            _deposit(footprint, xy, strokes.lengths, strokes.widths)
    if not batches:
        raise ValueError("No supported straight stitches")
    return Stitches(
        *(np.concatenate([getattr(b, key) for b in batches]) for key in Stitches.__dataclass_fields__)
    )
