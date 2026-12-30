from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter, label


def circular_footprint(radius_cells: int) -> np.ndarray:
    yy, xx = np.ogrid[
        -radius_cells : radius_cells + 1,
        -radius_cells : radius_cells + 1,
    ]
    return (xx * xx + yy * yy) <= radius_cells * radius_cells


def maxima(z, cfg):

    peaks = {}
    for radius in cfg["radii_pixels"]:
        zz = np.where(np.isfinite(z), z, -np.inf)
        mask = np.isfinite(z) & (
            zz
            == maximum_filter(
                zz, footprint=circular_footprint(radius), mode="constant", cval=-np.inf
            )
        )
        groups, n = label(mask, np.ones((3, 3)))
        ids = np.flatnonzero(mask)
        first = np.full(n + 1, z.size, dtype=int)
        np.minimum.at(first, groups.ravel()[ids], ids)
        for i in first[1:]:
            peaks[int(i)] = radius
    return peaks


def propagate(order, children, roots, height, window, eps):
    sources = [set() for _ in range(len(height))]
    for i, p in roots.items():
        sources[p].add(i)
    for p in order:
        if not sources[p]:
            continue
        for q in children.get(p, ()):
            sources[q].update(
                i for i in sources[p] if height[roots[i]] - height[q] <= window + eps
            )
    return sources


def screen(z, peaks, patch, height, area, order, full, cfg):
    eps = cfg["merge_epsilon"]

    roots = {i: int(patch.flat[i]) for i in peaks}
    reach = propagate(order, full, roots, height, cfg["vertical_window_m"], eps)
    total, shared, highest = defaultdict(float), defaultdict(float), {}
    for p in order:
        group = sorted(reach[p])
        for i in group:
            total[i] += area[p]
        for pair in combinations(group, 2):
            shared[pair] += area[p]
            highest.setdefault(pair, height[p])
    parent = {i: i for i in roots}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j), s in shared.items():
        depth = min(height[roots[i]], height[roots[j]]) - highest[i, j]
        sr = s / (total[i] + total[j] - s)
        merge = depth <= cfg["merge_depth_m"] + eps and sr >= cfg["overlap"] - eps
        if merge:
            parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in roots:
        groups[find(i)].append(i)
    reps = sorted(
        max(g, key=lambda i: (peaks[i], z.flat[i], -i)) for g in groups.values()
    )
    trees = dict(enumerate(reps, 1))
    lookup = {find(i): t for t, i in trees.items()}
    membership = {i: lookup[find(i)] for i in peaks}
    return trees, membership
