import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.measure import label as same_value_labels

NAMES = (
    "R G B ExG ExR ExGR NGRDI GLI VARI Gray Brightness HueSin HueCos "
    "Saturation Value Mean Deviation Std Range Gradient Entropy"
).split()
CATEGORIES = ((0, 9), (9, 15), (15, 21))


def features(rgb, cfg):
    r, g, b = rgb
    v = rgb.max(axis=0)
    delta = v - rgb.min(axis=0)
    den = np.where(delta == 0, 1.0, delta)
    h = (
        np.where(
            delta == 0,
            0.0,
            np.where(
                v == r,
                ((g - b) / den) % 6,
                np.where(v == g, (b - r) / den + 2, (r - g) / den + 4),
            ),
        )
        * np.pi
        / 3
    )
    exg, exr = 2 * g - r - b, 1.4 * r - g
    vari = np.divide(
        g - r,
        g + r - b,
        out=np.zeros_like(r),
        where=np.abs(g + r - b) > cfg["cost_epsilon"],
    )
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    size = cfg["texture_pixels"]

    def avg(a):
        return ndi.uniform_filter(a, size=size, mode="nearest")

    mean = avg(gray)
    std = np.sqrt(np.maximum(avg(gray**2) - mean**2, 0.0))
    span = ndi.maximum_filter(gray, size, mode="nearest") - ndi.minimum_filter(
        gray, size, mode="nearest"
    )
    grad = np.hypot(*np.gradient(gray))
    bins = cfg["entropy_bins"]
    ix = np.minimum((gray * bins).astype(int), bins - 1)
    ent = np.zeros_like(gray)
    for k in range(bins):
        p = np.clip(avg((ix == k).astype(float)), 0.0, 1.0)
        ent -= p * np.log(np.maximum(p, cfg["cost_epsilon"]))
    return np.stack(
        [
            r,
            g,
            b,
            exg,
            exr,
            exg - exr,
            (g - r) / (g + r + cfg["cost_epsilon"]),
            exg / (2 * g + r + b + cfg["cost_epsilon"]),
            vari,
            gray,
            (r + g + b) / 3,
            np.sin(h),
            np.cos(h),
            delta / (v + cfg["cost_epsilon"]),
            v,
            mean,
            np.abs(gray - mean),
            std,
            span,
            grad,
            ent,
        ],
        axis=-1,
    ).reshape(-1, 21)


def core_stats(x, core, n, cfg):
    ids = np.flatnonzero(core)
    labs = core.ravel()[ids]
    count = np.bincount(labs, minlength=n + 1)
    mu = np.zeros((n + 1, x.shape[1]))
    np.add.at(mu, labs, x[ids])
    mu[1:] /= np.maximum(count[1:, None], 1)
    var = np.zeros_like(mu)
    np.add.at(var, labs, (x[ids] - mu[labs]) ** 2)
    local = np.sqrt(var / np.maximum(count[:, None], 1))
    s = np.maximum(
        np.maximum(local, cfg["scale_floor_factor"] * x[ids].std(axis=0)),
        cfg["cost_epsilon"],
    )
    return mu, s, count


def select(ids, mu, s, cfg):
    scores = np.zeros(len(NAMES))
    for a, b in combinations(ids, 2):
        scores += np.abs(mu[a] - mu[b]) / (s[a] + s[b] + cfg["cost_epsilon"])
    scores /= len(ids) * (len(ids) - 1) / 2
    chosen = [a + int(np.argmax(scores[a:b])) for a, b in CATEGORIES]
    return chosen


def canopy_graph(z, valid, wall, dx, dy, cfg):
    idx = np.arange(z.size).reshape(z.shape)
    edges = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = np.s_[: z.shape[0] - dr, max(0, -dc) : z.shape[1] - max(0, dc)]
        b = np.s_[dr:, max(0, dc) : z.shape[1] - max(0, -dc)]
        ok = valid[a] & valid[b]
        cost = math.hypot(dr * dy, dc * dx) + cfg["elevation_weight"] * np.abs(
            z[a][ok] - z[b][ok]
        )
        edges.append((idx[a][ok], idx[b][ok], cost))
    i, j, w = [np.concatenate(col) for col in zip(*edges)]
    mat = csr_matrix((w, (i, j)), shape=(z.size, z.size))
    both = (mat + mat.T).tocoo()
    # A boundary node may receive paths but has no outgoing edges.
    keep = ~wall.ravel()[both.row]
    return csr_matrix(
        (both.data[keep], (both.row[keep], both.col[keep])), shape=mat.shape
    )


def normalize(v, cfg):
    if not len(v):
        return v.copy()
    lo, hi = np.percentile(v, cfg["cost_percentiles"])
    scaled = (
        np.zeros_like(v)
        if hi - lo < cfg["cost_epsilon"]
        else np.clip((v - lo) / (hi - lo), 0, 1)
    )
    return scaled


def refine(raw, core, options, wall):
    cc = same_value_labels(np.where(wall, 0, raw), background=0, connectivity=2)
    anchored = np.zeros(int(cc.max()) + 1, bool)
    anchored[cc[core > 0]] = True
    anchored[0] = False
    out = np.where(anchored[cc], raw, 0)
    pending = set(map(int, np.flatnonzero((raw > 0) & (out == 0) & ~wall)))
    rows, cols = raw.shape
    while pending:
        updates = {}
        for i in pending:
            r, c = divmod(i, cols)
            near = set(out[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2].ravel())
            allowed = near.intersection(options[i])
            if allowed:
                updates[i] = min(allowed, key=lambda t: (options[i][t], t))
        if not updates:
            break
        for i, t in updates.items():
            out.flat[i] = t
        pending.difference_update(updates)
    updates = {}
    for i in np.flatnonzero(wall & (raw > 0)):
        r, c = divmod(int(i), cols)
        near = set(out[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2].ravel())
        allowed = near.intersection(options[i])
        if allowed:
            updates[i] = min(allowed, key=lambda t: (options[i][t], t))
    for i, t in updates.items():
        out.flat[i] = t
    if not np.array_equal(out[core > 0], core[core > 0]):
        raise RuntimeError("Core labels changed")
    return out


def assign(z, rgb, dx, dy, trees, patch, wall, result, cfg):
    count, unique, core, masks, ends = result
    if not np.isfinite(rgb).all():
        raise ValueError("Expected complete RGB coverage over the input grid")
    if rgb.min() < 0 or rgb.max() > 1 + cfg["cost_epsilon"]:
        raise ValueError("Invalid RGB range")
    if not core.any():
        raise ValueError("No stable cores")
    targets = defaultdict(list)
    for p in np.flatnonzero(count > 1):
        bits = ends[int(p)] if wall.flat[p] else masks[patch.flat[p]]
        while bits:
            targets[(bits & -bits).bit_length()].append(int(p))
            bits &= bits - 1
    feasible = defaultdict(dict)
    if targets:
        graph = canopy_graph(z, count > 0, wall, dx, dy, cfg)
        for t, ps in targets.items():
            dist = dijkstra(graph, directed=True, indices=int(trees[t]))
            for p, v in zip(ps, dist[ps]):
                if np.isfinite(v):
                    feasible[p][t] = float(v)
        del graph
    x = features(rgb, cfg)
    mu, scale, n = core_stats(x, core, len(trees), cfg)
    options = defaultdict(dict)
    raw = unique.copy()
    for p in np.flatnonzero((unique > 0) & wall):
        options[int(p)][int(unique.flat[p])] = 0.0
    cache, entries = {}, []
    for p, paths in feasible.items():
        ids = tuple(sorted(t for t in paths if n[t]))
        if not ids:
            continue
        # A single surviving label bypasses both percentile pools.
        if len(ids) == 1:
            options[p][ids[0]] = 0.0
            continue
        if ids not in cache:
            cache[ids] = select(ids, mu, scale, cfg)
        cols = cache[ids]
        for t in ids:
            v = (x[p, cols] - mu[t, cols]) / (scale[t, cols] + cfg["cost_epsilon"])
            entries.append((p, t, paths[t], float(np.sqrt(np.mean(v * v)))))
    a = normalize(np.array([e[2] for e in entries], dtype=float), cfg)
    b = normalize(np.array([e[3] for e in entries], dtype=float), cfg)
    alpha = cfg["path_weight"]
    for (p, t, _, _), value in zip(entries, alpha * a + (1 - alpha) * b):
        options[p][t] = float(value)
    for p, costs in options.items():
        raw.flat[p] = min(costs, key=lambda t: (costs[t], t))
    return refine(raw, core, options, wall)
