from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def discretize(surface, valid, cfg):
    level = np.zeros(surface.shape, np.int32)
    level[valid] = 1 + np.floor(
        (surface[valid] - np.nanmin(surface)) / cfg["step_m"]
    ).astype(np.int32)
    return level


def contacts(valid):
    idx = np.arange(valid.size).reshape(valid.shape)
    a, b = [], []
    for v, w in ((idx[:, :-1], idx[:, 1:]), (idx[:-1], idx[1:])):
        ok = valid.ravel()[v] & valid.ravel()[w]
        a.append(v[ok])
        b.append(w[ok])
    return np.concatenate(a), np.concatenate(b)


def graph(level, surface, active, pairs):
    a, b = pairs
    z = level.ravel()
    eq = z[a] == z[b]
    g = coo_matrix(
        (np.ones(int(eq.sum()), np.uint8), (a[eq], b[eq])), shape=(z.size, z.size)
    ).tocsr()
    _, comp = connected_components(g, directed=False)
    ids = np.flatnonzero(active)
    _, ix = np.unique(comp[ids], return_inverse=True)
    p = np.full(z.size, -1, dtype=np.int64)
    p[ids] = ix.ravel()
    n = int(ix.max()) + 1 if ids.size else 0
    a, b = a[~eq], b[~eq]
    up = z[a] > z[b]
    u, v = p[np.where(up, a, b)], p[np.where(up, b, a)]
    edges = np.unique(np.column_stack((u, v)), axis=0)
    children = defaultdict(list)
    for i, j in edges:
        children[i].append(j)

    heights = np.full(n, -np.inf)
    np.maximum.at(heights, p[ids], surface.ravel()[ids])
    area = np.bincount(p[ids], minlength=n)
    return p.reshape(level.shape), heights, area, np.argsort(-heights), children
