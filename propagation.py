import numpy as np

from pdag import contacts


def reach(g, seeds):
    patch, height, area, order, children = g
    masks = [0] * len(height)
    for i, t in seeds.items():
        u = patch.flat[i]
        if u >= 0:
            masks[u] |= 1 << (int(t) - 1)
    for u in order:
        for v in children.get(u, ()):
            masks[v] |= masks[u]
    c = np.zeros_like(patch, dtype=np.int32)
    core = np.zeros_like(c)
    ok = patch >= 0
    c[ok] = np.array([bin(x).count("1") for x in masks], np.int32)[patch[ok]]
    core[ok] = np.array(
        [x.bit_length() if x and not x & (x - 1) else 0 for x in masks], np.int32
    )[patch[ok]]
    return c, core, masks


def terminal(level, valid, wall, inside, seeds):

    count, core, masks = reach(inside, seeds)
    patch = inside[0].ravel()
    post = count.copy()
    unique = core.copy()
    ends = {int(k): 0 for k in np.flatnonzero(wall)}
    for k, t in seeds.items():
        if k in ends:
            ends[k] |= 1 << (int(t) - 1)
    a, b = contacts(valid)
    w = wall.ravel()
    lev = level.ravel()
    for i, j in ((a, b), (b, a)):
        take = (~w[i]) & w[j] & (lev[i] >= lev[j])
        for u, v in zip(i[take], j[take]):
            if patch[u] < 0:
                raise RuntimeError("Missing upstream patch")
            ends[int(v)] |= masks[patch[u]]
    for k, m in ends.items():
        post.flat[k] = bin(m).count("1")
        if post.flat[k] == 1:
            unique.flat[k] = m.bit_length()
    return post, unique, core, masks, ends
