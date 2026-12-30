import numpy as np
from scipy import ndimage as ndi


SCHARR_X = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64) / 32.0
SCHARR_Y = SCHARR_X.T
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def scale01(x, mask, cfg):
    a, b = np.percentile(x[mask], cfg["percentiles"])
    if b <= a + cfg["epsilon"]:

        a, b = 0.0, np.max(x[mask])
    return np.clip((x - a) / max(b - a, cfg["epsilon"]), 0.0, 1.0)


def response(z, valid, sigma, dx, dy, cfg):
    def blur(x):
        return ndi.gaussian_filter(x, sigma, mode="constant", cval=0.0)

    w = blur(valid.astype(float))
    smooth = blur(np.where(valid, z, 0.0)) / np.maximum(w, cfg["epsilon"])

    support = valid & ndi.binary_erosion(w > cfg["min_weight"], np.ones((3, 3), bool))
    if not support.any():
        raise ValueError("Invalid DSM support")
    gx = ndi.convolve(smooth, SCHARR_X) / dx
    gy = ndi.convolve(smooth, SCHARR_Y) / dy
    if dx == dy:
        lap = ndi.convolve(smooth, LAPLACIAN_4) / dx**2
    else:
        lap = (
            ndi.convolve1d(smooth, [1.0, -2.0, 1.0], axis=1) / dx**2
            + ndi.convolve1d(smooth, [1.0, -2.0, 1.0], axis=0) / dy**2
        )
    grad = np.hypot(gx, gy)
    strength = np.sqrt(scale01(grad, support, cfg) * scale01(abs(lap), support, cfg))

    eps = max(cfg["epsilon"], cfg["epsilon"] * np.max(abs(smooth)) / min(dx, dy) ** 2)
    lap[abs(lap) <= eps] = 0.0
    return lap, strength, support


def outline(result):

    lap, amp, support = result
    neg = support & (lap < 0)
    pos = support & (lap > 0)
    edge = neg & ndi.binary_dilation(pos)

    zero = support & (lap == 0)
    for axis in (0, 1):
        out = np.moveaxis(edge, axis, 1)
        a = np.moveaxis(lap, axis, 1)
        ok = np.moveaxis(support, axis, 1)
        mid = np.moveaxis(zero, axis, 1)[:, 1:-1]
        out[:, 1:-1] |= mid & ok[:, :-2] & ok[:, 2:] & (a[:, :-2] * a[:, 2:] < 0)
    return edge, amp


def boundary(z, valid, dx, dy, cfg):
    fine, _ = outline(response(z, valid, cfg["fine_sigma"], dx, dy, cfg))
    coarse = response(z, valid, cfg["coarse_sigma"], dx, dy, cfg)
    lap, _, ok = coarse
    edge, amp = outline(coarse)
    size = cfg["support_size"]
    near = ndi.binary_dilation(fine, structure=np.ones((size, size), bool))
    components, count = ndi.label(edge, np.ones((3, 3), bool))
    n = np.bincount(components.ravel(), minlength=count + 1)
    hits = np.bincount(components[near & edge], minlength=count + 1)
    local = ndi.maximum_filter(amp, size=size)
    strong = np.bincount(components[edge & (local > 0)], minlength=count + 1)
    keep = (n >= cfg["min_pixels"]) & (hits >= cfg["min_support"] * n) & (strong > 0)
    keep[0] = False
    selected = keep[components]
    return (selected & (lap == 0)) | (
        ok & (lap > 0) & ndi.binary_dilation(selected & (lap < 0))
    )
