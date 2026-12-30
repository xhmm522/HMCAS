import csv
import math

import numpy as np
import rasterio


# Each field defines its CLI type, arity and meaning. No experiment defaults.
FIELDS = {
    "step_m": (float, 1, "Layer interval in metres"),
    "radii_pixels": (int, 2, "Distinct circular radii in pixels"),
    "vertical_window_m": (float, 1, "Evaluation depth in metres"),
    "merge_depth_m": (float, 1, "Maximum merging depth in metres"),
    "overlap": (float, 1, "Minimum structural overlap"),
    "fine_sigma": (float, 1, "Fine boundary sigma in pixels"),
    "coarse_sigma": (float, 1, "Coarse boundary sigma in pixels"),
    "percentiles": (float, 2, "Response percentile bounds"),
    "support_size": (int, 1, "Boundary support window width"),
    "min_support": (float, 1, "Minimum spatial support fraction"),
    "min_pixels": (int, 1, "Minimum component area in pixels"),
    "epsilon": (float, 1, "Boundary numerical tolerance"),
    "min_weight": (float, 1, "Minimum valid convolution weight"),
    "merge_epsilon": (float, 1, "Screening tolerance"),
    "grid_tolerance": (float, 1, "Grid tolerance"),
    "texture_pixels": (int, 1, "Texture window width in pixels"),
    "entropy_bins": (int, 1, "Gray-level bin count"),
    "scale_floor_factor": (float, 1, "Feature scale floor multiplier"),
    "elevation_weight": (float, 1, "Elevation change coefficient"),
    "cost_percentiles": (float, 2, "Cost percentile bounds"),
    "path_weight": (float, 1, "Structural cost fraction"),
    "cost_epsilon": (float, 1, "Feature and cost tolerance"),
}


def validate(config):
    missing = sorted(FIELDS.keys() - config.keys())
    if missing:
        raise ValueError("Missing parameters: " + ", ".join(missing))
    if config.keys() - FIELDS.keys():
        raise ValueError(
            "Unexpected parameters: " + ", ".join(sorted(config.keys() - FIELDS.keys()))
        )
    cfg = dict(config)
    for key, (kind, arity, _) in FIELDS.items():
        values = [cfg[key]] if arity == 1 else cfg[key]
        if not isinstance(values, (tuple, list)) or len(values) != arity:
            raise ValueError(f"{key}: expected {arity} values")
        for value in values:
            if (
                type(value) not in (int, float)
                or (kind is int and type(value) is not int)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{key}: invalid numeric type or nonfinite value")
            if value < 0 or (
                value == 0
                and key
                not in {
                    "vertical_window_m",
                    "merge_depth_m",
                    "overlap",
                    "min_support",
                    "merge_epsilon",
                    "min_weight",
                    "percentiles",
                    "cost_percentiles",
                    "path_weight",
                    "elevation_weight",
                    "scale_floor_factor",
                }
            ):
                raise ValueError(f"{key}: invalid sign or zero")
    for key in ("texture_pixels", "support_size"):
        if cfg[key] % 2 != 1:
            raise ValueError(f"{key}: expected an odd width")
    for key in ("path_weight", "overlap", "min_support", "min_weight"):
        if cfg[key] > 1:
            raise ValueError(f"{key}: fraction exceeds unity")
    for key in ("percentiles", "cost_percentiles"):
        if not 0 <= cfg[key][0] < cfg[key][1] <= 100:
            raise ValueError(f"{key}: expected increasing percentile bounds")
    if cfg["fine_sigma"] >= cfg["coarse_sigma"]:
        raise ValueError("fine_sigma must be smaller than coarse_sigma")
    cfg["radii_pixels"] = sorted(cfg["radii_pixels"])
    if len(set(cfg["radii_pixels"])) != 2:
        raise ValueError("radii_pixels must be distinct")
    return cfg


def read_dom(path, shape, tr, crs, cfg):
    with rasterio.open(path) as ds:
        if (
            ds.count < 3
            or ds.shape != shape
            or ds.crs != crs
            or not ds.transform.almost_equals(tr, precision=cfg["grid_tolerance"])
        ):
            raise ValueError("Expected aligned RGB DOM")
        return ds.read([1, 2, 3], masked=True).astype(float).filled(np.nan)


def table(path, head, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head.split())
        w.writerows(rows)


def labels(m):
    while m:
        yield (m & -m).bit_length()
        m &= m - 1


def read_dsm(src, cfg):
    with rasterio.open(src) as ds:
        tr, crs = ds.transform, ds.crs
        z = ds.read(1, masked=True).astype("float64").filled(np.nan)
    valid = np.isfinite(z)
    dx, dy = np.hypot(tr.a, tr.d), np.hypot(tr.b, tr.e)
    if (
        not valid.any()
        or min(dx, dy) <= 0
        or abs(tr.a * tr.b + tr.d * tr.e) > cfg["grid_tolerance"] * dx * dy
    ):
        raise ValueError("Invalid grid")
    return z, valid, tr, crs, dx, dy


def write_results(out, tr, crs, valid, surface, trees, wall, patches, result, crowns):
    count, uid, core, masks, ends = result
    active = valid & ~wall
    out.mkdir(parents=True, exist_ok=False)

    def save(name, values, mask=valid):
        with rasterio.open(
            out / (name + ".tif"),
            "w",
            driver="GTiff",
            height=surface.shape[0],
            width=surface.shape[1],
            count=1,
            dtype="int32",
            nodata=-1,
            transform=tr,
            crs=crs,
            compress="deflate",
        ) as ds:
            ds.write(np.where(mask, values, -1).astype(np.int32), 1)

    tops = np.zeros(valid.shape, dtype=np.int32)
    for t, i in trees.items():
        tops.flat[i] = t
    save("crowns", crowns)
    save("treetops", tops, tops > 0)
    save("boundary", wall)
    save("patches", patches + 1, active)
    save("status", np.minimum(count, 2))
    save("source_count", count)
    save("core_id", core)
    save("single_source_id", uid)
    save("reachable", count > 0)
    save("contested", count >= 2)
    table(
        out / "treetops.csv",
        "tree_id row col x y elevation",
        (
            (
                t,
                *divmod(i, surface.shape[1]),
                *(tr * (i % surface.shape[1] + 0.5, i // surface.shape[1] + 0.5)),
                surface.flat[i],
            )
            for t, i in trees.items()
        ),
    )
    table(
        out / "patch_sources.csv",
        "patch_id tree_ids",
        ((i + 1, " ".join(map(str, labels(m)))) for i, m in enumerate(masks)),
    )
    table(
        out / "boundary_sources.csv",
        "row col tree_ids",
        (
            (*divmod(i, surface.shape[1]), " ".join(map(str, labels(m))))
            for i, m in ends.items()
        ),
    )
