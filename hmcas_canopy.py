import argparse
from pathlib import Path

import numpy as np

from boundary_detection import boundary
from competitive_assignment import assign
from pdag import contacts, discretize, graph
from propagation import terminal
from raster_io import FIELDS, validate, read_dsm, read_dom, write_results
from treetop import maxima, screen


def run(src, surface_path, dom, config, out):
    cfg = validate(config)
    z, valid, tr, crs, dx, dy = read_dsm(src, cfg)
    rgb = read_dom(dom, z.shape, tr, crs, cfg)
    surface, mask, transform, projection, _, _ = read_dsm(surface_path, cfg)
    if (
        projection != crs
        or not transform.almost_equals(tr, precision=cfg["grid_tolerance"])
        or not np.array_equal(mask, valid)
    ):
        raise ValueError("Expected a matching surface grid and valid DSM mask")
    level = discretize(surface, valid, cfg)
    peaks = maxima(surface, cfg)
    full = graph(level, surface, valid, contacts(valid))
    trees, members = screen(surface, peaks, *full, cfg)
    wall = boundary(z, valid, dx, dy, cfg)
    active = valid & ~wall
    inside = graph(level, surface, active, contacts(active))
    result = terminal(level, valid, wall, inside, members)
    crowns = assign(z, rgb, dx, dy, trees, inside[0], wall, result, cfg)
    write_results(
        Path(out), tr, crs, valid, surface, trees, wall, inside[0], result, crowns
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Segment individual tree crowns", allow_abbrev=False
    )
    for name in ("dsm", "surface", "dom", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, (kind, arity, meaning) in FIELDS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=kind,
            required=True,
            nargs=None if arity == 1 else arity,
            help=meaning,
        )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(
            args.dsm,
            args.surface,
            args.dom,
            {key: vars(args)[key] for key in FIELDS},
            args.out,
        )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
