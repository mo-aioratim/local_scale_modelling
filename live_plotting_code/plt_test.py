#!/usr/bin/env python

import glob
import os
from pathlib import Path
import warnings

import iris

# ptsmth_live parses this operational-only setting as an integer on import.
os.environ.setdefault("MAX_LEAD_TIMES_PER_CYCLE", "1")
import ptsmth_live as operational

# Applied after the import so it takes precedence over ptsmth_live's filters;
# pool workers are forked, so they inherit it.
warnings.simplefilter("ignore", FutureWarning)


CUBE_PATTERN = (
    "/data/scratch/a.ioratimuba/local_scale_modelling/"
    "20251119T0000Z_Portsmouth_0p3km_RAL3P2_pvera*.pp"
)
LOCATION = "Portsmouth"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "plots" / "live_testing"


_plot_winds = operational.plot_winds


def plot_winds_with_progress(cube, u, v, **kwargs):
    """Run the operational plot_winds unchanged, reporting progress."""
    time_coord = cube.coord("time")
    ref = time_coord.units.num2date(cube.coord("forecast_reference_time").points[0])
    valid = time_coord.units.num2date(time_coord.points[0])
    lead = int((valid - ref).total_seconds() / 3600.0)
    result = _plot_winds(cube, u, v, **kwargs)
    status = "skipped (already exists)" if result is None else "done"
    print(f"{kwargs['diagnostic_name']} T+{lead:02d}: {status}", flush=True)
    return result


def main():
    cube_files = sorted(glob.glob(CUBE_PATTERN))
    if not cube_files:
        raise FileNotFoundError(f"No model cubes matched {CUBE_PATTERN}")

    stash_constraint = iris.AttributeConstraint(
        STASH=lambda stash: str(stash) in operational.STASH_CODES
    )
    cubes = iris.load(cube_files, stash_constraint)
    if len(cubes) == 0:
        raise ValueError(f"No wind cubes found in files matching {CUBE_PATTERN}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    operational.LOCATION = LOCATION
    operational.PARENT_IMAGE_DIR = str(OUTPUT_DIR)
    operational.centre_point = operational.LOCATIONS[LOCATION]
    operational.plot_winds = plot_winds_with_progress

    wind_cubes = operational.get_10m_cubes({"0p3km": cubes})
    wind_speed = wind_cubes["ws10m_0p3km"]
    operational.rotated_pole = wind_speed.coord_system().as_cartopy_projection()
    operational.transform = iris.coord_systems.GeogCS(
        iris.fileformats.pp.EARTH_RADIUS
    ).as_cartopy_projection()

    for zoom_toggle in (False, True):
        zoom_key = f"{LOCATION}_Zoom" if zoom_toggle else LOCATION
        plot_extent = operational.ZOOMS[zoom_key]

        for diagnostic in ("speed", "gust"):
            operational.multipool_plot_10m_winds(
                wind_cubes,
                speed_or_gust=diagnostic,
                plot_extent=plot_extent,
                is_zoomed=zoom_toggle,
            )


if __name__ == "__main__":
    main()
