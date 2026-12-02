#!/data/apps/sss/environments/default-current/bin/python

# === Imports === #
import warnings
import csv
warnings.simplefilter('ignore', UserWarning)
import iris
import os
import glob
import pyproj
import multiprocessing

import numpy as np
import cartopy
import cartopy.crs as ccrs
import ascend.shape as ashp
import matplotlib.ticker as mticker
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import iris.plot as iplt
from iris.fileformats import pp
from collections.abc import Iterable
import itertools

from matplotlib.colors import BoundaryNorm, ListedColormap
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from iris.analysis.trajectory import interpolate
from os.path import getmtime, join
from datetime import datetime as dt
from pathlib import Path

mpl.use('Agg')

# === Constants === #

LOCATIONS = {'Portsmouth': (-1.11, 50.8)}

ZOOMS ={
        'Portsmouth'     : (-1.95, -0.65, 50.45, 51.0),
        'Portsmouth_Zoom': (-1.31, -0.91, 50.7, 50.9)
        }


STASH_CODES = ['m01s03i225',  # 10m u wind
               'm01s03i226',  # 10m v wind
               'm01s03i463', # 10m wind gust
               ]

LOCATION = os.environ.get('MODEL_LOCATION')
MODEL_CUBE_DIR = os.environ.get('DIR_LOCAL_MODEL_CUBES')
DATE_RUN = os.environ.get('DATE_RUN')
MAX_LEAD_TIMES_PER_CYCLE = int(os.environ.get('MAX_LEAD_TIMES_PER_CYCLE'))
PARENT_IMAGE_DIR = os.environ.get('DIR_OUTPUT_PLOTS')

NUM_OF_PROCESSORS = 5
PROJECTION = ccrs.Mercator()

FONTSIZE = 16

# ---------------------------------------------------------------------------
# Discrete, colour-vision-deficiency (CVD) safe colour scales
# (same approach as the Falklands post-processing)
# ---------------------------------------------------------------------------
# Continuous 'jet' made magnitude hard to judge and is not CVD safe. Binned
# viridis lets the eye count bands and stays legible under deuteranopia.
#
# Bin edges are in KNOTS (the cubes are converted to knots on load).
# Finer at the low end than the Falklands scale, since Portsmouth winds sit
# lower; 25 kt is kept as a bin edge so the colour step lands on it.
# WSPD_BINS_KT = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50]
WSPD_BINS_KT = [0, 5, 10, 15, 20, 25, 30, 35]
GUST_BINS_KT = [0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60]

# Thresholds drawn as emphasised (dashed white, dark halo) contour lines over
# the shading. Levels above the field maximum are simply not drawn.
WSPD_KEY_THRESHOLDS_KT = [25, 40, 50]


def _discrete_cmap_norm(bounds, base_name):
    """Build a (cmap, norm) pair that buckets data into the given bin edges."""
    n = len(bounds) - 1
    try:
        base = mpl.colormaps[base_name].resampled(n)      # matplotlib >= 3.6
    except Exception:
        base = plt.cm.get_cmap(base_name, n)              # older fallback
    colors = [base(i) for i in range(n)]
    cmap = ListedColormap(colors)
    # cmap.set_over(colors[-1]); cmap.set_under(colors[0])
    # Change over colour 01/12/26
    cmap.set_over('ivory'); cmap.set_under(colors[0])
    return cmap, BoundaryNorm(bounds, cmap.N)


WSPD_CMAP, WSPD_NORM = _discrete_cmap_norm(WSPD_BINS_KT, 'viridis')
GUST_CMAP, GUST_NORM = _discrete_cmap_norm(GUST_BINS_KT, 'viridis')

DISCRETE_SCALES = {
    'wspd' : (WSPD_CMAP, WSPD_NORM, 'max'),
    'gust' : (GUST_CMAP, GUST_NORM, 'max'),
}

# === Functions === #
def extract_region(cube: iris.cube.Cube, area: list | tuple | np.ndarray,
                   crs: cartopy.crs.CRS | None = None) -> iris.cube.Cube:
        """
        Extract a horizontal subregion.

        Arguments:
           area: an iterable of length 2 or 4, containing the (lon, lat)
                 for a single point, or (min_x, min_y, max_x, max_y) for
                 a rectangular region.

        Keyword Arguments:
            crs: the coordinate reference system of the `area` coordinates
                 provided. If None, :class:`~cartopy.crs.Geodetic` is assumed.
        """
        if crs is None:
            crs = iris.coord_systems.GeogCS(pp.EARTH_RADIUS).as_cartopy_crs()
        else:
            if not isinstance(crs, ccrs.CRS):
                msg = f"{crs} is not a valid coordinate reference system"
                raise TypeError(msg)

        cube_crs = cube.coord_system().as_cartopy_crs()
        if isinstance(area, Iterable) and not isinstance(area, str):
            if len(area) == 2:
                x_t, y_t = cube_crs.transform_point(area[0], area[1], crs)
                xt_min = xt_max = x_t
                yt_min = yt_max = y_t
            elif len(area) == 4:
                x_min, y_min, x_max, y_max = area
                points = np.array(list(itertools.product((x_min, x_max),
                                                         (y_min, y_max))))
                points_t = cube_crs.transform_points(crs, points[:, 0],
                                                     points[:, 1])[:, :2]
                xt_min = points_t[:, 0].min()
                xt_max = points_t[:, 0].max()
                yt_min = points_t[:, 1].min()
                yt_max = points_t[:, 1].max()
            else:
                msg = f"""area should have length 2 or 4, but instead
                          has length {len(area)}"""
                raise ValueError(msg)

            for coord in ("x", "y"):
                if not cube.coord(axis=coord).has_bounds():
                    cube.coord(axis=coord).guess_bounds()

            x_extent = iris.coords.CoordExtent(cube.coord(axis="x"),
                                               xt_min, xt_max)
            y_extent = iris.coords.CoordExtent(cube.coord(axis="y"),
                                               yt_min, yt_max)
            try:
                return cube.intersection(x_extent, y_extent)
            except:
                # if coordinate does not have a modulus
                x_name = cube.coord(axis="x").name()
                y_name = cube.coord(axis="y").name()
                coord_values = {x_name: lambda cell: x_extent.minimum <= cell <= x_extent.maximum,
                                y_name: lambda cell: y_extent.minimum <= cell <= y_extent.maximum}
                region_constraint = iris.Constraint(coord_values=coord_values)
                return cube.extract(region_constraint)
        else:
            msg = f"{area} is of type {type(area)} which is not iterable"
            raise TypeError(msg)

def check_which_lead_times_to_process(highest_res_cube_dir,
                                      output_plot_dir,
                                      datetime,
                                      max_lead_times_per_cycle):
    """
    The UM writes the 10m winds to the pvera stream in 12 h chunks
    (umnsaa_pvera000 = T+0-12, 012 = T+13-24, 024 = T+25-36). Return the lead
    of every chunk that has finished writing; plot_winds skips frames already
    on disk, so reloading an earlier chunk costs I/O but not duplicate plots.

    Processing stops once max_lead_times_per_cycle ZoomGusts frames exist.
    """

    cube_files = [f for f in os.listdir(highest_res_cube_dir)
                  if f.startswith('umnsaa_pvera') and f[-3:].isdigit()]
    print(cube_files)
    if not cube_files:
        print('DEBUG: No pvera cube files found yet.')
        return []

    valid_cube_files = []
    for cube in cube_files:
        full_fpath = join(highest_res_cube_dir, cube)
        delta_time_mins = (dt.now() - dt.fromtimestamp(getmtime(full_fpath))).total_seconds() / 60
        if delta_time_mins > 15:
            valid_cube_files.append(cube)
        else:
            print(f'DEBUG: Skipping {cube} - only {delta_time_mins:.1f} mins old')

    if not valid_cube_files:
        print('DEBUG: No cube files older than 15 minutes.')
        return []

    plots_done = [p for p in os.listdir(output_plot_dir)
                  if datetime in p and '_ZoomGusts_' in p]

    n_done = len(plots_done)
    print(f'DEBUG: {n_done}/{max_lead_times_per_cycle} ZoomGusts plots done for {datetime}')

    if n_done >= max_lead_times_per_cycle:
        print('DEBUG: All lead times already plotted.')
        return []

    lead_times = sorted({int(f[-3:]) for f in valid_cube_files})
    print(f'DEBUG: {max_lead_times_per_cycle - n_done} frames still to plot - loading chunks {lead_times}')
    return lead_times

def load_cubes(directory, DATE_RUN, lead_times):
    """Load only the 330m (0p3km) cubes for the requested lead times."""
    files_0p3km = []

    lead_times_str = [str(lead_time).rjust(3,'0') for lead_time in lead_times]

    stash_con = iris.AttributeConstraint(STASH=lambda s: str(s) in STASH_CODES)

    for lead_time in lead_times_str:
        for stream in ('vera',):          # 3.225/3.226/3.463 are only in pvera
            files_0p3km.extend(glob.glob('{}/{}/0p3km/umnsaa_p{}*{}'.format(directory, DATE_RUN, stream, lead_time)))

    cubes_0p3km = iris.load(files_0p3km, stash_con)

    print(cubes_0p3km)

    return cubes_0p3km

def get_10m_cubes(raw_cubes_cubes_dir):
    """Extract 10m wind cubes for the 330m (0p3km) model only."""
    out_cubes_dir = {}
    for resolution in ['0p3km']:
        # Raw Cubes
        u10m, v10m, gust = extract_10m_winds(raw_cubes_cubes_dir[resolution])
        u10m.convert_units('knots')
        v10m.convert_units('knots')
        gust.convert_units('knots')

        v10m = wind_regrid_no_surface_alt(v10m, u10m)

        # Calc wind speed
        ws10m = wind_speed(u10m, v10m)

        #regrid gust onto same grid as u
        gust = gust.regrid(u10m, iris.analysis.Linear())

        # 3.463 is a max over the preceding hour; iris puts the point mid-period
        # (T+0.5, 1.5, ...). Stamp it at the period end so it lines up with the
        # instantaneous hourly u/v and passes the on-the-hour filter.
        for name in ('time', 'forecast_period'):
            if gust.coords(name) and gust.coord(name).has_bounds():
                gust.coord(name).points = gust.coord(name).bounds[:, 1]

        # Get lat and lon points
        ws_10m_lons = ws10m.coord(axis='x').points
        ws_10m_lats = ws10m.coord(axis='y').points

        # Save to out dictionary
        out_cubes_dir[f'u10m_{resolution}'] = u10m
        out_cubes_dir[f'v10m_{resolution}'] = v10m
        out_cubes_dir[f'ws10m_{resolution}'] = ws10m
        out_cubes_dir[f'gust10m_{resolution}'] = gust
        out_cubes_dir[f'ws_10m_lons_{resolution}'] = ws_10m_lons
        out_cubes_dir[f'ws_10m_lats_{resolution}'] = ws_10m_lats

    # Make sure the cubes are not lazily loaded
    for key in out_cubes_dir.keys():
        try:
            out_cubes_dir[key].data
        except AttributeError:
            pass                         # coord point arrays, not cubes

    return out_cubes_dir

def extract_10m_winds(cube_list,
                      stash_codes  = ['m01s03i225', # u wind
                                      'm01s03i226', # v wind
                                      'm01s03i463'] # gust
                     ):
    '''
    Given a cube list, extract the 10m u, v, and gust wind cubes and return
    them as a list in that order.

    Arguments:
        cube_list: list of cubes to extract your cubes from
    '''
    wind_cubes = []
    for stash in stash_codes:
        stash_con = iris.AttributeConstraint(STASH=stash)
        try:
            cube = cube_list.extract_cube(stash_con)
        except iris.exceptions.ConstraintMismatchError:
            raise iris.exceptions.ConstraintMismatchError(f"stash code '{stash}' does not exist in cube list")

        wind_cubes.append(cube)

    return wind_cubes

# Wind Maths/Cube functions
def wind_speed(u, v):
    '''
    Calculates the wind speed form the u and v components of the wind

    Arguments:
        u: the u component
        v: the v component
    '''
    ws2 = u**2 + v**2
    ws = ws2 ** 0.5
    ws.standard_name = 'wind_speed'
    ws.units = u.units
    return ws

# TAKEN FROM LEGACY PLOTTING SCRIPT 'new_process.py'
# AS THE U10M AND V10M WINDS DON'T HAVE A SURFACE ALT COORD
def wind_regrid_no_surface_alt(src, grid):
    '''
    Regrid the `src` cube onto the grid defined by the `grid` cube.

    Arguments:
        src: the cube to be regridded
        grid: the cube defining the target grid

    Note:
        this function exists to deal with the presence of coordinates
        derived on load when orography is present in the file (i.e.
        altitude and surface_altitude).
    '''
    # remove the altitude and surface altitude coordinates
    for cube in [src, grid]:
        try:
            cube.remove_coord('surface_altitude')
        except iris.exceptions.CoordinateNotFoundError:
            pass
        for auxf in cube.aux_factories:
            try:
                cube.remove_aux_factory(auxf)
            except ValueError:
                pass

    # regrid
    src_regrid = src.regrid(grid, iris.analysis.Linear())

    return src_regrid

# Plotting
def plot_map(cube, **kwargs):
    '''
    Plots a map of the given field

    Arguments:
        cube: the cube containing the field to plot
    '''
    # get the current axis, or create one if necessary. Ensure it is
    # GeoAxes instance
    ax = kwargs.pop('axes', None)
    projection = kwargs.pop('projection', ccrs.PlateCarree())
    if ax is None:
        ax = plt.gca()
        iplt._replace_axes_with_cartopy_axes(projection)
        ax = plt.gca()

    # plot the given cube
    iplt.pcolormesh(cube, **kwargs)

    return ax

def style_axes(ax, centre, label_density=(26, 101)):
    '''
    Configure the look of an axis

    Arguments:
        ax: the axis to which the styling should be applied
        centre: the (lon, lat) specifying (approximately) the centre
                of the plot
    '''
    x, y = centre
    x = int(x)
    y = int(y)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='k', alpha=0.5,
                      linestyle='--')
    gl.xlabels_top = False
    gl.ylabels_left = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlocator = mticker.FixedLocator(np.linspace(x - 5, x + 5, label_density[0]))
    gl.ylocator = mticker.FixedLocator(np.linspace(y - 5, y + 5, label_density[1]))
    gl.xlabel_style = {'size': FONTSIZE, 'color': 'gray'}
    gl.ylabel_style = {'size': FONTSIZE, 'color': 'gray'}
    return ax

def _add_threshold_contours(cube_kt):
    """
    Emphasise the operationally significant thresholds as labelled contours.
    Dashed white with a dark halo so they cannot be mistaken for the
    coastline and stay legible over both ends of the colour scale.
    """
    try:
        cs = iplt.contour(cube_kt, levels=WSPD_KEY_THRESHOLDS_KT,
                          colors='white', linewidths=1.9, linestyles='--')
        halo = [pe.withStroke(linewidth=3.6, foreground='#111111')]
        try:
            cs.set_path_effects(halo)            # matplotlib >= 3.8
        except Exception:
            for col in getattr(cs, 'collections', []):
                col.set_path_effects(halo)
        lbls = plt.clabel(cs, fmt='%d kt', inline=True, fontsize=FONTSIZE)
        for lb in lbls:
            lb.set_color('white')
            lb.set_fontweight('bold')
            lb.set_path_effects([pe.withStroke(linewidth=2.8,
                                               foreground='#111111')])
    except Exception as exc_c:
        print(f'DEBUG [plot]: threshold contours skipped - {exc_c}')

def plot_winds(cube_0p3km, u_0p3km, v_0p3km,
               plot_extent=None,
               diagnostic_name="Winds", colorbar_label="knots",
               title="10m Wind Speed", bins='wspd'):
    '''
    Single-panel 330m map on a discrete (binned) colour scale.

    Arguments:
        cube_0p3km: the 0p3km model field (knots)
        u_0p3km: the 0p3km u wind
        v_0p3km: the 0p3km v wind

    Keyword arguments:
        diagnostic_name: the diagnostic name to be used in the filename
        bins: key into DISCRETE_SCALES ('wspd' or 'gust')
    '''
    if plot_extent is None:
        # if No plot extent is given, use the default extent of the unzoomed location
        plot_extent = ZOOMS[LOCATION]

    d_cmap, d_norm, cb_extend = DISCRETE_SCALES[bins]

    t_coord = cube_0p3km.coord('time')
    ref = t_coord.units.num2date(cube_0p3km.coord('forecast_reference_time').points[0])
    time_dt = t_coord.units.num2date(t_coord.points[0])
    t_plus = int((time_dt - ref).total_seconds() / 3600.0)
    save_name = ''.join([PARENT_IMAGE_DIR, '/', '{}_{}_{}_T+{}.png'.format(LOCATION, diagnostic_name,
                                                                ref.strftime('%Y%m%dT%H%MZ'),
                                                                str(t_plus).zfill(2))])
    if os.path.exists(save_name):
        return None
    fig = plt.figure(figsize=(10, 8))

    ax1 = fig.add_subplot(1, 1, 1, projection=PROJECTION)
    ax1.set_extent(plot_extent)
    mesh = iplt.pcolormesh(cube_0p3km, cmap=d_cmap, norm=d_norm)
    # _add_threshold_contours(cube_0p3km)
    plt.streamplot(cube_0p3km.coord(axis='x').points, cube_0p3km.coord(axis='y').points, u_0p3km.data, v_0p3km.data,
                    color='black', transform=rotated_pole, density=0.8)
    plt.plot(centre_point[0], centre_point[1], marker='o',
                markeredgewidth=3.5, markersize=9.0, markerfacecolor='red',
                markeredgecolor='white', transform=transform, zorder=10)
    style_axes(ax1, LOCATIONS[LOCATION])
    ax1.coastlines('10m')
    ax1.set_title('330m Research Model', fontsize=FONTSIZE)

    # colourbar - ticks on the bin edges so each colour band is labelled
    
    # fig.subplots_adjust(bottom=0.2)
    # cbar_ax = fig.add_axes([0.135, 0.1, 0.75, 0.05])
    # cb = fig.colorbar(mesh, cax=cbar_ax, orientation='horizontal',
    #                   extend=cb_extend, ticks=d_norm.boundaries)
    # cb.set_label(colorbar_label)
    
    # new colour bar 30-11-26 (hardcoded extend)
    fig.subplots_adjust(left=0.2, right=0.97)
    cbar_ax = fig.add_axes([0.05, 0.2, 0.03, 0.6])
    cb = fig.colorbar(mesh, cax=cbar_ax, orientation='vertical',
                  extend='max', ticks=d_norm.boundaries)
    cb.set_label(colorbar_label, fontsize=FONTSIZE)
    cb.ax.yaxis.set_label_position('left')
    cb.ax.yaxis.set_ticks_position('left')
    cb.ax.tick_params(labelsize=FONTSIZE)

    # plot title
    plt.suptitle('{}, {}'.format(title, time_dt.strftime('%d/%m/%Y %H:%M')), fontsize=FONTSIZE)
    plt.savefig(save_name, dpi=100, bbox_inches='tight')
    plt.close()
    return save_name

def _pool_error(exc):
    """apply_async discards worker exceptions unless an error_callback is given."""
    import traceback
    print(f'DEBUG [plot]: *** WORKER FAILED: {type(exc).__name__}: {exc}')
    try:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    except Exception:
        pass

# Multipool Plotting
def multipool_plot_10m_winds(cubes,
                             speed_or_gust,
                             plot_extent,
                             is_zoomed=False,
                             ):
    if speed_or_gust =='speed':
        cube_id = 'ws10m'
        diag_name = 'Winds'
        bins = 'wspd'
    elif speed_or_gust =='gust':
        cube_id = 'gust10m'
        diag_name = 'Gusts'
        bins = 'gust'
    else:
        raise ValueError(f"speed_or_gust value '{speed_or_gust}' invalid. Please set to either 'speed' or 'gust'")

    zoom_title = {True:'Zoom', False:''}

    pool = multiprocessing.Pool(processes=NUM_OF_PROCESSORS)
    files = []
    # Match by valid time: the gust has no T+0 frame, so a positional zip
    # would pair each gust with the previous hour's u/v.
    def _vt(c):
        return c.coord('time').units.num2date(c.coord('time').points[0])
    u_by_t = {_vt(c): c for c in cubes['u10m_0p3km'].slices_over('time')}
    v_by_t = {_vt(c): c for c in cubes['v10m_0p3km'].slices_over('time')}

    for field in cubes[f'{cube_id}_0p3km'].slices_over('time'):
        vt = _vt(field)
        if vt.minute == 0 and vt in u_by_t and vt in v_by_t:
            pool.apply_async(plot_winds, args=(field, u_by_t[vt], v_by_t[vt]),
                             kwds={"diagnostic_name": f'{zoom_title[is_zoomed]}{diag_name}',
                                   "colorbar_label": "knots",
                                   "title": ("10m Wind Gust (max over previous hour)" if speed_or_gust == 'gust'
                                             else "10m Wind Speed"),
                                   "bins": bins,
                                   'plot_extent': plot_extent},
                             callback=lambda res: files.append(res),
                             error_callback=_pool_error)
    pool.close()
    pool.join()


# === Main Script === #
if __name__ == "__main__":

    # Set Location of Domain
    centre_point = LOCATIONS[LOCATION]

    if os.path.isdir(PARENT_IMAGE_DIR)==False:
        os.makedirs(PARENT_IMAGE_DIR)

    # Check which lead times need processing
    cube_dir_0p3km = f'{MODEL_CUBE_DIR}/{DATE_RUN}/0p3km/'
    print(cube_dir_0p3km)
    lead_times = check_which_lead_times_to_process(highest_res_cube_dir = cube_dir_0p3km,
                                                output_plot_dir = PARENT_IMAGE_DIR,
                                                datetime = DATE_RUN,
                                                max_lead_times_per_cycle=MAX_LEAD_TIMES_PER_CYCLE)

    if len(lead_times) > 0:
        print(f'Plotting {lead_times}')
        print('Loading Cubes')
        cubes_0p3km = load_cubes(MODEL_CUBE_DIR, DATE_RUN, lead_times)
        cubes_dir = {'0p3km': cubes_0p3km}

        try:
            wind_cubes_10m = get_10m_cubes(cubes_dir)
        except iris.exceptions.ConstraintMismatchError as err:
            print(f'data cycle: {DATE_RUN}\nlead_times: {lead_times}'            \
                f'300m_cubes:\n{cubes_0p3km}'  \
                f'\nError Traceback:\n')
            raise err

        # Calculate transform onto rotated pole
        rotated_pole = wind_cubes_10m['ws10m_0p3km'].coord_system().as_cartopy_projection()
        transform = iris.coord_systems.GeogCS(iris.fileformats.pp.EARTH_RADIUS).as_cartopy_projection()

        ### Plotting
        for zoom_toggle in [False, True]:
            # Set Extent of plot based on zoom toggle
            if zoom_toggle:
                zoom_key = f'{LOCATION}_Zoom'
            else:
                zoom_key = LOCATION
            zoom = ZOOMS[zoom_key]

            # 10m Wind Speed
            print(f'Plotting 10m Winds. Zoom: {zoom_toggle}')
            multipool_plot_10m_winds(wind_cubes_10m,
                                        speed_or_gust='speed',
                                        plot_extent=zoom,
                                        is_zoomed=zoom_toggle
                                        )


            # 10m Wind Gust
            print(f'Plotting 10m Gusts. Zoom: {zoom_toggle}')
            multipool_plot_10m_winds(wind_cubes_10m,
                                        speed_or_gust='gust',
                                        plot_extent=zoom,
                                        is_zoomed=zoom_toggle
                                        )

    else:
        print('No New Files to Process. Waiting until next cycle')
        print(PARENT_IMAGE_DIR)
        print(DATE_RUN)
        print(MAX_LEAD_TIMES_PER_CYCLE)

    # create csv file, once all the forecast runs have finished
    image_names = f"{PARENT_IMAGE_DIR}/{LOCATION}*{DATE_RUN}*T+36.png"
    if len(glob.glob(image_names)) == 4:
        csv_name = f'{PARENT_IMAGE_DIR}/{LOCATION.lower()}_10m_wind_speeds_{DATE_RUN}.csv'
        if not Path(csv_name).exists():
            print(f'Creating csv file: {csv_name}')
            cubes_0p3km = load_cubes(MODEL_CUBE_DIR, DATE_RUN, (0, 12, 24))
            cubes_dir = {'0p3km': cubes_0p3km}
            wind_cubes_10m = get_10m_cubes(cubes_dir)

            #update tboyle
            ws10m_nearest = extract_region(wind_cubes_10m['ws10m_0p3km'],
                                           LOCATIONS[LOCATION])

            times = ws10m_nearest.coord('time').units.num2date(ws10m_nearest.coord('time').points)
            with open(csv_name, 'w') as f_open:
                writer = csv.writer(f_open)
                writer.writerow(('Year', 'Month', 'Day', 'Hour', '300m Speed (kts)'))
                for i, t in enumerate(times):
                    writer.writerow((t.year, t.month, t.day, t.hour,
                                     ws10m_nearest[i].data))