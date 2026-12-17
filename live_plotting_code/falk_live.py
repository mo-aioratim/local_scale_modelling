#!/data/apps/sss/environments/default-current/bin/python

# === Imports === #
import warnings
import csv
import io
import re
import fcntl
import shutil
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
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import iris.plot as iplt
from iris.fileformats import pp
from collections.abc import Iterable
import itertools

from scipy import signal
from scipy.ndimage import zoom as ndimage_zoom
from scipy.fftpack import fft2, ifft2
from datetime import datetime as dt

from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from iris.analysis.trajectory import interpolate
from os.path import getmtime, join
from pathlib import Path
from matplotlib.gridspec import GridSpec
import tephi

# Pillow is used only for the web-image compression step (PNG -> WebP).
# Imported defensively so the pipeline still runs if PIL is ever unavailable.
try:
    from PIL import Image as PILImage
    try:
        _WEBP_LANCZOS = PILImage.Resampling.LANCZOS   # Pillow >= 9.1
    except AttributeError:
        _WEBP_LANCZOS = PILImage.LANCZOS              # older Pillow
except Exception:
    PILImage = None
    _WEBP_LANCZOS = None

mpl.use('Agg')

# ---------------------------------------------------------------------------
# Plot font sizes (forecaster feedback: labels too small on the web page)
# Raised globally so every figure picks them up. Tune here, not per-plot.
# ---------------------------------------------------------------------------
PLOT_FONT_BASE = 13
FONTSIZE = 16  # Single-panel wind maps.
mpl.rcParams.update({
    'font.size'        : PLOT_FONT_BASE,
    'axes.titlesize'   : PLOT_FONT_BASE + 3,
    'axes.labelsize'   : PLOT_FONT_BASE + 1,
    'xtick.labelsize'  : PLOT_FONT_BASE,
    'ytick.labelsize'  : PLOT_FONT_BASE,
    'legend.fontsize'  : PLOT_FONT_BASE - 1,
    'figure.titlesize' : PLOT_FONT_BASE + 4,
})

from matplotlib.colors import BoundaryNorm, ListedColormap

# ---------------------------------------------------------------------------
# Discrete, colour-vision-deficiency (CVD) safe colour scales
# ---------------------------------------------------------------------------
# Forecaster feedback: continuous gradients make it hard to judge magnitude,
# and 'seismic' is unreadable for red-green colour blindness (the up/down sign
# of w becomes ambiguous). Discrete bins on a blue-orange/blue-red diverging
# scale keep the sign legible under deuteranopia AND let the eye count bands.
# Bonus: large flat colour regions compress far better as WebP.
#
# Bin edges are chosen in DISPLAY units (ft/min for w, knots for wind speed).
# Change these to whatever thresholds are operationally meaningful.
W_BINS_FPM   = [-1000, -600, -400, -200, -50, 50, 200, 400, 600, 1000]

# Shared wind-speed bins for maps and cross-sections.
WSPD_BINS_KT = [0, 10, 15, 20, 25, 30, 35, 40, 45]
GUST_BINS_KT = [0, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70]

# Thresholds drawn as emphasised contour lines over the wind-speed shading.
WSPD_KEY_THRESHOLDS_KT = [25, 40, 50]


def _discrete_cmap_norm(bounds, base_name, white_centre=False):
    """
    Build a (cmap, norm) pair that buckets data into the given bin edges.

    base_name   : any matplotlib colormap name; sampled at len(bounds)-1 steps
    white_centre: force the middle bin white (used for the near-zero w band so
                  'no significant vertical motion' reads as blank, not colour)
    """
    n = len(bounds) - 1
    try:
        base = mpl.colormaps[base_name].resampled(n)      # matplotlib >= 3.6
    except Exception:
        base = plt.cm.get_cmap(base_name, n)              # older fallback
    colors = [base(i) for i in range(n)]
    if white_centre and n % 2 == 1:
        colors[n // 2] = (1.0, 1.0, 1.0, 1.0)
    elif white_centre:
        colors[n // 2 - 1] = (1.0, 1.0, 1.0, 1.0)
    cmap = ListedColormap(colors)
    cmap.set_over(colors[-1]); cmap.set_under(colors[0])
    return cmap, BoundaryNorm(bounds, cmap.N)


# Vertical velocity: RdBu_r is CVD-safe (blue/red separate in the intact
# blue-yellow channel) unlike seismic. White centre bin = negligible motion.
W_CMAP,    W_NORM    = _discrete_cmap_norm(W_BINS_FPM,   'RdBu_r', white_centre=True)
# Wind speed / gusts: viridis is CVD-safe by design; binning adds readability.
WSPD_CMAP, WSPD_NORM = _discrete_cmap_norm(WSPD_BINS_KT, 'viridis')
GUST_CMAP, GUST_NORM = _discrete_cmap_norm(GUST_BINS_KT, 'viridis')
WSPD_CMAP.set_over('ivory')
GUST_CMAP.set_over('ivory')

# Map a 'kind' string to its (cmap, norm, colourbar extend mode).
DISCRETE_SCALES = {
    'w'    : (W_CMAP,    W_NORM,    'both'),
    'wspd' : (WSPD_CMAP, WSPD_NORM, 'max'),
    'gust' : (GUST_CMAP, GUST_NORM, 'max'),
}


def discrete_scale(kind):
    """Return (cmap, norm, extend) for a bin kind, or (None, None, 'max')."""
    return DISCRETE_SCALES.get(kind, (None, None, 'max'))

# ===========================================================================
# Unit conversion constants  (SI → aviation units)
# ===========================================================================
MS_TO_KT   = 1.94384    # m s-1  → knots
MS_TO_FPM  = 196.850    # m s-1  → feet per minute
M_TO_FT    = 3.28084    # metres → feet
PA_TO_HPA  = 0.01       # Pa     → hPa

# Tephigram vertical ceiling (feet and metres)
TEPHI_CEIL_FT = 8000.0
TEPHI_CEIL_M  = TEPHI_CEIL_FT / M_TO_FT   # ≈ 2438 m

# ---------------------------------------------------------------------------
# Tephigram fixed plot extent.
# tephi autoscales its axes to whatever profile it is handed, so every
# timestep came out a different shape/size (forecaster report: "extent sizings
# being different"). Pinning xylim makes every frame identical, which also
# stops the web-page slider jumping between frames.
# Format: [(bottom-left T, bottom-left theta), (top-right T, top-right theta)]
# in degrees C. Widen if a real profile ever runs off the edge - a warning is
# logged when that happens.
# ---------------------------------------------------------------------------
# NB: xylim corners are (T, theta) pairs that tephi converts to its native
# display coordinates via  x = ln(theta_K)*MA + T ,  y = ln(theta_K)*MA - T.
# Because y DECREASES as T increases, a naive "bottom-left (-40, 0),
# top-right (+40, 60)" gives y_TR < y_BL - an inverted, degenerate box that
# collapses the plot to a thin sliver (which is what produced the near-empty
# tephigrams). The corners below were derived by taking the physical window
# we want - pressure 1050 to 700 hPa (surface to ~10,000 ft) and temperature
# -25 to +25 C - converting its four corners to (x, y), taking the bounding
# box with a small margin, and inverting back to (T, theta):
#     T     = (x - y) / 2
#     theta = exp((x + y) / (2*MA)) - 273.15
# To widen the window, redo that derivation with a larger p/T range rather
# than editing these numbers by hand.
TEPHI_XYLIM = [(-26.9, -32.6), (26.9, 62.7)]

# Heights (ft) annotated against the temperature profile, and pressure levels
# (hPa) labelled, so forecasters can read off altitude as well as T/Td.
TEPHI_HEIGHT_LABELS_FT = [1000, 2000, 4000, 6000, 8000]

# ISA constants for pressure-from-height approximation
ISA_P0    = 101325.0    # Pa
ISA_T0    = 288.15      # K
ISA_L     = 0.0065      # K m-1  (tropospheric lapse rate)
ISA_G     = 9.80665     # m s-2
ISA_R     = 287.05      # J kg-1 K-1
ISA_EXP   = ISA_G / (ISA_R * ISA_L)   # ≈ 5.256
RD_CP     = 0.2854      # Rd / cp  (for theta → T conversion)

# Reference pressure for POTENTIAL TEMPERATURE. This is 1000 hPa by definition
# and is NOT the same as the ISA sea-level pressure (1013.25 hPa).
# Using ISA_P0 here made T come out ~1.1 K too cold at the surface, which
# pushed T below Td in near-saturated low levels and produced the
# "dewpoint higher than temperature" tephigrams reported by forecasters.
THETA_P0_HPA = 1000.0

# Magnus dewpoint formula coefficients
MAGNUS_A  = 17.67       # dimensionless
MAGNUS_B  = 243.5       # °C
MAGNUS_E0 = 6.112       # hPa  (saturation vapour pressure at 0 °C)

# Directory for rotor diagnostic CSV files
CSV_OUTPUT_DIR = '/home/users/defnwp/public_html/local_scale_modelling/falklands/falklands_csv_rotor_diag'

# Cumulative archive appended to every cycle. This is the file the offline
# tuning harness (tune_rotor_constants.py) reads: one row per (cycle, lead
# time), de-duplicated on (run_datetime, valid_time) so re-running a partial
# cycle updates rather than duplicates.
MASTER_CSV_NAME = 'rotor_diagnostics_master.csv'

# ---------------------------------------------------------------------------
# Web image compression (PNG -> WebP into the images3 root)
# ---------------------------------------------------------------------------
# The plotting task writes full PNGs into  <OUTPUT_PLOT_DIR>/<cycle>/  (images2).
# After plotting, each cycle directory is mirrored to WebP under the images3
# root, which is what the webpage now serves.  Downscaling is capped at
# WEBP_MAX_WIDTH; for these figures most of the saving is the format change,
# not the resize.  Text/line-heavy diagnostics (tephigrams, rotor / orography
# cards) are routed through a higher quality so labels stay crisp.
WEBP_MAX_WIDTH       = 1366   # cap width (px); lower only if map text blurs
WEBP_METHOD          = 4      # measured on a realistic binned frame: m0=11ms/18.5KiB,
                              # m4=43ms/12.5KiB, m6=57ms/11.9KiB. 4 is the knee.
WEBP_QUALITY_DEFAULT = 80     # lossy quality for the big gradient maps
WEBP_QUALITY_RULES   = (      # (case-insensitive filename token, quality)
    ('tephi',      90),
    ('rotor_risk', 90),
    ('orography',  90),
    ('mask',       90),
)

LOCATIONS = {'MPA': (-58.75, -51.9)}  # domain centre
PROJECTION = ccrs.PlateCarree()

# ---------------------------------------------------------------------------
# Plot context.
#
# plot_winds() and plot_vertical_slices() used to read parent_image_dir,
# location, zoom, rotated_pole, transform and airport as bare globals that are
# assigned ONLY inside `if __name__ == "__main__"`. That works when everything
# lives in one script - the functions resolve them in __main__ at call time -
# and it survives the multiprocessing fork because the workers inherit the
# parent's __main__. But it is exactly what would break if these functions
# were moved into an imported module: they would look for the names in the
# MODULE's namespace, not __main__, and raise NameError inside every pool
# worker. Holding them on a module-level object makes the functions
# self-contained and split-ready, and costs nothing today.
#
# Set once, in main(), before any plotting.
# ---------------------------------------------------------------------------
from types import SimpleNamespace

CTX = SimpleNamespace(
    image_dir    = None,   # per-cycle output directory for frames
    location     = 'MPA',  # key into LOCATIONS, and the filename prefix
    zoom         = None,   # (lon0, lon1, lat0, lat1) map extent
    rotated_pole = None,   # model grid CRS, for streamplot transforms
    transform    = None,   # PlateCarree-equivalent CRS for site overlays
    airport      = None,   # (lon, lat) cross-section origin
)

# ---------------------------------------------------------------------------
# Sites of interest, marked on every plan-view map.
# (lon, lat, label, marker)
#
# NOTE ON DOMAIN COVERAGE: Mount Alice (-60.598) and Byron Heights (-60.565)
# lie on WEST Falkland, roughly 0.6 deg west of the current plot extent
# (western edge -59.986).  They are defined here so that IF the plot extent
# (and the underlying 330m model domain) is ever widened, they appear with no
# further code change.  _add_site_overlay() silently skips any site outside
# the current axes extent and logs which ones it dropped.
# ---------------------------------------------------------------------------
SITES = {
    'MPA'    : (-58.4558,  -51.8214, 'MPA',          'o'),
    'STANLEY': (-57.7772,  -51.6858, 'Stanley',      'o'),
    'MTKENT' : (-58.1130,  -51.6735, 'Mt Kent',      '^'),
    'MTALICE': (-60.59833, -52.15389, 'Mt Alice',    '^'),
    'BYRON'  : (-60.56472, -51.42472, 'Byron Hts',   '^'),
}

# Sites that get a tabular 10m wind export (see save_site_winds_csv)
CSV_WIND_SITES = ('MPA', 'STANLEY')

# ---------------------------------------------------------------------------
# MPA runway overlay
# Runway 10/28: 2000 m, oriented east–west, centred on MPA threshold dot.
# Airport WGS84: lon = -58.4558, lat = -51.8214
# At lat 51.8°S: 1° longitude ≈ 111.32 × cos(51.82°) ≈ 68.9 km
# Half-runway = 1.0 km → Δlon ≈ 0.01452°
# ---------------------------------------------------------------------------
_MPA_LON = -58.4558
_MPA_LAT = -51.8214
_RUNWAY_HALF_DEG_LON = 1.0 / (111.32 * np.cos(np.radians(abs(_MPA_LAT))))  # ≈ 0.01452°

MPA_RUNWAY_W_LON = _MPA_LON - _RUNWAY_HALF_DEG_LON   # western threshold
MPA_RUNWAY_E_LON = _MPA_LON + _RUNWAY_HALF_DEG_LON   # eastern threshold

# ---------------------------------------------------------------------------
# Stashlist
# ---------------------------------------------------------------------------
STASH_CODES = [
               'm01s00i002',  # u wind on model levels
               'm01s00i003',  # v wind on model levels
               'm01s00i004',  # potential temperature on model levels
               'm01s00i010',  # specific humidity on theta levels
               'm01s00i150',  # w wind on model levels
               'm01s00i408',  # pressure on theta levels
               'm01s03i225',  # 10m u wind
               'm01s03i226',  # 10m v wind
               'm01s03i463',  # 10m gust
               ]

# ---------------------------------------------------------------------------
# Worker processes per pool.
#
# At 24-hourly cycling MODEL_RUNTIME was [0], so one plot task existed per
# cycle point. At 6-hourly it is [0,6,12,18] - four run hours - so four plot
# instances are created every 15 minutes. In practice only the one whose run
# has new data does real work; the rest hit the completion gate in
# check_which_lead_times_to_process and exit in seconds. 3 keeps the worst
# case sensible; raise it if the plot task is the bottleneck.
#
# Override at runtime with ROTOR_NUM_PROCS if the Cylc side is serialised and
# the full node is available again.
# ---------------------------------------------------------------------------
try:
    NUM_OF_PROCESSORS = max(1, int(os.environ.get('ROTOR_NUM_PROCS', '3')))
except ValueError:
    NUM_OF_PROCESSORS = 3

# Vertical-slice pool cap. The slice frames hold the most memory per
# worker, so they get their own ceiling independent of the map pools.
SLICE_PROCS_MAX = 3

# ---------------------------------------------------------------------------
# Rotor Risk Constants
# ---------------------------------------------------------------------------
WPC_THRESH = {'mod': 1.75, 'str': 2.5, 'sev': 3.0}

# Falklands placeholder — to be tuned against lidar observations
ROTOR_CRITTHRESH = {'dsthresh': 0.16470, 'wutiint': -0.12382, 'wutigrad': 0.02595}

# ---------------------------------------------------------------------------
# Gate thresholds for the HIGH/LOW conditional.
#
# These were previously hard-coded as bare numbers inside the conditional
# (5.0, 0.2, 0.3, 1.0), which meant the offline tuning harness had no way to
# know what the operational run actually used. They are named here, written
# into every CSV row as const_* columns, and referenced from the one place the
# verdict is computed - so tuning only ever changes numbers in this block.
#
# Current evidence from the archived cycles: the HIGH base rate is ~3.5%,
# wpc rarely clears WPC_THRESH['mod'], and w850wave frequently sits below
# W850WAVE_LO. On the present sample these gate thresholds therefore carry
# more tuning leverage than the orography-derived constants above.
# ---------------------------------------------------------------------------
MEANWSTR_MIN_MS   = 5.0    # minimum mean 10 m wind speed for any rotor risk
W850WAVE_LO       = 0.2    # wave signal above background needed at all
W850WAVE_HI       = 0.3    # strong wave signal: bypasses the shear test
MEANDSLOWNORM_MAX = 1.0    # low-frequency shear must not dominate

ROTOR_REF_HEIGHT = 1500.0

# UM writes orog = 0.0 over sea (NOT a negative value), so a threshold of
# -5.0 m selected every sea point as land and diluted every land-only mean.
# Anything at or above half a metre is land.
LAND_MASK_MIN_OROG_M = 0.5

GRIDSEP_KM    = 0.3
FILTCRIT_KM   = 30.0
BUTTER_ORDER  = 2
BUTTER_WN     = 2.0 * GRIDSEP_KM / FILTCRIT_KM

W_HEIGHT_MIN = 1000.0
W_HEIGHT_MAX = 10000.0

# Number of lead times a completed cycle should contain. The post-processing
# suite polls every 15 min and re-runs on whatever the model has written so
# far, so the rotor verdict is computed over a GROWING set of lead times.
# Because the verdict is a maximum over lead times ('HIGH' if any step is
# HIGH), it can only ever move LOW -> HIGH as the run fills in, which is why
# two forecasters looking at the same cycle at different times saw different
# answers. Everything downstream is now stamped with the coverage so a
# partial verdict is visibly provisional and never silently archived.
# ---------------------------------------------------------------------------
# Cycling frequency and forecast length. These are two SEPARATE things and
# only the second one determines how many frames a complete cycle contains.
#
# CYCLE_INTERVAL_HR is not used by the plotting logic at all. It is written
# into every CSV row because the offline tuning harness needs it: with
# 6-hourly cycling and a 48 h forecast, consecutive cycles overlap by 42 h,
# so a single valid time appears in up to 8 forecasts. Those 8 rows are
# strongly correlated (same synoptic situation, same model, only the
# initialisation differs), and pooling them all against lidar makes the
# effective sample roughly an eighth of the row count. Verification must be
# built from a non-overlapping series - see the note in tune_rotor_constants.
#
# FORECAST_LENGTH_HR must equal the number of HOURLY lead times the suite
# actually writes. CHECK THIS against a completed cycle directory before the
# first 6-hourly run: if it is wrong every cycle stays permanently
# ** PROVISIONAL **, force_worst never switches off, and
# check_which_lead_times_to_process can never reach its target count, so the
# task re-runs every 15 minutes forever.
# ---------------------------------------------------------------------------
CYCLE_INTERVAL_HR = 6        # hours between model runs (24 -> 6)

# FORECAST_LENGTH_HR: the number of HOURLY lead times a complete run contains.
#
# SINGLE SOURCE OF TRUTH is MAX_LEAD_TIMES_PER_CYCLE in rose-suite.conf, which
# flow.cylc exports into the plot task environment. flow.cylc ALSO used to pass
# it as `--max-lead-times-per-cycle=...` on the command line, but this script
# has no argparse and never imported sys, so that flag was silently discarded
# and the hard-coded value below was what actually applied. Editing the value
# in rose-suite.conf therefore had no effect at all. Reading the environment
# here closes that gap; the CLI flag has been removed from flow.cylc.
#
# Confirmed 48 for u-dw865/run59 by reading the fieldsfile directly:
# air_potential_temperature (48,60,500,500), T+01 = 2026-08-24 13:00,
# T+48 = 2026-08-26 12:00.
try:
    FORECAST_LENGTH_HR = int(os.environ.get('MAX_LEAD_TIMES_PER_CYCLE', '48'))
except ValueError:
    FORECAST_LENGTH_HR = 48
EXPECTED_LEAD_TIMES = FORECAST_LENGTH_HR

# ---------------------------------------------------------------------------
# Retention. 6-hourly cycling produces 4x the images and CSVs per day, so
# whatever retention window was acceptable before now fills four times as
# fast. Pruning is OFF by default - turn it on deliberately, and only after
# confirming the web page does not link back further than RETAIN_CYCLES.
# Only directories whose names match the cycle stamp pattern are ever
# touched; anything else in the images root is left alone.
# ---------------------------------------------------------------------------
PRUNE_OLD_CYCLES = False
RETAIN_CYCLES    = 28        # 28 cycles = 7 days at 6-hourly

# ---------------------------------------------------------------------------
# Flow-direction gate  (Silkstone 2011, "Nick's basic rotor thought process")
# ---------------------------------------------------------------------------
# Wickham Heights runs roughly E-W across East Falkland along latitude ~-51.70,
# and MPA sits ~12 km SOUTH of that axis. For an E-W ridge the cross-ridge
# component is the N-S component, so only flow with a substantial NORTHERLY
# component puts the lee - and therefore the rotors - over MPA.
#
# Southerly flow of the same strength generates equally strong waves (the
# cross-ridge fraction of a 180 deg flow is 1.00), but NORTH of the ridge
# where they do not affect MPA. The domain-wide diagnostic could not tell the
# two apart, which is why HIGH was being flagged in southerly flow.
#
# Silkstone's operational sector is 310-040 (cross-ridge fraction >= 0.64).
# Set ROTOR_APPLY_DIR_GATE = False to recover the previous behaviour.
ROTOR_APPLY_DIR_GATE = True
WICKHAM_RIDGE_LAT    = -51.7167        # 51 deg 43' S
WICKHAM_RIDGE_LON    = -58.6833        # 58 deg 41' W
ROTOR_DIR_SECTOR     = (310.0, 40.0)   # degrees FROM, wrapping through north
ROTOR_DIR_LEVEL_FT   = 2000.0          # ridge-top level for the gate
ROTOR_DIR_MIN_KT     = 20.0            # minimum ridge-top wind speed

# ---------------------------------------------------------------------------
# Secondary rotor-TYPE estimate. This is deliberately NOT the headline
# verdict - OpMets act on HIGH/LOW, not on the type - so it is reported as a
# supporting line only. Branches of the flow chart that need synoptic
# judgement (anticyclonic curvature, approaching warm front) cannot be
# evaluated from the model alone, so those paths return 'Indeterminate'
# rather than guessing.
# ---------------------------------------------------------------------------
INVERSION_MAX_FT         = 4000.0   # "model inversion BLW 4000 FT"
INVERSION_STRONG_MAX_FT  = 2500.0   # "strong >2 C inversion BLW 2500 FT"
INVERSION_STRONG_DELTA_C = 2.0
TYPE2_WIND_KT            = (25.0, 35.0)    # "flow around 25-35 KT"
TYPE2_DIR_SECTOR         = (350.0, 20.0)   # "and 350-020 deg"

# ---------------------------------------------------------------------------
# Lee-side sub-domain (Sheridan): the full domain contains ground both north
# and south of Wickham Heights, so a wave anywhere in it counts equally. For
# MPA only the SOUTHERN lee matters. This box runs from the ridge axis to
# ~44 km south of it and ~76 km across, i.e. ~12% of the domain area, with
# MPA 13 km inside the northern edge.
#
# IMPORTANT: the orography-derived constants (dsthresh, wutiint, wutigrad)
# were derived over the FULL domain, so they are not strictly valid over a
# sub-area. The lee-box predictors are therefore computed and REPORTED
# alongside the operational full-domain verdict, not substituted for it.
# Once enough cycles have been archived to compare the two, re-derive the
# constants over this box and flip ROTOR_VERDICT_FROM_LEE_AREA to True.
# ---------------------------------------------------------------------------
ROTOR_REPORT_LEE_AREA     = True     # compute + archive the lee-box variant
ROTOR_VERDICT_FROM_LEE_AREA = False  # keep the operational verdict full-domain
LEE_BOX_LON = (-59.00, -57.90)
LEE_BOX_LAT = (-52.10, -51.70)       # north edge == ridge axis


# ===========================================================================
# ISA pressure from height (metres ASL)
# ===========================================================================

def isa_pressure_hpa(height_m):
    """Return approximate ISA pressure (hPa) for an array of heights in metres."""
    height_m = np.asarray(height_m, dtype=float)
    p_pa = ISA_P0 * np.where(
        height_m < 11000.0,
        (1.0 - ISA_L * height_m / ISA_T0) ** ISA_EXP,
        0.22336 * np.exp(-ISA_G * (height_m - 11000.0) / (ISA_R * 216.65))
    )
    return p_pa * PA_TO_HPA


# ===========================================================================
# Dewpoint from specific humidity (Magnus)
# ===========================================================================

def dewpoint_from_q_magnus(q_kg_per_kg, p_hpa):
    """
    Compute dewpoint temperature (°C) from specific humidity and pressure
    using the Magnus formula.
    """
    q   = np.asarray(q_kg_per_kg, dtype=float)
    p   = np.asarray(p_hpa,       dtype=float)
    w   = np.where(q > 0.0, q / (1.0 - q), np.nan)
    e   = (w * p) / (0.622 + w)
    e   = np.where(e > 1e-6, e, np.nan)
    ln_term = np.log(e / MAGNUS_E0)
    Td      = MAGNUS_B * ln_term / (MAGNUS_A - ln_term)
    return Td


# ===========================================================================
# Web image compression (PNG -> WebP)
# ===========================================================================

def _webp_quality_for(filename):
    """Return the WebP quality to use for a given output filename."""
    name = filename.lower()
    for token, q in WEBP_QUALITY_RULES:
        if token in name:
            return q
    return WEBP_QUALITY_DEFAULT


def savefig_webp(fig, out_path, dpi=100, **savefig_kwargs):
    """
    Render a matplotlib figure straight to a compressed WebP file.

    The figure is rasterised into an in-memory PNG buffer, converted to RGB,
    optionally downscaled to WEBP_MAX_WIDTH, and written as WebP.  No PNG is
    ever written to disk, so the served directory contains exactly one
    (compressed) copy of every frame and needs no clean-up pass.

    Falls back to writing a plain PNG alongside if Pillow is unavailable, so
    the pipeline degrades rather than failing outright.
    """
    if PILImage is None:
        png_path = os.path.splitext(out_path)[0] + '.png'
        fig.savefig(png_path, dpi=dpi, **savefig_kwargs)
        print(f'DEBUG [webp]: PIL unavailable - wrote PNG instead: {png_path}')
        return png_path

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, **savefig_kwargs)
    buf.seek(0)

    q = _webp_quality_for(os.path.basename(out_path))
    try:
        with PILImage.open(buf) as im:
            im = im.convert('RGB')             # drop alpha; plots are opaque
            if im.width > WEBP_MAX_WIDTH:
                new_h = round(im.height * WEBP_MAX_WIDTH / im.width)
                im = im.resize((WEBP_MAX_WIDTH, new_h), _WEBP_LANCZOS)
            tmp = out_path + '.tmp'            # temp + replace = atomic-ish
            im.save(tmp, 'WEBP', quality=q, method=WEBP_METHOD)
            os.replace(tmp, out_path)
    finally:
        buf.close()

    return out_path


# ===========================================================================
# CSV diagnostic export
# ===========================================================================

def _fmt(seq, spec):
    """Format the first element of seq, or '' if missing / non-finite."""
    try:
        v = float(seq[0])
    except Exception:
        return ''
    return format(v, spec) if np.isfinite(v) else ''


def _get_i(diagnostics, key, i, default=''):
    """Element i of a diagnostics list, or a default if absent/short."""
    seq = diagnostics.get(key, [])
    return seq[i] if i < len(seq) else default


# Column order for both the per-cycle CSV and the cumulative master file.
# Grouped so that a pandas read gives: identity | coverage | constants |
# predictors | gate outcomes | supporting | verdicts.
CSV_FIELDNAMES = [
    # Identification. valid_time_iso is the merge key against lidar files -
    # keep it strictly ISO 8601 UTC with no 'Z' suffix so pd.to_datetime()
    # parses it without a format string.
    'run_datetime', 'run_datetime_iso', 'valid_time', 'valid_time_iso',
    'lead_time_h', 'location',
    # Coverage: EXCLUDE rows with cycle_complete == False from any tuning
    # or verification, otherwise partial cycles bias the sample.
    'n_lead_times_available', 'n_lead_times_expected', 'cycle_complete',
    # Cycling geometry. const_cycle_interval_hr is what the harness filters on
    # to build a non-overlapping verification series: taking only rows with
    # 1 <= lead_time_h <= const_cycle_interval_hr gives exactly one row per
    # valid hour, from the freshest forecast that covers it.
    'const_cycle_interval_hr', 'const_forecast_length_hr',
    # Thresholds / constants in use
    'const_dsthresh', 'const_wutiint', 'const_wutigrad',
    'const_wpc_mod', 'const_wpc_str', 'const_wpc_sev',
    'const_w850wave_rotor_lo', 'const_w850wave_rotor_hi',
    'const_meandslownorm_max',
    'const_meanwstr_min_ms', 'const_rotor_ref_height_m',
    'const_w_height_min_m', 'const_w_height_max_m',
    'const_filtcrit_km', 'const_gridsep_km',
    'const_land_mask_min_orog_m', 'n_land_points',
    # Raw diagnostics (SI)
    'meanwstr_ms', 'meanwdir_deg',
    'wpc_ms', 'wpc90_ms', 'maxw_ms', 'w850_ms', 'w850wave_ms',
    'meands', 'meandsfilt', 'meandslow', 'meandslownorm',
    # Individual gate outcomes (1/0). These are what the offline harness
    # re-derives thresholds against: with the raw predictors AND the gate
    # results in the same row you can reproduce the operational verdict
    # exactly, then vary one gate at a time without re-running the model.
    'gate_dir', 'gate_meanwstr', 'gate_wave',
    'gate_w850wave_lo', 'gate_ds', 'gate_lownorm', 'gate_w850wave_hi',
    # Ridge-top flow gate (Silkstone sector) and secondary type estimate
    'ridgetop_spd_kt', 'ridgetop_dir_deg', 'dir_in_sector',
    'const_dir_sector_lo', 'const_dir_sector_hi', 'const_dir_min_kt',
    'const_dir_gate_applied',
    'inversion_delta_c', 'inversion_base_ft', 'rotor_type_estimate',
    # Lee-area (MPA southern lee box) variant - reported for comparison.
    # Constants are NOT yet re-derived for this area; see LEE_BOX_* notes.
    'wpc_lee_ms', 'w850wave_lee_ms', 'meands_lee', 'meandslownorm_lee',
    'rotor_lee', 'const_lee_box_lon', 'const_lee_box_lat',
    # Moisture diagnostics
    'mean_dewpoint_c',
    'mean_rh_pct',
    # Diagnostics in aviation units
    'meanwstr_kt', 'wpc_fpm', 'maxw_fpm', 'w850_fpm', 'w850wave_fpm',
    # Classifications
    'wave', 'wave_severity', 'rotor',
]


def build_rotor_diagnostic_rows(diagnostics, run_datetime_str, location='MPA'):
    """
    Turn the per-timestep diagnostics dict into a list of CSV row dicts.

    Split out from the writer so the same rows can be written to the per-cycle
    file AND appended to the cumulative master without recomputing anything.
    """
    n_times    = len(diagnostics['valid_times'])
    lead_hours = diagnostics.get('lead_times', [''] * n_times)

    try:
        run_iso = dt.strptime(run_datetime_str, '%Y%m%dT%H%MZ').isoformat()
    except Exception:
        run_iso = run_datetime_str

    rows = []
    for i in range(n_times):
        w850_ms  = diagnostics['w850'][i]
        wstr_ms  = diagnostics['meanwstr'][i]
        wpc_ms   = diagnostics['wpc'][i]
        maxw_ms  = diagnostics['maxw'][i]
        w850wave = (w850_ms
                    - ROTOR_CRITTHRESH['wutiint']
                    - ROTOR_CRITTHRESH['wutigrad'] * wstr_ms)

        mean_td = diagnostics.get('mean_dewpoint_c', [float('nan')] * n_times)[i]
        mean_rh = diagnostics.get('mean_rh_pct',     [float('nan')] * n_times)[i]

        rows.append({
            'run_datetime'              : run_datetime_str,
            'run_datetime_iso'          : run_iso,
            'valid_time'                : diagnostics['valid_times'][i],
            'valid_time_iso'            : _get_i(diagnostics, 'valid_times_iso', i),
            'lead_time_h'               : lead_hours[i],
            'location'                  : location,
            'n_lead_times_available'    : diagnostics.get('n_lead_times', ''),
            'n_lead_times_expected'     : EXPECTED_LEAD_TIMES,
            'cycle_complete'            : diagnostics.get('cycle_complete', ''),
            'const_cycle_interval_hr'   : CYCLE_INTERVAL_HR,
            'const_forecast_length_hr'  : FORECAST_LENGTH_HR,
            'const_dsthresh'            : ROTOR_CRITTHRESH['dsthresh'],
            'const_wutiint'             : ROTOR_CRITTHRESH['wutiint'],
            'const_wutigrad'            : ROTOR_CRITTHRESH['wutigrad'],
            'const_wpc_mod'             : WPC_THRESH['mod'],
            'const_wpc_str'             : WPC_THRESH['str'],
            'const_wpc_sev'             : WPC_THRESH['sev'],
            'const_w850wave_rotor_lo'   : W850WAVE_LO,
            'const_w850wave_rotor_hi'   : W850WAVE_HI,
            'const_meandslownorm_max'   : MEANDSLOWNORM_MAX,
            'const_meanwstr_min_ms'     : MEANWSTR_MIN_MS,
            'const_rotor_ref_height_m'  : ROTOR_REF_HEIGHT,
            'const_w_height_min_m'      : W_HEIGHT_MIN,
            'const_w_height_max_m'      : W_HEIGHT_MAX,
            'const_filtcrit_km'         : FILTCRIT_KM,
            'const_gridsep_km'          : GRIDSEP_KM,
            'const_land_mask_min_orog_m': LAND_MASK_MIN_OROG_M,
            'n_land_points'             : diagnostics.get('n_land_points', ''),
            'meanwstr_ms'               : f'{wstr_ms:.4f}',
            'meanwdir_deg'              : _fmt(diagnostics.get('meanwdir_deg', [])[i:i+1], '.0f'),
            'wpc_ms'                    : f'{wpc_ms:.4f}',
            'wpc90_ms'                  : _fmt(diagnostics.get('wpc90', [])[i:i+1], '.4f'),
            'maxw_ms'                   : f'{maxw_ms:.4f}',
            'w850_ms'                   : f'{w850_ms:.4f}',
            'w850wave_ms'               : f'{w850wave:.4f}',
            'meands'                    : f'{diagnostics["meands"][i]:.4f}',
            'meandsfilt'                : _fmt(diagnostics.get('meandsfilt', [])[i:i+1], '.4f'),
            'meandslow'                 : _fmt(diagnostics.get('meandslow', [])[i:i+1], '.4f'),
            'meandslownorm'             : f'{diagnostics["meandslownorm"][i]:.4f}',
            'gate_dir'                  : _get_i(diagnostics, 'gate_dir', i),
            'gate_meanwstr'             : _get_i(diagnostics, 'gate_meanwstr', i),
            'gate_wave'                 : _get_i(diagnostics, 'gate_wave', i),
            'gate_w850wave_lo'          : _get_i(diagnostics, 'gate_w850wave_lo', i),
            'gate_ds'                   : _get_i(diagnostics, 'gate_ds', i),
            'gate_lownorm'              : _get_i(diagnostics, 'gate_lownorm', i),
            'gate_w850wave_hi'          : _get_i(diagnostics, 'gate_w850wave_hi', i),
            'ridgetop_spd_kt'           : _fmt(diagnostics.get('spd2k_kt',  [])[i:i+1], '.1f'),
            'ridgetop_dir_deg'          : _fmt(diagnostics.get('dir2k_deg', [])[i:i+1], '.0f'),
            'dir_in_sector'             : _get_i(diagnostics, 'dir_in_sector', i),
            'const_dir_sector_lo'       : ROTOR_DIR_SECTOR[0],
            'const_dir_sector_hi'       : ROTOR_DIR_SECTOR[1],
            'const_dir_min_kt'          : ROTOR_DIR_MIN_KT,
            'const_dir_gate_applied'    : int(ROTOR_APPLY_DIR_GATE),
            'inversion_delta_c'         : _fmt([diagnostics.get('inv_delta_c', float('nan'))], '.2f'),
            'inversion_base_ft'         : _fmt([diagnostics.get('inv_base_ft', float('nan'))], '.0f'),
            'rotor_type_estimate'       : diagnostics.get('rotor_type', ''),
            'wpc_lee_ms'                : _fmt(diagnostics.get('wpc_lee', [])[i:i+1], '.4f'),
            'w850wave_lee_ms'           : _fmt(diagnostics.get('w850wave_lee', [])[i:i+1], '.4f'),
            'meands_lee'                : _fmt(diagnostics.get('meands_lee', [])[i:i+1], '.4f'),
            'meandslownorm_lee'         : _fmt(diagnostics.get('meandslownorm_lee', [])[i:i+1], '.4f'),
            'rotor_lee'                 : _get_i(diagnostics, 'rotor_lee', i),
            'const_lee_box_lon'         : f'{LEE_BOX_LON[0]}:{LEE_BOX_LON[1]}',
            'const_lee_box_lat'         : f'{LEE_BOX_LAT[0]}:{LEE_BOX_LAT[1]}',
            'mean_dewpoint_c'           : (f'{mean_td:.2f}'
                                           if np.isfinite(mean_td) else ''),
            'mean_rh_pct'               : (f'{mean_rh:.1f}'
                                           if np.isfinite(mean_rh) else ''),
            'meanwstr_kt'               : f'{wstr_ms * MS_TO_KT:.2f}',
            'wpc_fpm'                   : f'{wpc_ms * MS_TO_FPM:.1f}',
            'maxw_fpm'                  : f'{maxw_ms * MS_TO_FPM:.1f}',
            'w850_fpm'                  : f'{w850_ms * MS_TO_FPM:.1f}',
            'w850wave_fpm'              : f'{w850wave * MS_TO_FPM:.1f}',
            'wave'                      : diagnostics['wave'][i],
            'wave_severity'             : _get_i(diagnostics, 'wave_severity', i),
            'rotor'                     : diagnostics['rotor'][i],
        })

    return rows


def append_to_master_csv(rows, output_dir, master_name=MASTER_CSV_NAME):
    """
    Append this cycle's rows to the cumulative archive, replacing any rows
    already present for the same (run_datetime, valid_time, location).

    The post-processing task re-runs every 15 minutes on a growing set of lead
    times, so naive appending would write the same early lead times over and
    over and skew any base rate computed from the archive. Rewriting in place
    keeps exactly one row per forecast point, always from the most recent
    (most complete) evaluation.

    CONCURRENCY: this is a read-modify-write on a file shared by every cycle.
    At 24-hourly cycling only one task was ever live so that was safe. At
    6-hourly cycling several cycles are polled simultaneously, and two
    unsynchronised rewrites mean the second one overwrites everything the
    first just wrote - silently, with no error and no short file to notice.
    An exclusive flock on a sidecar lock file serialises the whole
    read-modify-write. The temp-file rename stays: it keeps the master
    readable and complete at every instant, so the tuning harness can read it
    mid-update without seeing a half-written file.
    """
    master_path = os.path.join(output_dir, master_name)
    lock_path   = master_path + '.lock'
    key_fields  = ('run_datetime', 'valid_time', 'location')

    def _key(r):
        return tuple(str(r.get(k, '')) for k in key_fields)

    with open(lock_path, 'w') as lock_fh:
        t_lock = dt.now()
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        waited = (dt.now() - t_lock).total_seconds()
        if waited > 1.0:
            print(f'DEBUG [csv]: waited {waited:.1f} s for the master '
                  f'archive lock (several run hours are polled concurrently)')
        try:
            new_keys = {_key(r) for r in rows}
            kept     = []

            if os.path.exists(master_path):
                try:
                    with open(master_path, 'r', newline='') as fh:
                        for old in csv.DictReader(fh):
                            if _key(old) not in new_keys:
                                # Fill any columns added since that row was written.
                                kept.append({k: old.get(k, '')
                                             for k in CSV_FIELDNAMES})
                except Exception as exc:
                    print(f'DEBUG [csv]: could not read master ({exc}) - '
                          f'starting a fresh one, old file left in place')
                    kept = []

            # Unique temp name per process: two cycles blocked on the lock
            # would otherwise share one '.tmp' path and clobber each other
            # before either got as far as the rename.
            tmp = f'{master_path}.{os.getpid()}.tmp'
            with open(tmp, 'w', newline='') as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
                writer.writeheader()
                for r in kept:
                    writer.writerow(r)
                for r in rows:
                    writer.writerow(r)
            os.replace(tmp, master_path)
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)

    print(f'DEBUG [csv]: master archive now {len(kept) + len(rows)} rows '
          f'({len(rows)} from this cycle): {master_path}')
    return master_path


def save_rotor_diagnostics_csv(diagnostics, run_datetime_str, output_dir,
                               location='MPA', update_master=True):
    """
    Write per-timestep rotor diagnostic values to a CSV file.

    Each row is self-contained: the raw predictors, the individual gate
    outcomes, AND every constant used to produce them. That means a row
    archived today can still be re-scored months from now against lidar truth
    even if the operational constants have moved on in the meantime.
    """
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    csv_path = os.path.join(output_dir, f'{run_datetime_str}_rotor_diagnostics.csv')
    rows     = build_rotor_diagnostic_rows(diagnostics, run_datetime_str, location)

    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f'DEBUG [csv]: Rotor diagnostics CSV saved ({len(rows)} rows): {csv_path}')

    if update_master:
        try:
            append_to_master_csv(rows, output_dir)
        except Exception as exc:
            # The per-cycle file is the operational product; never let an
            # archive problem take the task down with it.
            print(f'DEBUG [csv]: master archive update failed - {exc}')

    return csv_path


# ===========================================================================
# Per-site 10m wind table (CSV) - feeds the tabular view on the web page
# ===========================================================================

def save_site_winds_csv(u10m, v10m, gust10m, run_datetime_str, output_dir,
                        sites=CSV_WIND_SITES):
    """
    Export a per-timestep table of 10m wind speed / direction / gust at each
    named site, for the tabular view on the web page.

    One CSV per cycle covering all sites (site is a column), so the page makes
    a single small request rather than one per site. Values are given in knots
    (primary, aviation) with m/s alongside.
    """
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    csv_path = os.path.join(output_dir, f'{run_datetime_str}_site_winds.csv')

    model_crs = u10m.coord_system().as_cartopy_projection()
    x_name    = u10m.coord(axis='x').name()
    y_name    = u10m.coord(axis='y').name()

    t_coord = u10m.coord('time')
    try:
        ref_dt = t_coord.units.num2date(
            u10m.coord('forecast_reference_time').points[0])
    except Exception:
        ref_dt = None

    fieldnames = ['run_datetime', 'site', 'valid_time', 'valid_time_iso',
                  'lead_time_h',
                  'wind_speed_kt', 'wind_gust_kt', 'wind_dir_deg',
                  'wind_speed_ms', 'wind_gust_ms']

    rows = []
    for key in sites:
        if key not in SITES:
            print(f'DEBUG [site csv]: unknown site {key} - skipping')
            continue
        lon, lat, label, _marker = SITES[key]
        gx, gy = model_crs.transform_point(lon, lat, ccrs.PlateCarree())
        sample = [(x_name, [gx]), (y_name, [gy])]

        try:
            u_prof = interpolate(u10m,    sample).data.squeeze()
            v_prof = interpolate(v10m,    sample).data.squeeze()
            g_prof = interpolate(gust10m, sample).data.squeeze()
        except Exception as exc:
            print(f'DEBUG [site csv]: interpolation failed for {label} - {exc}')
            continue

        u_prof = np.atleast_1d(u_prof)
        v_prof = np.atleast_1d(v_prof)
        g_prof = np.atleast_1d(g_prof)

        for i in range(len(u_prof)):
            time_dt = t_coord.units.num2date(t_coord.points[i])
            if time_dt.minute != 0:
                continue
            spd_ms = float((u_prof[i] ** 2 + v_prof[i] ** 2) ** 0.5)
            gst_ms = float(g_prof[i])
            # meteorological convention: direction the wind blows FROM
            wdir = (270.0 - np.degrees(np.arctan2(float(v_prof[i]),
                                                  float(u_prof[i])))) % 360.0
            lead_h = (int(round((time_dt - ref_dt).total_seconds() / 3600.0))
                      if ref_dt is not None else i)
            rows.append({
                'run_datetime'  : run_datetime_str,
                'site'          : label,
                'valid_time'    : time_dt.strftime('%Y-%m-%d %H:%MZ'),
                'valid_time_iso': time_dt.strftime('%Y-%m-%dT%H:%M:%S'),
                'lead_time_h'   : lead_h,
                'wind_speed_kt' : f'{spd_ms * MS_TO_KT:.1f}',
                'wind_gust_kt'  : f'{gst_ms * MS_TO_KT:.1f}',
                'wind_dir_deg'  : f'{wdir:.0f}',
                'wind_speed_ms' : f'{spd_ms:.2f}',
                'wind_gust_ms'  : f'{gst_ms:.2f}',
            })

    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f'DEBUG [site csv]: {len(rows)} rows saved: {csv_path}')
    return csv_path


# ===========================================================================
# Tephigram helper — airport point overlay
# ===========================================================================

# Default label / marker sizing for a full-size plan-view map. The
# cross-section figure packs its map into one third of a 16x5 figure, so at
# these sizes the Stanley and Mt Kent labels covered a large part of the
# island. Both overlay functions therefore take an explicit scale rather than
# hard-coding sizes, and the cross-section passes SITE_LABEL_SIZE_SMALL.
SITE_LABEL_SIZE       = PLOT_FONT_BASE - 4    # 9 pt on the big maps
SITE_LABEL_SIZE_SMALL = PLOT_FONT_BASE - 7    # 6 pt on the cross-section inset
SITE_MARKER_SIZE      = 6.0
SITE_MARKER_SIZE_SMALL = 4.0


def _add_airport_overlay(ax, transform,
                         label_size=SITE_LABEL_SIZE,
                         marker_size=SITE_MARKER_SIZE,
                         label_mpa=True):
    """
    Plot the MPA airport dot, its label and the runway on a map axes.

    Airport dot: grey filled circle with white edge (matches existing style).
    Runway 10/28: thick white line with black border, 2000 m east-west,
    centred on the airport dot.

    MPA was previously the only site drawn without a text label - it was
    passed to _add_site_overlay in `skip`, which suppressed the marker AND the
    label together, so Stanley and Mt Kent were named on every map and the
    airport itself was not. The dot and runway are still drawn here (MPA needs
    the runway, which the generic site loop does not draw), but the label is
    now drawn alongside them in the same style as the other sites.

    label_size / marker_size scale the whole overlay for smaller panels.
    """
    scale = marker_size / SITE_MARKER_SIZE

    # Runway border (black, slightly thicker)
    ax.plot(
        [MPA_RUNWAY_W_LON, MPA_RUNWAY_E_LON],
        [_MPA_LAT, _MPA_LAT],
        color='black', linewidth=6 * scale, solid_capstyle='butt',
        transform=transform, zorder=9,
    )
    # Runway surface (white)
    ax.plot(
        [MPA_RUNWAY_W_LON, MPA_RUNWAY_E_LON],
        [_MPA_LAT, _MPA_LAT],
        color='white', linewidth=3.5 * scale, solid_capstyle='butt',
        transform=transform, zorder=10,
    )
    # Airport threshold dot
    ax.plot(
        _MPA_LON, _MPA_LAT,
        marker='o', markersize=marker_size, alpha=0.9,
        markerfacecolor='gray', markeredgecolor='white',
        markeredgewidth=2 * scale,
        transform=transform, zorder=11,
    )
    if label_mpa:
        # Offset BELOW the dot: the runway line sits either side of it and the
        # label would otherwise overprint the western threshold.
        ax.text(
            _MPA_LON, _MPA_LAT - 0.014, SITES['MPA'][2],
            fontsize=label_size, fontweight='bold',
            color='white', ha='center', va='top',
            transform=transform, zorder=12,
            path_effects=[pe.withStroke(linewidth=2.2 * scale,
                                        foreground='black')],
        )

    # Other sites of interest (Stanley, Mt Kent, and - if the domain is ever
    # widened - Mt Alice / Byron Heights on West Falkland)
    _add_site_overlay(ax, transform, skip=('MPA',),
                      label_size=label_size, marker_size=marker_size)


def _add_site_overlay(ax, transform, skip=(),
                      label_size=SITE_LABEL_SIZE,
                      marker_size=SITE_MARKER_SIZE):
    """
    Mark each site in SITES that falls inside the current axes extent.

    Sites outside the extent (currently Mt Alice and Byron Heights, which are
    on West Falkland beyond the plotted domain) are skipped and reported once,
    rather than being silently clipped to the edge by cartopy.
    """
    try:
        x0, x1, y0, y1 = ax.get_extent(crs=ccrs.PlateCarree())
    except Exception:
        x0, x1, y0, y1 = (-180, 180, -90, 90)

    scale = marker_size / SITE_MARKER_SIZE

    dropped = []
    for key, (lon, lat, label, marker) in SITES.items():
        if key in skip:
            continue
        if not (x0 <= lon <= x1 and y0 <= lat <= y1):
            dropped.append(label)
            continue
        ax.plot(
            lon, lat, marker=marker, markersize=marker_size, alpha=0.95,
            markerfacecolor='gray', markeredgecolor='white',
            markeredgewidth=1.8 * scale,
            transform=transform, zorder=11,
        )
        ax.text(
            lon, lat + 0.012, label,
            fontsize=label_size, fontweight='bold',
            color='white', ha='center', va='bottom',
            transform=transform, zorder=12,
            path_effects=[pe.withStroke(linewidth=2.2 * scale,
                                        foreground='black')],
        )

    if dropped and not getattr(_add_site_overlay, '_warned', False):
        print('DEBUG [sites]: outside plot extent, not drawn: '
              + ', '.join(dropped)
              + '  (widen `zoom` / model domain to include them)')
        _add_site_overlay._warned = True

# ===========================================================================
# Tephigram — plots worst rotor timestep card and all hourly
# ===========================================================================

def _interpolate_profile(cube_slice, sample, lvl_coord):
    """Interpolate a model-level cube slice to a point; return (data, altitude_m)."""
    prof = interpolate(cube_slice, sample)
    data = prof.data.squeeze()
    try:
        alt = prof.coord('altitude').points.squeeze()
    except Exception:
        alt = cube_slice.coord(lvl_coord).points
    return data, alt


def _render_tephigram(p_hpa, T_c, Td_c,
                      p_hpa_uv, u_kt, v_kt, u_alt_ft,
                      p_cube_available, q_prof_available,
                      valid_str, run_datetime_str, location, save_name,
                      alt_ft=None):
    """
    Render and save one tephigram (tephigram only, no side panels).

    Version-safe across tephi 0.3.x (scitools, `tephi.Tephigram`) and
    tephi 0.4.x (conda/PyPI, `tephi.TephiAxes`).  Wind barbs always use the
    return value of `tpg.plot(...).barbs(...)`.

    Fix history
    -----------
    tephi 0.4.x removed `tephi.Tephigram`; the entry point is now
    `tephi.TephiAxes`, a curvilinear matplotlib Axes that adds itself to the
    current figure inside its own __init__.  The previous code pre-created an
    axes (fig.add_axes) AND passed figure=fig, producing two competing axes on
    one figure and feeding the `figure` kwarg straight through to the Axes
    base.  Combined with the default auto-scaled isotherm / dry-adiabat grid,
    this produced std::bad_alloc during canvas.draw().  Here we let TephiAxes
    own the figure (plt.gcf()), pin bounded Locators so the grid is finite and
    deterministic, and mask non-finite values before they reach the
    curvilinear transform.
    """
    import gc as _gc

    p_hpa = np.asarray(p_hpa, dtype=float)
    T_c   = np.asarray(T_c,   dtype=float)

    fig = plt.figure(figsize=(9, 9))     # square: matches the pinned xylim
    fig.patch.set_facecolor('#fafafa')

    # -------------------------------------------------------------------
    # Version-safe initialisation
    # -------------------------------------------------------------------
    if hasattr(tephi, 'TephiAxes'):
        # tephi >= 0.4: TephiAxes attaches itself to the current figure
        # (plt.gcf()).  Do NOT pre-create an axes and do NOT pass figure= /
        # axes=.  Bounded locators keep the grid finite and deterministic --
        # this is what prevents the std::bad_alloc seen during canvas.draw()
        # with the default auto-scaled grid.
        try:
            tpg = tephi.TephiAxes(
                isotherm_locator=tephi.Locator(10),
                dry_adiabat_locator=tephi.Locator(10),
                xylim=TEPHI_XYLIM,          # fixed extent: identical every frame
            )
        except Exception:
            try:
                tpg = tephi.TephiAxes(xylim=TEPHI_XYLIM)
            except Exception:
                tpg = tephi.TephiAxes()
    elif hasattr(tephi, 'Tephigram'):
        # tephi 0.3.x legacy (scitools 0.3.1)
        ax_tephi = fig.add_axes([0.05, 0.04, 0.92, 0.90])
        try:
            tpg = tephi.Tephigram(figure=fig, axes=ax_tephi)
        except TypeError:
            tpg = tephi.Tephigram(figure=fig)
            if fig.axes:
                fig.axes[0].set_position([0.05, 0.04, 0.92, 0.90])
    else:
        plt.close('all')
        raise RuntimeError('tephi exposes neither TephiAxes nor Tephigram')

    # -------------------------------------------------------------------
    # Temperature profile -- capture the return value for barb attachment.
    # Finite-only masking guards the curvilinear transform against NaN/Inf.
    # -------------------------------------------------------------------
    t_mask = np.isfinite(p_hpa) & np.isfinite(T_c)
    if t_mask.sum() < 2:
        plt.close('all'); _gc.collect()
        raise ValueError('insufficient finite temperature profile points')

    t_profile = tpg.plot(
        list(zip(p_hpa[t_mask].tolist(), T_c[t_mask].tolist())),
        label='T (\u00b0C)', color='red', linewidth=2,
    )

    # -------------------------------------------------------------------
    # Dewpoint profile (own finite mask against the original pressure grid;
    # Td may be NaN where T is valid when moisture is missing)
    # -------------------------------------------------------------------
    if Td_c is not None:
        Td_c   = np.asarray(Td_c, dtype=float)
        d_mask = np.isfinite(p_hpa) & np.isfinite(Td_c)
        if d_mask.sum() >= 2:
            tpg.plot(
                list(zip(p_hpa[d_mask].tolist(), Td_c[d_mask].tolist())),
                label='Td (\u00b0C)', color='blue', linewidth=1.8, linestyle='--',
            )

    # -------------------------------------------------------------------
    # Wind barbs at ~500 ft spacing  (speed_kt, dirn_deg, pressure_hPa)
    # -------------------------------------------------------------------
    u_kt     = np.asarray(u_kt, dtype=float)
    v_kt     = np.asarray(v_kt, dtype=float)
    speed_kt = np.sqrt(u_kt**2 + v_kt**2)
    dirn_deg = (270.0 - np.degrees(np.arctan2(v_kt, u_kt))) % 360.0

    barb_data = []
    last_ft   = -9999.0
    for j in range(len(u_alt_ft)):
        if (np.isfinite(p_hpa_uv[j]) and np.isfinite(speed_kt[j])
                and (u_alt_ft[j] - last_ft >= 500.0)):
            barb_data.append((float(speed_kt[j]), float(dirn_deg[j]),
                              float(p_hpa_uv[j])))
            last_ft = u_alt_ft[j]
    if barb_data:
        try:
            t_profile.barbs(barb_data)
        except Exception as exc_b:
            print(f'Tephigram: wind barbs failed ({exc_b}) - skipping')

    # -------------------------------------------------------------------
    # Warn if the profile runs outside the pinned window (would be clipped)
    # -------------------------------------------------------------------
    (bl_T, bl_th), (tr_T, tr_th) = TEPHI_XYLIM
    finite_T = T_c[t_mask]
    if finite_T.size and (finite_T.min() < bl_T or finite_T.max() > tr_T):
        print(f'Tephigram: WARNING profile T range '
              f'[{finite_T.min():.1f}, {finite_T.max():.1f}] C exceeds pinned '
              f'TEPHI_XYLIM T range [{bl_T}, {tr_T}] - widen TEPHI_XYLIM')

    # -------------------------------------------------------------------
    # Height (ft) labels against the temperature profile, plus pressure (hPa),
    # so altitude can be read directly off the tephigram.
    # -------------------------------------------------------------------
    if alt_ft is not None:
        try:
            alt_ft = np.asarray(alt_ft, dtype=float)
            for target in TEPHI_HEIGHT_LABELS_FT:
                j = int(np.argmin(np.abs(alt_ft - target)))
                if not (np.isfinite(p_hpa[j]) and np.isfinite(T_c[j])):
                    continue
                if abs(alt_ft[j] - target) > 400:      # no nearby level
                    continue
                # tephi plot coords: (p, T) -> (T, theta) -> (x, y)
                _T, _th = tephi.transforms.convert_pT2Tt(p_hpa[j], T_c[j])
                _x, _y  = tephi.transforms.convert_Tt2xy(_T, _th)
                tpg.annotate(
                    f'{target:,} ft / {p_hpa[j]:.0f} hPa',
                    xy=(float(_x), float(_y)),
                    xytext=(8, 0), textcoords='offset points',
                    fontsize=PLOT_FONT_BASE - 4, color='black',
                    va='center', ha='left', zorder=20,
                    path_effects=[pe.withStroke(linewidth=2, foreground='white')],
                )
                tpg.scatter([float(_x)], [float(_y)], s=18, marker='_',
                            color='black', zorder=20)
        except Exception as exc_h:
            print(f'Tephigram: height annotation failed ({exc_h}) - skipping')

    fig.suptitle(
        f'Tephigram  |  {location}  |  Valid: {valid_str}  |  Run: {run_datetime_str}'
        f'  |  wind barbs in kt',
        fontsize=10, fontweight='bold', y=0.998)

    if not os.path.isdir(os.path.dirname(save_name)):
        os.makedirs(os.path.dirname(save_name))

    # canvas.draw() forces tephi to render the background grid before saving
    fig.canvas.draw()
    # NB: no bbox_inches='tight' here - tight cropping reintroduces
    # per-frame size variation even with the extent pinned.
    savefig_webp(fig, save_name, dpi=150, facecolor='#fafafa')
    plt.close('all')
    _gc.collect()


def plot_tephigrams_all_sites(cubes_dir_0p3km, run_datetime_str, output_dir,
                              worst_time_idx, sites=CSV_WIND_SITES,
                              force_worst=False):
    """
    Plot the hourly tephigram set for each named site.

    Output names carry a per-site prefix so the web page can switch sites by
    swapping the prefix:
        MPA_Tephigram_<cycle>_T+NN.webp
        STANLEY_Tephigram_<cycle>_T+NN.webp
    """
    for key in sites:
        if key not in SITES:
            print(f'DEBUG [tephi]: unknown site {key} - skipping')
            continue
        lon, lat, label, _marker = SITES[key]
        print(f'Plotting tephigrams for {label} ({key})')
        try:
            plot_tephigram_at_location(
                cubes_dir_0p3km  = cubes_dir_0p3km,
                run_datetime_str = run_datetime_str,
                output_dir       = output_dir,
                airport_lonlat   = (lon, lat),
                worst_time_idx   = worst_time_idx,
                location         = key,
                force_worst      = force_worst,
            )
        except Exception as exc:
            print(f'DEBUG [tephi]: {label} failed - {exc}')


def plot_tephigram_at_location(cubes_dir_0p3km, run_datetime_str, output_dir,
                                airport_lonlat, worst_time_idx, location='MPA',
                                force_worst=False):
    """
    Plot tephigrams using tephi for all hourly timesteps and the worst rotor time.
    Uses the 330m (0p3km) cubes only.
    """
    try:
        theta_cube = extract_by_stash(cubes_dir_0p3km, 'm01s00i004')
        u_cube     = extract_by_stash(cubes_dir_0p3km, 'm01s00i002')
        v_cube     = extract_by_stash(cubes_dir_0p3km, 'm01s00i003')
        w_cube     = extract_by_stash(cubes_dir_0p3km, 'm01s00i150')
    except Exception as exc:
        print(f'Tephigram: missing essential cube \u2014 {exc}')
        return None

    try:
        q_cube = extract_by_stash(cubes_dir_0p3km, 'm01s00i010')
    except Exception:
        q_cube = None

    try:
        p_cube = extract_by_stash(cubes_dir_0p3km, 'm01s00i408')
    except Exception:
        p_cube = None

    coordnames = ([c.standard_name for c in theta_cube.coords()] +
                  [c.long_name     for c in theta_cube.coords()])
    lvl_coord  = ('atmosphere_hybrid_height_coordinate'
                  if 'atmosphere_hybrid_height_coordinate' in coordnames
                  else 'level_height')

    lon_ap, lat_ap = airport_lonlat
    model_crs = theta_cube.coord_system().as_cartopy_projection()
    pt = model_crs.transform_point(lon_ap, lat_ap, ccrs.PlateCarree())
    glon_ap, glat_ap = pt[0], pt[1]

    x_name = theta_cube.coord(axis='x').name()
    y_name = theta_cube.coord(axis='y').name()
    sample  = [(x_name, [glon_ap]), (y_name, [glat_ap])]

    t_coord = theta_cube.coord('time')
    try:
        ref_dt = t_coord.units.num2date(
            theta_cube.coord('forecast_reference_time').points[0])
    except Exception:
        ref_dt = None

    p_avail = p_cube is not None
    q_avail = q_cube is not None

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    n_times = theta_cube.shape[0]
    print(f'Plotting tephigrams: worst rotor time = T{worst_time_idx:02d}, '
          f'total timesteps = {n_times}')

    for i in range(n_times):
        time_dt = t_coord.units.num2date(t_coord.points[i])

        if time_dt.minute != 0:
            continue

        valid_str = time_dt.strftime('%Y-%m-%d %H:%MZ')
        t_plus    = (int((time_dt - ref_dt).total_seconds() / 3600.0)
                     if ref_dt is not None else i)

        hourly_name = os.path.join(
            output_dir,
            f'{location}_Tephigram_{run_datetime_str}_T+{str(t_plus).zfill(2)}.webp')
        # Only the primary site writes the unprefixed worst-time card that the
        # diagnostic panel on the web page points at.
        worst_name = os.path.join(output_dir, f'{run_datetime_str}_tephigram.webp'
                                  if location == 'MPA'
                                  else f'{location}_{run_datetime_str}_tephigram.webp')

        need_hourly = not os.path.exists(hourly_name)
        # The worst-time card must be REWRITTEN while the cycle is still
        # filling in: worst_time_idx moves as later lead times arrive, and the
        # old existence guard froze this card at the first index computed,
        # leaving it disagreeing with the rotor risk card beside it.
        need_worst  = (i == worst_time_idx
                       and (force_worst or not os.path.exists(worst_name)))

        if not need_hourly and not need_worst:
            continue

        try:
            theta_prof, alt_prof = _interpolate_profile(theta_cube[i], sample, lvl_coord)
            w_prof,     _        = _interpolate_profile(w_cube[i],     sample, lvl_coord)
            u_prof, u_alt = _interpolate_profile(u_cube[i], sample, lvl_coord)
            v_prof, v_alt = _interpolate_profile(v_cube[i], sample, lvl_coord)

            q_prof = None
            if q_cube is not None:
                q_prof, _ = _interpolate_profile(q_cube[i], sample, lvl_coord)
                q_prof    = np.clip(q_prof, 0.0, None)

            if p_cube is not None:
                p_raw, _ = _interpolate_profile(p_cube[i], sample, lvl_coord)
                p_prof   = p_raw * PA_TO_HPA
            else:
                p_prof = isa_pressure_hpa(alt_prof)

            # NB: reference is 1000 hPa (definition of theta), not ISA 1013.25
            temp_c  = theta_prof * ((p_prof / THETA_P0_HPA) ** RD_CP) - 273.15
            dewpt_c = dewpoint_from_q_magnus(q_prof, p_prof) if q_prof is not None else None

            if dewpt_c is not None:
                rh = 100.0 * np.exp(
                    MAGNUS_A * dewpt_c / (MAGNUS_B + dewpt_c) -
                    MAGNUS_A * temp_c  / (MAGNUS_B + temp_c))
                rh = np.clip(rh, 0.0, 100.0)
            else:
                rh = None

            mask   = alt_prof <= TEPHI_CEIL_M
            alt_ft = alt_prof[mask] * M_TO_FT
            p_hpa  = p_prof[mask]
            T_c    = temp_c[mask]
            w_fpm  = w_prof[mask] * MS_TO_FPM
            Td_c   = dewpt_c[mask] if dewpt_c is not None else None
            rh_pct = rh[mask]     if rh      is not None else None

            u_mask   = u_alt <= TEPHI_CEIL_M
            u_kt     = u_prof[u_mask] * MS_TO_KT
            v_kt     = v_prof[u_mask] * MS_TO_KT
            u_alt_ft = u_alt[u_mask]  * M_TO_FT
            p_hpa_uv = isa_pressure_hpa(u_alt[u_mask])

            srt      = np.argsort(p_hpa)[::-1]
            alt_ft   = alt_ft[srt];  p_hpa = p_hpa[srt]
            T_c      = T_c[srt];     w_fpm = w_fpm[srt]
            if Td_c   is not None: Td_c   = Td_c[srt]
            if rh_pct is not None: rh_pct = rh_pct[srt]

            uv_srt   = np.argsort(p_hpa_uv)[::-1]
            u_kt     = u_kt[uv_srt];     v_kt     = v_kt[uv_srt]
            u_alt_ft = u_alt_ft[uv_srt]; p_hpa_uv = p_hpa_uv[uv_srt]

            if need_hourly:
                _render_tephigram(p_hpa, T_c, Td_c,
                                  p_hpa_uv, u_kt, v_kt, u_alt_ft,
                                  p_avail, q_avail,
                                  valid_str, run_datetime_str, location, hourly_name,
                                  alt_ft=alt_ft)
                print(f'  Tephigram T+{t_plus:02d}h saved')

            if need_worst:
                _render_tephigram(p_hpa, T_c, Td_c,
                                  p_hpa_uv, u_kt, v_kt, u_alt_ft,
                                  p_avail, q_avail,
                                  valid_str, run_datetime_str, location, worst_name,
                                  alt_ft=alt_ft)
                print(f'  Worst-time tephigram card saved: {worst_name}')

        except Exception as exc:
            print(f'Tephigram T+{t_plus:02d}h failed: {exc}')
            import traceback; traceback.print_exc()
            plt.close('all')
            continue


# ===========================================================================
# Flow direction / inversion helpers (rotor gating and type estimate)
# ===========================================================================

def build_area_mask(cube, lon_range, lat_range):
    """
    Boolean mask of grid points whose TRUE lon/lat fall inside a box.

    The cubes are on a rotated pole, so grid coordinates are transformed to
    PlateCarree before testing. Cached per (id, shape) because the grid is
    identical for every timestep.
    """
    key = (cube.shape[-2], cube.shape[-1], lon_range, lat_range)
    cache = build_area_mask.__dict__.setdefault('_cache', {})
    if key in cache:
        return cache[key]

    gx = cube.coord(axis='x').points
    gy = cube.coord(axis='y').points
    GX, GY = np.meshgrid(gx, gy)
    src = cube.coord_system().as_cartopy_projection()
    pts = ccrs.PlateCarree().transform_points(src, GX, GY)
    lon, lat = pts[..., 0], pts[..., 1]

    mask = ((lon >= lon_range[0]) & (lon <= lon_range[1]) &
            (lat >= lat_range[0]) & (lat <= lat_range[1]))
    cache[key] = mask
    print(f'DEBUG [lee box]: {mask.sum()} of {mask.size} grid points '
          f'({100.0*mask.sum()/mask.size:.1f}%) inside '
          f'lon {lon_range} lat {lat_range}')
    return mask


def in_sector(deg, sector):
    """True if a compass bearing lies in a sector that may wrap through 000."""
    lo, hi = sector
    d = float(deg) % 360.0
    if lo <= hi:
        return lo <= d <= hi
    return d >= lo or d <= hi


def _level_index(cube, target_m):
    """Index of the model level nearest target_m, plus its height."""
    coordnames = ([c.standard_name for c in cube.coords()] +
                  [c.long_name     for c in cube.coords()])
    lvl = ('atmosphere_hybrid_height_coordinate'
           if 'atmosphere_hybrid_height_coordinate' in coordnames
           else 'level_height')
    h = cube.coord(lvl).points
    j = int(np.argmin(np.abs(h - target_m)))
    return j, float(h[j])


def mean_wind_at_level(u_ml, v_ml, i_time, target_m):
    """
    Domain-mean wind speed (m/s) and direction (deg FROM) at ~target_m.

    A plain domain mean is appropriate here: the domain spans several lee
    wavelengths, so the oscillatory wave perturbation largely cancels and what
    remains is the background flow impinging on the ridge. Using a point value
    in the lee would instead measure the flow AFTER the wave has disturbed it.
    """
    ju, hu = _level_index(u_ml, target_m)
    jv, _  = _level_index(v_ml, target_m)
    u = float(np.mean(np.asarray(u_ml[i_time, ju].data, dtype=float)))
    v = float(np.mean(np.asarray(v_ml[i_time, jv].data, dtype=float)))
    spd  = (u * u + v * v) ** 0.5
    dirn = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0   # direction FROM
    return spd, dirn, hu


def find_inversion(alt_ft, T_c, max_ft):
    """
    Strongest temperature inversion below max_ft.

    Returns (delta_C, base_ft, top_ft); delta_C is 0.0 when none is found.
    Scans for contiguous runs of increasing temperature with height and keeps
    the largest total warming.
    """
    alt_ft = np.asarray(alt_ft, dtype=float)
    T_c    = np.asarray(T_c,    dtype=float)
    m = np.isfinite(alt_ft) & np.isfinite(T_c) & (alt_ft <= max_ft)
    a, t = alt_ft[m], T_c[m]
    if a.size < 3:
        return 0.0, float('nan'), float('nan')
    o = np.argsort(a); a, t = a[o], t[o]

    best, base, top = 0.0, float('nan'), float('nan')
    i = 0
    while i < len(t) - 1:
        if t[i + 1] > t[i]:
            j = i
            while j < len(t) - 1 and t[j + 1] > t[j]:
                j += 1
            d = float(t[j] - t[i])
            if d > best:
                best, base, top = d, float(a[i]), float(a[j])
            i = j
        else:
            i += 1
    return best, base, top


def site_temperature_profile(theta_cube, p_cube, lon, lat, i_time):
    """Return (altitude_ft, temperature_C) at a site for one timestep."""
    model_crs = theta_cube.coord_system().as_cartopy_projection()
    gx, gy = model_crs.transform_point(lon, lat, ccrs.PlateCarree())
    x_name = theta_cube.coord(axis='x').name()
    y_name = theta_cube.coord(axis='y').name()
    sample = [(x_name, [gx]), (y_name, [gy])]

    coordnames = ([c.standard_name for c in theta_cube.coords()] +
                  [c.long_name     for c in theta_cube.coords()])
    lvl = ('atmosphere_hybrid_height_coordinate'
           if 'atmosphere_hybrid_height_coordinate' in coordnames
           else 'level_height')

    theta_prof, alt = _interpolate_profile(theta_cube[i_time], sample, lvl)
    if p_cube is not None:
        p_raw, _ = _interpolate_profile(p_cube[i_time], sample, lvl)
        p_prof = np.asarray(p_raw, dtype=float) * PA_TO_HPA
    else:
        p_prof = isa_pressure_hpa(alt)

    T_c = (np.asarray(theta_prof, dtype=float)
           * ((p_prof / THETA_P0_HPA) ** RD_CP)) - 273.15
    return np.asarray(alt, dtype=float) * M_TO_FT, T_c


def estimate_rotor_type(dir_ok, spd_kt, dirn, inv_dC, inv_strong_dC):
    """
    Secondary rotor-type estimate following Silkstone (2011).

    Only the branches computable from the model are evaluated; paths that
    require synoptic judgement return 'Indeterminate' rather than a guess.
    """
    if not dir_ok:
        return 'NIL (flow off-sector)'
    if spd_kt < ROTOR_DIR_MIN_KT:
        return 'Unlikely (ridge-top wind < %.0f kt)' % ROTOR_DIR_MIN_KT
    if inv_strong_dC >= INVERSION_STRONG_DELTA_C:
        return 'Type 2'
    if inv_dC > 0.0:
        if (TYPE2_WIND_KT[0] <= spd_kt <= TYPE2_WIND_KT[1]
                and in_sector(dirn, TYPE2_DIR_SECTOR)):
            return 'Type 2'
        return 'Type 1'
    return 'Indeterminate (no model inversion)'


# ===========================================================================
# Rotor Risk
# ===========================================================================

def calculate_and_plot_rotor_risk(w_cube, u_cube, v_cube,
                                  run_datetime_str,
                                  output_dir,
                                  location='MPA',
                                  land_mask=None,
                                  q_cube=None,
                                  u_ml_cube=None, v_ml_cube=None,
                                  theta_cube=None, p_cube=None,
                                  site_lonlat=None):
    """
    Rotor risk conditional statement:

        rotor = 'HIGH'  if  ridge-top flow in sector      (gate_dir)
                       AND meanwstr > MEANWSTR_MIN_MS     (gate_meanwstr)
                       AND wave == 'Yes'                  (gate_wave)
                       AND w850wave >= W850WAVE_LO        (gate_w850wave_lo)
                       AND (  (meands >= dsthresh         (gate_ds)
                               AND meandslownorm < MEANDSLOWNORM_MAX)
                                                          (gate_lownorm)
                              OR w850wave >= W850WAVE_HI ) (gate_w850wave_hi)

    Every gate is evaluated independently and archived as its own column, so
    the offline harness can re-score the conditional against lidar truth
    without re-running the model. All predictors are computed over LAND POINTS
    ONLY - there is no orography over sea, so including sea points dilutes
    every mean towards the undisturbed background flow.
    """
    print(f'DEBUG [rotor]: w_cube shape      = {w_cube.shape}')
    print(f'DEBUG [rotor]: u_cube shape      = {u_cube.shape}')
    print(f'DEBUG [rotor]: v_cube shape      = {v_cube.shape}')
    if land_mask is not None:
        print(f'DEBUG [rotor]: land_mask shape   = {land_mask.shape}')
        print(f'DEBUG [rotor]: land points       = {land_mask.sum()} / {land_mask.size}')
        if land_mask.sum() == 0:
            raise ValueError('land mask selected zero points - check '
                             'LAND_MASK_MIN_OROG_M against the orography units')
    else:
        print('DEBUG [rotor]: land_mask = None (all grid points used)')
    if q_cube is not None:
        print(f'DEBUG [rotor]: q_cube shape      = {q_cube.shape}')
    else:
        print('DEBUG [rotor]: q_cube = None (no moisture diagnostics)')

    coordnames = ([c.standard_name for c in w_cube.coords()] +
                  [c.long_name     for c in w_cube.coords()])
    lvl_coord  = ('atmosphere_hybrid_height_coordinate'
                  if 'atmosphere_hybrid_height_coordinate' in coordnames
                  else 'level_height')

    level_heights = w_cube.coord(lvl_coord).points
    print(f'DEBUG [rotor]: level coord used  = {lvl_coord}')
    print(f'DEBUG [rotor]: n levels          = {len(level_heights)}')
    print(f'DEBUG [rotor]: level height range= {level_heights.min():.1f} - {level_heights.max():.1f} m')

    igt_min = np.where(level_heights >= W_HEIGHT_MIN)[0]
    ilt_max = np.where(level_heights <= W_HEIGHT_MAX)[0]
    if len(igt_min) == 0 or len(ilt_max) == 0:
        raise ValueError("w_cube does not contain levels between "
                         f"{W_HEIGHT_MIN} m and {W_HEIGHT_MAX} m.")
    ibott  = igt_min[0]
    itop   = ilt_max[-1]
    reflev = int(np.argmin(np.abs(level_heights - ROTOR_REF_HEIGHT)))

    moist_mask_lev = level_heights <= 500.0
    print(f'DEBUG [rotor]: moisture summary levels (\u2264500 m): '
          f'{moist_mask_lev.sum()} levels')

    B, A = signal.butter(BUTTER_ORDER, BUTTER_WN, 'high', output='ba')

    if land_mask is not None:
        u_shape = u_cube[0].data.shape
        w_shape = w_cube[0, 0].data.shape
        if u_shape != w_shape:
            zoom_factors = (u_shape[0] / w_shape[0], u_shape[1] / w_shape[1])
            land_mask_u  = ndimage_zoom(land_mask.astype(float), zoom_factors, order=0) > 0.5
        else:
            land_mask_u = land_mask
    else:
        land_mask_u = None

    n_times = w_cube.shape[0]
    print(f'DEBUG [rotor]: processing {n_times} time step(s)')

    all_meanwstr      = []
    all_meanwdir      = []
    all_wpc           = []
    all_wpc90         = []
    all_maxw          = []
    all_w850          = []
    all_meands        = []
    all_meandsfilt    = []
    all_meandslow     = []
    all_meandslownorm = []
    all_wave          = []
    all_wave_sev      = []
    all_rotor         = []
    all_valid_times   = []
    all_valid_iso     = []
    all_lead_times    = []
    all_mean_dewpt_c  = []
    all_mean_rh_pct   = []
    all_spd2k_kt      = []
    all_dir2k_deg     = []
    all_dir_ok        = []
    all_wpc_lee       = []
    all_w850wave_lee  = []
    all_meands_lee    = []
    all_mdsln_lee     = []
    all_rotor_lee     = []
    # Individual gate outcomes, archived as 1/0 for the tuning harness
    g_dir, g_wstr, g_wave, g_w850lo, g_ds, g_lownorm, g_w850hi = (
        [], [], [], [], [], [], [])

    # Forecast reference time (for explicit lead-time column)
    try:
        ref_dt = w_cube.coord('time').units.num2date(
            w_cube.coord('forecast_reference_time').points[0])
    except Exception:
        ref_dt = None

    for i in range(n_times):
        w_now = w_cube[i]
        u_now = u_cube[i]
        v_now = v_cube[i]

        u_full = u_now.data
        v_full = v_now.data

        if land_mask_u is not None:
            u_data = u_full[land_mask_u]
            v_data = v_full[land_mask_u]
        else:
            u_data = u_full.ravel()
            v_data = v_full.ravel()

        meanu    = float(np.mean(u_data))
        meanv    = float(np.mean(v_data))
        meanwstr = float((meanu**2 + meanv**2)**0.5)
        meanwdir = (270.0 - np.degrees(np.arctan2(meanv, meanu))) % 360.0

        w_layer    = w_now[ibott:itop + 1]
        abs_w_full = np.abs(w_layer.data)          # keep full field for re-masking
        w850_full  = np.abs(w_now[reflev].data)

        if land_mask is not None:
            abs_w = abs_w_full[:, land_mask]
            w850_data = w850_full[land_mask]
        else:
            abs_w = abs_w_full
            w850_data = w850_full
        wpc   = float(np.percentile(abs_w, 98))
        wpc90 = float(np.percentile(abs_w, 90))    # archived for tuning only
        maxw  = float(np.max(abs_w))
        w850  = float(np.mean(w850_data))

        if wpc >= WPC_THRESH['sev']:
            wave     = 'Yes'; severity = 'Severe'
        elif wpc >= WPC_THRESH['str']:
            wave     = 'Yes'; severity = 'Strong'
        elif wpc >= WPC_THRESH['mod']:
            wave     = 'Yes'; severity = 'Moderate'
        else:
            wave     = 'No';  severity = 'Nil'

        wdir     = np.pi + np.arctan2(u_full, v_full)
        meanwdir_rad = np.pi + np.arctan2(meanu,  meanv)
        wspd     = (u_full**2 + v_full**2)**0.5
        reldir   = wdir - meanwdir_rad
        reldir   = (reldir + np.pi) % (2.0 * np.pi) - np.pi
        ures     = wspd * np.cos(reldir)

        ydim, xdim = ures.shape
        kx = np.fft.fftfreq(xdim)
        ky = np.fft.fftfreq(ydim)
        KX, KY         = np.meshgrid(kx, ky)
        freq_2d_rad    = 2.0 * np.pi * np.sqrt(KX**2 + KY**2)
        freqs_unique, inv_idx = np.unique(freq_2d_rad.ravel(), return_inverse=True)
        _, h_response  = signal.freqz(B, A, worN=freqs_unique)
        filter_gain_2d = np.abs(h_response)[inv_idx].reshape(ydim, xdim)

        uresfft  = fft2(ures)
        uresfilt = np.real(ifft2(uresfft * filter_gain_2d))
        ureslow  = ures - uresfilt

        if land_mask_u is not None:
            ures_domain     = ures[land_mask_u]
            uresfilt_domain = uresfilt[land_mask_u]
            ureslow_domain  = ureslow[land_mask_u]
        else:
            ures_domain     = ures.ravel()
            uresfilt_domain = uresfilt.ravel()
            ureslow_domain  = ureslow.ravel()

        mean_ures         = float(np.mean(ures_domain))
        denom_ws          = max(abs(mean_ures), 1e-6)
        dels              = np.abs(ures_domain    - mean_ures) / denom_ws
        meands_val        = float(np.mean(dels))
        delsfilt          = np.abs(uresfilt_domain)             / denom_ws
        meandsfilt        = float(np.mean(delsfilt))
        delslow           = np.abs(ureslow_domain - mean_ures)  / denom_ws
        meandslow         = float(np.mean(delslow))
        denom_shear       = meands_val + meandsfilt
        meandslownorm_val = (2.0 * meandslow / denom_shear) if denom_shear > 1e-9 else 0.0

        w850wave = (w850
                    - ROTOR_CRITTHRESH['wutiint']
                    - ROTOR_CRITTHRESH['wutigrad'] * meanwstr)

        # -----------------------------------------------------------------
        # Lee-area variant: identical predictors evaluated only over the
        # southern (MPA) lee box. The high-pass filter is still applied to
        # the FULL field - it needs the whole domain to resolve the 30 km
        # cutoff - and only the averaging area changes.
        # -----------------------------------------------------------------
        wpc_lee = w850_lee = w850wave_lee = float('nan')
        meands_lee = meandslownorm_lee = float('nan')
        rotor_lee = ''
        if ROTOR_REPORT_LEE_AREA:
            try:
                lee_w = build_area_mask(w_now, LEE_BOX_LON, LEE_BOX_LAT)
                lee_u = build_area_mask(u_now, LEE_BOX_LON, LEE_BOX_LAT)
                m_w = (lee_w & land_mask)   if land_mask   is not None else lee_w
                m_u = (lee_u & land_mask_u) if land_mask_u is not None else lee_u

                if m_w.sum() > 10 and m_u.sum() > 10:
                    wpc_lee  = float(np.percentile(abs_w_full[:, m_w], 98))
                    w850_lee = float(np.mean(w850_full[m_w]))

                    ures_l     = ures[m_u]
                    uresfilt_l = uresfilt[m_u]
                    ureslow_l  = ureslow[m_u]
                    mean_l     = float(np.mean(ures_l))
                    den_l      = max(abs(mean_l), 1e-6)
                    meands_lee = float(np.mean(np.abs(ures_l - mean_l) / den_l))
                    mdsf_l     = float(np.mean(np.abs(uresfilt_l) / den_l))
                    mdslow_l   = float(np.mean(np.abs(ureslow_l - mean_l) / den_l))
                    den_sh_l   = meands_lee + mdsf_l
                    meandslownorm_lee = ((2.0 * mdslow_l / den_sh_l)
                                         if den_sh_l > 1e-9 else 0.0)

                    w850wave_lee = (w850_lee
                                    - ROTOR_CRITTHRESH['wutiint']
                                    - ROTOR_CRITTHRESH['wutigrad'] * meanwstr)
                    wave_lee = 'Yes' if wpc_lee >= WPC_THRESH['mod'] else 'No'
                    rotor_lee = 'LOW'
                    if (meanwstr > MEANWSTR_MIN_MS and wave_lee == 'Yes'
                            and w850wave_lee >= W850WAVE_LO
                            and ((meands_lee >= ROTOR_CRITTHRESH['dsthresh']
                                  and meandslownorm_lee < MEANDSLOWNORM_MAX)
                                 or w850wave_lee >= W850WAVE_HI)):
                        rotor_lee = 'HIGH'
            except Exception as exc_l:
                print(f'DEBUG [rotor] T{i:02d}: lee-area variant failed - {exc_l}')

        # -----------------------------------------------------------------
        # Ridge-top flow direction gate.
        # Waves south of Wickham Heights reach MPA; waves north of it do not.
        # Without this the diagnostic flagged HIGH in southerly flow, which
        # carries no operational weight for MPA.
        # -----------------------------------------------------------------
        spd2k_kt = float('nan')
        dir2k    = float('nan')
        dir_ok   = True
        if u_ml_cube is not None and v_ml_cube is not None:
            try:
                spd_ms, dir2k, _lvl_h = mean_wind_at_level(
                    u_ml_cube, v_ml_cube, i, ROTOR_DIR_LEVEL_FT / M_TO_FT)
                spd2k_kt = spd_ms * MS_TO_KT
                dir_ok   = (in_sector(dir2k, ROTOR_DIR_SECTOR)
                            and spd2k_kt >= ROTOR_DIR_MIN_KT)
            except Exception as exc_d:
                print(f'DEBUG [rotor] T{i:02d}: direction gate failed - {exc_d}')
                dir_ok = True          # fail open: never hide a wave signal

        gate_ok = dir_ok if ROTOR_APPLY_DIR_GATE else True

        # -----------------------------------------------------------------
        # The conditional, evaluated one gate at a time so each outcome can
        # be archived. Do NOT collapse these back into a single expression:
        # the whole point is that the CSV records WHICH gate failed.
        # -----------------------------------------------------------------
        gate_meanwstr    = meanwstr > MEANWSTR_MIN_MS
        gate_wave        = (wave == 'Yes')
        gate_w850wave_lo = w850wave >= W850WAVE_LO
        gate_ds          = meands_val >= ROTOR_CRITTHRESH['dsthresh']
        gate_lownorm     = meandslownorm_val < MEANDSLOWNORM_MAX
        gate_w850wave_hi = w850wave >= W850WAVE_HI

        rotor = 'LOW'
        if (gate_ok and gate_meanwstr and gate_wave and gate_w850wave_lo
                and ((gate_ds and gate_lownorm) or gate_w850wave_hi)):
            rotor = 'HIGH'

        # domain-mean dewpoint / RH in the lowest 500 m from q_cube
        mean_td_val = float('nan')
        mean_rh_val = float('nan')
        if q_cube is not None:
            try:
                q_now    = q_cube[i]
                q_lev_h  = q_now.coord(lvl_coord).points
                moist_idx = np.where(q_lev_h <= 500.0)[0]
                if len(moist_idx) > 0:
                    q_low = q_now.data[moist_idx, ...]
                    T_isa_1d = (ISA_T0 - ISA_L * q_lev_h[moist_idx]) - 273.15
                    T_c_low  = np.broadcast_to(
                        T_isa_1d[:, None, None], q_low.shape).copy()
                    p_1d = isa_pressure_hpa(q_lev_h[moist_idx])

                    if land_mask is not None:
                        q_land = q_low[:, land_mask]
                        p_land = np.broadcast_to(p_1d[:, None], q_land.shape)
                        T_land = T_c_low[:, land_mask]
                    else:
                        q_land = q_low.reshape(len(moist_idx), -1)
                        p_land = np.broadcast_to(p_1d[:, None], q_land.shape)
                        T_land = T_c_low.reshape(len(moist_idx), -1)

                    td_land = dewpoint_from_q_magnus(q_land, p_land)
                    rh_land = 100.0 * np.exp(
                        MAGNUS_A * td_land / (MAGNUS_B + td_land) -
                        MAGNUS_A * T_land  / (MAGNUS_B + T_land))
                    rh_land = np.clip(rh_land, 0.0, 100.0)

                    mean_td_val = float(np.nanmean(td_land))
                    mean_rh_val = float(np.nanmean(rh_land))

            except Exception as exc_q:
                print(f'DEBUG [rotor] T{i:02d}: moisture summary failed - {exc_q}')

        t_coord    = w_cube.coord('time')
        time_dt    = t_coord.units.num2date(t_coord.points[i])
        valid_time = time_dt.strftime('%Y-%m-%d %H:%MZ')
        valid_iso  = time_dt.strftime('%Y-%m-%dT%H:%M:%S')
        lead_h     = (int(round((time_dt - ref_dt).total_seconds() / 3600.0))
                      if ref_dt is not None else '')

        print(f'DEBUG [rotor] T{i:02d} {valid_time}: '
              f'meanwstr={meanwstr*MS_TO_KT:.1f} kt  '
              f'wpc={wpc*MS_TO_FPM:.0f} fpm  maxw={maxw*MS_TO_FPM:.0f} fpm  '
              f'w850={w850*MS_TO_FPM:.0f} fpm  w850wave={w850wave*MS_TO_FPM:.0f} fpm  '
              f'meands={meands_val:.3f}  meandslownorm={meandslownorm_val:.3f}  '
              f'Td={mean_td_val:.1f} \u00b0C  RH={mean_rh_val:.0f} %  '
              f'wave={wave}({severity})  '
              f'ridge-top={spd2k_kt:.0f} kt / {dir2k:03.0f} deg '
              f'{"IN" if dir_ok else "OUT-OF"}-sector  '
              f'gates[dir/wstr/wave/lo/ds/ln/hi]='
              f'{int(gate_ok)}{int(gate_meanwstr)}{int(gate_wave)}'
              f'{int(gate_w850wave_lo)}{int(gate_ds)}{int(gate_lownorm)}'
              f'{int(gate_w850wave_hi)}  rotor={rotor}')

        all_meanwstr.append(meanwstr)
        all_meanwdir.append(meanwdir)
        all_wpc.append(wpc)
        all_wpc90.append(wpc90)
        all_maxw.append(maxw)
        all_w850.append(w850)
        all_meands.append(meands_val)
        all_meandsfilt.append(meandsfilt)
        all_meandslow.append(meandslow)
        all_meandslownorm.append(meandslownorm_val)
        all_wave.append(wave)
        all_wave_sev.append(severity)
        all_rotor.append(rotor)
        all_valid_times.append(valid_time)
        all_valid_iso.append(valid_iso)
        all_lead_times.append(lead_h)
        all_mean_dewpt_c.append(mean_td_val)
        all_mean_rh_pct.append(mean_rh_val)
        all_spd2k_kt.append(spd2k_kt)
        all_dir2k_deg.append(dir2k)
        all_dir_ok.append(bool(dir_ok))
        all_wpc_lee.append(wpc_lee)
        all_w850wave_lee.append(w850wave_lee)
        all_meands_lee.append(meands_lee)
        all_mdsln_lee.append(meandslownorm_lee)
        all_rotor_lee.append(rotor_lee)
        g_dir.append(int(gate_ok))
        g_wstr.append(int(gate_meanwstr))
        g_wave.append(int(gate_wave))
        g_w850lo.append(int(gate_w850wave_lo))
        g_ds.append(int(gate_ds))
        g_lownorm.append(int(gate_lownorm))
        g_w850hi.append(int(gate_w850wave_hi))

    # The operational verdict stays full-domain unless explicitly switched,
    # because the orography constants were derived over the full domain.
    verdict_list = (all_rotor_lee if (ROTOR_VERDICT_FROM_LEE_AREA
                                      and any(all_rotor_lee)) else all_rotor)
    rotor_result = 'HIGH' if 'HIGH' in verdict_list else 'LOW'
    rotor_lee_result = ('HIGH' if 'HIGH' in all_rotor_lee
                        else ('LOW' if any(all_rotor_lee) else 'N/A'))
    if ROTOR_REPORT_LEE_AREA and rotor_lee_result != 'N/A':
        agree = 'agree' if rotor_lee_result == ('HIGH' if 'HIGH' in all_rotor
                                                else 'LOW') else 'DISAGREE'
        print(f'DEBUG [rotor]: full-domain={"HIGH" if "HIGH" in all_rotor else "LOW"}  '
              f'lee-area={rotor_lee_result}  ({agree})')

    # Which gate is doing the blocking, across the whole cycle. On the current
    # sample this is where the tuning leverage is: if one gate fails on nearly
    # every timestep it is that threshold, not the orography constants, that
    # is setting the base rate.
    if n_times:
        print('DEBUG [rotor]: gate pass rate over cycle - '
              + '  '.join(f'{nm}={100.0*sum(g)/n_times:.0f}%'
                          for nm, g in (('dir', g_dir), ('wstr', g_wstr),
                                        ('wave', g_wave), ('w850lo', g_w850lo),
                                        ('ds', g_ds), ('lownorm', g_lownorm),
                                        ('w850hi', g_w850hi))))

    # Pick the MOST SEVERE triggering step (strongest lee-wave signal), not
    # simply the first one. `.index('HIGH')` returned the earliest HIGH, which
    # is rarely the worst and made the headline card disagree with the
    # timestep a forecaster would actually pick out of the timeseries.
    if 'HIGH' in all_rotor:
        high_idx  = [i for i, r in enumerate(all_rotor) if r == 'HIGH']
        worst_idx = max(high_idx, key=lambda i: all_wpc[i])
    else:
        worst_idx = int(np.argmax(all_wpc))

    n_triggered = sum(1 for r in all_rotor if r == 'HIGH')

    # Coverage: how much of the forecast this verdict actually saw.
    n_hourly   = sum(1 for t in all_lead_times if t != '')
    is_complete = (n_hourly >= EXPECTED_LEAD_TIMES)
    if not is_complete:
        print(f'DEBUG [rotor]: PROVISIONAL - only {n_hourly}/{EXPECTED_LEAD_TIMES} '
              f'lead times available; verdict may change as the run completes')

    print(f'DEBUG [rotor]: FINAL result={rotor_result}  '
          f'triggered {n_triggered}/{n_times} steps  worst_idx={worst_idx}  '
          f'complete={is_complete}')

    # -------------------------------------------------------------------
    # Inversion + rotor-type estimate, evaluated only at the worst timestep.
    # The profile is taken at the site whose tephigram is displayed beside
    # this card, so a forecaster can visually verify the inversion the
    # diagnostic found rather than having to trust an unseen area mean.
    # -------------------------------------------------------------------
    inv_dC = inv_base_ft = inv_top_ft = float('nan')
    inv_strong_dC = float('nan')
    rotor_type = 'Not evaluated'
    if theta_cube is not None and site_lonlat is not None:
        try:
            alt_ft_p, T_c_p = site_temperature_profile(
                theta_cube, p_cube, site_lonlat[0], site_lonlat[1], worst_idx)
            inv_dC, inv_base_ft, inv_top_ft = find_inversion(
                alt_ft_p, T_c_p, INVERSION_MAX_FT)
            inv_strong_dC, _b, _t = find_inversion(
                alt_ft_p, T_c_p, INVERSION_STRONG_MAX_FT)
            rotor_type = estimate_rotor_type(
                all_dir_ok[worst_idx], all_spd2k_kt[worst_idx],
                all_dir2k_deg[worst_idx], inv_dC, inv_strong_dC)
            print(f'DEBUG [rotor]: inversion {inv_dC:.1f} C at '
                  f'{inv_base_ft:.0f}-{inv_top_ft:.0f} ft  '
                  f'(<{INVERSION_STRONG_MAX_FT:.0f} ft: {inv_strong_dC:.1f} C)  '
                  f'type={rotor_type}')
        except Exception as exc_i:
            print(f'DEBUG [rotor]: inversion / type estimate failed - {exc_i}')

    diagnostics = {
        'valid_times'     : all_valid_times,
        'valid_times_iso' : all_valid_iso,
        'lead_times'      : all_lead_times,
        'meanwstr'        : all_meanwstr,
        'meanwdir_deg'    : all_meanwdir,
        'wpc'             : all_wpc,
        'wpc90'           : all_wpc90,
        'maxw'            : all_maxw,
        'w850'            : all_w850,
        'meands'          : all_meands,
        'meandsfilt'      : all_meandsfilt,
        'meandslow'       : all_meandslow,
        'meandslownorm'   : all_meandslownorm,
        'wave'            : all_wave,
        'wave_severity'   : all_wave_sev,
        'rotor'           : all_rotor,
        'worst_time_index': worst_idx,
        'mean_dewpoint_c' : all_mean_dewpt_c,
        'mean_rh_pct'     : all_mean_rh_pct,
        'n_lead_times'    : n_hourly,
        'cycle_complete'  : is_complete,
        'n_land_points'   : (int(land_mask.sum()) if land_mask is not None else ''),
        'spd2k_kt'        : all_spd2k_kt,
        'dir2k_deg'       : all_dir2k_deg,
        'dir_in_sector'   : all_dir_ok,
        'gate_dir'        : g_dir,
        'gate_meanwstr'   : g_wstr,
        'gate_wave'       : g_wave,
        'gate_w850wave_lo': g_w850lo,
        'gate_ds'         : g_ds,
        'gate_lownorm'    : g_lownorm,
        'gate_w850wave_hi': g_w850hi,
        'inv_delta_c'     : inv_dC,
        'inv_base_ft'     : inv_base_ft,
        'inv_top_ft'      : inv_top_ft,
        'inv_strong_c'    : inv_strong_dC,
        'rotor_type'      : rotor_type,
        'wpc_lee'         : all_wpc_lee,
        'w850wave_lee'    : all_w850wave_lee,
        'meands_lee'      : all_meands_lee,
        'meandslownorm_lee': all_mdsln_lee,
        'rotor_lee'       : all_rotor_lee,
        'rotor_lee_result': rotor_lee_result,
    }

    save_path = _plot_rotor_risk_panel(
        rotor_result = rotor_result,
        diagnostics  = diagnostics,
        worst_idx    = worst_idx,
        run_datetime = run_datetime_str,
        output_dir   = output_dir,
        location     = location,
        is_complete  = is_complete,
        n_lead_times = n_hourly,
    )

    return rotor_result, save_path, diagnostics


def _plot_rotor_risk_panel(rotor_result, diagnostics, worst_idx,
                           run_datetime, output_dir, location,
                           is_complete=True, n_lead_times=None):
    """
    Summary panel with diagnostics table (aviation units) + risk colour card.
    """
    # Colour ALWAYS encodes the risk level: red = HIGH, green = LOW.
    # An earlier version turned the card amber while the cycle was still
    # filling in, but amber reads as a middle risk level on a red/green
    # scale - a forecaster glancing at it saw "moderate rotor risk" when the
    # verdict was actually LOW. Provisional state is now shown by hatching
    # and a banner instead, so the colour never lies about the risk.
    RISK_COLOR = '#d32f2f' if rotor_result == 'HIGH' else '#388e3c'
    BG_COLOR     = '#fafafa'
    HEADER_COLOR = '#1a237e'
    ROW_SHADE    = '#e8eaf6'
    LABEL_COLOR  = '#37474f'
    VALUE_COLOR  = '#212121'

    wi = worst_idx

    wpc_val  = diagnostics['wpc'][wi]
    wstr_ms  = diagnostics['meanwstr'][wi]
    w850_ms  = diagnostics['w850'][wi]
    w850wave = (w850_ms
                - ROTOR_CRITTHRESH['wutiint']
                - ROTOR_CRITTHRESH['wutigrad'] * wstr_ms)

    if wpc_val >= WPC_THRESH['sev']:
        wave_sev_str = f"Severe  ({wpc_val*MS_TO_FPM:.0f} ft min\u207b\xb9)"
    elif wpc_val >= WPC_THRESH['str']:
        wave_sev_str = f"Strong  ({wpc_val*MS_TO_FPM:.0f} ft min\u207b\xb9)"
    elif wpc_val >= WPC_THRESH['mod']:
        wave_sev_str = f"Moderate  ({wpc_val*MS_TO_FPM:.0f} ft min\u207b\xb9)"
    else:
        wave_sev_str = f"None  ({wpc_val*MS_TO_FPM:.0f} ft min\u207b\xb9)"

    mean_td = diagnostics.get('mean_dewpoint_c', [float('nan')] * (wi + 1))[wi]
    mean_rh = diagnostics.get('mean_rh_pct',     [float('nan')] * (wi + 1))[wi]
    td_str  = f'{mean_td:.1f} \u00b0C' if np.isfinite(mean_td) else 'N/A'
    rh_str  = f'{mean_rh:.0f} %'       if np.isfinite(mean_rh) else 'N/A'

    d = diagnostics
    wi_spd = d.get('spd2k_kt',  [float('nan')] * (wi + 1))[wi]
    wi_dir = d.get('dir2k_deg', [float('nan')] * (wi + 1))[wi]
    wi_ok  = d.get('dir_in_sector', [None] * (wi + 1))[wi]

    if np.isfinite(wi_spd) and np.isfinite(wi_dir):
        sector_state = 'IN sector' if wi_ok else 'OUT of sector'
        ridge_str = (f"{wi_spd:.0f} kt from {wi_dir:03.0f}\u00b0   ({sector_state} "
                     f"{ROTOR_DIR_SECTOR[0]:.0f}-{ROTOR_DIR_SECTOR[1]:.0f}\u00b0)")
    else:
        ridge_str = 'N/A'

    inv_c    = d.get('inv_delta_c', float('nan'))
    inv_base = d.get('inv_base_ft', float('nan'))
    inv_top  = d.get('inv_top_ft',  float('nan'))
    if np.isfinite(inv_c) and inv_c > 0 and np.isfinite(inv_base):
        inv_str = f"{inv_c:.1f} \u00b0C,  {inv_base:.0f} to {inv_top:.0f} ft"
    else:
        inv_str = f'None below {INVERSION_MAX_FT:.0f} ft'

    cover_str = (f'T+01 to T+{n_lead_times:02d} of {EXPECTED_LEAD_TIMES}'
                 if n_lead_times is not None else 'unknown')
    if not is_complete:
        cover_str += '   ** PROVISIONAL **'

    # Which gate blocked the verdict at the worst step. This is the single
    # most useful line for anyone asking "why is this LOW when it looks
    # windy?" - it names the failing test rather than leaving the reader to
    # reverse-engineer it from the numbers above.
    gate_names = (('Ridge-top direction', 'gate_dir'),
                  ('Mean 10 m wind',      'gate_meanwstr'),
                  ('Lee wave present',    'gate_wave'),
                  ('Wave above bkgd',     'gate_w850wave_lo'),
                  ('Shear (ds / low-f)',  None))
    failed = []
    for label_g, key_g in gate_names:
        if key_g is None:
            ds_ok = _get_i(d, 'gate_ds', wi, 1) and _get_i(d, 'gate_lownorm', wi, 1)
            hi_ok = _get_i(d, 'gate_w850wave_hi', wi, 1)
            if not (ds_ok or hi_ok):
                failed.append(label_g)
        elif not _get_i(d, key_g, wi, 1):
            failed.append(label_g)
    gates_str = 'All gates passed' if not failed else 'Failed: ' + ', '.join(failed)

    # All heights and vertical motions in feet / ft per minute (aviation units)
    rows = [
        ('Valid Time (worst)',                    d['valid_times'][wi]),
        ('Run DateTime',                          run_datetime),
        ('Location',                              location),
        ('Forecast coverage',                     cover_str),
        ('',                                      ''),
        ('Ridge-top wind (%.0f ft)' % ROTOR_DIR_LEVEL_FT,   ridge_str),
        ('Mean 10 m Wind Speed',                  f"{wstr_ms*MS_TO_KT:.1f} kt"),
        ('98th pct vertical wind |w|  (3000-33000 ft)',
         f"{wpc_val*MS_TO_FPM:.0f} ft/min"),
        ('Max vertical wind |w|  (3000-33000 ft)',
         f"{d['maxw'][wi]*MS_TO_FPM:.0f} ft/min"),
        ('Mean vertical wind |w| at ~{:.0f} ft'.format(ROTOR_REF_HEIGHT*M_TO_FT),
         f"{w850_ms*MS_TO_FPM:.0f} ft/min"),
        ('Wave index above background  (w850wave)',
         f"{w850wave*MS_TO_FPM:.0f} ft/min"),
        ('Directional Shear Index',               f"{d['meands'][wi]:.3f}"),
        ('Norm. Low-Freq Shear',                  f"{d['meandslownorm'][wi]:.3f}"),
        ('Mean Dewpoint (below 1600 ft)',         td_str),
        ('Mean RH (below 1600 ft)',               rh_str),
        ('',                                      ''),
        ('Lee Waves Present',                     d['wave'][wi]),
        ('Lee Wave Severity',                     wave_sev_str),
        ('Rotor test outcome',                    gates_str),
        ('Strongest inversion (below %.0f ft)' % INVERSION_MAX_FT, inv_str),
        ('Rotor type estimate (guide only)',      d.get('rotor_type', 'N/A')),
        ('MPA lee-area verdict (trial)',
         '{}  (full domain: {})'.format(d.get('rotor_lee_result', 'N/A'),
                                        rotor_result)),
    ]

    fig = plt.figure(figsize=(13, 7))
    fig.patch.set_facecolor(BG_COLOR)

    gs = GridSpec(1, 2, figure=fig,
                  left=0.02, right=0.98, top=0.88, bottom=0.04,
                  wspace=0.04, width_ratios=[62, 38])

    ax_table = fig.add_subplot(gs[0, 0])
    ax_table.set_facecolor(BG_COLOR)
    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, 1)
    ax_table.axis('off')

    ax_table.text(0.01, 0.97, 'Diagnostics (aviation units):',
                  fontsize=14, fontweight='bold', color=HEADER_COLOR,
                  va='top', transform=ax_table.transAxes)

    n_data_rows = len(rows)
    row_h = 0.88 / n_data_rows
    y_top = 0.91

    for idx, (label, value) in enumerate(rows):
        y = y_top - idx * row_h
        if label == '':
            continue
        shade_color = ROW_SHADE if (idx % 2 == 0) else BG_COLOR
        rect = mpatches.FancyBboxPatch(
            (0.0, y - row_h * 0.15), 1.0, row_h * 0.85,
            boxstyle='square,pad=0', linewidth=0,
            facecolor=shade_color,
            transform=ax_table.transAxes, zorder=0, clip_on=False)
        ax_table.add_patch(rect)
        ax_table.text(0.02, y + row_h * 0.25, label + ':',
                      fontsize=9, fontweight='bold', color=LABEL_COLOR,
                      va='center', transform=ax_table.transAxes)
        ax_table.text(0.52, y + row_h * 0.25, value,
                      fontsize=9, color=VALUE_COLOR,
                      va='center', transform=ax_table.transAxes)

    ax_risk = fig.add_subplot(gs[0, 1])
    ax_risk.set_xlim(0, 1)
    ax_risk.set_ylim(0, 1)
    ax_risk.axis('off')

    bg_rect = plt.Rectangle((0, 0), 1, 1, transform=ax_risk.transAxes,
                             facecolor=RISK_COLOR, edgecolor='none', zorder=0)
    ax_risk.add_patch(bg_rect)

    if not is_complete:
        # Diagonal hatch marks the card provisional without introducing a
        # third colour that could be misread as an intermediate risk level.
        ax_risk.add_patch(plt.Rectangle(
            (0, 0), 1, 1, transform=ax_risk.transAxes,
            facecolor='none', edgecolor='white', hatch='////',
            linewidth=0, alpha=0.30, zorder=1))
    ax_risk.text(0.5, 0.70, 'Rotor Risk',
                 fontsize=18, fontweight='bold', color='white',
                 ha='center', va='center', transform=ax_risk.transAxes)
    ax_risk.text(0.5, 0.44, rotor_result.upper(),
                 fontsize=64, fontweight='bold', color='white',
                 ha='center', va='center', transform=ax_risk.transAxes)
    if not is_complete:
        ax_risk.text(0.5, 0.28,
                     'PROVISIONAL - run still in progress',
                     fontsize=11, fontweight='bold', color='white',
                     ha='center', va='center', transform=ax_risk.transAxes)
    ax_risk.text(0.5, 0.18,
                 '(work in progress - Falklands constants being tuned)',
                 fontsize=8, color='white', ha='center', va='center',
                 alpha=0.90, transform=ax_risk.transAxes)

    fig.suptitle(
        f'Rotor Risk Diagnostic  \u2014  Run: {run_datetime}  |  {location}',
        fontsize=13, fontweight='bold', color=HEADER_COLOR, y=0.96)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    save_name = os.path.join(output_dir, f'{run_datetime}_rotor_risk.webp')
    savefig_webp(fig, save_name, dpi=150, facecolor=BG_COLOR)
    plt.close(fig)
    print(f'DEBUG [plot]: Rotor risk image saved: {save_name}')
    return save_name


# ===========================================================================
# Core utility functions
# ===========================================================================

def extract_region(cube, area, crs=None):
    if crs is None:
        crs = iris.coord_systems.GeogCS(pp.EARTH_RADIUS).as_cartopy_crs()
    else:
        if not isinstance(crs, ccrs.CRS):
            raise TypeError(f"{crs} is not a valid coordinate reference system")

    cube_crs = cube.coord_system().as_cartopy_crs()
    if isinstance(area, Iterable) and not isinstance(area, str):
        if len(area) == 2:
            x_t, y_t = cube_crs.transform_point(area[0], area[1], crs)
            xt_min = xt_max = x_t
            yt_min = yt_max = y_t
        elif len(area) == 4:
            x_min, y_min, x_max, y_max = area
            points   = np.array(list(itertools.product((x_min, x_max), (y_min, y_max))))
            points_t = cube_crs.transform_points(crs, points[:, 0], points[:, 1])[:, :2]
            xt_min, xt_max = points_t[:, 0].min(), points_t[:, 0].max()
            yt_min, yt_max = points_t[:, 1].min(), points_t[:, 1].max()
        else:
            raise ValueError(f"area should have length 2 or 4, but has length {len(area)}")

        for coord in ("x", "y"):
            if not cube.coord(axis=coord).has_bounds():
                cube.coord(axis=coord).guess_bounds()

        x_extent = iris.coords.CoordExtent(cube.coord(axis="x"), xt_min, xt_max)
        y_extent = iris.coords.CoordExtent(cube.coord(axis="y"), yt_min, yt_max)
        try:
            return cube.intersection(x_extent, y_extent)
        except Exception:
            x_name = cube.coord(axis="x").name()
            y_name = cube.coord(axis="y").name()
            coord_values = {x_name: lambda cell: x_extent.minimum <= cell <= x_extent.maximum,
                            y_name: lambda cell: y_extent.minimum <= cell <= y_extent.maximum}
            return cube.extract(iris.Constraint(coord_values=coord_values))
    else:
        raise TypeError(f"{area} of type {type(area)} is not iterable")


def check_which_lead_times_to_process(highest_res_cube_dir, output_plot_dir,
                                      datetime, max_lead_times_per_cycle):
    # The cube directory legitimately does not exist for run hours the model
    # has not produced - during spin-up, and for any run hour older than the
    # first model run. acquire SKIPs those with exit 0, so plot still runs and
    # used to die here with FileNotFoundError. Treat it as "nothing to do".
    if not os.path.isdir(highest_res_cube_dir):
        print(f'DEBUG: no cube directory for this run - {highest_res_cube_dir}')
        print('DEBUG: nothing acquired for this run hour yet; nothing to plot.')
        return []

    cube_files = [f for f in os.listdir(highest_res_cube_dir)
                  if f.startswith('umnsaa_p') and f.endswith('000')]
    if not cube_files:
        print('DEBUG: No 000 cube files found yet.')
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
                  if datetime in p and 'VerticalVelocity' in p
                  and p.endswith('.webp')]
    n_done = len(plots_done)
    print(f'DEBUG: {n_done}/{max_lead_times_per_cycle} VerticalVelocity plots done for {datetime}')

    if n_done >= max_lead_times_per_cycle:
        print('DEBUG: All lead times already plotted.')
        return []

    print(f'DEBUG: {max_lead_times_per_cycle - n_done} lead times still to plot - returning [0]')
    return [0]


def load_cubes(dir, f_ref, lead_times):
    """Load only the 330m (0p3km) cubes for the requested lead times."""
    print(f'Loading cubes (330m only): dir={dir}  f_ref={f_ref}')
    files_0p3km = []

    lead_times_str = [str(lt).rjust(3, '0') for lt in lead_times]
    stash_con      = iris.AttributeConstraint(STASH=lambda s: str(s) in STASH_CODES)

    for lead_time in lead_times_str:
        for stream in ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'):
            files_0p3km.extend(glob.glob('{}/{}/0p3km/umnsaa_p{}*{}'.format(dir, f_ref, stream, lead_time)))

    print(f'  found {len(files_0p3km)} 0p3km files')
    cubes_0p3km = iris.load(files_0p3km, stash_con)
    print(f'  loaded {len(cubes_0p3km)} 0p3km cubes')

    return cubes_0p3km


def add_altitude_coords(cube_list, res, dir, f_ref):
    """
    Attach surface_altitude and HybridHeightFactory to all model-level cubes.
    """
    print(f'DEBUG [add_altitude_coords]: adding altitude coords to {res}')

    files_000_lead_time = []
    for stream in ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'):
        files_000_lead_time.extend(
            glob.glob('{}/{}/{}/umnsaa_p{}*000'.format(dir, f_ref, res, stream)))

    print(f'DEBUG [add_altitude_coords]: found {len(files_000_lead_time)} 000 files for {res}')

    THETA_LEVEL_STASH = {
        'm01s00i004',
        'm01s00i010',
        'm01s00i150',
        'm01s00i408',
    }
    RHO_LEVEL_STASH = {
        'm01s00i002',
        'm01s00i003',
    }
    stash_codes_with_surface_alt = THETA_LEVEL_STASH | RHO_LEVEL_STASH

    stash_con = iris.AttributeConstraint(
        STASH=lambda s: str(s) in stash_codes_with_surface_alt)
    cubes_000_lead_time = iris.load(files_000_lead_time, stash_con)
    print(f'DEBUG [add_altitude_coords]: loaded {len(cubes_000_lead_time)} '
          f'reference cubes from 000 files')

    ref_orog = {}
    for rc in cubes_000_lead_time:
        s = str(rc.attributes.get('STASH', ''))
        try:
            ref_orog[s] = rc.coord('surface_altitude')
        except iris.exceptions.CoordinateNotFoundError:
            pass

    theta_orog = ref_orog.get('m01s00i004', None)
    if theta_orog is None:
        print('DEBUG [add_altitude_coords]: WARNING \u2014 theta 000-file reference '
              'not found; altitude coords may be incomplete')

    for cube in cube_list:
        stash_str = str(cube.attributes.get('STASH', 'unknown'))
        if stash_str not in stash_codes_with_surface_alt:
            continue

        existing_coords = [c.name() for c in cube.coords()]
        if 'surface_altitude' in existing_coords:
            print(f'DEBUG [add_altitude_coords]: {stash_str} already has '
                  f'surface_altitude \u2014 checking factory')
            if not cube.aux_factories:
                sigma   = cube.coord('sigma')
                delta   = cube.coord('level_height')
                orog    = cube.coord('surface_altitude')
                factory = iris.aux_factory.HybridHeightFactory(
                    delta=delta, sigma=sigma, orography=orog)
                cube.add_aux_factory(factory)
            continue

        if stash_str in ref_orog:
            orog_coord = ref_orog[stash_str]
            source     = 'own 000-file reference'
        elif stash_str in THETA_LEVEL_STASH and theta_orog is not None:
            orog_coord = theta_orog
            source     = 'theta fallback (m01s00i004) \u2014 field absent from T+000'
        else:
            print(f'DEBUG [add_altitude_coords]: WARNING \u2014 no orography '
                  f'reference available for {stash_str}; skipping')
            continue

        surface_alt_dims = (1, 2) if len(cube.shape) == 3 else (2, 3)
        try:
            cube.add_aux_coord(orog_coord, surface_alt_dims)
            sigma   = cube.coord('sigma')
            delta   = cube.coord('level_height')
            factory = iris.aux_factory.HybridHeightFactory(
                delta=delta, sigma=sigma, orography=orog_coord)
            cube.add_aux_factory(factory)
            print(f'DEBUG [add_altitude_coords]: added surface_altitude + factory '
                  f'to {stash_str}  shape={cube.shape}  [{source}]')
        except Exception as exc:
            print(f'DEBUG [add_altitude_coords]: FAILED for {stash_str} \u2014 {exc}')

    return cube_list


def get_10m_cubes(raw_cubes_cubes_dir):
    """Extract 10m wind cubes for the 330m (0p3km) model only."""
    out_cubes_dir = {}
    for resolution in ['0p3km']:
        print(f'DEBUG [get_10m_cubes]: extracting {resolution}')
        u10m, v10m, gust = extract_10m_winds(raw_cubes_cubes_dir[resolution])
        ws10m = wind_speed(u10m, v10m)
        gust  = gust.regrid(u10m, iris.analysis.Linear())
        out_cubes_dir[f'u10m_{resolution}']        = u10m
        out_cubes_dir[f'v10m_{resolution}']        = v10m
        out_cubes_dir[f'ws10m_{resolution}']       = ws10m
        out_cubes_dir[f'gust10m_{resolution}']     = gust
        out_cubes_dir[f'ws_10m_lons_{resolution}'] = ws10m.coord(axis='x').points
        out_cubes_dir[f'ws_10m_lats_{resolution}'] = ws10m.coord(axis='y').points

    for key in out_cubes_dir.keys():
        try:
            out_cubes_dir[key].data      # realise lazy data before forking
        except AttributeError:
            pass                         # coord point arrays, not cubes
    return out_cubes_dir


def get_wind_cubes_on_model_level(raw_cubes_cubes_dir, ml_con):
    """Extract u/v/w/ws on model levels for the 330m (0p3km) model only."""
    out_cubes_dir = {}
    for resolution in ['0p3km']:
        cube_list = raw_cubes_cubes_dir[resolution]
        u  = extract_by_stash(cube_list, 'm01s00i002').extract(ml_con)
        v  = extract_by_stash(cube_list, 'm01s00i003').extract(ml_con)
        v  = wind_regrid(v, u)
        w  = extract_by_stash(cube_list, 'm01s00i150').extract(ml_con)
        w  = wind_regrid(w, u)
        ws = wind_speed(u, v)
        out_cubes_dir[f'u_{resolution}']  = u
        out_cubes_dir[f'v_{resolution}']  = v
        out_cubes_dir[f'w_{resolution}']  = w
        out_cubes_dir[f'ws_{resolution}'] = ws

    # Realise before the multiprocessing fork: a lazy cube realised inside a
    # worker re-opens the PP file per process, which is both slow and a
    # plausible source of silent worker failures.
    for key in out_cubes_dir.keys():
        try:
            out_cubes_dir[key].data
        except Exception as exc:
            print(f'DEBUG [cubes]: could not realise {key} - '
                  f'{type(exc).__name__}: {exc}')
            raise
    return out_cubes_dir


def extract_by_stash(cubes, stash):
    stash_con = iris.AttributeConstraint(STASH=lambda s: s == stash)
    return cubes.extract_cube(stash_con)


def extract_10m_winds(cube_list,
                      stash_codes=['m01s03i225', 'm01s03i226', 'm01s03i463']):
    wind_cubes = []
    for stash in stash_codes:
        stash_con = iris.AttributeConstraint(STASH=stash)
        try:
            cube = cube_list.extract_cube(stash_con)
        except iris.exceptions.ConstraintMismatchError:
            raise iris.exceptions.ConstraintMismatchError(
                f"stash code '{stash}' does not exist in cube list")
        wind_cubes.append(cube)
    return wind_cubes


def wind_speed(u, v):
    ws = (u**2 + v**2) ** 0.5
    ws.standard_name = 'wind_speed'
    ws.units = u.units
    return ws


def wind_regrid(src, grid):
    src_orog  = src.coord('surface_altitude')
    src_dims  = src.coord_dims('surface_altitude')
    grid_orog = grid.coord('surface_altitude')
    grid_dims = grid.coord_dims('surface_altitude')

    for cube in [src, grid]:
        cube.remove_coord('surface_altitude')
        for auxf in cube.aux_factories:
            cube.remove_aux_factory(auxf)

    src_regrid = src.regrid(grid, iris.analysis.Linear())

    src.add_aux_coord(src_orog, src_dims)
    src.add_aux_factory(iris.aux_factory.HybridHeightFactory(
        delta=src.coord('level_height'), sigma=src.coord('sigma'),
        orography=src_orog))

    grid.add_aux_coord(grid_orog, grid_dims)
    grid.add_aux_factory(iris.aux_factory.HybridHeightFactory(
        delta=grid.coord('level_height'), sigma=grid.coord('sigma'),
        orography=grid_orog))

    src_regrid.add_aux_coord(grid_orog, grid_dims)
    src_regrid.add_aux_factory(iris.aux_factory.HybridHeightFactory(
        delta=src_regrid.coord('level_height'), sigma=src_regrid.coord('sigma'),
        orography=src_regrid.coord('surface_altitude')))

    return src_regrid


def plot_map(cube, **kwargs):
    ax = kwargs.pop('axes', None)
    projection = kwargs.pop('projection', ccrs.PlateCarree())
    if ax is None:
        ax = plt.gca()
        iplt._replace_axes_with_cartopy_axes(projection)
        ax = plt.gca()
    iplt.pcolormesh(cube, **kwargs)
    return ax


def style_axes(ax, centre, label_density=(11, 11), fontsize=8):
    """
    Add gridlines and lon/lat labels.

    The label-visibility attributes were renamed in cartopy 0.18
    (xlabels_top -> top_labels, ylabels_left -> left_labels) and the old names
    were later removed. Setting a removed name silently creates a dead
    attribute in some versions and raises in others, so both spellings are
    tried and the whole block is non-fatal: a missing gridline label must
    never cost the frame.
    """
    x, y = centre
    x = int(x); y = int(y)
    try:
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='k',
                          alpha=0.5, linestyle='--')
        try:
            gl.top_labels  = False
            gl.left_labels = False
        except AttributeError:
            gl.xlabels_top  = False
            gl.ylabels_left = False
        gl.xformatter   = LONGITUDE_FORMATTER
        gl.yformatter   = LATITUDE_FORMATTER
        gl.xlocator     = mticker.FixedLocator(np.linspace(x - 5, x + 5, label_density[0]))
        gl.ylocator     = mticker.FixedLocator(np.linspace(y - 5, y + 5, label_density[1]))
        gl.xlabel_style = {'size': fontsize, 'color': 'gray'}
        gl.ylabel_style = {'size': fontsize, 'color': 'gray'}
    except Exception as exc:
        print(f'DEBUG [plot]: gridlines skipped - {type(exc).__name__}: {exc}')
    return ax


def plot_winds(cube_0p3km, u_0p3km, v_0p3km,
               diagnostic_name="Winds",
               colorbar_label="Wind speed (kt)",
               title="10m Wind Speed",
               vmin=0, vmax=40,
               cmap='viridis',
               unit_factor=None,
               bins='wspd'):
    """
    Plot a single-panel (330m / 0.3 km) horizontal wind speed map.

    Colourmap: viridis.
    Overlay:   MPA airport dot + runway 10/28 (2000 m, east–west, white/black).

    unit_factor: multiplier applied to the cube before plotting.
                 Auto-detected: MS_TO_FPM when vmin < 0 (vertical wind / diverging
                 colourscale), MS_TO_KT otherwise (wind speed plots).

    All wind maps use a left-hand colourbar and FONTSIZE labels.
    Vertical wind maps retain their diverging scale and extension colours.
    """
    if unit_factor is None:
        unit_factor = MS_TO_FPM if vmin < 0 else MS_TO_KT
    d_cmap, d_norm, cb_extend = discrete_scale(bins)
    t_coord = cube_0p3km.coord('time')
    ref     = t_coord.units.num2date(cube_0p3km.coord('forecast_reference_time').points[0])
    time_dt = t_coord.units.num2date(t_coord.points[0])
    t_plus  = int((time_dt - ref).total_seconds() / 3600.0)

    save_name = os.path.join(
        CTX.image_dir,
        f'{CTX.location}_{diagnostic_name}_{ref.strftime("%Y%m%dT%H%MZ")}_T+{str(t_plus).zfill(2)}.webp')
    if os.path.exists(save_name):
        return None

    cube_0p3km_kt = cube_0p3km * unit_factor

    fig  = plt.figure(figsize=(10, 8))
    ax1  = fig.add_subplot(1, 1, 1, projection=PROJECTION)
    ax1.set_extent(CTX.zoom)
    if d_norm is not None:
        iplt.pcolormesh(cube_0p3km_kt, cmap=d_cmap, norm=d_norm)
    else:
        iplt.pcolormesh(cube_0p3km_kt, vmin=vmin, vmax=vmax, cmap=cmap)

    # Emphasise the operationally significant wind-speed thresholds
    # (25 kt, then 40 and 50 kt) as labelled contour lines on top of the
    # shading, so they read even in greyscale or with colour vision deficiency.
    # if bins in ('wspd', 'gust'):
    #     try:
    #         # Forecaster feedback: plain black threshold contours were being
    #         # mistaken for the coastline / land-sea boundary. They are now
    #         # DASHED WHITE with a dark halo, which cannot be confused with the
    #         # solid black coastline and stays legible over both the dark and
    #         # light ends of the colour scale.
    #         cs = iplt.contour(cube_0p3km_kt, levels=WSPD_KEY_THRESHOLDS_KT,
    #                           colors='white', linewidths=1.9, linestyles='--')
    #         halo = [pe.withStroke(linewidth=3.6, foreground='#111111')]
    #         try:
    #             cs.set_path_effects(halo)            # matplotlib >= 3.8
    #         except Exception:
    #             for col in getattr(cs, 'collections', []):
    #                 col.set_path_effects(halo)
    #         lbls = plt.clabel(cs, fmt='%d kt', inline=True,
    #                           fontsize=PLOT_FONT_BASE - 3)
    #         for lb in lbls:
    #             lb.set_color('white')
    #             lb.set_fontweight('bold')
    #             lb.set_path_effects([pe.withStroke(linewidth=2.8,
    #                                                foreground='#111111')])
    #     except Exception as exc_c:
    #         print(f'DEBUG [plot]: threshold contours skipped - {exc_c}')
    plt.streamplot(cube_0p3km.coord(axis='x').points, cube_0p3km.coord(axis='y').points,
                   u_0p3km.data, v_0p3km.data, color='black', transform=CTX.rotated_pole, density=0.8)
    _add_airport_overlay(ax1, CTX.transform)
    style_axes(ax1, LOCATIONS[CTX.location], fontsize=FONTSIZE)
    ax1.coastlines('10m')
    ax1.set_title('330m', fontsize=FONTSIZE)

    fig.subplots_adjust(left=0.2, right=0.97)
    cbar_ax = fig.add_axes([0.05, 0.2, 0.03, 0.6])
    cb = fig.colorbar(ax1.collections[0], cax=cbar_ax,
                      orientation='vertical',
                      extend=cb_extend,
                      ticks=(d_norm.boundaries if d_norm is not None else None))
    cb.set_label(colorbar_label, fontsize=FONTSIZE)
    cb.ax.yaxis.set_label_position('left')
    cb.ax.yaxis.set_ticks_position('left')
    cb.ax.tick_params(labelsize=FONTSIZE)

    plt.suptitle(f'{title}, {time_dt.strftime("%d/%m/%Y %H:%M")}',
                 fontsize=FONTSIZE)
    savefig_webp(fig, save_name, dpi=100, bbox_inches='tight')
    plt.close()
    return save_name


def plot_vertical_slices(cube_0p3km,
                         u_0p3km, v_0p3km,
                         diagnostic_name="WindVerticalSlices",
                         colorbar_label="Wind speed (kt)",
                         title="Vertical Slice of Wind Speed",
                         vmin=0, vmax=40,
                         cmap='viridis',
                         bins='wspd'):
    """
    Plot plan-view + vertical cross-section for the 330m (0.3 km) grid only.
    Plan-view uses viridis colourmap with the MPA runway overlay.
    Vertical velocity slices retain a diverging red/blue colourmap.

    The cross-section bearing is taken from the 330m low-level wind field.
    """
    if isinstance(CTX.airport, (tuple, list, np.ndarray)) and len(CTX.airport) == 2:
        lon, lat = CTX.airport
    else:
        lon, lat = LOCATIONS[CTX.airport]

    border = 0.2
    area   = (lon - border, lat - border, lon + border, lat + border)

    v_0p3km_sub = extract_region(v_0p3km, area)
    u_0p3km_sub = extract_region(u_0p3km, area)
    angles      = np.arctan2(v_0p3km_sub.data, u_0p3km_sub.data)
    mean_angle  = np.arctan2(np.sum(np.sin(angles)) / np.prod(u_0p3km.shape),
                              np.sum(np.cos(angles)) / np.prod(u_0p3km.shape))
    mean_wd     = np.rad2deg((1.5 * np.pi - mean_angle) % (2 * np.pi))

    r_0p3km = 0.5 * len(u_0p3km.coord(axis='x').points) * np.diff(u_0p3km.coord(axis='x').points)[0]
    samples_0p3km = np.linspace(-r_0p3km, r_0p3km, 500)

    globe = pyproj.Geod(ellps='WGS84')
    cs    = cube_0p3km.coord_system()

    traj_0p3km = np.array([CTX.airport[0] + samples_0p3km * np.cos(mean_angle),
                            CTX.airport[1] + samples_0p3km * np.sin(mean_angle)])

    fwd_0 = np.array([traj_0p3km[0][-1] - CTX.airport[0], traj_0p3km[1][-1] - CTX.airport[1]])
    distance_0p3km = []
    for ln, lt in zip(traj_0p3km[0], traj_0p3km[1]):
        vec = np.array([ln - CTX.airport[0], lt - CTX.airport[1]])
        d   = np.dot(vec, fwd_0) / (np.linalg.norm(vec) * np.linalg.norm(fwd_0) + 1e-12)
        distance_0p3km.append(np.sign(d) * globe.inv(CTX.airport[0], CTX.airport[1], ln, lt)[-1])

    dist_coord_0p3km = iris.coords.AuxCoord(distance_0p3km, long_name='distance_from_MPA',
                                            units='m', coord_system=cs)

    t_coord = cube_0p3km.coord('time')
    ref     = t_coord.units.num2date(cube_0p3km.coord('forecast_reference_time').points[0])
    time_dt = t_coord.units.num2date(t_coord.points[0])
    t_plus  = int((time_dt - ref).total_seconds() / 3600.0)

    save_name = os.path.join(
        CTX.image_dir,
        f'{CTX.location}_{diagnostic_name}_{ref.strftime("%Y%m%dT%H%MZ")}_T+{str(t_plus).zfill(2)}.webp')
    if os.path.exists(save_name):
        return None

    time_con = iris.Constraint(time=lambda cell: cell == time_dt)
    ws_0p3km = wind_speed(u_0p3km, v_0p3km)
    is_w_plot = vmin < 0
    # Discrete, CVD-safe scales: RdBu_r bins for vertical velocity (replaces
    # 'seismic', which loses the up/down distinction under red-green CVD),
    # binned viridis for wind speed.
    d_cmap, d_norm, cb_extend = discrete_scale(bins)
    slice_cmap = d_cmap if d_cmap is not None else ('seismic' if is_w_plot else cmap)

    fig = plt.figure(figsize=(16, 5))
    ax1 = plt.subplot2grid((1, 3), (0, 0), projection=PROJECTION)
    ax1.set_extent(CTX.zoom)
    # NB: convert to knots before plotting. Previously this panel was drawn
    # from the raw m/s cube on a 0-40 scale while the shared colourbar was
    # driven by the (knots-converted) cross-section, so the two panels were on
    # different units. Both are now knots.
    plot_map(ws_0p3km * MS_TO_KT, axes=ax1, cmap=WSPD_CMAP, norm=WSPD_NORM)
    plt.streamplot(ws_0p3km.coord(axis='x').points, ws_0p3km.coord(axis='y').points,
                   u_0p3km.extract(time_con).data, v_0p3km.extract(time_con).data,
                   color='white', transform=CTX.rotated_pole, density=0.8,
                   linewidth=0.8, arrowsize=0.8)
    # NB: this label was an rf-string, so '\u00b0' was never interpreted and
    # the legend read literally 'Bearing: 320\u00b0'. The r prefix is not
    # needed here - there is no regex or path in the string - so it is
    # dropped and the degree sign now renders.
    plt.plot(traj_0p3km[0], traj_0p3km[1], color='yellow', linestyle='--',
             label=f'Bearing: {mean_wd:.0f}\u00b0', linewidth=1.2)
    # This map panel is one third of a 16x5 figure, so full-size site labels
    # swamped it. Everything in the overlay scales down together.
    _add_airport_overlay(ax1, CTX.transform,
                         label_size=SITE_LABEL_SIZE_SMALL,
                         marker_size=SITE_MARKER_SIZE_SMALL)
    style_axes(ax1, LOCATIONS[CTX.location])
    ax1.coastlines('10m')
    plt.legend(loc='lower left', fontsize=PLOT_FONT_BASE - 2)
    fig.text(0.1, 0.5, '330m', rotation=90)

    ax2 = plt.subplot2grid((1, 3), (0, 1), colspan=2)
    traj_0p3km_t = cube_0p3km.coord_system().as_cartopy_projection().transform_points(
        ccrs.PlateCarree(), traj_0p3km[0], traj_0p3km[1])[:, :2].T
    traj_cube = interpolate(cube_0p3km.extract(time_con),
                            [('grid_longitude', traj_0p3km_t[0]),
                             ('grid_latitude',  traj_0p3km_t[1])])
    traj_cube.add_aux_coord(dist_coord_0p3km, traj_cube.coord_dims('grid_longitude'))
    alt_ft_0   = traj_cube.coord('altitude').points * M_TO_FT
    data_disp  = traj_cube.data * (MS_TO_FPM if is_w_plot else MS_TO_KT)
    if d_norm is not None:
        plt.pcolormesh(traj_cube.coord('distance_from_MPA').points, alt_ft_0,
                       data_disp, cmap=slice_cmap, norm=d_norm)
    else:
        plt.pcolormesh(traj_cube.coord('distance_from_MPA').points, alt_ft_0,
                       data_disp, vmin=vmin, vmax=vmax, cmap=slice_cmap)
    plt.fill_between(traj_cube.coord('distance_from_MPA').points, 0,
                     traj_cube.coord('surface_altitude').points * M_TO_FT,
                     facecolor='gray', alpha=0.7, hatch='///')
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.tick_right()
    ax2.set_xlabel('Distance (along trajectory) from MPA (m)')
    ax2.set_ylabel('Altitude (ft)')
    ax2.set_xlim([min(distance_0p3km), max(distance_0p3km)])
    ax2.set_ylim([0, 8000])

    fig.subplots_adjust(bottom=0.22)
    cbar_ax = fig.add_axes([0.135, 0.08, 0.75, 0.04])
    cb = fig.colorbar(ax2.collections[0], cax=cbar_ax, orientation='horizontal',
                      extend=cb_extend,
                      ticks=(d_norm.boundaries if d_norm is not None else None))
    cb.set_label(colorbar_label)

    plt.suptitle(f'{title}, {time_dt.strftime("%d/%m/%Y %H:%M")}')
    savefig_webp(fig, save_name, dpi=100, bbox_inches='tight')
    plt.close()
    return save_name


# ===========================================================================
# Stage timing and wallclock budget
# ===========================================================================
# The SPICE job was being killed by --time and retried forever, and the log
# gave no clue where the time went. Measured per-frame render cost is ~1 s, so
# 768 frames is ~13 min on one core - the rest is in setup (cube load, regrid,
# .data realisation) or inside the workers. These timers say which.
_T_START = dt.now()


def _elapsed_min():
    return (dt.now() - _T_START).total_seconds() / 60.0


def stage_start(name):
    print(f'STAGE START  {name}   (t+{_elapsed_min():.1f} min)')
    return dt.now()


def stage_end(name, t0):
    mins = (dt.now() - t0).total_seconds() / 60.0
    print(f'STAGE END    {name}   took {mins:.1f} min   '
          f'(t+{_elapsed_min():.1f} min)')


# Soft deadline. The SLURM --time limit kills the job outright, which loses the
# attempt and leaves Cylc retrying in a loop. Stopping ourselves a little short
# of it means the frames rendered so far are kept (they are write-once, so the
# next 15-minute poll resumes where this one stopped) and the task exits 0.
try:
    PLOT_TIME_BUDGET_MIN = float(os.environ.get('PLOT_TIME_BUDGET_MIN', '0'))
except ValueError:
    PLOT_TIME_BUDGET_MIN = 0.0


def budget_exceeded(what=''):
    """True once the soft deadline has passed (0 disables the check)."""
    if PLOT_TIME_BUDGET_MIN <= 0:
        return False
    if _elapsed_min() >= PLOT_TIME_BUDGET_MIN:
        print(f'BUDGET: {_elapsed_min():.1f} min elapsed >= '
              f'{PLOT_TIME_BUDGET_MIN:.0f} min budget - stopping before the '
              f'SLURM limit kills us. {what}')
        print('BUDGET: frames already written are kept; the next poll resumes.')
        return True
    return False


_CYCLE_DIR_RE = re.compile(r'^\d{8}T\d{4}Z$')


def prune_old_cycle_dirs(images_root, retain=RETAIN_CYCLES, dry_run=False):
    """
    Delete all but the newest `retain` cycle directories under images_root.

    6-hourly cycling quadruples the daily output, so a retention window that
    was fine before now fills four times as fast. Only directories whose names
    match the cycle stamp (YYYYMMDDTHHMMZ) are considered - anything else in
    the images root is left untouched. Names sort chronologically as strings,
    so no date parsing is needed.

    Guarded by PRUNE_OLD_CYCLES at the call site: this deletes served
    operational content, so it stays opt-in.
    """
    try:
        entries = [d for d in os.listdir(images_root)
                   if _CYCLE_DIR_RE.match(d)
                   and os.path.isdir(os.path.join(images_root, d))]
    except Exception as exc:
        print(f'DEBUG [prune]: could not list {images_root} - {exc}')
        return []

    entries.sort()
    doomed = entries[:-retain] if len(entries) > retain else []
    if not doomed:
        print(f'DEBUG [prune]: {len(entries)} cycle dirs present, '
              f'retain={retain} - nothing to remove')
        return []

    removed = []
    for d in doomed:
        path = os.path.join(images_root, d)
        if dry_run:
            print(f'DEBUG [prune]: WOULD remove {path}')
            removed.append(path)
            continue
        try:
            shutil.rmtree(path)
            removed.append(path)
        except Exception as exc:
            print(f'DEBUG [prune]: failed to remove {path} - {exc}')

    print(f'DEBUG [prune]: removed {len(removed)} of {len(entries)} cycle dirs '
          f'(retain={retain}{", DRY RUN" if dry_run else ""})')
    return removed


def _pool_error(exc):
    """
    Report an exception raised inside a worker process.

    multiprocessing.Pool.apply_async DISCARDS exceptions unless an
    error_callback is supplied or the AsyncResult is inspected. Any plotting
    failure inside a worker was therefore silent: the frames simply never
    appeared, with nothing in the log to say why. Every apply_async below now
    routes failures here.
    """
    import traceback
    print(f'DEBUG [plot]: *** WORKER FAILED: {type(exc).__name__}: {exc}')
    try:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    except Exception:
        pass


def multipool_plot_10m_winds(cubes, speed_or_gust):
    """
    Plot 330m 10m wind-speed or gust maps (single panel), one per hour.

    NB: this function previously contained a copy of the vertical-slice loop
    (it referenced cube_to_plot / plot_key_words / ml_con, none of which exist
    in this scope) and so raised NameError on every call, which is why no 10m
    wind or gust frames were being produced at all.
    """
    if speed_or_gust == 'speed':
        cube_id, diag_name, vmax, cb_label, bins_kind = (
            'ws10m', 'Winds', 40, 'Wind speed (kt)', 'wspd')
        title = '10m Wind Speed'
    elif speed_or_gust == 'gust':
        cube_id, diag_name, vmax, cb_label, bins_kind = (
            'gust10m', 'Gusts', 60, 'Wind gust (kt)', 'gust')
        title = '10m Wind Gust'
    else:
        raise ValueError(f"speed_or_gust must be 'speed' or 'gust', got '{speed_or_gust}'")

    field_cube = cubes[f'{cube_id}_0p3km']
    u10m       = cubes['u10m_0p3km']
    v10m       = cubes['v10m_0p3km']

    pool  = multiprocessing.Pool(processes=NUM_OF_PROCESSORS)
    files = []
    n_sub = 0
    for subcubes in zip(field_cube.slices_over('time'),
                        u10m.slices_over('time'),
                        v10m.slices_over('time')):
        t_c = subcubes[0].coord('time')
        if t_c.units.num2date(t_c.points[0]).minute != 0:
            continue
        n_sub += 1
        pool.apply_async(
            plot_winds, args=subcubes,
            kwds={"diagnostic_name": diag_name,
                  "colorbar_label" : cb_label,
                  "title"          : title,
                  "vmin": 0, "vmax": vmax,
                  "cmap": 'viridis', "bins": bins_kind},
            callback=lambda res: files.append(res),
            error_callback=_pool_error)
    pool.close()
    pool.join()
    n_written = len([f for f in files if f])
    print(f'DEBUG [plot]: 10m {speed_or_gust}: {n_sub} timesteps submitted, '
          f'{n_written} new frames written, '
          f'{n_sub - len(files)} failed in workers')


def multipool_plot_model_level_winds(cube_key_0p3km,
                                     cubes, sub_levels,
                                     title_wind_type, vmin, vmax, cmap,
                                     bins='wspd'):
    """Plot 330m model-level wind maps (single panel) for each requested level."""
    for ml in sub_levels:
        ml_con = iris.Constraint(model_level_number=lambda cell: cell.point == ml)
        pool   = multiprocessing.Pool(processes=NUM_OF_PROCESSORS)
        files  = []
        n_sub  = 0
        for subcubes in zip(cubes[cube_key_0p3km].extract(ml_con).slices_over('time'),
                            cubes['u_0p3km'].extract(ml_con).slices_over('time'),
                            cubes['v_0p3km'].extract(ml_con).slices_over('time')):
            if subcubes[0].coord('time').units.num2date(
                    subcubes[0].coord('time').points[0]).minute == 0:
                n_sub += 1
                pool.apply_async(
                    plot_winds, args=subcubes,
                    kwds={"diagnostic_name": "{}ModelLevel{}".format(
                              "".join(title_wind_type.title().split()), ml),
                          "colorbar_label": ("Vertical velocity (ft min\u207b\xb9)"
                                             if bins == 'w' else "Wind speed (kt)"),
                          "title": f"{title_wind_type.title()} on Model Level {ml}",
                          "vmin": vmin, "vmax": vmax, "cmap": cmap,
                          "bins": bins},
                    callback=lambda res: files.append(res),
                    error_callback=_pool_error)
        pool.close()
        pool.join()
        n_written = len([f for f in files if f])
        print(f'DEBUG [plot]: {title_wind_type} ML{ml}: {n_sub} submitted, '
              f'{n_written} new frames written, '
              f'{n_sub - len(files)} failed in workers')


def multipool_plot_vertical_slice(cube_to_plot, cubes, plot_key_words, ml_con):
    """
    Plot 330m plan-view + vertical cross-section (single resolution).

    Runs IN-PROCESS and serially - see the comment below for why, and do not
    "optimise" it back into a pool without reading that first.

    Each timestep is guarded, so one bad frame logs a traceback and the loop
    continues rather than killing the task part-way through. That matters
    because check_which_lead_times_to_process gates on counting the
    VerticalVelocity frames: a stage that dies half way leaves the cycle
    permanently incomplete and the task re-running every 15 minutes forever.
    """
    if cube_to_plot not in ['ws', 'w']:
        raise ValueError("'cube_to_plot' must be 'ws' or 'w'")

    cube_0p3km = cubes[f'{cube_to_plot}_0p3km']

    # IN-PROCESS, deliberately. An earlier version ran these in a
    # multiprocessing.Pool on the assumption that forked workers would share
    # the realised cubes copy-on-write. They do not: apply_async PICKLES its
    # arguments, and unlike the map pools (which pass 2-D 1 MB slices) each
    # task here carries a 3-D slice of 29 x 500 x 500 (~29 MB), 1.4 GiB in
    # total through the Pool task pipe. Two runs hung here indefinitely and
    # never rendered a single frame. Serial is slower but it finishes.
    n_ok = n_fail = 0
    t_stage = dt.now()
    for subcubes in zip(cube_0p3km.slices_over('time'),
                        cubes['u_0p3km'].extract(ml_con).slices_over('time'),
                        cubes['v_0p3km'].extract(ml_con).slices_over('time')):
        t_c = subcubes[0].coord('time')
        try:
            t_str = t_c.units.num2date(t_c.points[0]).strftime('%d %H:%MZ')
        except Exception:
            t_str = 'unknown time'

        # Check the budget INSIDE the loop. The between-stage checkpoints
        # cannot help once we are committed to a stage this long, and being
        # killed by SLURM loses nothing already written but does lose the
        # clean exit.
        if budget_exceeded(f'{cube_to_plot} cross-sections: '
                           f'{n_ok} done, stopping mid-stage'):
            break

        try:
            plot_vertical_slices(*subcubes, **plot_key_words)
            n_ok += 1
        except Exception as exc_s:
            n_fail += 1
            print(f'DEBUG [slice]: *** FAILED {cube_to_plot} {t_str} - '
                  f'{type(exc_s).__name__}: {exc_s}')
            import traceback; traceback.print_exc()
            plt.close('all')

        # Per-frame progress. Without this the stage is silent for its whole
        # duration and "slow" is indistinguishable from "hung" - which is
        # exactly how the pool version went unnoticed.
        if (n_ok + n_fail) % 5 == 0:
            el = (dt.now() - t_stage).total_seconds() / 60.0
            print(f'DEBUG [slice]: {cube_to_plot} {n_ok + n_fail} frames, '
                  f'{el:.1f} min, {el * 60 / max(n_ok + n_fail, 1):.0f} s/frame')

    print(f'DEBUG [slice]: {cube_to_plot}: {n_ok} plotted, {n_fail} failed')


# ===========================================================================
# Main Script
# ===========================================================================
if __name__ == "__main__":
    model_cube_dir   = os.environ.get('LOCAL_MODEL_CUBE_DIR')
    f_ref            = os.environ.get('DATE_RUN')
    parent_image_dir = os.environ.get('OUTPUT_PLOT_DIR')

    print(f'model_cube_dir={model_cube_dir}')
    print(f'f_ref={f_ref}')
    print(f'parent_image_dir={parent_image_dir}')

    if not os.path.isdir(parent_image_dir):
        os.makedirs(parent_image_dir)

    # Keep the images ROOT before parent_image_dir is rebound to the per-cycle
    # directory below - the pruning pass at the end needs the root, and the
    # plotting functions read parent_image_dir as a global expecting the cycle
    # directory.
    images_root = parent_image_dir

    cube_dir_0p3km = f'{model_cube_dir}/{f_ref}/0p3km/'

    # Bail out BEFORE creating the cycle image directory if nothing has been
    # acquired for this run hour. Creating it unconditionally left empty
    # <cycle>/ directories under images3 for runs that never existed, and the
    # web page builds its model-run list by scanning that directory listing -
    # so every phantom run appeared in the forecaster's dropdown with no
    # frames behind it.
    if not os.path.isdir(cube_dir_0p3km):
        print(f'cube_dir_0p3km={cube_dir_0p3km}')
        print('No cube directory for this run hour - nothing acquired yet. '
              'Exiting without creating an image directory.')
        raise SystemExit(0)

    cycle_image_dir  = os.path.join(parent_image_dir, f_ref)
    os.makedirs(cycle_image_dir, exist_ok=True)
    parent_image_dir = cycle_image_dir
    print(f'cycle_image_dir={cycle_image_dir}')
    print(f'cycling: every {CYCLE_INTERVAL_HR} h, forecast {FORECAST_LENGTH_HR} h '
          f'({EXPECTED_LEAD_TIMES} lead times, {NUM_OF_PROCESSORS} workers per pool)')

    location = 'MPA'
    zoom     = (-59.98600650186356, -57.51893657516006, -52.64999999999999, -51.146842570398235)
    airport  = (-58.4558, -51.8214)

    # Publish to the module-level context the plotting functions read from.
    # rotated_pole / transform are filled in once the cubes are loaded.
    CTX.image_dir = parent_image_dir
    CTX.location  = location
    CTX.zoom      = zoom
    CTX.airport   = airport

    print(f'cube_dir_0p3km={cube_dir_0p3km}')

    lead_times = check_which_lead_times_to_process(
        highest_res_cube_dir=cube_dir_0p3km,
        output_plot_dir=cycle_image_dir,
        datetime=f_ref,
        max_lead_times_per_cycle=EXPECTED_LEAD_TIMES)

    if len(lead_times) > 0:
        print(f'lead_times to process = {lead_times}')
        _t = stage_start('load_cubes')
        cubes_0p3km = load_cubes(model_cube_dir, f_ref, lead_times)
        cubes_dir = {'0p3km': cubes_0p3km}

        stage_end('load_cubes', _t)
        _t = stage_start('add_altitude_coords')
        cubes_dir['0p3km'] = add_altitude_coords(
            cubes_dir['0p3km'], '0p3km', model_cube_dir, f_ref)

        stage_end('add_altitude_coords', _t)
        try:
            _t = stage_start('get_10m_cubes (realises 10m fields)')
            wind_cubes_10m = get_10m_cubes(cubes_dir)
            stage_end('get_10m_cubes (realises 10m fields)', _t)
        except iris.exceptions.ConstraintMismatchError as err:
            print(f'data cycle: {f_ref}\nlead_times: {lead_times}'
                  f'300m_cubes:\n{cubes_0p3km}'
                  f'\nError Traceback:\n')
            raise err

        rotated_pole = wind_cubes_10m['ws10m_0p3km'].coord_system().as_cartopy_projection()
        transform    = iris.coord_systems.GeogCS(
            iris.fileformats.pp.EARTH_RADIUS).as_cartopy_projection()
        CTX.rotated_pole = rotated_pole
        CTX.transform    = transform

        # Fail loudly here rather than with a NameError inside a pool worker.
        missing = [k for k, v in vars(CTX).items() if v is None]
        if missing:
            raise RuntimeError(f'plot context incomplete: {missing}')

        print('Extracting specific humidity cube')
        try:
            q_cube_0p3km = extract_by_stash(cubes_dir['0p3km'], 'm01s00i010')
            print(f'  q cube shape = {q_cube_0p3km.shape}')
        except Exception as exc_q:
            q_cube_0p3km = None
            print(f'Specific humidity not available \u2014 '
                  f'tephigram dewpoint and moisture CSV columns will be empty ({exc_q})')

        # -------------------------------------------------------------------
        # Rotor Risk Diagnostic (330m)
        # -------------------------------------------------------------------
        print('Calculating Rotor Risk')
        w_cube_for_rotor = extract_by_stash(cubes_dir['0p3km'], 'm01s00i150')
        u10m_for_rotor   = wind_cubes_10m['u10m_0p3km']
        v10m_for_rotor   = wind_cubes_10m['v10m_0p3km']

        # Land points only. The UM writes orog = 0.0 over sea, so the old
        # -5.0 m threshold selected the entire domain and every "land mean"
        # was really a domain mean diluted by open water.
        land_mask = (w_cube_for_rotor.coord('surface_altitude').points
                     >= LAND_MASK_MIN_OROG_M)
        print(f'DEBUG [main]: land mask (orog >= {LAND_MASK_MIN_OROG_M} m): '
              f'{land_mask.sum()} of {land_mask.size} points '
              f'({100.0 * land_mask.sum() / land_mask.size:.1f}%)')

        # Model-level winds / theta / pressure feed the ridge-top direction
        # gate and the secondary inversion-based type estimate.
        try:
            u_ml_for_rotor = extract_by_stash(cubes_dir['0p3km'], 'm01s00i002')
            v_ml_for_rotor = extract_by_stash(cubes_dir['0p3km'], 'm01s00i003')
        except Exception as exc_ml:
            u_ml_for_rotor = v_ml_for_rotor = None
            print(f'Model-level winds unavailable - direction gate disabled ({exc_ml})')
        try:
            theta_for_rotor = extract_by_stash(cubes_dir['0p3km'], 'm01s00i004')
        except Exception:
            theta_for_rotor = None
        try:
            p_for_rotor = extract_by_stash(cubes_dir['0p3km'], 'm01s00i408')
        except Exception:
            p_for_rotor = None

        _t = stage_start('rotor risk diagnostic')
        rotor_result, rotor_png_path, rotor_diags = calculate_and_plot_rotor_risk(
            w_cube           = w_cube_for_rotor,
            u_cube           = u10m_for_rotor,
            v_cube           = v10m_for_rotor,
            run_datetime_str = f_ref,
            output_dir       = cycle_image_dir,
            location         = location,
            land_mask        = land_mask,
            q_cube           = q_cube_0p3km,
            u_ml_cube        = u_ml_for_rotor,
            v_ml_cube        = v_ml_for_rotor,
            theta_cube       = theta_for_rotor,
            p_cube           = p_for_rotor,
            site_lonlat      = airport,
        )
        stage_end('rotor risk diagnostic', _t)
        print(f'Rotor Risk: {rotor_result}  ->  {rotor_png_path}')

        # -------------------------------------------------------------------
        # CSV export: per-cycle file plus the cumulative master archive that
        # tune_rotor_constants.py reads.
        # -------------------------------------------------------------------
        csv_path = save_rotor_diagnostics_csv(
            diagnostics      = rotor_diags,
            run_datetime_str = f_ref,
            output_dir       = CSV_OUTPUT_DIR,
            location         = location,
        )
        print(f'Rotor diagnostics CSV: {csv_path}')

        # -------------------------------------------------------------------
        # Tephigrams — all hourly carousel images + worst-time card (330m)
        # -------------------------------------------------------------------
        _t = stage_start('tephigrams (2 sites x 48)')
        plot_tephigrams_all_sites(
            cubes_dir_0p3km  = cubes_dir['0p3km'],
            run_datetime_str = f_ref,
            output_dir       = cycle_image_dir,
            worst_time_idx   = rotor_diags['worst_time_index'],
            sites            = CSV_WIND_SITES,
            # While the run is still filling in the worst timestep can move,
            # so the worst-time card is refreshed each poll to stay in step
            # with the rotor risk card.
            force_worst      = not rotor_diags.get('cycle_complete', True),
        )
        stage_end('tephigrams (2 sites x 48)', _t)

        # -------------------------------------------------------------------
        # Per-site 10m wind table (MPA + Stanley) for the tabular web view
        # -------------------------------------------------------------------
        site_csv = save_site_winds_csv(
            u10m             = wind_cubes_10m['u10m_0p3km'],
            v10m             = wind_cubes_10m['v10m_0p3km'],
            gust10m          = wind_cubes_10m['gust10m_0p3km'],
            run_datetime_str = f_ref,
            output_dir       = cycle_image_dir,
            sites            = CSV_WIND_SITES,
        )
        print(f'Site winds CSV: {site_csv}')

        # -------------------------------------------------------------------
        # Wind / gust plots (330m)
        # -------------------------------------------------------------------
        _t = stage_start('10m wind + gust maps (96 frames)')
        multipool_plot_10m_winds(wind_cubes_10m, speed_or_gust='speed')
        multipool_plot_10m_winds(wind_cubes_10m, speed_or_gust='gust')

        stage_end('10m wind + gust maps (96 frames)', _t)
        if budget_exceeded('stopping before the model-level winds'):
            raise SystemExit(0)

        # NB the 4 plotted levels are all < 30, so this regrid+realise is a
        # SUBSET of the one below. Doing the <30 extraction once and slicing
        # the 4 levels out of it avoids regridding the same data twice.
        model_levels = (5, 16, 20, 26)
        ml_con   = iris.Constraint(model_level_number=lambda cell: cell.point < 30)
        ml14_con = iris.Constraint(model_level_number=lambda cell: cell.point == 14)

        _t = stage_start('get_wind_cubes_on_model_level (<30: regrid v,w + realise)')
        wind_below_model_level = get_wind_cubes_on_model_level(cubes_dir, ml_con)
        stage_end('get_wind_cubes_on_model_level (<30: regrid v,w + realise)', _t)
        wind_on_model_level = wind_below_model_level

        _t = stage_start('model-level horizontal wind maps (192 frames)')
        multipool_plot_model_level_winds(
            cube_key_0p3km='ws_0p3km',
            cubes=wind_on_model_level, sub_levels=model_levels,
            title_wind_type='Winds', vmin=0, vmax=40,
            cmap='viridis', bins='wspd')

        stage_end('model-level horizontal wind maps (192 frames)', _t)
        if budget_exceeded('stopping before the vertical-wind maps'):
            raise SystemExit(0)

        _t = stage_start('model-level vertical wind maps (192 frames)')
        multipool_plot_model_level_winds(
            cube_key_0p3km='w_0p3km',
            cubes=wind_on_model_level, sub_levels=model_levels,
            title_wind_type='Vertical Wind', vmin=-1000, vmax=1000,
            cmap='seismic', bins='w')

        stage_end('model-level vertical wind maps (192 frames)', _t)
        if budget_exceeded('stopping before the cross-sections'):
            raise SystemExit(0)

        _t = stage_start('wind cross-sections (48 frames)')
        kwds = {"diagnostic_name": "WindVerticalSlices",
               "colorbar_label": "Wind speed (kt)",
               "title": "Vertical Slice of Wind Speed",
               "vmin": 0, "vmax": 40, "cmap": "viridis", "bins": "wspd"}
        multipool_plot_vertical_slice('ws', wind_below_model_level, kwds, ml14_con)

        stage_end('wind cross-sections (48 frames)', _t)
        _t = stage_start('w cross-sections (48 frames, the completion gate)')
        kwds = {"diagnostic_name": "VerticalVelocityVerticalSlices",
               "colorbar_label": "Vertical velocity (ft min\u207b\xb9)",
               "title": "Vertical Slice of Vertical Velocity",
               "vmin": -1000, "vmax": 1000, "cmap": "seismic", "bins": "w"}
        multipool_plot_vertical_slice('w', wind_below_model_level, kwds, ml14_con)

        stage_end('w cross-sections (48 frames, the completion gate)', _t)
        print(f'TOTAL: task finished in {_elapsed_min():.1f} min')

        # -------------------------------------------------------------------
        # Retention. Only run once the cycle is complete, so a cycle still
        # filling in never triggers a prune, and only if explicitly enabled.
        # -------------------------------------------------------------------
        if PRUNE_OLD_CYCLES and rotor_diags.get('cycle_complete', False):
            prune_old_cycle_dirs(images_root, retain=RETAIN_CYCLES)

    else:
        print('No New Files to Process. Waiting until next cycle')