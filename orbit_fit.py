"""
orbit_fit.py - fit each moon's orbit as a PROJECTED ELLIPSE (optionally with
the ephemeris depth offset dz) and draw the sky-plane orbit diagrams.

Model
-----
A moon on a circular orbit, seen at a slight tilt, traces an ellipse on the
sky around its planet:

    u =  a * sin(theta)           along the orbit's major axis
    v =  a * k * cos(theta)       along the minor axis   (k = b/a, signed)
    theta = 2*pi*t/P + phase

    xi  = x0 + u*cos(psi) - v*sin(psi)      (east offset, km)
    eta = y0 + u*sin(psi) + v*cos(psi)      (north offset, km)

and, if the depth offset is available, the line-of-sight component

    z   = s * a * sqrt(1 - k^2) * cos(theta)     (s = +1 or -1, chosen by the fit)

  a    semi-major axis      = the real orbital radius as seen on the sky
  k*a  semi-minor axis      = why the moon never reaches zero separation
  psi  tilt of the major axis on the sky (position angle of the orbit)
  P    orbital period

For a moon in its planet's equatorial plane, |k| = sin(B), where B is the
tilt of the ring plane towards us.

No orbital period is assumed. The period is found by scanning every period
from MIN_PERIOD_DAYS up to MAX_PERIOD_SPAN_FACTOR x the observing span, and
the best few candidates are then refined with the full non-linear model.
Competing periods that fit nearly as well are reported as aliases.

Images taken close together in time (VISIT_GAP_MINUTES) are averaged into one
"visit" before fitting, because they are not independent measurements.

dz (optional columns dz_km and dsat_km)
---------------------------------------
dz = (distance Earth-planet) - (distance Earth-moon) from an ephemeris, so it
already contains the known orbit and has no measured error. By default
(USE_DZ_IN_FIT = False) the orbits are fitted from the sky positions alone,
and dz is used only where no error is needed: to choose which half of each
orbit is nearer Earth (a yes/no choice), for the direction check, and for the
3D plots. USE_DZ_IN_FIT = True adds dz to the chi-squared, which needs an
assumed error for it.

Each observing year is fitted on its own. Nothing is combined across years.

Usage (in batch_fit.py):
    import orbit_fit
    angular = calculate_angular_separations(centres)
    orbit_fit.fit_and_plot_orbits(angular, OUT_DIR, None, PARENT_BODY)

(The third argument is kept only so that older calls still work; it is
ignored, because no starting period is used.)

Needs the columns written by calculate_angular_separations():
datetime, moon, sky_x_arcsec, sky_y_arcsec, separation_arcsec, error_arcsec,
sigma_dx, sigma_dy, cd1_1, cd1_2, cd2_1, cd2_2, and optionally dz_km, dsat_km.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import f as f_distribution

# Shared plot typography and line weights.
plt.rcParams.update({
    "axes.grid": False,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
    "lines.linewidth": 2.5,
    "axes.linewidth": 1.5,
})


# ============================================================
# CONFIGURATION
# ============================================================

# Minimum separate visits before a fit is attempted. The fit has 5 free
# parameters and each visit gives 2 numbers (3 with dz), so 4 visits is the
# bare mathematical minimum and leaves almost no redundancy.
MIN_VISITS = 6
MIN_VISITS_WITH_DZ = 4
# Per-moon exceptions to MIN_VISITS (Iapetus has only 5 visits).
MIN_VISITS_PER_MOON = {"iapetus": 5}

# Images closer together than this are averaged into one visit.
VISIT_GAP_MINUTES = 30.0

# Warn if the fit rests on fewer distinct nights than this.
MIN_NIGHTS_FOR_RELIABLE_FIT = 3

# Period search (no assumed period).
MIN_PERIOD_DAYS = 0.5
MAX_PERIOD_SPAN_FACTOR = 3.0
# Longest period searched for a particular moon, in days, when that is longer
# than MAX_PERIOD_SPAN_FACTOR x the observing span. Iapetus takes 79 days, so
# a term of data covers only part of one orbit; let the search reach it.
MAX_PERIOD_DAYS = {"iapetus": 120.0}

# Moons fitted to ALL their years at once, as well as year by year. For a
# long period (Iapetus, 79 d) one season covers less than one orbit; joining
# seasons pins the period down. One orbit (size, period, phase) is shared;
# each season keeps its own projected shape b/a and tilt, because Earth's
# viewing angle on Saturn changes by several degrees from year to year.
# Results: orbit_fits_joint.csv and orbit_plots/joint/<moon>_joint.png.
JOINT_YEAR_MOONS = {"iapetus"}
JOINT_PERIOD_RANGE_DAYS = {"iapetus": (40.0, 160.0)}   # periods searched (days)
JOINT_PHASE_STEP_CYCLES = 0.02   # period-grid fineness (fraction of an orbit across the gap)

# Chauvenet's criterion (Taylor, An Introduction to Error Analysis): after the
# first fit, a visit is removed if, out of N = 2 x (number of visits)
# measurements (east and north), fewer than half a measurement that far from
# the fit would be expected:  N x P(|z| > z_visit) < 0.5.
# z is the residual divided by (error x sqrt(chi2_red)), so a point counts as
# an outlier only if it is unusual even allowing for the real scatter. It is
# applied ONCE (no repeat passes), and the moon is refitted without the
# removed visits. Every removed visit is listed in chauvenet_removed.csv and
# printed; chi2_red before and after is in orbit_fits.csv. The adopted model
# is used (eccentric for ECCENTRIC_MOONS), so an eccentric orbit is not
# mistaken for outliers.
APPLY_CHAUVENET = True

# Eccentric fit that also lets b/a change steadily through the season (the
# rings closing up seen from Earth). Graph: <moon>_eccentric_variable_tilt.png
VARIABLE_TILT_MOONS = {"titan", "iapetus"}

# Moons left out of the whole-system plots (2D, 3D and the animation).
# They are still fitted, and still get their own plots and CSV rows.
LEAVE_OUT_OF_SYSTEM_PLOTS = {"iapetus"}
SCAN_OVERSAMPLE = 400        # fine, because well-measured data has narrow dips
N_CANDIDATES = 6             # best periods refined with the full model
ALIAS_DELTA_CHI2 = 9.0       # alternatives within this (in noise units) are "not ruled out"

# Use dz as a third coordinate in the chi-squared (see the module docstring).
# False: fit the sky positions only; dz just picks which half of the orbit is
# nearer Earth. True: dz enters the fit with an ASSUMED error equal to one sky
# coordinate's, because the ephemeris gives none.
USE_DZ_IN_FIT = False

# Also fit a constant offset (x0, y0) of the planet centre. Leave False
# unless you suspect the planet centroid is biased (rings, saturation).
FIT_CENTRE_OFFSET = False

# Draw the model curve over at least one full period in the time plots.
EXTEND_MODEL_TO_FULL_PERIOD = True

# 3D orbit diagrams (one extra figure per moon and year).
MAKE_3D_PLOTS = True

# Error bars on the plots.
# East and north errors come from the measured centroid errors.
# Depth (dz) comes from an ephemeris, so it has no measured error: leave this
# as None to draw no depth error bars, or give your own estimate in km
# (for example the change in dz over your timing uncertainty).
DZ_ERROR_KM = None
ERRORBAR_COLOUR = "0.25"

# Every error bar is drawn at its TRUE size. On the full orbit plots they are
# often smaller than the points; the residual plot per moon (measured minus
# fitted position, zoomed in) shows them clearly, still at true size.
MAKE_RESIDUAL_PLOTS = True

# Direction check. All of a planet's regular moons orbit the same way (the
# same direction as the planet spins), so an orbit that runs the opposite way
# to the others is almost certainly an aliased period. A fit counts as
# "agreeing" if its orbital pole is within this angle of the common one.
CHECK_DIRECTION = True
DIRECTION_TOLERANCE_DEG = 60.0

# Animation of the fitted orbits moving through the observing period, with
# each real measurement appearing on the night it was taken.
MAKE_ANIMATIONS = True
ANIMATION_FRAMES = 240            # frames per animation
ANIMATION_FPS = 24
ANIMATION_FORMATS = ("gif", "mp4")   # mp4 needs ffmpeg installed; skipped if missing

# Used ONLY to draw the 3D plot to scale when the data has no dsat_km column.
# Approximate Earth-planet distances in AU; the figure is labelled
# "approximate scale" when these are used. Replace with your own values, or
# add a dSat column to relative_positions.csv for an exact scale.
FALLBACK_PLANET_DISTANCE_AU = {"saturn": 9.0, "neptune": 29.0}

# Moons that also get an eccentric (Kepler) fit, compared with the circular
# fit. Titan is the only one whose eccentricity (0.029) is large enough to
# matter at these measurement errors; the others would be consistent with 0.
ECCENTRIC_MOONS = {"titan", "iapetus"}
# The eccentric fit has 7 free numbers, so it normally needs 8 visits (sky
# only). Iapetus has fewer; this lowers its minimum. The F-test still decides
# whether the eccentric orbit is a real improvement, so with few visits expect
# a large error on e and "not significant" unless the data really demand it.
ECCENTRIC_MIN_VISITS = {"iapetus": 5}

# Equatorial radius of each planet in km, for drawing it to scale in 3D.
PLANET_RADIUS_KM = {"saturn": 60268.0, "neptune": 24764.0}

ARCSEC_PER_RAD = 206264.80624709636
# The fits work directly in kilometres: every measured offset is converted
# with the planet's distance on its own night (km = arcsec x d / 206265)
# before fitting. Fitted sizes (a, b) are therefore in km, and a model value
# is turned into km by multiplying by this factor (1).
MODEL_KM_PER_UNIT = 1.0


def _style_axes(*axes):
    """Apply consistent, larger axis text and remove all plot grids."""
    for ax in axes:
        ax.grid(False)
        ax.tick_params(labelsize=12)
        for name in ("xaxis", "yaxis", "zaxis"):
            axis = getattr(ax, name, None)
            if axis is not None:
                axis.label.set_fontsize(13)
                if hasattr(axis, "_axinfo"):
                    axis._axinfo["grid"]["show"] = False


# ============================================================
# MODEL
# ============================================================

def ellipse_model(t, a, k, psi, period, phase, x0=0.0, y0=0.0):
    """Projected circular orbit. Returns (xi, eta) in km."""

    theta = 2 * np.pi * np.asarray(t) / period + phase
    u = a * np.sin(theta)
    v = a * k * np.cos(theta)

    xi = x0 + u * np.cos(psi) - v * np.sin(psi)
    eta = y0 + u * np.sin(psi) + v * np.cos(psi)

    return xi, eta


def depth_model(t, a, k, period, phase, sign):
    """Line-of-sight offset of the same orbit, in km."""

    theta = 2 * np.pi * np.asarray(t) / period + phase
    return sign * a * np.sqrt(max(1.0 - k * k, 0.0)) * np.cos(theta)


def _wrap(psi, phase):
    """
    (psi + pi, phase + pi) describes the same ellipse as (psi, phase).
    Report psi in [-90, 90) degrees and shift the phase to match.
    """

    m = np.floor((psi + np.pi / 2) / np.pi)
    return psi - m * np.pi, (phase - m * np.pi) % (2 * np.pi)


def ensure_distance_columns(df):
    """
    Make sure the table has dz_km and dsat_km columns.

    Accepts the names used in relative_positions.csv after the loader
    lower-cases them (for example "dz", "dz (km)", "dsat"). Values are read
    as AU if their typical size is below 10, otherwise as km.
    """

    def find(prefix):
        # "dsat" also matches dSaturn; dPlanet / dDist are accepted too.
        names = ("dsat", "dplanet", "ddist") if prefix == "dsat" else (prefix,)

        for column in df.columns:
            if str(column).lower().replace(" ", "").startswith(names):
                return column
        return None

    for target, prefix in (("dz_km", "dz"), ("dsat_km", "dsat")):
        if target in df.columns:
            continue

        source = find(prefix)

        if source is None:
            continue

        values = pd.to_numeric(df[source], errors="coerce")
        median = np.nanmedian(np.abs(values)) if values.notna().any() else np.nan
        in_au = np.isfinite(median) and median < 10
        df[target] = values * 1.495978707e8 if in_au else values
        print(f"Using column '{source}' as {target} "
              f"({'AU converted to km' if in_au else 'already km'}).")

    return df


def sky_errors(df):
    """Propagate pixel errors through the CD matrix, per sky axis."""

    needed = ["cd1_1", "cd1_2", "cd2_1", "cd2_2", "sigma_dx", "sigma_dy"]

    if not all(c in df.columns for c in needed):
        nan = np.full(len(df), np.nan)
        return nan, nan

    cd = df[needed[:4]].to_numpy(dtype=float) * 3600.0
    sdx = df["sigma_dx"].to_numpy(dtype=float, copy=True)
    sdy = df["sigma_dy"].to_numpy(dtype=float, copy=True)

    # Missing centroid errors get the typical error of the measured ones,
    # so one missing file does not remove the weights for a whole moon.
    for values in (sdx, sdy):
        finite = values[np.isfinite(values)]

        if len(finite):
            values[~np.isfinite(values)] = float(np.median(finite))

    sx = np.hypot(cd[:, 0] * sdx, cd[:, 1] * sdy)
    sy = np.hypot(cd[:, 2] * sdx, cd[:, 3] * sdy)

    return sx, sy


# ============================================================
# VISITS
# ============================================================

def combine_visits(group):
    """
    Average images taken close together into one point per visit.

    Returns a DataFrame with columns t, xi, eta, sxi, seta, z, sz, n_images.
    xi, eta and their errors are in km (each night's angle x that night's
    planet distance); z is dz in km, NaN if dz is missing.
    """

    group = group.sort_values("datetime")
    gaps = group["datetime"].diff().dt.total_seconds().div(60.0).fillna(np.inf)
    visit_id = (gaps > VISIT_GAP_MINUTES).cumsum()

    # The planet's distance changes during the run, and an orbit of fixed
    # size in km looks bigger on the sky when the planet is closer. Every
    # visit is therefore converted straight to kilometres with that night's
    # distance, km = arcsec x d_night / 206265, so the fit sees the real,
    # fixed orbit. No reference distance is used.
    fallback_km = np.nan
    if "parent" in group and group["parent"].notna().any():
        au = FALLBACK_PLANET_DISTANCE_AU.get(str(group["parent"].dropna().iloc[0]))
        if au is not None:
            fallback_km = au * 1.495978707e8

    rows = []

    for _, v in group.groupby(visit_id):
        record = {
            "t": float(v["t"].mean()),
            "n_images": len(v),
        }

        for name, value_col, err_col in (
            ("xi", "sky_x_arcsec", "sigma_sky_x"),
            ("eta", "sky_y_arcsec", "sigma_sky_y"),
        ):
            values = v[value_col].to_numpy(dtype=float)
            errors = v[err_col].to_numpy(dtype=float)

            if np.all(np.isfinite(errors)) and np.all(errors > 0):
                w = 1.0 / errors ** 2
                record[name] = float(np.sum(w * values) / np.sum(w))
                record["s" + name] = float(1.0 / np.sqrt(np.sum(w)))
            else:
                record[name] = float(values.mean())
                record["s" + name] = np.nan

        dz = v["dz_km"].to_numpy(dtype=float) if "dz_km" in v else np.array([np.nan])
        ds = v["dsat_km"].to_numpy(dtype=float) if "dsat_km" in v else np.array([np.nan])

        distance = float(np.nanmean(ds)) if np.isfinite(ds).any() else fallback_km
        if not np.isfinite(distance):
            raise ValueError(
                "No planet distance for this moon: add a dPlanet column, or the "
                "parent planet to FALLBACK_PLANET_DISTANCE_AU."
            )
        # km per arcsecond on this night; xi, eta and their errors become km.
        factor = distance / ARCSEC_PER_RAD
        for key in ("xi", "eta", "sxi", "seta"):
            record[key] = record[key] * factor
        record["distance_factor"] = factor        # km per arcsec that night
        record["distance_km"] = distance

        # dz is already in km.
        record["z"] = float(np.nanmean(dz)) if np.isfinite(dz).any() else np.nan

        rows.append(record)

    return pd.DataFrame(rows)


# ============================================================
# PERIOD SEARCH
# ============================================================

def _basis(t, frequency):
    omega = 2.0 * np.pi * frequency
    return np.column_stack([np.sin(omega * t), np.cos(omega * t)])


def _linear_chi2(t, frequency, series, weights):
    """Sum of weighted squared residuals of free sin/cos fits to each series."""

    design = _basis(t, frequency)
    total = 0.0

    for values, w in zip(series, weights):
        root = np.sqrt(w)
        coeff, *_ = np.linalg.lstsq(
            design * root[:, None], values * root, rcond=None
        )
        total += float(np.sum(((values - design @ coeff) * root) ** 2))

    return total


def candidate_periods(t, series, weights, p_max=None):
    """
    Scan every trial period and return the best distinct candidates
    (periods in days), refined, best first.
    """

    span = float(np.ptp(t))
    if p_max is None:
        p_max = MAX_PERIOD_SPAN_FACTOR * span
    f_min = 1.0 / p_max
    f_max = 1.0 / MIN_PERIOD_DAYS
    step = 1.0 / (SCAN_OVERSAMPLE * span)

    freqs = np.arange(f_min, f_max + step, step)
    chi2 = np.array([_linear_chi2(t, f, series, weights) for f in freqs])

    padded = np.r_[np.inf, chi2, np.inf]
    minima = [
        i for i in range(len(chi2))
        if padded[i + 1] < padded[i] and padded[i + 1] <= padded[i + 2]
    ]
    minima.sort(key=lambda i: chi2[i])

    refined = []

    for i in minima[:N_CANDIDATES]:
        lo = freqs[max(i - 1, 0)]
        hi = freqs[min(i + 1, len(freqs) - 1)]
        res = minimize_scalar(
            lambda f: _linear_chi2(t, f, series, weights),
            bounds=(lo, hi), method="bounded",
        )
        refined.append((float(res.fun), 1.0 / float(res.x)))

    refined.sort()
    return [period for _, period in refined]


# ============================================================
# FIT
# ============================================================

def _pole_vector(a, k, psi, period, phase, sign):
    """
    Unit vector along the orbit's angular momentum (the orbital pole) in
    (east, north, towards Earth). Two orbits run the same way round the planet
    if their poles point the same way.
    """

    tt = np.linspace(0.0, period, 240, endpoint=False)
    x, y = ellipse_model(tt, a, k, psi, period, phase, 0.0, 0.0)
    z = depth_model(tt, a, k, period, phase, sign)
    r = np.column_stack([x, y, z])
    step = tt[1] - tt[0]
    v = (np.roll(r, -1, axis=0) - np.roll(r, 1, axis=0)) / (2 * step)
    ang = np.mean(np.cross(r, v), axis=0)
    norm = np.linalg.norm(ang)

    return ang / norm if norm > 0 else ang


def _direction_agrees(pole, used_dz, reference):
    """
    True / False, or None when it cannot be told.
    With dz the whole 3D pole is compared. Without dz only the sense of
    rotation on the sky (the component towards Earth) is known.
    """

    if reference is None:
        return None

    if used_dz:
        cosine = float(np.clip(np.dot(pole, reference), -1, 1))
        return bool(np.degrees(np.arccos(cosine)) < DIRECTION_TOLERANCE_DEG)

    if abs(pole[2]) < 0.1 or abs(reference[2]) < 0.1:
        return None

    return bool(np.sign(pole[2]) == np.sign(reference[2]))


def _dz_sign(t, z, a, k, period, phase):
    """
    Which half of the orbit is nearer Earth, from dz: +1 or -1, or None if
    there is no dz. This is a yes/no choice (the sign that agrees with the
    ephemeris depths), so it needs no error for dz.
    """

    ok = np.isfinite(z)

    if not ok.any():
        return None

    model = depth_model(t[ok], a, k, period, phase, 1.0)
    agreement = float(np.sum(z[ok] * model))

    return 1.0 if agreement >= 0 else -1.0


def fit_orbit(vis, required_pole=None, moon=None):
    """
    Weighted least-squares fit of the projected ellipse to the visits.

    `vis` is the table from combine_visits(). Returns a dict, or None if the
    data cannot support a fit.

    `required_pole` (optional): unit vector (east, north, towards Earth) of the
    orbital pole shared by the planet's other moons. Candidate orbits running
    the opposite way are discarded, which removes aliased solutions.
    """

    t = vis["t"].to_numpy(dtype=float)
    xi = vis["xi"].to_numpy(dtype=float)
    eta = vis["eta"].to_numpy(dtype=float)
    sxi = vis["sxi"].to_numpy(dtype=float)
    seta = vis["seta"].to_numpy(dtype=float)
    z = vis["z"].to_numpy(dtype=float)

    n = len(t)
    use_z = USE_DZ_IN_FIT and np.all(np.isfinite(z))
    n_coords = 3 if use_z else 2
    n_par = 7 if FIT_CENTRE_OFFSET else 5

    needed = MIN_VISITS_WITH_DZ if use_z else MIN_VISITS_PER_MOON.get(moon, MIN_VISITS)

    if n < needed or np.ptp(t) <= 0 or n_coords * n <= n_par:
        return None

    weighted = (
        np.all(np.isfinite(sxi)) and np.all(sxi > 0)
        and np.all(np.isfinite(seta)) and np.all(seta > 0)
    )

    wx = 1.0 / sxi if weighted else np.ones(n)
    wy = 1.0 / seta if weighted else np.ones(n)

    if use_z:
        sz = np.hypot(sxi, seta) / np.sqrt(2.0) if weighted else np.ones(n)
        wz = 1.0 / sz if weighted else np.ones(n)
    else:
        wz = None

    # ---- period search: every period, nothing assumed -------------------
    series = [xi, eta] + ([z] if use_z else [])
    weights = [wx ** 2, wy ** 2] + ([wz ** 2] if use_z else [])
    span_days = float(np.ptp(t))
    p_max = max(MAX_PERIOD_SPAN_FACTOR * span_days, MAX_PERIOD_DAYS.get(moon, 0.0))
    periods = candidate_periods(t, series, weights, p_max)

    if not periods:
        return None

    def starting_values(period):
        """Orientation, size, tilt and phase from a linear fit at this period."""

        design = _basis(t, 1.0 / period)
        cx, *_ = np.linalg.lstsq(design * wx[:, None], xi * wx, rcond=None)
        cy, *_ = np.linalg.lstsq(design * wy[:, None], eta * wy, rcond=None)

        matrix = np.array([cx, cy])
        u_mat, singular, v_t = np.linalg.svd(matrix)

        a_start = max(float(singular[0]), 1e-3)
        k_start = float(singular[1] / singular[0]) if singular[0] > 0 else 0.0
        psi_start = float(np.arctan2(u_mat[1, 0], u_mat[0, 0]))
        phase_start = float(np.arctan2(v_t[0, 1], v_t[0, 0]))

        return a_start, min(k_start, 0.99), psi_start, phase_start

    span = float(np.ptp(t))
    p_lo = MIN_PERIOD_DAYS * 0.9
    p_hi = p_max * 1.1

    def unpack(p):
        if FIT_CENTRE_OFFSET:
            return p[:5], p[5], p[6]
        return p[:5], 0.0, 0.0

    lower = [0.0, -1.0, -np.pi, p_lo, -np.inf]
    upper = [np.inf, 1.0, np.pi, p_hi, np.inf]

    if FIT_CENTRE_OFFSET:
        lower += [-np.inf, -np.inf]
        upper += [np.inf, np.inf]

    signs = (1.0, -1.0) if use_z else (1.0,)

    best_by_candidate = []

    for period_start in periods:
        best_here = None

        for sign in signs:

            def residuals(p, sign=sign):
                (a, k, psi, period, phase), x0, y0 = unpack(p)
                mx, my = ellipse_model(t, a, k, psi, period, phase, x0, y0)
                parts = [(xi - mx) * wx, (eta - my) * wy]

                if use_z:
                    parts.append((z - depth_model(t, a, k, period, phase, sign)) * wz)

                return np.concatenate(parts)

            a_s, k_s, psi_s, phase_s = starting_values(period_start)

            for k_start in (k_s, -k_s):
                p0 = [a_s, k_start, psi_s, period_start, phase_s]

                if FIT_CENTRE_OFFSET:
                    p0 += [0.0, 0.0]

                p0[3] = float(np.clip(p0[3], p_lo * 1.001, p_hi * 0.999))

                try:
                    result = least_squares(
                        residuals, p0,
                        bounds=(lower, upper), x_scale="jac",
                        max_nfev=500,
                    )
                except (ValueError, RuntimeError):
                    continue

                if required_pole is not None:
                    x = result.x
                    depth_sign = sign if use_z else _dz_sign(t, z, x[0], x[1], x[3], x[4])
                    pole = _pole_vector(x[0], x[1], x[2], x[3], x[4], depth_sign or 1.0)
                    if _direction_agrees(pole, depth_sign is not None, required_pole) is False:
                        continue

                if best_here is None or result.cost < best_here[0].cost:
                    best_here = (result, sign)

        if best_here is not None:
            best_by_candidate.append(best_here)

    if not best_by_candidate:
        return None

    best_by_candidate.sort(key=lambda item: item[0].cost)
    best, sign = best_by_candidate[0]

    p = best.x
    chi2 = float(np.sum(best.fun ** 2))
    dof = n_coords * n - n_par
    chi2_red = chi2 / dof

    cov = np.linalg.pinv(best.jac.T @ best.jac)

    if not weighted:
        # No usable centroid errors: scale by the scatter of the fit.
        cov = cov * chi2_red
    else:
        # The centroid errors are trusted as a minimum. If the points scatter
        # about the orbit by more than those errors (chi2_red > 1), the
        # parameter errors are enlarged to match the real scatter; they are
        # never made smaller than the centroid errors imply.
        cov = cov * max(chi2_red, 1.0)

    err = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # Scale for judging aliases: with trusted errors the noise unit is at
    # least 1, so a lucky tiny chi-squared cannot make aliases look unlikely.
    scale = max(chi2_red, 1.0 if weighted else 1e-12)

    alternatives = []
    next_period, next_delta = np.nan, np.inf

    for other, _ in best_by_candidate[1:]:
        other_chi2 = float(np.sum(other.fun ** 2))
        other_period = float(other.x[3])
        delta = (other_chi2 - chi2) / scale

        if abs(other_period - p[3]) / p[3] < 0.01:
            continue

        if not np.isfinite(next_delta) or delta < next_delta:
            next_period, next_delta = other_period, delta

        if delta < ALIAS_DELTA_CHI2:
            alternatives.append((other_period, delta))

    at_bound = bool(
        np.isclose(p[3], p_lo, rtol=1e-3) or np.isclose(p[3], p_hi, rtol=1e-3)
    )

    if at_bound:
        period_status = "at edge of search range"
    elif alternatives:
        period_status = "ambiguous"
    else:
        period_status = "unique"

    # Sky-only fit: dz decides which half of the orbit is nearer Earth.
    sign_from_dz = False
    if not use_z:
        dz_sign = _dz_sign(t, z, p[0], p[1], p[3], p[4])
        if dz_sign is not None:
            sign, sign_from_dz = dz_sign, True

    psi_w, phase_w = _wrap(p[2], p[4])

    # _wrap shifts the phase by m*pi, which flips cos(theta) when m is odd,
    # so the depth sign has to flip with it to describe the same orbit.
    shift = int(np.floor((p[2] + np.pi / 2) / np.pi))
    sign_wrapped = sign * (-1.0) ** shift

    return {
        "a": p[0], "a_err": err[0],
        "k": p[1], "k_err": err[1],
        "psi": psi_w, "psi_err": err[2],
        "period": p[3], "period_err": err[3],
        "phase": phase_w,
        "x0": p[5] if FIT_CENTRE_OFFSET else 0.0,
        "y0": p[6] if FIT_CENTRE_OFFSET else 0.0,
        "chi2_red": chi2_red,
        "weighted": weighted,
        "used_dz": use_z,
        "depth_sign_from_dz": sign_from_dz,
        "has_3d": bool(use_z or sign_from_dz),
        "z_sign": sign_wrapped,
        "psi_raw": p[2], "phase_raw": p[4], "z_sign_raw": sign,
        "chi2": chi2, "dof": dof,
        "pole": _pole_vector(p[0], p[1], p[2], p[3], p[4], sign),
        "period_status": period_status,
        "alternatives": alternatives,
        "next_period": next_period,
        "next_delta": next_delta,
        "at_period_bound": at_bound,
    }


def kepler_E(mean_anomaly, e):
    """Solve E - e sin E = M for the eccentric anomaly (Newton iteration)."""

    m = np.mod(mean_anomaly, 2 * np.pi)
    big_e = m + e * np.sin(m)

    for _ in range(30):
        big_e = big_e - (big_e - e * np.sin(big_e) - m) / (1 - e * np.cos(big_e))

    return big_e


def ecc_model(t, a, e, psi, k, period, m0, omega, sign):
    """
    Keplerian orbit with the planet at the focus, seen at tilt k.

    Returns (xi, eta, z) in km. For e = 0 it reduces to the
    circular model above (with omega - m0 = pi/2 - phase).
    """

    mean = 2 * np.pi * np.asarray(t) / period + m0
    big_e = kepler_E(mean, e)

    p = a * (np.cos(big_e) - e)                     # towards the closest point
    q = -a * np.sqrt(1 - e * e) * np.sin(big_e)     # same sense as circular fit

    x1 = p * np.cos(omega) - q * np.sin(omega)      # along the line of nodes
    x2 = p * np.sin(omega) + q * np.cos(omega)      # across it, in the orbit plane

    xi = x1 * np.cos(psi) - k * x2 * np.sin(psi)
    eta = x1 * np.sin(psi) + k * x2 * np.cos(psi)
    z = sign * np.sqrt(max(1.0 - k * k, 0.0)) * x2

    return xi, eta, z


def fit_eccentric(vis, circ, moon=None):
    """
    Fit a Kepler orbit (adds eccentricity e, the direction of closest
    approach and the phase) starting from the circular solution.

    Returns a dict, or None. The period is only allowed to move 5% from the
    circular fit, so this refines the orbit and cannot jump to an alias.
    The improvement over the circular fit is judged with an F-test, which
    does not depend on knowing the absolute size of the errors.
    """

    t = vis["t"].to_numpy(dtype=float)
    xi = vis["xi"].to_numpy(dtype=float)
    eta = vis["eta"].to_numpy(dtype=float)
    sxi = vis["sxi"].to_numpy(dtype=float)
    seta = vis["seta"].to_numpy(dtype=float)
    z = vis["z"].to_numpy(dtype=float)

    n = len(t)
    use_z = circ["used_dz"]
    n_coords = 3 if use_z else 2
    n_par = 7
    dof = n_coords * n - n_par

    # Seven free parameters need a reasonable number of visits; with fewer
    # the eccentricity is not constrained and would only be fitting noise.
    minimum = ECCENTRIC_MIN_VISITS.get(moon)
    if minimum is not None:
        too_few = n < minimum or dof <= 1
    else:
        too_few = n < 6 or dof <= 1 or (not use_z and n < 8)
    if too_few:
        return None

    weighted = circ["weighted"]
    wx = 1.0 / sxi if weighted else np.ones(n)
    wy = 1.0 / seta if weighted else np.ones(n)

    if use_z:
        sz = np.hypot(sxi, seta) / np.sqrt(2.0) if weighted else np.ones(n)
        wz = 1.0 / sz if weighted else np.ones(n)

    period0 = circ["period"]
    lower = [0.0, 0.0, -np.inf, -1.0, period0 * 0.95, -np.inf, -np.inf]
    upper = [np.inf, 0.6, np.inf, 1.0, period0 * 1.05, np.inf, np.inf]

    best = None

    for sign in ((1.0, -1.0) if use_z else (1.0,)):

        def residuals(p, sign=sign):
            a, e, psi, k, period, m0, omega = p
            mx, my, mz = ecc_model(t, a, e, psi, k, period, m0, omega, sign)
            parts = [(xi - mx) * wx, (eta - my) * wy]

            if use_z:
                parts.append((z - mz) * wz)

            return np.concatenate(parts)

        for m0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for e0 in (0.02, 0.08):
                omega0 = m0 + np.pi / 2 - circ["phase_raw"]
                p0 = [circ["a"], e0, circ["psi_raw"], circ["k"],
                      period0, m0, omega0]

                try:
                    result = least_squares(
                        residuals, p0, bounds=(lower, upper), x_scale="jac", max_nfev=400,
                    )
                except (ValueError, RuntimeError):
                    continue

                if best is None or result.cost < best[0].cost:
                    best = (result, sign)

    if best is None:
        return None

    result, sign = best
    p = result.x
    chi2 = float(np.sum(result.fun ** 2))
    chi2_red = chi2 / dof

    # Sky-only fit: dz decides which half of the orbit is nearer Earth.
    if not use_z and np.isfinite(z).any():
        ok = np.isfinite(z)
        mz = ecc_model(t, *p, 1.0)[2]
        sign = 1.0 if float(np.sum(z[ok] * mz[ok])) >= 0 else -1.0

    cov = np.linalg.pinv(result.jac.T @ result.jac)
    # Conservative: if the model does not fit within the stated errors,
    # inflate the parameter errors by the misfit.
    cov = cov * max(chi2_red, 1.0 if weighted else 1e-12) if weighted else cov * chi2_red
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))

    delta = circ["chi2"] - chi2
    extra = n_par - 5

    if delta > 0 and chi2 > 0:
        f_value = (delta / extra) / (chi2 / dof)
        p_value = float(f_distribution.sf(f_value, extra, dof))
    else:
        p_value = 1.0

    return {
        "a": p[0], "a_err": err[0],
        "e": p[1], "e_err": err[1],
        "psi": p[2], "k": p[3],
        "period": p[4], "period_err": err[4],
        "m0": p[5], "omega": p[6], "sign": sign,
        "chi2": chi2, "chi2_red": chi2_red, "dof": dof,
        "delta_chi2": float(delta), "p_value": p_value,
    }


def ecc_xyz(ecc, t):
    """Eccentric-fit position (xi, eta, z), in km."""

    return ecc_model(
        t, ecc["a"], ecc["e"], ecc["psi"], ecc["k"], ecc["period"],
        ecc["m0"], ecc["omega"], ecc["sign"],
    )


def model_from_fit(fit, t):
    return ellipse_model(
        t, fit["a"], fit["k"], fit["psi"], fit["period"], fit["phase"],
        fit["x0"], fit["y0"],
    )


# ============================================================
# PLOTS
# ============================================================

def _km_scales(group, parent):
    """
    km per arcsec for every image (from that night's planet distance), and
    the factor that turns the fitted model into km (1: the fit is in km).
    Returns (km_each, km_ref), or (None, None) if no distance is known.
    """

    dsat = (
        group["dsat_km"].to_numpy(dtype=float)
        if "dsat_km" in group else np.full(len(group), np.nan)
    )
    finite = dsat[np.isfinite(dsat)]

    if len(finite):
        d_ref = float(finite.mean())
    else:
        au = FALLBACK_PLANET_DISTANCE_AU.get(parent)
        if au is None:
            return None, None
        d_ref = au * 1.495978707e8

    km_each = np.where(np.isfinite(dsat), dsat, d_ref) / ARCSEC_PER_RAD
    return km_each, MODEL_KM_PER_UNIT


def _sky_axes_labels(ax, parent="planet", in_km=True):
    # Projected distance from the planet on the sky, along the RA (east)
    # and Dec (north) directions. Each night is converted to km with that
    # night's distance, so a change in distance does not change the size.
    unit = "10$^3$ km" if in_km else "arcsec"
    ax.set_xlabel(f"Distance east of {parent.capitalize()} ({unit})")
    ax.set_ylabel(f"Distance north of {parent.capitalize()} ({unit})")
    ax.invert_xaxis()      # east on the left, as on the sky
    ax.set_aspect("equal", adjustable="datalim")


def plot_moon_year(group, fit, moon, year, parent, origin, path):
    """2 x 2 figure: sky-plane orbit, separation, RA(t), Dec(t)."""

    t = group["t"].to_numpy()

    # Everything is plotted as distance (thousands of km), not angle: each
    # image is converted with that night's planet distance; the model is
    # already in km.
    km_each, km_ref = _km_scales(group, parent)
    in_km = km_each is not None
    if in_km:
        each = km_each / 1e3
        ref = km_ref / 1e3
        unit, unit_short = "10$^3$ km", "×10$^3$ km"
    else:
        each = np.ones(len(group))
        ref = 1.0
        unit, unit_short = "arcsec", "″"

    xi = group["sky_x_arcsec"].to_numpy(dtype=float) * each
    eta = group["sky_y_arcsec"].to_numpy(dtype=float) * each
    sep = group["separation_arcsec"].to_numpy(dtype=float) * each
    sxi = group["sigma_sky_x"].to_numpy(dtype=float) * each
    seta = group["sigma_sky_y"].to_numpy(dtype=float) * each
    ssep = group["error_arcsec"].to_numpy(dtype=float) * each

    ecc = fit.get("ecc") if fit is not None else None

    def model_xy(tt):
        mx, my = model_from_fit(fit, tt)
        return mx * ref, my * ref

    def ecc_xy(tt):
        x, y, _ = ecc_xyz(ecc, tt)
        return x * ref, y * ref

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax_sky, ax_sep, ax_xi, ax_eta = (
        axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    )

    def bars(x, y, err):
        return np.where(np.isfinite(err), err, 0.0)

    # ---- sky-plane orbit ------------------------------------
    ax_sky.errorbar(
        xi, eta, xerr=bars(xi, xi, sxi), yerr=bars(eta, eta, seta),
        fmt="none", ecolor="0.6", zorder=2,
    )
    sc = ax_sky.scatter(
        xi, eta, c=t, cmap="viridis", s=36, zorder=3,
        label="Observed position",
    )
    ax_sky.plot(
        0, 0, "o", color="gold", mec="k", ms=12, zorder=4,
        label=parent.capitalize(),
    )
    cbar = fig.colorbar(sc, ax=ax_sky, fraction=0.046, pad=0.04)
    cbar.set_label("Days since first image")

    if fit is not None:
        tt = np.linspace(0, fit["period"], 600)
        ex, ey = model_xy(tt)
        ax_sky.plot(ex, ey, "--", color="tab:red", lw=1.5, label="Fitted orbit")

        mx, my = model_xy(t)
        for x1, y1, x2, y2 in zip(xi, eta, mx, my):
            ax_sky.plot([x1, x2], [y1, y2], "-", color="tab:red", lw=1.1)

    if ecc is not None:
        ex2, ey2 = ecc_xy(np.linspace(0, ecc["period"], 600))
        ax_sky.plot(ex2, ey2, "-", color="tab:orange", lw=1.7,
                    label=f"Eccentric fit (e = {ecc['e']:.3f})")

    _sky_axes_labels(ax_sky, parent, in_km)
    ax_sky.legend(fontsize=8, loc="upper right")

    # ---- model time grid ------------------------------------
    t_end = t.max()
    if fit is not None and EXTEND_MODEL_TO_FULL_PERIOD:
        t_end = max(t_end, t.min() + fit["period"])
    tg = np.linspace(t.min(), t_end, 1500)

    # ---- separation -----------------------------------------
    ax_sep.errorbar(
        t, sep, yerr=bars(sep, sep, ssep), fmt="o", capsize=3,
        label="Observed separation",
    )
    if fit is not None:
        gx, gy = model_xy(tg)
        ax_sep.plot(tg, np.hypot(gx, gy), "-", color="tab:red", label="Model")
        ax_sep.axhline(
            fit["a"] * ref, ls=":", color="k", lw=1,
            label=f"a = {fit['a'] * ref:,.1f} {unit_short} (max)",
        )
        ax_sep.axhline(
            abs(fit["k"]) * fit["a"] * ref, ls=":", color="tab:blue", lw=1,
            label=f"b = {abs(fit['k']) * fit['a'] * ref:,.1f} {unit_short} (min)",
        )
    ax_sep.set_xlabel("Days since first image")
    ax_sep.set_ylabel(f"Distance from {parent.capitalize()} on the sky ({unit})")
    ax_sep.set_ylim(bottom=0)
    ax_sep.legend(fontsize=8)

    # ---- RA and Dec against time ----------------------------
    for ax, data, err, name, comp in (
        (ax_xi, xi, sxi, f"Distance east of {parent.capitalize()} ({unit})", 0),
        (ax_eta, eta, seta, f"Distance north of {parent.capitalize()} ({unit})", 1),
    ):
        ax.errorbar(
            t, data, yerr=bars(data, data, err), fmt="o", capsize=3,
            label="Observed",
        )
        if fit is not None:
            ax.plot(
                tg, model_xy(tg)[comp], "-", color="tab:red",
                label="Circular model",
            )

            if ecc is not None:
                ax.plot(
                    tg, ecc_xy(tg)[comp], "-", color="tab:orange",
                    label="Eccentric model",
                )
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("Days since first image")
        ax.set_ylabel(name)
        ax.legend(fontsize=8)

    if fit is not None:
        tilt = np.degrees(np.arcsin(min(abs(fit["k"]), 1.0)))
        title = (
            f"{moon.capitalize()} {year}:  a = {fit['a'] * ref:,.1f} ± "
            f"{fit['a_err'] * ref:,.1f} {unit_short},  b/a = {abs(fit['k']):.3f} "
            f"(tilt {tilt:.1f}°),  P = {fit['period']:.4f} ± "
            f"{fit['period_err']:.4f} d ({fit['period_status']}, "
            f"{'with dz' if fit['used_dz'] else 'sky only'}),  "
            f"χ²$_{{red}}$ = {fit['chi2_red']:.2f}"
        )
    else:
        title = f"{moon.capitalize()} {year}: no orbit fit (too few separate visits)"

    fig.text(
        0.5, 0.005,
        f"Origin of time axis: {origin:%Y-%m-%d %H:%M}.   Distances are projected "
        f"on the sky (east = RA, north = Dec), each image converted with that "
        f"night's distance to {parent.capitalize()}.   Error bars at true size.",
        ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    _style_axes(*axes.flat)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _errors_km(group, parent):
    """
    Error bars (east, north, depth) in km for the images that have dz,
    in the same order as the observed points on the 3D plots.
    Returns None if the moon has no dz values. Missing errors are NaN.
    """

    if "dz_km" not in group or not np.isfinite(group["dz_km"]).any():
        return None

    good = np.isfinite(group["dz_km"].to_numpy(dtype=float))

    dsat = (
        group["dsat_km"].to_numpy(dtype=float)
        if "dsat_km" in group else np.full(len(group), np.nan)
    )
    finite = dsat[np.isfinite(dsat)]

    if len(finite):
        fallback = float(finite.mean())
    else:
        au = FALLBACK_PLANET_DISTANCE_AU.get(parent)
        if au is None:
            return None
        fallback = au * 1.495978707e8

    km_each = np.where(np.isfinite(dsat), dsat, fallback)[good] / ARCSEC_PER_RAD
    sx, sy = sky_errors(group)
    ex = sx[good] * km_each
    ey = sy[good] * km_each
    ez = np.full(int(good.sum()), np.nan if DZ_ERROR_KM is None else float(DZ_ERROR_KM))

    return ex, ey, ez


def _bars(values):
    """Error array for matplotlib: None if nothing usable, NaN drawn as zero."""

    if values is None or not np.isfinite(values).any():
        return None

    return np.where(np.isfinite(values), values, 0.0)


def _error_note(ex, ey, ez):
    """One line saying how big the error bars are (they are often tiny)."""

    parts = []

    for name, values in (("east", ex), ("north", ey)):
        if values is not None and np.isfinite(values).any():
            parts.append(f"{name} ±{np.nanmedian(values):,.0f} km")

    if ez is not None and np.isfinite(ez).any():
        parts.append(f"depth ±{np.nanmedian(ez):,.0f} km")
    else:
        parts.append("depth: from ephemeris, no measured error")

    if not parts:
        return ""

    return "Typical error bars: " + ", ".join(parts)


def plot_residuals(group, fit, moon, year, parent, path):
    """
    Measured minus fitted position for every image, in km, with the error
    bars at true size. On this zoomed-in scale the errors are visible, and it
    shows directly whether the points agree with the orbit within them.
    """

    if fit is None:
        return

    dsat = (
        group["dsat_km"].to_numpy(dtype=float)
        if "dsat_km" in group else np.full(len(group), np.nan)
    )
    finite = dsat[np.isfinite(dsat)]

    if len(finite):
        d_ref = float(finite.mean())
    else:
        au = FALLBACK_PLANET_DISTANCE_AU.get(parent)
        if au is None:
            print(f"No residual plot for {moon} {year}: planet distance unknown.")
            return
        d_ref = au * 1.495978707e8

    km_ref = MODEL_KM_PER_UNIT        # the fit is already in km
    km_each = np.where(np.isfinite(dsat), dsat, d_ref) / ARCSEC_PER_RAD

    t = group["t"].to_numpy(dtype=float)
    obs_x = group["sky_x_arcsec"].to_numpy(dtype=float) * km_each
    obs_y = group["sky_y_arcsec"].to_numpy(dtype=float) * km_each
    obs_z = (
        group["dz_km"].to_numpy(dtype=float)
        if "dz_km" in group else np.full(len(group), np.nan)
    )
    sx, sy = sky_errors(group)
    err_x, err_y = sx * km_each, sy * km_each
    err_z = np.full(len(group), np.nan if DZ_ERROR_KM is None else float(DZ_ERROR_KM))

    ecc = fit.get("ecc")

    if ecc is not None:
        mx, my, mz = ecc_xyz(ecc, t)
        model_name = f"eccentric fit (e = {ecc['e']:.3f})"
    else:
        mx, my = model_from_fit(fit, t)
        sign = fit["z_sign"]

        if not fit["used_dz"] and np.isfinite(obs_z).any():
            ok = np.isfinite(obs_z)
            trials = [
                (np.sum((obs_z[ok] / km_ref - depth_model(
                    t[ok], fit["a"], fit["k"], fit["period"], fit["phase"], tr
                )) ** 2), tr)
                for tr in (1.0, -1.0)
            ]
            sign = min(trials)[1]

        mz = depth_model(t, fit["a"], fit["k"], fit["period"], fit["phase"], sign)
        model_name = "circular fit"

    res = [obs_x - mx * km_ref, obs_y - my * km_ref, obs_z - mz * km_ref]
    errs = [err_x, err_y, err_z]
    names = ["East", "North", "Depth (towards Earth)"]
    have_z = np.isfinite(res[2]).any()

    fig = plt.figure(figsize=(13, 8.5))
    grid = fig.add_gridspec(3 if have_z else 2, 2, width_ratios=[1.6, 1])
    axes = [fig.add_subplot(grid[i, 0]) for i in range(3 if have_z else 2)]
    ax_map = fig.add_subplot(grid[:2, 1])

    unit = 1e3      # thousand km
    for ax, r, e, name in zip(axes, res, errs, names):
        ok = np.isfinite(r)
        bar = _bars(e[ok]) if np.isfinite(e[ok]).any() else None
        ax.axhline(0, color="tab:red", lw=1.5, label="Fitted orbit")
        ax.errorbar(
            t[ok], r[ok] / unit, yerr=None if bar is None else bar / unit,
            fmt="o", ms=5, color="tab:blue", ecolor="0.2", elinewidth=1.2,
            capsize=4, label="Measured minus fitted",
        )
        rms = float(np.sqrt(np.mean(r[ok] ** 2))) if ok.any() else np.nan
        text = f"scatter (rms) {rms:,.0f} km"
        if bar is not None:
            text += f";  typical error bar ±{np.median(bar):,.0f} km"
        elif name.startswith("Depth"):
            text += ";  no measured error (ephemeris)"
        ax.text(0.01, 0.95, text, transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_ylabel(f"{name}\nresidual (10$^3$ km)")
        span = np.nanmax(np.abs(r[ok]) + (bar if bar is not None else 0)) / unit
        ax.set_ylim(-1.25 * span, 1.25 * span)

    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Days since first image")

    ok = np.isfinite(res[0]) & np.isfinite(res[1])
    ax_map.axhline(0, color="0.7", lw=1.1)
    ax_map.axvline(0, color="0.7", lw=1.1)
    ax_map.errorbar(
        res[0][ok] / unit, res[1][ok] / unit,
        xerr=_bars(err_x[ok]) / unit if _bars(err_x[ok]) is not None else None,
        yerr=_bars(err_y[ok]) / unit if _bars(err_y[ok]) is not None else None,
        fmt="none", ecolor="0.2", elinewidth=1.1, capsize=3, zorder=2,
    )
    sc = ax_map.scatter(res[0][ok] / unit, res[1][ok] / unit, c=t[ok],
                        cmap="viridis", s=36, zorder=3)
    ax_map.plot(0, 0, "+", color="tab:red", ms=14, mew=1.6, zorder=4)
    lim = 1.2 * np.nanmax(np.abs(np.concatenate([res[0][ok], res[1][ok]]))
                          + np.nanmax(np.nan_to_num(np.concatenate([err_x[ok], err_y[ok]])))) / unit
    ax_map.set_xlim(-lim, lim)
    ax_map.set_ylim(-lim, lim)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("East residual (10$^3$ km)")
    ax_map.set_ylabel("North residual (10$^3$ km)")
    fig.colorbar(sc, ax=ax_map, label="Days since first image", shrink=0.8)

    fig.text(
        0.99, 0.01,
        "If the errors described the scatter, about two thirds of the bars would cross the red line.",
        ha="right", va="bottom", fontsize=8, color="0.3",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _style_axes(*(axes + [ax_map]))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_orbit_3d(group, fit, moon, year, parent, origin, path):
    """
    3D orbit diagram with the planet at the centre.

    Axes (kilometres): East, North, and depth towards Earth (dz). Four
    views: 3D, the view from Earth (what the telescope sees), east against
    depth, and north against depth. The east-depth view is the closest to a
    top-down view of the orbit, because the orbit is nearly edge-on from
    Earth.
    """

    if "dz_km" not in group or not np.isfinite(group["dz_km"]).any():
        print(
            f"No 3D plot for {moon} {year}: no usable dz values "
            "(need a dz column in relative_positions.csv)."
        )
        return

    dsat = (
        group["dsat_km"].to_numpy(dtype=float)
        if "dsat_km" in group else np.array([np.nan])
    )
    dsat = dsat[np.isfinite(dsat)]

    approximate = len(dsat) == 0

    if approximate:
        au = FALLBACK_PLANET_DISTANCE_AU.get(parent)

        if au is None:
            print(
                f"No 3D plot for {moon} {year}: no dSat column and no "
                f"fallback distance for '{parent}' (add it to "
                "FALLBACK_PLANET_DISTANCE_AU or give the moon a parent in "
                "PARENT_BODY)."
            )
            return

        distance_km = au * 1.495978707e8
    else:
        distance_km = float(dsat.mean())

    km = distance_km / ARCSEC_PER_RAD     # km per arcsecond

    good = np.isfinite(group["dz_km"].to_numpy(dtype=float))
    # Each image uses the planet's distance on its own night.
    if "dsat_km" in group:
        km_each = group["dsat_km"].to_numpy(dtype=float)[good] / ARCSEC_PER_RAD
        km_each = np.where(np.isfinite(km_each), km_each, km)
    else:
        km_each = km
    obs_x = group["sky_x_arcsec"].to_numpy(dtype=float)[good] * km_each
    obs_y = group["sky_y_arcsec"].to_numpy(dtype=float)[good] * km_each
    obs_z = group["dz_km"].to_numpy(dtype=float)[good]
    obs_t = group["t"].to_numpy(dtype=float)[good]
    km = MODEL_KM_PER_UNIT        # the fitted model is already in km

    # Fitted orbit as a 3D circle (km).
    curve = None

    if fit is not None:
        tt = np.linspace(0, fit["period"], 600)
        cx, cy = model_from_fit(fit, tt)

        # Direction of travel along the line of sight is fixed by the fit
        # (from dz); otherwise choose the sign that matches dz.
        if fit.get("has_3d"):
            sign = fit["z_sign"]
        else:
            z_obs_arc = obs_z / km
            theta_t = obs_t
            candidates = []

            for trial in (1.0, -1.0):
                model = depth_model(
                    theta_t, fit["a"], fit["k"], fit["period"],
                    fit["phase"], trial,
                )
                candidates.append((np.sum((z_obs_arc - model) ** 2), trial))

            sign = min(candidates)[1]

        cz = depth_model(
            tt, fit["a"], fit["k"], fit["period"], fit["phase"], sign
        )
        curve = (cx * km, cy * km, cz * km)

    ecc_curve = None
    ecc = fit.get("ecc") if fit is not None else None

    if ecc is not None:
        ex, ey, ez = ecc_xyz(ecc, np.linspace(0, ecc["period"], 600))
        ecc_curve = (ex * km, ey * km, ez * km)

    # Equal-scale limits in all three directions.
    pieces = [obs_x, obs_y, obs_z]
    if curve is not None:
        pieces += list(curve)
    if ecc_curve is not None:
        pieces += list(ecc_curve)
    radius = 1.08 * max(float(np.max(np.abs(a))) for a in pieces)

    fig = plt.figure(figsize=(13, 10))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    ax_sky = fig.add_subplot(2, 2, 2)
    ax_top = fig.add_subplot(2, 2, 3)
    ax_side = fig.add_subplot(2, 2, 4)

    scale = 1e6   # show megametres

    errors = _errors_km(group, parent)
    err_x, err_y, err_z = errors if errors is not None else (None, None, None)
    bx, by, bz = _bars(err_x), _bars(err_y), _bars(err_z)

    # ---- 3D ----
    if bx is not None or by is not None or bz is not None:
        ax3.errorbar(
            obs_x / scale, obs_y / scale, obs_z / scale,
            xerr=None if bx is None else bx / scale,
            yerr=None if by is None else by / scale,
            zerr=None if bz is None else bz / scale,
            fmt="none", ecolor=ERRORBAR_COLOUR, elinewidth=0.9, capsize=2,
        )
    ax3.scatter(
        obs_x / scale, obs_y / scale, obs_z / scale,
        c=obs_t, cmap="viridis", s=34, depthshade=False, label="Observed",
    )
    if curve is not None:
        ax3.plot(
            curve[0] / scale, curve[1] / scale, curve[2] / scale,
            "--", color="tab:red", lw=1.5, label="Fitted orbit",
        )
    if ecc_curve is not None:
        ax3.plot(
            ecc_curve[0] / scale, ecc_curve[1] / scale, ecc_curve[2] / scale,
            "-", color="tab:orange", lw=1.7,
            label=f"Eccentric fit (e = {ecc['e']:.3f})",
        )
    ax3.scatter([0], [0], [0], color="gold", edgecolor="k", s=140,
                label=parent.capitalize())
    ax3.plot([0, 0], [0, 0], [0, radius / scale], color="0.4", lw=1)
    ax3.text(0, 0, radius / scale, " to Earth", fontsize=8)
    ax3.set_xlim(-radius / scale, radius / scale)
    ax3.set_ylim(-radius / scale, radius / scale)
    ax3.set_zlim(-radius / scale, radius / scale)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel("East (10$^6$ km)")
    ax3.set_ylabel("North (10$^6$ km)")
    ax3.set_zlabel("Towards Earth (10$^6$ km)")
    ax3.view_init(elev=22, azim=-60)
    ax3.legend(fontsize=7, loc="upper left")

    def panel(ax, xs, ys, cxs, cys, xlabel, ylabel, title, ecc_xy=None,
              xerr=None, yerr=None):
        if xerr is not None or yerr is not None:
            ax.errorbar(
                xs / scale, ys / scale,
                xerr=None if xerr is None else xerr / scale,
                yerr=None if yerr is None else yerr / scale,
                fmt="none", ecolor=ERRORBAR_COLOUR, elinewidth=0.9,
                capsize=2, zorder=2,
            )
        ax.scatter(xs / scale, ys / scale, c=obs_t, cmap="viridis", s=34,
                   zorder=3)
        if cxs is not None:
            ax.plot(cxs / scale, cys / scale, "--", color="tab:red", lw=1.5)
        if ecc_xy is not None:
            ax.plot(ecc_xy[0] / scale, ecc_xy[1] / scale, "-",
                    color="tab:orange", lw=1.7)
        ax.plot(0, 0, "o", color="gold", mec="k", ms=11, zorder=4)
        ax.set_xlim(-radius / scale, radius / scale)
        ax.set_ylim(-radius / scale, radius / scale)
        ax.set_aspect("equal")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    cxk, cyk, czk = curve if curve is not None else (None, None, None)

    ec = ecc_curve

    panel(ax_sky, obs_x, obs_y, cxk, cyk,
          "East (10$^6$ km)", "North (10$^6$ km)", "View from Earth",
          None if ec is None else (ec[0], ec[1]), xerr=bx, yerr=by)
    panel(ax_top, obs_x, obs_z, cxk, czk,
          "East (10$^6$ km)", "Towards Earth (10$^6$ km)",
          "East vs depth (closest to a top-down view)",
          None if ec is None else (ec[0], ec[2]), xerr=bx, yerr=bz)
    panel(ax_side, obs_y, obs_z, cyk, czk,
          "North (10$^6$ km)", "Towards Earth (10$^6$ km)",
          "Side view (north vs depth)",
          None if ec is None else (ec[1], ec[2]), xerr=by, yerr=bz)
    ax_top.invert_xaxis()

    note = _error_note(err_x, err_y, err_z)
    if note:
        fig.text(0.5, 0.008, note + ".  Error bars at true size.",
                 ha="center", va="bottom", fontsize=8, color="0.3")

    title = f"{moon.capitalize()} {year}: orbit around {parent.capitalize()}"
    if fit is not None:
        title += (
            f"   (P = {fit['period']:.3f} d, {fit['period_status']}, "
            f"{'with dz' if fit['used_dz'] else 'sky only'})"
        )
    if approximate:
        title += "\napproximate scale: no dSat column, assumed distance used"

    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    _style_axes(ax3, ax_sky, ax_top, ax_side)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _geometry_km(group, fit, parent):
    """
    Observed points and fitted 3D orbit of one moon, in km.

    Returns (obs_x, obs_y, obs_z, obs_t, curve, approximate) where curve is
    (x, y, z) arrays or None, and approximate says whether the fallback
    planet distance was used. Returns None if the moon has no dz values or
    no distance can be found.
    """

    if "dz_km" not in group or not np.isfinite(group["dz_km"]).any():
        return None

    dsat = (
        group["dsat_km"].to_numpy(dtype=float)
        if "dsat_km" in group else np.array([np.nan])
    )
    dsat = dsat[np.isfinite(dsat)]
    approximate = len(dsat) == 0

    if approximate:
        au = FALLBACK_PLANET_DISTANCE_AU.get(parent)

        if au is None:
            return None

        distance_km = au * 1.495978707e8
    else:
        distance_km = float(dsat.mean())

    km = distance_km / ARCSEC_PER_RAD

    good = np.isfinite(group["dz_km"].to_numpy(dtype=float))
    # Each image uses the planet's distance on its own night.
    if "dsat_km" in group:
        km_each = group["dsat_km"].to_numpy(dtype=float)[good] / ARCSEC_PER_RAD
        km_each = np.where(np.isfinite(km_each), km_each, km)
    else:
        km_each = km
    obs_x = group["sky_x_arcsec"].to_numpy(dtype=float)[good] * km_each
    obs_y = group["sky_y_arcsec"].to_numpy(dtype=float)[good] * km_each
    obs_z = group["dz_km"].to_numpy(dtype=float)[good]
    obs_t = group["t"].to_numpy(dtype=float)[good]
    km = MODEL_KM_PER_UNIT        # the fitted model is already in km

    curve = None
    ecc_curve = None

    if fit is not None:
        tt = np.linspace(0, fit["period"], 600)
        cx, cy = model_from_fit(fit, tt)

        if fit["used_dz"]:
            sign = fit["z_sign"]
        else:
            trials = []

            for trial in (1.0, -1.0):
                model = depth_model(
                    obs_t, fit["a"], fit["k"], fit["period"],
                    fit["phase"], trial,
                )
                trials.append((np.sum((obs_z / km - model) ** 2), trial))

            sign = min(trials)[1]

        cz = depth_model(
            tt, fit["a"], fit["k"], fit["period"], fit["phase"], sign
        )
        curve = (cx * km, cy * km, cz * km)

        if fit.get("ecc") is not None:
            ecc = fit["ecc"]
            ex, ey, ez = ecc_xyz(ecc, np.linspace(0, ecc["period"], 600))
            ecc_curve = (ex * km, ey * km, ez * km)

    return obs_x, obs_y, obs_z, obs_t, curve, approximate, ecc_curve


def plot_system_3d(groups, fits, parent, year, path):
    """
    All moons of one planet on a single 3D diagram, to scale.

    `groups` and `fits` map moon name to its table of images and its fit.
    Axes (km): East, North, depth towards Earth. A second panel shows the
    view from Earth and a third the east-depth view.
    """

    moons = [
        m for m in groups
        if PARENT_BODY_LOOKUP.get(m) == parent
    ]

    pieces = {}
    approximate = False

    for moon in moons:
        geometry = _geometry_km(groups[moon], fits.get(moon), parent)

        if geometry is not None:
            pieces[moon] = geometry
            approximate = approximate or geometry[5]

    if not pieces:
        print(
            f"No 3D system plot for {parent} {year}: no moon has usable "
            "dz values."
        )
        return

    arrays = []

    for obs_x, obs_y, obs_z, _, curve, _, ecc_c in pieces.values():
        arrays += [obs_x, obs_y, obs_z]
        if curve is not None:
            arrays += list(curve)
        if ecc_c is not None:
            arrays += list(ecc_c)

    radius = 1.08 * max(float(np.max(np.abs(a))) for a in arrays)
    scale = 1e6

    colours = plt.cm.tab10(np.arange(len(pieces)) % 10)

    fig = plt.figure(figsize=(14, 7))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax_sky = fig.add_subplot(2, 4, 3)
    ax_top = fig.add_subplot(2, 4, 4)
    ax_note = fig.add_subplot(2, 2, 4)
    ax_note.axis("off")


    # Planet drawn to scale.
    r_planet = PLANET_RADIUS_KM.get(parent, 0.0) / scale
    if r_planet > 0:
        u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        ax3.plot_surface(
            r_planet * np.cos(u) * np.sin(v),
            r_planet * np.sin(u) * np.sin(v),
            r_planet * np.cos(v),
            color="gold", alpha=0.9, linewidth=0,
        )

    all_sky_errors = []

    for colour, (moon, geom) in zip(colours, pieces.items()):
        obs_x, obs_y, obs_z, _, curve, _, ecc_c = geom

        errors = _errors_km(groups[moon], parent)
        err_x, err_y, err_z = errors if errors is not None else (None, None, None)
        bx, by, bz = _bars(err_x), _bars(err_y), _bars(err_z)
        for values in (err_x, err_y):
            if values is not None and np.isfinite(values).any():
                all_sky_errors.append(values[np.isfinite(values)])

        if bx is not None or by is not None or bz is not None:
            ax3.errorbar(
                obs_x / scale, obs_y / scale, obs_z / scale,
                xerr=None if bx is None else bx / scale,
                yerr=None if by is None else by / scale,
                zerr=None if bz is None else bz / scale,
                fmt="none", ecolor=colour, elinewidth=0.8, capsize=1.5,
            )
            ax_sky.errorbar(
                obs_x / scale, obs_y / scale,
                xerr=None if bx is None else bx / scale,
                yerr=None if by is None else by / scale,
                fmt="none", ecolor=colour, elinewidth=0.8, capsize=1.5,
            )
            ax_top.errorbar(
                obs_x / scale, obs_z / scale,
                xerr=None if bx is None else bx / scale,
                yerr=None if bz is None else bz / scale,
                fmt="none", ecolor=colour, elinewidth=0.8, capsize=1.5,
            )

        ax3.scatter(
            obs_x / scale, obs_y / scale, obs_z / scale,
            color=colour, s=22, depthshade=False, label=moon.capitalize(),
        )
        ax_sky.scatter(obs_x / scale, obs_y / scale, color=colour, s=14)
        ax_top.scatter(obs_x / scale, obs_z / scale, color=colour, s=14)

        if curve is not None:
            ax3.plot(
                curve[0] / scale, curve[1] / scale, curve[2] / scale,
                "--", color=colour, lw=1,
            )
            ax_sky.plot(curve[0] / scale, curve[1] / scale, "--",
                        color=colour, lw=0.9)
            ax_top.plot(curve[0] / scale, curve[2] / scale, "--",
                        color=colour, lw=0.9)

        if ecc_c is not None:
            # Same curve as in the moon's own plot: circular fit dashed,
            # eccentric fit solid.
            ax3.plot(ecc_c[0] / scale, ecc_c[1] / scale, ecc_c[2] / scale,
                     "-", color=colour, lw=1.6)
            ax_sky.plot(ecc_c[0] / scale, ecc_c[1] / scale, "-",
                        color=colour, lw=1.3)
            ax_top.plot(ecc_c[0] / scale, ecc_c[2] / scale, "-",
                        color=colour, lw=1.3)

    ax3.plot([0, 0], [0, 0], [0, radius / scale], color="0.4", lw=1)
    ax3.text(0, 0, radius / scale, " to Earth", fontsize=8)
    lim = radius / scale
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim)
    ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel("East (10$^6$ km)")
    ax3.set_ylabel("North (10$^6$ km)")
    ax3.set_zlabel("Towards Earth (10$^6$ km)")
    ax3.view_init(elev=22, azim=-60)
    ax3.legend(fontsize=8, loc="upper left")
    for ax, title, xlabel, ylabel in (
        (ax_sky, "From Earth", "East", "North"),
        (ax_top, "East vs depth", "East", "Towards Earth"),
    ):
        ax.plot(0, 0, "o", color="gold", mec="k", ms=8, zorder=4)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{xlabel} (10$^6$ km)")
        ax.set_ylabel(f"{ylabel} (10$^6$ km)")

    ax_top.invert_xaxis()

    lines = []
    for moon in pieces:
        fit = fits.get(moon)
        if fit is None:
            lines.append(f"{moon.capitalize()}: not fitted (points only)")
        else:
            lines.append(
                f"{moon.capitalize()}: P = {fit['period']:.3f} d "
                f"({fit['period_status']})"
            )
            ecc = fit.get("ecc")

            if ecc is not None:
                lines.append(
                    f"   eccentric fit: P = {ecc['period']:.3f} d, "
                    f"e = {ecc['e']:.3f}  (solid line; dashed = circular)"
                )

    if all_sky_errors:
        typical = float(np.median(np.concatenate(all_sky_errors)))
        lines.append("")
        lines.append(f"Error bars: east/north typically ±{typical:,.0f} km")
        lines.append("            (drawn at true size)")
        lines.append(
            f"            depth ±{float(DZ_ERROR_KM):,.0f} km" if DZ_ERROR_KM is not None
            else "            depth from ephemeris (no measured error)"
        )

    ax_note.text(0.0, 1.0, "\n".join(lines), va="top", fontsize=9,
                 family="monospace")

    title = f"{parent.capitalize()} system, {year}"
    if approximate:
        title += "  (approximate scale: assumed planet distance)"

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _style_axes(ax3, ax_sky, ax_top)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _moon_track(group, fit, parent):
    """
    Everything needed to animate one moon, in km:
      position(t_days)   fitted position at time t (days from the moon's first image)
      curve              one full orbit (x, y, z)
      obs                (t_days, x, y, z) of the real measurements
      origin             datetime of the moon's first image
    Returns None if the moon has no fit or no distance information.
    """

    geometry = _geometry_km(group, fit, parent)

    if geometry is None or fit is None:
        return None

    obs_x, obs_y, obs_z, obs_t, curve, _, ecc_curve = geometry

    km = MODEL_KM_PER_UNIT        # the fitted model is already in km

    ecc = fit.get("ecc")

    if fit["used_dz"]:
        sign = fit["z_sign"]
    else:
        z_obs_arc = obs_z / km
        trials = [
            (np.sum((z_obs_arc - depth_model(
                obs_t, fit["a"], fit["k"], fit["period"], fit["phase"], tr
            )) ** 2), tr)
            for tr in (1.0, -1.0)
        ]
        sign = min(trials)[1]

    def position(t):
        t = np.atleast_1d(np.asarray(t, dtype=float))

        if ecc is not None:
            x, y, z = ecc_xyz(ecc, t)
        else:
            x, y = model_from_fit(fit, t)
            z = depth_model(t, fit["a"], fit["k"], fit["period"],
                            fit["phase"], sign)

        return x * km, y * km, z * km

    period = ecc["period"] if ecc is not None else fit["period"]
    shown_curve = ecc_curve if ecc_curve is not None else curve

    return {
        "position": position,
        "curve": shown_curve,
        "obs": (obs_t, obs_x, obs_y, obs_z),
        "origin": group["datetime"].min(),
        "period": period,
        "ecc": ecc is not None,
        "status": fit["period_status"],
    }


def make_orbit_animation(groups, fits, parent, year, path_stem):
    """
    Animate the fitted orbits of one planet's moons through the observing
    period (written as <path_stem>.gif and/or .mp4).

    Left: view from Earth (east vs north). Right: east vs depth (the nearest
    thing to a view from above, since Earth looks almost along the ring
    plane). Solid dots are the fitted moons, a short trail shows where each
    has just been, faint rings are the full orbits, and the small markers are
    the real measurements, which appear on the night they were taken.
    """

    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    import shutil

    tracks = {}

    for moon in sorted(groups):
        if PARENT_BODY_LOOKUP.get(moon) != parent:
            continue

        track = _moon_track(groups[moon], fits.get(moon), parent)

        if track is not None:
            tracks[moon] = track

    if not tracks:
        print(f"No animation for {parent} {year}: no moon has a usable fit with dz.")
        return

    start = min(tr["origin"] for tr in tracks.values())
    stop = max(groups[m]["datetime"].max() for m in tracks)
    span = (stop - start).total_seconds() / 86400.0
    t_start, t_end = -0.5, span + 0.5
    times = np.linspace(t_start, t_end, ANIMATION_FRAMES)

    # Per-moon offset from the shared clock, and measurement times on it.
    for tr in tracks.values():
        tr["offset"] = (tr["origin"] - start).total_seconds() / 86400.0
        tr["obs_clock"] = tr["obs"][0] + tr["offset"]

    reach = 1.1 * max(
        float(np.max(np.abs(np.concatenate([tr["curve"][0], tr["curve"][2]]))))
        for tr in tracks.values()
    )
    reach_y = 1.1 * max(
        float(np.max(np.abs(tr["curve"][1]))) for tr in tracks.values()
    )
    scale, unit = (1e6, "10$^6$ km") if reach > 5e5 else (1e3, "10$^3$ km")

    palette = plt.get_cmap("tab10")
    colours = {m: palette(i % 10) for i, m in enumerate(sorted(tracks))}

    fig, (ax_sky, ax_top) = plt.subplots(
        1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1.15, 1]}
    )

    for ax in (ax_sky, ax_top):
        ax.set_aspect("equal")
        ax.scatter([0], [0], s=180, color="gold", edgecolor="k", zorder=5)

    ax_sky.set_xlim(-reach / scale, reach / scale)
    ax_sky.set_ylim(-max(reach_y, 0.25 * reach) / scale,
                    max(reach_y, 0.25 * reach) / scale)
    ax_sky.set_xlabel(f"East ({unit})")
    ax_sky.set_ylabel(f"North ({unit})")

    ax_top.set_xlim(-reach / scale, reach / scale)      # same east direction as the left panel
    ax_top.set_ylim(-reach / scale, reach / scale)
    ax_top.set_xlabel(f"East ({unit})")
    ax_top.set_ylabel(f"Towards Earth ({unit})")

    artists = {}

    for moon, tr in tracks.items():
        c = colours[moon]
        cx, cy, cz = tr["curve"]
        ax_sky.plot(cx / scale, cy / scale, "-", color=c, lw=1.1, alpha=0.35)
        ax_top.plot(cx / scale, cz / scale, "-", color=c, lw=1.1, alpha=0.35)

        label = moon.capitalize() + (" (eccentric)" if tr["ecc"] else "")

        artists[moon] = {
            "dot_sky": ax_sky.plot([], [], "o", color=c, ms=9, mec="k",
                                   zorder=6, label=label)[0],
            "dot_top": ax_top.plot([], [], "o", color=c, ms=9, mec="k",
                                   zorder=6)[0],
            "trail_sky": ax_sky.plot([], [], "-", color=c, lw=2.2, alpha=0.8)[0],
            "trail_top": ax_top.plot([], [], "-", color=c, lw=2.2, alpha=0.8)[0],
            "obs_sky": ax_sky.plot([], [], "D", color=c, ms=5.5, mec="k",
                                   mew=0.6, zorder=7, alpha=0.9)[0],
            "obs_top": ax_top.plot([], [], "D", color=c, ms=5.5, mec="k",
                                   mew=0.6, zorder=7, alpha=0.9)[0],
        }

    fig.legend(
        *ax_sky.get_legend_handles_labels(), loc="upper center",
        bbox_to_anchor=(0.5, 0.945), ncol=len(tracks), fontsize=9, frameon=False,
    )
    fig.text(
        0.5, 0.015,
        "Dots: fitted orbits.  Diamonds: real measurements, shown from the "
        "night they were taken.  Lines: the last part of each path.",
        ha="center", fontsize=8, color="0.35",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.90))
    _style_axes(ax_sky, ax_top)

    def draw(frame):
        now = times[frame]
        stamp = start + pd.Timedelta(days=float(now))
        _ = stamp

        for moon, tr in tracks.items():
            a = artists[moon]
            t_moon = now - tr["offset"]
            x, y, z = tr["position"](t_moon)
            a["dot_sky"].set_data(x / scale, y / scale)
            a["dot_top"].set_data(x / scale, z / scale)

            back = np.linspace(t_moon - min(0.18 * tr["period"], 4.0), t_moon, 30)
            bx, by, bz = tr["position"](back)
            a["trail_sky"].set_data(bx / scale, by / scale)
            a["trail_top"].set_data(bx / scale, bz / scale)

            seen = tr["obs_clock"] <= now
            _, ox, oy, oz = tr["obs"]
            a["obs_sky"].set_data(ox[seen] / scale, oy[seen] / scale)
            a["obs_top"].set_data(ox[seen] / scale, oz[seen] / scale)

        return []

    animation = FuncAnimation(fig, draw, frames=len(times), blit=False)

    for fmt in ANIMATION_FORMATS:
        target = f"{path_stem}.{fmt}"

        try:
            if fmt == "gif":
                animation.save(target, writer=PillowWriter(fps=ANIMATION_FPS), dpi=90)
            elif fmt == "mp4":
                if shutil.which("ffmpeg") is None:
                    print("Skipping mp4: ffmpeg is not installed "
                          "(the gif was still made).")
                    continue
                animation.save(target, writer=FFMpegWriter(fps=ANIMATION_FPS), dpi=110)
            else:
                continue

            print(f"Saved animation {target}")
        except Exception as error:      # an animation must never stop the fit
            print(f"Could not write {target}: {error}")

    plt.close(fig)


def plot_system_view(year_df, fits, parent, year, path):
    """All moons of one planet on a single sky-plane diagram."""

    moons = [m for m in year_df["moon"].unique()
             if PARENT_BODY_LOOKUP.get(m) == parent]

    if not moons:
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    colours = plt.cm.tab10(np.arange(len(moons)) % 10)

    ax.plot(0, 0, "o", color="gold", mec="k", ms=14, zorder=5,
            label=parent.capitalize())

    # Distance (thousands of km), each image converted with that night's
    # planet distance; the models are already in km.
    # Error bars at true size.
    in_km = True
    for colour, moon in zip(colours, moons):
        g = year_df.loc[year_df["moon"] == moon]
        km_each, km_ref = _km_scales(g, parent)
        if km_each is None:
            in_km = False
            each, ref = np.ones(len(g)), 1.0
        else:
            each, ref = km_each / 1e3, km_ref / 1e3
        sx, sy = sky_errors(g)
        ax.errorbar(
            g["sky_x_arcsec"].to_numpy(dtype=float) * each,
            g["sky_y_arcsec"].to_numpy(dtype=float) * each,
            xerr=_bars(sx * each), yerr=_bars(sy * each),
            fmt="o", color=colour, ecolor=colour, elinewidth=1.5, capsize=2,
            ms=5, label=moon.capitalize(), zorder=4,
        )

        fit = fits.get(moon)
        if fit is not None:
            tt = np.linspace(0, fit["period"], 600)
            ex, ey = model_from_fit(fit, tt)
            ax.plot(ex * ref, ey * ref, "--", color=colour, lw=2.2)

    _sky_axes_labels(ax, parent, in_km)
    ax.legend(fontsize=17, ncol=2)
    _style_axes(ax)
    ax.xaxis.label.set_size(24)
    ax.yaxis.label.set_size(24)
    ax.tick_params(width=1.6, length=6, labelsize=14)
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ============================================================
# DRIVER
# ============================================================

PARENT_BODY_LOOKUP = {}

FIT_COLUMNS = [
    "moon", "year", "parent", "fit_model", "n_images", "n_visits", "n_nights", "status",
    "direction_check",
    "chauvenet_removed_visits", "chauvenet_removed_images",
    "chauvenet_model", "chi2_red_before_chauvenet", "period_days_before_chauvenet",
    "used_dz_in_fit", "depth_sign_from_dz", "a_arcsec", "a_err_arcsec", "a_km", "a_err_km",
    "b_arcsec", "b_over_a", "b_over_a_err",
    "tilt_deg", "psi_deg", "psi_err_deg",
    "period_days", "period_err_days", "period_status",
    "next_best_period_days", "next_best_delta_chi2",
    "phase_rad", "chi2_red",
    "ecc_e", "ecc_e_err", "ecc_period_days", "ecc_period_err_days",
    "ecc_a_arcsec", "ecc_a_km", "ecc_a_err_km",
    "ecc_psi_deg", "ecc_k", "ecc_m0_rad", "ecc_omega_rad", "ecc_z_sign",
    "ecc_chi2_red", "ecc_delta_chi2",
    "ecc_p_value",
    "vt_e", "vt_e_err", "vt_period_days", "vt_period_err_days",
    "vt_b_over_a_mid", "vt_b_over_a_change_per_day", "vt_b_over_a_change_err_per_day",
    "vt_chi2_red", "vt_delta_chi2", "vt_p_value",
]


def _fit_model_rows(record, moon, fit, arcsec_per_km):
    """Return separate summary rows for Titan and Iapetus fit models."""

    record["fit_model"] = "circular"
    if fit is None or moon not in ECCENTRIC_MOONS:
        return [record]

    def clear_fields(row, prefix):
        for column in FIT_COLUMNS:
            if column.startswith(prefix):
                row[column] = np.nan

    def set_metrics(row, a, a_err, k, k_err, psi, psi_err, period,
                    period_err, chi2_red):
        row.update({
            "a_arcsec": a * arcsec_per_km,
            "a_err_arcsec": a_err * arcsec_per_km,
            "a_km": a,
            "a_err_km": a_err,
            "b_arcsec": abs(k) * a * arcsec_per_km,
            "b_over_a": abs(k),
            "b_over_a_err": k_err,
            "tilt_deg": np.degrees(np.arcsin(min(abs(k), 1.0))),
            "psi_deg": np.degrees(psi),
            "psi_err_deg": np.degrees(psi_err),
            "period_days": period,
            "period_err_days": period_err,
            "phase_rad": np.nan,
            "next_best_period_days": np.nan,
            "next_best_delta_chi2": np.nan,
            "chi2_red": chi2_red,
        })

    circular_row = record.copy()
    clear_fields(circular_row, "ecc_")
    clear_fields(circular_row, "vt_")
    rows = [circular_row]

    ecc = fit.get("ecc")
    if ecc is not None:
        eccentric_row = record.copy()
        eccentric_row["fit_model"] = "eccentric"
        clear_fields(eccentric_row, "vt_")
        set_metrics(
            eccentric_row, ecc["a"], ecc["a_err"], ecc["k"], np.nan,
            ecc["psi"], np.nan, ecc["period"], ecc["period_err"],
            ecc["chi2_red"],
        )
        rows.append(eccentric_row)

    vt = fit.get("vt")
    if vt is not None:
        variable_tilt_row = record.copy()
        variable_tilt_row["fit_model"] = "eccentric + variable tilt"
        clear_fields(variable_tilt_row, "ecc_")
        set_metrics(
            variable_tilt_row, vt["a"], vt["a_err"], vt["k0"],
            vt["k0_err"], vt["psi"], np.nan, vt["period"],
            vt["period_err"], vt["chi2_red"],
        )
        rows.append(variable_tilt_row)

    return rows


def _direction_references(prepared, parent_body, year):
    """
    The orbital pole shared by most of each planet's moons (needs dz, so that
    the pole is known in 3D). The pole is the average of the moons that agree
    with each other; if two candidates tie, the one with the larger orbit
    (longer period, so less prone to aliasing) wins.
    """

    references = {}
    by_parent = {}

    for moon, (_, _, fit) in prepared.items():
        if fit is not None and fit.get("has_3d"):
            by_parent.setdefault(parent_body.get(moon, "planet"), []).append((moon, fit))

    for parent, entries in by_parent.items():
        if len(entries) < 2:
            continue

        tol = np.cos(np.radians(DIRECTION_TOLERANCE_DEG))
        best = None

        for moon_i, fit_i in entries:
            group = [
                (m, f) for m, f in entries
                if float(np.dot(f["pole"], fit_i["pole"])) > tol
            ]
            rank = (len(group), fit_i["a"])

            if best is None or rank > best[0]:
                best = (rank, group)

        group = best[1]
        mean_pole = np.mean([f["pole"] for _, f in group], axis=0)
        references[parent] = mean_pole / np.linalg.norm(mean_pole)
        names = ", ".join(m for m, _ in group)
        print(f"Direction check {parent} {year}: common orbital direction set by {names}.")

    return references


# ============================================================
# JOINT FIT ACROSS YEARS (long-period moons, e.g. Iapetus)
# ============================================================

def _joint_model(t, season, a, period, phase, ks, psis):
    """
    One orbit (a, period, phase shared) seen from a slightly different angle
    each season: each season has its own projected shape k and tilt psi,
    because Earth's viewpoint on Saturn changes by several degrees a year.
    """
    theta = 2 * np.pi * t / period + phase
    k = ks[season]
    psi = psis[season]
    u = a * np.sin(theta)
    v = a * k * np.cos(theta)
    return u * np.cos(psi) - v * np.sin(psi), u * np.sin(psi) + v * np.cos(psi)


def _joint_period_grid(lo, hi, span):
    # Step small enough that the phase across the gap between seasons moves
    # by at most JOINT_PHASE_STEP_CYCLES of an orbit from one trial to the next.
    periods, p = [], lo
    while p <= hi:
        periods.append(p)
        p += max(JOINT_PHASE_STEP_CYCLES * p * p / span, 1e-4)
    return np.array(periods)


def fit_joint_seasons(df, out_dir, parent_body):
    """Fit each moon in JOINT_YEAR_MOONS to all its years at once."""

    rows = []
    plot_dir = Path(out_dir) / "orbit_plots" / "joint"

    for moon in sorted(JOINT_YEAR_MOONS):
        group = df.loc[df["moon"] == moon].sort_values("datetime").copy()
        years = sorted(group["year"].unique())
        if len(years) < 2:
            print(f"Joint fit {moon}: data from only {len(years)} year(s); skipped.")
            continue

        origin = group["datetime"].min()
        group["t"] = (group["datetime"] - origin).dt.total_seconds() / 86400.0
        visits = combine_visits(group)
        gaps = group["datetime"].diff().dt.total_seconds().div(60.0).fillna(np.inf)
        vid = (gaps > VISIT_GAP_MINUTES).cumsum()
        season_year = group.groupby(vid)["year"].first().to_numpy()
        season_list = sorted(set(season_year))
        season = np.array([season_list.index(y) for y in season_year])
        n_seasons = len(season_list)

        t = visits["t"].to_numpy(dtype=float)
        t_mid = 0.5 * (t.min() + t.max())
        tc = t - t_mid                       # phase defined at the middle: less P-phase coupling
        xi = visits["xi"].to_numpy(dtype=float)
        eta = visits["eta"].to_numpy(dtype=float)
        sxi = visits["sxi"].to_numpy(dtype=float)
        seta = visits["seta"].to_numpy(dtype=float)
        n = len(t)
        n_par = 3 + 2 * n_seasons
        dof = 2 * n - n_par
        if dof < 1 or not (np.all(np.isfinite(sxi)) and np.all(np.isfinite(seta))):
            print(f"Joint fit {moon}: {n} visits is too few for {n_par} parameters; skipped.")
            continue

        def residuals_fixed(q, period):
            a, phase = q[0], q[1]
            ks, psis = q[2:2 + n_seasons], q[2 + n_seasons:]
            mx, my = _joint_model(tc, season, a, period, phase, ks, psis)
            return np.r_[(xi - mx) / sxi, (eta - my) / seta]

        # Starting geometry for each season: the farthest point marks the
        # direction of the major axis.
        a0 = float(np.max(np.hypot(xi, eta)))
        psi0 = []
        for s in range(n_seasons):
            ok = season == s
            far = np.argmax(np.hypot(xi[ok], eta[ok]))
            psi0.append(float(np.arctan2(eta[ok][far], xi[ok][far])))
        lo, hi = JOINT_PERIOD_RANGE_DAYS.get(moon, (20.0, 300.0))
        grid = _joint_period_grid(lo, hi, float(np.ptp(t)))
        lower = [0.0, -np.inf] + [-1.0] * n_seasons + [-np.inf] * n_seasons
        upper = [np.inf, np.inf] + [1.0] * n_seasons + [np.inf] * n_seasons

        chi2_grid = np.full(len(grid), np.inf)
        best_q = [None] * len(grid)
        carry = None
        for i, period in enumerate(grid):
            # Follow the best solution from the previous trial period, and
            # restart from scratch every 10 trials so no minimum is missed.
            starts = [] if carry is None else [carry]
            if carry is None or i % 10 == 0:
                for phase0 in np.linspace(0, 2 * np.pi, 4, endpoint=False):
                    for k0 in (0.2, -0.2):
                        starts.append(np.r_[a0, phase0, [k0] * n_seasons, psi0])
            for q0 in starts:
                try:
                    r = least_squares(residuals_fixed, q0, args=(period,),
                                      bounds=(lower, upper), x_scale="jac", max_nfev=200)
                except (ValueError, RuntimeError):
                    continue
                c = float(np.sum(r.fun ** 2))
                if c < chi2_grid[i]:
                    chi2_grid[i], best_q[i] = c, r.x
            carry = best_q[i]

        # Distinct local minima of chi2(P): each is a different whole number
        # of orbits across the gap between the seasons.
        minima = [i for i in range(len(grid))
                  if np.isfinite(chi2_grid[i])
                  and (i == 0 or chi2_grid[i] <= chi2_grid[i - 1])
                  and (i == len(grid) - 1 or chi2_grid[i] <= chi2_grid[i + 1])]
        minima.sort(key=lambda i: chi2_grid[i])

        refined = []
        for i in minima[:N_CANDIDATES]:
            q = best_q[i]

            def residuals_free(p):
                return residuals_fixed(np.r_[p[0], p[2:]], p[1])

            p0 = np.r_[q[0], grid[i], q[1:]]
            lo_b = [0.0, grid[i] * 0.9, -np.inf] + [-1.0] * n_seasons + [-np.inf] * n_seasons
            hi_b = [np.inf, grid[i] * 1.1, np.inf] + [1.0] * n_seasons + [np.inf] * n_seasons
            try:
                r = least_squares(residuals_free, p0, bounds=(lo_b, hi_b), x_scale="jac", max_nfev=2000)
            except (ValueError, RuntimeError):
                continue
            refined.append(r)
        if not refined:
            print(f"Joint fit {moon}: no solution found.")
            continue

        refined.sort(key=lambda r: r.cost)
        best = refined[0]
        p = best.x
        chi2 = float(np.sum(best.fun ** 2))
        chi2_red = chi2 / dof
        cov = np.linalg.pinv(best.jac.T @ best.jac) * max(chi2_red, 1.0)
        err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        scale = max(chi2_red, 1.0)
        alternatives = [(float(r.x[1]), (float(np.sum(r.fun ** 2)) - chi2) / scale)
                        for r in refined[1:]
                        if abs(r.x[1] - p[1]) / p[1] > 0.005]
        close = [(P, d) for P, d in alternatives if d < ALIAS_DELTA_CHI2]
        status = "ambiguous" if close else "unique"

        a, period, phase = p[0], p[1], p[2]
        ks, psis = p[3:3 + n_seasons], p[3 + n_seasons:]
        ds = group["dsat_km"].to_numpy(dtype=float) if "dsat_km" in group else np.array([np.nan])
        ds = ds[np.isfinite(ds)]
        km_ref = MODEL_KM_PER_UNIT    # fitted in km
        arcsec_per_km = ARCSEC_PER_RAD / float(ds.mean()) if len(ds) else np.nan

        label = "+".join(str(y) for y in season_list)
        alt_text = ", ".join(f"{P:.2f} d (+{d:.1f})" for P, d in sorted(alternatives, key=lambda x: x[1])[:4])
        print(f"{moon} {label} JOINT: a = {a:,.0f} km ({a * arcsec_per_km:.1f}\" at the mean distance), "
              f"P = {period:.3f} +/- {err[1]:.3f} d ({status}), chi2_red = {chi2_red:.2f}, "
              f"{n} visits. Next-best periods (delta chi2): {alt_text or 'none'}")

        row = {"moon": moon, "years": label, "n_visits": n, "period_days": period,
               "period_err_days": err[1], "period_status": status,
               "a_arcsec": a * arcsec_per_km, "a_err_arcsec": err[0] * arcsec_per_km,
               "a_km": a * km_ref, "a_err_km": err[0] * km_ref,
               "chi2_red": chi2_red, "dof": dof,
               "next_periods_delta_chi2": alt_text}
        for s, year in enumerate(season_list):
            row[f"k_{year}"] = abs(ks[s])
            row[f"psi_deg_{year}"] = float(np.degrees(psis[s]) % 180.0)
        rows.append(row)

        _plot_joint(moon, label, tc, season, season_list, xi, eta, sxi, seta,
                    a, period, phase, ks, psis, km_ref, grid, chi2_grid, chi2,
                    plot_dir / f"{moon}_joint.png")

    if rows:
        path = Path(out_dir) / "orbit_fits_joint.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Joint fits saved to {path}")


def _plot_joint(moon, label, tc, season, season_list, xi, eta, sxi, seta,
                a, period, phase, ks, psis, km_ref, grid, chi2_grid, chi2_best, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = km_ref / 1e3 if np.isfinite(km_ref) else 1.0
    unit = "10$^3$ km" if np.isfinite(km_ref) else "arcsec"
    colours = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_sky, ax_chi = axes[0]
    ax_e, ax_n = axes[1]
    tt = np.linspace(0, period, 600)
    orbit_phase = ((tc / period + phase / (2 * np.pi)) % 1.0)
    ph = np.linspace(0, 1, 600)
    t_of_ph = (ph - phase / (2 * np.pi)) * period

    for s, year in enumerate(season_list):
        c = colours[s % len(colours)]
        ok = season == s
        sea = np.full(len(tt), s)
        mx, my = _joint_model(tt, sea, a, period, phase, ks, psis)
        ax_sky.plot(mx * scale, my * scale, "--", color=c, lw=1.5)
        ax_sky.errorbar(xi[ok] * scale, eta[ok] * scale, xerr=sxi[ok] * scale,
                        yerr=seta[ok] * scale, fmt="o", color=c, ms=5, capsize=2,
                        label=f"{year} (b/a = {abs(ks[s]):.2f})")
        fx, fy = _joint_model(t_of_ph, np.full(len(ph), s), a, period, phase, ks, psis)
        ax_e.plot(ph, fx * scale, "-", color=c, lw=1)
        ax_n.plot(ph, fy * scale, "-", color=c, lw=1)
        ax_e.errorbar(orbit_phase[ok], xi[ok] * scale, yerr=sxi[ok] * scale, fmt="o",
                      color=c, ms=5, capsize=2, label=str(year))
        ax_n.errorbar(orbit_phase[ok], eta[ok] * scale, yerr=seta[ok] * scale, fmt="o",
                      color=c, ms=5, capsize=2, label=str(year))

    ax_sky.plot(0, 0, "o", color="gold", mec="k", ms=12)
    ax_sky.invert_xaxis()
    ax_sky.set_aspect("equal", adjustable="datalim")
    ax_sky.set_xlabel(f"Distance east ({unit})")
    ax_sky.set_ylabel(f"Distance north ({unit})")
    ax_sky.legend(fontsize=8)

    ok = np.isfinite(chi2_grid)
    ax_chi.plot(grid[ok], np.maximum(chi2_grid[ok] - chi2_best, 0.0), "k-", lw=1.1)
    ax_chi.set_ylim(bottom=0)
    ax_chi.axhline(ALIAS_DELTA_CHI2 * 1.0, color="tab:red", ls="--", lw=1,
                   label=f"Δχ² = {ALIAS_DELTA_CHI2:g}")
    ax_chi.axvline(period, color="tab:blue", lw=1, label=f"best P = {period:.2f} d")
    ax_chi.set_yscale("symlog", linthresh=10)
    ax_chi.set_xlabel("trial period (d)")
    ax_chi.set_ylabel("χ² − best χ²")
    ax_chi.legend(fontsize=8)

    for ax, name in ((ax_e, "east"), (ax_n, "north")):
        ax.set_xlabel(f"orbital phase (P = {period:.2f} d)")
        ax.set_ylabel(f"Distance {name} ({unit})")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)

    fig.tight_layout()
    _style_axes(ax_sky, ax_chi, ax_e, ax_n)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================
# ECCENTRIC ORBIT WITH A VARIABLE TILT
# ============================================================
# As Saturn's rings close up seen from Earth during the season, every moon's
# projected ellipse gets thinner. The fixed-shape models cannot follow that,
# and the effect grows with orbit size (about 4" on Titan's minor axis over
# Oct-Nov 2026). This model lets b/a change linearly with time:
#     k(t) = k0 + k_rate x (t - t_mid)
# One extra parameter; an F-test against the fixed-tilt eccentric fit says
# whether the data need it.

def ecc_model_vt(t, a, e, psi, k0, k_rate, period, m0, omega, t_mid):
    t = np.asarray(t, dtype=float)
    mean = 2 * np.pi * t / period + m0
    big_e = kepler_E(mean, e)
    p = a * (np.cos(big_e) - e)
    q = -a * np.sqrt(1 - e * e) * np.sin(big_e)
    x1 = p * np.cos(omega) - q * np.sin(omega)
    x2 = p * np.sin(omega) + q * np.cos(omega)
    k = k0 + k_rate * (t - t_mid)
    return x1 * np.cos(psi) - k * x2 * np.sin(psi), x1 * np.sin(psi) + k * x2 * np.cos(psi)


def fit_eccentric_variable_tilt(vis, ecc):
    t = vis["t"].to_numpy(dtype=float)
    xi = vis["xi"].to_numpy(dtype=float)
    eta = vis["eta"].to_numpy(dtype=float)
    sxi = vis["sxi"].to_numpy(dtype=float)
    seta = vis["seta"].to_numpy(dtype=float)
    n = len(t)
    n_par = 8
    dof = 2 * n - n_par
    if dof < 2 or not (np.all(np.isfinite(sxi)) and np.all(np.isfinite(seta))):
        return None
    t_mid = 0.5 * (t.min() + t.max())

    def residuals(p):
        mx, my = ecc_model_vt(t, *p, t_mid)
        return np.r_[(xi - mx) / sxi, (eta - my) / seta]

    # The eccentric fit's k is the average over the season, i.e. k at t_mid.
    p0 = [ecc["a"], ecc["e"], ecc["psi"], ecc["k"], 0.0, ecc["period"], ecc["m0"], ecc["omega"]]
    lower = [0.0, 0.0, -np.inf, -1.0, -0.05, ecc["period"] * 0.95, -np.inf, -np.inf]
    upper = [np.inf, 0.6, np.inf, 1.0, 0.05, ecc["period"] * 1.05, np.inf, np.inf]
    best = None
    for rate0 in (0.0, 3e-4, -3e-4):
        p0[4] = rate0
        try:
            r = least_squares(residuals, p0, bounds=(lower, upper), x_scale="jac", max_nfev=2000)
        except (ValueError, RuntimeError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None

    p = best.x
    chi2 = float(np.sum(best.fun ** 2))
    chi2_red = chi2 / dof
    cov = np.linalg.pinv(best.jac.T @ best.jac) * max(chi2_red, 1.0)
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    delta = ecc["chi2"] - chi2
    if delta > 0:
        f_value = delta / (chi2 / dof)
        p_value = float(f_distribution.sf(f_value, 1, dof))
    else:
        p_value = 1.0

    # Rate at which |b/a| changes (negative = ellipse getting thinner).
    sign_k = 1.0 if p[3] >= 0 else -1.0
    return {
        "a": p[0], "a_err": err[0], "e": p[1], "e_err": err[1], "psi": p[2],
        "k0": p[3], "k0_err": err[3], "k_rate": p[4], "k_rate_err": err[4],
        "abs_k_rate": sign_k * p[4],
        "period": p[5], "period_err": err[5], "m0": p[6], "omega": p[7],
        "t_mid": t_mid, "t_first": float(t.min()), "t_last": float(t.max()),
        "chi2": chi2, "chi2_red": chi2_red, "dof": dof,
        "delta_chi2": float(delta), "p_value": p_value,
    }


def vt_xy(vt, t):
    return ecc_model_vt(t, vt["a"], vt["e"], vt["psi"], vt["k0"], vt["k_rate"],
                        vt["period"], vt["m0"], vt["omega"], vt["t_mid"])


def plot_variable_tilt_track(group, visits, fit, moon, year, parent, origin, path):
    """
    The moon's continuous path on the sky over the whole season, from the
    variable-tilt fit, coloured by date. Each loop is a little thinner than
    the one before because the orbit is seen more nearly edge-on.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.dates as mdates

    vt = fit["vt"]
    km_each, km_ref = _km_scales(group, parent)
    s = km_ref / 1e3 if km_ref is not None else 1.0
    unit = "10$^3$ km" if km_ref is not None else "arcsec"

    t = visits["t"].to_numpy(dtype=float)
    xi = visits["xi"].to_numpy(dtype=float) * s
    eta = visits["eta"].to_numpy(dtype=float) * s
    sxi = visits["sxi"].to_numpy(dtype=float) * s
    seta = visits["seta"].to_numpy(dtype=float) * s

    tg = np.linspace(t.min(), t.max(), 4000)
    x, y = vt_xy(vt, tg)
    x, y = x * s, y * s
    when = mdates.date2num((origin + pd.to_timedelta(tg, unit="D")).to_pydatetime())
    when_data = mdates.date2num((origin + pd.to_timedelta(t, unit="D")).to_pydatetime())

    fig, ax = plt.subplots(figsize=(12, 9), facecolor="white")
    ax.set_facecolor("white")
    blue_orange = LinearSegmentedColormap.from_list(
        "blue_orange", ["#2166ac", "#67a9cf", "#fdae61", "#d95f0e"]
    )
    points = np.column_stack([x, y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(when.min(), when.max())
    line = LineCollection(segments, cmap=blue_orange, norm=norm, lw=2.2, zorder=2)
    line.set_array(when[:-1])
    ax.add_collection(line)

    ax.errorbar(xi, eta, xerr=sxi, yerr=seta, fmt="none", ecolor="0.3",
                elinewidth=0.8, capsize=2, zorder=3)
    ax.scatter(xi, eta, c=when_data, cmap=blue_orange, norm=norm, s=45,
               edgecolors="k", linewidths=0.6, zorder=4, label="measured")
    ax.plot(0, 0, "o", color="yellow", mec="k", ms=14, zorder=5)

    span = vt["t_last"] - vt["t_first"]
    k_first = abs(vt["k0"] + vt["k_rate"] * (vt["t_first"] - vt["t_mid"]))
    k_last = abs(vt["k0"] + vt["k_rate"] * (vt["t_last"] - vt["t_mid"]))
    ax.set_xlabel(f"Distance east of {parent.capitalize()} ({unit})")
    ax.set_ylabel(f"Distance north ({unit})")
    x_bounds = np.r_[x, xi]
    y_bounds = np.r_[y, eta]
    x_pad = max(float(np.ptp(x_bounds)) * 0.04, 1.0)
    y_pad = max(float(np.ptp(y_bounds)) * 0.08, 1.0)
    ax.set_xlim(float(x_bounds.max()) + x_pad, float(x_bounds.min()) - x_pad)
    ax.set_ylim(float(y_bounds.min()) - y_pad, float(y_bounds.max()) + y_pad)
    ax.set_aspect(4.5, adjustable="box")
    _style_axes(ax)
    ax.xaxis.label.set_size(24)
    ax.yaxis.label.set_size(24)
    ax.tick_params(width=1.6, length=6, labelsize=14)
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    fig.subplots_adjust(left=0.12, right=0.94, bottom=0.22, top=0.98)
    fig.canvas.draw()
    axes_position = ax.get_position()
    colorbar_ax = fig.add_axes([
        axes_position.x0, axes_position.y0 - 0.11,
        axes_position.width, 0.025,
    ])
    bar = fig.colorbar(line, cax=colorbar_ax, orientation="horizontal")
    bar.ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    bar.ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    bar.ax.tick_params(labelsize=12)
    fig.savefig(path, dpi=180, facecolor="white", edgecolor="white")
    plt.close(fig)


def animate_variable_tilt(group, visits, fit, moon, year, parent, origin, path_stem):
    """
    Animation of the variable-tilt fit: the moon moves along its path over
    the season, the current orbit (at that date's b/a) is drawn dashed, and
    each measured point appears when the date reaches it.
    """
    import shutil
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    from matplotlib.collections import LineCollection
    import matplotlib.dates as mdates

    vt = fit["vt"]
    km_each, km_ref = _km_scales(group, parent)
    s = km_ref / 1e3 if km_ref is not None else 1.0
    unit = "10$^3$ km" if km_ref is not None else "arcsec"

    t = visits["t"].to_numpy(dtype=float)
    xi = visits["xi"].to_numpy(dtype=float) * s
    eta = visits["eta"].to_numpy(dtype=float) * s

    tg = np.linspace(t.min(), t.max(), 4000)
    px, py = vt_xy(vt, tg)
    px, py = px * s, py * s
    one = np.linspace(0, vt["period"], 400)
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(t.min(), t.max())

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(px, py, "-", color="0.85", lw=1.1, zorder=1)
    trail = LineCollection([], cmap=cmap, norm=norm, lw=2.3, zorder=2)
    ax.add_collection(trail)
    (current_orbit,) = ax.plot([], [], "--", color="tab:red", lw=1.4, zorder=2,
                               label="orbit at this date")
    point_colours = cmap(norm(t))
    shown = ax.scatter([], [], s=45, edgecolors="k", linewidths=0.6, zorder=4,
                       label="measured (coloured by date)")
    (moon_dot,) = ax.plot([], [], "o", color="white", mec="k", ms=10, zorder=5)
    ax.plot(0, 0, "o", color="gold", mec="k", ms=14, zorder=3)
    label = ax.text(0.01, 0.97, "", transform=ax.transAxes, va="top", fontsize=11,
                    family="monospace")

    pad = 0.08 * np.ptp(px)
    ax.set_xlim(px.max() + pad, px.min() - pad)       # east on the left
    ax.set_ylim(py.min() - 2.5 * pad, py.max() + 2.5 * pad)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(f"Distance east of {parent.capitalize()} ({unit})")
    ax.set_ylabel(f"Distance north ({unit})")
    ax.legend(loc="lower right", fontsize=8)
    _style_axes(ax)

    frames = np.linspace(t.min(), t.max(), ANIMATION_FRAMES)

    def draw(i):
        now = frames[i]
        upto = tg <= now
        if upto.sum() >= 2:
            pts = np.column_stack([px[upto], py[upto]]).reshape(-1, 1, 2)
            trail.set_segments(np.concatenate([pts[:-1], pts[1:]], axis=1))
            trail.set_array(tg[upto][:-1])
        k_now = vt["k0"] + vt["k_rate"] * (now - vt["t_mid"])
        ox, oy = ecc_model_vt(one, vt["a"], vt["e"], vt["psi"], k_now, 0.0,
                              vt["period"], vt["m0"], vt["omega"], vt["t_mid"])
        current_orbit.set_data(ox * s, oy * s)
        mx, my = vt_xy(vt, np.array([now]))
        moon_dot.set_data(mx * s, my * s)
        seen = t <= now
        shown.set_offsets(np.column_stack([xi[seen], eta[seen]]) if seen.any()
                          else np.empty((0, 2)))
        shown.set_facecolors(point_colours[seen])
        date = origin + pd.to_timedelta(now, unit="D")
        label.set_text(f"{date:%d %b %Y}   b/a = {abs(k_now):.3f}")
        return trail, current_orbit, shown, moon_dot, label

    animation = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    for fmt in ANIMATION_FORMATS:
        target = f"{path_stem}.{fmt}"
        try:
            if fmt == "gif":
                animation.save(target, writer=PillowWriter(fps=ANIMATION_FPS), dpi=90)
            elif fmt == "mp4":
                if shutil.which("ffmpeg") is None:
                    print("Skipping mp4: ffmpeg is not installed (the gif was still made).")
                    continue
                animation.save(target, writer=FFMpegWriter(fps=ANIMATION_FPS), dpi=110)
            else:
                continue
            print(f"Saved animation {target}")
        except Exception as error:      # an animation must never stop the fit
            print(f"Could not write {target}: {error}")
    plt.close(fig)


def plot_variable_tilt(group, visits, fit, moon, year, parent, origin, path):
    ecc, vt = fit["ecc"], fit["vt"]
    km_each, km_ref = _km_scales(group, parent)
    s = km_ref / 1e3 if km_ref is not None else 1.0
    unit = "10$^3$ km" if km_ref is not None else "arcsec"

    t = visits["t"].to_numpy(dtype=float)
    xi = visits["xi"].to_numpy(dtype=float) * s
    eta = visits["eta"].to_numpy(dtype=float) * s
    sxi = visits["sxi"].to_numpy(dtype=float) * s
    seta = visits["seta"].to_numpy(dtype=float) * s
    dates = origin + pd.to_timedelta(t, unit="D")
    tg = np.linspace(t.min(), t.max(), 800)
    dg = origin + pd.to_timedelta(tg, unit="D")

    fx, fy, _ = ecc_xyz(ecc, tg)
    vx, vy = vt_xy(vt, tg)
    fx_d, fy_d, _ = ecc_xyz(ecc, t)
    vx_d, vy_d = vt_xy(vt, t)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    ax_sky, ax_k = axes[0]
    ax_n, ax_r = axes[1]

    # Sky: the variable-tilt orbit at the first and last date.
    one = np.linspace(0, vt["period"], 600)
    for tt, colour, label in ((vt["t_first"], "tab:blue", "first night"),
                              (vt["t_last"], "tab:red", "last night")):
        k = vt["k0"] + vt["k_rate"] * (tt - vt["t_mid"])
        x, y = ecc_model_vt(one, vt["a"], vt["e"], vt["psi"], k, 0.0, vt["period"],
                            vt["m0"], vt["omega"], vt["t_mid"])
        ax_sky.plot(x * s, y * s, "--", color=colour, lw=1.5,
                    label=f"orbit on {label} (b/a = {abs(k):.3f})")
    ax_sky.errorbar(xi, eta, xerr=sxi, yerr=seta, fmt="o", color="k", ms=4,
                    capsize=2, label="measured")
    ax_sky.plot(0, 0, "o", color="gold", mec="k", ms=12)
    ax_sky.invert_xaxis()
    ax_sky.set_aspect("equal", adjustable="datalim")
    ax_sky.set_xlabel(f"Distance east of {parent.capitalize()} ({unit})   ← east")
    ax_sky.set_ylabel(f"Distance north ({unit})")
    ax_sky.legend(fontsize=8)

    # b/a against time.
    k_line = np.abs(vt["k0"] + vt["k_rate"] * (tg - vt["t_mid"]))
    band = np.sqrt(vt["k0_err"] ** 2 + (vt["k_rate_err"] * (tg - vt["t_mid"])) ** 2)
    ax_k.fill_between(dg, k_line - band, k_line + band, color="tab:red", alpha=0.2)
    ax_k.plot(dg, k_line, "-", color="tab:red", label="variable-tilt fit")
    ax_k.axhline(abs(ecc["k"]), color="0.4", ls="--", label=f"fixed-tilt fit ({abs(ecc['k']):.3f})")
    span = vt["t_last"] - vt["t_first"]
    ax_k.set_ylabel("b/a (= sin of the opening angle)")
    ax_k.legend(fontsize=8)

    # North offset against time (the minor axis is close to north-south).
    ax_n.errorbar(dates, eta, yerr=seta, fmt="o", color="k", ms=4, capsize=2, label="measured")
    ax_n.plot(dg, fy * s, "-", color="0.5", lw=1.3, label="eccentric, fixed tilt")
    ax_n.plot(dg, vy * s, "-", color="tab:red", lw=1.5, label="eccentric, variable tilt")
    ax_n.set_ylabel(f"Distance north ({unit})")
    ax_n.legend(fontsize=8)

    # Residuals of both models (east and north together, in units of error).
    r_fix = np.hypot((xi - fx_d * s) / sxi, (eta - fy_d * s) / seta)
    r_var = np.hypot((xi - vx_d * s) / sxi, (eta - vy_d * s) / seta)
    ax_r.plot(dates, r_fix, "o", color="0.5", label=f"fixed tilt (χ²_red {ecc['chi2_red']:.2f})")
    ax_r.plot(dates, r_var, "o", color="tab:red", label=f"variable tilt (χ²_red {vt['chi2_red']:.2f})")
    ax_r.set_ylabel("|residual| / error")
    ax_r.legend(fontsize=8)
    for ax in (ax_k, ax_n, ax_r):
        ax.tick_params(axis="x", labelrotation=30)

    verdict = "significant" if vt["p_value"] < 0.05 else "not significant"
    fig.tight_layout()
    _style_axes(ax_sky, ax_k, ax_n, ax_r)
    fig.savefig(path, dpi=130)
    plt.close(fig)


CHAUVENET_LOG = []


def _report_chauvenet(records, out_dir):
    path = Path(out_dir) / "chauvenet_removed.csv"
    pd.DataFrame(CHAUVENET_LOG, columns=[
        "year", "moon", "images", "data", "datetime", "z_east", "z_north",
        "z_limit", "n_measurements", "model", "outcome"]).to_csv(path, index=False)

    print("\n" + "=" * 72)
    print("CHAUVENET'S CRITERION (applied once; z = residual / (error x sqrt(chi2_red)))")
    print("=" * 72)
    if not CHAUVENET_LOG:
        print("No visit failed the criterion; nothing removed.")
    for r in CHAUVENET_LOG:
        print(f"  {r['moon']:10s} {r['year']}  {r['images']:18s} {r['datetime']:%d %b %Y %H:%M}  "
              f"z east {r['z_east']:+5.2f}, z north {r['z_north']:+5.2f}  "
              f"(limit {r['z_limit']:.2f} for N = {r['n_measurements']}, {r['model']} model)"
              f"  -> {r['outcome']}")
    print("\n  moon        year  model                       removed   chi2_red before -> after"
          "    P before -> after (d)")
    for rec in records:
        if pd.notna(rec.get("chi2_red_before_chauvenet", np.nan)):
            # Compare like with like: the same model before and after.
            model = rec.get("chauvenet_model", "circular")
            if model == "eccentric + variable tilt" and pd.notna(rec.get("vt_chi2_red", np.nan)):
                after = rec["vt_chi2_red"]
            elif model == "eccentric" and pd.notna(rec.get("ecc_chi2_red", np.nan)):
                after = rec["ecc_chi2_red"]
            else:
                after = rec.get("chi2_red")
            print(f"  {rec['moon']:10s} {rec['year']}  {model:26s}  "
                  f"{int(rec.get('chauvenet_removed_visits', 0)):5d}"
                  f"      {rec['chi2_red_before_chauvenet']:7.2f} -> {after:6.2f}"
                  f"        {rec['period_days_before_chauvenet']:.4f} -> {rec.get('period_days', np.nan):.4f}")
    print(f"List of removed visits: {path}")


def _visit_index(group):
    """Visit number of each image (same grouping as combine_visits)."""
    gaps = group["datetime"].diff().dt.total_seconds().div(60.0).fillna(np.inf)
    return ((gaps > VISIT_GAP_MINUTES).cumsum() - 1).to_numpy()


def apply_chauvenet(moon, year, group, visits, fit, required_pole):
    """
    One pass of Chauvenet's criterion. Returns (group, visits, fit, info);
    group/visits/fit are unchanged if nothing is removed or the refit fails.
    """
    from scipy.special import erfc

    # Test against the most complete model the moon gets: eccentric with a
    # variable tilt (VARIABLE_TILT_MOONS), else eccentric (ECCENTRIC_MOONS),
    # else circular. So neither the eccentricity nor the closing of the
    # ring plane is mistaken for outliers.
    ecc = fit_eccentric(visits, fit, moon=moon) if moon in ECCENTRIC_MOONS else None
    vt = (fit_eccentric_variable_tilt(visits, ecc)
          if ecc is not None and moon in VARIABLE_TILT_MOONS else None)
    t = visits["t"].to_numpy(dtype=float)
    if vt is not None:
        mx, my = vt_xy(vt, t)
        chi2_red = vt["chi2_red"]
        model_name = "eccentric + variable tilt"
    elif ecc is not None:
        mx, my, _ = ecc_xyz(ecc, t)
        chi2_red = ecc["chi2_red"]
        model_name = "eccentric"
    else:
        mx, my = model_from_fit(fit, t)
        chi2_red = fit["chi2_red"]
        model_name = "circular"

    scale = np.sqrt(max(chi2_red, 1.0))
    zx = (visits["xi"].to_numpy(dtype=float) - mx) / (visits["sxi"].to_numpy(dtype=float) * scale)
    zy = (visits["eta"].to_numpy(dtype=float) - my) / (visits["seta"].to_numpy(dtype=float) * scale)
    n_meas = 2 * len(visits)
    expected_x = n_meas * erfc(np.abs(zx) / np.sqrt(2.0))
    expected_y = n_meas * erfc(np.abs(zy) / np.sqrt(2.0))
    bad = (expected_x < 0.5) | (expected_y < 0.5)

    # The z at which N x P(|z| > z) = 0.5, for the record.
    from scipy.special import erfcinv
    z_limit = float(np.sqrt(2.0) * erfcinv(0.5 / n_meas))

    info = {"removed": [], "chi2_red_before": chi2_red, "period_before": fit["period"],
            "z_limit": z_limit, "applied": False, "model": model_name}
    if not bad.any():
        return group, visits, fit, info

    index = _visit_index(group)
    removed_rows = []
    for i in np.flatnonzero(bad):
        images = group.loc[index == i]
        removed_rows.append({
            "year": year, "moon": moon,
            "images": " ".join(sorted(images["image"].astype(str).unique()))
                      if "image" in images else "",
            "data": " ".join(images["data"].astype(str)) if "data" in images else "",
            "datetime": images["datetime"].mean(),
            "z_east": float(zx[i]), "z_north": float(zy[i]),
            "z_limit": z_limit, "n_measurements": n_meas, "model": model_name,
        })

    kept = group.loc[~np.isin(index, np.flatnonzero(bad))].copy()
    origin = kept["datetime"].min()
    kept["t"] = (kept["datetime"] - origin).dt.total_seconds() / 86400.0
    new_visits = combine_visits(kept)
    new_fit = fit_orbit(new_visits, required_pole=required_pole, moon=moon)

    if new_fit is None:
        for row in removed_rows:
            row["outcome"] = "not removed: too few visits left to refit"
        info["removed"] = removed_rows
        return group, visits, fit, info

    for row in removed_rows:
        row["outcome"] = "removed"
    info.update({"removed": removed_rows, "applied": True})
    return kept, new_visits, new_fit, info


def fit_and_plot_orbits(df, out_dir, initial_periods=None, parent_body=None):
    """
    Fit and plot every moon, for every calendar year, independently.

    `initial_periods` is ignored (kept so older calls still work): no
    starting period is used.

    Writes:
        <out_dir>/orbit_fits.csv, orbit_fits_<year>.csv
        <out_dir>/orbit_plots/<year>/<moon>_orbit.png
        <out_dir>/orbit_plots/<year>/<moon>_orbit3d.png
        <out_dir>/orbit_plots/<year>/<planet>_system.png
        <out_dir>/orbit_plots/<year>/<planet>_system3d.png
    """

    global PARENT_BODY_LOOKUP
    CHAUVENET_LOG.clear()
    parent_body = dict(parent_body or {})
    PARENT_BODY_LOOKUP = parent_body

    out_dir = Path(out_dir)
    plot_root = out_dir / "orbit_plots"
    plot_root.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime", "sky_x_arcsec", "sky_y_arcsec"])
    df["year"] = df["datetime"].dt.year
    df["sigma_sky_x"], df["sigma_sky_y"] = sky_errors(df)
    df = ensure_distance_columns(df)

    if MAKE_3D_PLOTS and "dz_km" not in df.columns:
        print(
            "Note: no dz column found, so no 3D plots will be made. "
            "Add dz to relative_positions.csv and make sure your pipeline "
            "keeps that column."
        )

    all_records = []

    for year, year_df in df.groupby("year"):
        year_dir = plot_root / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)

        fits = {}
        groups = {}
        year_records = []
        year_report_records = []

        # First pass: fit every moon on its own.
        prepared = {}

        for moon, group in year_df.groupby("moon"):
            group = group.sort_values("datetime").copy()
            origin = group["datetime"].min()
            group["t"] = (
                (group["datetime"] - origin).dt.total_seconds() / 86400.0
            )
            visits = combine_visits(group)
            prepared[moon] = (group, visits, fit_orbit(visits, moon=moon))

        # Second pass: all moons of one planet must orbit the same way.
        direction_notes = {moon: "not checked" for moon in prepared}
        required_poles = {moon: None for moon in prepared}

        if CHECK_DIRECTION:
            references = _direction_references(prepared, parent_body, year)

            for moon, (group, visits, fit) in list(prepared.items()):
                if fit is None:
                    continue

                parent = parent_body.get(moon, "planet")
                reference = references.get(parent)
                verdict = _direction_agrees(fit["pole"], fit.get("has_3d", False), reference)

                if verdict is True:
                    direction_notes[moon] = "agrees with the other moons"
                elif verdict is False:
                    old_period = fit["period"]
                    corrected = fit_orbit(visits, required_pole=reference, moon=moon)

                    if corrected is not None:
                        prepared[moon] = (group, visits, corrected)
                        required_poles[moon] = reference
                        direction_notes[moon] = (
                            f"opposite direction at P = {old_period:.3f} d; "
                            "refitted with the common direction"
                        )
                        print(
                            f"Direction check: {moon} {year} ran the opposite way to the "
                            f"other moons at P = {old_period:.3f} d (probably an alias). "
                            f"Refitted with the common direction: P = {corrected['period']:.4f} d "
                            f"({corrected['period_status']}, chi2_red {fit['chi2_red']:.1f} -> "
                            f"{corrected['chi2_red']:.1f})."
                        )
                    else:
                        fit["period_status"] = (
                            "ambiguous (runs opposite to the other moons: probable alias)"
                        )
                        direction_notes[moon] = "opposite direction, could not be corrected"
                        print(
                            f"Direction check: {moon} {year} runs the opposite way to the "
                            f"other moons and no period with the right direction fits; "
                            "marked ambiguous."
                        )

        # Third pass: Chauvenet's criterion, once, then refit.
        chauvenet = {}
        if APPLY_CHAUVENET:
            for moon, (group, visits, fit) in list(prepared.items()):
                if fit is None or not fit.get("weighted", True):
                    continue
                group, visits, new_fit, info = apply_chauvenet(
                    moon, year, group, visits, fit, required_poles.get(moon))
                prepared[moon] = (group, visits, new_fit)
                chauvenet[moon] = info
                CHAUVENET_LOG.extend(info["removed"])

        for moon, (group, visits, fit) in prepared.items():
            origin = group["datetime"].min()
            n_nights = int(group["datetime"].dt.normalize().nunique())
            parent = parent_body.get(moon, "planet")

            if fit is not None and moon in ECCENTRIC_MOONS:
                fit["ecc"] = fit_eccentric(visits, fit, moon=moon)
                if fit["ecc"] is None:
                    print(f"   {moon} {year}: eccentric fit skipped "
                          f"({len(visits)} visits is too few).")
                elif moon in VARIABLE_TILT_MOONS:
                    fit["vt"] = fit_eccentric_variable_tilt(visits, fit["ecc"])
                    vt = fit["vt"]
                    if vt is not None:
                        span = vt["t_last"] - vt["t_first"]
                        print(
                            f"   {moon} {year} eccentric + variable tilt: e = {vt['e']:.4f} +/- "
                            f"{vt['e_err']:.4f}, b/a changes by {vt['abs_k_rate'] * span:+.4f} +/- "
                            f"{vt['k_rate_err'] * span:.4f} over {span:.0f} d, chi2_red "
                            f"{fit['ecc']['chi2_red']:.2f} -> {vt['chi2_red']:.2f}, "
                            f"F-test p = {vt['p_value']:.3g}"
                        )
                        plot_variable_tilt(
                            group, visits, fit, moon, year, parent, origin,
                            year_dir / f"{moon}_eccentric_variable_tilt.png",
                        )
                        plot_variable_tilt_track(
                            group, visits, fit, moon, year, parent, origin,
                            year_dir / f"{moon}_variable_tilt_path.png",
                        )
                        if MAKE_ANIMATIONS:
                            animate_variable_tilt(
                                group, visits, fit, moon, year, parent, origin,
                                year_dir / f"{moon}_variable_tilt_animation",
                            )

            fits[moon] = fit
            groups[moon] = group

            record = {
                "moon": moon, "year": year, "parent": parent,
                "n_images": len(group), "n_visits": len(visits),
                "n_nights": n_nights,
                "direction_check": direction_notes.get(moon, "not checked"),
            }

            info = chauvenet.get(moon)
            if info is not None:
                done = [r for r in info["removed"] if r.get("outcome") == "removed"]
                record["chauvenet_removed_visits"] = len(done)
                record["chauvenet_removed_images"] = " ".join(r["images"] for r in done)
                record["chi2_red_before_chauvenet"] = info["chi2_red_before"]
                record["chauvenet_model"] = info["model"]
                record["period_days_before_chauvenet"] = info["period_before"]

            arcsec_per_km = np.nan
            if fit is None:
                record["status"] = "not fitted: too few separate visits"
                print(
                    f"{moon} {year}: no fit; {len(visits)} separate visit(s) "
                    f"from {len(group)} images."
                )
            else:
                status = "fitted"

                if n_nights < MIN_NIGHTS_FOR_RELIABLE_FIT:
                    status += f" (only {n_nights} night(s): treat with care)"
                    print(
                        f"Warning: {moon} {year}: {len(group)} images on "
                        f"only {n_nights} night(s)."
                    )

                if fit["at_period_bound"]:
                    status += " (period at edge of search range)"
                    print(f"Warning: {moon} {year}: period at edge of search range.")

                if fit["period_status"] == "ambiguous":
                    others = ", ".join(
                        f"{p:.3f} d" for p, _ in fit["alternatives"][:3]
                    )
                    print(
                        f"Warning: {moon} {year}: other periods fit nearly as "
                        f"well ({others}). More visits at different spacings "
                        "are needed."
                    )

                dsat = group["dsat_km"].to_numpy(dtype=float) if "dsat_km" in group else np.array([np.nan])
                dsat = dsat[np.isfinite(dsat)]
                # The fit is in km. The angle at the mean distance is given
                # too, for comparison with the images.
                km_per_arcsec = MODEL_KM_PER_UNIT
                arcsec_per_km = (
                    ARCSEC_PER_RAD / float(dsat.mean()) if len(dsat) else np.nan
                )

                record.update({
                    "status": status,
                    "used_dz_in_fit": fit["used_dz"],
                    "depth_sign_from_dz": fit.get("depth_sign_from_dz", False),
                    "a_arcsec": fit["a"] * arcsec_per_km,
                    "a_err_arcsec": fit["a_err"] * arcsec_per_km,
                    "a_km": fit["a"] * km_per_arcsec,
                    "a_err_km": fit["a_err"] * km_per_arcsec,
                    "b_arcsec": abs(fit["k"]) * fit["a"] * arcsec_per_km,
                    "b_over_a": abs(fit["k"]),
                    "b_over_a_err": fit["k_err"],
                    "tilt_deg": np.degrees(np.arcsin(min(abs(fit["k"]), 1))),
                    "psi_deg": np.degrees(fit["psi"]),
                    "psi_err_deg": np.degrees(fit["psi_err"]),
                    "period_days": fit["period"],
                    "period_err_days": fit["period_err"],
                    "period_status": fit["period_status"],
                    "next_best_period_days": fit["next_period"],
                    "next_best_delta_chi2": fit["next_delta"],
                    "phase_rad": fit["phase"],
                    "chi2_red": fit["chi2_red"],
                })

                ecc = fit.get("ecc")

                if ecc is not None:
                    record.update({
                        "ecc_e": ecc["e"],
                        "ecc_e_err": ecc["e_err"],
                        "ecc_period_days": ecc["period"],
                        "ecc_period_err_days": ecc["period_err"],
                        "ecc_a_arcsec": ecc["a"] * arcsec_per_km,
                        "ecc_a_km": ecc["a"] * km_per_arcsec,
                        "ecc_a_err_km": ecc["a_err"] * km_per_arcsec,
                        # full orbit, so other scripts can redraw the curve
                        "ecc_psi_deg": float(np.degrees(ecc["psi"])),
                        "ecc_k": ecc["k"],
                        "ecc_m0_rad": ecc["m0"],
                        "ecc_omega_rad": ecc["omega"],
                        "ecc_z_sign": ecc["sign"],
                        "ecc_chi2_red": ecc["chi2_red"],
                        "ecc_delta_chi2": ecc["delta_chi2"],
                        "ecc_p_value": ecc["p_value"],
                    })

                vt = fit.get("vt")
                if vt is not None:
                    record.update({
                        "vt_e": vt["e"], "vt_e_err": vt["e_err"],
                        "vt_period_days": vt["period"], "vt_period_err_days": vt["period_err"],
                        "vt_b_over_a_mid": abs(vt["k0"]),
                        "vt_b_over_a_change_per_day": vt["abs_k_rate"],
                        "vt_b_over_a_change_err_per_day": vt["k_rate_err"],
                        "vt_chi2_red": vt["chi2_red"], "vt_delta_chi2": vt["delta_chi2"],
                        "vt_p_value": vt["p_value"],
                    })

                    verdict = (
                        "significantly better than circular"
                        if ecc["p_value"] < 0.05
                        else "not significantly better than circular"
                    )
                    print(
                        f"   {moon} {year} eccentric fit: e = {ecc['e']:.4f} "
                        f"+/- {ecc['e_err']:.4f}, P = {ecc['period']:.3f} d, "
                        f"chi2_red {fit['chi2_red']:.1f} -> "
                        f"{ecc['chi2_red']:.1f}, F-test p = "
                        f"{ecc['p_value']:.3g} ({verdict})"
                    )

                print(
                    f"{moon} {year}: a = {fit['a']:,.0f} km, "
                    f"b/a = {abs(fit['k']):.3f}, "
                    f"P = {fit['period']:.4f} d ({fit['period_status']}, "
                    f"{'with dz' if fit['used_dz'] else 'sky only'}), "
                    f"chi2_red = {fit['chi2_red']:.2f}"
                )

            year_records.extend(_fit_model_rows(
                record, moon, fit, arcsec_per_km
            ))
            year_report_records.append(record)

            plot_moon_year(
                group, fit, moon, year, parent, origin,
                year_dir / f"{moon}_orbit.png",
            )

            if MAKE_3D_PLOTS:
                plot_orbit_3d(
                    group, fit, moon, year, parent, origin,
                    year_dir / f"{moon}_orbit3d.png",
                )

            if MAKE_RESIDUAL_PLOTS and fit is not None:
                plot_residuals(
                    group, fit, moon, year, parent,
                    year_dir / f"{moon}_residuals.png",
                )

        skip = LEAVE_OUT_OF_SYSTEM_PLOTS
        # Built from the moons' own tables, so points removed by Chauvenet's
        # criterion are left out here too.
        kept_groups = [g for m, g in groups.items() if m not in skip]
        system_df = (pd.concat(kept_groups, ignore_index=True) if kept_groups
                     else year_df.iloc[0:0])
        system_fits = {m: f for m, f in fits.items() if m not in skip}
        system_groups = {m: g for m, g in groups.items() if m not in skip}

        for parent in sorted(set(parent_body.get(m) for m in system_fits)):
            if parent:
                plot_system_view(
                    system_df, system_fits, parent, year,
                    year_dir / f"{parent}_system.png",
                )

                if MAKE_3D_PLOTS:
                    plot_system_3d(
                        system_groups, system_fits, parent, year,
                        year_dir / f"{parent}_system3d.png",
                    )

                if MAKE_ANIMATIONS:
                    make_orbit_animation(
                        system_groups, system_fits, parent, year,
                        year_dir / f"{parent}_orbits_animation",
                    )

        year_table = pd.DataFrame(year_records).reindex(columns=FIT_COLUMNS)
        year_table.to_csv(out_dir / f"orbit_fits_{year}.csv", index=False)
        all_records.extend(year_report_records)

    pd.DataFrame(all_records).reindex(columns=FIT_COLUMNS).to_csv(
        out_dir / "orbit_fits.csv", index=False
    )

    if APPLY_CHAUVENET:
        _report_chauvenet(all_records, out_dir)

    if JOINT_YEAR_MOONS:
        fit_joint_seasons(df, out_dir, parent_body)

    print(f"Orbit plots saved in {plot_root}")
    print(f"Orbit fit summary saved to {out_dir / 'orbit_fits.csv'}")