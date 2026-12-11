"""
Saturn's mass, mean density and Roche limit from the fitted moon orbits,
compared with published values.

Reads   results/orbit_fits.csv        (written by orbit_fit.py)
Writes  results/physics_summary.txt   the numbers, ready to quote
        results/physics_moons.csv     one row per moon fit
        results/kepler_third_law.png  a vs P with Kepler's law, plus residuals
    results/moon_viewing_angles.png  B = arcsin(b/a) for Saturn's moons

Run:    python saturn_physics.py
Needs:  numpy, pandas, matplotlib

What it does
  1. Kepler's third law for each moon:  GM = 4 pi^2 a^3 / P^2
     with the error from the fitted a and P (the fit's own errors, which are
     already scaled up when the model fits worse than the stated errors).
  2. Combines the moons (weighted mean). If the moons disagree by more than
     their errors say, the error is increased to match (Birge ratio).
  3. Tests Kepler's law itself: fits log a = alpha log P + beta and checks
     alpha = 2/3.
  4. Mean density of Saturn from the measured mass and the published
     volumetric radius, and the Roche limit (fluid and rigid) for ring
     particles and for each moon.
  5. Compares everything with published values. Published numbers are used
     ONLY for comparison and for rejecting aliased periods (see PERIOD_GATE).

Neptune: if a Triton fit is present it gives Neptune's mass the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
FITS_FILE = Path("results/orbit_fits.csv")
OUT_DIR = Path("results")

ONLY_UNIQUE_PERIODS = True      # skip fits whose period the code flagged as ambiguous
PERIOD_GATE = 0.05              # reject a fit whose period differs from the published
                                # period of that moon by more than this fraction
                                # (catches aliases such as the Enceladus 3.78 d fit).
                                # Set to None to switch the gate off.
EXCLUDE = set()                 # e.g. {("enceladus", 2026)} to drop a moon-year by hand
CORRECT_FOR_MOON_MASS = True    # Kepler gives G(M + m); remove the moon's own mass m
USE_ECCENTRIC_WHEN_AVAILABLE = True   # Titan: use the eccentric fit's a and P

# ----------------------------------------------------------------------
# PUBLISHED VALUES (for comparison only)
# ----------------------------------------------------------------------
G = 6.67430e-11                       # m^3 kg^-1 s^-2 (CODATA 2018)
DAY = 86400.0

LIT = {
    "saturn": {
        "mass_kg": 5.68317e26,        # Wikipedia / NASA fact sheet value
        "r_eq_km": 60268.0,
        "r_mean_km": 58232.0,         # volumetric mean radius
        "density": 687.1,             # kg/m^3
    },
    "neptune": {
        "mass_kg": 1.02413e26,
        "r_eq_km": 24764.0,
        "r_mean_km": 24622.0,
        "density": 1638.0,
    },
}

# semi-major axis (km) and period (days), PDS Rings Node satellite table;
# Triton from standard references
LIT_ORBITS = {
    "mimas": (185537.0, 0.942),
    "enceladus": (238037.0, 1.370218),
    "tethys": (294672.0, 1.887802),
    "dione": (377400.0, 2.736916),
    "rhea": (527070.0, 4.517503),
    "titan": (1221865.0, 15.945448),
    "iapetus": (3560820.0, 79.3215),
    "triton": (354759.0, 5.876854),
}
LIT_TITAN_E = 0.0288

# moon masses (kg), used only for the small correction G(M+m) -> GM
MOON_MASS_KG = {
    "enceladus": 1.0802e20, "tethys": 6.1745e20, "dione": 1.0955e21,
    "rhea": 2.3065e21, "titan": 1.3452e23, "iapetus": 1.8056e21,
    "triton": 2.139e22,
}

# mean densities (kg/m^3) for the per-moon Roche limit; ice for ring particles
MOON_DENSITY = {
    "water ice (ring particles)": 920.0,
    "enceladus": 1609.0, "tethys": 984.0, "dione": 1478.0,
    "rhea": 1236.0, "titan": 1881.0, "iapetus": 1088.0,
}

# edges of Saturn's main rings (km from the centre), PDS Rings Node
C_RING_INNER_KM = 74658.0
A_RING_OUTER_KM = 136770.0
F_RING_KM = 140224.0

PARENT = {m: "saturn" for m in
          ("mimas", "enceladus", "tethys", "dione", "rhea", "titan", "iapetus")}
PARENT["triton"] = "neptune"


def load():
    df = pd.read_csv(FITS_FILE)
    rows = []
    for _, r in df.iterrows():
        moon, year = str(r["moon"]).lower(), int(r["year"])
        label = f"{moon} {year}"

        if pd.isna(r.get("period_days")) or pd.isna(r.get("a_km")):
            rows.append(dict(moon=moon, year=year, used=False,
                             why="no fit (too few visits)"))
            continue

        a, a_err = float(r["a_km"]), float(r["a_err_km"])
        p, p_err = float(r["period_days"]), float(r["period_err_days"])
        kind = "circular"

        if (USE_ECCENTRIC_WHEN_AVAILABLE and pd.notna(r.get("ecc_period_days"))
                and pd.notna(r.get("ecc_a_km")) and pd.notna(r.get("ecc_a_err_km"))):
            a, a_err = float(r["ecc_a_km"]), float(r["ecc_a_err_km"])
            p, p_err = float(r["ecc_period_days"]), float(r["ecc_period_err_days"])
            kind = f"eccentric (e={r['ecc_e']:.3f})"

        why = ""
        if ONLY_UNIQUE_PERIODS and "unique" not in str(r.get("period_status", "")):
            why = f"period flagged '{r.get('period_status')}'"
        if (moon, year) in EXCLUDE:
            why = "excluded by hand"
        if not why and PERIOD_GATE is not None and moon in LIT_ORBITS:
            ratio = p / LIT_ORBITS[moon][1]
            if abs(ratio - 1) > PERIOD_GATE:
                why = (f"period {p:.3f} d is {100 * (ratio - 1):+.0f}% from the published "
                       f"{LIT_ORBITS[moon][1]:.3f} d (probably an alias)")
        if not why and not (np.isfinite(a_err) and np.isfinite(p_err) and a_err > 0 and p_err > 0):
            why = "no usable error estimate"

        rows.append(dict(moon=moon, year=year, parent=PARENT.get(moon, str(r["parent"])),
                         a_km=a, a_err_km=a_err, p_days=p, p_err_days=p_err,
                         kind=kind, used=(why == ""), why=why,
                         period_status=r.get("period_status", "")))
    return pd.DataFrame(rows)


def gm_from_orbit(a_km, a_err, p_days, p_err):
    """Kepler III: GM (km^3/s^2) = 4 pi^2 a^3 / P^2, with its error."""
    p_s = p_days * DAY
    gm = 4 * np.pi ** 2 * a_km ** 3 / p_s ** 2
    rel = np.sqrt((3 * a_err / a_km) ** 2 + (2 * p_err / p_days) ** 2)
    return gm, gm * rel


def weighted_mean(values, errors):
    w = 1.0 / errors ** 2
    mean = np.sum(w * values) / np.sum(w)
    err = 1.0 / np.sqrt(np.sum(w))
    n = len(values)
    chi2 = np.sum(((values - mean) / errors) ** 2)
    birge = np.sqrt(chi2 / (n - 1)) if n > 1 else np.nan
    err_scaled = err * max(birge, 1.0) if n > 1 else err
    return mean, err, err_scaled, chi2, birge


def kepler_slope(a, a_err, p, p_err):
    """Weighted fit of log a = alpha log P + beta (Kepler III says alpha = 2/3)."""
    x, y = np.log(p), np.log(a)
    sy = np.sqrt((a_err / a) ** 2 + (2.0 / 3.0 * p_err / p) ** 2)   # x error folded in at slope 2/3
    w = 1.0 / sy ** 2
    sw, swx, swy = w.sum(), (w * x).sum(), (w * y).sum()
    swxx, swxy = (w * x * x).sum(), (w * x * y).sum()
    det = sw * swxx - swx ** 2
    alpha = (sw * swxy - swx * swy) / det
    beta = (swxx * swy - swx * swxy) / det
    cov_aa = sw / det
    resid = y - (alpha * x + beta)
    chi2 = np.sum((resid / sy) ** 2)
    dof = len(x) - 2
    scale = max(np.sqrt(chi2 / dof), 1.0) if dof > 0 else 1.0
    return alpha, np.sqrt(cov_aa) * scale, beta, chi2, dof


def pct(x, ref):
    return 100.0 * (x - ref) / ref


def planet_section(df, planet, lines, make_plot=None):
    used = df[(df["parent"] == planet) & (df["used"])].copy()
    lit = LIT[planet]
    gm_lit = G * lit["mass_kg"] / 1e9            # km^3/s^2

    lines.append(f"\n{'=' * 70}\n{planet.upper()}\n{'=' * 70}")
    if used.empty:
        lines.append("No usable moon fits.")
        return None

    gms, gm_errs = [], []
    for _, r in used.iterrows():
        gm, gm_err = gm_from_orbit(r.a_km, r.a_err_km, r.p_days, r.p_err_days)
        if CORRECT_FOR_MOON_MASS and r.moon in MOON_MASS_KG:
            gm -= G * MOON_MASS_KG[r.moon] / 1e9
        gms.append(gm)
        gm_errs.append(gm_err)
    used["gm"], used["gm_err"] = gms, gm_errs
    used["gm_dev_pct"] = pct(used["gm"], gm_lit)
    used["gm_dev_sigma"] = (used["gm"] - gm_lit) / used["gm_err"]

    lines.append("\nPer-moon Kepler III (GM in km^3/s^2):")
    lines.append(f"{'moon':<10}{'year':<6}{'a (km)':>12}{'P (d)':>10}{'GM':>16}"
                 f"{'error %':>9}{'vs lit %':>10}{'sigma':>7}  fit")
    for _, r in used.iterrows():
        lines.append(f"{r.moon:<10}{r.year:<6}{r.a_km:>12,.0f}{r.p_days:>10.4f}"
                     f"{r.gm:>16,.0f}{100 * r.gm_err / r.gm:>9.2f}"
                     f"{r.gm_dev_pct:>+10.2f}{r.gm_dev_sigma:>+7.1f}  {r.kind}")

    excluded = df[(df["parent"] == planet) & (~df["used"]) & df["why"].astype(bool)]
    if len(excluded):
        lines.append("\nNot used:")
        for _, r in excluded.iterrows():
            lines.append(f"  {r.moon} {r.year}: {r.why}")

    gm, err, err_scaled, chi2, birge = weighted_mean(used["gm"].to_numpy(),
                                                      used["gm_err"].to_numpy())
    mass = gm * 1e9 / G
    mass_err = err_scaled * 1e9 / G

    lines.append(f"\nCombined ({len(used)} fits, weighted mean):")
    lines.append(f"  GM   = {gm:,.0f} +/- {err_scaled:,.0f} km^3/s^2"
                 f"   (published {gm_lit:,.0f};  {pct(gm, gm_lit):+.2f}%, "
                 f"{(gm - gm_lit) / err_scaled:+.1f} sigma)")
    lines.append(f"  Mass = ({mass:.4e} +/- {mass_err:.1e}) kg"
                 f"   (published {lit['mass_kg']:.5e} kg)")
    if len(used) > 1:
        lines.append(f"  Consistency between moons: chi2 = {chi2:.1f} for {len(used) - 1} dof"
                     f"  (Birge ratio {birge:.2f};"
                     f" {'error scaled up to match the scatter' if birge > 1 else 'moons agree within errors'})")

    # Kepler's law itself
    if len(used) >= 3 and used["moon"].nunique() >= 3:
        alpha, alpha_err, beta, c2, dof = kepler_slope(
            used["a_km"].to_numpy(), used["a_err_km"].to_numpy(),
            used["p_days"].to_numpy(), used["p_err_days"].to_numpy())
        lines.append(f"\nKepler's third law test: a ~ P^alpha")
        lines.append(f"  alpha = {alpha:.4f} +/- {alpha_err:.4f}   (Kepler: 2/3 = 0.6667;"
                     f" {(alpha - 2 / 3) / alpha_err:+.1f} sigma)")
    else:
        alpha = None
        lines.append("\nKepler's law exponent: need at least 3 different moons.")

    # Density and Roche limit
    r_mean, r_eq = lit["r_mean_km"], lit["r_eq_km"]
    rho = mass / (4.0 / 3.0 * np.pi * (r_mean * 1e3) ** 3)
    rho_err = rho * mass_err / mass
    lines.append(f"\nMean density (from the measured mass and the published "
                 f"volumetric mean radius {r_mean:,.0f} km):")
    lines.append(f"  rho = {rho:.0f} +/- {rho_err:.0f} kg/m^3   (published {lit['density']:.0f};"
                 f" {pct(rho, lit['density']):+.1f}%)")

    if planet == "saturn":
        lines.append("\nRoche limit  d = k * R * (rho_planet / rho_satellite)^(1/3)"
                     "   with R = equatorial radius")
        lines.append("  fluid body k = 2.44, rigid body k = 1.26.  Uncertainty comes from the mass only.")
        lines.append(f"{'satellite':<28}{'rho':>7}{'fluid (km)':>13}{'rigid (km)':>12}   in R_Saturn (fluid)")
        for name, rho_s in MOON_DENSITY.items():
            fac = (rho / rho_s) ** (1 / 3)
            fl, rg = 2.44 * r_eq * fac, 1.26 * r_eq * fac
            err = fl * rho_err / rho / 3
            lines.append(f"{name:<28}{rho_s:>7.0f}{fl:>13,.0f}{rg:>12,.0f}   {fl / r_eq:.2f}  (+/- {err:,.0f} km)")
        fac = (rho / MOON_DENSITY['water ice (ring particles)']) ** (1 / 3)
        fluid_ice = 2.44 * r_eq * fac
        lines.append(f"\n  For ice, fluid Roche limit {fluid_ice:,.0f} km = {fluid_ice / r_eq:.2f} R_Saturn."
                     f"  Published: A ring outer edge {A_RING_OUTER_KM:,.0f} km, F ring {F_RING_KM:,.0f} km;"
                     f" the F ring is {pct(F_RING_KM, fluid_ice):+.1f}% from this limit.")

        lines.append("\nMeasured orbit sizes in Saturn radii, against the fluid Roche limit for ice:")
        for _, r in used.iterrows():
            lines.append(f"  {r.moon:<10}{r.year}: a = {r.a_km / r_eq:6.2f} R_Saturn"
                         f"   ({r.a_km / fluid_ice:5.2f} x Roche limit)")

    # Titan's eccentricity
    ecc = df[(df["moon"] == "titan") & (df["used"])]
    lines.append("")

    # Comparison with published orbits
    lines.append("Orbit sizes and periods against published values:")
    lines.append(f"{'moon':<10}{'year':<6}{'a (km)':>12}{'published':>12}{'diff %':>8}"
                 f"{'P (d)':>10}{'published':>11}{'diff %':>8}")
    for _, r in used.iterrows():
        if r.moon in LIT_ORBITS:
            la, lp = LIT_ORBITS[r.moon]
            lines.append(f"{r.moon:<10}{r.year:<6}{r.a_km:>12,.0f}{la:>12,.0f}{pct(r.a_km, la):>+8.2f}"
                         f"{r.p_days:>10.4f}{lp:>11.4f}{pct(r.p_days, lp):>+8.2f}")

    return used, gm, err_scaled, gm_lit, alpha


def plot_roche_limit_rings(used, gm, fit_rows):
    from matplotlib.ticker import FuncFormatter

    saturn = LIT["saturn"]
    mass = gm * 1e9 / G
    density = mass / (4.0 / 3.0 * np.pi * (saturn["r_mean_km"] * 1e3) ** 3)
    roche_rs = 2.44 * (density / MOON_DENSITY["water ice (ring particles)"]) ** (1 / 3)
    ring_inner_rs = C_RING_INNER_KM / saturn["r_eq_km"]
    ring_outer_rs = A_RING_OUTER_KM / saturn["r_eq_km"]
    f_ring_rs = F_RING_KM / saturn["r_eq_km"]
    moons = used.sort_values("year").drop_duplicates("moon", keep="last")
    iapetus_circular = fit_rows.loc[
        (fit_rows["moon"] == "iapetus") & (fit_rows["fit_model"] == "circular"),
        ["year", "a_km"],
    ].sort_values("year")
    if not iapetus_circular.empty:
        moons.loc[moons["moon"] == "iapetus", "a_km"] = iapetus_circular.iloc[-1]["a_km"]

    fig, ax = plt.subplots(figsize=(3.4, 1.45), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xscale("log")
    ax.set_xlim(0.85, 80)
    ax.set_ylim(-0.2, 0.2)
    ax.axhline(0, xmin=0.02, xmax=0.99, color="#343a40", lw=1.3, zorder=1)

    surface_color = "#343a40"
    roche_color = "#cf5c36"
    ring_color = "#d99a24"
    moon_color = "#176b68"
    ax.axvspan(ring_inner_rs, ring_outer_rs, ymin=0.39, ymax=0.61,
               color=ring_color, alpha=0.28, zorder=0)
    ax.vlines(1.0, -0.075, 0.075, color=surface_color, lw=1.0, zorder=3)
    ax.vlines(roche_rs, -0.075, 0.075, color=roche_color, lw=1.0,
              linestyle="--", zorder=2)
    ax.vlines(f_ring_rs, -0.08, 0.08, color=ring_color, lw=1.1, zorder=3)
    ax.annotate("Surface\n1.00", xy=(1.0, 0), xytext=(2, 13),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=8, color=surface_color)
    ax.annotate(f"Roche limit\n{roche_rs:.2f}", xy=(roche_rs, 0),
                xytext=(-6, -18), textcoords="offset points", ha="right",
                va="top", fontsize=8, color=roche_color)
    ax.annotate(f"F ring\n{f_ring_rs:.2f}", xy=(f_ring_rs, 0),
                xytext=(8, 12), textcoords="offset points", ha="left",
                va="bottom", fontsize=8, color="#89551a")
    ax.text(np.sqrt(ring_inner_rs * ring_outer_rs), 0.035, "C–A",
            ha="center", va="bottom", fontsize=8, color="#89551a", zorder=3)

    offsets = {
        "enceladus": (5, 12, "left"), "tethys": (5, -12, "left"),
        "dione": (0, 24, "center"), "rhea": (0, -24, "center"),
        "titan": (0, 12, "center"), "iapetus": (-8, -12, "right"),
    }
    for row in moons.itertuples():
        radius_rs = row.a_km / saturn["r_eq_km"]
        ax.plot(radius_rs, 0, "o", color=moon_color, ms=3, zorder=4)
        dx, dy, align = offsets.get(row.moon, (0, 11, "center"))
        ax.annotate(
            f"{row.moon.capitalize()} {radius_rs:.2f}",
            xy=(radius_rs, 0), xytext=(dx, dy), textcoords="offset points",
            ha=align, va="bottom" if dy > 0 else "top", fontsize=8,
        )

    ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 80])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("Distance from Saturn's centre ($R_{\\mathrm{Saturn}}$)", fontsize=8)
    ax.set_yticks([])
    ax.grid(False, which="both")
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(axis="x", labelsize=8, width=1.0, length=3)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.30, top=0.95)
    fig.savefig(OUT_DIR / "roche_limit_rings.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_viewing_angles(used, fit_rows):
    order = ["enceladus", "tethys", "dione", "rhea", "titan", "iapetus"]
    circular = fit_rows[
        (fit_rows["parent"] == "saturn") & (fit_rows["fit_model"] == "circular")
    ][["moon", "year", "b_over_a", "b_over_a_err"]]
    angles = used[["moon", "year"]].merge(circular, on=["moon", "year"])
    angles = angles.sort_values("year").drop_duplicates("moon", keep="last")
    angles = angles.set_index("moon").reindex(order).dropna(subset=["b_over_a"])
    ratio = angles["b_over_a"].to_numpy(dtype=float)
    ratio_err = angles["b_over_a_err"].to_numpy(dtype=float)
    angles["viewing_angle_deg"] = np.degrees(np.arcsin(np.clip(ratio, -1, 1)))
    angles["viewing_angle_err_deg"] = np.degrees(
        ratio_err / np.sqrt(1.0 - ratio ** 2)
    )

    inner_names = ["enceladus", "tethys", "dione", "rhea"]
    inner = angles.loc[angles.index.isin(inner_names)]
    weights = 1.0 / inner["viewing_angle_err_deg"].to_numpy(dtype=float) ** 2
    inner_mean = float(np.average(inner["viewing_angle_deg"], weights=weights))
    inner_mean_err = float(1.0 / np.sqrt(weights.sum()))

    fig, ax = plt.subplots(figsize=(8.5, 5.5), facecolor="white")
    ax.set_facecolor("white")
    ax.axhspan(inner_mean - inner_mean_err, inner_mean + inner_mean_err,
               color="#d99a24", alpha=0.2,
               label=f"Inner-four weighted mean = {inner_mean:.1f}° ± {inner_mean_err:.1f}°")
    ax.axhline(inner_mean, color="#a86616", lw=1.5, ls="--")

    x = np.arange(len(angles))
    inner_mask = angles.index.isin(inner_names)
    for mask, label, color in (
        (inner_mask, "Inner four", "#176b68"),
        (~inner_mask, "Titan and Iapetus", "#d95f0e"),
    ):
        subset = angles.loc[mask]
        positions = x[mask]
        ax.errorbar(
            positions, subset["viewing_angle_deg"],
            yerr=subset["viewing_angle_err_deg"], fmt="o", ms=7,
            color=color, ecolor=color, elinewidth=1.5, capsize=4,
            label=label, zorder=3,
        )

    ax.set_xticks(x, [moon.capitalize() for moon in angles.index])
    ax.set_ylabel(r"Viewing angle, $B = \arcsin(b/a)$ (degrees)", fontsize=13)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=10, width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "moon_viewing_angles.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    if not FITS_FILE.exists():
        raise SystemExit(f"{FITS_FILE} not found. Run the orbit fit first.")

    df = load()
    lines = ["MEASURED PLANET PROPERTIES FROM MOON ORBITS",
             "Published values are used only for comparison and to reject aliased periods."]
    results = {}

    for planet in ("saturn", "neptune"):
        if (df["parent"] == planet).any() if "parent" in df else False:
            out = planet_section(df, planet, lines)
            if out is not None:
                results[planet] = out

    # Titan eccentricity (from orbit_fits.csv)
    raw = pd.read_csv(FITS_FILE)
    t = raw[(raw["moon"] == "titan") & raw["ecc_e"].notna()]
    if len(t):
        lines.append(f"\n{'=' * 70}\nTITAN ECCENTRICITY\n{'=' * 70}")
        for _, r in t.iterrows():
            lines.append(f"  {int(r['year'])}: e = {r['ecc_e']:.4f} +/- {r['ecc_e_err']:.4f}"
                         f"   (published {LIT_TITAN_E}; {(r['ecc_e'] - LIT_TITAN_E) / r['ecc_e_err']:+.1f} sigma;"
                         f" F-test vs circular p = {r['ecc_p_value']:.2g})")
        lines.append("  Caution: the depth values (dz) come from an ephemeris, so this is a"
                     " consistency check, not an independent measurement.")

    text = "\n".join(lines)
    print(text)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "physics_summary.txt").write_text(text + "\n")
    df.to_csv(OUT_DIR / "physics_moons.csv", index=False)

    # Plot: Kepler's third law
    if "saturn" in results:
        used, gm, gm_err, gm_lit, alpha = results["saturn"]
        plot_roche_limit_rings(used, gm, raw)
        plot_viewing_angles(used, raw)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.3]})
        p_err_low = float((used["p_days"] - used["p_err_days"]).min())
        p_err_high = float((used["p_days"] + used["p_err_days"]).max())
        log_p_low, log_p_high = np.log10(p_err_low), np.log10(p_err_high)
        p_pad = 0.025 * (log_p_high - log_p_low)
        pgrid = np.logspace(log_p_low - p_pad, log_p_high + p_pad, 300)
        measured_curve = (gm * (pgrid * DAY) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
        published_curve = (gm_lit * (pgrid * DAY) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
        ax.loglog(pgrid, measured_curve, "r-",
                  label=f"Measured GM = {gm:,.0f} km$^3$/s$^2$")
        ax.loglog(pgrid, published_curve, "k--",
                  lw=0.9, label=f"Published GM = {gm_lit:,.0f}")
        colours = plt.get_cmap("tab10")
        for i, (moon, g) in enumerate(used.groupby("moon")):
            ax.errorbar(g["p_days"], g["a_km"], yerr=g["a_err_km"], xerr=g["p_err_days"],
                        fmt="o", color=colours(i), label=moon.capitalize(), capsize=3)
            ax2.errorbar(g["p_days"], g["gm_dev_pct"], yerr=100 * g["gm_err"] / gm_lit,
                         fmt="o", color=colours(i), capsize=3)
        ax.set_ylabel("Orbit radius a (km)", fontsize=15)
        ax.legend(fontsize=8)
        ax.grid(False, which="both")
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_xlabel("Period (days)", fontsize=15)
        ax2.set_ylabel("GM vs published (%)", fontsize=14)
        ax2.grid(False, which="both")
        for axis in (ax, ax2):
            axis.tick_params(width=1.4, length=5, labelsize=11)
            for spine in axis.spines.values():
                spine.set_linewidth(1.6)
        a_err_low = float((used["a_km"] - used["a_err_km"]).min())
        a_err_high = float((used["a_km"] + used["a_err_km"]).max())
        a_low = min(a_err_low, float(measured_curve.min()), float(published_curve.min()))
        a_high = max(a_err_high, float(measured_curve.max()), float(published_curve.max()))
        log_a_low, log_a_high = np.log10(a_low), np.log10(a_high)
        a_pad = 0.025 * (log_a_high - log_a_low)
        ax.set_xlim(pgrid[0], pgrid[-1])
        ax.set_ylim(10 ** (log_a_low - a_pad), 10 ** (log_a_high + a_pad))
        fig.tight_layout()
        fig.savefig(OUT_DIR / "kepler_third_law.png", dpi=150)
        plt.close(fig)
        print(f"\nPlot saved: {OUT_DIR / 'kepler_third_law.png'}")

    print(f"Summary saved: {OUT_DIR / 'physics_summary.txt'}")


if __name__ == "__main__":
    main()