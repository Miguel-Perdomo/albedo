"""Preliminary reality check for Ba-133 (2026-12-01), and the Mn-54 files of that day.

Same approach as panel6_preliminary.py, whose helpers it uses.

Calibration, fixed before the backscatter region is looked at:

- main: lines of the Ba-133 spectrum itself. The Cs K X-rays as one peak
  at their intensity-weighted mean energy; the doublets 79.6/81.0,
  276.4/302.9 and 356.0/383.8 keV fitted with their LNHB intensity
  ratios and energy separations fixed (widths in the ratio of the detector
  resolution model), each giving the centroid of its strongest line.
  Weighted straight line, centroid errors scaled by sqrt(chi2/ndof);
- control: the one used for Mn-54 of the same day (2026-11-06 three-point
  calibration with the Mn-54 gain ratio).
The one with the smaller residuals on the Ba lines is used.

ALBEDO (Ba-133_nai2x2_747E_d105_3e8_seed3) is scaled to the area of the
356 keV line, from a fit of the 356/384 doublet in 325-415 keV.

The DP5 did not measure dead time in this run (THFA = 62.62): the file
says live = real = 1200 s, which is not true at about 19 000 counts/s
(estimated 12-20 % dead time). The comparison is normalised to a
photopeak, so it does not depend on it.

Writes figures/checks/ba133_calibration_2026-12-01, ba133_vs_albedo{,_log}
and, in results/panel6/, ba133_measured_2026-12-01.csv, ba133_albedo.csv,
ba133_ratio_albedo.csv, mn54_2026-12-01_measured.csv,
mn54_2026-12-01_albedo.csv and mn54_2026-12-01_ratio_albedo.csv.

Example
-------
    python scripts/panel6_ba133.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from albedo import load_setup, load_source, plotting
from albedo.experiment import subtract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_peak import density, region_counts  # noqa: E402
from panel6_preliminary import (CHECKS, MN, MN_PEAK, MN_SIMULATION, OUT, centroid,  # noqa: E402
                                coarse_ratio, figure, fit_area, line, mn_measured, raw,
                                read_csv, region_ratios, three_point, write_curve, write_ratio)

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-01"
SIMULATION = ROOT / "results/Ba-133_nai2x2_747E_d105_3e8_seed3.csv"

source = load_source("Ba-133")
LINES = dict(zip(np.round(source.energy, 4), source.intensity))
xk = source.energy < 40.0
CS_K = float(np.sum(source.energy[xk] * source.intensity[xk]) / source.intensity[xk].sum())

# Calibration peaks: (energies of the group, energy of the reference line, window in keV).
GROUPS = [
    ((CS_K,), CS_K, (24.0, 44.0)),
    ((79.6142, 80.9979), 80.9979, (68.0, 96.0)),
    ((276.3989, 302.8508), 302.8508, (255.0, 325.0)),
    ((356.0129, 383.8485), 356.0129, (330.0, 410.0)),
]
NORMALISATION = (325.0, 415.0)       # keV, 356/384 doublet
BACKSCATTER = (125.0, 185.0)         # keV, Gaussian plus line
REGIONS = [(25, 40), (70, 95), (100, 135), (135, 175), (175, 250), (250, 330), (330, 420)]
E_MAX = 450.0

resolution = load_setup("nai2x2_747E").resolution


def intensity(e):
    return float(source.intensity[xk].sum()) if e == CS_K else LINES[round(e, 4)]


def group_model(energies, reference, slope):
    """Lines of a group in channel space: shared area scale, centroid and width."""
    ref_i = intensity(reference)
    ref_fwhm = float(resolution.fwhm(reference))
    parts = [(e, intensity(e) / ref_i, float(resolution.fwhm(e)) / ref_fwhm) for e in energies]

    def model(x, area, c, s, b0, b1):
        y = b0 + b1 * (x - c)
        for e, rel, k in parts:
            sigma = s * k
            y = y + area * rel * np.exp(-0.5 * ((x - c - (e - reference) / slope) / sigma) ** 2) / (
                np.sqrt(2 * np.pi) * sigma)
        return y
    return model


def fit_group(spectrum, background, energies, reference, window_keV, calibration, slope):
    """Centroid (channel) of the reference line, with its error scaled by sqrt(chi2/ndof)."""
    _, net, variance = subtract(spectrum, background)
    ch = spectrum.channels.astype(float)
    lo, hi = (float(v) for v in calibration.inverse(np.array(window_keV)))
    sel = (ch >= lo) & (ch <= hi)
    x, y, dy = ch[sel], net[sel], np.sqrt(np.maximum(variance[sel], 1.0))
    model = group_model(energies, reference, slope)
    c0 = float(calibration.inverse(np.array([reference]))[0])
    s0 = float(resolution.fwhm(reference)) / 2.3548 / slope
    p0 = [y.sum() * 0.5, c0, s0, y.min(), 0.0]
    p, cov = curve_fit(model, x, y, p0=p0, sigma=dy, absolute_sigma=True, maxfev=50000)
    chi2 = float(np.sum(((y - model(x, *p)) / dy) ** 2))
    ndof = len(x) - len(p)
    err = np.sqrt(cov[1, 1]) * np.sqrt(max(chi2 / ndof, 1.0))
    return dict(energy=reference, energies=energies, centroid=p[1], error=err, params=p, x=x, y=y,
                dy=dy, model=model, chi2=chi2, ndof=ndof)


class Linear:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __call__(self, c):
        return self.a + self.b * np.asarray(c, dtype=float)

    def inverse(self, e):
        return (np.asarray(e, dtype=float) - self.a) / self.b


def control_calibration():
    """2026-11-06 three-point calibration with the channels scaled by the Mn-54 gain ratio."""
    nov, dec = three_point("2026-11-06"), three_point(DATE)
    gain = nov["c"][2] / dec["c"][2]
    return Linear(nov["a"], nov["b"] * gain), dec


def main_calibration(spectrum, background, control):
    calibration, slope = control, control.b
    for _ in range(3):  # the doublet separations in channels depend on the slope
        fits = [fit_group(spectrum, background, e, ref, w, calibration, slope) for e, ref, w in GROUPS]
        c = np.array([f["centroid"] for f in fits])
        dc = np.array([f["error"] for f in fits])
        e = np.array([f["energy"] for f in fits])
        (b, a), cov = np.polyfit(c, e, 1, w=1.0 / (slope * dc), cov="unscaled")
        calibration, slope = Linear(a, b), b
    return calibration, fits, cov


def calibration_figure(fits, main, control):
    plotting.use_style(font_size=12)
    fig = plt.figure(figsize=plotting.cm(36, 11), layout="constrained")
    grid = fig.add_gridspec(2, 5, height_ratios=(3, 1))
    for i, f in enumerate(fits):
        ax = fig.add_subplot(grid[0, i])
        ar = fig.add_subplot(grid[1, i], sharex=ax)
        fine = np.linspace(f["x"][0], f["x"][-1], 400)
        ax.errorbar(f["x"], f["y"] / 1e3, f["dy"] / 1e3, fmt="o", ms=2, color="black", lw=0.8)
        ax.plot(fine, f["model"](fine, *f["params"]) / 1e3, color=plotting.COLORS["red"],
                label=rf"$c = {f['centroid']:.2f} \pm {f['error']:.2f}$")
        name = "Cs K x rays" if len(f["energies"]) == 1 else "/".join(f"{e:.1f}" for e in f["energies"])
        ax.set_title(f"{name} keV", fontsize="medium")
        ax.set_ylabel(r"Counts $(\times 10^3)$")
        ax.legend(fontsize="x-small", title=rf"$\chi^2/\nu = {f['chi2']:.0f}/{f['ndof']}$",
                  title_fontsize="x-small")
        ar.errorbar(f["x"], (f["y"] - f["model"](f["x"], *f["params"])) / f["dy"], 1.0, fmt="o", ms=2,
                    color="black", lw=0.8)
        ar.axhline(0.0, color=plotting.COLORS["gray"], lw=0.8)
        ar.set_ylabel(r"$\Delta/\sigma$")
        ar.set_xlabel("Channel")
        plt.setp(ax.get_xticklabels(), visible=False)
    ax = fig.add_subplot(grid[0, 4])
    ar = fig.add_subplot(grid[1, 4], sharex=ax)
    c = np.array([f["centroid"] for f in fits])
    e = np.array([f["energy"] for f in fits])
    dc = np.array([f["error"] for f in fits])
    cc = np.array([0.0, 420.0])
    ax.plot(cc, main(cc), color=plotting.COLORS["red"], label=rf"$E = {main.a:.2f} + {main.b:.4f}\,c$")
    ax.plot(c, e, "o", color="black")
    ax.set_ylabel(r"$E\,(\mathrm{keV})$")
    ax.legend(fontsize="x-small", title=f"Ba-133, {DATE}", title_fontsize="x-small")
    ar.errorbar(c - 3, e - main(c), main.b * dc, fmt="o", color="black", ms=3, lw=0.8, label="Ba lines")
    ar.errorbar(c + 3, e - control(c), control.b * dc, fmt="s", color=plotting.COLORS["blue"], ms=3,
                lw=0.8, mfc="white", label="Mn control")
    ar.axhline(0.0, color=plotting.COLORS["gray"], lw=0.8)
    ar.set_ylabel(r"$\Delta E\,(\mathrm{keV})$")
    ar.set_xlabel("Channel")
    ar.legend(fontsize="xx-small", ncol=2)
    plt.setp(ax.get_xticklabels(), visible=False)
    for path in plotting.save(fig, f"ba133_calibration_{DATE}", CHECKS):
        print("  saved:", path)
    plt.close(fig)


def doublet_area(cols, column, error_column=None):
    """Area of the 356 keV line from a fit of the 356/384 doublet in NORMALISATION (keV)."""
    e, y, dy = density(cols, column, error_column)
    sel = (e >= NORMALISATION[0]) & (e <= NORMALISATION[1])
    x, yy, dd = e[sel], y[sel], dy[sel]
    model = group_model((356.0129, 383.8485), 356.0129, 1.0)    # channel = keV here
    p0 = [yy.sum() * 0.5, x[np.argmax(yy)], float(resolution.fwhm(356.0)) / 2.3548, yy.min(), 0.0]
    p, cov = curve_fit(model, x, yy, p0=p0, sigma=dd, absolute_sigma=True, maxfev=50000)
    chi2 = float(np.sum(((yy - model(x, *p)) / dd) ** 2)) / (len(x) - len(p))
    return p[0], np.sqrt(cov[0, 0]), p[1], chi2


def ba133():
    spectrum, background = raw(DATE, "Ba-133"), raw(DATE, "Fondo")
    control, _ = control_calibration()
    main, fits, cov = main_calibration(spectrum, background, control)
    print(f"Ba-133 {DATE}: Cs K x rays at their weighted mean {CS_K:.4f} keV")
    print(f"  main:    E = {main.a:.3f} + {main.b:.5f} c   (a +- {np.sqrt(cov[1, 1]):.3f}, "
          f"b +- {np.sqrt(cov[0, 0]):.5f})")
    print(f"  control: E = {control.a:.3f} + {control.b:.5f} c   (Mn-54 of {DATE})")
    print(f"  {'line (keV)':>12s} {'centroid (ch)':>17s} {'chi2/ndof':>11s} {'res. main':>10s} {'res. control':>13s}")
    res = {"main": [], "control": []}
    for f in fits:
        r_main, r_ctrl = f["energy"] - float(main(f["centroid"])), f["energy"] - float(control(f["centroid"]))
        res["main"].append(r_main)
        res["control"].append(r_ctrl)
        print(f"  {f['energy']:12.3f} {f['centroid']:9.3f} +- {f['error']:5.3f} {f['chi2']:6.0f}/{f['ndof']:<4d} "
              f"{r_main:+10.2f} {r_ctrl:+13.2f}")
    rms = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in res.items()}
    print(f"  rms residual: main {rms['main']:.2f} keV, control {rms['control']:.2f} keV")
    chosen = min(rms, key=rms.get)
    calibration = main if chosen == "main" else control
    print(f"  used: {chosen}")
    calibration_figure(fits, main, control)

    _, net, variance = subtract(spectrum, background)
    edges = calibration(spectrum.channel_edges)
    measured = {"e_low": edges[:-1], "e_high": edges[1:], "energy": 0.5 * (edges[:-1] + edges[1:]),
                "net": net, "net_err": np.sqrt(np.maximum(variance, 1.0))}
    sim = read_csv(SIMULATION)
    a_m, da_m, mu_m, chi_m = doublet_area(measured, "net", "net_err")
    a_s, da_s, mu_s, chi_s = doublet_area(sim, "smeared")
    scale = a_m / a_s
    print(f"  356 keV area ({NORMALISATION[0]:g}-{NORMALISATION[1]:g} keV, 356/384 doublet): measured "
          f"{a_m:.0f} +- {da_m:.0f} (at {mu_m:.2f} keV, chi2/ndof {chi_m:.1f}), ALBEDO {a_s:.0f} "
          f"(at {mu_s:.2f} keV); scale {scale:.5g}")

    c_m = centroid(measured, "net", BACKSCATTER, "net_err")
    c_s = centroid(sim, "smeared", BACKSCATTER)
    ratios = region_ratios(measured, sim, scale, REGIONS)

    note = (f"Ba-133 measured {DATE}, net (same-day background), calibrated ({chosen} calibration). "
            "Dead time NOT measured by the DP5 (THFA 62.62; live = real = 1200 s in the file, "
            "about 12-20 % dead time estimated at 19 kcps); counts not corrected. Not scaled")
    print("Ba-133 curves")
    write_curve(OUT / f"ba133_measured_{DATE}.csv", measured, "net", "net_err", 1.0, note)
    write_curve(OUT / "ba133_albedo.csv", sim, "smeared", None, scale,
                f"ALBEDO {SIMULATION.stem}, broadened, scaled to the measured area of the 356 keV line")
    x, r, dr = coarse_ratio(measured, sim, scale, E_MAX)
    write_ratio(OUT / "ba133_ratio_albedo.csv", x, r, dr,
                f"Ba-133 measured {DATE} / ALBEDO (normalised to the 356 keV line; measurement not "
                "dead-time corrected, irrelevant for the ratio)")
    e_m, y_m, _ = density(measured, "net", "net_err")
    e_s, y_s, _ = density(sim, "smeared")
    for log in (False, True):
        figure([(e_m, y_m, f"Measured {DATE}", "black", "-"),
                (e_s, scale * y_s, "ALBEDO", plotting.COLORS["red"], "-")],
               [(x, r, dr, "black", "o", True)], E_MAX, "ba133_vs_albedo", log, ylim=(0.0, 4.0),
               title="normalised to the 356 keV line")
    return c_m, c_s, ratios


def mn54_december():
    """Mn-54 of 2026-12-01 at its own photopeak area (calibration as in panel6_preliminary)."""
    control, _ = control_calibration()
    measured = mn_measured(DATE, control)
    sim = read_csv(MN_SIMULATION)
    e_m, y_m, dy_m = density(measured, "net", "net_err")
    e_s, y_s, dy_s = density(sim, "smeared")
    a_m, *_ = fit_area(e_m, y_m, dy_m, MN_PEAK)
    a_s, *_ = fit_area(e_s, y_s, dy_s, MN_PEAK)
    scale = a_m / a_s
    print("Mn-54 of 2026-12-01, at its own photopeak area")
    write_curve(OUT / f"mn54_{DATE}_measured.csv", measured, "net", "net_err", 1.0,
                f"Mn-54 measured {DATE}, net (same-day background), calibration 2026-11-06 x Mn-54 "
                "gain ratio, not scaled")
    write_curve(OUT / f"mn54_{DATE}_albedo.csv", sim, "smeared", None, scale,
                f"ALBEDO {MN_SIMULATION.stem}, broadened, scaled to the photopeak area of the {DATE} measurement")
    x, r, dr = coarse_ratio(measured, sim, scale, 950.0)
    write_ratio(OUT / f"mn54_{DATE}_ratio_albedo.csv", x, r, dr, f"Mn-54 measured {DATE} / ALBEDO")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (c_m, dc_m), (c_s, dc_s), ratios = ba133()
    mn54_december()
    print(f"\nBa-133: backscatter-region centroid (Gaussian plus line, {BACKSCATTER[0]:g}-{BACKSCATTER[1]:g} keV)")
    print(f"  measured {c_m:.2f} +- {dc_m:.2f} keV, ALBEDO {c_s:.2f} +- {dc_s:.2f} keV")
    print("Ba-133: measured / ALBEDO, normalised to the 356 keV line")
    for (lo, hi), (r, dr) in zip(REGIONS, ratios):
        print(f"  {lo:4d}-{hi:<4d} keV  {r:.3f} +- {dr:.3f}")


if __name__ == "__main__":
    main()
