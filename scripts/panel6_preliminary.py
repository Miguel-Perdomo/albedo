"""Preliminary reality check: measured Cs-137 and Mn-54 against the simulations.

Mn-54, two sessions (2026-11-06, 2026-12-01). Each session is calibrated
first with three peaks of the same day: the Ba K X-rays (32.9413 keV) and
the 661.657 keV peak of the Cs-137 run, and the 834.848 keV peak of the
Mn-54 run (Gaussian plus line, weighted straight line, centroid errors
scaled by sqrt(chi2/ndof)). For 2026-12-01 the Cs-137 run was taken at a
high rate, so a second calibration is tried: that of 2026-11-06 with the
channels scaled by the Mn-54 gain ratio; the one with the smaller residual
at the Mn-54 photopeak is used. The calibration is fixed before the
backscatter peak is looked at, and not adjusted afterwards.

Cs-137: the 2026-11-06 spectrum as calibrated in experimental/processed
(two peaks), against ALBEDO and Geant4 with ALBEDO's physics.

Simulations are scaled to the measured photopeak area (Gaussian plus line;
Cs 610-715 keV, Mn the same window with its edges scaled by the FWHM ratio).
The backscatter centroid is a Gaussian plus line in 150-240 keV (Cs) and the
same window shifted by the change of E'(180 deg) (Mn).

Writes figures/checks/mn54_calibration_<date>, mn54_vs_albedo{,_log},
cs137_vs_albedo_g4albedo{,_log} (pdf, png) and, ready to plot,
results/panel6/*.csv (see write_curve and write_ratio).

Example
-------
    python scripts/panel6_preliminary.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from albedo import load_setup, plotting
from albedo.experiment import PROCESSED_DIR, RAW_DIR, _peak_model, fit_peak, read_mca, subtract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_peak import density, fit_area, gauss_line, read_csv, region_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKS = plotting.figures_dir() / "checks"
OUT = ROOT / "results" / "panel6"
FILE = "{}_nai2x2_747E/{}_1200s{}_NaI2x2_campo_01993411_1000V_Gain8_tp3.2_FTW0.10_barril.mca"

M_E = 510.99895
BA_K, CS, MN = 32.9413, 661.657, 834.848
CS_PEAK, CS_BACKSCATTER = (610.0, 715.0), (150.0, 240.0)
RATIO_BIN = 10.0

SESSIONS = ("2026-11-06", "2026-12-01")
WINDOWS = {  # energy -> (spectrum, fit window in channels)
    "2026-11-06": {BA_K: ("Cs-137", (24, 50)), CS: ("Cs-137", (590, 690)), MN: ("Mn-54", (740, 840))},
    "2026-12-01": {BA_K: ("Cs-137", (22, 64)), CS: ("Cs-137", (570, 690)), MN: ("Mn-54", (740, 840))},
}

CS_MEASURED = PROCESSED_DIR / "cs137_nai2x2_747E_d105mm_2026-11-06.csv"
CS_SIMULATIONS = {
    "albedo": ("ALBEDO", ROOT / "results/Cs-137_nai2x2_747E_d105_3e8_seed1.csv"),
    "geant4_albedo": ("Geant4, same physics",
                      ROOT / "results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo.csv"),
}
MN_SIMULATION = ROOT / "results/Mn-54_nai2x2_747E_d105_1e9_seed1.csv"
CS_REGIONS = [(40, 150), (150, 300), (300, 470), (470, 560), (600, 720)]
MN_REGIONS = [(40, 150), (150, 300), (300, 600), (600, 760)]


def e_back(e):
    return e / (1.0 + 2.0 * e / M_E)


resolution = load_setup("nai2x2_747E").resolution
k_fwhm = float(resolution.fwhm(MN) / resolution.fwhm(CS))
MN_PEAK = (MN - (CS - CS_PEAK[0]) * k_fwhm, MN + (CS_PEAK[1] - CS) * k_fwhm)
MN_BACKSCATTER = tuple(e + e_back(MN) - e_back(CS) for e in CS_BACKSCATTER)


# --- calibration -------------------------------------------------------------

def raw(date, what):
    return read_mca(RAW_DIR / FILE.format(date, what, "" if what == "Fondo" else "_d105mm"))


def three_point(date):
    background = raw(date, "Fondo")
    spectra = {what: raw(date, what) for what in ("Cs-137", "Mn-54")}
    fits = [fit_peak(spectra[what], energy, window, background)
            for energy, (what, window) in WINDOWS[date].items()]
    c = np.array([f.centroid for f in fits])
    dc = np.array([f.centroid_err * np.sqrt(max(f.chi2 / f.ndof, 1.0)) for f in fits])
    e = np.array([f.energy for f in fits])
    b0 = np.polyfit(c, e, 1)[0]
    (b, a), cov = np.polyfit(c, e, 1, w=1.0 / (b0 * dc), cov="unscaled")
    return dict(date=date, a=a, b=b, cov=cov, fits=fits, c=c, dc=dc, e=e,
                residual=e - (a + b * c), sigma_e=b * dc)


def line(k):
    return lambda c: k["a"] + k["b"] * np.asarray(c, dtype=float)


def choose_calibrations():
    cal = {date: three_point(date) for date in SESSIONS}
    print("Mn-54 calibrations, three peaks of the same day")
    for date, k in cal.items():
        print(f"  {date}: E = {k['a']:.3f} + {k['b']:.5f} c")
        for f, dc, r in zip(k["fits"], k["dc"], k["residual"]):
            print(f"     {f.energy:8.3f} keV  {f.centroid:8.3f} +- {dc:5.3f} ch  chi2/ndof "
                  f"{f.chi2:6.1f}/{f.ndof:<3d}  residual {r:+6.2f} keV")
        calibration_figure(k)

    nov, dec = cal["2026-11-06"], cal["2026-12-01"]
    gain = nov["c"][2] / dec["c"][2]
    candidates = {"three points of 2026-12-01": line(dec),
                  "2026-11-06 with the Mn-54 gain ratio": lambda c: line(nov)(gain * np.asarray(c))}
    residual = {name: MN - float(f(dec["c"][2])) for name, f in candidates.items()}
    channels = np.linspace((150.0 - dec["a"]) / dec["b"], (300.0 - dec["a"]) / dec["b"], 50)
    diff = candidates["2026-11-06 with the Mn-54 gain ratio"](channels) - line(dec)(channels)
    print(f"  2026-12-01: Mn-54 gain ratio Nov/Dec = {gain:.5f}")
    for name, r in residual.items():
        print(f"     {name:38s} residual at 834.848 keV {r:+.2f} keV")
    print(f"     gain-ratio minus three-point in 150-300 keV: {diff.min():+.2f} to {diff.max():+.2f} keV")
    chosen = min(residual, key=lambda n: abs(residual[n]))
    print(f"  used: 2026-11-06 three points; 2026-12-01 {chosen}")
    return {"2026-11-06": line(nov), "2026-12-01": candidates[chosen]}


def calibration_figure(k):
    plotting.use_style(font_size=12)
    fig = plt.figure(figsize=plotting.cm(30, 11), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(3, 1))
    for i, p in enumerate(k["fits"]):
        ax = fig.add_subplot(grid[0, i])
        ar = fig.add_subplot(grid[1, i], sharex=ax)
        fine = np.linspace(p.x[0], p.x[-1], 400)
        ax.errorbar(p.x, p.y / 1e3, p.y_err / 1e3, fmt="o", ms=2, color="black", lw=0.8)
        ax.plot(fine, _peak_model(fine, *p.params) / 1e3, color=plotting.COLORS["red"],
                label=rf"$c = {p.centroid:.2f} \pm {k['dc'][i]:.2f}$")
        ax.set_title(f"{p.energy:g} keV ({p.spectrum.split('_')[0]})", fontsize="medium")
        ax.set_ylabel(r"Counts $(\times 10^3)$")
        ax.legend(fontsize="x-small")
        ar.errorbar(p.x, (p.y - _peak_model(p.x, *p.params)) / p.y_err, 1.0, fmt="o", ms=2,
                    color="black", lw=0.8)
        ar.axhline(0.0, color=plotting.COLORS["gray"], lw=0.8)
        ar.set_ylabel(r"$\Delta/\sigma$")
        ar.set_xlabel("Channel")
        plt.setp(ax.get_xticklabels(), visible=False)
    ax = fig.add_subplot(grid[0, 3])
    ar = fig.add_subplot(grid[1, 3], sharex=ax)
    c = np.array([0.0, 900.0])
    ax.plot(c, line(k)(c), color=plotting.COLORS["red"], label=rf"$E = {k['a']:.2f} + {k['b']:.4f}\,c$")
    ax.plot(k["c"], k["e"], "o", color="black")
    ax.set_ylabel(r"$E\,(\mathrm{keV})$")
    ax.legend(fontsize="x-small", title=k["date"], title_fontsize="x-small")
    ar.errorbar(k["c"], k["residual"], k["sigma_e"], fmt="o", color="black", ms=3, lw=0.8)
    ar.axhline(0.0, color=plotting.COLORS["gray"], lw=0.8)
    ar.set_ylabel(r"$\Delta E\,(\mathrm{keV})$")
    ar.set_xlabel("Channel")
    plt.setp(ax.get_xticklabels(), visible=False)
    for path in plotting.save(fig, f"mn54_calibration_{k['date']}", CHECKS):
        print("  saved:", path)
    plt.close(fig)


def mn_measured(date, calibration):
    spectrum, background = raw(date, "Mn-54"), raw(date, "Fondo")
    _, net, variance = subtract(spectrum, background)
    edges = calibration(spectrum.channel_edges)
    return {"e_low": edges[:-1], "e_high": edges[1:], "energy": 0.5 * (edges[:-1] + edges[1:]),
            "net": net, "net_err": np.sqrt(np.maximum(variance, 1.0))}


# --- comparison --------------------------------------------------------------

def centroid(cols, column, window, error_column=None):
    e, y, dy = density(cols, column, error_column)
    sel = (e >= window[0]) & (e <= window[1])
    x, yy, dd = e[sel], y[sel], dy[sel]
    p, cov = curve_fit(gauss_line, x, yy, p0=[yy.max() - yy.min(), x[np.argmax(yy)], 15.0, yy.min(), 0.0],
                       sigma=dd, absolute_sigma=True, maxfev=20000)
    return p[1], np.sqrt(cov[1, 1])


def coarse_ratio(measured, simulated, scale, e_max):
    edges = np.arange(20.0, e_max + RATIO_BIN, RATIO_BIN)
    x, r, dr = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        n_s, dn_s = region_counts(simulated, "smeared", lo, hi)
        if n_m > 0 and n_s > 0:
            x.append(0.5 * (lo + hi))
            r.append(n_m / (scale * n_s))
            dr.append(r[-1] * np.hypot(dn_m / n_m, dn_s / n_s))
    return np.array(x), np.array(r), np.array(dr)


def region_ratios(measured, simulated, scale, regions):
    out = []
    for lo, hi in regions:
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        n_s, dn_s = region_counts(simulated, "smeared", lo, hi)
        r = n_m / (scale * n_s)
        out.append((r, r * np.hypot(dn_m / n_m, dn_s / n_s)))
    return out


def write_curve(path, cols, column, error_column, scale, description):
    """energy (keV, bin centre), counts_per_keV and error, both times scale."""
    e, y, dy = density(cols, column, error_column)
    header = (f"{description}\nscale applied: {scale:.6g}\n"
              "energy: bin centre (keV); counts_per_keV: counts / bin width (keV), scaled; "
              "error: its statistical uncertainty\nenergy,counts_per_keV,error")
    np.savetxt(path, np.column_stack([e, scale * y, scale * dy]), delimiter=",", header=header,
               fmt=["%.4f", "%.6g", "%.4g"])
    print("  written:", path)


def write_ratio(path, x, r, dr, description):
    header = (f"{description}\nenergy: centre of the {RATIO_BIN:g} keV bin (keV); ratio: measured / "
              "simulated (simulated scaled to the measured photopeak area); error: statistical "
              "(both)\nenergy,ratio,error")
    np.savetxt(path, np.column_stack([x, r, dr]), delimiter=",", header=header, fmt=["%.1f", "%.5f", "%.5f"])
    print("  written:", path)


def figure(curves, ratios, e_max, name, log, ylim=(0.5, 2.5),
           title="normalised to the photopeak area"):
    """curves: [(e, y, label, colour, style)]; ratios: [(x, r, dr, colour, marker, filled)]."""
    plotting.use_style()
    fig, (ax, ar) = plt.subplots(2, 1, sharex=True, figsize=plotting.cm(18, 15),
                                 layout="constrained", height_ratios=(3, 1.3))
    unit = 1e3
    for e, y, label, colour, style in curves:
        ax.step(e, y / unit, where="mid", color=colour, ls=style, lw=1.2, label=label)
    for x, r, dr, colour, marker, filled in ratios:
        ar.errorbar(x, r, dr, fmt=marker, ms=2.5, color=colour, capsize=0, lw=0.8,
                    mfc=colour if filled else "white")
    ax.set_ylabel(r"Counts / keV $(\times 10^{3})$")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3 * max(c[1].max() for c in curves) / unit)
    else:
        ax.set_ylim(bottom=0)
    ax.legend(title=title, fontsize="small", title_fontsize="small")
    ar.axhline(1.0, color="black", lw=0.8)
    ar.set_ylim(*ylim)
    ar.set_ylabel("Measured / sim.")
    ar.set_xlabel(r"$E\,(\mathrm{keV})$")
    ar.set_xlim(0.0, e_max)
    for path in plotting.save(fig, name + ("_log" if log else ""), CHECKS):
        print("  saved:", path)
    plt.close(fig)


def mn54(table):
    calibration = choose_calibrations()
    sim = read_csv(MN_SIMULATION)
    e_s, y_s, dy_s = density(sim, "smeared")
    area_s, *_ = fit_area(e_s, y_s, dy_s, MN_PEAK)
    table.append(("Mn-54", "ALBEDO", centroid(sim, "smeared", MN_BACKSCATTER), None))

    runs = {}
    for date in SESSIONS:
        cols = mn_measured(date, calibration[date])
        e_m, y_m, dy_m = density(cols, "net", "net_err")
        area, *_ = fit_area(e_m, y_m, dy_m, MN_PEAK)
        runs[date] = dict(cols=cols, e=e_m, y=y_m, area=area, scale=area / area_s)
        table.append(("Mn-54", f"measured {date}", centroid(cols, "net", MN_BACKSCATTER, "net_err"),
                      region_ratios(cols, sim, area / area_s, MN_REGIONS)))

    # Everything on the scale of 2026-11-06: Dec 1 drawn at the same photopeak area.
    ref = runs["2026-11-06"]
    print("Mn-54 curves")
    write_curve(OUT / "mn54_albedo.csv", sim, "smeared", None, ref["scale"],
                "ALBEDO Mn-54_nai2x2_747E_d105_1e9_seed1, broadened, scaled to the photopeak area "
                "of the 2026-11-06 measurement")
    curves, ratios = [], []
    for date, colour, marker in (("2026-11-06", "black", "o"), ("2026-12-01", plotting.COLORS["blue"], "s")):
        run = runs[date]
        k = ref["area"] / run["area"]
        write_curve(OUT / f"mn54_measured_{date}.csv", run["cols"], "net", "net_err", k,
                    f"Mn-54 measured {date}, net (same-day background), calibrated, scaled by {k:.6g} "
                    "to the photopeak area of 2026-11-06")
        x, r, dr = coarse_ratio(run["cols"], sim, run["scale"], 950.0)
        write_ratio(OUT / f"mn54_ratio_{date}.csv", x, r, dr, f"Mn-54 measured {date} / ALBEDO")
        curves.append((run["e"], k * run["y"], f"Measured {date}", colour, "-"))
        ratios.append((x, r, dr, colour, marker, True))
    curves.append((e_s, ref["scale"] * y_s, "ALBEDO", plotting.COLORS["red"], "-"))
    for log in (False, True):
        figure(curves, ratios, 950.0, "mn54_vs_albedo", log)


def cs137(table):
    measured = read_csv(CS_MEASURED)
    e_m, y_m, dy_m = density(measured, "net", "net_err")
    area_m, *_ = fit_area(e_m, y_m, dy_m, CS_PEAK)
    table.append(("Cs-137", "measured 2026-11-06", centroid(measured, "net", CS_BACKSCATTER, "net_err"), None))

    print("Cs-137 curves")
    write_curve(OUT / "cs137_measured_2026-11-06.csv", measured, "net", "net_err", 1.0,
                f"Cs-137 measured 2026-11-06, net, calibrated ({CS_MEASURED.name}), not scaled")
    curves = [(e_m, y_m, "Measured 2026-11-06", "black", "-")]
    ratios = []
    styles = {"albedo": (plotting.COLORS["red"], "-", "o", True),
              "geant4_albedo": ("0.45", (0, (4, 2)), "o", False)}
    for key, (label, path) in CS_SIMULATIONS.items():
        if not path.exists():  # the Geant4 run needs benchmark/geant4; ALBEDO alone still works
            print(f"  skipped {label}: {path.relative_to(ROOT)} not found")
            continue
        sim = read_csv(path)
        e_s, y_s, dy_s = density(sim, "smeared")
        area_s, *_ = fit_area(e_s, y_s, dy_s, CS_PEAK)
        scale = area_m / area_s
        table.append(("Cs-137", label, centroid(sim, "smeared", CS_BACKSCATTER),
                      region_ratios(measured, sim, scale, CS_REGIONS)))
        write_curve(OUT / f"cs137_{key}.csv", sim, "smeared", None, scale,
                    f"{label} ({path.name}), broadened, scaled to the measured photopeak area")
        x, r, dr = coarse_ratio(measured, sim, scale, 750.0)
        write_ratio(OUT / f"cs137_ratio_{key}.csv", x, r, dr, f"Cs-137 measured 2026-11-06 / {label}")
        colour, style, marker, filled = styles[key]
        curves.append((e_s, scale * y_s, label, colour, style))
        ratios.append((x, r, dr, colour, marker, filled))
    for log in (False, True):
        figure(curves, ratios, 750.0, "cs137_vs_albedo_g4albedo", log)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Mn-54 windows: photopeak {MN_PEAK[0]:.1f}-{MN_PEAK[1]:.1f} keV, "
          f"backscatter fit {MN_BACKSCATTER[0]:.1f}-{MN_BACKSCATTER[1]:.1f} keV\n")
    table = []
    mn54(table)
    cs137(table)

    for nuclide, regions in (("Cs-137", CS_REGIONS), ("Mn-54", MN_REGIONS)):
        print(f"\n{nuclide}: backscatter centroid and measured / simulated (photopeak-area normalised)")
        print(f"  {'':26s} {'backscatter (keV)':>18s}" + "".join(f"{f'{lo}-{hi}':>16s}" for lo, hi in regions))
        for nuc, label, (c, dc), ratios in table:
            if nuc != nuclide:
                continue
            cells = "".join(f"{r:9.3f} +- {dr:.3f}" for r, dr in ratios) if ratios else ""
            print(f"  {label:26s} {c:9.2f} +- {dc:<5.2f}  {cells}")
    print("\n  Cs-137 rows of simulations: measured 2026-11-06 / that simulation;"
          " Mn-54 rows of measurements: that measurement / ALBEDO")


if __name__ == "__main__":
    main()
