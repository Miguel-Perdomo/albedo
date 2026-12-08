"""Measured Cs-137 spectrum against ALBEDO (bare crystal) and Geant4 with the housing.

Every simulation is scaled to the photopeak area of the measurement
(Gaussian plus linear background fitted in the same window), exactly as in
normalize_peak.py. Top: the four spectra. Bottom: measured / simulated in
10 keV bins, so the statistical noise of the data stays readable.

Housing variant A (reflector + Al window, crystal 2.1 mm lower) only exists in
the Geant4 benchmark (benchmark/geant4/housing.py), so it is run with the same
physics as ALBEDO; see results/geant4/housing/.

    python scripts/compare_housing_albedo.py
    python scripts/compare_housing_albedo.py --save checks/cs137_albedo_vs_housingA
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from albedo import plotting

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_peak import density, fit_area, read_csv, region_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ROOT / "experimental/processed/cs137_nai2x2_747E_d105mm_2026-11-06.csv"

# label: (CSV, colour, line style)
RUNS = {
    "ALBEDO, bare crystal": (ROOT / "results/Cs-137_nai2x2_747E_d105_3e8_seed1.csv",
                             plotting.COLORS["red"], "-"),
    "Geant4, reflector + Al (A)": (ROOT / "results/geant4/housing/"
                                   "Cs-137_nai2x2_747E_housingA_d105_1e8_seed41_g4albedo.csv",
                                   plotting.COLORS["blue"], "-"),
}

WINDOW = (610.0, 715.0)                    # photopeak fit, keV
REGIONS = [(40, 150), (150, 300), (300, 470), (470, 560), (560, 610), (600, 720)]
RATIO_BIN = 10.0                            # keV, bottom panel
E_MAX = 750.0


def coarse_ratio(measured, simulated, scale):
    """Measured / scaled simulated counts in RATIO_BIN keV bins."""
    edges = np.arange(20.0, E_MAX + RATIO_BIN, RATIO_BIN)
    centre, ratio, error = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        n_s, dn_s = region_counts(simulated, "smeared", lo, hi)
        if n_m <= 0 or n_s <= 0:
            continue
        r = n_m / (scale * n_s)
        centre.append(0.5 * (lo + hi))
        ratio.append(r)
        error.append(r * np.hypot(dn_m / n_m, dn_s / n_s))
    return np.array(centre), np.array(ratio), np.array(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--save", metavar="NAME", help="save figures/NAME.pdf and .png")
    args = parser.parse_args()

    measured = read_csv(MEASURED)
    e_m, y_m, dy_m = density(measured, "net", "net_err")
    a_m, da_m, *_ = fit_area(e_m, y_m, dy_m, WINDOW)

    runs = {}
    for label, (path, colour, style) in RUNS.items():
        cols = read_csv(path)
        e_s, y_s, dy_s = density(cols, "smeared")
        a_s, da_s, *_ = fit_area(e_s, y_s, dy_s, WINDOW)
        scale = a_m / a_s
        scale_err = scale * np.hypot(da_m / a_m, da_s / a_s)
        runs[label] = dict(cols=cols, e=e_s, y=y_s, scale=scale, colour=colour, style=style)
        print(f"{label:24s} scale = {scale:.5g} +- {scale_err:.2g}")

    print(f"\nmeasured / simulated, normalised to the photopeak area ({WINDOW[0]:g}-{WINDOW[1]:g} keV)")
    print(f"{'region (keV)':>14s}" + "".join(f"{label:>26s}" for label in runs))
    for lo, hi in REGIONS:
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        row = f"{lo:6g} - {hi:<5g}  "
        for run in runs.values():
            n_s, dn_s = region_counts(run["cols"], "smeared", lo, hi)
            r = n_m / (run["scale"] * n_s)
            row += f"{r:16.3f} +- {r * np.hypot(dn_m / n_m, dn_s / n_s):.3f}"
        print(row)

    # Figure
    plotting.use_style()
    fig, (ax, ar) = plt.subplots(2, 1, sharex=True, figsize=plotting.cm(18, 15),
                                 layout="constrained", height_ratios=(3, 1.3))
    unit = 1e3
    ax.step(e_m, y_m / unit, where="mid", color="black", lw=1.2, label="Measured")
    for label, run in runs.items():
        ax.step(run["e"], run["scale"] * run["y"] / unit, where="mid", color=run["colour"],
                ls=run["style"], lw=1.2, label=label)
    ax.axvspan(*WINDOW, color=plotting.COLORS["gray"], alpha=0.15, lw=0)
    ax.set_ylabel(r"Counts / keV $(\times 10^{3})$")
    if args.log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.legend(title=f"normalised to the photopeak area", fontsize="small", title_fontsize="small")

    for label, run in runs.items():
        x, r, dr = coarse_ratio(measured, run["cols"], run["scale"])
        ar.errorbar(x, r, dr, fmt="o", ms=2.5, color=run["colour"], capsize=0, lw=0.8,
                    mfc="white" if run["style"] != "-" else run["colour"])
    ar.axhline(1.0, color="black", lw=0.8)
    ar.set_ylim(0.6, 2.0)
    ar.set_ylabel("Measured / sim.")
    ar.set_xlabel(r"$E\,(\mathrm{keV})$")
    ar.set_xlim(0.0, E_MAX)

    if args.save:
        name = Path(args.save)
        for path in plotting.save(fig, name.name, plotting.figures_dir() / name.parent):
            print("saved:", path)
    plt.show()


if __name__ == "__main__":
    main()
