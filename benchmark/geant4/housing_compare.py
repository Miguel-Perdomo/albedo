"""Measured Cs-137 spectrum against the reference geometry and the housing variants.

Reads the Geant4 runs of housing.py (variants A, B, in results/geant4/housing/)
and the reference run of the same physics, and, as compare_engines_data.py:

- scales each simulation to the photopeak area of the measurement
  (Gaussian plus line, 610-715 keV) and prints measured / simulated in
  40-150, 150-300, 300-470, 470-560 and 600-720 keV;
- change of A and B against the reference, per emitted photon (no
  normalisation), in the same regions;
- centroid of the backscatter peak (Gaussian plus line, 150-240 keV);
- fraction of each origin (last Compton outside the crystal) among the
  events with broadened energy in 150-300 keV.

The variants are not ALBEDO configs, so their ntuples are not converted
with to_npz.py: the events are read directly and the spectrum CSV is
written with SimulationResult.to_csv on a Setup built from the setup file,
with the resolution of the reference detector.

Writes results/geant4/housing/<run>.csv, results/geant4/housing/summary.csv
(all physics found) and figures/checks/housing_variants and
housing_variants_log: albedo physics, plus the full-physics variants when
--physics full is given (changes then against the full reference).

Example
-------
    conda run -n albedo python benchmark/geant4/housing_compare.py --physics albedo
"""

import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from albedo import load_setup, load_simulation, load_source, plotting
from albedo.geometry import Setup, Volume
from albedo.simulation import SimulationResult

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from normalize_peak import density, fit_area, gauss_line, read_csv, region_counts  # noqa: E402
from to_npz import line_energies, read_ntuple  # noqa: E402

MEASURED = ROOT / "experimental/processed/cs137_nai2x2_747E_d105mm_2026-11-06.csv"
HOUSING = ROOT / "results/geant4/housing"
REFERENCE = {
    "albedo": ROOT / "results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo",
    "full": ROOT / "results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed2_g4full",
}
PEAK = (610.0, 715.0)
BACKSCATTER_FIT = (150.0, 240.0)
ORIGIN_WINDOW = (150.0, 300.0)
REGIONS = [(40, 150), (150, 300), (300, 470), (470, 560), (600, 720)]
ORIGINS = ["direct", "reflector", "housing_Al", "pmt", "liner_Cu", "liner_Sn", "body"]
RATIO_BIN = 10.0
E_MAX = 750.0


def file_setup(path: Path) -> Setup:
    """ALBEDO Setup from a Geant4 setup file, with the nai2x2_747E resolution."""
    volumes, source = [], None
    for line in path.read_text().splitlines():
        f = line.split()
        if f and f[0] == "volume":
            material = None if f[3] == "vacuum" else f[3]
            volumes.append(Volume(f[2], material, float(f[4]), float(f[5]), float(f[6])))
        elif f and f[0] == "source":
            source = tuple(float(x) for x in f[1:4])
    name = next(line.split()[1] for line in path.read_text().splitlines() if line.startswith("setup "))
    return Setup(name, tuple(volumes), source, load_setup("nai2x2_747E").resolution)


def read_run(run_dir: Path) -> SimulationResult:
    """Events of a housing run, emitted energies snapped to the lines as in to_npz."""
    info = dict(line.split(" ", 1) for line in (run_dir / "run.txt").read_text().splitlines())
    setup_text = (run_dir / "setup.txt").read_text()
    setup = file_setup(run_dir / "setup.txt")
    ev = read_ntuple(run_dir)
    lines = line_energies(setup_text)
    emitted = lines[np.argmin(np.abs(ev["emitted"][:, None] - lines[None, :]), axis=1)]
    return SimulationResult(setup, load_source(info["nuclide"].strip()), int(info["histories"]),
                            int(info["seed"]), emitted - ev["missing"], emitted,
                            ev["origin"].astype(int))


def backscatter_centroid(cols, column, error_column=None):
    e, y, dy = density(cols, column, error_column)
    sel = (e >= BACKSCATTER_FIT[0]) & (e <= BACKSCATTER_FIT[1])
    x, yy, dd = e[sel], y[sel], dy[sel]
    p0 = [yy.max() - yy.min(), x[np.argmax(yy)], 15.0, yy.min(), 0.0]
    p, cov = curve_fit(gauss_line, x, yy, p0=p0, sigma=dd, absolute_sigma=True, maxfev=20000)
    return p[1], np.sqrt(cov[1, 1])


def coarse_ratio(measured, simulated, scale):
    edges = np.arange(20.0, E_MAX + RATIO_BIN, RATIO_BIN)
    x, r, dr = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        n_s, dn_s = region_counts(simulated, "smeared", lo, hi)
        if n_m > 0 and n_s > 0:
            x.append(0.5 * (lo + hi))
            r.append(n_m / (scale * n_s))
            dr.append(r[-1] * np.hypot(dn_m / n_m, dn_s / n_s))
    return np.array(x), np.array(r), np.array(dr)


def analyse(physics):
    runs = {"reference": REFERENCE[physics]}
    for variant in ("A", "B"):
        found = sorted(HOUSING.glob(f"Cs-137_nai2x2_747E_housing{variant}_d105_*_g4{physics}"))
        found = [p for p in found if p.is_dir()]
        if found:
            runs[variant] = found[-1]

    measured = read_csv(MEASURED)
    e_m, y_m, dy_m = density(measured, "net", "net_err")
    a_m, da_m, *_ = fit_area(e_m, y_m, dy_m, PEAK)
    c_m, dc_m = backscatter_centroid(measured, "net", "net_err")
    print(f"measured: photopeak area {a_m:.1f} +- {da_m:.1f}, backscatter centroid {c_m:.2f} +- {dc_m:.2f} keV")

    rows, cases = [], {}
    for case, run_dir in runs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = load_simulation(run_dir.with_suffix(".npz")) if case == "reference" else read_run(run_dir)
        csv_path = run_dir.with_suffix(".csv")
        if case != "reference":
            result.to_csv(csv_path, bin_width=2.0, seed=result.seed)
        cols = read_csv(csv_path)
        e_s, y_s, dy_s = density(cols, "smeared")
        a_s, da_s, *_ = fit_area(e_s, y_s, dy_s, PEAK)
        scale = a_m / a_s
        centroid, d_centroid = backscatter_centroid(cols, "smeared")
        cases[case] = dict(cols=cols, e=e_s, y=y_s, scale=scale, n=result.n_histories)

        row = {"case": case, "physics": physics, "run": run_dir.name, "histories": result.n_histories,
               "efficiency": f"{result.efficiency:.6f}", "scale": f"{scale:.6g}",
               "scale_err": f"{scale * np.hypot(da_m / a_m, da_s / a_s):.3g}"}
        for lo, hi in REGIONS:
            n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
            n_s, dn_s = region_counts(cols, "smeared", lo, hi)
            r = n_m / (scale * n_s)
            row[f"meas_sim_{lo}_{hi}"] = f"{r:.4f}"
            row[f"meas_sim_{lo}_{hi}_err"] = f"{r * np.hypot(dn_m / n_m, dn_s / n_s):.4f}"
            ref = cases["reference"]
            n_r, dn_r = region_counts(ref["cols"], "smeared", lo, hi)
            change = (n_s / result.n_histories) / (n_r / ref["n"])
            row[f"change_{lo}_{hi}"] = f"{change:.4f}" if case != "reference" else ""
            row[f"change_{lo}_{hi}_err"] = (f"{change * np.hypot(dn_s / n_s, dn_r / n_r):.4f}"
                                            if case != "reference" else "")
        row["backscatter_centroid_kev"] = f"{centroid:.2f}"
        row["backscatter_centroid_err"] = f"{d_centroid:.2f}"

        e = result.smeared(seed=result.seed)
        sel = (e >= ORIGIN_WINDOW[0]) & (e <= ORIGIN_WINDOW[1])
        names = np.array([result.origin_name(o) for o in range(-1, len(result.setup.volumes))])
        for origin in ORIGINS:
            k = np.sum(names[result.origin[sel] + 1] == origin)
            p = k / sel.sum()
            row[f"frac_{origin}"] = f"{p:.4f}"
            row[f"frac_{origin}_err"] = f"{np.sqrt(p * (1 - p) / sel.sum()):.4f}"
        rows.append(row)

    print(f"\n{physics} physics, normalised to the measured photopeak area")
    print(f"{'':10s}" + "".join(f"{f'{lo}-{hi}':>16s}" for lo, hi in REGIONS) + "   backscatter (keV)")
    for row in rows:
        print(f"{row['case']:<10s}" + "".join(
            f"{row[f'meas_sim_{lo}_{hi}']:>8s} +- {row[f'meas_sim_{lo}_{hi}_err']:<5s}" for lo, hi in REGIONS)
              + f"   {row['backscatter_centroid_kev']} +- {row['backscatter_centroid_err']}")
    print(f"\nchange per emitted photon against the reference")
    for row in rows[1:]:
        print(f"{row['case']:<10s}" + "".join(
            f"{row[f'change_{lo}_{hi}']:>8s} +- {row[f'change_{lo}_{hi}_err']:<5s}" for lo, hi in REGIONS)
              + f"   efficiency {row['efficiency']}")
    print(f"\norigin fractions, broadened energy in {ORIGIN_WINDOW[0]:g}-{ORIGIN_WINDOW[1]:g} keV")
    print(f"{'':10s}" + "".join(f"{o:>16s}" for o in ORIGINS))
    for row in rows:
        print(f"{row['case']:<10s}" + "".join(
            f"{row[f'frac_{o}']:>9s} +- {row[f'frac_{o}_err']:<4s}" for o in ORIGINS))

    return rows, cases, (measured, e_m, y_m)


def figure(measured, e_m, y_m, cases, log):
    plotting.use_style()
    fig, (ax, ar) = plt.subplots(2, 1, sharex=True, figsize=plotting.cm(18, 15),
                                 layout="constrained", height_ratios=(3, 1.3))
    style = {"reference": ("Reference (bare crystal)", "0.45", (0, (4, 2))),
             "A": ("A: reflector + Al", plotting.COLORS["blue"], "-"),
             "B": ("B: A + PMT", plotting.COLORS["red"], "-"),
             "A full": ("A, full physics", plotting.COLORS["blue"], (0, (1, 1))),
             "B full": ("B, full physics", plotting.COLORS["red"], (0, (1, 1)))}
    unit = 1e3
    ax.step(e_m, y_m / unit, where="mid", color="black", lw=1.2, label="Measured")
    for case, run in cases.items():
        label, colour, ls = style[case]
        ax.step(run["e"], run["scale"] * run["y"] / unit, where="mid", color=colour, ls=ls, lw=1.2,
                label=label)
        x, r, dr = coarse_ratio(measured, run["cols"], run["scale"])
        ar.errorbar(x, r, dr, fmt="^" if case.endswith("full") else "o", ms=2.5, color=colour,
                    capsize=0, lw=0.8,
                    mfc="white" if case == "reference" or case.endswith("full") else colour)
    ax.axvspan(*PEAK, color=plotting.COLORS["gray"], alpha=0.15, lw=0)
    ax.set_ylabel(r"Counts / keV $(\times 10^{3})$")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3)
        place = dict(loc="lower center", bbox_to_anchor=(0.38, 0.02))
    else:
        ax.set_ylim(bottom=0)
        place = dict(loc="upper center", bbox_to_anchor=(0.6, 1.0))
    ax.legend(title="Geant4, normalised to the photopeak area", fontsize="x-small",
              title_fontsize="x-small", **place)
    ar.axhline(1.0, color="black", lw=0.8)
    ar.set_ylim(0.6, 2.0)
    ar.set_ylabel("Measured / sim.")
    ar.set_xlabel(r"$E\,(\mathrm{keV})$")
    ar.set_xlim(0.0, E_MAX)
    name = "housing_variants_log" if log else "housing_variants"
    for path in plotting.save(fig, name, plotting.figures_dir() / "checks"):
        print("saved:", path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--physics", nargs="+", default=["albedo"], choices=["albedo", "full"])
    args = parser.parse_args()
    rows, cases, data = [], {}, None
    for physics in args.physics:
        r, c, data = analyse(physics)
        rows += r
        if physics == "albedo":
            cases.update(c)
        else:
            cases.update({f"{k} full": v for k, v in c.items() if k != "reference"})
    for log in (False, True):
        figure(*data, cases, log)
    path = HOUSING / "summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nwritten:", path)


if __name__ == "__main__":
    main()
