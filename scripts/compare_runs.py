"""Compare two simulated spectra bin by bin (e.g. before and after a geometry change).

Both CSV files from scripts/simulate.py must share the same bins. The
reference run is scaled by the ratio of histories, so no fit is involved,
and each bin gives the residual

    r = (N_new - k N_ref) / sqrt(N_new + k^2 N_ref),   k = n_new / n_ref,

with Poisson errors from both runs. Printed: chi2/ndof over all bins with
counts and, for each region, chi2/ndof and the ratio new / reference.

Example
-------
    python scripts/compare_runs.py \\
        results/cs137_nai2x2_747E_d105mm_3e8_seed1.csv \\
        results/Cs-137_nai2x2_747E_d105_3e8_seed1.csv \\
        --regions 40 150 150 300 300 470 470 560 600 720 --log --save checks/cs137_old_vs_new
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from albedo import plotting


def read_csv(path):
    """Columns of a spectrum CSV as a dict, plus the number of histories."""
    with open(path) as f:
        header = [line[2:].strip() for line in f if line.startswith("#")]
    names = header[-1].split(",")
    histories = next(int(line.split()[1]) for line in header if line.startswith("histories:"))
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    return {name: data[:, i] for i, name in enumerate(names)}, histories


def region_stats(energy, new, ref, k, lo, hi):
    """chi2/ndof and ratio new / (k ref) for the bins with centre in [lo, hi]."""
    sel = (energy >= lo) & (energy <= hi) & (new + ref > 0)
    var = new[sel] + k**2 * ref[sel]
    chi2 = np.sum((new[sel] - k * ref[sel]) ** 2 / var)
    n, r = new[sel].sum(), k * ref[sel].sum()
    ratio = n / r
    ratio_err = ratio * np.sqrt(1.0 / n + 1.0 / ref[sel].sum())
    return chi2 / sel.sum(), ratio, ratio_err


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", help="CSV of the reference (old) run")
    parser.add_argument("new", help="CSV of the new run")
    parser.add_argument("--column", default="smeared", help="column to compare (default smeared)")
    parser.add_argument("--regions", nargs="+", type=float, default=[], metavar="E",
                        help="pairs of limits in keV: lo1 hi1 lo2 hi2 ...")
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--labels", nargs=2, help="legend labels (default: the file names)")
    parser.add_argument("--save", metavar="NAME", help="save figures/NAME.pdf and .png")
    args = parser.parse_args()
    if len(args.regions) % 2:
        parser.error("--regions needs pairs of limits")

    ref_cols, n_ref = read_csv(args.reference)
    new_cols, n_new = read_csv(args.new)
    if not np.array_equal(ref_cols["e_low"], new_cols["e_low"]):
        raise SystemExit("the two runs have different bins")
    energy = new_cols["energy"]
    width = new_cols["e_high"] - new_cols["e_low"]
    ref, new = ref_cols[args.column], new_cols[args.column]
    k = n_new / n_ref

    used = new + ref > 0
    sigma = np.sqrt(np.where(used, new + k**2 * ref, 1.0))
    residual = np.where(used, (new - k * ref) / sigma, 0.0)
    print(f"{args.column}: histories {n_ref:.3e} (ref) and {n_new:.3e} (new), k = {k:.4g}")
    print(f"all bins: chi2/ndof = {np.sum(residual[used] ** 2) / used.sum():.2f} "
          f"({used.sum()} bins)")
    print(f"{'region (keV)':>14s}  {'chi2/ndof':>9s}  {'new/ref':>15s}")
    for lo, hi in zip(args.regions[::2], args.regions[1::2]):
        chi2, ratio, ratio_err = region_stats(energy, new, ref, k, lo, hi)
        print(f"{lo:6g} - {hi:<5g}  {chi2:9.2f}  {ratio:7.4f} +- {ratio_err:.4f}")

    plotting.use_style()
    fig, (ax, ax_r) = plt.subplots(2, 1, sharex=True, figsize=plotting.cm(18, 14),
                                   layout="constrained", height_ratios=(3, 1))
    labels = args.labels or [plotting.tex_escape(Path(p).name) for p in (args.reference, args.new)]
    ax.step(energy, k * ref / width, where="mid", color="black", label=labels[0])
    ax.step(energy, new / width, where="mid", color=plotting.COLORS["red"], label=labels[1])
    ax.set_ylabel(r"Counts / keV")
    if args.log:
        ax.set_yscale("log")
    ax.legend(title=f"{args.column}, scaled by histories ($k = {k:.4g}$)",
              fontsize="x-small", title_fontsize="x-small")

    ax_r.step(energy, residual, where="mid", color=plotting.COLORS["red"])
    for level in (-2, 0, 2):
        ax_r.axhline(level, color=plotting.COLORS["gray"], lw=0.8, ls="-" if level == 0 else "--")
    for lo, hi in zip(args.regions[::2], args.regions[1::2]):
        ax_r.axvspan(lo, hi, color=plotting.COLORS["gray"], alpha=0.1, lw=0)
    ax_r.set_ylim(-5, 5)
    ax_r.set_xlabel(r"$E\,(\mathrm{keV})$")
    ax_r.set_ylabel(r"$\Delta/\sigma$")
    ax_r.set_xlim(energy[0] - 0.5 * width[0], energy[-1] + 0.5 * width[-1])

    if args.save:
        name = Path(args.save)
        for path in plotting.save(fig, name.name, plotting.figures_dir() / name.parent):
            print("saved:", path)
    plt.show()


if __name__ == "__main__":
    main()
