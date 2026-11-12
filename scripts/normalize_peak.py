"""Scale a simulated spectrum to a measured one by the photopeak area.

Both CSV files are converted to counts per keV, because their bins have
different widths (2 keV in the simulation, about 1 keV per channel in the
measurement). The same model, a Gaussian on a linear background, is
fitted to both inside the same energy window, and the simulation is
multiplied by

    scale = A_measured / A_simulated,   A = h * sigma * sqrt(2 pi),

where h is the height of the Gaussian (counts/keV) and sigma its width (keV).

Example
-------
    python scripts/normalize_peak.py \\
        experimental/processed/cs137_nai2x2_747E_d105mm_2026-11-06.csv \\
        results/cs137_nai2x2_747E_d105mm_3e8_seed1.csv --window 610 715
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from albedo import plotting


def read_csv(path):
    """Columns of a spectrum CSV as a dict, using the last header line as names."""
    with open(path) as f:
        header = [line[2:].strip() for line in f if line.startswith("#")]
    names = header[-1].split(",")
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    return {name: data[:, i] for i, name in enumerate(names)}


def density(cols, column, error_column=None):
    """Energy, counts/keV and its uncertainty."""
    width = cols["e_high"] - cols["e_low"]
    counts = cols[column]
    if error_column is None:
        error = np.sqrt(np.maximum(counts, 1.0))
    else:
        error = cols[error_column]
    return cols["energy"], counts / width, error / width


def gauss_line(e, h, mu, sigma, b0, b1):
    return h * np.exp(-0.5 * ((e - mu) / sigma) ** 2) + b0 + b1 * (e - mu)


def fit_area(e, y, dy, window):
    """Fit inside the window; returns area, its error, the parameters and chi2/ndof."""
    sel = (e >= window[0]) & (e <= window[1])
    x, yy, dd = e[sel], y[sel], dy[sel]
    p0 = [yy.max() - yy.min(), x[np.argmax(yy)], (window[1] - window[0]) / 6, yy.min(), 0.0]
    p, cov = curve_fit(gauss_line, x, yy, p0=p0, sigma=dd, absolute_sigma=True, maxfev=20000)
    h, sigma = p[0], abs(p[2])
    k = np.sqrt(2.0 * np.pi)
    area = h * sigma * k
    grad = np.array([sigma * k, h * k])
    area_err = np.sqrt(grad @ cov[np.ix_([0, 2], [0, 2])] @ grad)
    chi2 = np.sum(((yy - gauss_line(x, *p)) / dd) ** 2)
    return area, area_err, p, chi2 / (len(x) - len(p))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("measured", help="CSV from scripts/process_measurement.py")
    parser.add_argument("simulated", help="CSV from scripts/simulate.py")
    parser.add_argument("--window", nargs=2, type=float, default=(610.0, 715.0),
                        metavar=("MIN", "MAX"), help="fit window in keV (default 610 715)")
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--xlim", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--labels", nargs=2, default=("Measured", "ALBEDO"))
    parser.add_argument("--save", metavar="NAME", help="save figures/NAME.pdf and .png")
    args = parser.parse_args()

    e_m, y_m, dy_m = density(read_csv(args.measured), "net", "net_err")
    e_s, y_s, dy_s = density(read_csv(args.simulated), "smeared")

    a_m, da_m, p_m, r_m = fit_area(e_m, y_m, dy_m, args.window)
    a_s, da_s, p_s, r_s = fit_area(e_s, y_s, dy_s, args.window)
    scale = a_m / a_s
    scale_err = scale * np.hypot(da_m / a_m, da_s / a_s)

    print(f"fit window: {args.window[0]:g}-{args.window[1]:g} keV")
    for name, a, da, p, r in [("measured", a_m, da_m, p_m, r_m), ("simulated", a_s, da_s, p_s, r_s)]:
        print(f"  {name:9s}  area {a:12.1f} +- {da:8.1f}   centroid {p[1]:7.2f} keV   "
              f"FWHM {2.3548 * abs(p[2]):5.1f} keV   chi2/ndof {r:.2f}")
    print(f"scale = {scale:.5f} +- {scale_err:.5f}")

    plotting.use_style()
    fig, ax = plt.subplots(figsize=plotting.cm(18, 11), layout="constrained")
    ax.step(e_m, y_m, where="mid", color="black", label=args.labels[0])
    ax.step(e_s, scale * y_s, where="mid", color=plotting.COLORS["red"], label=args.labels[1])
    ax.axvspan(*args.window, color=plotting.COLORS["gray"], alpha=0.15, lw=0)
    ax.set_xlabel(r"$E\,(\mathrm{keV})$")
    ax.set_ylabel(r"Counts / keV")
    if args.log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)
    else:
        ax.set_ylim(bottom=0)
    if args.xlim:
        ax.set_xlim(*args.xlim)
    ax.legend()
    if args.save:
        for path in plotting.save(fig, args.save):
            print("saved:", path)
    plt.show()


if __name__ == "__main__":
    main()
