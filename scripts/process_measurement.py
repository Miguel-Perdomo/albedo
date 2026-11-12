"""Calibrate a measured spectrum, subtract its background and save it in keV.

Writes experimental/processed/<measurement>.csv, prints the calibration
with its residuals and shows the fit of every calibration peak.

Example
-------
    python scripts/process_measurement.py cs137_nai2x2_747E_d105mm_2026-11-06
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from albedo import plotting
from albedo.experiment import PROCESSED_DIR, _peak_model, process_measurement


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("measurement", help="name of a file in configs/measurements")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    m = process_measurement(args.measurement)
    out = m.to_csv(PROCESSED_DIR / f"{m.name}.csv")
    cal = m.calibration

    print(f"calibration: E = {cal.a0:.3f} + {cal.a1:.5f} * channel  (keV)")
    print(f"{'E (keV)':>10} {'centroid (ch)':>16} {'FWHM (keV)':>11} "
          f"{'residual (keV)':>15} {'chi2/ndof':>10}  spectrum")
    for p, r in zip(m.peaks, cal.residuals(m.peaks)):
        fwhm = 2.3548 * p.sigma * cal.a1
        print(f"{p.energy:10.3f} {p.centroid:9.2f} +- {p.centroid_err:4.2f} {fwhm:11.1f} "
              f"{r:15.2f} {p.chi2:6.1f}/{p.ndof:<3d}  {p.spectrum}")
    print(f"live time {m.live_time:.0f} s, net counts {m.net.sum():.0f}, "
          f"background {m.background.sum():.0f}")
    print(f"written: {out}")

    if args.no_plot:
        return
    plotting.use_style(font_size=12)
    fig, axes = plotting.figure(7.0 * len(m.peaks), 7, ncols=len(m.peaks))
    for ax, p in zip(np.atleast_1d(axes), m.peaks):
        x = np.linspace(p.x[0], p.x[-1], 400)
        ax.errorbar(p.x, p.y, yerr=p.y_err, fmt="o", ms=2, color="black", elinewidth=0.5)
        ax.plot(x, _peak_model(x, *p.params), color=plotting.COLORS["red"])
        ax.set_title(f"{p.energy:g} keV")
        ax.set_xlabel("Channel")
        ax.set_ylabel("Net counts")
    plt.show()


if __name__ == "__main__":
    main()
