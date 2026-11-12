"""Show raw spectra in channels, to choose the calibration windows.

Prints live time, real time, dead time and the processor settings of each
file, and draws the counts in each channel (with --rate, divided by the
live time, to compare spectra taken for different times).

Example
-------
    python scripts/show_raw.py experimental/raw/2026-11-06_nai2x2_747E/*.mca --log
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from albedo import plotting
from albedo.experiment import read_spectrum


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help=".mca or .txt spectra")
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--rate", action="store_true",
                        help="divide by the live time (counts per second per channel)")
    parser.add_argument("--xlim", nargs=2, type=float, metavar=("MIN", "MAX"))
    args = parser.parse_args()

    plotting.use_style(usetex=False)
    fig, ax = plt.subplots(figsize=plotting.cm(24, 12), layout="constrained")
    for path in args.files:
        s = read_spectrum(path)
        start = s.start.isoformat(sep=" ") if s.start else "?"
        print(f"{Path(path).name}\n  start {start}, live {s.live_time:.1f} s, "
              f"real {s.real_time:.1f} s, dead time {100 * s.dead_time_fraction:.2f} %, "
              f"{s.counts.sum():.0f} counts")
        if s.settings:
            keys = ("GAIN", "HVSE", "TPEA", "TFLA", "MCAC")
            print("  " + ", ".join(f"{k}={s.settings[k]}" for k in keys if k in s.settings))
        y = s.counts / s.live_time if args.rate else s.counts
        ax.step(s.channels, y, where="mid", label=s.name.split("_")[0])

    ax.set_xlabel("Channel")
    ax.set_ylabel("Count rate (s$^{-1}$ per channel)" if args.rate else "Counts per channel")
    if args.log:
        ax.set_yscale("log")
    if args.xlim:
        ax.set_xlim(*args.xlim)
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
