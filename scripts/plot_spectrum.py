"""Plot one or more spectra saved by scripts/simulate.py.

Examples
--------
    python scripts/plot_spectrum.py results/cs137_nai_d10cm.csv
    python scripts/plot_spectrum.py results/cs137_nai_d10cm.csv --log --xlim 0 800
    python scripts/plot_spectrum.py results/a.csv results/b.csv --labels "10 cm" "5 cm"
    python scripts/plot_spectrum.py results/a.csv --components --save cs137_components
    python scripts/plot_spectrum.py results/a.csv --column deposited    # no resolution
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from albedo import plotting
from albedo.figures import COMPONENT_COLORS, COMPONENT_LABELS


def read_csv(path):
    """Columns of a spectrum CSV as a dict, using the last header line as names."""
    with open(path) as f:
        header = [line[2:].strip() for line in f if line.startswith("#")]
    names = header[-1].split(",")
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    return {name: data[:, i] for i, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="CSV files from scripts/simulate.py")
    parser.add_argument("--column", default="smeared",
                        help="'smeared' (with resolution, default) or 'deposited'")
    parser.add_argument("--labels", nargs="+", help="legend labels, one per file")
    parser.add_argument("--components", action="store_true",
                        help="also draw direct/Cu/Sn/Pb (first file only)")
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--xlim", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--ylim", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--title")
    parser.add_argument("--size", nargs=2, type=float, default=(18, 10), metavar=("W", "H"),
                        help="figure size in cm (default 18 10)")
    parser.add_argument("--save", metavar="NAME", help="save figures/NAME.pdf and .png")
    args = parser.parse_args()

    labels = args.labels or [Path(f).stem for f in args.files]
    if len(labels) != len(args.files):
        parser.error("give one label per file")

    plotting.use_style()

    def text(s):
        """Escape underscores, which LaTeX would read as subscripts."""
        return s.replace("_", r"\_") if plt.rcParams["text.usetex"] else s

    fig, ax = plt.subplots(figsize=plotting.cm(*args.size), layout="constrained")

    for i, (path, label) in enumerate(zip(args.files, labels)):
        cols = read_csv(path)
        color = plotting.COLORS["red"] if i == 0 else None
        ax.step(cols["energy"], cols[args.column], where="mid", label=text(label), color=color)
        if args.components and i == 0:
            for key, values in cols.items():
                if key.startswith("smeared_"):
                    origin = key.removeprefix("smeared_")
                    ax.step(cols["energy"], values, where="mid", lw=0.9,
                            color=COMPONENT_COLORS.get(origin),
                            label=COMPONENT_LABELS.get(origin, origin))

    width = cols["e_high"][0] - cols["e_low"][0]
    ax.set_xlabel(r"$E\,(\mathrm{keV})$")
    ax.set_ylabel(f"Counts / {width:g} keV")
    if args.log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)
    else:
        ax.set_ylim(bottom=0)
    if args.xlim:
        ax.set_xlim(*args.xlim)
    if args.ylim:
        ax.set_ylim(*args.ylim)
    if args.title:
        ax.set_title(text(args.title))
    if len(args.files) > 1 or args.components:
        ax.legend(fontsize="small")

    if args.save:
        for p in plotting.save(fig, args.save):
            print("saved:", p)
    plt.show()


if __name__ == "__main__":
    main()
