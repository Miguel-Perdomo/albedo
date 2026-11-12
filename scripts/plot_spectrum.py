"""Plot spectra saved by scripts/simulate.py or scripts/process_measurement.py.

Simulated files have the columns 'smeared' and 'deposited'; measured files
'counts', 'background' and 'net'. Several columns can be drawn at once.

Examples
--------
    python scripts/plot_spectrum.py results/cs137_nai_d10cm.csv
    python scripts/plot_spectrum.py results/cs137_nai_d10cm.csv --log --xlim 0 800
    python scripts/plot_spectrum.py results/a.csv results/b.csv --labels "10 cm" "5 cm"
    python scripts/plot_spectrum.py results/a.csv --components --save cs137_components
    python scripts/plot_spectrum.py results/a.csv --column deposited    # no resolution
    python scripts/plot_spectrum.py experimental/processed/cs137_nai.csv \
        --column counts background net --log
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from albedo import plotting
from albedo.figures import COMPONENT_COLORS, COMPONENT_LABELS

COLUMN_LABELS = {
    "smeared": "Simulation",
    "deposited": "Simulation (no resolution)",
    "counts": "Spectrum",
    "background": "Background",
    "net": "Spectrum $-$ background",
}
COLUMN_COLORS = {
    "counts": plotting.COLORS["red"],
    "background": plotting.COLORS["gray"],
    "net": plotting.COLORS["blue"],
}


def read_csv(path):
    """Columns of a spectrum CSV as a dict, using the last header line as names."""
    with open(path) as f:
        header = [line[2:].strip() for line in f if line.startswith("#")]
    names = header[-1].split(",")
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    return {name: data[:, i] for i, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="CSV files of simulated or measured spectra")
    parser.add_argument("--column", nargs="+",
                        help="columns to draw (default: 'smeared' for simulations, "
                             "'net' for measurements)")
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

    n_curves = 0
    measured = False
    for i, (path, label) in enumerate(zip(args.files, labels)):
        cols = read_csv(path)
        is_measured = "counts" in cols
        measured |= is_measured
        columns = args.column or (["net"] if is_measured else ["smeared"])
        for column in columns:
            if column not in cols:
                parser.error(f"{path} has no column '{column}'; it has {', '.join(cols)}")
            if len(args.files) == 1:
                curve_label = COLUMN_LABELS.get(column, column) if len(columns) > 1 else label
            else:
                curve_label = label if len(columns) == 1 else f"{label}: {column}"
            color = COLUMN_COLORS.get(column) if len(columns) > 1 else None
            if color is None and n_curves == 0:
                color = plotting.COLORS["red"]
            ax.step(cols["energy"], cols[column], where="mid", label=text(curve_label),
                    color=color)
            n_curves += 1
        if args.components and i == 0:
            for key, values in cols.items():
                if key.startswith("smeared_"):
                    origin = key.removeprefix("smeared_")
                    ax.step(cols["energy"], values, where="mid", lw=0.9,
                            color=COMPONENT_COLORS.get(origin),
                            label=COMPONENT_LABELS.get(origin, origin))
                    n_curves += 1

    ax.set_xlabel(r"$E\,(\mathrm{keV})$")
    if measured:
        ax.set_ylabel("Counts / channel")
    else:
        width = cols["e_high"][0] - cols["e_low"][0]
        ax.set_ylabel(f"Counts / {width:g} keV")
    if args.log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)
    elif measured:
        ax.axhline(0.0, color="black", lw=0.5)   # net counts can be negative
    else:
        ax.set_ylim(bottom=0)
    if args.xlim:
        ax.set_xlim(*args.xlim)
    if args.ylim:
        ax.set_ylim(*args.ylim)
    if args.title:
        ax.set_title(text(args.title))
    if n_curves > 1:
        ax.legend(fontsize="small")

    if args.save:
        for p in plotting.save(fig, args.save):
            print("saved:", p)
    plt.show()


if __name__ == "__main__":
    main()
