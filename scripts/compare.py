"""Compare a processed measurement with an ALBEDO simulation.

The simulation is broadened with the detector resolution, binned on the
measured channels and scaled absolutely (source activity from the
measurement file), to equal photopeak areas (--peak) or to the net counts
in the normalization window (--window).

Examples
--------
    python scripts/compare.py cs137_2025-08-23
    python scripts/compare.py cs137_2025-08-23 -n 1e8 --log --components --save
    python scripts/compare.py cs137_2025-08-23 --peak
    python scripts/compare.py cs137_2025-08-23 --window
    python scripts/compare.py cs137_nai2x2_747E_d105mm_2026-11-06 --log \\
        --events results/Cs-137_nai2x2_747E_d105_3e8_seed1.npz --save checks/cs137_absolute
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from albedo import load_simulation, plotting, simulate
from albedo.experiment import PROCESSED_DIR, compare, process_measurement
from albedo.figures import plot_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("measurement", help="name of a file in configs/measurements")
    parser.add_argument("-n", type=float, default=3e7, help="histories (default: 3e7)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--setup", help="override the setup of the measurement")
    parser.add_argument("--events", metavar="NPZ", help="use saved events instead of simulating")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--peak", action="store_true",
                       help="scale to equal photopeak areas (Gaussian fits)")
    group.add_argument("--window", action="store_true",
                       help="scale to the net counts in the normalization window")
    parser.add_argument("--components", action="store_true", help="draw the origin components")
    parser.add_argument("--log", action="store_true", help="logarithmic vertical axis")
    parser.add_argument("--save", nargs="?", const="", metavar="NAME",
                        help="save figures/NAME.pdf and .png (default name: compare_<measurement>)")
    parser.add_argument("--csv", action="store_true", help="save the comparison to results/")
    args = parser.parse_args()

    m = process_measurement(args.measurement)
    if args.events:
        result = load_simulation(args.events)
        sim_label = Path(args.events).name
    else:
        result = simulate(args.setup or m.setup, m.source, int(args.n), seed=args.seed)
        sim_label = f"ALBEDO, {result.n_histories:.1e} histories"
    mode = "peak" if args.peak else "window" if args.window else "absolute"
    c = compare(m, result, mode)

    print(f"{c.normalization} normalization, scale = {c.scale:.4g} +- {c.scale_err:.2g}")
    e = m.energy
    for lo, hi in [(40, 150), (150, 300), (300, 470), (470, 560), (600, 720)]:
        sel = (e >= lo) & (e < hi)
        print(f"  {lo:5.0f}-{hi:5.0f} keV   measured/simulated = "
              f"{m.net[sel].sum() / c.simulated[sel].sum():.3f}")

    plotting.use_style(font_size=14)
    labels = [plotting.tex_escape(text) for text in (f"{m.name}.csv", sim_label)]
    fig, _ = plot_comparison(c, components=args.components, log=args.log, labels=labels)
    if args.save is not None:
        name = Path(args.save or f"compare_{m.name}")
        for path in plotting.save(fig, name.name, plotting.figures_dir() / name.parent):
            print("saved:", path)
    if args.csv:
        c.to_csv(PROCESSED_DIR.parent.parent / "results" / f"compare_{m.name}.csv")
    plt.show()


if __name__ == "__main__":
    main()
