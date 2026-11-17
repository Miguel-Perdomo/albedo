"""Compare ALBEDO with the two Geant4 modes, event by event quantities.

For each run (.npz read with albedo.load_simulation):

1. efficiency (detected / histories) and photopeak fraction (events that
   leave the whole 661.66 keV in the crystal, |missing| < 0.01 keV, over
   detected events), with binomial errors;
2. fraction of each origin (direct, Cu, Sn, Pb) among the events in the
   backscatter region, broadened energy in [160, 240] keV.

For the full-mode run, the events in which the primary photon never
interacts in the crystal (primary_hit = 0, energy brought in only by
secondaries): their fraction, their spectrum (deposited and broadened)
their share of the 40-150 keV region, where the Pb K x rays fall, and
the position of the x-ray lines against tabulated values.

Last, the shape of the backscatter peak with and without the full
physics: shield-origin events of the 661.66 keV line, deposited energy
(not broadened), counted in windows around the 184 keV minimum.

Example
-------
    conda run -n albedo python benchmark/geant4/compare_engines.py \\
        results/Cs-137_nai2x2_747E_d105_3e8_seed1.npz \\
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo.npz \\
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed2_g4full.npz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from albedo import load_simulation, plotting

PHOTOPEAK = 661.6553  # keV, Cs-137 gamma line
BACKSCATTER = (160.0, 240.0)
LOW = (40.0, 150.0)
PB_K = (70.0, 90.0)  # Pb K x rays: 72.8, 75.0 (K alpha), 84.9-87.3 (K beta) keV
ORIGINS = ("direct", "liner_Cu", "liner_Sn", "body")
# Search window (keV) and tabulated energy of each x-ray line.
XRAY_LINES = {
    "Pb K alpha2": (72.0, 74.0, 72.80),
    "Pb K alpha1": (74.0, 76.0, 74.97),
    "Pb K beta1": (84.0, 86.0, 84.94),
    "Pb K beta2": (86.5, 88.0, 87.30),
    "Cu K alpha": (7.5, 8.5, 8.05),
}
WINDOWS = [(140, 152), (152, 160), (160, 175), (175, 200), (200, 240), (160, 240)]


def binomial(k, n):
    p = k / n
    return p, np.sqrt(p * (1.0 - p) / n)


def engine(path):
    with np.load(path) as f:
        return str(f["engine"]) if "engine" in f.files else "albedo"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("albedo", type=Path)
    parser.add_argument("g4albedo", type=Path)
    parser.add_argument("g4full", type=Path)
    parser.add_argument("--save", default="checks/cs137_g4full_secondaries",
                        help="figure name for the primary_hit = 0 spectrum, under figures/")
    args = parser.parse_args()

    paths = [args.albedo, args.g4albedo, args.g4full]
    runs = [load_simulation(p) for p in paths]
    names = [engine(p) for p in paths]

    print("1. efficiency and photopeak fraction")
    print(f"   {'run':<15s} {'histories':>10s} {'detected':>9s} {'efficiency (%)':>20s} "
          f"{'photopeak / detected':>24s}")
    for name, r in zip(names, runs):
        n_det = len(r.deposited)
        eff, eff_err = binomial(n_det, r.n_histories)
        peak = (np.abs(r.emitted - PHOTOPEAK) < 1e-3) & (np.abs(r.deposited - r.emitted) < 0.01)
        frac, frac_err = binomial(peak.sum(), n_det)
        print(f"   {name:<15s} {r.n_histories:10.3g} {n_det:9d} {100 * eff:12.5f} +- {100 * eff_err:.5f} "
              f"{frac:14.5f} +- {frac_err:.5f}")

    lo, hi = BACKSCATTER
    print(f"\n2. origin of the events with broadened energy in {lo:g}-{hi:g} keV")
    print(f"   {'run':<15s} {'events':>8s}" + "".join(f"{o:>19s}" for o in ORIGINS))
    for name, r in zip(names, runs):
        e = r.smeared(seed=r.seed)
        sel = (e >= lo) & (e <= hi)
        cells = []
        for o in ORIGINS:
            index = -1 if o == "direct" else r.setup.volume_index(o)
            f, df = binomial(np.sum(r.origin[sel] == index), sel.sum())
            cells.append(f"{f:10.4f} +- {df:.4f}")
        print(f"   {name:<15s} {sel.sum():8d}" + "".join(f"{c:>19s}" for c in cells))

    full = runs[2]
    with np.load(args.g4full) as f:
        hit = f["primary_hit"].astype(bool)
    n_det = len(full.deposited)
    print(f"\n3. {names[2]}: events without a primary interaction in the crystal")
    k, dk = binomial(np.sum(~hit), n_det)
    print(f"   primary_hit = 0: {np.sum(~hit)} of {n_det} detected events, {k:.5f} +- {dk:.5f}")

    smeared = full.smeared(seed=full.seed)
    for label, e in (("deposited", full.deposited), ("broadened", smeared)):
        in_low = (e >= LOW[0]) & (e <= LOW[1])
        in_k = (full.deposited >= PB_K[0]) & (full.deposited <= PB_K[1])
        share, dshare = binomial(np.sum(in_low & ~hit), in_low.sum())
        pb, dpb = binomial(np.sum(in_low & ~hit & in_k), in_low.sum())
        print(f"   {label:<9s} {LOW[0]:g}-{LOW[1]:g} keV: {in_low.sum()} events, "
              f"primary_hit = 0 {share:.4f} +- {dshare:.4f}, of which deposited in "
              f"{PB_K[0]:g}-{PB_K[1]:g} keV {pb:.4f} +- {dpb:.4f}")

    # Lines in the deposited spectrum of these events, 0.2 keV bins.
    counts, edges = np.histogram(full.deposited[~hit], bins=np.arange(0.0, 700.0, 0.2))
    centres = 0.5 * (edges[1:] + edges[:-1])
    top = np.argsort(counts)[::-1][:8]
    print("   strongest 0.2 keV bins of their deposited energy:")
    for i in sorted(top):
        print(f"     {centres[i]:7.1f} keV  {counts[i]:6d}")
    values, n = np.unique(full.origin[~hit], return_counts=True)
    print("   by origin: " + ", ".join(f"{full.origin_name(v)} {c}" for v, c in zip(values, n)))

    # Geant4 builds the transitions from EADL binding energies, a few
    # hundred eV off the tabulated lines.
    print("   x-ray lines, strongest 0.02 keV bin:")
    for line, (lo, hi, ref) in XRAY_LINES.items():
        c, e = np.histogram(full.deposited[~hit], bins=np.arange(lo, hi, 0.02))
        i = np.argmax(c)
        print(f"     {line:<12s} {0.5 * (e[i] + e[i + 1]):6.2f} keV ({c[i]} counts), tabulated {ref:.2f}")

    print(f"\n4. backscatter peak: shield-origin events of the {PHOTOPEAK:g} keV line, deposited energy")
    alb = runs[1]
    in_alb = (alb.origin >= 0) & (np.abs(alb.emitted - PHOTOPEAK) < 1e-3)
    in_full = (full.origin >= 0) & hit & (np.abs(full.emitted - PHOTOPEAK) < 1e-3)
    print(f"   {'window (keV)':<14s} {names[1]:>14s} {names[2]:>14s} {'ratio':>16s}")
    for lo, hi in WINDOWS:
        na = np.sum(in_alb & (alb.deposited >= lo) & (alb.deposited < hi))
        nf = np.sum(in_full & (full.deposited >= lo) & (full.deposited < hi))
        r = nf / na
        print(f"   {lo:>5g} - {hi:<6g} {na:14d} {nf:14d} {r:9.3f} +- {r * np.sqrt(1 / na + 1 / nf):.3f}")

    plotting.use_style(font_size=12)
    fig, ax = plt.subplots(figsize=plotting.cm(18, 9), layout="constrained")
    bins = np.arange(0.0, 300.0, 1.0)
    for values, color, label in (
        (full.deposited[~hit], "black", "deposited"),
        (smeared[~hit], plotting.COLORS["red"], "broadened"),
    ):
        c, _ = np.histogram(values, bins=bins)
        ax.step(0.5 * (bins[1:] + bins[:-1]), c / full.n_histories, where="mid", color=color, label=label)
    ax.axvspan(*PB_K, color=plotting.COLORS["gray"], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"$E\,(\mathrm{keV})$")
    ax.set_ylabel(r"Counts / keV / history")
    ax.legend(title=r"Geant4 full, primary not interacting in the crystal", fontsize="small",
              title_fontsize="small")
    out = Path(args.save)
    for path in plotting.save(fig, out.name, plotting.figures_dir() / out.parent):
        print("   saved:", path)


if __name__ == "__main__":
    main()
