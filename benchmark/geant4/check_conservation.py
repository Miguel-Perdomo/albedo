"""Energy conservation in the crystal for an albedo-mode Geant4 run.

In albedo mode electrons are not transported and there is no
fluorescence, so a photon whose whole history stays in the crystal and
ends in photoelectric absorption must leave all its energy there:
missing = emitted - deposited = 0. The column "missing" is computed in
C++ in double, so this holds to round-off, not to the 6 digits of the CSV.

Checks:
1. Events whose last primary interaction is phot in the crystal and with
   no primary interaction outside it: |missing| < 1e-3 keV for all.
   (With interactions outside, missing > 0 is legitimate: energy left in
   the shield; these are counted separately.)
2. No pile-up of missing at an atomic binding energy (K of I and Na, L
   of I): that would be binding energy that is never deposited.

Example
-------
    conda run -n albedo python benchmark/geant4/check_conservation.py \\
        results/geant4/conservation_albedo_1e5_seed1
"""

import argparse
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 1e-3  # keV

# Binding energies (keV) of the shells photoabsorption can leave empty in NaI.
BINDING = {"I K": 33.1694, "I L1": 5.1881, "I L2": 4.8521, "I L3": 4.5571, "Na K": 1.0721}
WINDOW = 0.2  # keV, half width around each binding energy
SIDE = 1.0    # keV, outer limit of the sidebands


def read_events(directory):
    files = sorted(Path(directory).glob("*_nt_events*.csv"))
    names = [line.split()[-1] for line in files[0].read_text().splitlines()
             if line.startswith("#column")]
    parts = [np.loadtxt(f, delimiter=",", comments="#", ndmin=2) for f in files]
    data = np.vstack([p for p in parts if p.size])
    return {n: data[:, i] for i, n in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="output directory of a --physics albedo run")
    args = parser.parse_args()

    ev = read_events(args.run)
    missing = ev["missing"]
    last_phot = ev["last_phot"] == 1
    inside_only = ev["outside"] == 0
    n = len(missing)
    print(f"{args.run}: {n} detected events\n")

    strict = last_phot & inside_only
    worst = np.max(np.abs(missing[strict])) if strict.any() else 0.0
    bad = int(np.sum(np.abs(missing[strict]) >= TOLERANCE))
    print(f"1. last interaction phot in the crystal, none outside: {strict.sum()} events")
    print(f"   max |missing| = {worst:.3e} keV, events with |missing| >= {TOLERANCE:g} keV: {bad}")
    lost = last_phot & ~inside_only
    if lost.any():
        print(f"   (with interactions outside: {lost.sum()} events, "
              f"missing from {missing[lost].min():.2f} to {missing[lost].max():.2f} keV)")

    print(f"\n2. events with missing within +-{WINDOW:g} keV of a binding energy,")
    print(f"   against the sidebands {WINDOW:g}-{SIDE:g} keV away on each side")
    print(f"   {'shell':<6s} {'B (keV)':>8s} {'events':>7s} {'expected':>9s}")
    piles = []
    for shell, b in BINDING.items():
        d = np.abs(missing - b)
        k = int(np.sum(d < WINDOW))
        expected = np.sum((d >= WINDOW) & (d < SIDE)) * WINDOW / (SIDE - WINDOW)
        piles.append(k > expected + 5.0 * np.sqrt(expected + 1.0))
        print(f"   {shell:<6s} {b:8.4f} {k:7d} {expected:9.2f}{'  PILE-UP' if piles[-1] else ''}")
    partial = missing > TOLERANCE
    print(f"   events with 0 < missing < 40 keV: {np.sum(partial & (missing < 40.0))}; "
          f"smallest missing above {TOLERANCE:g} keV: {missing[partial].min():.3f} keV")

    ok = bad == 0 and not any(piles)
    print("\nOK" if ok else "\nCHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
