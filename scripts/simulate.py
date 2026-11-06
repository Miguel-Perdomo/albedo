"""Simulate a source in a setup and save the spectrum as CSV.

The CSV goes to results/<name>.csv. Columns: e_low, e_high, energy (keV),
deposited counts, counts after the detector resolution, and the broadened
counts of each origin (direct, liner_Cu, liner_Sn, body).

Examples
--------
    python scripts/simulate.py Cs-137 -n 3e7
    python scripts/simulate.py Cs-137 -n 1e8 --setup nai2x2_747E --name cs137_nai_d10cm
    python scripts/simulate.py --list
"""

import argparse
import time

from albedo import simulate
from albedo.experiment import ROOT
from albedo.sources import SOURCES_DIR


def short(n):
    """3e7 -> '3e7', 25000000 -> '2.5e7'."""
    mantissa, exponent = f"{n:.2e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", help="nuclide, e.g. Cs-137")
    parser.add_argument("-n", type=float, default=1e7, help="photons to simulate (default 1e7)")
    parser.add_argument("--setup", default="nai2x2_747E", help="file in configs/setups")
    parser.add_argument("--name", help="output file name without .csv (default: automatic)")
    parser.add_argument("--bin", type=float, default=2.0, help="bin width in keV (default 2)")
    parser.add_argument("--emax", type=float, help="upper energy of the histogram in keV (default: highest line + 5 sigma)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="list the available sources")
    args = parser.parse_args()

    available = sorted(p.name.removesuffix(".lara.txt") for p in SOURCES_DIR.glob("*.lara.txt"))
    if args.list or args.source is None:
        print("available sources:", ", ".join(available))
        return

    n = int(args.n)
    name = args.name or f"{args.source}_{args.setup}_{short(n)}photons_seed{args.seed}"
    start = time.perf_counter()
    result = simulate(args.setup, args.source, n, seed=args.seed)
    elapsed = time.perf_counter() - start

    path = result.to_csv(ROOT / "results" / f"{name}.csv", bin_width=args.bin, e_max=args.emax, seed=args.seed)
    print(f"{n:.3e} photons in {elapsed:.1f} s, {len(result.deposited)} detected "
          f"(efficiency {result.efficiency:.3e})")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
