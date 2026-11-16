"""Check the primary generator of the Geant4 app against the setup file.

Reads a run made with --physics geometry (photons fly straight, every
primary is written) and compares:

* the fraction of photons in each emission line with I_k / sum(I);
* <cos theta> with 0 and <cos^2 theta> with 1/3 (isotropy);
* the fraction of photons that enter the crystal with the solid angle of
  its front face seen from the source on the axis,
  (1 - d / sqrt(d^2 + R^2)) / 2, d = source to face distance, R = radius.
  Every ray that reaches the crystal crosses the front face first, so the
  crystal is entered exactly when cos theta < -d / sqrt(d^2 + R^2); this
  is also checked event by event.

Each comparison is given in standard deviations of the expected value.

Example
-------
    benchmark/geant4/build/albedo_g4 --setup benchmark/geant4/setup_nai2x2_747E.txt \\
        --physics geometry --histories 1e6 --seed 1 --threads 24 \\
        --output results/geant4/generator_check_1e6_seed1
    conda run -n albedo python benchmark/geant4/check_generator.py \\
        results/geant4/generator_check_1e6_seed1
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def read_setup(path):
    """Lines, source position and detector cylinder from a setup file."""
    lines, volumes, detector, source = [], {}, None, None
    for row in Path(path).read_text().splitlines():
        fields = row.split("#")[0].split()
        if not fields:
            continue
        key, values = fields[0], fields[1:]
        if key == "line":
            lines.append((float(values[0]), float(values[1])))
        elif key == "volume":
            volumes[int(values[0])] = [float(x) for x in values[3:6]]  # radius, z_min, z_max
        elif key == "detector":
            detector = int(values[0])
        elif key == "source":
            source = np.array([float(x) for x in values])
    return np.array(lines), source, volumes[detector]


def read_ntuple(directory, name):
    """All rows of a Geant4 CSV ntuple, every thread joined."""
    files = sorted(Path(directory).glob(f"*_nt_{name}*.csv"))
    parts = [np.loadtxt(f, delimiter=",", comments="#", ndmin=2) for f in files]
    parts = [p for p in parts if p.size]
    if not parts:
        raise SystemExit(f"no rows in {directory}/*_nt_{name}*.csv")
    return np.vstack(parts), len(files)


def row(label, observed, expected, sigma):
    pull = (observed - expected) / sigma
    flag = "ok" if abs(pull) < 3.0 else "OUT"
    print(f"{label:<28s} {observed:12.6f} {expected:12.6f} {sigma:10.2e} {pull:+7.2f}  {flag}")
    return abs(pull) < 3.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="output directory of a --physics geometry run")
    args = parser.parse_args()

    lines, source, (radius, _, z_face) = read_setup(args.run / "setup.txt")
    data, n_files = read_ntuple(args.run, "primaries")
    emitted, cos_t, entered = data[:, 0], data[:, 1], data[:, 2].astype(bool)
    n = len(emitted)
    print(f"{args.run}: {n} primaries from {n_files} files\n")
    print(f"{'quantity':<28s} {'observed':>12s} {'expected':>12s} {'sigma':>10s} {'pull':>7s}")

    ok = True
    nearest = np.argmin(np.abs(emitted[:, None] - lines[None, :, 0]), axis=1)
    if np.max(np.abs(emitted - lines[nearest, 0])) > 1e-3:
        print("photon energies that are not emission lines")
        ok = False
    p = lines[:, 1] / lines[:, 1].sum()
    for k, (energy, _) in enumerate(lines):
        f = np.mean(nearest == k)
        ok &= row(f"line {energy:.4f} keV", f, p[k], np.sqrt(p[k] * (1 - p[k]) / n))

    # cos theta uniform in [-1, 1]: Var(cos) = 1/3, Var(cos^2) = 1/5 - 1/9 = 4/45.
    ok &= row("<cos theta>", cos_t.mean(), 0.0, np.sqrt(1.0 / 3.0 / n))
    ok &= row("<cos^2 theta>", np.mean(cos_t**2), 1.0 / 3.0, np.sqrt(4.0 / 45.0 / n))

    d = source[2] - z_face
    cos_edge = d / np.hypot(d, radius)
    omega = 0.5 * (1.0 - cos_edge)
    ok &= row(f"entered (d={d:g}, R={radius:g})", entered.mean(), omega, np.sqrt(omega * (1 - omega) / n))

    # Event by event; the CSV keeps 6 digits, so rays within 1e-5 of the
    # edge are not counted.
    inside = cos_t < -cos_edge
    clear = np.abs(cos_t + cos_edge) > 1e-5
    mismatch = int(np.sum((inside != entered) & clear))
    print(f"\nentered vs cos theta < {-cos_edge:.6f}: {mismatch} mismatches "
          f"({np.sum(~clear)} rays within 1e-5 of the edge not counted)")
    ok &= mismatch == 0

    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
