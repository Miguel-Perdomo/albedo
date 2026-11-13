"""Compare Geant4 geantino paths with ALBEDO's Geometry.trace.

Runs the Geant4 app on macros/geometry_check.mac (hand-picked directions)
and on a generated macro with random isotropic directions, reads the
printed steps, and traces the same rays with ALBEDO from the source.
Consecutive steps in the same volume are merged and the final step in
the Geant4 world (outside every ALBEDO cylinder) is dropped. A ray passes
if both codes cross the same volumes in the same order and every length
agrees within the tolerance.

Example
-------
    conda run -n albedo python benchmark/geant4/check_geometry.py
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import albedo

HERE = Path(__file__).resolve().parent
WORLD = -1
TOLERANCE = 1e-6  # cm


def random_macro(path: Path, n: int, seed: int) -> Path:
    """Macro with n isotropic geantino directions (same header as geometry_check.mac)."""
    rng = np.random.default_rng(seed)
    cos_t = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    sin_t = np.sqrt(1.0 - cos_t**2)
    rows = ["/control/verbose 0", "/run/verbose 0", "/run/initialize",
            "/gun/particle geantino", "/gun/energy 1 MeV"]
    for d in zip(sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t):
        rows += ["/gun/direction {!r} {!r} {!r}".format(*map(float, d)), "/run/beamOn 1"]
    path.write_text("\n".join(rows) + "\n")
    return path


def run_geant4(binary: Path, setup_file: Path, macro: Path) -> str:
    cmd = ["conda", "run", "-n", "g4", str(binary), "--physics", "geometry",
           "--setup", str(setup_file), "--macro", str(macro)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out.stdout


def parse_rays(log: str):
    """[(direction, [(volume, length), ...]), ...] from RAY/SEG lines."""
    rays = []
    for line in log.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "RAY":
            rays.append((np.array([float(x) for x in fields[1:4]]), []))
        elif fields[0] == "SEG":
            rays[-1][1].append((int(fields[1]), float(fields[2])))
    return rays


def merge(segments):
    out = []
    for volume, length in segments:
        if out and out[-1][0] == volume:
            out[-1] = (volume, out[-1][1] + length)
        else:
            out.append((volume, length))
    return out


def compare(geometry, source, direction, g4_segments):
    """(same volumes, max |length difference|, ALBEDO path, Geant4 path)."""
    g4 = merge(g4_segments)
    if g4 and g4[-1][0] == WORLD:
        g4 = g4[:-1]
    if any(v == WORLD for v, _ in g4):
        raise RuntimeError("geantino re-entered the world before leaving the shield")
    ref = [(int(v), float(s)) for v, s in geometry.trace(source, direction)]
    same = [v for v, _ in ref] == [v for v, _ in g4]
    diff = max(abs(a[1] - b[1]) for a, b in zip(ref, g4)) if same else np.inf
    return same, diff, ref, g4


def path_text(setup, segments):
    return " > ".join(setup.volumes[v].name for v, _ in segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setup", default="nai2x2_747E")
    parser.add_argument("--binary", type=Path, default=HERE / "build" / "albedo_g4")
    parser.add_argument("--random", type=int, default=200, help="random directions (default 200)")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = parser.parse_args()

    setup = albedo.load_setup(args.setup)
    geometry, _ = setup.build(albedo.load_materials())
    setup_file = HERE / f"setup_{args.setup}.txt"

    fixed = run_geant4(args.binary, setup_file, HERE / "macros" / "geometry_check.mac")
    overlaps = re.findall(r"Checking overlaps for volume (\S+) .*?\.\.\. (\S+)", fixed)
    macro = random_macro(args.binary.parent / "geometry_random.mac", args.random, args.seed)
    rays_fixed = parse_rays(fixed)
    rays_random = parse_rays(run_geant4(args.binary, setup_file, macro))

    print("overlap test:", ", ".join(f"{v} {r}" for v, r in overlaps))
    print(f"source {setup.source}, tolerance {args.tolerance:g} cm\n")

    failed = 0
    print(f"{'direction':>26s}  {'volumes (ALBEDO = Geant4)':<52s} {'max |dL| (cm)':>13s}")
    for d, segs in rays_fixed:
        same, diff, ref, g4 = compare(geometry, setup.source, d, segs)
        ok = same and diff < args.tolerance
        failed += not ok
        direction = "({:+.3f} {:+.3f} {:+.3f})".format(*d)
        path = path_text(setup, ref) if same else f"ALBEDO {path_text(setup, ref)} | G4 {path_text(setup, g4)}"
        print(f"{direction:>26s}  {path:<52s} {diff:13.2e}  {'PASS' if ok else 'FAIL'}")
        for (v, a), (_, b) in zip(ref, g4) if same else []:
            print(f"{'':28s}{setup.volumes[v].name:<12s} {a:12.8f} {b:12.8f}")

    diffs, bad = [], 0
    for d, segs in rays_random:
        same, diff, _, _ = compare(geometry, setup.source, d, segs)
        diffs.append(diff)
        bad += not (same and diff < args.tolerance)
    failed += bad
    print(f"\nrandom directions: {len(rays_random)}, failed {bad}, "
          f"max |dL| = {max(diffs):.2e} cm, median {np.median(diffs):.2e} cm")
    print("ALL PASS" if failed == 0 else f"{failed} rays FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
