"""Linear attenuation coefficients of Geant4 (albedo mode) against ALBEDO.

Geant4 values come from G4EmCalculator in the app: the models used in
albedo mode (G4LivermorePhotoElectricModel, G4KleinNishinaCompton),
computed directly (ComputeCrossSectionPerVolume) and from the tables used
in transport (GetCrossSectionPerVolume). ALBEDO values are the XCOM
photoelectric and incoherent coefficients of materials.py, interpolated
as in the C++ engine. Printed: mu_G4 / mu_ALBEDO for every material and
energy, for phot and compt.

Example
-------
    conda run -n albedo python benchmark/geant4/compare_cross_sections.py
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

import albedo

HERE = Path(__file__).resolve().parent
ENERGIES = (30, 50, 100, 200, 400, 662)


def geant4_mu(binary, setup_file, energies):
    """{(material, E): (phot_table, compt_table, phot_model, compt_model)} in 1/cm."""
    cmd = ["conda", "run", "-n", "g4", str(binary), "--setup", str(setup_file),
           "--physics", "albedo", "--threads", "1",
           "--cross-sections", ",".join(f"{e:g}" for e in energies)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    mu = {}
    for line in out.splitlines():
        fields = line.split()
        if len(fields) == 7 and fields[0] == "XS":
            mu[fields[1], float(fields[2])] = tuple(float(x) for x in fields[3:])
    return mu


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setup", default="nai2x2_747E")
    parser.add_argument("--binary", type=Path, default=HERE / "build" / "albedo_g4")
    parser.add_argument("--energies", type=float, nargs="+", default=ENERGIES)
    args = parser.parse_args()

    setup = albedo.load_setup(args.setup)
    materials = albedo.load_materials()
    names = setup.material_names
    g4 = geant4_mu(args.binary, HERE / f"setup_{args.setup}.txt", args.energies)

    for k, (process, label) in enumerate([("phot", "photoelectric (Livermore / XCOM)"),
                                          ("compt", "Compton (Klein-Nishina / XCOM incoherent)")]):
        print(f"\n{label}: mu_G4 / mu_ALBEDO, G4 model values")
        print(f"{'E (keV)':>8s}" + "".join(f"{n:>9s}" for n in names))
        for e in args.energies:
            cells = []
            for n in names:
                ref = (materials[n].mu_photoelectric(e) if process == "phot"
                       else materials[n].mu_incoherent(e))
                cells.append(g4[n, e][2 + k] / ref)
            print(f"{e:8g}" + "".join(f"{c:9.4f}" for c in cells))

    # How far the transport tables are from the models they are built from.
    table_vs_model = [abs(v[i] / v[i + 2] - 1.0) for v in g4.values() for i in (0, 1)]
    print(f"\nG4 table / model: max |ratio - 1| = {max(table_vs_model):.2e}")

    print(f"\nmu (1/cm) at {args.energies[-1]:g} keV, G4 model and ALBEDO:")
    e = args.energies[-1]
    for n in names:
        print(f"  {n:4s} phot {g4[n, e][2]:.5g} {materials[n].mu_photoelectric(e):.5g}"
              f"   compt {g4[n, e][3]:.5g} {materials[n].mu_incoherent(e):.5g}")


if __name__ == "__main__":
    main()
