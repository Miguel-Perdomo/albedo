"""Detector housing of the Canberra 802-2x2 in the Geant4 benchmark.

Hypothesis under test: the continuum excess of the data comes from the
material around the crystal, which the reference setup does not have.
Two setup files are written next to the reference one, which is left as
it is (setup_nai2x2_747E.txt):

    A  reflector (oxide, MgO) and Al window on the front and side faces
       of the crystal, none on the back (coupled to the PMT). The
       measured source distance, 10.5 cm, is to the outer face of the Al,
       so the source stays and the crystal moves down by both thicknesses.
    B  A plus the photomultiplier: a coaxial Pyrex cylinder against the
       back of the crystal, with the mass the datasheet leaves for it.

Datasheet values (802-2x2): reflector 1.6 mm, 88 mg/cm2; Al 0.5 mm,
147 mg/cm2; PMT 5.87 cm in diameter, 13.01 cm long; whole detector
0.77 kg. Densities follow from areal density / thickness.

The new volumes go before the cavity in the priority list, so each has
its own index and is an origin of its own.

Example
-------
    conda run -n albedo python benchmark/geant4/housing.py
"""

import argparse
from pathlib import Path

import numpy as np

from export_setup import export_text

HERE = Path(__file__).resolve().parent

REFLECTOR = 0.16           # cm
REFLECTOR_DENSITY = round(0.088 / REFLECTOR, 10)   # 0.55 g/cm3
WINDOW = 0.05              # cm
WINDOW_DENSITY = round(0.147 / WINDOW, 10)         # 2.94 g/cm3
PMT_DIAMETER = 5.87        # cm
PMT_LENGTH = 13.01         # cm
DETECTOR_MASS = 770.0      # g, whole detector


def parse(text):
    """Volume records and the other lines of a setup file."""
    volumes, rest = [], []
    for line in text.splitlines():
        f = line.split()
        if f and f[0] == "volume":
            volumes.append([f[2], f[3], float(f[4]), float(f[5]), float(f[6])])
        else:
            rest.append(line)
    return volumes, rest


def cylinder(r, z0, z1):
    return np.pi * r**2 * (z1 - z0)


def housing_setups():
    """{variant: (setup text, masses in g)} for A and B."""
    ref = export_text("nai2x2_747E", "Cs-137")
    volumes, rest = parse(ref)
    name, material, r, z_back, z_face = volumes[0]
    assert name == "detector"
    densities = {line.split()[1]: float(line.split()[2]) for line in rest if line.startswith("material ")}

    # The outer face of the Al stays where the crystal face was.
    al_top = z_face
    ref_top = al_top - WINDOW
    face = ref_top - REFLECTOR
    back = face - (z_face - z_back)
    r_ref, r_al = r + REFLECTOR, r + REFLECTOR + WINDOW
    housing = [["detector", material, r, back, face],
               ["reflector", "MgO", r_ref, back, ref_top],
               ["housing_Al", "Al", r_al, back, al_top]]

    v_crystal = cylinder(r, back, face)
    v_ref = cylinder(r_ref, back, ref_top) - v_crystal
    v_al = cylinder(r_al, back, al_top) - cylinder(r_ref, back, ref_top)
    masses = {"crystal": v_crystal * densities[material],
              "reflector": v_ref * REFLECTOR_DENSITY,
              "housing_Al": v_al * WINDOW_DENSITY}
    v_pmt = cylinder(PMT_DIAMETER / 2, back - PMT_LENGTH, back)
    pmt_mass = DETECTOR_MASS - sum(masses.values())
    pmt_density = pmt_mass / v_pmt

    out = {}
    for variant in ("A", "B"):
        vols = [list(v) for v in housing]
        extra = {"MgO": REFLECTOR_DENSITY, "Al": WINDOW_DENSITY}
        m = dict(masses)
        if variant == "B":
            vols.append(["pmt", "Pyrex", PMT_DIAMETER / 2, back - PMT_LENGTH, back])
            extra["Pyrex"] = pmt_density
            m["pmt"] = pmt_mass
        vols += volumes[1:]

        rows = [f"# Written by benchmark/geant4/housing.py: nai2x2_747E with the detector",
                f"# housing of the Canberra 802-2x2, variant {variant}. Not an ALBEDO config."]
        for line in rest:
            f = line.split()
            if f and f[0] == "setup":
                rows.append(f"setup nai2x2_747E_housing{variant}")
            elif line.startswith("# index name"):
                rows.append(line)
                rows += [f"volume {i} {n} {mat} {rr!r} {z0!r} {z1!r}"
                         for i, (n, mat, rr, z0, z1) in enumerate(vols)]
            elif line.startswith("# Generated") or line.startswith("# Lengths"):
                continue
            elif f and f[0] == "material" and f[1] == "Pb":
                rows.append(line)
                rows += [f"material {k} {v!r}" for k, v in extra.items()]
            else:
                rows.append(line)
        out[variant] = ("\n".join(rows[:2] + ["# Lengths in cm, energies in keV, densities in g/cm3, "
                                              "intensities in %."] + rows[2:]) + "\n", m)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    for variant, (text, masses) in housing_setups().items():
        path = HERE / f"setup_nai2x2_747E_housing{variant}.txt"
        path.write_text(text)
        total = sum(masses.values())
        print(f"variant {variant}: written {path.name}")
        print("  " + ", ".join(f"{k} {v:.1f} g" for k, v in masses.items()) + f", total {total:.1f} g")


if __name__ == "__main__":
    main()
