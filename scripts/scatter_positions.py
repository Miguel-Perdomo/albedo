"""Where the backscatter-peak photons scattered (poster panel 4).

Events with broadened energy in 160-240 keV whose origin is the liner or
the body: how many scatterings outside the crystal they had (n_outside),
and, for single scattering, whether it happened in the lid, the wall or
the floor, by the scatter point against the free cavity:

    lid    z >= cavity z_max  (above the free cavity, corners included)
    floor  z <= cavity z_min
    wall   cavity z_min < z < cavity z_max  (then r >= cavity radius)

plus the histogram of scatter_z of the wall events, 1 cm bins.

Example
-------
    python scripts/scatter_positions.py results/Cs-137_nai2x2_747E_d105_3e8_seed1.npz \\
        --save results/panel4/scatter_positions_summary.txt
"""

import argparse
from pathlib import Path

import numpy as np

from albedo import load_simulation

WINDOW = (160.0, 240.0)


def summary(path) -> str:
    r = load_simulation(path)
    if r.scatter is None:
        raise ValueError(f"{path} has no scatter positions; rerun it")
    cavity = r.setup.volumes[r.setup.volume_index("cavity")]
    e = r.smeared(seed=r.seed)
    sel = (e >= WINDOW[0]) & (e <= WINDOW[1]) & (r.origin >= 0)
    n = int(sel.sum())
    out = [f"{Path(path).name}: {r.n_histories:.3g} histories, seed {r.seed}",
           f"events with broadened energy in {WINDOW[0]:g}-{WINDOW[1]:g} keV and origin in "
           f"liner or body: {n}", ""]

    names = sorted({int(o) for o in r.origin[sel]})
    out.append("1. scatterings outside the crystal before the first interaction in it")
    out.append(f"   {'n_outside':<10s} {'events':>8s} {'fraction':>17s}" +
               "".join(f"{r.origin_name(o):>10s}" for o in names))
    k = r.n_outside[sel]
    for label, mask in (("1", k == 1), ("2", k == 2), (">=3", k >= 3)):
        m = int(mask.sum())
        p = m / n
        per_origin = "".join(f"{np.sum(mask & (r.origin[sel] == o)):10d}" for o in names)
        out.append(f"   {label:<10s} {m:8d} {p:9.4f} +- {np.sqrt(p * (1 - p) / n):.4f}" + per_origin)

    one = sel & (r.n_outside == 1)
    x, y, z = r.scatter[one].T
    rho = np.hypot(x, y)
    inside = (rho < cavity.radius) & (z > cavity.z_min) & (z < cavity.z_max)
    if inside.any():
        raise ValueError(f"{inside.sum()} scatter points inside the free cavity")
    region = np.where(z >= cavity.z_max, "lid", np.where(z <= cavity.z_min, "floor", "wall"))
    m1 = int(one.sum())
    out += ["", f"2. single scattering (n_outside = 1, {m1} events), by scatter point",
            f"   limits: free cavity r < {cavity.radius:g} cm, {cavity.z_min:g} < z < "
            f"{cavity.z_max:g} cm (z = 0 on the cavity floor);",
            f"   lid z >= {cavity.z_max:g}, floor z <= {cavity.z_min:g}, wall in between",
            f"   {'region':<7s} {'events':>8s} {'fraction':>17s}" +
            "".join(f"{r.origin_name(o):>10s}" for o in names)]
    origin = r.origin[one]
    for name in ("lid", "wall", "floor"):
        mask = region == name
        m = int(mask.sum())
        p = m / m1
        per_origin = "".join(f"{np.sum(mask & (origin == o)):10d}" for o in names)
        out.append(f"   {name:<7s} {m:8d} {p:9.4f} +- {np.sqrt(p * (1 - p) / m1):.4f}" + per_origin)

    wall = region == "wall"
    edges = np.arange(np.floor(cavity.z_min), np.ceil(cavity.z_max) + 1.0, 1.0)
    counts, _ = np.histogram(z[wall], bins=edges)
    out += ["", f"3. scatter_z of the single-scattering wall events, 1 cm bins "
            f"(source at z = {r.setup.source[2]:g}, crystal face at z = "
            f"{r.setup.volumes[r.setup.volume_index('detector')].z_max:g} cm)",
            f"   {'z (cm)':<12s} {'events':>7s}"]
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        out.append(f"   {lo:5.0f} - {min(hi, cavity.z_max):<5g} {c:7d}")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help=".npz of an ALBEDO run")
    parser.add_argument("--save", type=Path, help="also write the summary to this file")
    args = parser.parse_args()
    text = summary(args.run)
    print(text, end="")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(text)
        print("written:", args.save)


if __name__ == "__main__":
    main()
