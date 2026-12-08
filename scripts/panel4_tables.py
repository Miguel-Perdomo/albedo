"""Summary tables of the wall-material experiment (poster panel 4).

Reads the Cs-137 runs of the real shield and of the virtual ones
(configs/shields/virtual_747E_*), ALBEDO and Geant4 full, and writes

    results/panel4/panel4_summary.csv  one row per run: counts of barrel
        origin (origin >= 0) and direct per 1e6 emitted photons in the
        broadened 160-240 keV window, and the Cu / Sn / Pb fractions of
        the barrel counts;
    results/panel4/panel4_xrays.csv    Geant4 full runs only: counts per
        1e6 photons in 70-90 keV (Pb K x rays), deposited and broadened,
        how many have primary_hit = 0, and the ratio pb_only / real.

Errors are Poisson on counts and binomial on fractions. The broadening
uses the run seed, as compare_engines.py does.

Example
-------
    conda run -n albedo python scripts/panel4_tables.py
"""

import csv
import tomllib
from pathlib import Path

import numpy as np

from albedo import load_simulation
from albedo.experiment import ROOT
from albedo.geometry import config_files

PANEL = ROOT / "results" / "panel4"
REAL_ALBEDO = ROOT / "results" / "Cs-137_nai2x2_747E_d105_3e8_seed1.npz"
BACKSCATTER = (160.0, 240.0)
PB_K = (70.0, 90.0)
PER = 1e6  # counts per this many emitted photons
LINER = {"Cu": "liner_Cu", "Sn": "liner_Sn", "Pb": "body"}


def engine(path):
    with np.load(path) as f:
        return str(f["engine"]) if "engine" in f.files else "albedo"


def shield_liner(setup_name):
    """(shield name, liner text, Cu thickness in cm) of a setup."""
    path = config_files(setup_name)["shield"]
    with open(path, "rb") as f:
        layers = tomllib.load(f).get("liner", [])
    text = " + ".join(f"{l['material']} {l['thickness']:g} cm" for l in layers) or "none"
    cu = sum(l["thickness"] for l in layers if l["material"] == "Cu")
    return path.stem, text, cu


def rate(k, n):
    return PER * k / n, PER * np.sqrt(k) / n


def fraction(k, n):
    p = k / n
    return p, np.sqrt(p * (1.0 - p) / n)


def summary_row(path):
    r = load_simulation(path)
    shield, liner, cu = shield_liner(r.setup.name)
    e = r.smeared(seed=r.seed)
    sel = (e >= BACKSCATTER[0]) & (e <= BACKSCATTER[1])
    barrel = sel & (r.origin >= 0)
    n_barrel = int(barrel.sum())
    row = {"config": shield, "setup": r.setup.name, "liner": liner, "cu_cm": f"{cu:g}",
           "engine": engine(path), "histories": r.n_histories, "seed": r.seed}
    for key, k in (("barrel", n_barrel), ("direct", int(np.sum(sel & (r.origin == -1))))):
        v, dv = rate(k, r.n_histories)
        row[f"{key}_counts"] = k
        row[f"{key}_per_1e6"] = f"{v:.3f}"
        row[f"{key}_per_1e6_err"] = f"{dv:.3f}"
    names = [v.name for v in r.setup.volumes]
    for material, volume in LINER.items():
        k = int(np.sum(barrel & (r.origin == names.index(volume)))) if volume in names else 0
        f, df = fraction(k, n_barrel)
        row[f"frac_{material}"] = f"{f:.4f}"
        row[f"frac_{material}_err"] = f"{df:.4f}"
    return row


def xray_row(path):
    r = load_simulation(path)
    with np.load(path) as f:
        secondary = f["primary_hit"] == 0
    shield, _, _ = shield_liner(r.setup.name)
    row = {"config": shield, "setup": r.setup.name, "histories": r.n_histories, "seed": r.seed}
    for label, e in (("deposited", r.deposited), ("broadened", r.smeared(seed=r.seed))):
        sel = (e >= PB_K[0]) & (e <= PB_K[1])
        for key, k in ((label, int(sel.sum())), (f"{label}_primary_hit0", int(np.sum(sel & secondary)))):
            v, dv = rate(k, r.n_histories)
            row[f"{key}_counts"] = k
            row[f"{key}_per_1e6"] = v
            row[f"{key}_per_1e6_err"] = dv
    return row


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written:", path)
    for row in rows:
        print("  " + ", ".join(f"{k}={v}" for k, v in row.items()))


def main():
    virtual = [p for p in PANEL.glob("Cs-137_nai2x2_virtual_747E_*_seed*.npz")
               if not p.stem.endswith("_g4full")]
    # pb_only, sn, then Cu by thickness
    def order(p):
        _, liner, cu = shield_liner(p.stem.split("_d105_")[0].removeprefix("Cs-137_"))
        return (cu > 0, cu, liner != "none")
    albedo_runs = [REAL_ALBEDO] + sorted(virtual, key=order)
    full_runs = sorted(PANEL.glob("*_g4full.npz"), key=lambda p: "_747E_d" in p.name)  # pb_only first
    write(PANEL / "panel4_summary.csv", [summary_row(p) for p in albedo_runs + full_runs])

    rows = [xray_row(p) for p in full_runs]
    pb_only, real = rows
    ratio = {"config": "pb_only / real", "setup": "", "histories": "", "seed": ""}
    for key in pb_only:
        if key.endswith("_per_1e6"):
            a, b = pb_only[key], real[key]
            da, db = pb_only[key + "_err"], real[key + "_err"]
            ratio[key.replace("_per_1e6", "_counts")] = ""
            ratio[key] = a / b
            ratio[key + "_err"] = a / b * np.hypot(da / a, db / b)
    for row in rows + [ratio]:
        for key, v in row.items():
            if isinstance(v, float):
                row[key] = f"{v:.4f}"
    write(PANEL / "panel4_xrays.csv", rows + [ratio])


if __name__ == "__main__":
    main()
