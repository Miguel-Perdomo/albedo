"""Convert a Geant4 run to ALBEDO's .npz and .csv formats.

Reads the per-thread CSV ntuples, run.txt and the setup file copied in the
run directory results/geant4/<name>/, and writes results/geant4/<name>.npz
with the keys of SimulationResult.to_npz plus

    engine       "geant4-albedo" or "geant4-full"
    primary_hit  int8, 1 if the primary photon interacted in the crystal
    outside      int16, interactions of the primary outside the crystal
    missing      float64, emitted - deposited (keV), computed in double

so that albedo.load_simulation, compare_runs.py, normalize_peak.py and the
notebooks read it unchanged. The spectrum CSV (results/geant4/<name>.csv)
is then written with load_simulation(...).to_csv, as scripts/simulate.py
does, so the detector resolution is applied by ALBEDO's own code.

The CSV ntuples keep 6 significant digits. emitted is therefore replaced
by the exact energy of its emission line, and deposited is rebuilt as
emitted - missing, which is exact for a full-energy event.

The setup file of the run must equal what export_setup.py writes now from
the configs; otherwise the stored config_* texts would not describe it.

Example
-------
    conda run -n albedo python benchmark/geant4/to_npz.py \\
        results/geant4/Cs-137_nai2x2_747E_d105_1e6_seed1_g4albedo
"""

import argparse
from pathlib import Path

import numpy as np

from albedo import load_simulation
from albedo.geometry import config_files
from export_setup import export_text

BIN_WIDTH = 2.0  # keV, as scripts/simulate.py


def read_run_info(path: Path) -> dict[str, str]:
    info = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(" ")
        info[key] = value.strip()
    return info


def read_ntuple(directory: Path, name: str = "events") -> dict[str, np.ndarray]:
    """Columns of a Geant4 CSV ntuple, all threads joined (in thread order)."""
    def thread(path):
        tail = path.stem.rsplit("_t", 1)
        return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else -1

    files = sorted(directory.glob(f"*_nt_{name}*.csv"), key=thread)
    if not files:
        raise FileNotFoundError(f"no {name} ntuple in {directory}")
    names = [line.split()[-1] for line in files[0].read_text().splitlines()
             if line.startswith("#column")]
    # The master thread writes a file with the header and no rows.
    parts = [np.loadtxt(f, delimiter=",", comments="#", ndmin=2) for f in files
             if any(line and not line.startswith("#") for line in f.read_text().splitlines())]
    data = np.vstack(parts) if parts else np.empty((0, len(names)))
    return {n: data[:, i] for i, n in enumerate(names)}


def line_energies(setup_text: str) -> np.ndarray:
    return np.array([float(row.split()[1]) for row in setup_text.splitlines()
                     if row.startswith("line ")])


def convert(run_dir: str | Path, bin_width: float = BIN_WIDTH) -> Path:
    """Write <run_dir>.npz and <run_dir>.csv; returns the .npz path."""
    run_dir = Path(run_dir)
    info = read_run_info(run_dir / "run.txt")
    setup_text = (run_dir / "setup.txt").read_text()
    if setup_text != export_text(info["setup"], info["nuclide"]):
        raise ValueError(f"{run_dir}/setup.txt differs from the current ALBEDO configs; "
                         "re-export the setup and rerun Geant4")

    ev = read_ntuple(run_dir)
    lines = line_energies(setup_text)
    k = np.argmin(np.abs(ev["emitted"][:, None] - lines[None, :]), axis=1)
    if len(k) and np.max(np.abs(ev["emitted"] - lines[k])) > 1e-3:
        raise ValueError("emitted energies that are not emission lines")
    emitted = lines[k]
    deposited = emitted - ev["missing"]
    if len(k) and not np.allclose(deposited, ev["deposited"], rtol=1e-5, atol=1e-3):
        raise ValueError("deposited and emitted - missing disagree")

    configs = {f"config_{kind}": file.read_text()
               for kind, file in config_files(info["setup"]).items()}
    npz = run_dir.parent / f"{run_dir.name}.npz"
    np.savez_compressed(
        npz,
        deposited=deposited.astype(np.float32),
        emitted=emitted.astype(np.float32),
        origin=ev["origin"].astype(np.int8),
        source=info["nuclide"],
        setup=info["setup"],
        n_histories=int(info["histories"]),
        seed=int(info["seed"]),
        engine=info["engine"],
        primary_hit=ev["primary_hit"].astype(np.int8),
        outside=ev["outside"].astype(np.int16),
        missing=ev["missing"].astype(np.float64),
        **configs,
    )
    result = load_simulation(npz)
    result.to_csv(npz.with_suffix(".csv"), bin_width=bin_width, seed=result.seed)
    return npz


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories in results/geant4/")
    parser.add_argument("--bin", type=float, default=BIN_WIDTH, help="bin width in keV (default 2)")
    args = parser.parse_args()
    for run in args.runs:
        npz = convert(run, args.bin)
        result = load_simulation(npz)
        print(f"written: {npz} and {npz.with_suffix('.csv').name}  "
              f"({len(result.deposited)} events, efficiency {result.efficiency:.5g})")


if __name__ == "__main__":
    main()
