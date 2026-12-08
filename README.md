# ALBEDO

ALBEDO is a transparent Monte Carlo for gamma-ray spectrum formation: every
detected photon carries a logbook with the volume, the point and the energy of
its last scattering outside the crystal, so each feature of a simulated spectrum
can be traced back to the piece of material that made it.

The transport core is C++ (photoabsorption and Klein-Nishina Compton scattering
in coaxial cylinders, XCOM cross sections, LNHB decay data), driven from Python.

## LASNPA 2026 poster

**ALBEDO: a transparent Monte Carlo platform for understanding gamma-ray
spectrum formation**
M. A. Perdomo Gutiérrez, J. Prada Suárez, S. G. Posada Barragán, F. Cristancho
Grupo de Física Nuclear, Universidad Nacional de Colombia, Bogotá

| Poster figure | Made by | Input |
|---|---|---|
| Fig. 1, measured Cs-137 spectrum | `notebooks/poster_fig1.ipynb` | `experimental/processed/cs137_nai2x2_747E_d105mm_2026-11-06.csv` |
| Panel 2, ALBEDO vs Geant4 (agreement and speed) | `scripts/benchmark_timing.py`, `benchmark/geant4/` (see its [README](benchmark/geant4/README.md)) | Cs-137 runs of ALBEDO and of the Geant4 app |
| Fig. 3, spectrum split by origin | `notebooks/poster_fig3.ipynb` | `results/Cs-137_nai2x2_747E_d105_3e8_seed1.npz` |
| Fig. 4, height on the wall vs energy | `notebooks/poster_fig4.ipynb` | same run |
| Fig. 5, measured vs simulated | `notebooks/poster_fig5_reality.ipynb` | `results/panel6/*.csv`, from `scripts/panel6_preliminary.py` |

The simulation results (`results/`) are not in the repository; the commands
below recreate them. Each notebook writes its figure to `OUTPUT_DIR`, set in its
first cell.

## Main results

- 61 % of the barrel photons in the Cs-137 backscatter peak last scattered in the
  1.6 mm Cu liner, only 15 % in the 115 mm of Pb behind it.
- Each height of the cavity wall sends photons of its own energy to the crystal;
  they pile up near the source–detector mid-height, the wall caustic that builds
  the backscatter peak.
- With the same physics, Geant4 11.4 reproduces ALBEDO within 1 %: +0.2 % in the
  40–560 keV continuum, +0.8 % in full-energy events (a cross-section difference).

## Installation

Requires conda (Miniconda or Miniforge) on Linux or macOS; the C++ core is built
with the compiler conda installs.

    git clone https://github.com/Miguel-Perdomo/albedo.git
    cd albedo
    conda env create -f environment.yml
    conda activate albedo
    pip install -e . --no-build-isolation      # compiles the C++/pybind11 core
    python -m pytest -q                        # optional: all tests should pass

After changing anything in `cpp/`, run the `pip install` line again.

## Minimal example (under a minute)

Ten million Cs-137 photons in the NaI(Tl) 2"x2" detector inside the Canberra
747E lead shield, and where the photons of the backscatter peak last scattered:

```python
import numpy as np
from albedo import simulate

result = simulate("nai2x2_747E", "Cs-137", 10_000_000, seed=1)
print(f"efficiency {result.efficiency:.4f}")

energy = result.smeared(seed=1)                   # detector resolution applied
peak = (energy >= 160) & (energy <= 240)          # backscatter peak
barrel = peak & (result.origin >= 0)              # photons that scattered in the shield
for index in np.unique(result.origin[barrel]):
    share = np.mean(result.origin[barrel] == index)
    print(f"{result.origin_name(index):10s} {100 * share:5.1f} % of the barrel photons")
```

The same from the command line, with the spectrum saved as CSV and plotted:

    python scripts/simulate.py Cs-137 -n 1e7 --setup nai2x2_747E
    python scripts/plot_spectrum.py results/Cs-137_nai2x2_747E_d105_1e7_seed1.csv --components

## Reproducing the poster runs

    python scripts/simulate.py Cs-137 -n 3e8 --setup nai2x2_747E --seed 1   # about 2.5 min
    python scripts/simulate.py Mn-54  -n 1e9 --setup nai2x2_747E --seed 1   # about 9 min
    python scripts/process_measurement.py cs137_nai2x2_747E_d105mm_2026-11-06 --no-plot
    python scripts/panel6_preliminary.py

The Geant4 benchmark (Geant4 11.4, separate conda environment) is described in
[`benchmark/geant4/README.md`](benchmark/geant4/README.md).

## Repository layout

- `cpp/`: transport core (photon loop, geometry, Klein-Nishina sampling), bound with pybind11.
- `src/albedo/`: Python package: geometry and setups, materials, sources,
  detector resolution, simulation, measured spectra, plotting style.
- `configs/`: shields, detectors, setups and measurements (TOML). Files named
  `virtual_*` are virtual shields used for the wall-material experiment, not real ones.
- `data/`: NIST XCOM cross sections and LNHB (Nucleide-Lara) decay data.
- `experimental/raw/`: measured spectra (.mca) and logbooks; `experimental/processed/`:
  calibrated, background-subtracted spectra in keV. The 2026-12-01 Cs-137 and
  Ba-133 runs were taken at about 18–19 kcps (pile-up, dead time not measured for
  Ba-133) and are preliminary.
- `scripts/`: command-line tools; `notebooks/`: poster figures.
- `benchmark/geant4/`: the same problem in Geant4, to check the transport.

## Simulation output

`scripts/simulate.py` writes `results/<name>.csv` (spectrum, deposited and
broadened counts per bin, split by origin) and `results/<name>.npz`, one row
per detected history:

| key | dtype | meaning |
|---|---|---|
| `deposited` | float32 | energy deposited in the crystal (keV), before resolution |
| `emitted` | float32 | energy of the emitted photon (keV) |
| `origin` | int8 | volume of the last Compton scattering outside the crystal before the first interaction in it; -1 = direct |
| `n_outside` | int32 | Compton scatterings outside the crystal before that interaction |
| `energy_in` | float32 | photon energy just before that interaction (keV) |
| `scatter_x`, `scatter_y`, `scatter_z` | float32 | point of the last Compton scattering outside (cm); NaN if direct |
| `entry_x`, `entry_y`, `entry_z` | float32 | point of the first interaction in the crystal (cm) |

Plus `source`, `setup`, `n_histories`, `seed` and the text of the three TOML
files (`config_setup`, `config_shield`, `config_detector`). Coordinates as in
the geometry: z on the axis, z = 0 on the floor of the free cavity. The
source is a point, so the emission point of every photon is the source
position of the setup. Read it back with `albedo.load_simulation(path)`.

## References

- F. Cristancho et al., Nucl. Instrum. Methods Phys. Res. A 1094 (2027) 172170.
- S. G. Posada et al., Nucl. Instrum. Methods Phys. Res. A 1095 (2027) 172244.

To cite ALBEDO, see [`CITATION.cff`](CITATION.cff).

## License

BSD 3-Clause, see [`LICENSE`](LICENSE).
