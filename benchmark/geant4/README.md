# Geant4 benchmark of ALBEDO

A Geant4 application that solves exactly the ALBEDO problem (setup
`nai2x2_747E`, Cs-137) in two physics modes:

- `albedo`: the same physics as ALBEDO (photoabsorption and Klein-Nishina
  Compton only, no electrons, no fluorescence). It checks the transport.
- `full`: realistic physics (`G4EmStandardPhysics_option4`). It measures how
  much ALBEDO's approximations weigh.

Results are written in ALBEDO's `.npz` and spectrum `.csv` formats, so
`albedo.load_simulation`, `compare_runs.py` and `normalize_peak.py` read them
unchanged. Commands below run from the repository root unless stated.

## Build

Geant4 11.4.3 lives in the conda environment `g4`. The prefix path is needed
so CMake takes the environment's expat and not the system one.

    conda activate g4
    cmake -S benchmark/geant4 -B benchmark/geant4/build -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
    cmake --build benchmark/geant4/build -j

## Setup file

The geometry, materials and source are read from a plain-text file written
from the ALBEDO configs (floats at full precision):

    conda run -n albedo python benchmark/geant4/export_setup.py nai2x2_747E Cs-137

Re-export after any change to `configs/`; `to_npz.py` refuses a run whose
copied setup differs from the current export.

Each ALBEDO volume is a `G4Polycone`: since all cylinders are coaxial and
solid, "first cylinder that contains the point" is, in every z slab, the
annulus between the largest earlier radius and the volume's own radius.
Copy number = ALBEDO volume index.

## Runs

    conda activate g4
    benchmark/geant4/build/albedo_g4 --setup benchmark/geant4/setup_nai2x2_747E.txt \
        --physics albedo --histories 3e8 --seed 1 --threads 24 \
        --output results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo \
        > logs/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo.log 2>&1

Same with `--physics full --seed 2` and `_seed2_g4full`. The run directory
holds one CSV ntuple per thread, `run.txt` (engine, Geant4 version, histories,
seed, threads, detected, wall time) and a copy of the setup file. Same seed,
same events (the split among threads may change).

Columns per detected event: `deposited`, `emitted` (keV), `missing` =
emitted - deposited computed in double (the CSV keeps only 6 digits),
`origin`, `primary_hit`, `last_phot`, `outside`.

- Detected: in `albedo` mode, the primary interacts in the crystal (as in
  ALBEDO); in `full` mode, deposited > 0.
- `origin`: last Compton of the primary outside the crystal before its first
  interaction in it, -1 = direct (as in ALBEDO). In `full` mode, if the
  primary never interacts in the crystal (`primary_hit` = 0, energy brought by
  secondaries), the volume of its last interaction outside.

On 24 threads: 2.7 us per history (`albedo`) and 4.6 us (`full`), 120-150 MB.

## Convert and compare

    conda run -n albedo python benchmark/geant4/to_npz.py \
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo \
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed2_g4full

writes `<run>.npz` (ALBEDO keys plus `engine`, `primary_hit`, `outside`,
`missing`) and `<run>.csv` (2 keV bins, resolution applied by ALBEDO's code).

    conda run -n albedo python scripts/compare_runs.py \
        results/Cs-137_nai2x2_747E_d105_3e8_seed1.csv \
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo.csv \
        --regions 40 150 150 300 300 470 470 560 600 720 \
        --labels ALBEDO "Geant4 albedo" --save checks/cs137_albedo_vs_g4albedo

    conda run -n albedo python benchmark/geant4/compare_engines.py \
        results/Cs-137_nai2x2_747E_d105_3e8_seed1.npz \
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed1_g4albedo.npz \
        results/geant4/Cs-137_nai2x2_747E_d105_3e8_seed2_g4full.npz

`compare_engines.py` prints efficiency, photopeak fraction, origin fractions
in 160-240 keV, the `primary_hit` = 0 events of the full run (Pb and Cu x
rays) and the shape of the backscatter peak in both modes.

## Checks

| script | what it checks | result |
|---|---|---|
| `check_geometry.py` | geantino path lengths per volume against `Geometry.trace`, 210 rays; `/geometry/test/run` | max \|dL\| = 1e-8 cm (ALBEDO's boundary push), no overlaps |
| `check_generator.py` | line fractions, isotropy, solid angle of the crystal (1e6) | all within 1.1 sigma |
| `compare_cross_sections.py` | mu of G4 models against XCOM (NaI, Cu, Sn, Pb, 30-662 keV) | phot within 1.2 %, compt -0.8 to +2.6 % |
| `check_conservation.py` | albedo mode: missing = 0 when the primary stays in the crystal and ends in phot | max \|missing\| = 2e-13 keV, no binding-energy pile-up |
| `test_to_npz.py` | conversion on a synthetic run | pytest |

## Physics

`albedo` mode: `G4PhotoElectricEffect` with `G4LivermorePhotoElectricModel`,
`G4ComptonScattering` with `G4KleinNishinaCompton`. No atomic deexcitation.
Electrons and positrons are killed at birth and their kinetic energy is
deposited where they are born; photons below 1 keV (ALBEDO's `energy_cut`)
are killed and deposited. Differences that remain, on purpose (they are what
is measured):

- Compton cross section: G4 empirical Klein-Nishina fit against XCOM
  incoherent (with the scattering function S(x, Z)); at 662 keV G4 is
  0.9-1.8 % higher.
- Photoelectric: Livermore (EPICS2014) against XCOM, within 1.2 %.
- G4 interpolates its lambda tables; ALBEDO interpolates XCOM log-log.
- Same angular sampling (Klein-Nishina, no Doppler) and binding energy
  deposited locally in both.

`full` mode: `G4EmStandardPhysics_option4` (Livermore photon models with
Doppler broadening, Rayleigh, electron transport, bremsstrahlung),
fluorescence on, Auger and PIXE off, production cuts 0.1 mm.
`SetGeneralProcessActive(false)` only so step process names are readable.

## Visualisation

From `benchmark/geant4/` (macros use relative paths). On WSL the Qt window
needs software OpenGL:

    cd benchmark/geant4
    LIBGL_ALWAYS_SOFTWARE=1 ./build/albedo_g4 --vis --physics geometry
    LIBGL_ALWAYS_SOFTWARE=1 ./build/albedo_g4 --vis --physics albedo --threads 1 \
        --keep backscatter --macro macros/vis_tracks.mac

`--keep all|detected|backscatter` selects the events drawn (backscatter:
shield origin and 150-250 keV deposited). The macro does not start a run;
type `/run/beamOn 3000` in the window. Offscreen figures:

    ./build/albedo_g4 --physics geometry --macro macros/vis_export.mac
    ./build/albedo_g4 --physics albedo --threads 1 --keep backscatter --macro macros/vis_tracks_export.mac

## Results (Cs-137, nai2x2_747E, 3e8 histories per run)

| run | efficiency (%) | photopeak / detected |
|---|---|---|
| ALBEDO | 0.92033 +- 0.00055 | 0.37179 +- 0.00029 |
| Geant4 albedo | 0.92412 +- 0.00055 | 0.37323 +- 0.00029 |
| Geant4 full | 0.93079 +- 0.00055 | 0.36173 +- 0.00029 |

| region (keV) | G4 albedo / ALBEDO | G4 full / G4 albedo |
|---|---|---|
| 40-150 | 0.9994 +- 0.0026 | 1.0503 +- 0.0027 |
| 150-300 | 1.0054 +- 0.0019 | 0.9980 +- 0.0019 |
| 300-470 | 1.0000 +- 0.0022 | 1.0075 +- 0.0022 |
| 470-560 | 1.0019 +- 0.0059 | 1.0537 +- 0.0061 |
| 600-720 | 1.0081 +- 0.0014 | 0.9812 +- 0.0014 |
| chi2/ndof, all bins | 1.02 | 31.4 |

Origin of the events in 160-240 keV (broadened):

| run | direct | Cu | Sn | Pb |
|---|---|---|---|---|
| ALBEDO | 0.452 | 0.333 | 0.131 | 0.085 |
| Geant4 albedo | 0.451 | 0.331 | 0.132 | 0.085 |
| Geant4 full | 0.468 | 0.324 | 0.127 | 0.081 |

- ALBEDO and Geant4 albedo agree within 1 %. The +0.4 % in efficiency and
  +0.8 % in the photopeak region follow from mu(NaI, 662 keV) being 0.95 %
  higher in G4: a cross-section difference, not a transport one.
- The full physics changes each continuum region by 5 % at most. The
  backscatter peak shifts down (I K x-ray escape, Doppler broadening), the
  valley 470-560 keV fills, the photopeak loses 3 % to escape. Pb K x rays
  (events with `primary_hit` = 0) are 1.4 % of 40-150 keV.
- Neither explains the 22-52 % of continuum missing against the data.

Figures: `figures/checks/cs137_albedo_vs_g4albedo`, `cs137_g4albedo_vs_g4full`,
`cs137_g4full_secondaries` (pdf and png).
