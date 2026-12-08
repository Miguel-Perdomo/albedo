"""Run the photon transport and collect the detected events.

``simulate`` combines a setup (geometry), a source and the material data,
runs the C++ transport and returns a ``SimulationResult`` holding, for
every history that deposited energy in the detector:

* ``deposited``: total energy deposited (keV), before any resolution;
* ``emitted``: energy of the emitted photon (keV);
* ``origin``: index of the volume where the photon last interacted before
  reaching the detector, or -1 if it arrived without interacting. This
  splits the spectrum into its direct and scattered components.

Frozen at the same moment as ``origin`` (the first interaction in the
detector), for the analysis of where the photon came from:

* ``n_outside``: Compton scatterings outside the detector before it;
* ``energy_in``: photon energy just before it (keV);
* ``scatter``: point of the last Compton scattering outside the detector,
  shape (n, 3), cm; NaN for direct photons;
* ``entry``: point of that first interaction in the detector, (n, 3), cm.

Runs saved before these were recorded load them as None.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Setup, config_files, load_setup
from .materials import load_materials
from .sources import Source, load_source

DIRECT = -1


@dataclass(frozen=True, eq=False)
class SimulationResult:
    setup: Setup
    source: Source
    n_histories: int
    seed: int
    deposited: np.ndarray
    emitted: np.ndarray
    origin: np.ndarray
    n_outside: np.ndarray | None = None
    energy_in: np.ndarray | None = None
    scatter: np.ndarray | None = None
    entry: np.ndarray | None = None

    @property
    def efficiency(self) -> float:
        """Fraction of emitted photons that deposit energy in the detector."""
        return len(self.deposited) / self.n_histories

    @property
    def decays(self) -> float:
        """Number of source decays equivalent to the simulated histories."""
        return self.n_histories / self.source.photons_per_decay

    def origin_name(self, index: int) -> str:
        return "direct" if index == DIRECT else self.setup.volumes[index].name

    def components(self) -> dict[str, np.ndarray]:
        """Boolean masks of the events, keyed by origin name."""
        return {self.origin_name(i): self.origin == i for i in np.unique(self.origin)}

    def default_e_max(self) -> float:
        """Upper limit of the histograms when none is given (keV).

        The highest emission line plus five standard deviations of the
        detector resolution at that energy, so the broadened full-energy
        peak is not cut; 10 % above the line when there is no resolution.
        """
        e_top = float(self.source.energy.max())
        resolution = self.setup.resolution
        if resolution is None:
            return 1.1 * e_top
        from .response import FWHM_TO_SIGMA
        return e_top + 5.0 * float(resolution.fwhm(e_top)) * FWHM_TO_SIGMA

    def smeared(self, seed: int = 0, resolution=None) -> np.ndarray:
        """Deposited energies broadened with the detector resolution.

        Uses the resolution of the setup's detector unless another one is
        given. The same seed always gives the same broadening.
        """
        resolution = self.setup.resolution if resolution is None else resolution
        if resolution is None:
            raise ValueError("the detector of this setup has no [resolution] table")
        return resolution.smear(self.deposited, seed=seed)

    def spectrum(self, bin_width: float = 1.0, e_max: float | None = None, mask=None,
                 smear: bool = False, seed: int = 0):
        """Histogram of deposited energy. Returns ``(bin_centres, counts)``.

        With ``smear`` the detector resolution is applied before binning.
        """
        if e_max is None:
            e_max = self.default_e_max()
        edges = np.arange(0.0, e_max + bin_width, bin_width)
        values = self.smeared(seed) if smear else self.deposited
        if mask is not None:
            values = values[mask]
        counts, _ = np.histogram(values, bins=edges)
        return 0.5 * (edges[:-1] + edges[1:]), counts

    def to_csv(self, path: str | Path, bin_width: float = 1.0, e_max: float | None = None,
               seed: int = 0) -> Path:
        """Save the simulated spectrum: deposited and broadened counts per bin.

        Columns: bin limits and centre (keV), deposited counts, counts after
        the detector resolution, and the broadened counts of each origin.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        energy, deposited = self.spectrum(bin_width, e_max)
        edges = np.append(energy - 0.5 * bin_width, energy[-1] + 0.5 * bin_width)
        columns = [edges[:-1], edges[1:], energy, deposited]
        names = ["e_low", "e_high", "energy", "deposited"]
        if self.setup.resolution is not None:
            columns.append(self.spectrum(bin_width, e_max, smear=True, seed=seed)[1])
            names.append("smeared")
            for name, mask in self.components().items():
                columns.append(self.spectrum(bin_width, e_max, mask=mask, smear=True, seed=seed)[1])
                names.append(f"smeared_{name}")
        header = "\n".join([
            f"source: {self.source.nuclide} ({self.source.reference})",
            f"setup: {self.setup.name}",
            f"histories: {self.n_histories}  seed: {self.seed}  decays: {self.decays:.6g}",
            f"detected: {len(self.deposited)}  efficiency: {self.efficiency:.6g}",
            ",".join(names),
        ])
        np.savetxt(path, np.column_stack(columns), delimiter=",", header=header, fmt="%.6g")
        return path

    def to_npz(self, path: str | Path) -> Path:
        """Save the detected events, to be read back with ``load_simulation``.

        Energies are stored as float32 (about 1e-4 keV at 1 MeV, far below
        any detector resolution) and the origin as int8; the points of
        ``scatter`` and ``entry`` as float32 columns scatter_x, scatter_y,
        scatter_z, entry_x, entry_y, entry_z, and n_outside as int32. The text of the
        setup, shield and detector TOML files is stored too, so that
        ``load_simulation`` can tell if the geometry changed since.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if len(self.setup.volumes) > np.iinfo(np.int8).max:
            raise ValueError("too many volumes to store the origin as int8")
        configs = {f"config_{kind}": file.read_text()
                   for kind, file in config_files(self.setup.name).items()}
        extra = {}
        if self.n_outside is not None:
            extra["n_outside"] = self.n_outside.astype(np.int32)
            extra["energy_in"] = self.energy_in.astype(np.float32)
            for name in ("scatter", "entry"):
                points = getattr(self, name).astype(np.float32)
                for k, axis in enumerate("xyz"):
                    extra[f"{name}_{axis}"] = points[:, k]
        np.savez_compressed(
            path,
            deposited=self.deposited.astype(np.float32),
            emitted=self.emitted.astype(np.float32),
            origin=self.origin.astype(np.int8),
            source=self.source.nuclide,
            setup=self.setup.name,
            n_histories=self.n_histories,
            seed=self.seed,
            **extra,
            **configs,
        )
        return path


def load_simulation(path: str | Path) -> SimulationResult:
    """Read events saved with ``SimulationResult.to_npz``.

    The setup and the source are rebuilt from the current files in
    ``configs/`` and ``data/sources/``, by the names stored in the file.
    A warning is issued for every TOML file whose text differs from the
    one stored at simulation time.

    n_outside, energy_in, scatter and entry are None for files that do not
    have them: ALBEDO runs saved before they were recorded (with a warning)
    and runs of other engines (Geant4 benchmark), which never have them.
    """
    with np.load(path) as f:
        for kind, file in config_files(str(f["setup"])).items():
            key = f"config_{kind}"
            if key in f.files and str(f[key]) != file.read_text():
                warnings.warn(f"{kind} file {file.name} changed since {Path(path).name} "
                              "was simulated", stacklevel=2)
        extra = {}
        if "n_outside" in f.files:
            extra["n_outside"] = f["n_outside"].astype(int)
            extra["energy_in"] = f["energy_in"]
            for name in ("scatter", "entry"):
                extra[name] = np.column_stack([f[f"{name}_{axis}"] for axis in "xyz"])
        elif "engine" not in f.files:
            warnings.warn(f"{Path(path).name} has no scatter positions (saved before they "
                          "were recorded); n_outside, energy_in, scatter and entry are None",
                          stacklevel=2)
        return SimulationResult(
            setup=load_setup(str(f["setup"])),
            source=load_source(str(f["source"])),
            n_histories=int(f["n_histories"]),
            seed=int(f["seed"]),
            deposited=f["deposited"].astype(float),
            emitted=f["emitted"].astype(float),
            origin=f["origin"].astype(int),
            **extra,
        )


def simulate(setup: Setup | str, source: Source | str, n_histories: int, seed: int = 1,
             energy_cut: float = 1.0, materials=None) -> SimulationResult:
    """Simulate ``n_histories`` photons emitted by ``source`` in ``setup``."""
    from ._core import Transport

    if isinstance(setup, str):
        setup = load_setup(setup)
    if isinstance(source, str):
        source = load_source(source)
    if materials is None:
        materials = load_materials()

    geometry, tables = setup.build(materials)
    transport = Transport(geometry, tables, source.line_sampler(), setup.source,
                          setup.volume_index("detector"), energy_cut)
    out = transport.run(int(n_histories), int(seed))
    return SimulationResult(setup, source, int(n_histories), int(seed),
                            out["deposited"], out["emitted"], out["origin"],
                            out["n_outside"], out["energy_in"], out["scatter"], out["entry"])
