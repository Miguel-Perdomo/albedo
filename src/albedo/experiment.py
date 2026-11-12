"""Measured spectra: reading, energy calibration and background subtraction.

A measurement is described by a TOML file in ``configs/measurements``
naming the raw spectrum, the background spectrum (both in
``experimental/raw``, as PMCA .mca or text files), the source, the setup
and the peaks used for the energy calibration. Calibration peaks may
come from other spectra of the same session. ``process_measurement`` turns it into a
``ProcessedSpectrum``: energy bins in keV, measured counts, background
scaled to the same live time, and net counts with their uncertainties.
"""

from __future__ import annotations

import tomllib
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "experimental" / "raw"
PROCESSED_DIR = ROOT / "experimental" / "processed"
MEASUREMENTS_DIR = ROOT / "configs" / "measurements"


# --- raw spectra ------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class MeasuredSpectrum:
    """Counts per channel as written by the acquisition software.

    ``settings`` holds the acquisition parameters found in the file (for
    PMCA files, the DP5 configuration: GAIN, HVSE, TPEA, ...), used to
    check that a spectrum and its background were taken alike.
    """

    name: str
    counts: np.ndarray
    live_time: float  # s
    real_time: float  # s
    start: datetime | None = None
    first_channel: int = 1
    settings: dict = field(default_factory=dict)

    @property
    def channels(self) -> np.ndarray:
        return np.arange(len(self.counts)) + self.first_channel

    @property
    def channel_edges(self) -> np.ndarray:
        return np.arange(len(self.counts) + 1) + self.first_channel - 0.5

    @property
    def dead_time_fraction(self) -> float:
        return 1.0 - self.live_time / self.real_time


def read_txt(path: str | Path) -> MeasuredSpectrum:
    """Read a text spectrum exported by the MCA software used for the CsI data.

    Header lines start with '#' and hold 'key: value' pairs; data lines
    hold channel, energy, counts and rate. The energy column uses the
    calibration stored by the acquisition software and is ignored.
    """
    path = Path(path)
    header: dict[str, str] = {}
    counts: list[int] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                key, sep, value = line[1:].partition(":")
                if sep:
                    header[key.strip()] = value.strip()
                continue
            fields = line.split()
            if len(fields) >= 3:
                counts.append(int(float(fields[2])))

    if not counts:
        raise ValueError(f"{path}: no channel data found")
    start = header.get("Start time")
    return MeasuredSpectrum(
        name=path.stem,
        counts=np.array(counts, dtype=float),
        live_time=float(header["Live time (s)"]),
        real_time=float(header["Real time (s)"]),
        start=datetime.strptime(start, "%Y-%m-%d, %H:%M:%S") if start else None,
        first_channel=1,
    )


def read_mca(path: str | Path) -> MeasuredSpectrum:
    """Read a PMCA (Amptek) .mca file.

    The file is a sequence of sections. ``<<PMCA SPECTRUM>>`` holds
    'KEY - value' lines (LIVE_TIME, REAL_TIME, START_TIME), ``<<DATA>>``
    one count per channel starting at channel 0, and ``<<DP5
    CONFIGURATION>>`` the processor settings as 'KEY=value;' lines.
    """
    path = Path(path)
    header: dict[str, str] = {}
    settings: dict[str, str] = {}
    counts: list[int] = []
    section = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("<<"):
                section = line.strip("<>").strip().upper()
                continue
            if section == "DATA":
                counts.append(int(line))
            elif section == "PMCA SPECTRUM":
                key, sep, value = line.partition(" - ")
                if sep:
                    header[key.strip()] = value.strip()
            elif section.startswith("DP5 CONFIGURATION"):
                key, sep, value = line.split(";", 1)[0].partition("=")
                if sep:
                    settings[key.strip()] = value.strip()

    if not counts:
        raise ValueError(f"{path}: no <<DATA>> section found")
    start = header.get("START_TIME")
    return MeasuredSpectrum(
        name=path.stem,
        counts=np.array(counts, dtype=float),
        live_time=float(header["LIVE_TIME"]),
        real_time=float(header["REAL_TIME"]),
        start=datetime.strptime(start, "%m/%d/%Y %H:%M:%S") if start else None,
        first_channel=0,
        settings=settings,
    )


def read_spectrum(path: str | Path) -> MeasuredSpectrum:
    """Read a measured spectrum, choosing the reader from the file extension."""
    path = Path(path)
    readers = {".mca": read_mca, ".txt": read_txt}
    try:
        reader = readers[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"{path}: unsupported format, expected .mca or .txt") from None
    return reader(path)


# Settings that must agree between a spectrum and its background.
_MATCHING_SETTINGS = ("GAIN", "HVSE", "TPEA", "TFLA")


def check_settings(reference: MeasuredSpectrum, other: MeasuredSpectrum) -> None:
    """Warn when two spectra were taken with different processor settings."""
    for key in _MATCHING_SETTINGS:
        a, b = reference.settings.get(key), other.settings.get(key)
        if a is not None and b is not None and a != b:
            warnings.warn(f"{key} differs: {reference.name} has {a}, {other.name} has {b}",
                          stacklevel=2)


def subtract(spectrum: MeasuredSpectrum, background: MeasuredSpectrum | None):
    """Net counts and their variance, background scaled by the live-time ratio.

    Negative net counts are kept: they are legitimate fluctuations, and
    clipping them would bias the net spectrum upwards where it is small.
    Returns (scaled background, net, variance).
    """
    counts = spectrum.counts
    if background is None:
        zero = np.zeros_like(counts)
        return zero, counts.copy(), counts.copy()
    if len(background.counts) != len(counts):
        raise ValueError("spectrum and background have different numbers of channels")
    check_settings(spectrum, background)
    ratio = spectrum.live_time / background.live_time
    scaled = ratio * background.counts
    return scaled, counts - scaled, counts + ratio**2 * background.counts


# --- energy calibration -----------------------------------------------------

@dataclass(frozen=True, eq=False)
class PeakFit:
    energy: float        # known energy of the peak (keV)
    centroid: float      # fitted centroid (channel)
    centroid_err: float
    sigma: float         # fitted Gaussian width (channels)
    window: tuple[int, int]
    params: tuple        # all fitted parameters, for plotting
    spectrum: str = ""   # name of the spectrum the peak was fitted on
    x: np.ndarray | None = None      # channels, counts and errors used in the fit
    y: np.ndarray | None = None
    y_err: np.ndarray | None = None
    chi2: float = float("nan")
    ndof: int = 0


def _peak_model(x, amplitude, centroid, sigma, c0, c1):
    return amplitude * np.exp(-0.5 * ((x - centroid) / sigma) ** 2) + c0 + c1 * (x - centroid)


def fit_peak(spectrum: MeasuredSpectrum, energy: float, window,
             background: MeasuredSpectrum | None = None) -> PeakFit:
    """Fit a Gaussian on a linear background inside a channel window.

    The fit is done on the net spectrum (spectrum minus scaled background)
    with the propagated uncertainties.
    """
    _, net, variance = subtract(spectrum, background)
    lo, hi = window
    ch = spectrum.channels
    mask = (ch >= lo) & (ch <= hi)
    x, y = ch[mask].astype(float), net[mask]
    y_err = np.sqrt(np.maximum(variance[mask], 1.0))
    p0 = [y.max() - y.min(), x[np.argmax(y)], (hi - lo) / 8.0, y.min(), 0.0]
    params, cov = curve_fit(_peak_model, x, y, p0=p0, sigma=y_err,
                            absolute_sigma=True, maxfev=20000)
    chi2 = float(np.sum(((y - _peak_model(x, *params)) / y_err) ** 2))
    return PeakFit(energy, float(params[1]), float(np.sqrt(cov[1, 1])), abs(float(params[2])),
                   (lo, hi), tuple(params), spectrum.name, x, y, y_err,
                   chi2, len(x) - len(params))


def _fit_area(x, y, y_err):
    """Gaussian + linear background fit; returns (area, area_err, params)."""
    p0 = [y.max() - y.min(), x[np.argmax(y)], (x[-1] - x[0]) / 8.0, y.min(), 0.0]
    params, cov = curve_fit(_peak_model, x, y, p0=p0, sigma=y_err,
                            absolute_sigma=True, maxfev=20000)
    amplitude, sigma = params[0], abs(params[2])
    k = np.sqrt(2.0 * np.pi)
    area = amplitude * sigma * k
    # d(area) = k (sigma d(amplitude) + amplitude d(sigma))
    grad = np.array([sigma * k, amplitude * k * np.sign(params[2])])
    sub = cov[np.ix_([0, 2], [0, 2])]
    return float(area), float(np.sqrt(grad @ sub @ grad)), params


@dataclass(frozen=True)
class Calibration:
    """Linear energy calibration E = a0 + a1 * channel (keV)."""

    a0: float
    a1: float

    def energy(self, channel):
        return self.a0 + self.a1 * np.asarray(channel, dtype=float)

    def channel(self, energy):
        return (np.asarray(energy, dtype=float) - self.a0) / self.a1

    def residuals(self, fits) -> np.ndarray:
        """Known minus calibrated energy of each peak (keV)."""
        return np.array([f.energy - float(self.energy(f.centroid)) for f in fits])


def calibrate(spectrum: MeasuredSpectrum, peaks,
              background: MeasuredSpectrum | None = None) -> tuple[Calibration, list[PeakFit]]:
    """Linear calibration from a list of peaks.

    Each peak is (energy, (low, high)) or (energy, (low, high), other),
    where ``other`` is a MeasuredSpectrum taken in the same session, for
    lines that are not in ``spectrum`` (e.g. 835 keV from a Mn-54 run).
    The same background is subtracted from every spectrum. The straight
    line is fitted with weights 1/sigma(centroid).
    """
    fits = []
    for peak in peaks:
        energy, window, *rest = peak
        source = rest[0] if rest else spectrum
        if source is not spectrum:
            check_settings(spectrum, source)
        fits.append(fit_peak(source, energy, window, background))
    if len(fits) < 2:
        raise ValueError("at least two calibration peaks are needed")
    centroids = np.array([f.centroid for f in fits])
    errors = np.array([f.centroid_err for f in fits])
    energies = np.array([f.energy for f in fits])
    a1, a0 = np.polyfit(centroids, energies, 1, w=1.0 / errors)
    return Calibration(float(a0), float(a1)), fits


# --- processed spectrum -----------------------------------------------------

@dataclass(frozen=True, eq=False)
class ProcessedSpectrum:
    """Calibrated, background-subtracted spectrum on the detector channels."""

    name: str
    source: str
    setup: str
    calibration: Calibration
    live_time: float
    edges: np.ndarray       # keV, channel boundaries
    counts: np.ndarray      # measured counts
    background: np.ndarray  # background counts scaled to the same live time
    net: np.ndarray
    net_err: np.ndarray
    peaks: tuple[PeakFit, ...] = ()
    normalization: tuple[float, float] | None = None
    activity: float | None = None      # Bq at the start of the acquisition
    activity_err: float | None = None
    decays: float | None = None        # source decays during the live time

    @property
    def energy(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def bin_width(self) -> np.ndarray:
        return np.diff(self.edges)

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = "\n".join([
            f"measurement: {self.name}",
            f"source: {self.source}",
            f"setup: {self.setup}",
            f"live time (s): {self.live_time}",
            f"calibration: E = {self.calibration.a0:.5f} + {self.calibration.a1:.6f} * channel (keV)",
            "calibration peaks (keV): " + ", ".join(
                f"{p.energy:g} [{p.spectrum}]" for p in self.peaks),
            "background scaled by the live-time ratio; net_err includes both terms",
            "e_low,e_high,energy,counts,background,net,net_err",
        ])
        data = np.column_stack([self.edges[:-1], self.edges[1:], self.energy,
                                self.counts, self.background, self.net, self.net_err])
        np.savetxt(path, data, delimiter=",", header=header,
                   fmt=["%.4f", "%.4f", "%.4f", "%d", "%.4f", "%.4f", "%.4f"])
        return path


def process_measurement(name: str | Path) -> ProcessedSpectrum:
    """Calibrate and subtract the background of a configured measurement."""
    path = Path(name)
    if not path.exists():
        path = MEASUREMENTS_DIR / f"{name}.toml"
    with open(path, "rb") as f:
        cfg = tomllib.load(f)

    spectrum = read_spectrum(RAW_DIR / cfg["spectrum"])
    background = read_spectrum(RAW_DIR / cfg["background"]) if "background" in cfg else None

    others: dict[str, MeasuredSpectrum] = {}
    peaks = []
    for p in cfg["calibration"]:
        if "spectrum" in p and p["spectrum"] != cfg["spectrum"]:
            if p["spectrum"] not in others:
                others[p["spectrum"]] = read_spectrum(RAW_DIR / p["spectrum"])
            peaks.append((p["energy"], tuple(p["window"]), others[p["spectrum"]]))
        else:
            peaks.append((p["energy"], tuple(p["window"])))
    calibration, fits = calibrate(spectrum, peaks, background)

    activity = activity_err = decays = None
    if "activity" in cfg:
        activity, activity_err, decays = _activity_at(cfg["activity"], cfg["source"], spectrum)

    counts = spectrum.counts
    scaled_background, net, variance = subtract(spectrum, background)
    channel_edges = spectrum.channel_edges
    norm = tuple(cfg["normalization"]) if "normalization" in cfg else None
    return ProcessedSpectrum(
        name=path.stem,
        source=cfg["source"],
        setup=cfg["setup"],
        calibration=calibration,
        live_time=spectrum.live_time,
        edges=calibration.energy(channel_edges),
        counts=counts,
        background=scaled_background,
        net=net,
        net_err=np.sqrt(np.maximum(variance, 1.0)),
        peaks=tuple(fits),
        normalization=norm,
        activity=activity,
        activity_err=activity_err,
        decays=decays,
    )


def _activity_at(cfg: dict, nuclide: str, spectrum: MeasuredSpectrum):
    """Activity (Bq) at the start of the acquisition and decays in the live time.

    The reference activity is propagated with A(t) = A_ref exp(-lambda (t - t_ref)),
    which also works when the reference date is after the measurement. The
    number of decays uses the mean activity over the real time, scaled to the
    live time.
    """
    from .sources import load_source

    half_life = load_source(nuclide).half_life
    if half_life is None:
        raise ValueError(f"no half-life available for {nuclide}")
    lam = np.log(2.0) / half_life

    if spectrum.start is None:
        raise ValueError(f"{spectrum.name}: no start time, cannot correct for decay")
    reference = datetime.fromisoformat(str(cfg["reference_date"]))
    dt = (spectrum.start - reference).total_seconds()
    factor = np.exp(-lam * dt)
    activity = 1e3 * cfg["value"] * factor  # kBq -> Bq
    activity_err = 1e3 * cfg.get("uncertainty", 0.0) * factor

    x = lam * spectrum.real_time
    mean_factor = -np.expm1(-x) / x if x > 0 else 1.0
    decays = activity * mean_factor * spectrum.live_time
    return float(activity), float(activity_err), float(decays)


# --- comparison with simulation ---------------------------------------------

@dataclass(frozen=True, eq=False)
class Comparison:
    measured: ProcessedSpectrum
    simulated: np.ndarray          # scaled to the measurement
    simulated_err: np.ndarray
    components: dict[str, np.ndarray]
    scale: float
    normalization: str = "window"
    scale_err: float = 0.0

    @property
    def residuals(self) -> np.ndarray:
        """(measured - simulated) / combined uncertainty, per bin."""
        sigma = np.sqrt(self.measured.net_err**2 + self.simulated_err**2)
        return (self.measured.net - self.simulated) / sigma

    def chi2(self, e_min: float, e_max: float) -> tuple[float, int]:
        """Chi-square and number of bins between e_min and e_max (keV)."""
        e = self.measured.energy
        mask = (e >= e_min) & (e <= e_max)
        return float(np.sum(self.residuals[mask] ** 2)), int(mask.sum())

    def to_csv(self, path: str | Path) -> Path:
        """Measured and simulated counts on the measurement bins."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m = self.measured
        names = list(self.components)
        header = "\n".join([
            f"measurement: {m.name}",
            f"source: {m.source}",
            f"normalization: {self.normalization} (scale {self.scale:.6g})",
            "e_low,e_high,energy,measured_net,measured_err,simulated,simulated_err,"
            + ",".join(f"sim_{n}" for n in names),
        ])
        columns = [m.edges[:-1], m.edges[1:], m.energy, m.net, m.net_err,
                   self.simulated, self.simulated_err] + [self.components[n] for n in names]
        np.savetxt(path, np.column_stack(columns), delimiter=",", header=header, fmt="%.6g")
        return path


def compare(measured: ProcessedSpectrum, result, normalization: str = "absolute",
            window=None, activity=None, peak=None, seed: int = 0) -> Comparison:
    """Put a simulation on the energy bins of a measurement.

    The simulated deposits are broadened with the detector resolution and
    histogrammed on the measured bins, then scaled in one of three ways:

    * ``"absolute"``: number of source decays in the measurement (from the
      activity in the measurement file, or ``activity`` in Bq at the start
      of the acquisition) divided by the number of simulated decays;
    * ``"window"``: equal net counts inside ``window`` (keV), by default
      the normalization window of the measurement;
    * ``"peak"``: equal photopeak areas. The same Gaussian + linear
      background model is fitted, in the same channel window, to the
      measured net spectrum and to the simulation. ``peak`` is the line
      energy (keV); by default the calibration peak at the most intense
      gamma line of the source.
    """
    smeared = result.smeared(seed)
    edges = measured.edges
    raw, _ = np.histogram(smeared, bins=edges)
    raw_components = {name: np.histogram(smeared[mask], bins=edges)[0]
                      for name, mask in result.components().items()}

    scale_err = 0.0
    if normalization == "absolute":
        if activity is not None:
            decays = activity * measured.live_time
        elif measured.decays is not None:
            decays = measured.decays
        else:
            raise ValueError("absolute normalization needs the source activity")
        scale = decays / result.decays
    elif normalization == "window":
        window = window or measured.normalization
        if window is None:
            raise ValueError("give a normalization window or the source activity")
        e = measured.energy
        mask = (e >= window[0]) & (e <= window[1])
        scale = measured.net[mask].sum() / raw[mask].sum()
    elif normalization == "peak":
        fit = _normalization_peak(measured, result, peak)
        lo, hi = fit.window
        channels = measured.calibration.channel(measured.energy)
        mask = (channels >= lo) & (channels <= hi)
        a_meas, s_meas, _ = _fit_area(channels[mask], measured.net[mask],
                                      measured.net_err[mask])
        y_sim = raw[mask].astype(float)
        a_sim, s_sim, _ = _fit_area(channels[mask], y_sim, np.sqrt(np.maximum(y_sim, 1.0)))
        scale = a_meas / a_sim
        scale_err = scale * np.hypot(s_meas / a_meas, s_sim / a_sim)
    else:
        raise ValueError("normalization must be 'absolute', 'window' or 'peak'")

    return Comparison(
        measured=measured,
        simulated=scale * raw,
        simulated_err=scale * np.sqrt(raw),
        components={k: scale * v for k, v in raw_components.items()},
        scale=float(scale),
        normalization=normalization,
        scale_err=float(scale_err),
    )


def _normalization_peak(measured: ProcessedSpectrum, result, energy=None) -> PeakFit:
    """Calibration peak used for the photopeak normalization."""
    if energy is None:
        source = result.source
        gammas = np.array(source.kind) == "g"
        energy = float(source.energy[gammas][np.argmax(source.intensity[gammas])])
    for fit in measured.peaks:
        if abs(fit.energy - energy) < 1.0:
            return fit
    raise ValueError(f"no calibration peak at {energy:g} keV in {measured.name}; "
                     "add it to the calibration list or pass peak=")
