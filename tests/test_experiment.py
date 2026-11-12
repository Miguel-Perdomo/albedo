import numpy as np
import pytest

from albedo.experiment import (Calibration, MeasuredSpectrum, calibrate, compare, fit_peak,
                               process_measurement, read_mca, read_spectrum, read_txt,
                               subtract)

RAW = "experimental/raw/"


def synthetic(peaks, n_channels=1024, background=5.0, seed=0, name="synthetic"):
    """Spectrum with Gaussian peaks (centroid, sigma, area) on a flat background."""
    ch = np.arange(1, n_channels + 1)
    mean = np.full(n_channels, background)
    for c, s, a in peaks:
        mean += a / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((ch - c) / s) ** 2)
    counts = np.random.default_rng(seed).poisson(mean).astype(float)
    return MeasuredSpectrum(name, counts, 3600.0, 3650.0)


def test_read_txt():
    from albedo.experiment import RAW_DIR
    s = read_txt(RAW_DIR / "CsI1x5_ST6us_700V_1h_G120_Cs137-100mm_2.txt")
    assert len(s.counts) == 1024
    assert s.live_time == 3600.0
    assert s.real_time == pytest.approx(3675.680)
    assert s.counts.sum() == 64288  # "Total counts" in the header
    assert s.start.date().isoformat() == "2025-08-23"
    assert s.channels[0] == 1


MCA = """<<PMCA SPECTRUM>>
TAG - live_data
DESCRIPTION -
GAIN - 2
THRESHOLD - 0
LIVE_MODE - 0
PRESET_TIME - 1200
LIVE_TIME - 1195.5
REAL_TIME - 1200.0
START_TIME - 11/06/2026 13:40:12
SERIAL_NUMBER - 12345
<<CALIBRATION>>
LABEL - Channel
<<DATA>>
0
3
10
7
<<END>>
<<DP5 CONFIGURATION>>
GAIN=5.500;    Total Gain (analog * fine)
HVSE=1000;    HV Set
TPEA=3.200;    Peaking Time
TFLA=0.100;    Flat Top Width
<<DP5 CONFIGURATION END>>
"""


def test_read_pmca_mca(tmp_path):
    path = tmp_path / "Cs-137_test.mca"
    path.write_text(MCA)
    s = read_spectrum(path)
    assert list(s.counts) == [0, 3, 10, 7]
    assert list(s.channels) == [0, 1, 2, 3]
    assert s.channel_edges[0] == -0.5
    assert s.live_time == 1195.5 and s.real_time == 1200.0
    assert s.start.isoformat() == "2026-11-06T13:40:12"
    assert s.settings == {"GAIN": "5.500", "HVSE": "1000", "TPEA": "3.200", "TFLA": "0.100"}


def test_subtract_keeps_negative_counts_and_warns_on_settings():
    a = MeasuredSpectrum("a", np.array([0.0, 4.0]), 100.0, 100.0, settings={"GAIN": "5.5"})
    b = MeasuredSpectrum("b", np.array([2.0, 2.0]), 200.0, 200.0, settings={"GAIN": "6.0"})
    with pytest.warns(UserWarning, match="GAIN"):
        scaled, net, var = subtract(a, b)
    assert list(net) == [-1.0, 3.0]
    assert list(var) == [0.5, 4.5]


def test_calibration_with_peak_from_another_spectrum():
    true = Calibration(a0=-5.0, a1=0.9)
    c1, c2, c3 = (true.channel(e) for e in (32.94, 661.657, 834.848))
    cs = synthetic([(c1, 5.0, 30_000), (c2, 25.0, 60_000)], seed=1, name="cs")
    mn = synthetic([(c3, 28.0, 60_000)], seed=2, name="mn")
    cal, fits = calibrate(cs, [(32.94, (c1 - 15, c1 + 15)), (661.657, (c2 - 70, c2 + 70)),
                               (834.848, (c3 - 80, c3 + 80), mn)])
    assert [f.spectrum for f in fits] == ["cs", "cs", "mn"]
    assert cal.a1 == pytest.approx(true.a1, rel=5e-3)
    assert np.all(np.abs(cal.residuals(fits)) < 2.0)


def test_fit_peak_recovers_centroid():
    s = synthetic([(500.0, 25.0, 50_000)])
    fit = fit_peak(s, 662.0, (420, 580))
    assert fit.centroid == pytest.approx(500.0, abs=3 * fit.centroid_err)
    assert fit.sigma == pytest.approx(25.0, rel=0.05)


def test_calibration_recovers_line():
    true = Calibration(a0=3.0, a1=1.07)
    peaks = [(32.94, true.channel(32.94)), (661.657, true.channel(661.657))]
    s = synthetic([(c, 5.0 if c < 100 else 28.0, 40_000) for _, c in peaks])
    cal, _ = calibrate(s, [(32.94, (15, 45)), (661.657, (560, 680))])
    assert cal.a1 == pytest.approx(true.a1, rel=5e-3)
    assert cal.a0 == pytest.approx(true.a0, abs=1.0)
    assert cal.channel(cal.energy(123.4)) == pytest.approx(123.4)


def test_process_measurement():
    m = process_measurement("cs137_2025-08-23")
    assert len(m.edges) == len(m.counts) + 1
    assert np.all(np.diff(m.edges) > 0)
    # Background scaled by the live-time ratio 3600 / 7200
    assert m.background.sum() == pytest.approx(0.5 * 3658)
    assert np.allclose(m.net, m.counts - m.background)
    # Calibration close to the one obtained by hand in the analysis notebook
    assert m.calibration.a1 == pytest.approx(1.07, abs=0.01)
    peak = m.peaks[-1]
    assert m.calibration.energy(peak.centroid) == pytest.approx(661.657, abs=0.5)


def test_csv_roundtrip(tmp_path):
    m = process_measurement("cs137_2025-08-23")
    path = m.to_csv(tmp_path / "out.csv")
    data = np.loadtxt(path, delimiter=",")
    assert data.shape == (len(m.counts), 7)
    assert np.allclose(data[:, 3], m.counts)
    assert np.allclose(data[:, 5], m.net, atol=1e-3)


def test_compare_normalization():
    from albedo import simulate
    m = process_measurement("cs137_2025-08-23")
    r = simulate(m.setup, m.source, 1_000_000, seed=1)
    c = compare(m, r, "window")
    lo, hi = m.normalization
    sel = (m.energy >= lo) & (m.energy <= hi)
    assert c.simulated[sel].sum() == pytest.approx(m.net[sel].sum())
    total = sum(c.components.values())
    assert np.allclose(total, c.simulated)
    chi2, n = c.chi2(lo, hi)
    assert n == sel.sum() and chi2 >= 0.0


def test_activity_is_decay_corrected():
    m = process_measurement("cs137_2025-08-23")
    # Reference 2026-07-21 is ~332 days after the measurement: the activity
    # at the measurement is larger by exp(lambda dt), about 2 %.
    assert m.activity == pytest.approx(22.1e3 * 1.0212, rel=2e-3)
    assert m.decays == pytest.approx(m.activity * m.live_time, rel=1e-4)


def test_absolute_normalization():
    from albedo import simulate
    m = process_measurement("cs137_2025-08-23")
    r = simulate(m.setup, m.source, 200_000, seed=1)
    c = compare(m, r, "absolute")
    assert c.scale == pytest.approx(m.decays / r.decays)


def test_comparison_csv(tmp_path):
    from albedo import simulate
    m = process_measurement("cs137_2025-08-23")
    c = compare(m, simulate(m.setup, m.source, 200_000, seed=1), "absolute")
    data = np.loadtxt(c.to_csv(tmp_path / "cmp.csv"), delimiter=",")
    assert data.shape[0] == len(m.counts)
    assert np.allclose(data[:, 5], c.simulated, rtol=1e-5)


def test_peak_normalization_matches_photopeak_area():
    from albedo import load_setup, load_source, simulate
    m = process_measurement("cs137_2025-08-23")
    result = simulate(load_setup("csi_747E"), load_source("Cs-137"), 3_000_000, seed=1)
    c = compare(m, result, "peak")
    assert c.normalization == "peak"
    assert 0 < c.scale_err < 0.5 * c.scale   # ~430 simulated counts in the peak
    # After scaling, the simulated photopeak region holds about the measured counts
    e = m.energy
    sel = (e > 620) & (e < 700)
    assert c.simulated[sel].sum() == pytest.approx(m.net[sel].sum(), rel=0.15)
