"""Cs-137 of 2026-12-01 and of 2026-11-06 against ALBEDO, each with its own calibration.

For each session the spectrum is processed as in process_measurement.py
(background of the same day scaled by the live time, linear calibration
with the Ba K X-rays and the 661.657 keV peak of the spectrum itself).
Then, as in normalize_peak.py, ALBEDO is scaled to the measured
photopeak area (Gaussian plus line, 610-715 keV) and compared region by
region; the backscatter peak of both is fitted with a Gaussian plus line
in 150-240 keV.

Also prints the Mn-54 photopeak channel of both days (gain drift) and the
count rate of the Ba-133 run with its dead time estimated from a
non-paralyzable model (the DP5 did not measure it there).

Writes
    experimental/processed/cs137_nai2x2_747E_d105mm_2026-12-01.csv
    figures/checks/cs137_2026-12-01_calibration_2pt.{pdf,png}
    figures/checks/cs137_2026-12-01_vs_albedo{,_log}.{pdf,png}
    figures/checks/cs137_2026-12-01_and_2026-11-06_vs_albedo{,_log}.{pdf,png}

Example
-------
    python scripts/compare_cs137_sessions.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from albedo import plotting
from albedo.experiment import (PROCESSED_DIR, RAW_DIR, _peak_model, fit_peak,
                               process_measurement, read_mca)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_peak import density, fit_area, gauss_line, read_csv, region_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TODAY, BEFORE = "cs137_nai2x2_747E_d105mm_2026-12-01", "cs137_nai2x2_747E_d105mm_2026-11-06"
LABELS = {TODAY: "2026-12-01", BEFORE: "2026-11-06"}
ALBEDO = ROOT / "results/Cs-137_nai2x2_747E_d105_3e8_seed1.csv"
PEAK = (610.0, 715.0)
BACKSCATTER = (150.0, 240.0)
REGIONS = [(40, 150), (150, 300), (300, 470), (470, 560), (600, 720)]
RATIO_BIN = 10.0
E_MAX = 750.0
FILES = "{}_nai2x2_747E/{}_1200s{}_NaI2x2_campo_01993411_1000V_Gain8_tp3.2_FTW0.10_barril.mca"


def raw(date, what):
    return read_mca(RAW_DIR / FILES.format(date, what, "" if what == "Fondo" else "_d105mm"))


def centroid(cols, column, error_column=None):
    """Backscatter centroid (keV) and its error, Gaussian plus line."""
    e, y, dy = density(cols, column, error_column)
    sel = (e >= BACKSCATTER[0]) & (e <= BACKSCATTER[1])
    x, yy, dd = e[sel], y[sel], dy[sel]
    p, cov = curve_fit(gauss_line, x, yy, p0=[yy.max() - yy.min(), x[np.argmax(yy)], 15.0, yy.min(), 0.0],
                       sigma=dd, absolute_sigma=True, maxfev=20000)
    return p[1], np.sqrt(cov[1, 1])


def process(name):
    m = process_measurement(name)
    cal = m.calibration
    print(f"\n{LABELS[name]}: live time {m.live_time:g} s")
    print(f"  {'E (keV)':>8s} {'centroid (ch)':>17s} {'sigma (ch)':>11s} {'sigma (keV)':>11s} {'chi2/ndof':>10s}")
    for p in m.peaks:
        print(f"  {p.energy:8.3f} {p.centroid:9.3f} +- {p.centroid_err:5.3f} {p.sigma:11.2f} "
              f"{p.sigma * cal.a1:11.2f} {p.chi2:6.1f}/{p.ndof}")
    # Two points: the straight line goes through both; errors from the centroids.
    (p1, p2) = m.peaks
    b = (p2.energy - p1.energy) / (p2.centroid - p1.centroid)
    db = b * np.hypot(p1.centroid_err, p2.centroid_err) / (p2.centroid - p1.centroid)
    da = np.hypot(p1.centroid_err * b, p1.centroid * db)
    print(f"  E = a + b * channel: a = {cal.a0:.3f} +- {da:.3f} keV, b = {cal.a1:.5f} +- {db:.5f} keV/ch")
    return m


def calibration_figure(m):
    plotting.use_style(font_size=12)
    fig = plt.figure(figsize=plotting.cm(24, 11), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(3, 1))
    for k, p in enumerate(m.peaks):
        ax = fig.add_subplot(grid[0, k])
        ar = fig.add_subplot(grid[1, k], sharex=ax)
        model = _peak_model(p.x, *p.params)
        fine = np.linspace(p.x[0], p.x[-1], 400)
        ax.errorbar(p.x, p.y / 1e3, p.y_err / 1e3, fmt="o", ms=2.5, color="black", lw=0.8, label="net")
        ax.plot(fine, _peak_model(fine, *p.params) / 1e3, color=plotting.COLORS["red"],
                label=f"centroid {p.centroid:.2f} $\\pm$ {p.centroid_err:.2f}")
        ax.set_title(f"{p.energy:g} keV", fontsize="medium")
        ax.set_ylabel(r"Counts $(\times 10^3)$")
        ax.legend(fontsize="x-small")
        ar.errorbar(p.x, (p.y - model) / p.y_err, 1.0, fmt="o", ms=2.5, color="black", lw=0.8)
        ar.axhline(0.0, color=plotting.COLORS["gray"], lw=0.8)
        ar.set_ylabel(r"$\Delta/\sigma$")
        ar.set_xlabel("Channel")
        plt.setp(ax.get_xticklabels(), visible=False)
    ax = fig.add_subplot(grid[:, 2])
    ch = np.array([p.centroid for p in m.peaks])
    line = np.linspace(0, 1024, 2)
    ax.plot(line, m.calibration.energy(line), color=plotting.COLORS["red"],
            label=f"$E = {m.calibration.a0:.2f} + {m.calibration.a1:.4f}\\,c$")
    ax.plot(ch, [p.energy for p in m.peaks], "o", color="black")
    ax.set_xlabel("Channel")
    ax.set_ylabel(r"$E\,(\mathrm{keV})$")
    ax.legend(fontsize="x-small", title=LABELS[m.name], title_fontsize="x-small")
    for path in plotting.save(fig, "cs137_2026-12-01_calibration_2pt", plotting.figures_dir() / "checks"):
        print("saved:", path)
    plt.close(fig)


def coarse_ratio(measured, simulated, scale):
    edges = np.arange(20.0, E_MAX + RATIO_BIN, RATIO_BIN)
    x, r, dr = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n_m, dn_m = region_counts(measured, "net", lo, hi, "net_err")
        n_s, dn_s = region_counts(simulated, "smeared", lo, hi)
        if n_m > 0 and n_s > 0:
            x.append(0.5 * (lo + hi))
            r.append(n_m / (scale * n_s))
            dr.append(r[-1] * np.hypot(dn_m / n_m, dn_s / n_s))
    return np.array(x), np.array(r), np.array(dr)


def comparison_figure(sessions, sim, name, log):
    """Measured (each session) and ALBEDO scaled to the first session's photopeak."""
    plotting.use_style()
    fig, (ax, ar) = plt.subplots(2, 1, sharex=True, figsize=plotting.cm(18, 15),
                                 layout="constrained", height_ratios=(3, 1.3))
    first = sessions[0]
    unit = 1e3
    styles = [("black", "o"), (plotting.COLORS["blue"], "s")]
    for s, (colour, marker) in zip(sessions, styles):
        k = first["area"] / s["area"]  # measured spectra drawn at the same photopeak area
        ax.step(s["e"], k * s["y"] / unit, where="mid", color=colour, lw=1.2,
                label=f"Measured {LABELS[s['name']]}")
        x, r, dr = coarse_ratio(s["cols"], sim["cols"], s["scale"])
        ar.errorbar(x, r, dr, fmt=marker, ms=2.5, color=colour, capsize=0, lw=0.8,
                    label=LABELS[s["name"]] if len(sessions) > 1 else None)
    ax.step(sim["e"], first["scale"] * sim["y"] / unit, where="mid", color=plotting.COLORS["red"],
            lw=1.2, label="ALBEDO")
    ax.axvspan(*PEAK, color=plotting.COLORS["gray"], alpha=0.15, lw=0)
    ax.set_ylabel(r"Counts / keV $(\times 10^{3})$")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3 * first["y"].max() / unit)
    else:
        ax.set_ylim(bottom=0)
    ax.legend(title="normalised to the photopeak area", fontsize="small", title_fontsize="small")
    ar.axhline(1.0, color="black", lw=0.8)
    ar.set_ylim(0.6, 2.0)
    ar.set_ylabel("Measured / ALBEDO")
    ar.set_xlabel(r"$E\,(\mathrm{keV})$")
    ar.set_xlim(0.0, E_MAX)
    if len(sessions) > 1:
        ar.legend(fontsize="x-small", loc="upper right", ncol=2)
    for path in plotting.save(fig, name + ("_log" if log else ""), plotting.figures_dir() / "checks"):
        print("saved:", path)
    plt.close(fig)


def mn54_and_ba133():
    print("\nMn-54 photopeak (834.8 keV), net of the same-day background, window 740-840 ch")
    for date in ("2026-11-06", "2026-12-01"):
        p = fit_peak(raw(date, "Mn-54"), 834.848, (740, 840), raw(date, "Fondo"))
        print(f"  {date}: centroid {p.centroid:.2f} +- {p.centroid_err:.2f} ch, sigma {p.sigma:.2f} ch, "
              f"chi2/ndof {p.chi2:.1f}/{p.ndof}")

    cs = raw("2026-12-01", "Cs-137")
    ba = raw("2026-12-01", "Ba-133")
    fast, slow = dp5_counts("2026-12-01", "Cs-137")
    # DP5: live = real * slow / fast. Non-paralyzable tau that reproduces it.
    m_cs, n_cs = slow / cs.real_time, fast / cs.real_time
    tau_dp5 = 1.0 / m_cs - 1.0 / n_cs
    tau_shaper = 2 * 3.2e-6 + 0.1e-6  # trapezoid length, lower bound
    m_ba = ba.counts.sum() / ba.real_time
    print(f"\nCs-137 2026-12-01: slow {slow:.0f}, fast {fast:.0f} (THFA 10.00): "
          f"DP5 dead time 1 - slow/fast = {1 - slow / fast:.4f}")
    print(f"  recorded {m_cs:.0f} /s (real time), input {n_cs:.0f} /s -> non-paralyzable tau = "
          f"{1e6 * tau_dp5:.1f} us")
    print(f"Ba-133 2026-12-01: {ba.counts.sum():.0f} counts in {ba.real_time:g} s = {m_ba:.0f} /s recorded")
    for label, tau in (("tau from the DP5 Cs-137 value", tau_dp5),
                       ("tau = 2 tp + FTW (shaper only)", tau_shaper)):
        dead = m_ba * tau
        print(f"  {label:32s} {1e6 * tau:5.1f} us: dead time {dead:.3f}, "
              f"input {m_ba / (1 - dead):.0f} /s" if dead < 1 else f"  {label}: saturated")


def dp5_counts(date, what):
    """Fast and slow counts from the DP5 status lines of a raw file."""
    path = RAW_DIR / FILES.format(date, what, "" if what == "Fondo" else "_d105mm")
    counts = {}
    for line in path.read_text(errors="replace").splitlines():
        key, _, value = line.partition(":")
        if key in ("Fast Count", "Slow Count"):
            counts[key] = float(value)
    return counts["Fast Count"], counts["Slow Count"]


def main():
    today = process(TODAY)
    out = PROCESSED_DIR / f"{TODAY}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    today.to_csv(out)
    print("written:", out)
    calibration_figure(today)

    before = process(BEFORE)
    old = PROCESSED_DIR / f"{BEFORE}.csv"
    same = np.allclose(np.loadtxt(old, delimiter=",")[:, [0, 5, 6]],
                       np.column_stack([before.edges[:-1], before.net, before.net_err]), atol=1e-3)
    print(f"{old.name}: {'identical to' if same else 'DIFFERENT from'} the reprocessed spectrum")

    sim_cols = read_csv(ALBEDO)
    e_s, y_s, dy_s = density(sim_cols, "smeared")
    a_s, da_s, *_ = fit_area(e_s, y_s, dy_s, PEAK)
    c_s, dc_s = centroid(sim_cols, "smeared")
    sim = dict(cols=sim_cols, e=e_s, y=y_s)

    sessions = []
    for name in (TODAY, BEFORE):
        cols = read_csv(PROCESSED_DIR / f"{name}.csv")
        e_m, y_m, dy_m = density(cols, "net", "net_err")
        a_m, da_m, p_m, _ = fit_area(e_m, y_m, dy_m, PEAK)
        scale = a_m / a_s
        c_m, dc_m = centroid(cols, "net", "net_err")
        ratios = []
        for lo, hi in REGIONS:
            n_m, dn_m = region_counts(cols, "net", lo, hi, "net_err")
            n_s, dn_s = region_counts(sim_cols, "smeared", lo, hi)
            r = n_m / (scale * n_s)
            ratios.append((r, r * np.hypot(dn_m / n_m, dn_s / n_s)))
        sessions.append(dict(name=name, cols=cols, e=e_m, y=y_m, area=a_m, scale=scale,
                             centroid=(c_m, dc_m), ratios=ratios, peak=p_m))

    print(f"\nALBEDO (Cs-137_nai2x2_747E_d105_3e8_seed1), normalised to each measured photopeak area")
    print(f"{'':12s} {'backscatter (keV)':>18s}" + "".join(f"{f'{lo}-{hi}':>16s}" for lo, hi in REGIONS))
    print(f"{'ALBEDO':12s} {c_s:9.2f} +- {dc_s:<5.2f}")
    for s in sessions:
        c, dc = s["centroid"]
        print(f"{LABELS[s['name']]:12s} {c:9.2f} +- {dc:<5.2f}" +
              "".join(f"{r:9.3f} +- {dr:.3f}" for r, dr in s["ratios"]))
    for s in sessions:
        p = s["peak"]
        print(f"  {LABELS[s['name']]}: photopeak {p[1]:.2f} keV, FWHM {2.3548 * abs(p[2]):.1f} keV "
              f"({100 * 2.3548 * abs(p[2]) / p[1]:.1f} %)")

    for log in (False, True):
        comparison_figure(sessions[:1], sim, "cs137_2026-12-01_vs_albedo", log)
        comparison_figure(sessions, sim, "cs137_2026-12-01_and_2026-11-06_vs_albedo", log)
    mn54_and_ba133()


if __name__ == "__main__":
    main()
