"""Speed of ALBEDO against the Geant4 benchmark app, and their agreement.

Three subcommands:

run
    Times Cs-137 in nai2x2_747E with the same number of histories for
    ALBEDO (scripts/simulate.py, as in production: transport plus .npz and
    .csv), albedo_g4 --physics albedo and albedo_g4 --physics full, with
    all the cores and with one. Each run goes through /usr/bin/time -v
    (wall, CPU, peak RSS) and is appended to results/benchmark/timing_runs.csv.

    - ALBEDO is single threaded: with T threads it runs as T processes of
      N/T histories each (seeds seed*1000 + k), wall time from the first
      launch to the last exit, RAM the sum of the peaks.
    - Geant4 writes its CSV ntuple (--output, as in production). With
      --no-ntuple-threads the Geant4 cases are repeated without output,
      which measures what the ntuple costs.
    - Transport time: ALBEDO prints it (simulate.py); Geant4 writes it in
      run.txt (RunAction timer, from BeginOfRun to EndOfRun on the master,
      ntuple write included). Initialization (geometry, physics tables,
      Python imports, file writing for ALBEDO) is the rest of the wall time.
    - Repetitions are interleaved, so a drift of the machine spreads over
      all engines. The run refuses to start if the 1-minute load average
      is above 1 (--force to override).

summary
    Mean +- standard deviation over repetitions, written to
    results/benchmark/timing.csv (also done at the end of run).

agreement
    ALBEDO against Geant4 with the same physics, from the existing 3e8
    runs: continuum difference per region, chi2/ndof of the continuum
    (40-560 keV, same residual as compare_runs.py) and photopeak
    difference; written to results/benchmark/agreement.csv.

Example
-------
    python scripts/benchmark_timing.py run --n 1e8 --reps 3 --threads 24 1
    python scripts/benchmark_timing.py agreement
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmark"
TMP = OUT / "tmp"
RUNS = OUT / "timing_runs.csv"
G4_BINARY = ROOT / "benchmark" / "geant4" / "build" / "albedo_g4"
G4_SETUP = ROOT / "benchmark" / "geant4" / "setup_nai2x2_747E.txt"
G4_ENV = "g4"

FIELDS = ["engine", "threads", "histories", "ntuple", "rep", "wall_s", "user_s", "sys_s",
          "max_rss_mb", "transport_s", "init_s"]


def time_v(path):
    """Wall, user, sys (s) and peak RSS (MB) from a /usr/bin/time -v report."""
    text = Path(path).read_text()
    clock = re.search(r"Elapsed \(wall clock\) time .*: (\S+)", text).group(1)
    wall = 0.0
    for part in clock.split(":"):
        wall = 60.0 * wall + float(part)
    user = float(re.search(r"User time \(seconds\): (\S+)", text).group(1))
    system = float(re.search(r"System time \(seconds\): (\S+)", text).group(1))
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text).group(1)) / 1024
    return wall, user, system, rss


def conda_prefix(env):
    out = subprocess.run(["conda", "run", "-n", env, "bash", "-c", "echo $CONDA_PREFIX"],
                         capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def run_albedo(n, threads, seed, python):
    """T processes of N/T histories; returns a timing row (without engine/rep)."""
    tag = f"albedo_{threads}"
    procs = []
    start = time.perf_counter()
    for k in range(threads):
        n_k = n // threads + (k < n % threads)
        report = TMP / f"{tag}_{k}.time"
        cmd = ["/usr/bin/time", "-v", "-o", str(report), str(python), "scripts/simulate.py",
               "Cs-137", "-n", str(n_k), "--setup", "nai2x2_747E",
               "--seed", str(seed * 1000 + k if threads > 1 else seed),
               "--name", f"benchmark/tmp/{tag}_{k}"]
        log = open(TMP / f"{tag}_{k}.log", "w")
        procs.append((subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        if p.wait() != 0:
            raise RuntimeError(f"ALBEDO process failed, see {log.name}")
        log.close()
    wall = time.perf_counter() - start

    user = system = rss = 0.0
    transport = []
    for k in range(threads):
        _, u, s, r = time_v(TMP / f"{tag}_{k}.time")
        user, system, rss = user + u, system + s, rss + r
        line = (TMP / f"{tag}_{k}.log").read_text()
        transport.append(float(re.search(r"photons in ([\d.]+) s", line).group(1)))
    return {"wall_s": wall, "user_s": user, "sys_s": system, "max_rss_mb": rss,
            "transport_s": max(transport), "init_s": wall - max(transport)}


def run_geant4(physics, n, threads, seed, ntuple):
    out = TMP / f"g4{physics}_{threads}"
    report = TMP / f"g4{physics}_{threads}.time"
    cmd = ["conda", "run", "-n", G4_ENV, "--no-capture-output",
           "/usr/bin/time", "-v", "-o", str(report), str(G4_BINARY),
           "--setup", str(G4_SETUP), "--physics", physics, "--histories", str(n),
           "--seed", str(seed), "--threads", str(threads)]
    if ntuple:
        cmd += ["--output", str(out)]
    with open(TMP / f"g4{physics}_{threads}.log", "w") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    wall, user, system, rss = time_v(report)
    row = {"wall_s": wall, "user_s": user, "sys_s": system, "max_rss_mb": rss,
           "transport_s": "", "init_s": ""}
    if ntuple:
        info = dict(line.split(" ", 1) for line in (out / "run.txt").read_text().splitlines())
        transport = float(info["wall_time_s"])
        row.update(transport_s=transport, init_s=wall - transport)
        shutil.rmtree(out)
    return row


def check_load(force):
    load = os.getloadavg()[0]
    print(f"load average (1 min): {load:.2f}")
    top = subprocess.run(["ps", "-eo", "pcpu,rss,comm", "--sort=-pcpu"],
                         capture_output=True, text=True).stdout.splitlines()[:6]
    print("\n".join("  " + line for line in top))
    if load > 1.0 and not force:
        raise SystemExit("the machine is busy; wait or use --force")


def append(row):
    new = not RUNS.exists()
    with open(RUNS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    check_load(args.force)
    python = conda_prefix("albedo") / "bin" / "python"
    n = int(args.n)

    cases = []
    for t in args.threads:
        cases.append(("albedo", t, n, "yes"))
        cases += [("geant4-albedo", t, n, "yes"), ("geant4-full", t, n, "yes")]
        if t in args.no_ntuple_threads:
            cases += [("geant4-albedo", t, n, "no"), ("geant4-full", t, n, "no")]
    for t, extra in zip(args.threads, args.albedo_n or []):
        if extra:
            cases.append(("albedo", t, int(extra), "yes"))

    for rep in range(1, args.reps + 1):
        for engine, t, histories, ntuple in cases:
            if engine == "albedo":
                row = run_albedo(histories, t, args.seed, python)
            else:
                row = run_geant4(engine.split("-")[1], histories, t, args.seed, ntuple == "yes")
            row = {"engine": engine, "threads": t, "histories": histories, "ntuple": ntuple,
                   "rep": rep, **row}
            append(row)
            print(f"rep {rep}  {engine:<14s} {t:>2d} threads  {histories:.2e}  ntuple {ntuple:<3s}  "
                  f"wall {row['wall_s']:8.1f} s  RSS {row['max_rss_mb']:7.0f} MB", flush=True)
    shutil.rmtree(TMP)
    summary(args)


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def summary(args):
    with open(RUNS) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["engine"], int(r["threads"]), int(r["histories"]), r["ntuple"]), []).append(r)

    albedo_wall = {}
    for (engine, t, n, _), rs in groups.items():
        if engine == "albedo":
            albedo_wall[t, n] = mean_std([r["wall_s"] for r in rs])

    out = []
    for (engine, t, n, ntuple), rs in groups.items():
        wall, dwall = mean_std([r["wall_s"] for r in rs])
        rate = [n / float(r["wall_s"]) for r in rs]
        rate_m, rate_s = mean_std(rate)
        cpu, dcpu = mean_std([float(r["user_s"]) + float(r["sys_s"]) for r in rs])
        rss, drss = mean_std([r["max_rss_mb"] for r in rs])
        row = {"engine": engine, "threads": t, "histories": n, "ntuple": ntuple, "reps": len(rs),
               "wall_s": f"{wall:.2f}", "wall_s_std": f"{dwall:.2f}",
               "histories_per_s": f"{rate_m:.4g}", "histories_per_s_std": f"{rate_s:.2g}",
               "cpu_s": f"{cpu:.1f}", "cpu_s_std": f"{dcpu:.1f}",
               "max_rss_mb": f"{rss:.0f}", "max_rss_mb_std": f"{drss:.0f}"}
        for key in ("init_s", "transport_s"):
            values = [r[key] for r in rs if r[key] != ""]
            m, s = mean_std(values) if values else (np.nan, np.nan)
            row[key], row[f"{key}_std"] = f"{m:.2f}", f"{s:.2f}"
        ref = albedo_wall.get((t, n))
        if ref:
            ratio = wall / ref[0]
            err = ratio * np.hypot(dwall / wall, ref[1] / ref[0])
            row["time_over_albedo"], row["time_over_albedo_std"] = f"{ratio:.3g}", f"{err:.2g}"
        else:
            row["time_over_albedo"] = row["time_over_albedo_std"] = ""
        out.append(row)
    out.sort(key=lambda r: (-r["threads"], r["histories"], r["engine"], r["ntuple"] == "no"))

    path = OUT / "timing.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("written:", path)
    for r in out:
        print(f"  {r['engine']:<14s} {r['threads']:>2d} thr {r['histories']:.1e} ntuple {r['ntuple']:<3s} "
              f"wall {r['wall_s']:>8s} +- {r['wall_s_std']:<6s} {r['histories_per_s']:>9s}/s  "
              f"RSS {r['max_rss_mb']:>5s} MB  init {r['init_s']:>6s}  x{r['time_over_albedo']}")


def agreement(args):
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_runs import read_csv, region_stats
    from albedo import load_simulation

    base = "Cs-137_nai2x2_747E_d105_3e8_seed1"
    ref_cols, n_ref = read_csv(ROOT / "results" / f"{base}.csv")
    new_cols, n_new = read_csv(ROOT / "results" / "geant4" / f"{base}_g4albedo.csv")
    energy, ref, new = new_cols["energy"], ref_cols["smeared"], new_cols["smeared"]
    k = n_new / n_ref

    rows = []
    for lo, hi in ((40, 150), (150, 300), (300, 470), (470, 560), (40, 560), (600, 720)):
        chi2, ratio, err = region_stats(energy, new, ref, k, lo, hi)
        quantity = "photopeak region" if lo == 600 else ("continuum" if (lo, hi) == (40, 560) else "region")
        rows.append({"quantity": quantity, "e_low_kev": lo, "e_high_kev": hi,
                     "geant4_over_albedo": f"{ratio:.4f}", "error": f"{err:.4f}",
                     "difference_percent": f"{100 * (ratio - 1):.2f}",
                     "chi2_ndof": f"{chi2:.2f}"})

    # Full-energy events (deposited = emitted = 661.66 keV), not broadened.
    peak = []
    for path in (ROOT / "results" / f"{base}.npz",
                 ROOT / "results" / "geant4" / f"{base}_g4albedo.npz"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = load_simulation(path)
        full = (np.abs(r.emitted - 661.6553) < 1e-3) & (np.abs(r.deposited - r.emitted) < 0.01)
        peak.append((full.sum(), r.n_histories))
    (a, na), (g, ng) = peak
    ratio = (g / ng) / (a / na)
    err = ratio * np.sqrt(1 / a + 1 / g)
    rows.append({"quantity": "full-energy events 661.66 keV", "e_low_kev": "", "e_high_kev": "",
                 "geant4_over_albedo": f"{ratio:.4f}", "error": f"{err:.4f}",
                 "difference_percent": f"{100 * (ratio - 1):.2f}", "chi2_ndof": ""})

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "agreement.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"ALBEDO ({n_ref:.1e}) vs Geant4 albedo mode ({n_new:.1e}), smeared, 2 keV bins")
    for r in rows:
        print(f"  {r['quantity']:<30s} {str(r['e_low_kev']):>4s}-{str(r['e_high_kev']):<4s} "
              f"{r['geant4_over_albedo']} +- {r['error']}  ({r['difference_percent']:>6s} %)  "
              f"chi2/ndof {r['chi2_ndof']}")
    print("written:", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="time the three engines")
    p.add_argument("--n", type=float, default=1e8, help="histories per run (default 1e8)")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--threads", type=int, nargs="+", default=[24, 1])
    p.add_argument("--no-ntuple-threads", type=int, nargs="*", default=[24],
                   help="thread counts at which Geant4 is also timed without output (default 24)")
    p.add_argument("--albedo-n", type=float, nargs="*",
                   help="extra ALBEDO histories per thread count, 0 for none (e.g. 2e9 0)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--force", action="store_true", help="run even if the machine is busy")
    sub.add_parser("summary", help="rebuild timing.csv from timing_runs.csv")
    sub.add_parser("agreement", help="ALBEDO vs Geant4 albedo mode, 3e8 runs")
    args = parser.parse_args()
    {"run": run, "summary": summary, "agreement": agreement}[args.command](args)


if __name__ == "__main__":
    main()
