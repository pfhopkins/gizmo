#!/usr/bin/env python3
"""Convergence of the radiation solver in space, in time and in the reduced speed of light, against exact solutions.

Problems (each a test directory that holds its Config.sh, parameter file, IC generator and exact solution):
  grey      point source in a uniform grey pure absorber (test/rt_grey_source, needs RT_GREY_ABSORBER_TEST)
  envelope  star in an optically thick dusty envelope in radiative equilibrium (test/rt_dusty_envelope)

For each problem the matrix is
  space:  resolutions --res (default 16 32 64) at one fixed small step, the own step of the finest resolution;
  time:   resolution --res-time (default 16) at the own step and at --dt-factors times shorter (default 1 4 16 64);
  c_red:  resolution --res-time at the own step for each --c-red (a separate build each), where the exact answer does
          not depend on it.
Each run's errors against the exact solution are written to <out>/<problem>_runs.csv, the fitted orders
(d log err / d log dx at the fixed step, d log err / d log dt at the fixed resolution, for the error against the exact
solution and for the difference from the shortest step) to <out>/<problem>_orders.txt, and plots to
<out>/<problem>_space.png and <out>/<problem>_time.png.

Usage, from the root of the tree to measure (it builds there, as the test harness does):
  python test/rt_convergence.py grey --out <dir> [--res 16 32 64] [--res-time 32] [--dt-factors 1 4 16 64]
      [--c-red 1e-4 3e-4] [--ranks 4] [--launcher "mpirun -np {ranks}"] [--jobs 4] [--extra-flags F1 F2 ...]
      [--regime thin|mid|thick] [--analyze-only]
Run it on two trees (before and after a change) with the same arguments and compare the two CSV files.

Problems with live hydrodynamics: if a problem module sets HYDRO = True it must also define corrugation(run_dir) ->
(value, limit), a measure of how far a swept-up shell or front has departed from its smooth shape (e.g. the rms of the
front radius over directions after removing l <= 2, in units of the cell size). Once the thin-shell instability sets in,
runs at different resolutions diverge chaotically, so the tool refuses to fit orders when any run exceeds its limit
and says which. The two problems here are static (FREEZE_HYDRO) and are not affected."""

import argparse
import csv
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from glob import glob
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(mod)
    return mod


def build(test_dir, flags, out_bin, jobs):
    """build GIZMO in the repository root with the test's Config.sh plus flags (as build_gizmo_for_test does)"""
    if out_bin.exists():
        return
    cfg = open(test_dir / "Config.sh").read().splitlines()
    keep = [c for c in cfg if not any(c.split("=")[0] == f.split("=")[0] for f in flags)]
    (REPO / "Config.sh").write_text("\n".join(keep + list(flags)) + "\n")
    subprocess.run("make clean > /dev/null 2>&1; make -j%d > rt_convergence_build.log 2>&1" % jobs, shell=True, cwd=REPO)
    if not (REPO / "GIZMO").exists():
        raise RuntimeError(f"build failed for {flags}; see {REPO}/rt_convergence_build.log")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(REPO / "GIZMO"), out_bin)
    shutil.copy(REPO / "GIZMO_config.h", str(out_bin) + ".config.h")


def write_params(src, dst, overrides):
    lines, seen = [], set()
    for line in open(src):
        t = line.split()
        if t and not line.lstrip().startswith("%") and t[0] in overrides:
            lines.append(f"{t[0]}  {overrides[t[0]]}\n"); seen.add(t[0])
        else:
            lines.append(line)
    for k, v in overrides.items():
        if k not in seen:
            lines.append(f"{k}  {v}\n")
    open(dst, "w").writelines(lines)


def own_step(run_dir):
    """the run's step at the end: the median of the last Systemstep values in its stdout"""
    txt = open(run_dir / "run.out").read()
    st = [float(x) for x in re.findall(r"Systemstep: ([0-9.eE+-]+)", txt)]
    return float(np.median(st[-20:])) if st else np.nan


def run(problem, binary, ic, run_dir, overrides, ranks, launcher, analyze_only):
    run_dir.mkdir(parents=True, exist_ok=True)
    if analyze_only or (run_dir / "done").exists():
        return
    shutil.copy(binary, run_dir / "GIZMO"); shutil.copy(str(binary) + ".config.h", run_dir / "GIZMO_config.h")
    if (run_dir / "ic_000.hdf5").is_symlink() or (run_dir / "ic_000.hdf5").exists():
        (run_dir / "ic_000.hdf5").unlink()
    os.symlink(ic, run_dir / "ic_000.hdf5")
    write_params(problem.PARAMS, run_dir / "run.params", dict(problem.BASE_OVERRIDES, InitCondFile="ic_000", OutputDir="output", **overrides))
    cmd = launcher.format(ranks=ranks).split() + ["./GIZMO", "run.params", "2"]
    with open(run_dir / "run.out", "w") as out:
        rc = subprocess.run(cmd, cwd=run_dir, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1")).returncode
    (run_dir / "done").write_text(str(rc))
    for f in glob(str(run_dir / "output" / "restartfiles" / "*")):
        os.remove(f)


def fit_order(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 2:
        return np.nan
    return np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem", choices=("grey", "envelope"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--res-time", type=int, default=16)
    ap.add_argument("--dt-factors", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--c-red", type=float, nargs="+", default=[1e-4, 3e-4])
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--launcher", default="mpirun -np {ranks}")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--extra-flags", nargs="*", default=[])
    ap.add_argument("--regime", default="mid")
    ap.add_argument("--axes", nargs="+", default=["time", "space", "c_red"])
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    test_dir = REPO / "test" / {"grey": "rt_grey_source", "envelope": "rt_dusty_envelope"}[a.problem]
    problem = load_module(test_dir / "convergence_problem.py", f"{a.problem}_problem")
    problem.configure(a.regime, a.extra_flags)
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    tag = lambda c: f"cred{c:.0e}".replace("-0", "-")
    bins = {c: out / "bin" / f"{a.problem}_{tag(c)}" for c in a.c_red}
    if not a.analyze_only:
        for c in a.c_red:
            build(test_dir, problem.FLAGS + [f"RT_SPEEDOFLIGHT_REDUCTION={c}"] + a.extra_flags, bins[c], a.jobs)
    c0 = a.c_red[0]
    ics = {n: problem.make_ic(out / "ics", n) for n in sorted(set(a.res + [a.res_time]))}
    rows = []

    def do(axis, name, n, c, f=None, dt_force=None):
        d = out / "runs" / name
        ov = {}
        if c != c0 and "TimeMax" in problem.BASE_OVERRIDES:  # the problem's clock runs with the light-crossing time
            ov["TimeMax"] = f"{float(problem.BASE_OVERRIDES['TimeMax']) * c0 / c:.6g}"
            ov["TimeBetSnapshot"] = f"{float(problem.BASE_OVERRIDES['TimeBetSnapshot']) * c0 / c:.6g}"
        if dt_force is not None:
            ov["MaxSizeTimestep"] = f"{dt_force * 1.0001:.8g}"
        run(problem, bins[c], ics[n], d, ov, a.ranks, a.launcher, a.analyze_only)
        m = problem.metrics(d, c)
        m.update(axis=axis, name=name, N=n, c_red=c, dt=own_step(d), factor=f if f else 1)
        rows.append(m)
        return m

    # time axis first: its own-step run gives the own step that fixes the space axis' step
    base = do("time", f"t{a.res_time}_f1", a.res_time, c0, 1)
    dt_own = base["dt"]
    if "time" in a.axes:
        for f in a.dt_factors:
            if f != 1:
                do("time", f"t{a.res_time}_f{f}", a.res_time, c0, f, dt_own / f)
    if "space" in a.axes:
        dt_space = dt_own * a.res_time / max(a.res)
        for n in a.res:
            do("space", f"s{n}", n, c0, None, dt_space)
    if "c_red" in a.axes:
        for c in a.c_red[1:]:
            do("c_red", f"c{a.res_time}_{tag(c)}", a.res_time, c, 1)

    refused = []
    if getattr(problem, "HYDRO", False):
        for r in rows:
            v, lim = problem.corrugation(out / "runs" / r["name"])
            r["corrugation"] = v
            if v > lim:
                refused.append(f"{r['name']} (corrugation {v:.3g} > {lim:.3g})")
    keys = [k for k in rows[0] if k not in ("axis", "name", "N", "c_red", "dt", "factor")]
    with open(out / f"{a.problem}_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["axis", "name", "N", "c_red", "dt", "factor"] + keys)
        for r in rows:
            w.writerow([r["axis"], r["name"], r["N"], r["c_red"], f"{r['dt']:.6g}", r["factor"]] + [f"{r[k]:.6g}" for k in keys])

    # orders: error against the exact solution, and difference from the shortest-step run (self-convergence in dt)
    lines = [f"# {a.problem}, tree {REPO}, regime {a.regime}, extra flags {a.extra_flags}",
             "# quantity | space order (err vs dx at fixed dt) | time order (err vs dt at fixed dx) | time self-order (|q - q(dt_min)| vs dt) | values"]
    if refused:
        msg = "no orders: the shell is no longer smooth in " + ", ".join(refused) + "; choose an earlier end time"
        (out / f"{a.problem}_orders.txt").write_text(msg + "\n"); print(msg)
        return
    T = sorted([r for r in rows if r["axis"] == "time"], key=lambda r: -r["dt"])
    S = sorted([r for r in rows if r["axis"] == "space"], key=lambda r: r["N"])
    C = [r for r in rows if r["axis"] in ("c_red",)] + [base]
    for k in problem.ERROR_KEYS:
        so = fit_order([1.0 / r["N"] for r in S], [abs(r[k]) for r in S]) if len(S) > 1 else np.nan
        to = fit_order([r["dt"] for r in T], [abs(r[k]) for r in T]) if len(T) > 1 else np.nan
        tso = fit_order([r["dt"] for r in T[:-1]], [abs(r[k] - T[-1][k]) for r in T[:-1]]) if len(T) > 2 else np.nan
        vals = " ".join(f"{r['name']}={r[k]:+.4g}" for r in S + T + C[:-1])
        lines.append(f"{k:14s} | {so:+.2f} | {to:+.2f} | {tso:+.2f} | {vals}")
    (out / f"{a.problem}_orders.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for axis, R, xk, xl in (("space", S, "N", "cells per box side"), ("time", T, "dt", "timestep [code units]")):
        if len(R) < 2:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.6))
        marks = "osd^v<>pPhX*"
        for i, k in enumerate(problem.ERROR_KEYS):
            y = np.abs([r[k] for r in R])
            if np.all(np.isfinite(y)) and y.max() > 0:
                ax.loglog([r[xk] for r in R], np.maximum(y, 1e-6), marker=marks[i % len(marks)], ls="-", label=k.replace("_", " "))
        ax.set_xlabel(xl); ax.set_ylabel("absolute error")
        ax.legend(fontsize=6, frameon=False, ncol=2)
        fig.tight_layout(); fig.savefig(out / f"{a.problem}_{axis}.png", dpi=150); plt.close(fig)
    print(f"wrote {out}/{a.problem}_runs.csv, {a.problem}_orders.txt, {a.problem}_space.png, {a.problem}_time.png")


if __name__ == "__main__":
    main()
