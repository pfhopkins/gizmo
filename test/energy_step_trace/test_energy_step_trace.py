"""energy_step_trace: energy_step_trace.txt (OUTPUT_ENERGY_STEP_TRACE) closes the energy budget of a hot spot in a periodic box.

A periodic 16^3 lattice of gas at rest with a Gaussian hot spot (no gravity), run for 2 Myr with MaxSizeTimestep below the Courant step,
so every step ends with every cell at the same time and the trace writes a line per step. Each set-up runs at the step dt and at dt/2
(2 ranks x 2 threads). The residual R(t) = (E_tot(t) - E_tot(0)) - (booked(t) - booked(0)) is recomputed from the trace's energy columns.
Checked:
1. one line per step; the trace's derived columns (E_tot, dE_tot, booked, residual_cum, E_scale) equal the recomputation;
2. adiabatic: nothing is booked and R is the time-integration error of the kick-drift-kick scheme, second order:
   max|R|(dt/2) / max|R|(dt) <= 0.35 (0.25 expected; a first-order error gives 0.5, an energy source the trace misses 1);
3. operator-split cooling (COOLING, COOLING_OPERATOR_SPLIT) radiates about 12% of the energy: the cooling row books at least 100 times
   the residual, and R stays second order, i.e. the cooling the cells lose is booked in full."""
import re
from os import chdir
from pathlib import Path

import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, default_omp_threads, run_test

TEST_NAME = "energy_step_trace"
TEST_DIR = Path(__file__).parent
CONFIGS = {"adiabatic": "Config.sh", "cooling": "Config_cooling.sh"}
DT = {"dt": "1.6e-5", "dt2": "8e-6"}  # top bins TimeMax/128 and TimeMax/256
Q_SECOND = 0.35    # largest ratio of the residual at dt/2 to that at dt for a second-order scheme
BOOKED = 100.0     # the cooling row must be this many times the residual, so that a missing row would be seen
CONSIST = 1e-12    # derived columns against the recomputation, relative to E_scale (written with 17 digits)
FLUX = {"E_cool_erg"}  # flux rows of the trace; every other *_erg column is a state row


@pytest.fixture(scope="module")
def runs():
    ic = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic.exists():
        from make_energy_step_trace_ics import make_energy_step_trace_ics
        make_energy_step_trace_ics(str(ic))
    out = {}
    for arm, config in CONFIGS.items():
        build_gizmo_for_test(TEST_NAME, default_omp_threads(), config_file=config)
        for tag, dt in DT.items():
            chdir(f"test/{TEST_NAME}/")
            try:
                run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), param_overrides={"MaxSizeTimestep": dt, "OutputDir": f"output_{arm}_{tag}"},
                         log_suffix=f"_{arm}_{tag}")
                out[arm, tag] = dict(dir=TEST_DIR / f"output_{arm}_{tag}", log=TEST_DIR / f"test_{TEST_NAME}_{arm}_{tag}.out")
            except RuntimeError as e:  # the run stopped: the tests that use it fail on it (trace), not a fixture error
                out[arm, tag] = dict(stopped=str(e))
            finally:
                chdir("../../")
    return out


def trace(run):
    """columns of the trace by name; the calling test fails if the run stopped"""
    if "stopped" in run:
        m = re.search(r"status (-?\d+)", run["stopped"])
        assert False, f"RUN STOPPED: GIZMO exited {m.group(1) if m else '?'}\n" + run["stopped"][-3000:]
    lines = (run["dir"] / "energy_step_trace.txt").read_text().splitlines()
    head = [l for l in lines if l.startswith("# step ")]
    assert len(head) == 1, f"TRACE HEADER: {len(head)} header lines"
    names = head[0][2:].split()
    rows = np.array([[float(x) for x in l.split()] for l in lines if l and not l.startswith("#")])
    assert names[:8] == ["step", "time", "E_tot_erg", "dE_tot_erg", "booked_erg", "residual_erg", "residual_cum_erg", "E_scale_erg"], f"TRACE HEADER: {names}"
    assert rows.ndim == 2 and rows.shape[1] == len(names), "TRACE ROW LENGTH differs from the header"
    return {n: rows[:, i] for i, n in enumerate(names)}, names


def budget(c, names):
    """E_tot and booked from the energy columns, the residual R, E_scale"""
    erg = [n for n in names[8:] if n.endswith("_erg")]
    E = sum(c[n] for n in erg if n not in FLUX)
    B = sum((c[n] for n in erg if n in FLUX), np.zeros(len(E)))
    return E, B, (E - E[0]) - (B - B[0]), sum(abs(c[n][0]) for n in erg if n not in FLUX)


@pytest.mark.parametrize("arm", list(CONFIGS))
def test_one_line_per_step(runs, arm):
    c, names = trace(runs[arm, "dt"])
    E, B, R, scale = budget(c, names)
    steps = runs[arm, "dt"]["log"].read_text(errors="replace").count("\nSync-Point ")  # one before the loop, one per step
    dev = max(np.max(np.abs(c["E_tot_erg"] - E)), np.max(np.abs(c["dE_tot_erg"][1:] - np.diff(E))), np.max(np.abs(c["booked_erg"][1:] - np.diff(B))),
              np.max(np.abs(c["residual_cum_erg"] - R)), np.max(np.abs(c["E_scale_erg"] - scale))) / scale
    print(f"RESULT lines {arm}: {len(E)} lines, {steps} Sync-Point lines, energy columns {names[8:]}; largest |derived - recomputed| / E_scale {dev:.1e}")
    assert steps > 100 and len(E) == steps, f"LINES DIFFER FROM STEPS: {len(E)} lines, {steps} Sync-Point lines"
    assert dev <= CONSIST, f"DERIVED COLUMNS DIFFER: {dev:.2e} of E_scale"


@pytest.mark.parametrize("arm", list(CONFIGS))
def test_residual_second_order(runs, arm):
    res = {}
    for tag in DT:
        c, names = trace(runs[arm, tag])
        E, B, R, scale = budget(c, names)
        res[tag] = (np.max(np.abs(R)) / scale, np.max(np.abs(B)) / scale)
    q = res["dt2"][0] / res["dt"][0] if res["dt"][0] > 0 else float("inf")
    print(f"RESULT {arm}: max|R| / E_scale {res['dt'][0]:.3e} at dt, {res['dt2'][0]:.3e} at dt/2, ratio {q:.3f} (bar {Q_SECOND}); "
          f"max|booked| / E_scale {res['dt'][1]:.3e}, {res['dt2'][1]:.3e}")
    assert q <= Q_SECOND, f"RESIDUAL NOT CONVERGING: ratio {q:.3f} > {Q_SECOND}"
    if arm == "cooling":
        assert all(b >= BOOKED * r for r, b in res.values()), f"SET-UP: the booked cooling is not {BOOKED:g} times the residual: {res}"
