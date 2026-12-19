"""fb_after_closing_kick: the order of a supernova deposit and the hydro pass (GALSF_FB_AFTER_CLOSING_KICK), and the wake-up of the
cells it heats (GALSF_RESOLVEDISM_FB_WAKES_RECEIVERS with WAKEUP_GENERIC_FROM_OWN_TIMESTEP).

One core-collapse single star from the stellar tables (near 15 Msun, Z = 0.002) dies in a periodic box of 8^3 gas cells of 1 Msun
at rest (pure thermal supernova of 1e51 erg, no gravity). Both runs use the same build.

Run 1, every particle on one step: the star dies half a step before the end of step 16; the snapshot is taken an eighth of a step
later, after step 17's opening kick and before any later hydro pass. The forces the snapshot holds are those that opening kick used.
- They are the pressure forces of the gas as the supernova left it: the receivers (the cells that gained ejecta) are pushed outward,
  the largest at least 1e-2 of (gamma-1) u_max / dx, and the forces on the gas sum to zero (1e-6 of sum m|a|). Without the repeated
  hydro pass they are those of the uniform gas before the deposit, zero to round-off.
- The repeated pass applies no second metal exchange: every cell's metal mass is its own before the deposit plus its share of the
  ejecta mass times the ejecta's metal fraction (1e-9 of the largest share), and the cells without ejecta keep the metallicity of the
  gas (1e-12). The star moves at 374 km/s, so its ejecta give the receivers a velocity shear and the turbulent diffusion of that pass
  is not zero.

Run 2, the star on steps of 15.6 kyr (MaxStellarTimestep) and the gas on steps four times longer: the supernova (at the end of star
step 6) reaches gas in the middle of its step. Just after it, every receiver must be on a step no longer than twice the Courant step
of its heated state, CourantFac (m/rho)^(1/3) / c_s. Without the wake-up from its own step a strongly heated receiver is put on its
source's step, some thirty Courant steps.

The tables are installed with scripts/get_stella_tables.sh; set STELLA_TABLES_PREFIX if they are not in its default place."""
from os import chdir, environ, getcwd
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, run_test, default_mpi_ranks, default_omp_threads

TEST_NAME = "fb_after_closing_kick"
TEST_DIR = Path(__file__).parent
REPO = TEST_DIR.parent.parent
REM_CCSN, GAMMA, COURANT, DX = 2, 5.0 / 3.0, 0.4, 20.0 / 8
YR_PER_CODE_TIME = (3.085678e18 / 1.0e5) / 3.155e7      # SECONDS_PER_YEAR of src/declarations/constants.h
STEP_1 = 5.0e-4 / 32                                    # run 1: MaxSizeTimestep on the timeline of TimeMax 5e-4
STEP_2 = 0.128 / 8                                      # run 2: the star's step on the timeline of TimeMax 0.128
V_STAR = np.array([300.0, -200.0, 100.0])               # km/s, run 1


def tables_file():
    pin = re.search(r"^PIN=([0-9a-f]{40})", (REPO / "scripts" / "get_stella_tables.sh").read_text(), re.M).group(1)
    f = Path(environ.get("STELLA_TABLES_PREFIX", Path.home() / ".stella-tables" / pin[:7])) / "stellar_tables_unified.hdf5"
    if not f.is_file():
        pytest.fail(f"no stellar tables at {f}: install them with scripts/get_stella_tables.sh or set STELLA_TABLES_PREFIX")
    return f


def ccsn_star(tab):
    """a core-collapse grid star near 15 Msun at Z = 0.002: drawn mass, metallicity, death age [yr]"""
    with h5py.File(tab, "r") as f:
        logZ, logM, rem = f["log_Z"][:], f["log_M_init"][:], f["remnant_type"][:]
        iz = int(np.argmin(np.abs(logZ - np.log10(0.002))))
        ok = np.nonzero(rem[iz] == REM_CCSN)[0]
        im = int(ok[np.argmin(np.abs(logM[ok] - np.log10(15.0)))])
        age = float(f["t_PMS"][iz, im]) + float(f["lifetime_yr"][iz, im])
    return float(10.0 ** logM[im]), float(10.0 ** logZ[iz]), age


def snapshot_at(outdir, t):
    for s in sorted(Path(outdir).glob("snapshot_*.hdf5")):
        with h5py.File(s, "r") as f:
            if abs(float(f["Header"].attrs["Time"]) - t) <= 1e-9 * t:
                g, st = f["PartType0"], f["PartType4"]
                d = {k: g[k][:] for k in ("Coordinates", "Masses", "Metallicity", "InternalEnergy", "Density", "HydroAcceleration", "TimeStep")}
                d["star"] = st["Coordinates"][0]
                if d["Metallicity"].ndim > 1: d["Metallicity"] = d["Metallicity"][:, 0]
                return d
    pytest.fail(f"no snapshot at t = {t} in {outdir}")


def test_fb_after_closing_kick():
    tab = tables_file()
    sys.path.insert(0, str(TEST_DIR))
    from make_fb_after_closing_kick_ics import make_fb_after_closing_kick_ics
    m, z, age = ccsn_star(tab)
    make_fb_after_closing_kick_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), m, z, 15.5 * STEP_1 - age / YR_PER_CODE_TIME, V_STAR)
    make_fb_after_closing_kick_ics(str(TEST_DIR / f"{TEST_NAME}_wake_ics.hdf5"), m, z, 5.5 * STEP_2 - age / YR_PER_CODE_TIME, np.zeros(3))
    over = {"StellarTablesFile": str(tab)}
    ranks, threads = default_mpi_ranks(), default_omp_threads()
    build_and_run_test(TEST_NAME, ranks, threads, param_overrides=over)
    t2 = 6 * STEP_2 + STEP_2 / 256
    cwd = getcwd(); chdir(TEST_DIR)
    try:
        run_test(TEST_NAME, ranks, threads, param_overrides={**over, "InitCondFile": f"{TEST_NAME}_wake_ics", "OutputDir": "output_wake",
                 "TimeMax": 8 * STEP_2, "TimeBetStatistics": 8 * STEP_2, "MaxSizeTimestep": 4 * STEP_2, "TimeOfFirstSnapshot": t2,
                 "MaxStellarTimestep": 1.05 * STEP_2 * YR_PER_CODE_TIME}, log_suffix="_wake")
    finally:
        chdir(cwd)

    # run 1: the forces of the next opening kick, and the metals
    g = snapshot_at(TEST_DIR / "output", 16 * STEP_1 + STEP_1 / 8)
    mass, Z, a = g["Masses"], g["Metallicity"], g["HydroAcceleration"]
    dm = mass - 1.0
    recv = dm > 1e-12
    r = g["Coordinates"] - g["star"]; r -= 20.0 * np.round(r / 20.0)
    a_r = (a * (r / np.linalg.norm(r, axis=1)[:, None])).sum(1)
    a_scale = (GAMMA - 1) * float(g["InternalEnergy"][recv].max()) / DX
    net = float(np.linalg.norm((mass[:, None] * a).sum(0))) / float((mass * np.linalg.norm(a, axis=1)).sum())
    z0 = float(np.median(Z[~recv]))
    z_ej = float((mass * Z - z0).sum() / dm.sum())
    resid = np.abs(mass * Z - z0 - dm * z_ej)
    share = float((dm * z_ej).max())
    print(f"run 1: {int(recv.sum())} receivers; their largest hydro acceleration {float(np.abs(a[recv]).max()):.4e} = "
          f"{float(np.linalg.norm(a[recv], axis=1).max()) / a_scale:.3e} of (gamma-1) u_max / dx; sum m a_r over them {float((mass * a_r)[recv].sum()):.4e}; "
          f"net force / sum m|a| {net:.2e}; ejecta metal fraction {z_ej:.6g}, largest cell residual of the metal mass {float(resid.max()) / share:.2e} of the "
          f"largest share; spread of Z without ejecta {float(np.ptp(Z[~recv])) / z0:.2e}")
    assert recv.sum() >= 8, "the supernova of step 16 reached the gas"
    assert float(np.linalg.norm(a[recv], axis=1).max()) >= 1e-2 * a_scale, "the forces after the supernova step are those of the gas before the deposit"
    assert float((mass * a_r)[recv].sum()) > 0, "the receivers are not pushed outward"
    assert net <= 1e-6, f"the hydro forces on the gas do not sum to zero: {net}"
    assert float(resid.max()) <= 1e-9 * share, f"a cell's metal mass is not its own plus its ejecta share: {float(resid.max()) / share} of the largest share"
    assert float(np.ptp(Z[~recv])) <= 1e-12 * z0, "cells without ejecta changed their metallicity"

    # run 2: the step of each receiver against the Courant step of its heated state
    g = snapshot_at(TEST_DIR / "output_wake", t2)
    recv = g["Masses"] - 1.0 > 1e-12
    cs = np.sqrt(GAMMA * (GAMMA - 1) * g["InternalEnergy"])
    dt_c = COURANT * (g["Masses"] / g["Density"]) ** (1 / 3) / cs
    ratio = g["TimeStep"] / dt_c
    print(f"run 2: {int(recv.sum())} receivers, steps {np.unique(g['TimeStep'][recv])} (star step {STEP_2}), Courant steps "
          f"{float(dt_c[recv].min()):.3e} to {float(dt_c[recv].max()):.3e}; largest step / Courant step {float(ratio[recv].max()):.3f}")
    assert recv.sum() >= 8, "the supernova of star step 6 reached the gas"
    assert float(ratio[recv].max()) <= 2.0, f"a heated receiver stays on a step {float(ratio[recv].max()):.2f} times its Courant step"
