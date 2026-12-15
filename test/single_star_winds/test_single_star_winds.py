"""single_star_winds: one delivery of stellar wind of one single star (GALSF_RESOLVEDISM_WINDS).

A massive star at a grid point of the stellar tables, in mid-life, sits at rest off the centre of a lattice of 8^3 gas cells of
1 Msun at rest. Its initial mass is its birth mass less the table's cumulative wind at the last step but one, so it owes wind in the
last step alone; in the twin run the same star is marked dead (SingleStarEventBits 1), so it has no wind, and the final snapshots
differ by one delivery. Checked against the table files, read here with h5py: the gas gains the table's wind mass of the step; its metal
share is that of the table's wind since the star's last delivery (SingleStarLastWindLogAge of the initial conditions); the kicks add
up to dM x the table's wind speed in length and, with the star, to zero as vectors; kinetic energy plus heat of the gas grow by
1/2 dM v^2. The tables are installed with scripts/get_stella_tables.sh; set STELLA_TABLES_PREFIX if they are not in its default place."""
from os import chdir, environ, getcwd
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pytest

from gizmo.test import (build_and_run_test, run_test, default_mpi_ranks, default_omp_threads, assert_final_time,
                        problem_output_dir)

TEST_NAME = "single_star_winds"
TEST_DIR = Path(__file__).parent
REPO = TEST_DIR.parent.parent
YR_PER_CODE_TIME = (3.085678e18 / 1.0e5) / 3.155e7       # SECONDS_PER_YEAR of src/declarations/constants.h
STEP = 2.5e-4 / 16                                       # MaxSizeTimestep 1.6e-5 on the power-of-two timeline of TimeMax 2.5e-4: 15 yr
ELEM_C = 2                                               # H, He, C, ... Zn: C to Zn are the metals


def tables_file():
    pin = re.search(r"^PIN=([0-9a-f]{40})", (REPO / "scripts" / "get_stella_tables.sh").read_text(), re.M).group(1)
    f = Path(environ.get("STELLA_TABLES_PREFIX", Path.home() / ".stella-tables" / pin[:7])) / "stellar_tables_unified.hdf5"
    if not f.is_file():
        pytest.fail(f"no stellar tables at {f}: install them with scripts/get_stella_tables.sh or set STELLA_TABLES_PREFIX")
    return f


def wind_star(tab, t_back):
    """a star of the grid near 40 Msun at Z = 0.006, read at the middle (in log age) of a grid step at about half its life: drawn mass,
    metallicity, age [yr], log10 of an earlier table age, wind returned t_back years before, wind of the step, element masses since the earlier age, speed"""
    with h5py.File(tab, "r") as f:
        logZ, logM, la, life = f["log_Z"][:], f["log_M_init"][:], f["log_age_yr"][:], f["lifetime_yr"][:]
        iz, im = int(np.argmin(np.abs(logZ - np.log10(0.006)))), int(np.argmin(np.abs(logM - np.log10(40.0))))
        ia = int(np.searchsorted(la, np.log10(0.5 * life[iz, im])))
        tpms, v = float(f["t_PMS"][iz, im]), 0.5 * float(f["v_wind"][iz, im, ia] + f["v_wind"][iz, im, ia + 1].astype(float))
    with h5py.File(tab.parent / "stellar_wind_cumulative.hdf5", "r") as f:
        cum = f["elem_ej_wind_cumulative"][iz, im].astype(float)
    at = lambda x: np.array([np.interp(x, la, cum[:, k]) for k in range(cum.shape[1])])      # linear in log age between the grid ages
    now, early = 0.5 * (la[ia] + la[ia + 1]), float(la[ia - 10]); t = 10.0 ** now
    before = float(at(np.log10(t - t_back)).sum())
    return float(10.0 ** logM[im]), float(10.0 ** logZ[iz]), tpms + t, early, before, float(at(now).sum()) - before, at(now) - at(early), v


def tpms_of(tab, m, z):
    with h5py.File(tab, "r") as f:
        return float(f["t_PMS"][int(np.argmin(np.abs(f["log_Z"][:] - np.log10(z)))), int(np.argmin(np.abs(f["log_M_init"][:] - np.log10(m))))])


def final_gas_and_star(outdir):
    snap = sorted(Path(outdir).glob("snapshot_*.hdf5"))[-1]
    assert_final_time(str(snap), TEST_NAME)
    with h5py.File(snap, "r") as f:
        g, s = f["PartType0"], f["PartType4"]
        o = np.argsort(g["ParticleIDs"][:])
        gas = {k: g[k][:][o] for k in ("Coordinates", "Masses", "Velocities", "InternalEnergy", "Metallicity")}
        star = {k: s[k][:] for k in ("Masses", "Velocities", "SingleStarBirthMass", "SingleStarLastWindLogAge")}
    if gas["Metallicity"].ndim > 1: gas["Metallicity"] = gas["Metallicity"][:, 0]
    return gas, star


def test_single_star_winds():
    tab = tables_file()
    sys.path.insert(0, str(TEST_DIR))
    from make_single_star_winds_ics import make_single_star_winds_ics
    m, z, age, early, before, mej, y, v_w = wind_star(tab, STEP * YR_PER_CODE_TIME)
    t_end = 16 * STEP
    make_single_star_winds_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), m, z, t_end - age / YR_PER_CODE_TIME, m - before, early, 0)
    make_single_star_winds_ics(str(TEST_DIR / f"{TEST_NAME}_twin_ics.hdf5"), m, z, t_end - age / YR_PER_CODE_TIME, m - before, early, 1)
    over = {"StellarTablesFile": str(tab)}
    ranks, threads = default_mpi_ranks(), default_omp_threads()
    build_and_run_test(TEST_NAME, ranks, threads, params_name=f"{TEST_NAME}_twin", param_overrides=over)
    cwd = getcwd(); chdir(TEST_DIR)
    try:
        run_test(TEST_NAME, ranks, threads, param_overrides=over)   # the same build, the event run
    finally:
        chdir(cwd)
    ev, sev = final_gas_and_star(problem_output_dir(TEST_NAME))
    tw, stw = final_gas_and_star(problem_output_dir(TEST_NAME, f"{TEST_NAME}_twin"))
    assert np.array_equal(ev["Coordinates"], tw["Coordinates"]), "the gas moved differently in the two runs before the delivery"

    assert y.min() >= 0 and y.sum() > mej > 1e-6, f"set-up: wind of the interval {y.sum()}, of the step {mej} Msun"
    mz = float(y[ELEM_C:].sum() / y.sum()) * mej
    dm = float((ev["Masses"] - tw["Masses"]).sum())
    dmz = float((ev["Masses"] * ev["Metallicity"] - tw["Masses"] * tw["Metallicity"]).sum())
    dp = ev["Masses"][:, None] * ev["Velocities"] - tw["Masses"][:, None] * tw["Velocities"]
    kick = dp - (ev["Masses"] - tw["Masses"])[:, None] * stw["Velocities"][0]     # less the momentum the mass brings from the star's own motion
    p_ej = mej * v_w
    p_abs = float(np.sqrt((kick ** 2).sum(1)).sum())
    p_net = float(np.abs(dp.sum(0) + sev["Masses"][0] * sev["Velocities"][0] - stw["Masses"][0] * stw["Velocities"][0]).max())
    heat = float((ev["Masses"] * ev["InternalEnergy"] - tw["Masses"] * tw["InternalEnergy"]).sum())
    kin = 0.5 * float((ev["Masses"] * (ev["Velocities"] ** 2).sum(1) - tw["Masses"] * (tw["Velocities"] ** 2).sum(1)).sum())
    e_ej = 0.5 * mej * v_w ** 2
    print(f"star {m:.4g} Msun, Z {z:.4g}, {before:.6g} Msun of wind returned before: wind of the step {mej:.8g} Msun (metals {mz:.6g}) at {v_w:.6g} km/s; gas gained {dm:.8g} Msun "
          f"(metals {dmz:.6g}), star after {float(sev['Masses'][0]):.12g}; sum of the kicks {p_abs:.8g} of {p_ej:.8g} Msun km/s, net with the star {p_net:.2e}; "
          f"kinetic {kin:.8g} + heat {heat:.8g} of {e_ej:.8g} Msun (km/s)^2")
    # mass: the table's wind of the step leaves the star and arrives in the gas
    assert float(stw["Masses"][0]) == m - before, "the twin's star lost mass"
    assert abs(dm - mej) <= 1e-6 * mej, f"gas gained {dm} Msun, table wind {mej}"
    assert abs(dm + float(sev["Masses"][0]) - float(stw["Masses"][0])) <= 1e-12 * m, "gas plus star mass is not conserved"
    assert abs(dmz - mz) <= 1e-6 * mz, f"gas gained {dmz} Msun of metals, the table's wind carries {mz}"
    # momentum: all of dM v reaches the gas, balanced over the directions
    assert abs(p_abs - p_ej) <= 1e-6 * p_ej, f"the kicks of the cells add up to {p_abs} Msun km/s, the wind carries {p_ej}"
    assert p_net <= 1e-6 * p_ej, f"net momentum of gas and star changed by {p_net} Msun km/s"
    # energy: what the cells do not gain as kinetic energy is heat
    assert kin > 0 and heat > 0 and abs(kin + heat - e_ej) <= 1e-6 * e_ej, f"kinetic {kin} + heat {heat}, the wind carries {e_ej} Msun (km/s)^2"
    # the star's record: the wind is returned up to now
    assert float(sev["SingleStarBirthMass"][0]) == m and abs(10.0 ** (float(sev["SingleStarLastWindLogAge"][0]) - np.log10(age - tpms_of(tab, m, z))) - 1) <= 1e-9, "wind age of the star after the delivery"
