"""single_star_sn_ejecta: the supernova of one single star (GALSF_RESOLVEDISM_STELLAR_TABLES with GALSF_FB_MECHANICAL).

One core-collapse star at a grid point of the stellar tables sits at the centre of a lattice of 8^3 gas cells of 1 Msun at
rest. In the event run it dies half a step before the last step, so its supernova is the last step's; in the twin run it
dies three steps after the end. The final snapshots differ by the supernova alone (TimeBetSnapshot is 15 steps: an output
scheduled at TimeMax would be written before the last step's feedback and replace the one at the end of the run). Checked against the table file, read
here with h5py (ejecta of element k = the supernova table's plus the lifetime wind total, as a fraction of their sum plus
the remnant mass, times the star's mass at death; the rule of the table reader, src/galaxy_sf/stellar_evolution_tables.h):
the gas gains the ejecta mass and their metal mass (C to Zn), the star keeps the remnant mass, the total mass is
conserved, the gas gains 1e51 erg of heat and no kinetic energy (the default thermal supernova of a star at rest), and
single_star_events.txt has one supernova row with these numbers. The tables are installed with
scripts/get_stella_tables.sh; set STELLA_TABLES_PREFIX if they are not in its default place."""
from os import chdir, environ, getcwd
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pytest

from gizmo.test import (build_and_run_test, run_test, default_mpi_ranks, default_omp_threads, assert_final_time,
                        problem_output_dir)

TEST_NAME = "single_star_sn_ejecta"
TEST_DIR = Path(__file__).parent
REPO = TEST_DIR.parent.parent
REM_CCSN, E_SN = 2, 1.0e51
UNIT_ENERGY = 1.989e33 * 1.0e10                          # erg per code energy (Msun, km/s)
YR_PER_CODE_TIME = (3.085678e18 / 1.0e5) / 3.155e7       # SECONDS_PER_YEAR of src/declarations/constants.h
STEP = 2.5e-4 / 16                                       # MaxSizeTimestep 1.6e-5 on the power-of-two timeline of TimeMax 2.5e-4
ELEM_C = 2                                               # H, He, C, ... Zn: C to Zn are the metals


def tables_file():
    pin = re.search(r"^PIN=([0-9a-f]{40})", (REPO / "scripts" / "get_stella_tables.sh").read_text(), re.M).group(1)
    f = Path(environ.get("STELLA_TABLES_PREFIX", Path.home() / ".stella-tables" / pin[:7])) / "stellar_tables_unified.hdf5"
    if not f.is_file():
        pytest.fail(f"no stellar tables at {f}: install them with scripts/get_stella_tables.sh or set STELLA_TABLES_PREFIX")
    return f


def ccsn_star(tab):
    """a core-collapse grid star near 15 Msun at Z = 0.002: drawn mass, metallicity, death age [yr], element ejecta for its mass"""
    with h5py.File(tab, "r") as f:
        logZ, logM, rem = f["log_Z"][:], f["log_M_init"][:], f["remnant_type"][:]
        iz = int(np.argmin(np.abs(logZ - np.log10(0.002))))
        ok = np.nonzero(rem[iz] == REM_CCSN)[0]
        im = int(ok[np.argmin(np.abs(logM[ok] - np.log10(15.0)))])
        age = float(f["t_PMS"][iz, im]) + float(f["lifetime_yr"][iz, im])
        ej = np.maximum(f["elem_ej_SN_mass"][iz, im].astype(float), 0.0)
        mrem = max(float(f["remnant_mass"][iz, im]), 0.0)
    with h5py.File(tab.parent / "stellar_wind_cumulative.hdf5", "r") as f:
        ej = ej + np.maximum(f["elem_ej_wind_total"][iz, im].astype(float), 0.0)
    m = float(10.0 ** logM[im])
    return m, float(10.0 ** logZ[iz]), age, ej / (ej.sum() + mrem) * m


def final_gas_and_star(outdir):
    snap = sorted(Path(outdir).glob("snapshot_*.hdf5"))[-1]
    assert_final_time(str(snap), TEST_NAME)
    with h5py.File(snap, "r") as f:
        g, s = f["PartType0"], f["PartType4"]
        o = np.argsort(g["ParticleIDs"][:])
        gas = {k: g[k][:][o] for k in ("Coordinates", "Masses", "Velocities", "InternalEnergy", "Metallicity")}
        star = {k: s[k][:] for k in ("Masses", "SingleStarEventBits")}
    if gas["Metallicity"].ndim > 1: gas["Metallicity"] = gas["Metallicity"][:, 0]
    return gas, star


def test_single_star_sn_ejecta():
    tab = tables_file()
    sys.path.insert(0, str(TEST_DIR))
    from make_single_star_sn_ejecta_ics import make_single_star_sn_ejecta_ics
    m, z, age, y = ccsn_star(tab)
    t_end = 16 * STEP
    make_single_star_sn_ejecta_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), m, z, t_end - 0.5 * STEP - age / YR_PER_CODE_TIME)
    make_single_star_sn_ejecta_ics(str(TEST_DIR / f"{TEST_NAME}_twin_ics.hdf5"), m, z, t_end + 3 * STEP - age / YR_PER_CODE_TIME)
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
    assert np.array_equal(ev["Coordinates"], tw["Coordinates"]), "the gas moved differently in the two runs before the supernova"

    mej, mz = float(y.sum()), float(y[ELEM_C:].sum())
    dm = float((ev["Masses"] - tw["Masses"]).sum())
    dmz = float((ev["Masses"] * ev["Metallicity"] - tw["Masses"] * tw["Metallicity"]).sum())
    heat = float((ev["Masses"] * ev["InternalEnergy"] - tw["Masses"] * tw["InternalEnergy"]).sum()) * UNIT_ENERGY
    kin = 0.5 * float((ev["Masses"] * (ev["Velocities"] ** 2).sum(1) - tw["Masses"] * (tw["Velocities"] ** 2).sum(1)).sum()) * UNIT_ENERGY
    print(f"star {m:.4g} Msun, Z {z:.4g}: table ejecta {mej:.10g} Msun (metals {mz:.6g}), remnant {m - mej:.10g}; gas gained {dm:.10g} Msun "
          f"(metals {dmz:.6g}), star after {float(sev['Masses'][0]):.10g} (twin {float(stw['Masses'][0]):.10g}); heat {heat:.10e} erg, kinetic {kin:.3e} erg")
    # mass: the ejecta leave the star and arrive in the gas; wrong if the ejecta were not the table's for the mass at death
    assert abs(dm - mej) <= 1e-10 * mej, f"gas gained {dm} Msun, table ejecta {mej}"
    assert abs(float(sev["Masses"][0]) - (m - mej)) <= 1e-10 * m, f"star after the supernova {float(sev['Masses'][0])} Msun, table remnant {m - mej}"
    assert float(stw["Masses"][0]) == m, "the twin's star lost mass"
    assert abs(dm + float(sev["Masses"][0]) - m) <= 1e-12 * m, "gas plus star mass is not conserved"
    assert abs(dmz - mz) <= 1e-8 * mz, f"gas gained {dmz} Msun of metals, table ejecta carry {mz}"
    # energy: 1e51 erg as heat and no kinetic energy (no radial momentum; the star is at rest, so no mixing term)
    assert abs(heat - E_SN) <= 1e-8 * E_SN, f"heat given to the gas {heat:.10e} erg, not 1e51"
    assert abs(kin) <= 1e-6 * E_SN, f"kinetic energy of the gas changed by {kin:.3e} erg: the supernova is not thermal"
    # the star's state and its row
    assert int(sev["SingleStarEventBits"][0]) == 1 and int(stw["SingleStarEventBits"][0]) == 0, "SingleStarEventBits: supernova done 1, twin alive 0"
    rows = [ln.split() for ln in (Path(problem_output_dir(TEST_NAME)) / "single_star_events.txt").read_text().split("\n") if ln.strip() and not ln.startswith("#")]
    assert len(rows) == 1, f"single_star_events.txt: {len(rows)} rows, one supernova expected"
    r = rows[0]
    assert abs(float(r[0]) - t_end) <= 1e-12 and int(r[1]) == 1001 and int(r[4]) == 1 and int(r[5]) == REM_CCSN, f"row {r}"
    assert abs(float(r[8]) - mej) <= 1e-10 * mej and abs(float(r[9]) - (m - mej)) <= 1e-10 * m and float(r[10]) == E_SN, f"row {r}"
    twin_rows = [ln for ln in (Path(problem_output_dir(TEST_NAME, f"{TEST_NAME}_twin")) / "single_star_events.txt").read_text().split("\n") if ln.strip() and not ln.startswith("#")]
    assert not twin_rows, f"the twin's star has rows: {twin_rows}"
