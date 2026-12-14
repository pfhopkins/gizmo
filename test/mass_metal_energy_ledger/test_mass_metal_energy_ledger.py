"""mass_metal_energy_ledger: ledger.txt (OUTPUT_MASS_METAL_ENERGY_LEDGER) on a self-gravitating cloud of gas, type-1 and type-4 particles.

A Gaussian cloud of 4000 gas cells, 1000 type-1 and 1000 type-4 particles with random velocities, masses over 3 decades and one
metal species, run adiabatically with self-gravity for about 80 steps, 5 snapshots in double precision, 2 ranks x 2 threads.
Code units are 1e10 Msun, kpc and km/s, so the unit factors of the rows are not 1. Checked:
1. ledger.txt has the documented columns and one row per snapshot, at the snapshot's time;
2. each mass, metal-mass, kinetic and potential row equals the exact sum over the particles of the snapshot written at the same time
   (the terms formed from the double-precision snapshot arrays and added as rational numbers); E_th_erg sums the kicked internal
   energy, so it is compared with the snapshot's drifted energy only to the change of u over a half step;
3. physics: nothing creates or removes mass or metals, so those rows keep every digit; the total energy (kinetic + thermal +
   potential) is conserved to the integration error while about 7% of the gas kinetic energy is turned into heat;
4. a term that is not finite stops the run before a row is written: one type-1 particle moves at 1e160 km/s (finite), so its
   kinetic energy overflows; the run must stop with one message naming the row, the term and the particle's ID, and write no row and
   no snapshot (a stopped run is the expected outcome of this case)."""
import re
from os import chdir
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, default_mpi_ranks, default_omp_threads, parse_params, run_test

TEST_NAME = "mass_metal_energy_ledger"
TEST_DIR = Path(__file__).parent
OUT = TEST_DIR / "output"
COLUMNS = ["time", "M_gas_Msun", "M_stars_Msun", "M_other_Msun", "MZ_gas_Msun", "MZ_stars_Msun", "E_kin_erg", "E_kin_nongas_erg", "E_th_erg", "E_pot_erg"]
EXACT = 2e-15     # |row - exact sum| / sum of |terms|: the rounding of each term (up to 6 roundings), of the value read from the integer sum
                  # (2) and of the unit factor (4); measured 0 on 1 and 4 ranks, 1 and 4 threads
E_TH_DRIFT = 2e-3  # |E_th_erg - sum m u_snapshot| / sum m u_snapshot: the snapshot holds u drifted to the output time, the row the
                   # kicked u; they differ by the hydro work of up to half a step (measured 3.9e-4)
E_CONSERVED = 1e-6  # |change of the total energy| / (sum of |components| at t = 0): KDK integration error of an adiabatic run with
                    # weak self-gravity (measured 1.8e-8 on 1 and 4 ranks); a dropped or double-counted component is >= 1e-2


@pytest.fixture(scope="module")
def run():
    ic = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic.exists():
        from make_mass_metal_energy_ledger_ics import make_mass_metal_energy_ledger_ics
        make_mass_metal_energy_ledger_ics(str(ic))
    try:
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())
    except RuntimeError as e:  # the run stopped: every test fails on it (finished), not a fixture error
        return dict(stopped=str(e))
    ledger = OUT / "ledger.txt"
    return dict(snaps=sorted(OUT.glob("snapshot_*.hdf5")), lines=ledger.read_text().splitlines() if ledger.exists() else None)


def finished(run):
    """header, rows and snapshots of the run; the calling test fails if the run stopped or is incomplete"""
    if "stopped" in run:
        m = re.search(r"status (-?\d+)", run["stopped"])
        assert False, f"RUN STOPPED: GIZMO exited {m.group(1) if m else '?'}\n" + run["stopped"][-3000:]
    assert len(run["snaps"]) == 5 and run["lines"] is not None, f"RUN INCOMPLETE: {len(run['snaps'])} snapshots, ledger.txt {'present' if run['lines'] else 'missing'}"
    head = [l for l in run["lines"] if l.startswith("#")]
    rows = [l.split() for l in run["lines"] if l and not l.startswith("#")]
    return head, rows, run["snaps"]


def units():
    """code mass -> Msun and code energy -> erg, formed as the code forms them (UNIT_MASS_IN_SOLAR, UNIT_ENERGY_IN_CGS)"""
    msun = float(re.search(r"#define\s+SOLAR_MASS_CGS\s+\(([0-9.e+]+)\)", open("src/declarations/constants.h").read()).group(1))
    par = parse_params(str(TEST_DIR / f"{TEST_NAME}.params"))
    um, uv = float(par["UnitMass_in_g"]), float(par["UnitVelocity_in_cm_per_s"])
    return um / msun, um * uv * uv


def read_snapshot(path):
    with h5py.File(path, "r") as f:
        t = float(f["Header"].attrs["Time"])
        p = {ty: {k: f[f"PartType{ty}"][k][:].astype(np.float64) for k in f[f"PartType{ty}"] if k != "ParticleIDs"} for ty in (0, 1, 4)}
    for ty in (0, 4):
        p[ty]["Metallicity"] = p[ty]["Metallicity"].reshape(len(p[ty]["Masses"]), -1)[:, 0]
    return t, p


def exact_sums(p):
    """row -> (exact sum, sum of |terms|) in code units, from the snapshot arrays as rational numbers"""
    F = lambda a: [Fraction(float(x)) for x in a]
    m = {ty: F(p[ty]["Masses"]) for ty in p}
    ek = {ty: [a * sum(c * c for c in F(v)) / 2 for a, v in zip(m[ty], p[ty]["Velocities"])] for ty in p}
    terms = {"M_gas_Msun": m[0], "M_stars_Msun": m[4], "M_other_Msun": m[1],
             "MZ_gas_Msun": [a * z for a, z in zip(m[0], F(p[0]["Metallicity"]))], "MZ_stars_Msun": [a * z for a, z in zip(m[4], F(p[4]["Metallicity"]))],
             "E_kin_erg": ek[0], "E_kin_nongas_erg": ek[1] + ek[4], "E_pot_erg": [a * x / 2 for ty in p for a, x in zip(m[ty], F(p[ty]["Potential"]))]}
    return {k: (sum(v, Fraction(0)), sum((abs(x) for x in v), Fraction(0))) for k, v in terms.items()}


def test_one_row_per_snapshot(run):
    """the documented columns; one row per snapshot written, at the snapshot's time"""
    head, rows, snaps = finished(run)
    assert len(head) == 1 and head[0].split()[1:] == COLUMNS, f"LEDGER HEADER: {head}"
    times = [read_snapshot(s)[0] for s in snaps]
    print(f"RESULT rows: {len(rows)} rows, {len(snaps)} snapshots at {times}")
    assert all(len(r) == len(COLUMNS) for r in rows), "LEDGER ROW LENGTH differs from the header"
    assert [float(r[0]) for r in rows] == times, f"ROWS DIFFER FROM SNAPSHOTS: row times {[r[0] for r in rows]}, snapshot times {times}"


def test_rows_are_exact_sums(run):
    """every row against the exact sum over the snapshot of the same time"""
    head, rows, snaps = finished(run)
    msun, erg = units()
    worst = {k: 0.0 for k in COLUMNS[1:]}
    for s in snaps:
        t, p = read_snapshot(s)
        row = dict(zip(COLUMNS, map(float, next(r for r in rows if float(r[0]) == t))))
        for k, (exact, size) in exact_sums(p).items():
            u = msun if k.endswith("_Msun") else erg
            assert size > 0, f"SET-UP: no terms for {k}"
            worst[k] = max(worst[k], abs(row[k] - float(exact) * u) / (float(size) * u))
        eth = float(sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(p[0]["Masses"], p[0]["InternalEnergy"])), Fraction(0))) * erg
        worst["E_th_erg"] = max(worst["E_th_erg"], abs(row["E_th_erg"] - eth) / eth)
    print("RESULT exact sums: largest |row - exact sum| / sum|terms|: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    bad = {k: v for k, v in worst.items() if not v <= (E_TH_DRIFT if k == "E_th_erg" else EXACT)}
    assert not bad, f"ROW DIFFERS from the sum over the snapshot: {bad} (bars {EXACT}, E_th {E_TH_DRIFT})"


def test_conservation(run):
    """no mass or metal source: those rows keep every digit; total energy conserved to the integration error"""
    head, rows, snaps = finished(run)
    for k in ("M_gas_Msun", "M_stars_Msun", "M_other_Msun", "MZ_gas_Msun", "MZ_stars_Msun"):
        i = COLUMNS.index(k)
        assert len({r[i] for r in rows}) == 1, f"MASS NOT CONSERVED in {k}: {[r[i] for r in rows]}"
    e = np.array([[float(r[COLUMNS.index(k)]) for k in ("E_kin_erg", "E_kin_nongas_erg", "E_th_erg", "E_pot_erg")] for r in rows])
    drift = abs(e[-1].sum() - e[0].sum()) / np.abs(e[0]).sum()
    heat = (e[-1, 2] - e[0, 2]) / e[0, 0]
    print(f"RESULT conservation: masses and metal masses equal in all {len(rows)} rows; |dE_tot| / sum|E| {drift:.2e} (bar {E_CONSERVED}); "
          f"gas kinetic energy turned into heat: {heat:.3f} of E_kin(0)")
    assert drift <= E_CONSERVED, f"ENERGY NOT CONSERVED: |dE_tot| / sum|E| = {drift:.2e} > {E_CONSERVED}"
    assert heat > 0.01, f"SET-UP: no shock heating ({heat:.3e} of E_kin)"


def test_non_finite_term_stops(run):
    """the cloud with one type-1 particle (ID 4001) at 1e160 km/s: the ledger stops the run at the first snapshot"""
    from make_mass_metal_energy_ledger_ics import make_mass_metal_energy_ledger_ics, N_GAS
    finished(run)  # the build and the normal run of this module
    make_mass_metal_energy_ledger_ics(str(TEST_DIR / f"{TEST_NAME}_overflow_ics.hdf5"), overflow=True)
    out = TEST_DIR / "output_overflow"
    chdir(f"test/{TEST_NAME}/")
    try:
        run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), allow_nonzero_exit=True, log_suffix="_overflow",
                 param_overrides={"InitCondFile": f"{TEST_NAME}_overflow_ics", "OutputDir": "output_overflow"})
    finally:
        chdir("../../")
    log = (TEST_DIR / f"test_{TEST_NAME}_overflow.out").read_text(errors="replace")
    msg = re.findall(r"ledger: non-finite term (\S+) in row '(\w+)' from particle ID (\d+)", log)
    rows = [l for l in (out / "ledger.txt").read_text().splitlines() if not l.startswith("#")] if (out / "ledger.txt").exists() else []
    snaps = sorted(out.glob("snapshot_*.hdf5"))
    print(f"RESULT non-finite: messages {msg}; stopped {'Graceful bad-stop' in log}; reached the end {'Final time' in log}; rows {len(rows)}, snapshots {len(snaps)}")
    assert msg == [("inf", "E_kin_nongas_erg", str(N_GAS + 1))], f"NON-FINITE TERM NOT REPORTED: {msg}"
    assert "Graceful bad-stop" in log and "Final time" not in log, "NON-FINITE TERM DID NOT STOP THE RUN"
    assert not rows and not snaps, f"WRITTEN AFTER A NON-FINITE TERM: {len(rows)} rows, {len(snaps)} snapshots"
