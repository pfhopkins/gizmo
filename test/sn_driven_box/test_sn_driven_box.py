"""sn_driven_box: energy, mass and metal closure over many SNe in driven turbulence, Stella cloud model. See README.md.
Bars: reports of the SN energy check; mass and each element to 1e-12, each deposit within 1e-3 of what the star offers,
ledger residual within 0.01 E_SN at every full sync, whatever the event count."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, get_stellar_evolution_tables, get_cooling_tables, mpi_launch_command, mpirun_is_open_mpi

TEST_NAME = "sn_driven_box"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
from make_sn_driven_box_ics import make_box, events, add_stars, death_age, YR_PER_CODE_TIME  # noqa: E402

SUITE = dict(L_pc=30.0, n_H=10.0, t_drive=0.004, n_sn=12, window_yr=6.0e5, t_after=1.5e-4)
RANKS = int(os.environ.get("GIZMO_TEST_SN_BOX_RANKS", 32))


def params(d, tables, cooling, L_pc, t_max, t_out, driving=5.0):
    text = (TEST_DIR / f"{TEST_NAME}.params").read_text().splitlines()
    set_ = {"TimeMax": t_max, "BoxSize": L_pc * 1e-3, "TimeBetSnapshot": t_out, "TimeBetStatistics": t_out, "StellarTablesFile": tables,
            "SGChemTablesPath": cooling, "TurbDrive_MaxWavelength": L_pc * 1e-3, "TurbDrive_MinWavelength": L_pc * 1e-3 / 3}
    out = [f"{l.split()[0]:<34} {set_[l.split()[0]]}" if "SET_BY_TEST" in l else l for l in text]
    out = [f"{'TurbDrive_ApproxRMSVturb':<34} {driving}" if l.split() and l.split()[0] == "TurbDrive_ApproxRMSVturb" else l for l in out]
    (d / f"{TEST_NAME}.params").write_text("\n".join(out) + "\n")


def run(d, binary="GIZMO"):
    with open(d / "gizmo.out", "w") as f:
        rc = subprocess.run(mpi_launch_command(RANKS) + [str(TEST_DIR / binary), f"{TEST_NAME}.params", "2", "0"], cwd=d, stdout=f,
                            stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"}, check=False).returncode
    assert rc == 0, f"GIZMO exited with {rc}, see {d}/gizmo.out"
    assert "Stella: radiation pressure of single stars ON" in (d / "gizmo.out").read_text()  # STELLA_DEFAULTS + GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS says so at start


@pytest.fixture(scope="module")
def built():
    tables = get_stellar_evolution_tables()["StellarTablesFile"]
    get_cooling_tables(str(TEST_DIR))
    build_gizmo_for_test(TEST_NAME)
    return tables, os.environ.get("SGCHEM_TABLES_DIR", os.path.dirname(tables))


@pytest.fixture(scope="module")
def driven(built):
    tables, cooling = built
    d = TEST_DIR / "run_drive"
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    make_box(d / "output" / "snapshot_000.hdf5", SUITE["L_pc"], SUITE["n_H"])
    params(d, tables, cooling, SUITE["L_pc"], SUITE["t_drive"], SUITE["t_drive"])
    run(d)
    return sorted((d / "output").glob("snapshot_*.hdf5"))[-1], tables, cooling


def sn_stage(driven, tag, binary="GIZMO"):
    snap, tables, cooling = driven
    d = TEST_DIR / f"run_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    shutil.copy(snap, d / "output" / "snapshot_000.hdf5")
    M, age, pos = events(tables, SUITE["n_sn"], SUITE["window_yr"])
    add_stars(d / "output" / "snapshot_000.hdf5", M, age, pos, tables)
    t_end = SUITE["t_drive"] + SUITE["window_yr"] / 9.78e8 + SUITE["t_after"]
    params(d, tables, cooling, SUITE["L_pc"], t_end, t_end)
    run(d, binary)
    (d / "events.json").write_text(json.dumps(dict(M=M.tolist(), age=age.tolist())))
    return read(d / "output")


def read(out):
    names = open(out / "energy_ledger.txt").readline().split()[1:]
    A = np.loadtxt(out / "energy_ledger.txt", ndmin=2)
    return {k: A[:, i] for i, k in enumerate(names)}, np.loadtxt(out / "ledger_mass.txt", ndmin=2), np.loadtxt(out / "ledger_sn_events.txt", ndmin=2)


def G_cum(c, n):
    d = lambda k: c[k][-1] - c[k][0]
    return (d("dE") + d("dE_B") - d("cool") - d("grav_W") - d("turb_W") - d("fb_other") - d("photoion")) / n


@pytest.fixture(scope="module")
def wake_on(driven):
    return sn_stage(driven, "wake_on")


def test_all_sne_fired(wake_on):
    assert int(wake_on[2][:, 1].sum()) == SUITE["n_sn"]


def test_mass_closes(wake_on):
    M = wake_on[1][:, 3] + wake_on[1][:, 4]
    assert np.abs(M - M[0]).max() / M[0] < 1e-12


def test_each_element_closes(wake_on):
    m = wake_on[1]
    gas, offered = m[:, 5::2], m[:, 6::2]
    for k in range(27):
        if gas[0, k] > 0:
            assert np.abs((gas[:, k] - gas[0, k]) - (offered[:, k] - offered[0, k])).max() / gas[0, k] < 1e-12, f"table element {k}"


def test_deposit_matches_offer(wake_on):
    e = wake_on[2]
    assert np.abs(e[:, 2] / e[:, 33] - 1).max() < 1e-3  # energy actually in the gas, from the sum over cells
    assert np.abs(e[:, 3] / e[:, 32] - 1).max() < 1e-3


def test_ledger_residual_bounded(wake_on):
    r = wake_on[0]["residual"]
    assert np.abs(r - r[0]).max() < 0.01


def test_wakeup_off_shows_the_hydro_gain(driven, wake_on):
    shutil.move(TEST_DIR / "GIZMO", TEST_DIR / "GIZMO_wake_on")  # the build removes test/*/GIZMO
    build_gizmo_for_test(TEST_NAME, extra_config_flags=("TEST_LEDGER_WAKEUP_OFF",))
    shutil.move(TEST_DIR / "GIZMO", TEST_DIR / "GIZMO_wake_off"); shutil.move(TEST_DIR / "GIZMO_wake_on", TEST_DIR / "GIZMO")
    off = sn_stage(driven, "wake_off", "GIZMO_wake_off")
    assert G_cum(off[0], SUITE["n_sn"]) > G_cum(wake_on[0], SUITE["n_sn"]) + 0.1


def test_energy_conserved_over_the_events(wake_on):
    """the gas gains the explosion energy and no more: driving, gravity, winds and cooling booked out, within 2 %"""
    g = G_cum(wake_on[0], SUITE["n_sn"])
    assert abs(g - 1) <= 0.02, g


LADDER = {10.0: 30.0, 1.0: 16.0, 0.1: 10.0}  # cell mass [Msun]: box [pc]


@pytest.mark.parametrize("m_cell", sorted(LADDER, reverse=True))
def test_single_sn_energy(built, m_cell):
    """one 20 Msun star in uniform gas at n_H = 100, no driving, dying 10 kyr before the 50 kyr step boundary: from the first full
    sync after the explosion on, the gas has gained the explosion energy within 10 % (cooling and gravity booked out)"""
    tables, cooling = built
    d = TEST_DIR / f"run_single_{m_cell:g}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    ic = d / "output" / "snapshot_000.hdf5"
    make_box(ic, LADDER[m_cell], 100.0, cell_msun=m_cell)
    t_sn = 1e-4 - 0.2 * 5e-5  # code time
    add_stars(ic, np.array([20.0]), np.array([death_age(tables, 20.0) - t_sn * YR_PER_CODE_TIME]), np.array([[0.5, 0.5, 0.5]]), tables)
    params(d, tables, cooling, LADDER[m_cell], 2e-4, 2e-4, driving=0.0)
    run(d)
    c, _, e = read(d / "output")
    assert len(e) == 1
    t, i_sn = c["time"], np.searchsorted(c["time"], e[0, 0])
    G = [(c["dE"][k] + c["dE_B"][k] - sum(c[q][k] - c[q][i_sn - 1] for q in ("cool", "grav_W", "turb_W", "fb_other", "photoion")) - c["dE"][i_sn - 1] - c["dE_B"][i_sn - 1]) for k in range(i_sn, len(t))]
    assert 0.9 <= max(G) <= 1.1, G


def test_no_wake_collective_without_supernova(built):
    """a 20 Msun star 1 Myr before its death (winds every step): no MPI collective from the supernova causal wake on rank 0
    (LD_PRELOAD counter of test/hot_gas_timebin_clamp, callers resolved with addr2line), while the mechanical feedback runs"""
    tables, cooling = built
    d = TEST_DIR / "run_wake_quiet"
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    ic = d / "output" / "snapshot_000.hdf5"
    make_box(ic, LADDER[10.0], 100.0, cell_msun=10.0)
    add_stars(ic, np.array([20.0]), np.array([death_age(tables, 20.0) - 1.0e6]), np.array([[0.5, 0.5, 0.5]]), tables)
    params(d, tables, cooling, LADDER[10.0], 5e-5, 5e-5, driving=0.0)
    so = d / "mpi_collective_callers.so"
    subprocess.run(["mpicc", "-shared", "-fPIC", "-O1", str(TEST_DIR.parent / "hot_gas_timebin_clamp" / "mpi_collective_callers.c"), "-o", str(so)], check=True)
    fwd = ["-x", "LD_PRELOAD"] if mpirun_is_open_mpi() else []
    out = subprocess.run(mpi_launch_command(2) + fwd + [str(TEST_DIR / "GIZMO"), f"{TEST_NAME}.params", "2", "0"], cwd=d, capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1", "LD_PRELOAD": str(so)}, check=True).stdout
    rows = re.findall(r"^MPI_CALLER (0x[0-9a-f]+) (\d+)", out, re.M)
    assert rows, out[-500:]
    names = subprocess.run(["addr2line", "-f", "-C", "-e", str(TEST_DIR / "GIZMO")] + [a for a, _ in rows], capture_output=True, text=True, check=True).stdout.splitlines()[0::2]
    by = {}
    for nm, (_, c) in zip(names, rows):
        by[nm] = by.get(nm, 0) + int(c)
    assert sum(c for f, c in by.items() if f.startswith("mechanical_fb")) > 0, by  # the feedback ran
    assert not [f for f in by if "sne_causal_wake" in f or "SnWake" in f], by
