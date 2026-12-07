"""stellar_evolution_tables test: start-up check of the externally installed single-star tables (GALSF_RESOLVEDISM_STELLAR_TABLES).
The tables are installed once by scripts/get_stella_tables.sh (via the harness); StellarTablesFile names the main table,
the wind table is read from the same directory; GIZMO checks both against the content hashes their install recorded
(stella_tables.stamp) at start-up and prints the stella-tables commit.
  1. the installed files: GIZMO reports both ok and runs to TimeMax;
  2. a directory without tables: GIZMO stops at start-up, naming the file and the install script;
  3. a file with the right name but other content than its install recorded: same, naming its hash;
  3b. StellarTablesFile unset or SET_ME: the run-directory link tables/ is used (no environment variable: the binary reads
     its paths from the parameter file only, as stella_dev); with no tables behind the link GIZMO stops at start-up, naming
     the install script;
  4. the lookups (node-shared tables, standalone build in unit/): exact at the grid nodes, closure of the ejecta,
     lifetime monotone, agreement to 1e-12 with an independent evaluation on the installed tables file, same on both ranks.
"""
import subprocess
import os
import sys
import re
from pathlib import Path
import pytest
from gizmo.test import build_gizmo_for_test, run_test, get_stellar_evolution_tables, default_mpi_ranks, mpi_launch_command

TEST_NAME = "stellar_evolution_tables"
TEST_DIR = Path(__file__).parent


@pytest.fixture(scope="module")
def built():
    tables = get_stellar_evolution_tables()
    build_gizmo_for_test(TEST_NAME)
    ic = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic.exists():
        os.chdir(TEST_DIR)
        from make_stellar_evolution_tables_ics import make_stellar_evolution_tables_ics
        make_stellar_evolution_tables_ics(str(ic))
        os.chdir("../../")
    return tables


def run(overrides, allow_fail, params_name=None):
    os.chdir(TEST_DIR)
    try:
        run_test(TEST_NAME, num_mpi_ranks=min(2, default_mpi_ranks()), param_overrides=overrides, allow_nonzero_exit=allow_fail,
                 params_name=params_name)
        log = Path(f"test_{TEST_NAME}.out").read_text() + Path(f"test_{TEST_NAME}.err").read_text()
    finally:
        os.chdir("../../")
    return log


def test_installed_tables_pass(built):
    log = run(built, allow_fail=False)
    assert log.count(" ok\n") >= 2 and re.search(r"stellar_wind_cumulative\.hdf5 stella-tables \S+ hash [0-9a-f]{64} ok\n", log)


def test_missing_table_stops(built):
    log = run({"StellarTablesFile": "/nonexistent/stellar_tables_unified.hdf5"}, allow_fail=True)
    assert "/nonexistent/stellar_tables_unified.hdf5 cannot be read" in log
    assert "install with scripts/get_stella_tables.sh" in log
    assert "Final time" not in log


def test_wrong_table_stops(built, tmp_path):
    import h5py
    fake = tmp_path / "stellar_tables_unified.hdf5"
    with h5py.File(fake, "w") as F:
        F["lifetime_yr"] = [1.0, 2.0]
    (tmp_path / "stella_tables.stamp").write_text((Path(built["StellarTablesFile"]).parent / "stella_tables.stamp").read_text())
    log = run({"StellarTablesFile": str(fake)}, allow_fail=True)
    assert f"{fake} has hash" in log and "recorded" in log
    assert "Final time" not in log


class run_dir_link:
    """the run-directory link tables/ (in TEST_DIR, where the runs start) to `target`, removed afterwards"""
    def __init__(self, target):
        self.link = TEST_DIR / "tables"; self.target = target
    def __enter__(self):
        if self.link.is_symlink() or self.link.exists():
            self.link.unlink()
        self.link.symlink_to(self.target)
        return self.link
    def __exit__(self, *exc):
        self.link.unlink()


def test_set_me_uses_run_dir_link(built, monkeypatch):
    monkeypatch.delenv("STELLA_TABLES_PREFIX", raising=False)
    with run_dir_link(Path(built["StellarTablesFile"]).parent):
        log = run({"StellarTablesFile": "SET_ME"}, allow_fail=False)
    assert re.search(r"tables/stellar_tables_unified\.hdf5 stella-tables \S+ hash [0-9a-f]{64} ok\n", log) and "Final time" in log


def test_unset_uses_run_dir_link(built, monkeypatch):
    monkeypatch.delenv("STELLA_TABLES_PREFIX", raising=False)
    unset = TEST_DIR / f"{TEST_NAME}_unset.params"
    unset.write_text("".join(l for l in (TEST_DIR / f"{TEST_NAME}.params").read_text().splitlines(True) if not l.startswith("StellarTablesFile")))
    try:
        with run_dir_link(Path(built["StellarTablesFile"]).parent):
            log = run(None, allow_fail=False, params_name=f"{TEST_NAME}_unset")
    finally:
        unset.unlink()
    assert re.search(r"tables/stellar_tables_unified\.hdf5 stella-tables \S+ hash [0-9a-f]{64} ok\n", log) and "Final time" in log


def test_env_is_not_read(built, tmp_path, monkeypatch):
    """STELLA_TABLES_PREFIX pointing at an install does not stand in for a missing run-directory link"""
    monkeypatch.setenv("STELLA_TABLES_PREFIX", str(Path(built["StellarTablesFile"]).parent))
    with run_dir_link(tmp_path):
        log = run({"StellarTablesFile": "SET_ME"}, allow_fail=True)
    assert "tables/stellar_tables_unified.hdf5 cannot be read" in log and "install with scripts/get_stella_tables.sh" in log
    assert "Final time" not in log


def test_lookups(built):
    """the lookups, evaluated on a fixed grid of 64 masses x 8 metallicities x 7 ages (on, between and off the grid
    nodes, past the end of life) by a standalone build (unit/), on 2 ranks, checked against the installed tables file itself
    (any tables version, nothing stored in the repository):
      - at the grid nodes the tables are returned exactly: lifetime, remnant mass, PMS time, SN and AGB element ejecta; wind
        speed, surface abundances and cumulative wind ejecta at 13 table ages of every grid star while it lives; the Type Ia
        yields at every metallicity node;
      - every value, on and between the nodes, agrees to 1e-12 relative with table_lookups.py, an independent evaluation of the
        same interpolation rules on the HDF5 files (main lookups, band, bolometric and ionising luminosities);
      - closure at the nodes: pre-SN mass (HDF5) = remnant + sum of the SN element ejecta (exploding stars) or of the AGB
        element ejecta (white dwarfs), to 1e-12 relative;
      - lifetime decreases with mass above 2 Msun at every metallicity;
      - both ranks get the same values."""
    import h5py
    import numpy as np
    sys.path.insert(0, str(TEST_DIR))
    from table_lookups import Tables
    unit = TEST_DIR / "unit"
    exe, out = unit / "lookup_grid", unit / "lookups"
    src = TEST_DIR.parent.parent / "src" / "galaxy_sf"
    subprocess.run(["bash", str(unit / "build_lookup_grid.sh"), str(src / "stellar_evolution_tables.cc"), str(src / "stellar_evolution_tables.h"),
                    str(exe), "-DGALSF_RESOLVEDISM_STELLAR_TABLES", "-DUNIT_DEVICE_VIEW", "-DLOAD_TABLES=stellar_evolution_tables_load"], check=True)
    subprocess.run(mpi_launch_command(2) + [str(exe), built["StellarTablesFile"], str(out)], check=True, capture_output=True)
    files = {x: np.fromfile(f"{out}{x}.0") for x in ("", ".nodes", ".nodeages", ".bands", ".bol", ".ion")}
    for x, v in files.items():
        assert np.fromfile(f"{out}{x}.1").tobytes() == v.tobytes(), "ranks differ" + x

    def close(code, ref, what):
        assert code.shape == ref.shape, what
        bad = ~(np.abs(code - ref) <= 1e-12 * np.abs(ref) + 1e-300)
        assert not bad.any(), "%s: %d of %d differ, first at %d: %r vs %r" % (what, bad.sum(), bad.size, np.argmax(bad), code[bad][0], ref[bad][0])

    T = Tables(built["StellarTablesFile"])
    per_star = 4 + 7 * (1 + 2 * T.NE) + 2 * T.NE
    assert len(files[""]) == 8 * 64 * per_star + 8 * T.NE
    main, bands, bol, ion = T.lookup_grid(lifetimes=files[""][0:8 * 64 * per_star:per_star])
    close(files[""], main, "lookups")
    close(files[".bands"], bands, "band luminosities")
    close(files[".bol"], bol, "bolometric luminosity")
    close(files[".ion"], ion, "ionising rate and luminosity")
    NE = T.NE
    with h5py.File(built["StellarTablesFile"], "r") as F:
        NZ, NM = len(F["log_Z"]), len(F["M_init"])
        nodes = files[".nodes"].reshape(NZ, NM, 3 + 2 * NE)
        for j, name in enumerate(["lifetime_yr", "remnant_mass", "t_PMS"]):
            assert np.array_equal(nodes[:, :, j], F[name][()].reshape(NZ, NM)), name
        assert np.array_equal(nodes[:, :, 3:3 + NE], F["elem_ej_SN_mass"][()].reshape(NZ, NM, NE))
        assert np.array_equal(nodes[:, :, 3 + NE:], F["elem_ej_AGB_mass"][()].reshape(NZ, NM, NE))
        wd, M, pre = F["remnant_type"][()].reshape(NZ, NM) == 0, F["M_init"][()], F["M_preSN"][()].reshape(NZ, NM)
    ej = np.where(wd, nodes[:, :, 3 + NE:].sum(-1), nodes[:, :, 3:3 + NE].sum(-1))
    assert np.all(np.abs(pre - nodes[:, :, 1] - ej) <= 1e-12 * pre)
    assert np.all(np.diff(nodes[:, M >= 2, 0], axis=1) < 0)
    ages = list(range(0, len(T.logA) - 1, 64)) + [len(T.logA) - 1]
    na = files[".nodeages"]
    n3 = NZ * NM * len(ages) * (1 + 2 * NE)
    assert len(na) == n3 + NZ * NE
    assert np.array_equal(na[n3:], T.ia.reshape(-1)), "Type Ia yields at the nodes"
    na = na[:n3].reshape(NZ, NM, len(ages), 1 + 2 * NE)
    ref, alive = np.empty_like(na), np.zeros(na.shape[:3], bool)
    for iz in range(NZ):
        for im in range(NM):
            for j, ja in enumerate(ages):
                la = T.logA[ja]
                ref[iz, im, j, 0] = T.v_wind(T.logM[im], T.logZ[iz], la)
                for e in range(NE):
                    ref[iz, im, j, 1 + 2 * e] = T.surface(T.logM[im], T.logZ[iz], la, e)
                    ref[iz, im, j, 2 + 2 * e] = T.wind_cum(T.logM[im], T.logZ[iz], la, e)
                alive[iz, im, j] = T.lt[iz, im] > 0 and la < np.log10(T.lt[iz, im]) - 1e-9
    close(na.reshape(-1), ref.reshape(-1), "node ages")
    raw = np.concatenate([T.f3["v_wind"][..., None], np.stack([T.surf, T.cum], -1).reshape(NZ, NM, len(T.logA), 2 * NE)], -1)[:, :, ages]
    assert alive.sum() > 0 and np.array_equal(na[alive], raw[alive]), "table values at the node ages of living grid stars"
