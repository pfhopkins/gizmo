"""The recoil of a star reaches the tree nodes that hold it.

Between two tree builds a node learns of a velocity change only through the pending momentum P.dp of its members
(force_update_tree). Radiation pressure books the kick of every gas cell there; the recoil of the star must be booked too, or the
nodes keep a momentum their members do not have.

The kicks on the gas sum to zero whenever the gas around the star is not all on one ray, so a star normally has no recoil. The
test makes the other case: a kernel that holds one gas cell. Configuration of radp_starside (production cooling and chemistry,
star-side radiation pressure, no winds, no gravity) with the star read from the initial conditions: 40 Msun, 1 Myr old, in a
uniform box of 12^3 cells at rest. The driver runs the production feedback pass and the production tree update, and takes the
momentum of every node from a tree built afresh right after it (no particle has moved: the nodes are the same). One rank.

Bars, set before the first run:
  R1 one_ray: the updated nodes have the momentum of the fresh build, largest difference over all nodes < 1e-6 of the recoil;
  R2 full: the same, < 1e-6 of the momentum given to the gas (true with or without the recoil in P.dp: control of the measurement);
  R3 the cases are what they claim: one_ray has one receiver and a recoil equal to the gas kick to 1e-10; full has at least 20
     receivers and a recoil below 1e-10 of the momentum given;
  R4 particles conserve momentum: |sum| < 1e-10 of the momentum given, both cases;
  R5 the two builds have the same nodes, and the pass did not ask for a refresh of the node moments, which would hide a missing
     kick in a run.
Without the recoil in P.dp, R1 fails: the root node is left with the kick of the gas cell, a difference of 1 recoil."""

import os
import shutil
import subprocess
import tempfile
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, link_test_driver, mpi_launch_command

TEST_NAME = "stella_recoil_tree_momentum"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
DRIVER = join(TEST_DIR, "output", f"{TEST_NAME}_driver")
PC, MP, MSUN = 3.085678e18, 1.6726e-24, 1.989e33
CODE_TIME_YR = 1e3 * PC / 1e5 / 3.155e7
N_SIDE, CELL_PC, M_CELL = 12, 0.43, 0.8  # cells per side, pc, Msun
STAR_MASS, STAR_AGE_YR = 40.0, 1.0e6
STAR_OFFSET = (0.30, 0.10, 0.05)  # cell spacings from the nearest cell
COLUMNS = ("receivers", "p_gas", "p_star", "p_sum", "root_updated", "root_built", "max_diff", "nodes", "same_nodes", "stale")


def make_ics(fname):
    """uniform lattice of solar gas at 100 K, at rest, and one star near the middle"""
    n, box = N_SIDE**3, N_SIDE * CELL_PC * 1e-3
    g = (np.arange(N_SIDE) + 0.5) * CELL_PC * 1e-3
    pos = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    star = g[N_SIDE // 2] + np.array(STAR_OFFSET) * CELL_PC * 1e-3
    ea = np.zeros((n, 27), dtype=np.float32)
    ea[:, 1] = 0.275
    for k, x in {2: 2.53e-3, 3: 7.41e-4, 4: 6.13e-3, 5: 1.34e-3, 6: 7.57e-4, 7: 7.12e-4, 8: 3.31e-4, 9: 6.87e-5, 10: 1.38e-3}.items():
        ea[:, k] = x
    ea[:, 0] = 1.0 - ea.sum(axis=1)
    b = np.zeros((n, 3), dtype=np.float32); b[:, 0] = 1e-8
    npart = np.array([n, 0, 0, 0, 1, 0])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        h.attrs.update(BoxSize=box, NumPart_ThisFile=npart.astype(np.int32), NumPart_Total=npart.astype(np.uint32),
                       NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6), Time=0.0, Redshift=0.0, NumFilesPerSnapshot=1,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=27, Flag_Feedback=1, Flag_DoublePrecision=0, HubbleParam=1.0,
                       ComovingIntegrationOn=0, UnitLength_In_CGS=3.085678e21, UnitMass_In_CGS=1.989e43, UnitVelocity_In_CGS=1e5)
        p = f.create_group("PartType0")
        p["Coordinates"] = pos; p["Velocities"] = np.zeros((n, 3), dtype=np.float32)
        p["Masses"] = np.full(n, M_CELL / 1e10, dtype=np.float32); p["ParticleIDs"] = np.arange(n, dtype=np.uint32) + 2
        p["InternalEnergy"] = np.full(n, 1.5 * 1.3807e-16 * 100.0 / (1.22 * MP) / 1e10, dtype=np.float32)
        p["ElementAbundance"] = ea; p["MagneticField"] = b
        s = f.create_group("PartType4")
        m = STAR_MASS / 1e10
        s["Coordinates"] = star[None, :]; s["Velocities"] = np.zeros((1, 3), dtype=np.float32)
        s["ParticleIDs"] = np.array([1], dtype=np.uint32); s["Masses"] = np.array([m], dtype=np.float32)
        s["StellarFormationTime"] = np.array([-STAR_AGE_YR / CODE_TIME_YR])
        s["SampleIMFStellarMasses"] = np.array([[STAR_MASS, 0.0, 0.0, 0.0, m]])  # drawn mass [Msun], scratch, birth mass [code]
        s["IMFSampledFlag"] = np.array([1], dtype=np.int32)
        s["BirthMetallicity"] = np.array([0.014]); s["FormationDensity"] = np.array([0.0])


@pytest.fixture(scope="module")
def cases():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO; nothing to validate from external snapshots")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, 1, post_build=lambda: link_test_driver(join(TEST_DIR, f"{TEST_NAME}_driver.cc"), DRIVER))
    finally:
        os.chdir(cwd)
    run = tempfile.mkdtemp(prefix=f"{TEST_NAME}_"); os.makedirs(join(run, "output")); os.symlink(REPO, join(run, "gizmo"))
    make_ics(join(run, "ics.hdf5"))
    over = {"InitCondFile": "ics", "OutputDir": "output", "BoxSize": N_SIDE * CELL_PC * 1e-3, "TestStarMass": STAR_MASS, "TestNumStars": 1}
    base = open(join(REPO, "test", "radp_starside", "radp_starside.params")).read().splitlines()
    lines = [l for l in base if not (l.split() and l.split()[0] in over)] + [f"{k} {v}" for k, v in over.items()]
    open(join(run, "run.params"), "w").write("\n".join(lines) + "\n")
    r = subprocess.run(mpi_launch_command(1) + [DRIVER, "run.params"], capture_output=True, text=True, cwd=run,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))  # one thread: both builds number the nodes alike
    with open(join(TEST_DIR, "output", "driver.txt"), "w") as f:
        f.write(r.stdout + r.stderr)
    shutil.rmtree(run, ignore_errors=True)
    out = {l.split()[1]: dict(zip(COLUMNS, map(float, l.split()[2:]))) for l in r.stdout.splitlines() if l.startswith("CASE ")}
    assert r.returncode == 0 and set(out) == {"full", "one_ray"}, "driver did not finish:\n" + (r.stdout + r.stderr)[-3000:]
    for name, c in out.items():
        print(f"RESULT {name}: " + ", ".join(f"{k} {v:.6g}" for k, v in c.items()))
    return out


def test_r1_recoil_reaches_the_nodes(cases):
    c = cases["one_ray"]
    assert c["p_star"] > 0, "no recoil"
    assert c["max_diff"] < 1e-6 * c["p_star"], f"updated and rebuilt nodes differ by {c['max_diff'] / c['p_star']:.3e} of the recoil"


def test_r2_balanced_kicks(cases):
    c = cases["full"]
    assert c["p_gas"] > 0, "no kick"
    assert c["max_diff"] < 1e-6 * c["p_gas"], f"updated and rebuilt nodes differ by {c['max_diff'] / c['p_gas']:.3e} of the momentum given"


def test_r3_cases(cases):
    one, full = cases["one_ray"], cases["full"]
    assert one["receivers"] == 1 and abs(one["p_star"] / one["p_gas"] - 1) < 1e-10, f"one_ray: {one}"
    assert full["receivers"] >= 20 and full["p_star"] < 1e-10 * full["p_gas"], f"full: {full}"


@pytest.mark.parametrize("name", ["full", "one_ray"])
def test_r4_particle_momentum(cases, name):
    c = cases[name]
    assert c["p_sum"] < 1e-10 * c["p_gas"], f"{name}: particles carry {c['p_sum'] / c['p_gas']:.3e} of the momentum given"


@pytest.mark.parametrize("name", ["full", "one_ray"])
def test_r5_same_nodes_and_no_refresh(cases, name):
    c = cases[name]
    assert c["same_nodes"] == 1, f"{name}: the two builds differ, nodes cannot be compared"
    assert c["stale"] == 0, f"{name}: the pass asked for a refresh of the node moments"
