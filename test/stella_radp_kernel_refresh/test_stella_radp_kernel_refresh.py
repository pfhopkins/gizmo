"""Radiation pressure sources gather in a fresh kernel (STL-688).

The star-side radiation pressure walk deposits into every gas cell inside the star's kernel radius, every star step, for stars of
2 Msun and more. The density loop refreshed a Stella star's kernel only with a feedback event in the step, without a density yet,
or younger than 35 Myr, so an older source without winds kept the radius of its last refresh.

Config of radp_starside plus INPUT_READ_STELLA_STARS and the receiver printout of TEST_KICK_FLOOR_DUMP. Periodic 16 pc box of
0.8 Msun cells: thin gas (lattice 1.6 pc, n_H about 5.6) for x < 9.6 pc, dense gas (lattice 0.4 pc, n_H about 360) beyond, at equal
pressure, no gravity. One 3 Msun star, read from the IC, flies at 100 km/s from x = 4.8 pc to 12.8 pc. It turns 35 Myr old 4 kyr
into the run, still in the thin gas: until then its kernel is refreshed every step in either code; with a stale kernel it carries
that radius (about 4 pc) into the dense gas. (A star older than 35 Myr from the start is never iterated at all without the fix:
the start-up pass gives it a density, which ends its own refresh condition; first job, STL-689a.)

Bars, set before the first run (2026-12-16). Deep steps: deposits with the star at least 2 pc inside the dense slab.
  T1 the run ends at TimeMax, the star is where x0 + v t puts it (0.05 pc), at least 3 deep steps deposited;
  T2 every RADPLEDGER row: booked > 0, delivered and star-side budget equal the booked momentum to 1e-12 (as radp_starside_aniso);
  T3 every deep step has 21 to 192 receivers (factor 3 around the star target 64; the density loop accepts 32 to 96);
  T4 every receiver of a deep step lies within 1.3 pc of the star (96 dense cells fill a sphere of 1.14 pc);
  T5 the first deposit, in the thin gas, has 21 to 192 receivers (the star is younger than 35 Myr: fresh with or without the fix);
  T6 the mass, element and energy step traces close.
Without the fix T3 and T4 fail (job record in README.md)."""

import os
import re
import shutil
import subprocess
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command
from gizmo.conservation_trace import keep_and_check_traces

TEST_NAME = "stella_radp_kernel_refresh"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
RUN = join(TEST_DIR, "run")
PC, MP, MSUN = 3.085678e18, 1.6726e-24, 1.989e33
CODE_TIME_YR = 1e3 * PC / 1e5 / 3.155e7  # SECONDS_PER_YEAR of declarations/constants.h: the 35 Myr rule is met to the step
BOX_PC, FACE_PC, A_THIN, A_DENSE, M_CELL = 16.0, 9.6, 1.6, 0.4, 0.8  # pc, pc, pc, pc, Msun
STAR_MASS, STAR_AGE_YR, STAR_X0_PC, STAR_V = 3.0, 3.5e7 - 4.0e3, 4.8, 100.0  # Msun, yr, pc, km/s; 35 Myr old 4 kyr into the run, at x = 5.2 pc
TIME_MAX = 8.0e-5
DEEP_PC = 2.0
N_TARGET, N_FACTOR, R_MAX_PC, LEDGER_BAR = 64, 3.0, 1.3, 1e-12
RUN_TIMEOUT = 3600  # s
RECV = re.compile(r"TEST_KICK_FLOOR_DUMP recv step (\d+) t (\S+) ID (\d+) site 5 bin -?\d+ active \d u \S+ vsig \S+ h \S+ m \S+$")  # searched, not matched: another rank can write in front of the line


def make_ics(fname):
    """two lattices of equal-mass cells at equal pressure and one Stella star in the thin gas, moving along x"""
    def lattice(a, x0, x1):
        gx = np.arange(x0 + 0.5 * a, x1, a); g = np.arange(0.5 * a, BOX_PC, a)
        return np.stack(np.meshgrid(gx, g, g, indexing="ij"), -1).reshape(-1, 3)
    thin, dense = lattice(A_THIN, 0.0, FACE_PC), lattice(A_DENSE, FACE_PC, BOX_PC)
    pos = np.concatenate([thin, dense]) * 1e-3
    n = len(pos)
    u_dense = 1.5 * 1.3807e-16 * 100.0 / (1.22 * MP) / 1e10  # 100 K
    u = np.concatenate([np.full(len(thin), u_dense * (A_THIN / A_DENSE) ** 3), np.full(len(dense), u_dense)])
    ea = np.zeros((n, 27), dtype=np.float32)  # solar, as radp_starside
    ea[:, 1] = 0.275
    for k, x in {2: 2.53e-3, 3: 7.41e-4, 4: 6.13e-3, 5: 1.34e-3, 6: 7.57e-4, 7: 7.12e-4, 8: 3.31e-4, 9: 6.87e-5, 10: 1.38e-3}.items():
        ea[:, k] = x
    ea[:, 0] = 1.0 - ea.sum(axis=1)
    b = np.zeros((n, 3), dtype=np.float32); b[:, 0] = 1e-8
    npart = np.array([n, 0, 0, 0, 1, 0])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        h.attrs.update(BoxSize=BOX_PC * 1e-3, NumPart_ThisFile=npart.astype(np.int32), NumPart_Total=npart.astype(np.uint32),
                       NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6), Time=0.0, Redshift=0.0, NumFilesPerSnapshot=1,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=27, Flag_Feedback=1, Flag_DoublePrecision=0, HubbleParam=1.0,
                       ComovingIntegrationOn=0, UnitLength_In_CGS=3.085678e21, UnitMass_In_CGS=1.989e43, UnitVelocity_In_CGS=1e5)
        g = f.create_group("PartType0")
        g["Coordinates"] = pos; g["Velocities"] = np.zeros((n, 3), dtype=np.float32)
        g["Masses"] = np.full(n, M_CELL / 1e10, dtype=np.float32); g["ParticleIDs"] = np.arange(n, dtype=np.uint32) + 2
        g["InternalEnergy"] = u.astype(np.float32); g["ElementAbundance"] = ea; g["MagneticField"] = b
        s = f.create_group("PartType4")
        m = STAR_MASS / 1e10
        s["Coordinates"] = np.array([[STAR_X0_PC, 0.5 * BOX_PC, 0.5 * BOX_PC]]) * 1e-3
        s["Velocities"] = np.array([[STAR_V, 0.0, 0.0]], dtype=np.float32)
        s["ParticleIDs"] = np.array([1], dtype=np.uint32); s["Masses"] = np.array([m], dtype=np.float32)
        s["StellarFormationTime"] = np.array([-STAR_AGE_YR / CODE_TIME_YR])
        s["SampleIMFStellarMasses"] = np.array([[STAR_MASS, 0.0, 0.0, 0.0, m]])  # drawn mass [Msun], scratch, birth mass [code]
        s["IMFSampledFlag"] = np.array([1], dtype=np.int32)
        s["BirthMetallicity"] = np.array([0.014]); s["FormationDensity"] = np.array([0.0])
    return len(thin), len(dense)


@pytest.fixture(scope="module")
def run():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, 1)
    finally:
        os.chdir(cwd)
    shutil.rmtree(RUN, ignore_errors=True); os.makedirs(join(RUN, "output"))
    os.symlink(REPO, join(RUN, "gizmo"))  # the parameter file reads the stellar tables under gizmo/
    make_ics(join(RUN, "ics.hdf5"))
    over = {"InitCondFile": "ics", "OutputDir": "output", "BoxSize": BOX_PC * 1e-3, "TimeMax": TIME_MAX, "TimeBetSnapshot": 1.0e-5,
            "MaxSizeTimestep": 2.0e-6, "TimeBetStatistics": 1.0e-5, "TestStarMass": STAR_MASS, "TestNumStars": 1}  # no gas cell has ID 1: no star forms
    base = open(join(REPO, "test", "radp_starside", "radp_starside.params")).read().splitlines()
    lines = [l for l in base if not (l.split() and l.split()[0] in over)] + [f"{k} {v}" for k, v in over.items()]
    open(join(RUN, "run.params"), "w").write("\n".join(lines) + "\n")
    with open(join(RUN, "run.log"), "w") as log:
        p = subprocess.Popen(mpi_launch_command(2, 1) + [join(TEST_DIR, "GIZMO"), "run.params"], stdout=log, stderr=subprocess.STDOUT, cwd=RUN)
        try:
            rc = p.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.terminate(); p.wait(); rc = -1
    text = open(join(RUN, "run.log")).read()
    assert rc == 0 and "Simulation ends." in text, "run failed: " + text[-1500:]  # the other rank's receiver lines may follow the end line

    snaps = []
    for fn in sorted(f for f in os.listdir(join(RUN, "output")) if f.startswith("snapshot_")):
        with h5py.File(join(RUN, "output", fn), "r") as f:
            ids = f["PartType0/ParticleIDs"][:]
            snaps.append(dict(t=float(f["Header"].attrs["Time"]), pos=dict(zip(ids.tolist(), f["PartType0/Coordinates"][:] * 1e3)),
                              star=f["PartType4/Coordinates"][0] * 1e3, nstar=len(f["PartType4/ParticleIDs"])))
    steps = {}
    for l in text.splitlines():
        m = RECV.search(l)
        if m:
            steps.setdefault(int(m.group(1)), dict(t=float(m.group(2)), ids=set()))["ids"].add(int(m.group(3)))
    rows = []
    for k in sorted(steps):
        t = steps[k]["t"]
        star = np.array([STAR_X0_PC + STAR_V * t * 1e3, 0.5 * BOX_PC, 0.5 * BOX_PC])
        sn = min(snaps, key=lambda s: abs(s["t"] - t))
        d = np.array([sn["pos"][i] for i in steps[k]["ids"]]) - star
        d -= BOX_PC * np.round(d / BOX_PC)
        rows.append(dict(step=k, t=t, x=star[0], n=len(steps[k]["ids"]), rmax=float(np.linalg.norm(d, axis=1).max()),
                         deep=(FACE_PC + DEEP_PC <= star[0] <= BOX_PC - DEEP_PC)))
    ledger = [{k: float(v) for k, v in (kv.split("=") for kv in l.split()[1:])} for l in text.splitlines() if l.startswith("RADPLEDGER")]
    for r in rows:  # delivered momentum of the step [code units], from the ledger row at the same time
        near = min(ledger, key=lambda q: abs(q["t"] - r["t"])) if ledger else None
        r["p"] = near["p_abs"] if near is not None and abs(near["t"] - r["t"]) < 1e-9 else float("nan")
    table = "\n".join(["step  t  star_x[pc]  receivers  r_max[pc]  deep  p_delivered"] + [f"{r['step']:4d} {r['t']:.4e} {r['x']:7.3f} {r['n']:6d} {r['rmax']:7.3f} {int(r['deep'])} {r['p']:.6e}" for r in rows])
    deep = [r for r in rows if r["deep"]]
    if deep:
        table += f"\nRESULT deep steps {len(deep)}: receivers {min(r['n'] for r in deep)} to {max(r['n'] for r in deep)}, largest distance {max(r['rmax'] for r in deep):.3f} pc, mean delivered momentum per step {np.mean([r['p'] for r in deep]):.6e}"
    table += f"\nRESULT first deposit: step {rows[0]['step']} star x {rows[0]['x']:.3f} pc receivers {rows[0]['n']} p {rows[0]['p']:.6e}" if rows else "\nRESULT no deposit"
    open(join(RUN, "output", "receivers.txt"), "w").write(table + "\n")
    print(table)
    return dict(text=text, snaps=snaps, rows=rows, ledger=ledger, recv_lines=sum(1 for l in text.splitlines() if "TEST_KICK_FLOOR_DUMP recv" in l),
                recv_parsed=sum(1 for l in text.splitlines() if RECV.search(l)))


def test_run_and_star_track(run):
    last = run["snaps"][-1]
    assert abs(last["t"] / TIME_MAX - 1) < 1e-6 and last["nstar"] == 1, "run stopped early or a star formed"
    want = np.array([STAR_X0_PC + STAR_V * TIME_MAX * 1e3, 0.5 * BOX_PC, 0.5 * BOX_PC])
    assert np.abs(last["star"] - want).max() < 0.05, f"star at {last['star']}, expected {want}"
    assert run["recv_lines"] == run["recv_parsed"], "receiver lines of another site or broken lines in the log"
    assert sum(r["deep"] for r in run["rows"]) >= 3, "fewer than 3 deposits with the star deep in the dense gas"


def test_ledger(run):
    rs = run["ledger"]
    assert len(rs) > 0, "no step booked radiation pressure momentum"
    bad = [r for r in rs if r["p_book"] <= 0 or abs(r["p_abs"] / r["p_book"] - 1) >= LEDGER_BAR
           or r["p_budget"] <= 0 or abs(r["p_abs"] / r["p_budget"] - 1) >= LEDGER_BAR]
    assert not bad, f"{len(bad)} of {len(rs)} steps: booked, delivered and budget differ (first t={bad[0]['t']:.4e})"


def test_receivers_within_fresh_kernel(run):
    deep = [r for r in run["rows"] if r["deep"]]
    assert deep, "no deposit with the star deep in the dense gas"
    print(f"deep steps {len(deep)}: receivers {min(r['n'] for r in deep)} to {max(r['n'] for r in deep)}, largest distance {max(r['rmax'] for r in deep):.3f} pc")
    bad_n = [r for r in deep if not (N_TARGET / N_FACTOR <= r["n"] <= N_TARGET * N_FACTOR)]
    assert not bad_n, f"{len(bad_n)} of {len(deep)} deep steps outside {N_TARGET / N_FACTOR:.0f} to {N_TARGET * N_FACTOR:.0f} receivers (largest {max(r['n'] for r in bad_n)})"
    bad_r = [r for r in deep if r["rmax"] > R_MAX_PC]
    assert not bad_r, f"{len(bad_r)} of {len(deep)} deep steps have receivers beyond {R_MAX_PC} pc (farthest {max(r['rmax'] for r in bad_r):.3f} pc)"


def test_first_deposit_in_thin_gas(run):
    first = run["rows"][0]
    assert first["x"] < FACE_PC - 3.0, "first deposit not in the thin gas"
    assert N_TARGET / N_FACTOR <= first["n"] <= N_TARGET * N_FACTOR, f"first deposit has {first['n']} receivers"


def test_traces(run):
    rep = keep_and_check_traces(join(RUN, "output"), join(RUN, "output"))
    assert rep.ok, rep.summary()
