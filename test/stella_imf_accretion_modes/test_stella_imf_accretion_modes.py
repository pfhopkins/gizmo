"""stella_imf_accretion_modes: the three ways a new star collects its drawn mass (parameter IMFAccretionMode).

  0  the walk as before (radius from the formation density, up to 10 passes); the default
  1  one star per cell and step; the star takes its own cell first, then gas within the radius that holds 2 to 2.5 times
     the mass still missing; a cell gives to one star per collection; no star formation cool-down, a star formation
     timestep limit instead
  2  full sampling; a star heavier than its cell takes the whole cell (the cell is removed), the rest comes from the
     radius that holds 2 to 2.5 times the mass still missing

Stella molecular-cloud configuration (Config_stella_cloud.sh) with TEST_IMF_FAILED_DRAW_RESTORE_CHECK, which prints one
"IMF UNDO CHECK" line per collection. Periodic 1.05 pc box of 16^3 gas cells of 1 Msun at rest, n_H about 1e5 cm^-3, 10 K,
molecular, 2 ranks. Runs: each mode for 32 steps at the model's star formation efficiency, and modes 1 and 2 for a short time
at 80 times that efficiency ("high rate"), where one cell would form several stars in the first step.

Bars, set before the first run. Stars are read from the birth logs (SFinfo.txt, IMFinfo.txt), never from the gas rate.
  every run   ends at its TimeMax; in every collection gas plus new stars keep their mass (1e-13) and every cell ends with
              its mass less what it gave (1e-12); every checkpoint of the mass trace holds (gizmo.conservation_trace);
              every kept star holds its drawn mass to 1% and never more than it
  mode 1      every new star takes mass from its own cell; a star with one donor has its own cell as the donor and holds
              what that cell gave; stars with more donors are at most as many as cells that were taken whole; no cell gives to
              two stars in one collection; at most one star per cell and step also at the high rate; the second step
              of the high-rate run is at most half the first (the star formation timestep limit)
  mode 2      only stars that take their whole cell take from it directly, and there are some; at the high rate some cell
              forms more than one star in a step, and the second step is as long as the first"""

import os
import re
import shutil
import subprocess
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.conservation_trace import check_conservation_traces
from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "stella_imf_accretion_modes"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
OUT = join(TEST_DIR, "output")
NRANKS = 2
N_SIDE, BOX_PC, M_CELL, T_GAS, MU = 16, 1.05, 1.0, 10.0, 2.33  # cells per side, pc, Msun, K, mean molecular weight
X_H2, X_HP, X_CO = 0.4999, 1.0e-6, 1.4e-5  # tracked abundances per H nucleus
RUN_TIMEOUT = 2400  # s
HIGH_RATE = dict(SfEffPerFreeFall="40", TimeMax="1.5e-6", TimeBetSnapshot="1.5e-6", TimeBetStatistics="1.5e-6")  # 80 x 0.5; two steps of 7.5e-7 without a limit
RUNS = {"mode0": (None, {}), "mode1": (1, {}), "mode2": (2, {}), "high1": (1, HIGH_RATE), "high2": (2, HIGH_RATE)}
PRINT = 1.1e-4  # SFinfo.txt prints masses with four decimals [Msun]
_results = {}


def make_ics(fname):
    """uniform lattice of cold molecular gas at rest, solar composition"""
    n = N_SIDE**3
    g = (np.arange(N_SIDE) + 0.5) * BOX_PC * 1e-3 / N_SIDE
    ea = np.zeros((n, 27), dtype=np.float32)
    ea[:, 1] = 0.275
    for k, x in {2: 2.53e-3, 3: 7.41e-4, 4: 6.13e-3, 5: 1.34e-3, 6: 7.57e-4, 7: 7.12e-4, 8: 3.31e-4, 9: 6.87e-5, 10: 1.38e-3}.items():
        ea[:, k] = x
    ea[:, 0] = 1.0 - ea.sum(axis=1)
    npart = np.array([n, 0, 0, 0, 0, 0])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        h.attrs.update(BoxSize=BOX_PC * 1e-3, NumPart_ThisFile=npart.astype(np.int32), NumPart_Total=npart.astype(np.uint32),
                       NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6), Time=0.0, Redshift=0.0, NumFilesPerSnapshot=1,
                       Flag_Sfr=1, Flag_Cooling=1, Flag_StellarAge=1, Flag_Metals=27, Flag_Feedback=1, Flag_DoublePrecision=0)
        p = f.create_group("PartType0")
        p["Coordinates"] = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        p["Velocities"] = np.zeros((n, 3), dtype=np.float32)
        p["Masses"] = np.full(n, M_CELL / 1e10, dtype=np.float32)
        p["ParticleIDs"] = np.arange(n, dtype=np.uint32) + 1
        p["InternalEnergy"] = np.full(n, 1.5 * 1.3807e-16 * T_GAS / (MU * 1.6726e-24) / 1e10, dtype=np.float32)
        p["ElementAbundance"] = ea
        p["MagneticField"] = np.zeros((n, 3), dtype=np.float32)
        p["SGChemTracAbund"] = np.tile(np.array([X_H2, X_HP, X_CO], dtype=np.float32), (n, 1))  # H2, H+, CO


def write_params(fname, mode, over):
    """the committed parameter file with the given lines replaced; IMFAccretionMode added for modes 1 and 2"""
    over = dict(over)
    out = []
    for line in open(join(TEST_DIR, f"{TEST_NAME}.params")):
        key = line.split()[0] if line.split() else ""
        out.append(f"{key} {over.pop(key)}\n" if key in over else line)
    assert not over, f"not in the parameter file: {sorted(over)}"
    if mode is not None:
        out.append(f"IMFAccretionMode {mode}\n")
    open(fname, "w").writelines(out)


def rows(fname):
    """the data rows of a log file, split"""
    if not os.path.exists(fname):
        return []
    return [line.split() for line in open(fname) if line.strip() and line.lstrip()[0] not in "#%"]


def parse(rundir, rc, mode, over):
    text = open(join(rundir, "run.log")).read()
    r = dict(dir=rundir, rc=rc, mode=mode, endrun=text.count("ENDRUN"), ended=text.count("Simulation ends"), t_max=float(over.get("TimeMax", 3.2e-5)))
    r["checks"] = [{k: float(v) for k, v in re.findall(r"(\w+)=(\S+)", line)} for line in text.splitlines() if "IMF UNDO CHECK:" in line]
    r["n_new"] = [int(x) for x in re.findall(r"RESOLVEDISM IMF: accreting mass for (\d+) new stars", text)]
    r["drew"] = [int(x) for x in re.findall(r"RESOLVEDISM IMF: drew (\d+) stars", text)]
    r["own"] = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"RESOLVEDISM IMF: mode (\d+), (\d+) stars took mass from their own cell, (\d+) cells converted", text)]
    r["failed"] = sum(int(x) for x in re.findall(r"RESOLVEDISM IMF: (\d+) failed draws", text))
    r["times"] = sorted(set(float(x) for x in re.findall(r"Sync-Point \d+, Time: (\S+),", text)))
    sf = rows(join(rundir, "output", "SFinfo.txt"))
    r["stars"] = [dict(id=int(x[4]), m_drawn=float(x[5]), m_acc=float(x[6])) for x in sf]
    call = [c for c, n in enumerate(r["drew"]) for _ in range(n)]  # the collection each SFinfo row was written by
    r["rows_match"] = (len(call) == len(sf))
    for s, c in zip(r["stars"], call):
        s["call"] = c
    r["donors"] = [(int(x[1]), int(x[2]), float(x[3])) for x in rows(join(rundir, "output", "IMFinfo.txt"))]  # star ID, donor cell ID, mass [Msun]
    snaps = sorted(f for f in os.listdir(join(rundir, "output")) if f.startswith("snapshot_") and f.endswith(".hdf5"))
    r["t_last"] = None
    if snaps:
        with h5py.File(join(rundir, "output", snaps[-1]), "r") as f:
            r["t_last"] = float(f["Header"].attrs["Time"])
    return r


@pytest.fixture(scope="module")
def binary():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME, extra_config_flags=("TEST_IMF_FAILED_DRAW_RESTORE_CHECK",))
    finally:
        os.chdir(cwd)
    return join(TEST_DIR, "GIZMO")


def run(binary, label):
    """one run per label, made when a test first asks for it"""
    if label in _results:
        return _results[label]
    mode, over = RUNS[label]
    d = join(OUT, label)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(join(d, "output"))
    os.symlink(REPO, join(d, "gizmo"))  # the parameter file reads the tables under gizmo/
    make_ics(join(d, f"{TEST_NAME}_ics.hdf5"))
    write_params(join(d, "run.params"), mode, over)
    with open(join(d, "run.log"), "w") as log:
        p = subprocess.Popen(mpi_launch_command(NRANKS) + [binary, "run.params"], stdout=log, stderr=subprocess.STDOUT, cwd=d)
        try:
            rc = p.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.terminate(); p.wait()
            rc = -1
    r = _results[label] = parse(d, rc, mode, over)
    kept = len(r["stars"])
    print(f"RESULT {label}: exit {rc}, ENDRUN {r['endrun']}, last snapshot t {r['t_last']}, steps {len(r['times'])}, collections {len(r['n_new'])}, "
          f"stars spawned {sum(r['n_new'])}, kept {kept}, failed draws {r['failed']}, own-cell takes {sum(o[1] for o in r['own'])}, "
          f"cells taken whole {sum(o[2] for o in r['own'])}, donor rows {len(r['donors'])}")
    return r


def finished(r):
    assert r["rc"] == 0 and r["endrun"] == 0 and r["ended"] == 1, f"RUN STOPPED: exit {r['rc']}, ENDRUN {r['endrun']}, end line {r['ended']} ({r['dir']}/run.log)"
    assert r["t_last"] is not None and abs(r["t_last"] / r["t_max"] - 1) < 1e-6, f"RUN INCOMPLETE: last snapshot at {r['t_last']}, TimeMax {r['t_max']}"
    assert r["checks"] and r["rows_match"], f"RUN INCOMPLETE: {len(r['checks'])} collection checks; SFinfo rows {len(r['stars'])} against {sum(r['drew'])} logged"
    return r


def once(r):
    """stars whose ID occurs once in the run (a star carries its cell's ID, and a cell can form stars again): ID -> star"""
    n = {}
    for s in r["stars"]:
        n[s["id"]] = n.get(s["id"], 0) + 1
    return {s["id"]: s for s in r["stars"] if n[s["id"]] == 1}


def donors_of(r):
    """donor rows of the stars whose ID occurs once: star ID -> [(donor cell ID, mass)]"""
    u = once(r)
    d = {i: [] for i in u}
    for star, cell, dm in r["donors"]:
        if star in d:
            d[star].append((cell, dm))
    return u, d


@pytest.mark.parametrize("label", sorted(RUNS))
def test_mass_conserved(binary, label):
    r = finished(run(binary, label))
    worst = {k: max(abs(c[k]) for c in r["checks"]) for k in ("tot_dM", "cell_dM", "grant_sum", "dup_keys", "orphan_grants", "max_per_parent")}
    rep = check_conservation_traces(join(r["dir"], "output"), require_energy=False)
    print(f"RESULT {label}: collections checked {len(r['checks'])}, " + " ".join(f"{k}={v:.3g}" for k, v in worst.items()) + f"; mass trace ok {rep.ok}")
    assert len(r["stars"]) >= 20, f"SET-UP: {len(r['stars'])} stars kept, fewer than 20"
    assert worst["tot_dM"] <= 1e-13, f"MASS: gas plus new stars changed mass in a collection by {worst['tot_dM']:.3e}"
    assert worst["cell_dM"] <= 1e-12, f"MASS: a cell does not end with its mass less what it gave ({worst['cell_dM']:.3e})"
    assert worst["grant_sum"] <= 1e-12, f"MASS: what the cells gave to a star is not what the star collected ({worst['grant_sum']:.3e})"
    assert worst["dup_keys"] == 0 and worst["orphan_grants"] == 0, "MASS: two stars share a key, or a cell gave to no star"
    assert rep.ok, "MASS TRACE: " + rep.summary()


@pytest.mark.parametrize("label", sorted(RUNS))
def test_stars_hold_drawn_mass(binary, label):
    r = finished(run(binary, label))
    assert r["stars"], "SET-UP: no star was kept"
    heavy = [s for s in r["stars"] if s["m_acc"] > s["m_drawn"] + PRINT]
    light = [s for s in r["stars"] if s["m_acc"] < 0.99 * s["m_drawn"] - PRINT]
    off = max(abs(s["m_acc"] / s["m_drawn"] - 1) for s in r["stars"])
    print(f"RESULT {label}: stars {len(r['stars'])}, largest offset from the drawn mass {off:.2e}, above {len(heavy)}, more than 1% below {len(light)}")
    assert not heavy and not light, f"DRAWN MASS: {len(heavy)} stars above their drawn mass, {len(light)} more than 1% below"


@pytest.mark.parametrize("label", ["mode1", "high1"])
def test_mode1_own_cell_first(binary, label):
    r = finished(run(binary, label))
    assert len(r["own"]) == len(r["n_new"]) and all(o[0] == 1 and o[1] == n for o, n in zip(r["own"], r["n_new"])), \
        f"OWN CELL: {sum(o[1] for o in r['own'])} of {sum(r['n_new'])} new stars took mass from their own cell"
    u, d = donors_of(r)
    single = [i for i in d if len(d[i]) == 1]
    multi = [i for i in d if len(d[i]) > 1]
    whole = sum(o[2] for o in r["own"])
    other = [i for i in single if d[i][0][0] != i]
    wrong = [i for i in single if abs(u[i]["m_acc"] - d[i][0][1]) > PRINT or d[i][0][1] > u[i]["m_drawn"] + PRINT or d[i][0][1] < 0.99 * u[i]["m_drawn"] - PRINT]
    print(f"RESULT {label}: stars with an ID of their own {len(u)}, with one donor {len(single)}, with more {len(multi)}, cells taken whole {whole}, "
          f"one donor that is not the own cell {len(other)}, one donor and not the drawn mass to 1% {len(wrong)}")
    assert len(single) >= 10, f"SET-UP: {len(single)} stars with one donor"
    assert len(multi) <= whole, f"OWN CELL: {len(multi)} stars took gas from several cells, but only {whole} cells were taken whole"
    assert not other and not wrong, f"OWN CELL: {len(other)} stars with one donor that is not their own cell, {len(wrong)} that do not hold their drawn mass"


@pytest.mark.parametrize("label", ["mode1", "high1"])
def test_mode1_cell_gives_to_one_star(binary, label):
    r = finished(run(binary, label))
    u, d = donors_of(r)
    gave = {}  # (collection, donor cell) -> stars
    for i, lst in d.items():
        for cell, _ in lst:
            gave.setdefault((u[i]["call"], cell), set()).add(i)
    shared = [k for k, v in gave.items() if len(v) > 1]
    multi = sum(1 for i in d if len(d[i]) > 1)
    print(f"RESULT {label}: donor cells checked {len(gave)}, stars with several donors {multi}, cells that gave to two stars in one collection {len(shared)}")
    if label == "high1":
        assert multi >= 1, "SET-UP: no star took gas beyond its own cell"
    assert not shared, f"ONE STAR PER DONOR: {len(shared)} cells gave to more than one star in one collection"


def test_mode1_one_star_per_cell_and_step(binary):
    r1, r2, r0 = finished(run(binary, "high1")), finished(run(binary, "high2")), finished(run(binary, "mode1"))
    m1, m2, m0 = (max(c["max_per_parent"] for c in r["checks"]) for r in (r1, r2, r0))
    print(f"RESULT most stars of one cell in one step: mode 1 high rate {m1:.0f}, mode 2 high rate {m2:.0f}, mode 1 {m0:.0f}")
    assert m2 >= 2, f"SET-UP: at the high rate mode 2 forms at most {m2:.0f} star per cell and step"
    assert m1 == 1 and m0 == 1, f"ONE STAR PER CELL: mode 1 formed {max(m1, m0):.0f} stars of one cell in one step"


def test_mode1_sf_timestep_limit(binary):
    r1, r2 = finished(run(binary, "high1")), finished(run(binary, "high2"))
    s1, s2 = np.diff([0.0] + r1["times"]), np.diff([0.0] + r2["times"])
    s1, s2 = s1[s1 > 0], s2[s2 > 0]
    print(f"RESULT high rate, steps: mode 1 first {s1[0]:.4g}, second {s1[1] if len(s1) > 1 else float('nan'):.4g} ({len(s1)} steps); "
          f"mode 2 first {s2[0]:.4g}, second {s2[1] if len(s2) > 1 else float('nan'):.4g} ({len(s2)} steps)")
    assert len(s2) >= 2 and abs(s2[1] / s2[0] - 1) < 1e-9 and abs(s1[0] / s2[0] - 1) < 1e-9, "SET-UP: without the limit the second step is not as long as the first"
    assert len(s1) >= 2 and s1[1] <= 0.5 * s1[0] * (1 + 1e-9), f"TIMESTEP LIMIT: mode 1 takes a second step of {s1[1] if len(s1) > 1 else float('nan'):.4g} after a first step of {s1[0]:.4g}"


@pytest.mark.parametrize("label", ["mode2", "high2"])
def test_mode2_heavy_star_takes_its_cell(binary, label):
    r = finished(run(binary, label))
    takes, whole = sum(o[1] for o in r["own"]), sum(o[2] for o in r["own"])
    heavy = sum(1 for s in r["stars"] if s["m_drawn"] > 1.5 * M_CELL)
    print(f"RESULT {label}: stars kept {len(r['stars'])}, drawn above 1.5 cell masses {heavy}, own-cell takes {takes}, cells taken whole {whole}")
    assert all(o[0] == 2 for o in r["own"]) and takes == whole, f"WHOLE CELL: {takes} stars took from their own cell directly, {whole} cells were taken whole"
    assert whole >= 1, "WHOLE CELL: no star took its whole cell"


def test_mode0_does_not_use_the_own_cell_pass(binary):
    r = finished(run(binary, "mode0"))
    print(f"RESULT mode0: own-cell lines {len(r['own'])}, stars kept {len(r['stars'])}")
    assert not r["own"], "MODE 0: the own-cell pass ran"
