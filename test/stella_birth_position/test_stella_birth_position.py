"""stella_birth_position: a new star does not stay on the position of its parent cell or of another star.

A star is spawned as a copy of its parent cell and collects its mass afterwards. Where the parent cell survives, the star is set
0.01 of the parent's kernel radius off it, in a direction of its own; so is every further star born from one cell in one step.
A star that took its whole cell stays where the cell was: the cell is removed in the same step.

Stella molecular-cloud configuration plus the density cut. Periodic 1.05 pc box, 16^3 gas cells at rest, 10 K, molecular;
1 Msun per cell, 1.8 Msun in a block of 5^3 cells: the 27 inner cells of the block are 1.8 times denser than the rest.
Three regular runs from the initial conditions to 2e-5 (19.6 kyr), a snapshot at every step (6.25e-7):
  mode0      IMFAccretionMode 0, Jeans path;
  mode1_cut  IMFAccretionMode 1, Jeans path and the density cut at n_H = 1.75e5 cm^-3 (between the box and the block);
  mode2      IMFAccretionMode 2, Jeans path.

Each star is taken from the first snapshot that holds it and moved back by its age times its velocity: its position at birth.
Its parent is the gas cell with its ID (the nearest one, should a split have made two). The parent's position at birth is read
from the snapshot written at the birth time, before the star formed (exact unless the cell merged in that step), and also
taken from the later snapshot, moved back like the star.

Bars, set before the first run:
  B1 in every snapshot no two of the gas cells and stars have the same coordinates (bit for bit);
  B2 every star whose parent cell is still there was born 0.5 to 2 times 0.01 kernel radii from it (one of the two parent
     positions; 1.0 is expected, the kernel radius is read one step later). The floor of the distance, 2e-4 softening
     kernel radii, is 20 times smaller here;
  B3 stars born from one cell at one time are more than 1e-4 kernel radii apart at birth;
  B4 the total mass of gas and stars in the run's own mass record stays within 1e-12 of its first value;
  B5 the paths are used: at least 10 stars under B2 per run; in mode1_cut and mode2 at least one star whose parent cell is
     gone; in mode1_cut the centre cell of the block has a star by the second snapshot after the start;
  B6 every run exits 0, reaches its TimeMax and prints no ENDRUN.
Without the placement B2 fails (distance 0), and B1 where a star moves with its cell.
Reported, no bar: energy (kinetic and thermal) and centre of mass at the end, numbers of stars."""

import os
import shutil
import subprocess
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "stella_birth_position"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
OUT = join(TEST_DIR, "output")
NRANKS = 2
T_END, DT_SNAP = 2.0e-5, 6.25e-7  # code time
N_SIDE, BOX_PC, M_CELL, T_GAS, MU = 16, 1.05, 1.0, 10.0, 2.33  # cells per side, pc, Msun, K, mean molecular weight
M_BLOCK, BLOCK = 1.8, (6, 7, 8, 9, 10)  # Msun per cell of the block; its lattice indices along each axis (centre 8)
X_H2, X_HP, X_CO = 0.4999, 1.0e-6, 1.4e-5  # tracked abundances per H nucleus
N_CUT = 1.75e5  # cm^-3: the box is at 1.2e5, the inner block at 2.2e5 (kernel estimates)
CASES = {"mode0": dict(IMFAccretionMode=0), "mode1_cut": dict(IMFAccretionMode=1, nHcutoffSF=N_CUT), "mode2": dict(IMFAccretionMode=2)}
OFFSET = 0.01  # of the parent's kernel radius
RUN_TIMEOUT = 1800  # s
BOX = BOX_PC * 1e-3


def lattice_id(i, j, k):
    return (i * N_SIDE + j) * N_SIDE + k + 1


def make_ics(fname):
    """lattice of cold molecular gas at rest, solar composition, with the heavier block"""
    n = N_SIDE**3
    g = (np.arange(N_SIDE) + 0.5) * BOX / N_SIDE
    ea = np.zeros((n, 27), dtype=np.float32)
    ea[:, 1] = 0.275
    for k, x in {2: 2.53e-3, 3: 7.41e-4, 4: 6.13e-3, 5: 1.34e-3, 6: 7.57e-4, 7: 7.12e-4, 8: 3.31e-4, 9: 6.87e-5, 10: 1.38e-3}.items():
        ea[:, k] = x
    ea[:, 0] = 1.0 - ea.sum(axis=1)
    m = np.full((N_SIDE,) * 3, M_CELL)
    m[np.ix_(BLOCK, BLOCK, BLOCK)] = M_BLOCK
    npart = np.array([n, 0, 0, 0, 0, 0])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        h.attrs.update(BoxSize=BOX, NumPart_ThisFile=npart.astype(np.int32), NumPart_Total=npart.astype(np.uint32),
                       NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6), Time=0.0, Redshift=0.0, NumFilesPerSnapshot=1,
                       Flag_Sfr=1, Flag_Cooling=1, Flag_StellarAge=1, Flag_Metals=27, Flag_Feedback=1, Flag_DoublePrecision=0)
        p = f.create_group("PartType0")
        p["Coordinates"] = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        p["Velocities"] = np.zeros((n, 3), dtype=np.float32)
        p["Masses"] = (m.reshape(-1) / 1e10).astype(np.float32)
        p["ParticleIDs"] = np.arange(n, dtype=np.uint32) + 1  # lattice_id
        p["InternalEnergy"] = np.full(n, 1.5 * 1.3807e-16 * T_GAS / (MU * 1.6726e-24) / 1e10, dtype=np.float32)
        p["ElementAbundance"] = ea
        p["MagneticField"] = np.zeros((n, 3), dtype=np.float32)
        p["SGChemTracAbund"] = np.tile(np.array([X_H2, X_HP, X_CO], dtype=np.float32), (n, 1))  # H2, H+, CO


def write_params(fname, **over):
    """the committed parameter file with the given lines replaced"""
    out = []
    for l in open(join(TEST_DIR, f"{TEST_NAME}.params")):
        key = l.split()[0] if l.split() else ""
        out.append(f"{key} {over.pop(key)}\n" if key in over else l)
    assert not over, f"not in the parameter file: {sorted(over)}"
    open(fname, "w").writelines(out)


def run_gizmo(rundir, params):
    cmd = mpi_launch_command(NRANKS) + [join(TEST_DIR, "GIZMO"), params]
    with open(join(rundir, "run.log"), "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=rundir)
        try:
            return p.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.terminate(); p.wait()
            return -1


def wrap(d):
    """nearest periodic image of a separation"""
    return d - BOX * np.round(d / BOX)


def read_snapshot(fn):
    s = {}
    with h5py.File(fn, "r") as f:
        s["t"] = float(f["Header"].attrs["Time"])
        for name, grp in (("gas", "PartType0"), ("star", "PartType4")):
            d = {}
            if grp in f:
                g = f[grp]
                d = dict(id=g["ParticleIDs"][:].astype(np.int64), child=g["ParticleChildIDsNumber"][:].astype(np.int64),
                         x=g["Coordinates"][:].astype(np.float64), v=g["Velocities"][:].astype(np.float64), m=g["Masses"][:].astype(np.float64))
                if name == "gas":
                    d["h"] = g["KernelMaxRadius"][:].astype(np.float64)
                    d["u"] = g["InternalEnergy"][:].astype(np.float64)
                else:
                    d["sft"] = g["StellarFormationTime"][:].astype(np.float64)
            s[name] = d
    return s


def nearest_with_id(gas, pid, x):
    """index of and separation vector to the gas cell with this ID nearest to x (None: no such cell)"""
    if not gas:
        return None, None
    idx = np.nonzero(gas["id"] == pid)[0]
    if len(idx) == 0:
        return None, None
    d = wrap(gas["x"][idx] - x)
    k = int(np.argmin((d**2).sum(axis=1)))
    return int(idx[k]), d[k]


def analyse(rundir, rc):
    out = join(rundir, "output")
    text = open(join(rundir, "run.log")).read()
    r = dict(dir=rundir, rc=rc, endrun=text.count("ENDRUN"), ended=text.count("Simulation ends."), shared=[], ratios=[], bad=[], late=[],
             n_gone=0, sib_groups=0, sib_close=[], sib_min=np.inf, centre_star=False, t_last=-1.0, mass_dev=np.inf, n_snap=0)
    files = sorted(f for f in os.listdir(out) if f.startswith("snapshot_") and f.endswith(".hdf5"))
    snaps = sorted((read_snapshot(join(out, f)) for f in files), key=lambda s: s["t"])
    r["n_snap"] = len(snaps)
    seen, h_ref = set(), None
    for n, s in enumerate(snaps):
        gas, st = s["gas"], s["star"]
        r["t_last"] = s["t"]
        x_all = np.concatenate([d["x"] for d in (gas, st) if d]) if (gas or st) else np.zeros((0, 3))
        n_shared = len(x_all) - len(np.unique(x_all, axis=0))
        if n_shared:
            r["shared"].append((s["t"], n_shared))
        if gas and h_ref is None:
            h_ref = float(np.median(gas["h"]))
        if not st:
            continue
        keys = list(zip(st["id"].tolist(), st["child"].tolist(), st["sft"].tolist()))
        new = [k for k in range(len(keys)) if keys[k] not in seen]
        seen.update(keys)
        prev = snaps[n - 1] if n > 0 else None
        born = {}  # (ID, formation time) -> list of (birth position, kernel radius to compare with)
        for k in new:
            age = s["t"] - st["sft"][k]
            if not (-1e-3 * DT_SNAP <= age <= DT_SNAP * 1.001):  # the formation time is stored in single precision
                r["late"].append((keys[k], age))
                continue
            age = max(age, 0.0)
            xb = st["x"][k] - st["v"][k] * age
            if n <= 2 and st["id"][k] == lattice_id(8, 8, 8):
                r["centre_star"] = True
            ip, d = nearest_with_id(gas, st["id"][k], xb)
            h = gas["h"][ip] if ip is not None else h_ref
            born.setdefault((keys[k][0], keys[k][2]), []).append((xb, h))
            if ip is None:
                r["n_gone"] += 1
                continue
            seps = [np.sqrt(((d - gas["v"][ip] * age) ** 2).sum())]  # parent moved back from this snapshot
            if prev is not None and abs(prev["t"] - st["sft"][k]) <= 1e-3 * DT_SNAP:  # parent in the snapshot of the birth time
                jp, dp = nearest_with_id(prev["gas"], st["id"][k], xb)
                if jp is not None:
                    seps.insert(0, np.sqrt((dp**2).sum()))
            ratios = [x / (OFFSET * h) for x in seps]
            ok = [q for q in ratios if 0.5 <= q <= 2.0]
            r["ratios"].append(ok[0] if ok else ratios[0])
            if not ok:
                r["bad"].append((keys[k], ratios))
        for grp in born.values():
            if len(grp) < 2:
                continue
            r["sib_groups"] += 1
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    q = np.sqrt((wrap(grp[a][0] - grp[b][0]) ** 2).sum()) / grp[a][1]
                    r["sib_min"] = min(r["sib_min"], q)
                    if not q > 1e-4:
                        r["sib_close"].append(q)
    mb = np.loadtxt(join(out, "mass_balance.txt"), ndmin=2)
    if len(mb):
        r["mass_dev"] = float(np.max(np.abs(mb[:, 4] / mb[0, 4] - 1)))
    if snaps:
        s = snaps[-1]
        parts = [d for d in (s["gas"], s["star"]) if d]
        m = np.concatenate([d["m"] for d in parts]); x = np.concatenate([d["x"] for d in parts]); v = np.concatenate([d["v"] for d in parts])
        ang = 2 * np.pi * x / BOX  # periodic centre of mass
        com = np.arctan2((m[:, None] * np.sin(ang)).sum(0), (m[:, None] * np.cos(ang)).sum(0)) % (2 * np.pi) * BOX / (2 * np.pi)
        r["energy"] = float((0.5 * m * (v**2).sum(1)).sum() + (s["gas"]["m"] * s["gas"]["u"]).sum()) * 1e10  # Msun km^2 s^-2
        r["com_pc"] = com * 1e3
        r["n_star"] = len(s["star"]["m"]) if s["star"] else 0
        r["m_star"] = float(s["star"]["m"].sum() * 1e10) if s["star"] else 0.0
        r["n_gas"] = len(s["gas"]["m"])
    return r


@pytest.fixture(scope="module")
def runs():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME)
    finally:
        os.chdir(cwd)
    shutil.rmtree(OUT, ignore_errors=True)
    res = {}
    for case, over in CASES.items():
        d = join(OUT, case)
        os.makedirs(join(d, "output"))
        os.symlink(REPO, join(d, "gizmo"))  # the parameter file reads the tables under gizmo/
        make_ics(join(d, f"{TEST_NAME}_ics.hdf5"))
        write_params(join(d, "run.params"), **over)
        r = res[case] = analyse(d, run_gizmo(d, "run.params"))
        q = np.array(r["ratios"]) if r["ratios"] else np.array([np.nan])
        print(f"RESULT {case}: exit {r['rc']}, ENDRUN {r['endrun']}, snapshots {r['n_snap']}, last time {r['t_last']:.4e}, gas {r.get('n_gas')}, "
              f"stars {r.get('n_star')} with {r.get('m_star', 0):.4f} Msun; with a parent {len(r['ratios'])}, distance at birth "
              f"{np.nanmin(q):.6f} to {np.nanmax(q):.6f} x 0.01 h, outside 0.5-2: {len(r['bad'])}; parent gone {r['n_gone']}; cells with "
              f"several stars at one time {r['sib_groups']}, smallest distance {r['sib_min']:.3e} h; snapshots with shared positions "
              f"{len(r['shared'])}; first seen too late {len(r['late'])}; centre cell star {r['centre_star']}; mass deviation {r['mass_dev']:.3e}")
        if "energy" in r:
            print(f"RESULT {case} end state: kinetic + thermal energy {r['energy']:.12e} Msun km^2/s^2, centre of mass "
                  f"{r['com_pc'][0]:.12e} {r['com_pc'][1]:.12e} {r['com_pc'][2]:.12e} pc")
        shutil.rmtree(join(d, "output", "restartfiles"), ignore_errors=True)
    return res


@pytest.mark.parametrize("case", sorted(CASES))
def test_b1_no_shared_position(runs, case):
    r = runs[case]
    assert r["n_snap"] > 1 and not r["shared"], f"{case}: particles on one position in {len(r['shared'])} snapshots, first (time, pairs) {r['shared'][:3]}"


@pytest.mark.parametrize("case", sorted(CASES))
def test_b2_star_is_off_its_surviving_parent(runs, case):
    r = runs[case]
    assert not r["late"], f"{case}: {len(r['late'])} stars first seen more than a step after birth, e.g. {r['late'][:2]}"
    assert not r["bad"], (f"{case}: {len(r['bad'])} of {len(r['ratios'])} stars are not 0.5 to 2 x 0.01 kernel radii from their parent cell at birth, "
                          f"e.g. (ID, child, time), distances in 0.01 h: {r['bad'][:3]}")


@pytest.mark.parametrize("case", sorted(CASES))
def test_b3_stars_of_one_cell_are_apart(runs, case):
    r = runs[case]
    assert not r["sib_close"], f"{case}: {len(r['sib_close'])} pairs of stars born from one cell at one time within 1e-4 h: {r['sib_close'][:3]}"


@pytest.mark.parametrize("case", sorted(CASES))
def test_b4_mass(runs, case):
    r = runs[case]
    assert r["mass_dev"] <= 1e-12, f"{case}: total mass of gas and stars moves by {r['mass_dev']:.3e}"


@pytest.mark.parametrize("case", sorted(CASES))
def test_b5_paths_are_used(runs, case):
    r = runs[case]
    assert len(r["ratios"]) >= 10, f"{case}: {len(r['ratios'])} stars with a surviving parent cell, at least 10 are needed"
    if case != "mode0":
        assert r["n_gone"] >= 1, f"{case}: no star took its whole cell"
    if case == "mode1_cut":
        assert r["centre_star"], "no star from the centre cell of the block in the first two steps: the density cut did not act"


@pytest.mark.parametrize("case", sorted(CASES))
def test_b6_run_ends_cleanly(runs, case):
    r = runs[case]
    assert r["rc"] == 0 and r["endrun"] == 0 and r["ended"] == 1 and abs(r["t_last"] / T_END - 1) < 1e-6, \
        f"{case}: exit {r['rc']}, ENDRUN {r['endrun']}, ended {r['ended']}, last snapshot at {r['t_last']:.4e} ({r['dir']}/run.log)"
