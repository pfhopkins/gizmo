"""stella_restart_reread: a run continued from its restart files takes the star formation thresholds from the parameter file.

Stella molecular-cloud configuration (Config_stella_cloud.sh; the density cut is not compiled, stars form on the Jeans path only:
M_J < FacSfThreshMJ x DesNumNgb x cell mass). Periodic 1.05 pc box of 16^3 gas cells of 1 Msun at rest, n_H about 1e5 cm^-3, 10 K,
molecular: the Jeans mass is a few Msun, the bar at FacSfThreshMJ = 1 is 32 Msun; the free-fall time is 136 kyr (1.4e-4).

  part A      from the IC to t1 = 2e-5 with FacSfThreshMJ = 0 (no star can form); the run ends and writes its restart files;
  changed     A continued from the restart files to 4e-5, parameter file with FacSfThreshMJ = 1 and the later TimeMax;
  unchanged   A continued from the restart files to 4e-5, parameter file with the later TimeMax only.

Bars, set before the first run. Stars are counted as star particles in the last snapshot, never from the gas star formation rate.
  T1 part A ends at t1 with 0 stars and one restart file per rank;
  T2 the changed continuation ends at 4e-5 with at least 1 star, every formation time >= t1 (with T1: all formed after t1);
  T3 the unchanged continuation ends at 4e-5 with 0 stars;
  T4 all three parts exit 0, reach their TimeMax and print no ENDRUN.
Expected with the threshold kept from the restart files: T2 fails with 0 stars.
At eps_ff = 0.5 the changed continuation turns about 0.5 x 0.14 x 4096 Msun into stars: several hundred stars against the bar of 1."""

import os
import shutil
import subprocess
from os.path import abspath, dirname, join

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, mpi_launch_command

TEST_NAME = "stella_restart_reread"
TEST_DIR = dirname(abspath(__file__))
REPO = abspath(join(TEST_DIR, "..", ".."))
OUT = join(TEST_DIR, "output")
NRANKS = 2
T1, T_END = 2.0e-5, 4.0e-5  # code time; T_END = 2 T1: the integer timeline doubles once
FAC_CLOSED, FAC_OPEN = 0, 1.0  # FacSfThreshMJ
N_SIDE, BOX_PC, M_CELL, T_GAS, MU = 16, 1.05, 1.0, 10.0, 2.33  # cells per side, pc, Msun, K, mean molecular weight
X_H2, X_HP, X_CO = 0.4999, 1.0e-6, 1.4e-5  # tracked abundances per H nucleus
RUN_TIMEOUT = 1800  # s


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


def write_params(fname, **over):
    """the committed parameter file with the given lines replaced"""
    out = []
    for l in open(join(TEST_DIR, f"{TEST_NAME}.params")):
        key = l.split()[0] if l.split() else ""
        out.append(f"{key} {over.pop(key)}\n" if key in over else l)
    assert not over, f"not in the parameter file: {sorted(over)}"
    open(fname, "w").writelines(out)


def run_gizmo(rundir, params, restart):
    """restart: continue from the restart files (GIZMO's second argument 1)"""
    cmd = mpi_launch_command(NRANKS) + [join(TEST_DIR, "GIZMO"), params] + (["1"] if restart else [])
    with open(join(rundir, "run.log"), "a") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=rundir)
        try:
            return p.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.terminate(); p.wait()
            return -1


def last_snapshot(rundir):
    """time, number of star particles and their formation times in the latest snapshot"""
    best = None
    for fn in sorted(f for f in os.listdir(join(rundir, "output")) if f.startswith("snapshot_") and f.endswith(".hdf5")):
        with h5py.File(join(rundir, "output", fn), "r") as f:
            t = float(f["Header"].attrs["Time"])
            if best is None or t >= best["t"]:
                sft = f["PartType4/StellarFormationTime"][:] if "PartType4" in f else np.zeros(0)
                best = dict(t=t, file=fn, nstar=int(f["Header"].attrs["NumPart_Total"][4]), sft=np.asarray(sft, dtype=float),
                            ngas=int(f["Header"].attrs["NumPart_Total"][0]))
    return best


def part(rundir, rc, t_max):
    text = open(join(rundir, "run.log")).read()
    d = dict(rc=rc, endrun=text.count("ENDRUN"), ended=text.count("Simulation ends."), t_max=t_max, snap=last_snapshot(rundir), dir=rundir,
             restart_files=sum(os.path.exists(join(rundir, "output", "restartfiles", f"restart.{k}")) for k in range(NRANKS)))
    return d


@pytest.fixture(scope="module")
def parts():
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        pytest.skip("builds GIZMO")
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        build_gizmo_for_test(TEST_NAME)
    finally:
        os.chdir(cwd)
    shutil.rmtree(OUT, ignore_errors=True)
    a, b, c = (join(OUT, d) for d in ("part_a", "changed", "unchanged"))
    os.makedirs(join(a, "output"))
    os.symlink(REPO, join(a, "gizmo"))  # the parameter file reads the tables under gizmo/
    make_ics(join(a, f"{TEST_NAME}_ics.hdf5"))
    write_params(join(a, "a.params"))
    res = {"a": part(a, run_gizmo(a, "a.params", restart=False), T1)}
    for d in (b, c):  # both continuations start from the same restart files
        shutil.copytree(a, d, symlinks=True)
    write_params(join(b, "b.params"), FacSfThreshMJ=FAC_OPEN, TimeMax=T_END)
    write_params(join(c, "c.params"), TimeMax=T_END)
    n_a = len(open(join(a, "run.log")).read())
    for key, d, par in (("b", b, "b.params"), ("c", c, "c.params")):
        rc = run_gizmo(d, par, restart=True)
        res[key] = part(d, rc, T_END)
        text = open(join(d, "run.log")).read()[n_a:]  # the continued part only
        res[key]["endrun"], res[key]["ended"] = text.count("ENDRUN"), text.count("Simulation ends.")
    for key, name in (("a", "part A"), ("b", "changed"), ("c", "unchanged")):
        r, s = res[key], res[key]["snap"]
        born = f", formation times {s['sft'].min():.4e} to {s['sft'].max():.4e}" if s and len(s["sft"]) else ""
        print(f"RESULT {name}: exit {r['rc']}, ENDRUN {r['endrun']}, restart files {r['restart_files']}, last snapshot "
              + (f"{s['file']} t {s['t']:.4e}, gas {s['ngas']}, stars {s['nstar']}{born}" if s else "none"))
    for d in (a, b, c):  # restart files are not kept
        shutil.rmtree(join(d, "output", "restartfiles"), ignore_errors=True)
    return res


def at_end(r):
    return r["snap"] is not None and abs(r["snap"]["t"] / r["t_max"] - 1) < 1e-6


def test_t1_part_a_has_no_stars_and_restart_files(parts):
    r = parts["a"]
    assert at_end(r), f"part A did not reach t1 ({r['dir']}/run.log)"
    assert r["snap"]["nstar"] == 0, f"{r['snap']['nstar']} stars with the Jeans path closed"
    assert r["restart_files"] == NRANKS, f"{r['restart_files']} of {NRANKS} restart files"


def test_t2_changed_threshold_forms_stars(parts):
    r = parts["b"]
    assert at_end(r), f"the changed continuation did not reach its TimeMax ({r['dir']}/run.log)"
    s = r["snap"]
    assert s["nstar"] >= 1, "no star formed: FacSfThreshMJ of the parameter file was not used after the restart"
    assert len(s["sft"]) == s["nstar"] and np.all(s["sft"] >= T1), f"formation times from {s['sft'].min():.4e}, before t1 = {T1:g}"


def test_t3_unchanged_threshold_forms_none(parts):
    r = parts["c"]
    assert at_end(r), f"the unchanged continuation did not reach its TimeMax ({r['dir']}/run.log)"
    assert r["snap"]["nstar"] == 0, f"{r['snap']['nstar']} stars with the Jeans path closed"


def test_t4_all_parts_end_cleanly(parts):
    for key in ("a", "b", "c"):
        r = parts[key]
        assert r["rc"] == 0 and r["endrun"] == 0 and r["ended"] == 1, f"part {key}: exit {r['rc']}, ENDRUN {r['endrun']}, ended {r['ended']} ({r['dir']}/run.log)"
