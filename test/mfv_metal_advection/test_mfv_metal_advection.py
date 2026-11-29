"""MFV metal advection (STL-513): the metals that move with the MFV mass flux into the receiving neighbour j.

hydro/hydro_evaluate.h books the metal flux into i for every species (+=); for j (mass flowing from i to j, j active) the original
line writes one slot only, the k left by the preceding loop (k = 3), with =. With METALS alone (one species) that slot is outside
the metal slots. MFV_METAL_FLUX_ALL_SPECIES_TO_RECEIVER (off by default) books every species with +=, as for i.
Periodic box (the turb_diff_metals step IC), no diffusion, METALS only:
  equal steps: one temperature, density twice as high for x < L/2 (pressure jump drives the flow; one timestep for all cells)
  individual steps: the hot / cold IC (cells in different timebins)
Bars, set before the first run (reports/subfind_hbt_study.md 23.1, owed7):
  fix, equal steps: sum M Z at every snapshot = initial to 1e-12 (relative), Z inside the IC range (1e-12), gas mass to 1e-12
  original line, equal steps (premise): sum M Z off by more than 1e-9 at some snapshot, or the run fails
  individual steps, both builds: printed only (MFV advection with individual timesteps is not claimed exact here)
"""

import glob
import os
import shutil
import sys

import h5py
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "turb_diff_metals"))
from gizmo.test import build_gizmo_for_test, run_test
from make_turb_diff_metals_ics import make_ics

TEST_NAME = "mfv_metal_advection"
TEST_DIR = f"test/{TEST_NAME}"
FIX = ("MFV_METAL_FLUX_ALL_SPECIES_TO_RECEIVER",)
_last = None


def write_ics(path, equal_steps):
    if equal_steps:
        make_ics(path, T_cold=1e4, T_hot=1e4)
        with h5py.File(path, "r+") as f:
            p = f["PartType0"]; x = p["Coordinates"][:, 0]; m = p["Masses"][:]
            m[x < 0.25] *= 2.0; p["Masses"][...] = m
    else:
        make_ics(path)


def totals(snap):
    with h5py.File(snap, "r") as f:
        p = f["PartType0"]; m = p["Masses"][:].astype(np.float64); Z = p["Metallicity"][:]
        Z = (Z[:, 0] if Z.ndim == 2 else Z).astype(np.float64)
    return m.sum(), (m * Z).sum(), Z.min(), Z.max()


def run_case(tag, fix, equal_steps):
    global _last
    key = fix
    if _last != key or not os.path.isfile(f"{TEST_DIR}/GIZMO"):
        build_gizmo_for_test(TEST_NAME, 0, FIX if fix else ())
        _last = key
    cwd = os.getcwd(); os.chdir(TEST_DIR)
    try:
        out = f"output_{tag}"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        ic = f"ics_{tag}"; write_ics(f"{ic}.hdf5", equal_steps)
        M0, MZ0, zmin, zmax = totals(f"{ic}.hdf5")
        ok = True
        try:
            run_test(TEST_NAME, 4, 0, param_overrides={"InitCondFile": ic, "OutputDir": out}, restart_flag=2)
        except Exception as e:  # a crash counts for the premise case
            print("RUN FAILED %s: %s" % (tag, e)); ok = False
        rows = [totals(s) for s in sorted(glob.glob(f"{out}/snapshot_*.hdf5"))]
    finally:
        os.chdir(cwd)
    dMZ = max((abs(r[1] - MZ0) / MZ0 for r in rows), default=np.inf)
    dM = max((abs(r[0] - M0) / M0 for r in rows), default=np.inf)
    zr = (min((r[2] for r in rows), default=-1), max((r[3] for r in rows), default=-1))
    print("CASE %s: run ok %s, %d snapshots, max |dMZ|/MZ %.3e, max |dM|/M %.3e, Z range %.6e..%.6e (IC %.6e..%.6e)" % (tag, ok, len(rows), dMZ, dM, zr[0], zr[1], zmin, zmax))
    return ok, len(rows), dMZ, dM, zr, (zmin, zmax)


def test_fix_equal_steps_conserves_metals():
    ok, n, dMZ, dM, zr, z0 = run_case("fix_equal", True, True)
    assert ok and n > 2
    assert dMZ <= 1e-12 and dM <= 1e-12
    assert zr[0] >= z0[0] * (1 - 1e-12) and zr[1] <= z0[1] * (1 + 1e-12)


def test_original_line_equal_steps_premise():
    ok, n, dMZ, dM, zr, z0 = run_case("orig_equal", False, True)
    assert (not ok) or dMZ > 1e-9, "the original line conserves metals here: no defect shown"


@pytest.mark.parametrize("fix", [True, False])
def test_individual_steps_report(fix):
    run_case("indiv_%s" % ("fix" if fix else "orig"), fix, False)
