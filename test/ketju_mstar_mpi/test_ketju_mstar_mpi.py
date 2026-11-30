"""ketju_mstar_mpi: MSTAR's MPI sharing (the default: a region integrated by all its compute tasks together) against
KETJU_MSTAR_SINGLE_TASK (the region integrated by one task) on 4 MPI ranks.

256 circular binaries in a Plummer sphere (make_ketju_mstar_mpi_ics.py); KetjuRegionRadius 0.1 pc merges neighbouring binaries
into regions of 4+ members and KetjuMinParticlesPerTask 2 gives them several compute tasks. The shared arm lowers the
sharing threshold to 4 bodies (KETJU_MSTAR_MPI_MIN_N=4) so these regions are shared. See README.md.
  - the log shows shared integrations (every region with several compute tasks shared by all of them, none in the
    single-task build), and every MSTAR call whose input appears in both arms gave the same output, bit for bit;
  - energy: the code's own double-precision direct sum (ETOT_INCODE lines, OUTPUT_STAR_ENERGY_DIRECT_SUM in Config.sh) stays within
    ENERGY_BAR in both arms;
  - CPU builds: control (single task twice) and shared vs single task, every snapshot bitwise equal.
  - GPU builds (every logged call must be on the device engine): a GPU run of this problem is not bitwise reproducible, see
    GPU_SNAPSHOT_TOL; snapshot 000 bitwise, 001 within GPU_SNAPSHOT_TOL, later snapshots are not compared.
"""
import glob
import importlib.util
import re
import shutil
import subprocess
import sys
from os import path

import pytest

from gizmo.test import build_and_run_test, variant_output_dir, variant_suffix

TEST_NAME = "ketju_mstar_mpi"
TEST_DIR = f"test/{TEST_NAME}"
IC_FILE = f"{TEST_DIR}/{TEST_NAME}_ics.hdf5"
NUM_MPI_RANKS = 4
N_BINARIES = 256
# one log line per MSTAR call of a region with 4+ bodies; GPU builds: every such region on the device engine (no effect
# in CPU builds)
TIMING = ("TEST_KETJU_MSTAR_TIMING=4", "KETJU_KOKKOS_DEVICE_MIN_N=4")
SINGLE = ("KETJU_MSTAR_SINGLE_TASK",) + TIMING
MPI = ("KETJU_MSTAR_MPI_MIN_N=4",) + TIMING
CONTROL_DIR = f"{TEST_DIR}/output_control"
# largest |dE/|E0|| of the ETOT_INCODE lines (as test/ketju_binary test_energy_lines). Measured on CPU (Viper, 4 ranks x 1
# thread): 3.155e-6 at t = 0.324 in both arms (2.0e-6 at t = 0.648); the bar is about three times that.
ENERGY_BAR = 1e-5
# GPU builds only. MSTAR's sharing is bitwise on the device too (MSTAR's own tests/mpi_share.cpp: shared = unshared bit for
# bit on the device engine, 1/2/4 tasks; here: equal call inputs give equal outputs), but a GPU run of this problem is not
# bitwise reproducible: the single-task binary run 8 times on one node (MI300A, ROCm 7.1, 4 ranks x 1 thread) gave
# snapshot 000 identical in all 28 pairs, snapshot 001 identical in 15 and otherwise within 6.7e-7 (largest difference of
# any floating-point dataset in units of that dataset's largest value), and at snapshot 002 two runs differed from the
# others by 0.70 in velocity: the binaries' orbits amplify the difference to order one, so snapshots after 001 cannot be
# compared. The tolerance for 001 is about ten times the measured spread.
GPU_SNAPSHOT_TOL = 1e-5
TIMING_LINE = re.compile(r"KETJU MSTAR TIMING: n (\d+) comm (\d+) sharing (\d+) .* engine (host|device) in (\w+) out (\w+)")
ETOT_LINE = re.compile(r"ETOT_INCODE: t=(\S+) E=\S+ dE/\|E0\|=(\S+)")


def _ensure_ic():
    if path.isfile(IC_FILE):
        return
    spec = importlib.util.spec_from_file_location("make_ketju_mstar_mpi_ics", f"{TEST_DIR}/make_ketju_mstar_mpi_ics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.make_plummer_binaries_ics(N_binaries=N_BINARIES, m_star=1.0, a_cluster=1.0, binary_separation_au=1000.0,
                                  boxsize=300.0, seed=42, outfile=IC_FILE)


def _snapshots(d):
    snaps = sorted(glob.glob(d + "/snapshot_*.hdf5"))
    assert len(snaps) >= 2, f"no snapshots in {d}"
    return snaps


def _compare(da, db, log, label, gpu):
    """CPU: every snapshot bitwise; GPU: snapshot 000 bitwise, 001 within GPU_SNAPSHOT_TOL, later ones not compared"""
    a, b = _snapshots(da), _snapshots(db)
    assert [path.basename(s) for s in a] == [path.basename(s) for s in b], f"{label}: different snapshot sets"
    ok, out = True, ""
    for i, (sa, sb) in enumerate(zip(a, b)):
        if gpu and i > 1:
            break
        tol = ["--tol", str(GPU_SNAPSHOT_TOL)] if gpu and i == 1 else []
        res = subprocess.run([sys.executable, f"{TEST_DIR}/compare_snaps.py"] + tol + [sa, sb], capture_output=True, text=True)
        out += res.stdout + res.stderr
        ok = ok and res.returncode == 0
    log.write(f"== {label}\n{out}")
    return ok, out


def _calls(tag, flags):
    """(n, comm size, sharing tasks, engine, input hash, output hash) of every logged MSTAR call of the run just made with
    these flags; its log is kept as <tag>.err."""
    err = f"{TEST_DIR}/test_{TEST_NAME}{variant_suffix(flags)}.err"  # the call log goes to stderr
    shutil.copy(err, f"{TEST_DIR}/{TEST_NAME}_{tag}.err")
    return [tuple(map(int, m[:3])) + m[3:] for m in TIMING_LINE.findall(open(err).read())]


def _energy(flags):
    """(t, dE/|E0|) of every ETOT_INCODE line of the run just made with these flags (stdout of rank 0)"""
    out = open(f"{TEST_DIR}/test_{TEST_NAME}{variant_suffix(flags)}.out").read()
    return [(float(t), float(d)) for t, d in ETOT_LINE.findall(out)]


def test_ketju_mstar_mpi():
    _ensure_ic()
    build_and_run_test(TEST_NAME, NUM_MPI_RANKS, 1, SINGLE)
    shutil.rmtree(CONTROL_DIR, ignore_errors=True)
    shutil.move(variant_output_dir(TEST_NAME, SINGLE), CONTROL_DIR)
    build_and_run_test(TEST_NAME, NUM_MPI_RANKS, 1, SINGLE)
    off, e_off = _calls("off", SINGLE), _energy(SINGLE)
    assert any(c > 1 for n, c, s, *_ in off), "no region got several compute tasks: nothing to share"
    assert all(s == 1 for n, c, s, *_ in off), "KETJU_MSTAR_SINGLE_TASK shared an integration"
    build_and_run_test(TEST_NAME, NUM_MPI_RANKS, 1, MPI)
    on, e_on = _calls("on", MPI), _energy(MPI)
    shared = [x for x in on if x[2] > 1]
    assert shared and all(s == c for n, c, s, *_ in shared), f"{len(shared)} shared calls of {len(on)}"
    assert all(s > 1 for n, c, s, *_ in on if c > 1), "a region with several compute tasks was not shared"
    gpu = any(x[3] == "device" for x in off + on)
    if gpu:  # KETJU_KOKKOS_DEVICE_MIN_N=4: every logged call must have run on the device engine
        assert all(x[3] == "device" for x in off + on), "GPU build: a logged MSTAR call ran on the host engine"
    out_of = {}  # input hash -> output hash over both arms: equal inputs must give equal outputs
    clash = [x for x in off + on if out_of.setdefault(x[4], x[5]) != x[5]]
    common = len({x[4] for x in off} & {x[4] for x in on})
    common_shared = len({x[4] for x in off} & {x[4] for x in shared})  # single-task call inputs met again by a shared call
    base = variant_output_dir(TEST_NAME, SINGLE)
    with open(f"{TEST_DIR}/{TEST_NAME}_compare.txt", "w") as log:
        log.write(f"MSTAR calls logged (rank 0 of the region's tasks, 4+ bodies): single task {len(off)}, with several compute tasks "
                  f"{sum(x[1] > 1 for x in off)}; default {len(on)}, shared {len(shared)}, largest shared region "
                  f"{max(x[0] for x in shared)} bodies on {max(x[2] for x in shared)} tasks; shared calls on the device engine "
                  f"{sum(x[3] == 'device' for x in shared)}; call inputs in both arms {common} (shared in the default arm {common_shared}), with different outputs {len(clash)}\n"
                  f"ETOT_INCODE max |dE/|E0||: single task {max((abs(d) for t, d in e_off), default=-1):.3e} ({len(e_off)} lines), "
                  f"shared {max((abs(d) for t, d in e_on), default=-1):.3e} ({len(e_on)} lines), bar {ENERGY_BAR:g}\n"
                  f"snapshots compared {'000 bitwise, 001 within %g (GPU build)' % GPU_SNAPSHOT_TOL if gpu else 'bitwise'}\n")
        assert common_shared > 0 and not clash, \
            f"MSTAR call inputs in both arms: {common}, shared in the default arm: {common_shared}, with different outputs: {len(clash)}"
        for label, e in (("single task", e_off), ("shared", e_on)):
            assert len(e) >= 2, f"{label}: no ETOT_INCODE lines"
            assert max(abs(d) for t, d in e) < ENERGY_BAR, f"{label}: energy error {max(abs(d) for t, d in e):.3e}"
        ok, txt = _compare(CONTROL_DIR, base, log, "control: single task twice", gpu)
        assert ok, f"the single-task code is not reproducible, nothing can be judged:\n{txt[-2000:]}"
        ok, txt = _compare(base, variant_output_dir(TEST_NAME, MPI), log, "shared vs single task", gpu)
        assert ok, f"MPI sharing changed the results:\n{txt[-3000:]}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
