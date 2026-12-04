"""Restart-file (flag 1) resumes of a spawning wind must reproduce the uninterrupted run bit for bit.

The tree is rebuilt when the cells inserted into it since its build exceed 1% of the particles. This
setup makes that the tree's only rebuild trigger: a 16^3 box (1% = 41 cells), a 100 Msun star spawning
wind cells of 1.9e-4 Msun (about 4 per 10 steps), and TreeDomainUpdateFrequency 10, so the force-count
cadence never fires first. An insertion-triggered rebuild then comes about every 100 steps (every 1e-4 in
time), and a resume taken between two of them must keep the count of insertions already made, or it
rebuilds later than the run it continues.

Pure MPI (no OPENMP flag), as STARFORGE runs, so the build uses pair-once hydro; that makes the result
depend on the order of the active-particle list, which a resume must also reproduce.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from gizmo.test import build_gizmo_for_test, default_mpi_ranks, mpi_launch_command, write_params_with_overrides

TEST_NAME = "wind_singlestar"
TEST_DIR = Path(__file__).parent
IC_NAME = "wind_singlestar_resume_ics"  # its own IC file: the other wind tests regenerate theirs at their resolution
RES = 16
MDOT, V_WIND = 1e-4, 3000.0  # Msun/yr, km/s: as the adiabatic wind test
STOPS = (3, 5, 7)  # stop (restart files written) once each of these snapshots exists, then resume
LAST = 9


def _make_ic():
    if (TEST_DIR / f"{IC_NAME}.hdf5").exists():
        return
    sys.path.insert(0, str(TEST_DIR))
    from make_wind_singlestar_ics import make_wind_singlestar_ics
    make_wind_singlestar_ics(str(TEST_DIR / f"{IC_NAME}.hdf5"), res=RES)


def _launch_until(cmd, outdir, last_snapshot, flag, log):
    """Run GIZMO in the test directory until snapshot `last_snapshot` exists, then end it with the stop file, which
    writes restart files at the end of the step in progress."""
    stop, snap = TEST_DIR / outdir / "stop", TEST_DIR / outdir / f"snapshot_{last_snapshot:03d}.hdf5"
    (TEST_DIR / outdir).mkdir(exist_ok=True)
    stop.unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", GIZMO_STOPFILE_INTERVAL_SEC="0")  # poll the stop file every step
    with open(TEST_DIR / log, "a") as fh:
        proc = subprocess.Popen(cmd + [str(flag)], cwd=TEST_DIR, stdout=fh, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            if snap.exists():
                stop.touch()
                proc.wait()
                break
            time.sleep(0.05)
    assert proc.returncode == 0, f"GIZMO exited with {proc.returncode}; see {TEST_DIR / log}"
    assert snap.exists(), f"GIZMO ended before writing {snap.name}; see {TEST_DIR / log}"


def test_wind_singlestar_resume_insertion_rebuild():
    L_w = 0.5 * (MDOT * 1.989e33 / (365.25 * 86400)) * (V_WIND * 1e5) ** 2
    flags = (f"WIND_MDOT={MDOT:.6g}", f"WIND_LUMINOSITY={L_w:.6g}", "SINGLE_STAR_WIND_MODE=1", "OUTPUT_IN_DOUBLEPRECISION")
    _make_ic()
    build_gizmo_for_test(TEST_NAME, 0, flags)
    params = {}
    cwd = os.getcwd()
    os.chdir(TEST_DIR)
    try:
        for name in ("ref", "chain"):
            out = write_params_with_overrides(f"{TEST_NAME}.params", {
                "InitCondFile": IC_NAME, "OutputDir": f"output_resume_{name}", "TimeMax": 2e-3, "TimeBetSnapshot": 1e-4,
                "TreeDomainUpdateFrequency": 10, "Sink_outflow_particlemass": 1.9e-4})
            params[name] = f"{TEST_NAME}_resume_{name}.params"
            os.replace(out, params[name])
            for f in (list(Path(f"output_resume_{name}").glob("*.hdf5")) + list(Path(f"output_resume_{name}").glob("restartfiles/*"))
                      + [Path(f"resume_{name}.log")]):
                f.unlink(missing_ok=True)
    finally:
        os.chdir(cwd)
    cmd = mpi_launch_command(min(4, default_mpi_ranks()), 0) + ["./GIZMO"]
    _launch_until(cmd + [params["ref"]], "output_resume_ref", LAST, 0, "resume_ref.log")
    flag = 0
    for k in STOPS + (LAST,):
        _launch_until(cmd + [params["chain"]], "output_resume_chain", k, flag, "resume_chain.log")
        flag = 1

    differing = []
    for k in range(STOPS[0] + 1, LAST + 1):
        with h5py.File(TEST_DIR / "output_resume_ref" / f"snapshot_{k:03d}.hdf5", "r") as A, \
             h5py.File(TEST_DIR / "output_resume_chain" / f"snapshot_{k:03d}.hdf5", "r") as B:
            for group in ("PartType0", "PartType5"):
                if group not in A:
                    continue
                assert set(A[group]) == set(B[group])
                for name in A[group]:
                    a, b = A[group][name][...], B[group][name][...]
                    if a.shape != b.shape or not np.array_equal(a, b):
                        n = int(np.sum(np.any((a != b).reshape(len(a), -1), axis=1))) if a.shape == b.shape else -1
                        differing.append(f"snapshot {k} {group}/{name}: {n} of {len(a)} elements")
    assert not differing, ("the resumed run is not bit-identical to the uninterrupted one:\n  " + "\n  ".join(differing[:12]))
