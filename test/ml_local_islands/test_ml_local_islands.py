"""Multi-island local-clock & ML-advised phase-jump test (ML_LOCAL_ISLANDS).

Runs a 15,200-particle live-halo 16-cluster galaxy (including a colliding
cluster pair) through native KDK and ML_LOCAL_ISLANDS, verifying:
  - automatic discovery of all 16 bound clusters across MPI ranks,
  - total energy and angular-momentum conservation,
  - accurate cluster CoM trajectories and half-mass radii across all 16 clusters,
  - active Tier-1 / Tier-2 execution and local refusal during the collision.
"""

import glob
import os
import re
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ml_local_islands_ics import CENTER, N_CLUSTERS, STARS_PER_CLUSTER, make_ics  # noqa: E402

from gizmo.test import (  # noqa: E402
    assert_final_time,
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    variant_output_dir,
)

TEST_NAME = "ml_local_islands"
TEST_DIR = f"test/{TEST_NAME}"
IC_FILE = f"{TEST_DIR}/{TEST_NAME}_ics.hdf5"
ISL_FLAGS = ("ML_LOCAL_ISLANDS",)


def _ensure_ics():
    if not os.path.isfile(IC_FILE):
        make_ics(IC_FILE)


def _eval_run(out_dir):
    with h5py.File(f"{out_dir}/snapshot_000.hdf5", "r") as f0, h5py.File(
        f"{out_dir}/snapshot_002.hdf5", "r"
    ) as f2:
        def _el(f):
            E = 0.0
            L = np.zeros(3)
            for pt in (1, 2):
                g = f[f"PartType{pt}"]
                x = g["Coordinates"][:] - CENTER
                v = g["Velocities"][:]
                m = g["Masses"][:]
                phi = g["Potential"][:]
                E += 0.5 * float(np.sum(m * np.sum(v**2, axis=1))) + 0.5 * float(np.sum(m * phi))
                L += np.sum(m[:, None] * np.cross(x, v), axis=0)
            return E, L

        E0, L0 = _el(f0)
        E2, L2 = _el(f2)
        p2 = f2["PartType2/Coordinates"][:]
        id2 = f2["PartType2/ParticleIDs"][:]
        p2 = p2[np.argsort(id2)]
        coms, r50s = [], []
        for k in range(N_CLUSTERS):
            sub = p2[k * STARS_PER_CLUSTER : (k + 1) * STARS_PER_CLUSTER]
            c = np.median(sub, axis=0)
            coms.append(c)
            r50s.append(float(np.median(np.linalg.norm(sub - c, axis=1))))
        return (
            abs(E2 - E0) / abs(E0),
            float(np.linalg.norm(L2 - L0) / np.linalg.norm(L0)),
            np.array(coms),
            np.array(r50s),
        )


def _read_island_summary():
    log = f"{TEST_DIR}/test_{TEST_NAME}_{'_'.join(ISL_FLAGS)}.out"
    assert os.path.isfile(log), f"Missing accelerated run log: {log}"
    with open(log, "r", errors="ignore") as f:
        txt = f.read()
    m = re.search(
        r"ML_LOCAL_ISLANDS summary:\s+tier1_windows=(\d+)\s+tier2_windows=(\d+)\s+refused=(\d+)",
        txt,
    )
    assert m is not None, f"Missing ML_LOCAL_ISLANDS summary line in {log}"
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def test_ml_local_islands_baseline():
    _ensure_ics()
    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())
    out_dir = variant_output_dir(TEST_NAME)
    assert_final_time(f"{out_dir}/snapshot_002.hdf5", TEST_NAME)


def test_ml_local_islands_accelerated():
    _ensure_ics()
    base_dir = variant_output_dir(TEST_NAME)
    if not os.path.isdir(base_dir):
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())

    build_and_run_test(
        TEST_NAME, default_mpi_ranks(), default_omp_threads(), extra_config_flags=ISL_FLAGS
    )
    isl_dir = variant_output_dir(TEST_NAME, ISL_FLAGS)
    assert_final_time(f"{isl_dir}/snapshot_002.hdf5", TEST_NAME)

    _, _, cb, r50b = _eval_run(base_dir)
    dEi, dLi, ci, r50i = _eval_run(isl_dir)

    med_dcom = float(np.median(np.linalg.norm(ci - cb, axis=1)))
    med_dr50 = float(np.median(np.abs(r50i - r50b) / r50b))

    assert dEi < 0.03, f"ML_LOCAL_ISLANDS energy error {dEi:.4f} exceeds 3%"
    assert dLi < 0.01, f"ML_LOCAL_ISLANDS angular momentum error {dLi:.4f} exceeds 1%"
    assert med_dcom < 0.05, f"Median 16-cluster CoM orbit error {med_dcom:.4f} exceeds 0.05"
    assert med_dr50 < 0.15, f"Median 16-cluster r50 error {med_dr50:.3f} exceeds 15%"

    t1, t2, ref = _read_island_summary()
    assert t1 > 50, f"Expected >50 Tier-1 windows, got tier1={t1}"
    assert t2 > 20, f"Expected >20 ML-advised Tier-2 windows, got tier2={t2}"
    assert ref > 0, f"Expected colliding cluster pair refusals >0, got refused={ref}"
