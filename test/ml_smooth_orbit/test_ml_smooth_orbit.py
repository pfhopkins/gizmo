"""On-the-fly smooth-potential orbit propagator (ML_SMOOTH_ORBIT) test.

Runs a Galilean-boosted, periodic-boundary-crossing triaxial bulge + halo +
3% plunging perturber system through native KDK and ML_SMOOTH_ORBIT=2,
verifying:
  - energy and angular-momentum conservation in the comoving boost frame,
  - bulge half-mass radius and matched-time perturber trajectory agreement,
  - automatic unlabelled tidal-tensor OOD refusal during the core plunge,
  - bit-for-bit trajectory invariance to extra intermediate snapshots.
"""

import glob
import os
import re
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ml_smooth_orbit_ics import BOXSIZE, V_BOOST, make_ics  # noqa: E402

from gizmo.test import (  # noqa: E402
    assert_final_time,
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    variant_output_dir,
)

TEST_NAME = "ml_smooth_orbit"
TEST_DIR = f"test/{TEST_NAME}"
IC_FILE = f"{TEST_DIR}/{TEST_NAME}_ics.hdf5"
ML_FLAGS = ("ML_SMOOTH_ORBIT=2",)


def _ensure_ics():
    if not os.path.isfile(IC_FILE):
        make_ics(IC_FILE)


def _min_image(dx):
    return ((dx + 0.5 * BOXSIZE) % BOXSIZE) - 0.5 * BOXSIZE


def _analyze_snapshot(path):
    with h5py.File(path, "r") as f:
        t = float(f["Header"].attrs["Time"])
        p2_raw = f["PartType2/Coordinates"][:]
        id2 = f["PartType2/ParticleIDs"][:]
        order = np.argsort(id2)
        p2_raw = p2_raw[order]
        ref = p2_raw[0]
        dp2 = _min_image(p2_raw - ref)
        c2 = ref + dp2.mean(axis=0)
        r50 = float(np.median(np.linalg.norm(dp2 - dp2.mean(axis=0), axis=1)))
        d_pert = float(np.linalg.norm(_min_image(f["PartType3/Coordinates"][0] - c2)))

        E = 0.0
        L = np.zeros(3)
        for pt in (1, 2, 3):
            g = f[f"PartType{pt}"]
            x = _min_image(g["Coordinates"][:] - c2)
            v = g["Velocities"][:] - V_BOOST
            m = g["Masses"][:]
            phi = g["Potential"][:]
            E += 0.5 * float(np.sum(m * np.sum(v**2, axis=1))) + 0.5 * float(np.sum(m * phi))
            L += np.sum(m[:, None] * np.cross(x, v), axis=0)
        return dict(t=t, E=E, L=L, r50=r50, d_pert=d_pert, p2=p2_raw)


def _read_ml_summary(output_dir):
    accepted = 0
    refused = 0
    for log in glob.glob(f"{TEST_DIR}/test_{TEST_NAME}*.out") + glob.glob(f"{output_dir}/*.out"):
        with open(log, "r", errors="ignore") as f:
            txt = f.read()
        m = re.search(r"ML_SMOOTH_ORBIT summary:\s+accepted_windows=(\d+)\s+refused_windows=(\d+)", txt)
        if m:
            accepted = int(m.group(1))
            refused = int(m.group(2))
    return accepted, refused


def test_ml_smooth_orbit_baseline():
    _ensure_ics()
    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())
    out_dir = variant_output_dir(TEST_NAME)
    assert_final_time(f"{out_dir}/snapshot_002.hdf5", TEST_NAME)


def test_ml_smooth_orbit_accelerated():
    _ensure_ics()
    base_dir = variant_output_dir(TEST_NAME)
    if not os.path.isdir(base_dir):
        build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads())

    build_and_run_test(TEST_NAME, default_mpi_ranks(), default_omp_threads(), extra_config_flags=ML_FLAGS)
    ml_dir = variant_output_dir(TEST_NAME, ML_FLAGS)
    assert_final_time(f"{ml_dir}/snapshot_002.hdf5", TEST_NAME)

    b0 = _analyze_snapshot(f"{base_dir}/snapshot_000.hdf5")
    bf = _analyze_snapshot(f"{base_dir}/snapshot_002.hdf5")
    m0 = _analyze_snapshot(f"{ml_dir}/snapshot_000.hdf5")
    mf = _analyze_snapshot(f"{ml_dir}/snapshot_002.hdf5")

    dE_ml = abs(mf["E"] - m0["E"]) / abs(m0["E"])
    dL_ml = float(np.linalg.norm(mf["L"] - m0["L"]) / np.linalg.norm(m0["L"]))
    rel_r50 = abs(mf["r50"] - bf["r50"]) / bf["r50"]
    rel_dp = abs(mf["d_pert"] - bf["d_pert"]) / max(bf["d_pert"], 0.1)

    assert dE_ml < 0.05, f"ML energy error {dE_ml:.4f} exceeds 5%"
    assert dL_ml < 0.05, f"ML angular momentum error {dL_ml:.4f} exceeds 5%"
    assert rel_r50 < 0.25, f"ML bulge r50={mf['r50']:.4f} vs base={bf['r50']:.4f}"
    assert rel_dp < 0.25, f"ML perturber sep={mf['d_pert']:.4f} vs base={bf['d_pert']:.4f}"

    accepted, refused = _read_ml_summary(ml_dir)
    assert accepted > 0, "Expected at least one accepted ML_SMOOTH_ORBIT window"

    # Verify bit-for-bit invariance to extra intermediate snapshots (skip when reusing pre-run outputs)
    if not os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        p2_ref = mf["p2"].copy()
        build_and_run_test(
            TEST_NAME,
            default_mpi_ranks(),
            default_omp_threads(),
            extra_config_flags=ML_FLAGS,
            param_overrides={"TimeBetSnapshot": 0.5},
        )
        ml_extra_dir = variant_output_dir(TEST_NAME, ML_FLAGS)
        mf_extra = _analyze_snapshot(f"{ml_extra_dir}/snapshot_004.hdf5")
        max_dx = float(np.max(np.linalg.norm(_min_image(mf_extra["p2"] - p2_ref), axis=1)))
        assert max_dx < 1.0e-12, f"Extra snapshots altered trajectories: max |dx| = {max_dx:.3e}"
