"""3D Yee isentropic vortex dual-moment closure regression test (MFV).

Fast, self-contained pytest regression guard on a deterministic 3D damped-repulsion
pseudo-glass (CourantFac = 0.3, normalized cubic-spline kernel volume estimates).
Verifies that dual-moment closed MFV with mesh steering (HYDRO_DUAL_MOMENT_CLOSURE=1,
HYDRO_EXPLICIT_SWEPT_VOLUME, HYDRO_PARTITION_UNITY_IMPROVE_FD, HYDRO_FIX_MESH_MOTION=6)
achieves second-order L1(rho) convergence from 32^3 to 64^3, maintains regular
particle spacing without pairing, conserves total swept volume, and outperforms
default MFV.
"""
from __future__ import annotations

from glob import glob
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree
import pytest

from gizmo.test import (
    build_and_run_test,
    assert_final_time,
    default_mpi_ranks,
    default_omp_threads,
    problem_output_dir,
)

TEST_NAME = "yee_dual_moment"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_yee_dual_moment_ics import BOX, make_yee_dual_moment_ics, yee_exact_rho  # noqa: E402


def _ensure_ics():
    for nx in (32, 64):
        ic = TEST_DIR / f"yee_{nx}_ics.hdf5"
        if not ic.exists():
            make_yee_dual_moment_ics(str(ic), nx=nx, seed=42)


def _final_snap(params_name: str, config_file: str = "Config.sh") -> str:
    odir = problem_output_dir(TEST_NAME, params_name=params_name, config_file=config_file)
    snaps = sorted(glob(f"{odir}/snapshot_*.hdf5"))
    assert snaps, f"No snapshots in {odir}"
    return snaps[-1]


def _measure_yee(snap_path: str, nx: int) -> dict:
    with h5py.File(snap_path, "r") as h:
        pos = np.mod(h["PartType0/Coordinates"][:], BOX)
        rho = h["PartType0/Density"][:]
        m = h["PartType0/Masses"][:]
    vol = m / rho
    rho_ex = yee_exact_rho(pos[:, 0], pos[:, 1])
    l1_rho = float(np.sum(vol * np.abs(rho - rho_ex)) / np.sum(vol))
    vol_err = float(abs(np.sum(vol) - float(np.prod(BOX))) / float(np.prod(BOX)))
    dx = BOX[0] / nx
    d, _ = cKDTree(pos, boxsize=BOX).query(pos, k=2, workers=-1)
    nn1_min = float(np.min(d[:, 1]) / dx)
    return {"l1_rho": l1_rho, "vol_err": vol_err, "nn1_min": nn1_min}


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_yee_dual_moment_convergence(num_mpi_ranks, num_omp_threads):
    _ensure_ics()

    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, params_name="yee_32", config_file="Config_mfv_default.sh")
    snap_def32 = _final_snap("yee_32", config_file="Config_mfv_default.sh")
    assert_final_time(snap_def32, TEST_NAME, time_max=10.0)
    m_def32 = _measure_yee(snap_def32, 32)

    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, params_name="yee_32", config_file="Config.sh")
    snap_dm32 = _final_snap("yee_32", config_file="Config.sh")
    assert_final_time(snap_dm32, TEST_NAME, time_max=10.0)
    m_dm32 = _measure_yee(snap_dm32, 32)

    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, params_name="yee_64", config_file="Config.sh")
    snap_dm64 = _final_snap("yee_64", config_file="Config.sh")
    assert_final_time(snap_dm64, TEST_NAME, time_max=10.0)
    m_dm64 = _measure_yee(snap_dm64, 64)

    slope = -float(np.log2(m_dm64["l1_rho"] / m_dm32["l1_rho"]))
    print(f"Yee 3D L1(rho): default32={m_def32['l1_rho']:.3e}, closed32={m_dm32['l1_rho']:.3e}, "
          f"closed64={m_dm64['l1_rho']:.3e}, slope={slope:.2f}, nn1_min64={m_dm64['nn1_min']:.3f}, "
          f"vol_err64={m_dm64['vol_err']:.2e}")

    assert slope > 2.20, f"Expected second-order convergence (slope > 2.20), got {slope:.2f}"
    assert m_dm32["l1_rho"] < 3.6e-3, f"Closed MFV 32^3 Yee L1(rho)={m_dm32['l1_rho']:.3e} exceeds 3.6e-3"
    assert m_dm64["l1_rho"] < 5.6e-4, f"Closed MFV 64^3 Yee L1(rho)={m_dm64['l1_rho']:.3e} exceeds 5.6e-4"
    assert m_dm32["l1_rho"] < 0.65 * m_def32["l1_rho"], (
        f"Closed MFV 32^3 ({m_dm32['l1_rho']:.3e}) should beat default MFV ({m_def32['l1_rho']:.3e})"
    )
    assert m_dm64["nn1_min"] > 0.70, f"Unexpected particle pairing in closed MFV: min d/dx={m_dm64['nn1_min']:.3f}"
    assert m_dm64["vol_err"] < 1.0e-4, f"Total volume conservation error {m_dm64['vol_err']:.2e} exceeds 1e-4"
