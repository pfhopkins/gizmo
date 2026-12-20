"""3D helical Arnold-Beltrami-Childress (ABC) steady eigenmode regression test.

Self-contained regression guard on a 32^3 periodic 3D damped-repulsion pseudo-glass
([0, 1)^3, curl v = 2 pi v, v_0 = 0.05, gamma = 1.4, t = 0.5). Exercises all three
3D velocity components and all nine off-diagonal entries of the first-moment
rigidity tensor Lambda_i[3][3] simultaneously, verifying that dual-moment closed
MFV and closed MFM preserve the subsonic helical eigenmode with an order-of-magnitude
smaller velocity error than default MFV.
"""
from __future__ import annotations

from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree
import pytest

from gizmo.test import (
    build_and_run_test,
    get_final_snapshot,
    assert_final_time,
    default_mpi_ranks,
    default_omp_threads,
)

TEST_NAME = "abc_beltrami"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_abc_beltrami_ics import BOX, abc_beltrami_exact_vel, make_abc_beltrami_ics  # noqa: E402


def generate_ics() -> None:
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_abc_beltrami_ics(str(ic_file), nx=32, seed=42)


def _measure_abc(snap_path: str, nx: int = 32) -> dict:
    with h5py.File(snap_path, "r") as h:
        pos = np.mod(h["PartType0/Coordinates"][:], BOX)
        rho = h["PartType0/Density"][:]
        vel = h["PartType0/Velocities"][:]
        m = h["PartType0/Masses"][:]
    vol = m / rho
    vel_ex = abc_beltrami_exact_vel(pos)
    l1_v = float(np.sum(vol * np.linalg.norm(vel - vel_ex, axis=1)) / np.sum(vol))
    vol_err = float(abs(np.sum(vol) - 1.0))
    dx = 1.0 / nx
    d, _ = cKDTree(pos, boxsize=BOX).query(pos, k=2, workers=-1)
    nn1_min = float(np.min(d[:, 1]) / dx)
    return {"l1_v": l1_v, "vol_err": vol_err, "nn1_min": nn1_min}


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_abc_beltrami(num_mpi_ranks, num_omp_threads):
    generate_ics()

    results = {}
    for tag, cfg in [
        ("mfv_default", "Config_mfv_default.sh"),
        ("mfv_closed", "Config.sh"),
        ("mfm_closed", "Config_mfm_closed.sh"),
    ]:
        build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, config_file=cfg)
        snap = get_final_snapshot(TEST_NAME, config_file=cfg)
        assert_final_time(snap, TEST_NAME)
        results[tag] = _measure_abc(snap, nx=32)
        m = results[tag]
        print(f"abc_beltrami {tag:11s}: L1(v)={m['l1_v']:.3e} nn1_min={m['nn1_min']:.3f} vol_err={m['vol_err']:.2e}")

    mfv_def, mfv_cls, mfm_cls = results["mfv_default"], results["mfv_closed"], results["mfm_closed"]

    assert mfv_cls["l1_v"] < 1.5e-3, f"Closed MFV ABC L1(v)={mfv_cls['l1_v']:.3e} exceeds 1.5e-3"
    assert mfv_cls["l1_v"] < 0.15 * mfv_def["l1_v"], (
        f"Closed MFV ({mfv_cls['l1_v']:.3e}) should reduce default MFV error ({mfv_def['l1_v']:.3e}) by >6x"
    )
    assert mfm_cls["l1_v"] < 1.5e-3, f"Closed MFM ABC L1(v)={mfm_cls['l1_v']:.3e} exceeds 1.5e-3"
    assert mfm_cls["l1_v"] < 0.15 * mfv_def["l1_v"], (
        f"Closed MFM ({mfm_cls['l1_v']:.3e}) should reduce default error ({mfv_def['l1_v']:.3e}) by >6x"
    )
    assert mfv_cls["nn1_min"] > 0.65, f"Unexpected pairing in closed MFV: nn1_min={mfv_cls['nn1_min']:.3f}"
    assert mfm_cls["nn1_min"] > 0.60, f"Unexpected pairing in low-strain closed MFM: nn1_min={mfm_cls['nn1_min']:.3f}"
    assert mfv_cls["vol_err"] < 1.0e-4, f"Closed MFV volume error {mfv_cls['vol_err']:.2e} exceeds 1e-4"
    assert mfm_cls["vol_err"] < 1.0e-4, f"Closed MFM volume error {mfm_cls['vol_err']:.2e} exceeds 1e-4"
