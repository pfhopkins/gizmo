"""3D compactly supported C^6 isentropic vortex regression test (MFV & MFM, low strain).

Self-contained regression guard on a 32^3 periodic 3D damped-repulsion pseudo-glass
([0, 1)^3, R_0 = 0.42, V_max = 0.80, gamma = 1.4, t = 1.0, peak shear strain
gamma_max = 1.69). Because the vortex is strictly compact (r < 0.42), periodic
boundary-image truncation is identically zero, isolating interior scheme accuracy
in the low-strain (gamma_max < 2) regime where both dual-moment closed MFV and
dual-moment closed MFM outperform default schemes cleanly without particle pairing.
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

TEST_NAME = "compact_vortex"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_compact_vortex_ics import BOX, compact_vortex_exact_state, make_compact_vortex_ics  # noqa: E402


def generate_ics() -> None:
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_compact_vortex_ics(str(ic_file), nx=32, seed=42)


def _measure_compact_vortex(snap_path: str, nx: int = 32) -> dict:
    with h5py.File(snap_path, "r") as h:
        pos = np.mod(h["PartType0/Coordinates"][:], BOX)
        rho = h["PartType0/Density"][:]
        vel = h["PartType0/Velocities"][:]
        m = h["PartType0/Masses"][:]
    vol = m / rho
    rho_ex, _, vel_ex = compact_vortex_exact_state(pos)
    l1_rho = float(np.sum(vol * np.abs(rho - rho_ex)) / np.sum(vol))
    l1_v = float(np.sum(vol * np.linalg.norm(vel - vel_ex, axis=1)) / np.sum(vol))
    vol_err = float(abs(np.sum(vol) - 1.0))
    dx = 1.0 / nx
    d, _ = cKDTree(pos, boxsize=BOX).query(pos, k=2, workers=-1)
    nn1_min = float(np.min(d[:, 1]) / dx)
    return {"l1_rho": l1_rho, "l1_v": l1_v, "vol_err": vol_err, "nn1_min": nn1_min}


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_compact_vortex(num_mpi_ranks, num_omp_threads):
    generate_ics()

    results = {}
    for tag, cfg in [
        ("mfv_default", "Config_mfv_default.sh"),
        ("mfv_closed", "Config.sh"),
        ("mfm_default", "Config_mfm_default.sh"),
        ("mfm_closed", "Config_mfm_closed.sh"),
    ]:
        build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, config_file=cfg)
        snap = get_final_snapshot(TEST_NAME, config_file=cfg)
        assert_final_time(snap, TEST_NAME)
        results[tag] = _measure_compact_vortex(snap, nx=32)
        m = results[tag]
        print(f"compact_vortex {tag:11s}: L1(rho)={m['l1_rho']:.3e} L1(v)={m['l1_v']:.3e} "
              f"nn1_min={m['nn1_min']:.3f} vol_err={m['vol_err']:.2e}")

    mfv_def, mfv_cls = results["mfv_default"], results["mfv_closed"]
    mfm_def, mfm_cls = results["mfm_default"], results["mfm_closed"]

    assert mfv_cls["l1_rho"] < 6.0e-4, f"Closed MFV L1(rho)={mfv_cls['l1_rho']:.3e} exceeds 6e-4"
    assert mfv_cls["l1_rho"] < 0.35 * mfv_def["l1_rho"], (
        f"Closed MFV ({mfv_cls['l1_rho']:.3e}) should beat default MFV ({mfv_def['l1_rho']:.3e})"
    )
    assert mfm_cls["l1_rho"] < 8.0e-4, f"Closed MFM L1(rho)={mfm_cls['l1_rho']:.3e} exceeds 8e-4"
    assert mfm_cls["l1_rho"] < 0.15 * mfm_def["l1_rho"], (
        f"Closed MFM ({mfm_cls['l1_rho']:.3e}) should beat default MFM ({mfm_def['l1_rho']:.3e}) at low strain"
    )
    assert mfv_cls["nn1_min"] > 0.65, f"Unexpected pairing in closed MFV: nn1_min={mfv_cls['nn1_min']:.3f}"
    assert mfm_cls["nn1_min"] > 0.55, f"Unexpected pairing in low-strain closed MFM: nn1_min={mfm_cls['nn1_min']:.3f}"
    assert mfv_cls["vol_err"] < 1.0e-4, f"Closed MFV volume error {mfv_cls['vol_err']:.2e} exceeds 1e-4"
    assert mfm_cls["vol_err"] < 1.0e-4, f"Closed MFM volume error {mfm_cls['vol_err']:.2e} exceeds 1e-4"
