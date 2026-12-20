"""2D equal-mass 8:1 density contact-at-rest equilibrium regression test.

Directly isolates the uniform-pressure face-closure force leak -P_0 sum_j A_ij^0 != 0
across an 8:1 jump in particle number density (equal masses m_L == m_R, rho_L = 1.0,
rho_R = 0.125, uniform P_0 = 1.0, v = 0 on [0, 2) x [0, 0.25) to t = 0.20):
  - Default MFV and default MFM accelerate the static fluid to ~10^-2 of the sound speed
    and generate percent-level pressure blips at the contact interface.
  - Dual-moment closed MFV (HYDRO_FIX_MESH_MOTION=5) and closed MFM eliminate the
    uniform-pressure force leak and hold the contact at rest by orders of magnitude.
"""
from __future__ import annotations

from pathlib import Path
import sys
import h5py
import numpy as np
import pytest

from gizmo.test import (
    build_and_run_test,
    get_final_snapshot,
    assert_final_time,
    default_mpi_ranks,
    default_omp_threads,
)

TEST_NAME = "contact_at_rest"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_contact_at_rest_ics import GAMMA, P0, make_contact_at_rest_ics  # noqa: E402


def generate_ics() -> None:
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_contact_at_rest_ics(str(ic_file), ny_coarse=12, seed=42)


def _measure_contact(snap_path: str) -> dict:
    with h5py.File(snap_path, "r") as h:
        vel = h["PartType0/Velocities"][:, :2]
        rho = h["PartType0/Density"][:]
        u = h["PartType0/InternalEnergy"][:]
        m = h["PartType0/Masses"][:]
    vol = m / rho
    P = (GAMMA - 1.0) * rho * u
    vmag = np.hypot(vel[:, 0], vel[:, 1])
    v_tot = float(np.sum(vol))
    return {
        "l1_v": float(np.sum(vol * vmag) / v_tot),
        "max_v": float(np.max(vmag)),
        "l1_P": float(np.sum(vol * np.abs(P - P0)) / v_tot),
        "vol_err": float(abs(v_tot - 0.5) / 0.5),
    }


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_contact_at_rest(num_mpi_ranks, num_omp_threads):
    generate_ics()

    res = {}
    for tag, cfg in [
        ("mfv_default", "Config_mfv_default.sh"),
        ("mfv_closed", "Config.sh"),
        ("mfm_default", "Config_mfm_default.sh"),
        ("mfm_closed", "Config_mfm_closed.sh"),
    ]:
        build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, config_file=cfg)
        snap = get_final_snapshot(TEST_NAME, config_file=cfg)
        assert_final_time(snap, TEST_NAME)
        res[tag] = _measure_contact(snap)
        m = res[tag]
        print(f"contact_at_rest {tag:11s}: L1(v)={m['l1_v']:.3e} max_v={m['max_v']:.3e} "
              f"L1(P)={m['l1_P']:.3e} vol_err={m['vol_err']:.2e}")

    mfv_def, mfv_cls = res["mfv_default"], res["mfv_closed"]
    mfm_def, mfm_cls = res["mfm_default"], res["mfm_closed"]

    # Default schemes kick the static fluid into motion via -P_0 sum_j A_ij^0 != 0
    assert mfv_def["l1_v"] > 2.0e-3 and mfm_def["l1_v"] > 2.0e-3, (
        f"Expected unclosed-face motion in default schemes: mfv={mfv_def['l1_v']:.2e}, mfm={mfm_def['l1_v']:.2e}"
    )

    # Closed schemes suppress spurious motion and pressure blips by >20x
    assert mfv_cls["l1_v"] < 5.0e-4 and mfv_cls["l1_v"] < 0.05 * mfv_def["l1_v"], (
        f"Closed MFV failed to hold contact at rest: closed={mfv_cls['l1_v']:.2e}, default={mfv_def['l1_v']:.2e}"
    )
    assert mfm_cls["l1_v"] < 5.0e-4 and mfm_cls["l1_v"] < 0.05 * mfm_def["l1_v"], (
        f"Closed MFM failed to hold contact at rest: closed={mfm_cls['l1_v']:.2e}, default={mfm_def['l1_v']:.2e}"
    )
    assert mfv_cls["l1_P"] < 1.0e-3 and mfv_cls["l1_P"] < 0.10 * mfv_def["l1_P"], (
        f"Closed MFV pressure error {mfv_cls['l1_P']:.2e} vs default {mfv_def['l1_P']:.2e}"
    )
    assert mfm_cls["l1_P"] < 1.0e-3 and mfm_cls["l1_P"] < 0.10 * mfm_def["l1_P"], (
        f"Closed MFM pressure error {mfm_cls['l1_P']:.2e} vs default {mfm_def['l1_P']:.2e}"
    )
    assert mfv_cls["vol_err"] < 1.0e-5 and mfm_cls["vol_err"] < 1.0e-5, (
        f"Swept-volume error exceeded 1e-5: mfv={mfv_cls['vol_err']:.2e}, mfm={mfm_cls['vol_err']:.2e}"
    )
