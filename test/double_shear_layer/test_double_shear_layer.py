"""2D Bell-Colella-Glaz subsonic Kelvin-Helmholtz double shear layer regression test.

Self-contained regression guard on a 64^2 periodic 2D damped-repulsion pseudo-glass
([0, 1)^2, rho = 1, P = 10 / gamma, gamma = 1.4, t = 0.8, peak shear strain
gamma_max = 24.0). Verifies physical transverse Kelvin-Helmholtz roll-up, reduced
kinetic-energy dissipation and exact swept-volume conservation in steered closed
MFV with zero particle pairing at extreme shear strain, contrasted with shear-layer
kinematic pairing in unsteered closed MFM.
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
    gas_conservation_errors,
    default_mpi_ranks,
    default_omp_threads,
)

TEST_NAME = "double_shear_layer"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_double_shear_layer_ics import make_double_shear_layer_ics  # noqa: E402


def generate_ics() -> Path:
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_double_shear_layer_ics(str(ic_file), nx=64, seed=42)
    return ic_file


def _measure_dsl(snap_path: str, nx: int = 64) -> dict:
    with h5py.File(snap_path, "r") as h:
        pos = np.mod(h["PartType0/Coordinates"][:, :2], 1.0)
        vel = h["PartType0/Velocities"][:, :2]
        rho = h["PartType0/Density"][:]
        m = h["PartType0/Masses"][:]
    vol = m / rho
    ekin_tot = float(0.5 * np.sum(m * np.sum(vel * vel, axis=1)))
    ekin_y = float(0.5 * np.sum(m * (vel[:, 1] ** 2)))
    vol_err = float(abs(np.sum(vol) - 1.0))
    dx = 1.0 / nx
    d, _ = cKDTree(pos, boxsize=1.0).query(pos, k=2, workers=-1)
    nn1 = d[:, 1] / dx
    return {
        "ekin_tot": ekin_tot,
        "ekin_y": ekin_y,
        "vol_err": vol_err,
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "nn1_min": float(np.min(nn1)),
        "n_paired": int(np.sum(nn1 < 0.30)),
    }


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_double_shear_layer(num_mpi_ranks, num_omp_threads):
    ic_file = generate_ics()
    m_ic = _measure_dsl(str(ic_file), nx=64) if "Density" in h5py.File(ic_file, "r")["PartType0"] else None
    with h5py.File(ic_file, "r") as h:
        ey0 = float(0.5 * np.sum(h["PartType0/Masses"][:] * (h["PartType0/Velocities"][:, 1] ** 2)))
    _ = m_ic

    res = {}
    for tag, cfg in [
        ("mfv_default", "Config_mfv_default.sh"),
        ("mfv_closed", "Config.sh"),
        ("mfm_closed", "Config_mfm_closed.sh"),
    ]:
        build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, config_file=cfg)
        snap = get_final_snapshot(TEST_NAME, config_file=cfg)
        assert_final_time(snap, TEST_NAME)
        cons = gas_conservation_errors(str(ic_file), snap)
        m = _measure_dsl(snap, nx=64)
        m["cons"] = cons
        res[tag] = m
        print(f"double_shear_layer {tag:11s}: E_kin={m['ekin_tot']:.4f} E_y={m['ekin_y']:.4e} "
              f"nn1_min={m['nn1_min']:.3f} pairs={m['n_paired']} vol_err={m['vol_err']:.2e}")

    mfv_def, mfv_cls, mfm_cls = res["mfv_default"], res["mfv_closed"], res["mfm_closed"]

    # Coherent Kelvin-Helmholtz roll-up amplifies transverse kinetic energy by >15x
    assert mfv_cls["ekin_y"] > 15.0 * ey0, (
        f"Expected strong KH roll-up in closed MFV: E_y(0.8)={mfv_cls['ekin_y']:.3e}, E_y(0)={ey0:.3e}"
    )
    assert mfv_cls["ekin_tot"] > mfv_def["ekin_tot"], (
        f"Closed MFV ({mfv_cls['ekin_tot']:.4f}) should dissipate less kinetic energy than default MFV ({mfv_def['ekin_tot']:.4f})"
    )
    assert mfv_cls["cons"]["energy"] < 1.0e-3, f"Total energy drift {mfv_cls['cons']['energy']:.2e} exceeds 1e-3"
    assert mfv_cls["cons"]["momentum"] < 1.0e-5, f"Momentum drift {mfv_cls['cons']['momentum']:.2e} exceeds 1e-5"
    assert mfv_cls["vol_err"] < 1.0e-4, f"Closed MFV volume error {mfv_cls['vol_err']:.2e} exceeds 1e-4"
    assert 0.80 < mfv_cls["rho_min"] and mfv_cls["rho_max"] < 1.25, (
        f"Subsonic density out of bounds: [{mfv_cls['rho_min']:.3f}, {mfv_cls['rho_max']:.3f}]"
    )

    # Mesh-steered closed MFV avoids pairing at gamma_max = 24, whereas unsteered closed MFM pairs
    assert mfv_cls["nn1_min"] > 0.65 and mfv_cls["n_paired"] == 0, (
        f"Unexpected pairing in steered closed MFV: nn1_min={mfv_cls['nn1_min']:.3f}, pairs={mfv_cls['n_paired']}"
    )
    assert mfm_cls["nn1_min"] < 0.30 and mfm_cls["n_paired"] > 0, (
        f"Expected high-shear pairing in unsteered closed MFM at gamma_max=24: "
        f"nn1_min={mfm_cls['nn1_min']:.3f}, pairs={mfm_cls['n_paired']}"
    )
