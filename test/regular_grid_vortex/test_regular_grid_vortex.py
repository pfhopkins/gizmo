"""regular_grid_vortex: 2nd-order smooth convergence, zero mesh drift, and exact
conservation of the advecting 2D Yee (2000) isentropic vortex under HYDRO_REGULAR_GRID."""

import sys
from pathlib import Path
import h5py
import numpy as np
import pytest

from gizmo.test import (
    assert_final_time,
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    gas_conservation_errors,
    get_final_snapshot,
)

TEST_NAME = "regular_grid_vortex"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_regular_grid_vortex_ics import make_regular_grid_vortex_ics, yee_vortex_exact


def _evaluate_vortex_snapshot(snap_path, ic_path, N):
    with h5py.File(ic_path, "r") as f0:
        ids0 = f0["PartType0/ParticleIDs"][:]
        pos0 = f0["PartType0/Coordinates"][:][np.argsort(ids0)]

    with h5py.File(snap_path, "r") as f:
        t_fin = float(f["Header"].attrs["Time"])
        L = float(f["Header"].attrs["BoxSize"])
        ids = f["PartType0/ParticleIDs"][:]
        order = np.argsort(ids)
        pos = f["PartType0/Coordinates"][:][order]
        vel = f["PartType0/Velocities"][:][order]
        mass = f["PartType0/Masses"][:][order]
        rho = f["PartType0/Density"][:][order]

    cell_vol = (L / float(N)) ** 2
    max_drift = float(np.max(np.abs(pos - pos0)))
    max_vol_err = float(np.max(np.abs(mass / rho - cell_vol)) / cell_vol)

    rho_ex, vx_ex, vy_ex, _, _ = yee_vortex_exact(pos[:, 0], pos[:, 1], L=L, t=t_fin)
    l1_rho = float(np.mean(np.abs(rho - rho_ex)))
    linf_rho = float(np.max(np.abs(rho - rho_ex)))
    l1_vel = float(np.mean(np.hypot(vel[:, 0] - vx_ex, vel[:, 1] - vy_ex)))
    return {
        "l1_rho": l1_rho,
        "linf_rho": linf_rho,
        "l1_vel": l1_vel,
        "max_drift": max_drift,
        "max_vol_err": max_vol_err,
    }


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_regular_grid_vortex(num_mpi_ranks, num_omp_threads):
    ic_32 = TEST_DIR / "regular_grid_vortex_32_ics.hdf5"
    ic_64 = TEST_DIR / "regular_grid_vortex_ics.hdf5"
    make_regular_grid_vortex_ics(ic_32, N=32)
    make_regular_grid_vortex_ics(ic_64, N=64)

    # Coarse 32^2 run (written to output_n32 via extra_config_flags / param_overrides)
    build_and_run_test(
        TEST_NAME,
        num_mpi_ranks,
        num_omp_threads,
        param_overrides={
            "InitCondFile": "regular_grid_vortex_32_ics",
            "OutputDir": "output_32",
        },
    )
    snap_32 = sorted((TEST_DIR / "output_32").glob("snapshot_*.hdf5"))[-1]
    assert_final_time(snap_32, TEST_NAME)
    m32 = _evaluate_vortex_snapshot(snap_32, ic_32, N=32)

    # Fine 64^2 baseline run
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads)
    snap_64 = get_final_snapshot(TEST_NAME)
    assert_final_time(snap_64, TEST_NAME)
    m64 = _evaluate_vortex_snapshot(snap_64, ic_64, N=64)

    cons = gas_conservation_errors(ic_64, snap_64)
    rate_l1_rho = np.log2(m32["l1_rho"] / m64["l1_rho"])
    rate_l1_vel = np.log2(m32["l1_vel"] / m64["l1_vel"])

    # Zero mesh drift and exact constant Cartesian cell volume rho = M / (dx * dy)
    assert m64["max_drift"] == 0.0, f"Fixed-grid coordinates drifted by {m64['max_drift']:.3e}"
    assert m64["max_vol_err"] < 1.0e-13, f"Cell volume error {m64['max_vol_err']:.3e} exceeds 1e-13"

    # Machine-precision conservation of mass, momentum, and total energy on static grid
    assert cons["mass"] < 1.0e-12, f"Relative mass conservation error {cons['mass']:.3e}"
    assert cons["momentum"] < 1.0e-12, f"Normalized momentum conservation error {cons['momentum']:.3e}"
    assert cons["energy"] < 1.0e-12, f"Relative total energy conservation error {cons['energy']:.3e}"

    # Clean 2nd-order smooth-flow convergence across 32^2 -> 64^2
    assert rate_l1_rho > 1.85, (
        f"Density L1 convergence order {rate_l1_rho:.3f} < 1.85 "
        f"(32^2={m32['l1_rho']:.4e}, 64^2={m64['l1_rho']:.4e})"
    )
    assert rate_l1_vel > 1.85, (
        f"Velocity L1 convergence order {rate_l1_vel:.3f} < 1.85 "
        f"(32^2={m32['l1_vel']:.4e}, 64^2={m64['l1_vel']:.4e})"
    )
