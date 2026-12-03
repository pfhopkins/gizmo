"""wakeup_colliding_flow: a Mach-10 adiabatic shock running into cold gas that sits on a long timestep.

Two uniform streams collide at x = 1/2; two shocks leave it at speed v_s, with gas at rest at the Rankine-Hugoniot
density between them. The inflowing gas is uniform, so its own Courant step is ~5 times the time the shock takes to
cross a cell: it is integrated correctly only if the hydro loop wakes it before the shock arrives. Built with GALSF,
which selects the one-sided (contact-speed) MFM signal velocity. Checks the density profile against the exact solution,
the shocked mass, and energy conservation."""
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).parent))
from gizmo.test import (assert_energy_conserved, assert_final_time, build_and_run_test, default_mpi_ranks,
                        default_omp_threads, get_final_snapshot)
from make_wakeup_colliding_flow_ics import GAMMA, MACH, RHO0, V0, make_wakeup_colliding_flow_ics

TEST_NAME = "wakeup_colliding_flow"
TEST_DIR = Path(__file__).parent

# measured at 2048 cells: L1 0.005, shocked mass off by 0.15%, energy +0.2%. With the inflow left asleep until its own
# step ends: L1 0.095, shocked mass +2.2%, energy +2.2%.
L1_TOL, SHOCKED_MASS_TOL, ENERGY_TOL = 0.02, 0.01, 0.01


def exact_solution():
    """Shock speed in the frame of the shocked gas, and the post-shock density."""
    c1 = V0 / MACH
    mach1 = lambda vs: (V0 + vs) / c1
    jump = lambda vs: (GAMMA + 1) * mach1(vs) ** 2 / ((GAMMA - 1) * mach1(vs) ** 2 + 2) - (V0 + vs) / vs
    vs = brentq(jump, 1e-6, V0)
    return vs, RHO0 * (V0 + vs) / vs


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=4),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_wakeup_colliding_flow(num_mpi_ranks, num_omp_threads):
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_wakeup_colliding_flow_ics(str(ic_file))
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads)
    snap = get_final_snapshot(TEST_NAME)
    assert_final_time(snap, TEST_NAME)
    with h5py.File(snap, "r") as F:
        x = F["PartType0/Coordinates"][:, 0]
        rho = F["PartType0/Density"][:]
        t = float(F["Header"].attrs["Time"])
    vs, rho2 = exact_solution()
    dx = x - 0.5
    window = np.abs(dx) < 0.25  # not yet reached by the rarefaction from the periodic seam
    rho_exact = np.where(np.abs(dx) < vs * t, rho2, RHO0)
    l1 = np.sum(np.abs(rho[window] - rho_exact[window])) / np.sum(rho_exact[window])
    shocked_mass = np.mean(rho > np.sqrt(RHO0 * rho2)) / (2 * RHO0 * (V0 + vs) * t)  # equal-mass cells
    print(f"{TEST_NAME}: L1(rho) = {l1:.4f}, shocked mass / exact = {shocked_mass:.4f}")
    assert l1 < L1_TOL, f"density profile L1 error {l1:.4f} against the exact solution exceeds {L1_TOL}"
    assert abs(shocked_mass - 1) < SHOCKED_MASS_TOL, f"shocked mass is {shocked_mass:.4f} of the exact value"
    assert_energy_conserved(TEST_NAME, tol=ENERGY_TOL)
