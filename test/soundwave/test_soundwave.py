"""Sound wave test: a linear sound wave (amplitude 1e-6) travels once around a periodic 1D box, after which the gas
should match the initial snapshot.

Cases: the default solver (MFM) on three rank/thread layouts, and the meshless finite-volume solver (MFV) with
flow-following mesh motion, smoothed (the default, HYDRO_FIX_MESH_MOTION=5) and Lagrangian (=7), and on a mesh that
does not move (HYDRO_FIX_MESH_MOTION=0, HYDRO_REGULAR_GRID). The MFV cases also bound the L1 density error: mesh points
that drift with the start-of-step velocity instead of the mid-step velocity make it first order in time, and faces
framed by a neighbour's fluid velocity instead of its mesh velocity make it O(1) on a fixed mesh.
"""

import h5py
import numpy as np
import pytest
from gizmo.test import (
    build_and_run_test,
    assert_snapshots_are_close,
    plot_1D_snapshot_comparison,
    assert_final_time,
    get_final_snapshot,
    variant_output_dir,
)

# L1 density error in units of the wave amplitude, measured 2026-12-18 on 2 ranks: 1.0e-5 (modes 5 and 7); 2.3e-4 with
# the mesh drifting at the start-of-step velocity
MFV_MOVING_MESH_MAX_L1 = 5e-5
# on a fixed mesh (mode 0 and the regular grid): 1.2e-4 (the first mass exchange is skipped at startup, an error first
# order in dt); 0.39 with faces framed by the neighbour's fluid velocity
MFV_FIXED_MESH_MAX_L1 = 5e-4

# per case: MPI ranks, OpenMP threads, extra Config flags (solver, mesh motion), max L1 density error in units of the
# wave amplitude (None: final-vs-initial comparison only)
CASES = [
    pytest.param(8, 0, (), None, id="8-0"),
    pytest.param(1, 8, (), None, id="1-8"),
    pytest.param(4, 2, (), None, id="4-2"),
    pytest.param(2, 0, ("HYDRO_MESHLESS_FINITE_VOLUME",), MFV_MOVING_MESH_MAX_L1, id="mfv_smoothed_mesh"),
    pytest.param(2, 0, ("HYDRO_MESHLESS_FINITE_VOLUME", "HYDRO_FIX_MESH_MOTION=7"), MFV_MOVING_MESH_MAX_L1,
                 id="mfv_lagrangian_mesh"),
    pytest.param(2, 0, ("HYDRO_MESHLESS_FINITE_VOLUME", "HYDRO_FIX_MESH_MOTION=0"), MFV_FIXED_MESH_MAX_L1,
                 id="mfv_fixed_mesh"),
    pytest.param(2, 0, ("HYDRO_MESHLESS_FINITE_VOLUME", "HYDRO_REGULAR_GRID"), MFV_FIXED_MESH_MAX_L1,
                 id="mfv_regular_grid"),
]


def l1_density_error(initial_snap, final_snap):
    """Mean |rho_final - rho_initial| per cell over the initial wave amplitude. TimeMax is one wave period, so the
    initial profile is the exact final one."""
    rho = []
    for s in (initial_snap, final_snap):
        with h5py.File(s, "r") as f:
            rho.append(f["PartType0/Density"][:][np.argsort(f["PartType0/ParticleIDs"][:])])
    return np.mean(np.abs(rho[1] - rho[0])) / (np.ptp(rho[0]) / 2)


@pytest.mark.parametrize("num_mpi_ranks,num_omp_threads,extra_config_flags,max_l1_density", CASES)
def test_soundwave(num_mpi_ranks, num_omp_threads, extra_config_flags, max_l1_density):
    test_name = "soundwave"
    build_and_run_test(test_name, num_mpi_ranks, num_omp_threads, extra_config_flags)
    outputdir = variant_output_dir(test_name, extra_config_flags)
    final_snap = get_final_snapshot(test_name, extra_config_flags)
    assert_final_time(final_snap, test_name)

    initial_snap = outputdir + "/snapshot_000.hdf5"
    l1 = l1_density_error(initial_snap, final_snap)
    print(f"soundwave{extra_config_flags}: L1(rho)/A = {l1:.3e}")
    assert_snapshots_are_close(initial_snap, final_snap, rtol=1e-5, atol=1e-8)
    plot_1D_snapshot_comparison(initial_snap, final_snap, output_dir=outputdir if extra_config_flags else f"test/{test_name}")
    if max_l1_density is not None:
        assert l1 < max_l1_density, f"L1 density error {l1:.3e} of the wave amplitude after one period"
