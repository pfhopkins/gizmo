"""1D linear sound wave with the meshless finite-volume solver (MFV) on a fixed mesh (HYDRO_FIX_MESH_MOTION=0, and
HYDRO_REGULAR_GRID): after one period the density must match the exact travelling wave to 1% of its amplitude.

On a fixed mesh the faces do not move. If the face frame is built from a cell's fluid velocity instead of its
mesh-generating point's velocity, the mass fluxes are wrong at linear order and the wave loses ~17% of its amplitude
and ~0.1 of a period in phase per period, independent of resolution.
"""
import sys
from os import chdir, getcwd
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import (build_gizmo_for_test, run_test, clean_test_outputs, stash_baseline_output, finalize_variant_output,
                        get_final_snapshot, assert_final_time, default_mpi_ranks)

TEST_NAME = "soundwave_mfv_fixedmesh"
TEST_DIR = Path(__file__).parent
N_CELLS = 128
sys.path.insert(0, str(TEST_DIR))
from make_soundwave_mfv_fixedmesh_ics import make_soundwave_mfv_fixedmesh_ics, exact_density, AMPLITUDE  # noqa: E402

# Measured 2026-12-18, 2 ranks, N=128: L1/A = 2.0e-3 in both variants; 0.394 in both with the face frame built from the
# neighbour's fluid velocity.
MAX_L1 = 1.0e-2


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=2),))
@pytest.mark.parametrize("extra_config_flags", [(), ("HYDRO_REGULAR_GRID",)], ids=["fixed_mesh", "regular_grid"])
def test_soundwave_mfv_fixedmesh(num_mpi_ranks, extra_config_flags):
    make_soundwave_mfv_fixedmesh_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), N_CELLS)
    clean_test_outputs(TEST_NAME, extra_config_flags)
    build_gizmo_for_test(TEST_NAME, 0, extra_config_flags)
    stash_baseline_output(TEST_NAME, extra_config_flags)
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        try:
            run_test(TEST_NAME, num_mpi_ranks, 0)
        finally:
            chdir(cwd)
    finally:
        finalize_variant_output(TEST_NAME, extra_config_flags)
    snap = get_final_snapshot(TEST_NAME, extra_config_flags)
    assert_final_time(snap, TEST_NAME)
    with h5py.File(snap, "r") as f:
        t = f["Header"].attrs["Time"]
        x = f["PartType0/Coordinates"][:, 0]
        rho = f["PartType0/Density"][:]
    l1 = np.mean(np.abs(rho - exact_density(x, t))) / AMPLITUDE
    print(f"L1(rho)/A = {l1:.3e} at N={N_CELLS}")
    assert l1 < MAX_L1, f"L1 density error {l1:.3e} of the wave amplitude after one period on a fixed mesh"
