"""1D linear sound wave with the meshless finite-volume solver (MFV) and a flow-following mesh: second-order convergence.

The wave is run for one period at N = 128 and 256 cells with equal timesteps, and the L1 density error against the exact
travelling wave must fall by a factor > 3 per doubling (second order gives ~4). A mesh point that drifts with the
velocity at the start of its step instead of the mid-step velocity makes the error first order (factor ~2.2), as an
amplitude growth proportional to dt.
"""
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path
from shutil import rmtree

import h5py
import numpy as np
import pytest

from gizmo.test import (build_gizmo_for_test, run_test, clean_test_outputs, assert_final_time, default_mpi_ranks,
                        variant_suffix)

TEST_NAME = "soundwave_mfv"
TEST_DIR = Path(__file__).parent
RESOLUTIONS = (128, 256)
sys.path.insert(0, str(TEST_DIR))
from make_soundwave_mfv_ics import make_soundwave_mfv_ics, exact_density, AMPLITUDE  # noqa: E402

# Measured 2026-12-18, 2 ranks: L1/A at N=128, 256 = 2.44e-3, 6.35e-4 (ratio 3.84; mode 7: 2.46e-3, 6.42e-4, 3.83). With
# the mesh points drifting at the start-of-step velocity: 4.26e-3, 1.92e-3 (2.22; mode 7: 4.29e-3, 1.92e-3, 2.23).
MIN_CONVERGENCE_RATIO = 3.0
MAX_L1_FINE = 1.0e-3


def l1_density_error(snapshot):
    with h5py.File(snapshot, "r") as f:
        t = f["Header"].attrs["Time"]
        x = f["PartType0/Coordinates"][:, 0]
        rho = f["PartType0/Density"][:]
    return np.mean(np.abs(rho - exact_density(x, t))) / AMPLITUDE


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=2),))
@pytest.mark.parametrize("extra_config_flags", [(), ("HYDRO_FIX_MESH_MOTION=7",)], ids=["smoothed_mesh", "lagrangian_mesh"])
def test_soundwave_mfv(num_mpi_ranks, extra_config_flags):
    clean_test_outputs(TEST_NAME, extra_config_flags)
    build_gizmo_for_test(TEST_NAME, 0, extra_config_flags)
    l1 = {}
    for n in RESOLUTIONS:
        ics = f"soundwave_mfv_N{n}_ics"
        outdir = f"output{variant_suffix(extra_config_flags)}_N{n}"
        make_soundwave_mfv_ics(str(TEST_DIR / f"{ics}.hdf5"), n)
        rmtree(TEST_DIR / outdir, ignore_errors=True)
        cwd = getcwd()
        try:
            chdir(TEST_DIR)
            run_test(TEST_NAME, num_mpi_ranks, 0, param_overrides={"InitCondFile": ics, "OutputDir": outdir})
        finally:
            chdir(cwd)
        snap = sorted(glob(str(TEST_DIR / outdir / "snapshot_*.hdf5")))[-1]
        assert_final_time(snap, TEST_NAME)
        l1[n] = l1_density_error(snap)
    ratio = l1[RESOLUTIONS[0]] / l1[RESOLUTIONS[1]]
    print(f"L1(rho)/A: N={RESOLUTIONS[0]} {l1[RESOLUTIONS[0]]:.3e}, N={RESOLUTIONS[1]} {l1[RESOLUTIONS[1]]:.3e}, ratio {ratio:.2f}")
    assert ratio > MIN_CONVERGENCE_RATIO, f"L1 density error falls by {ratio:.2f} per doubling of N: not second order"
    assert l1[RESOLUTIONS[1]] < MAX_L1_FINE, f"L1 density error {l1[RESOLUTIONS[1]]:.3e} A at N={RESOLUTIONS[1]}"
