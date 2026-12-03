"""The IR radiation temperature is carried by the radiation when a nearly empty region fills fast. A static
(FREEZE_HYDRO), transparent, periodic box of metal-free gas (32^3 glass, 8 pc, IR optical depth per cell ~1e-10) holds
a slab |x - L/2| < L/8 of strong IR radiation at T_hot = 1000 K; the rest of the box holds 1e-4 of that energy density
at T_cold = 10 K. The slab's radiation streams out and fills the rest of the box, each cell within a few steps.

Nothing absorbs or emits and nothing is held at a boundary, so transport conserves the photons: T_rad is the energy per
photon, and the photon-weighted mean sum(E) / sum(E / T_rad) of the whole box cannot change (971.2 K here). The region
outside the slab holds what it received from the slab and at most all of the initial cold photons (3e-4 of the energy),
so once it holds more than half of the energy its photon-weighted mean T_rad is within 3% of the box's.

Pass: (a) the photon-weighted mean T_rad of the whole box is within 2% of its initial value; (b) that of the region
outside the slab is within 5% of the box's initial value; (c) the median T_rad outside the slab is within 10% of T_hot;
(d) the region outside the slab filled: it holds more than half of the energy."""

import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path

import h5py
import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks

TEST_NAME = "rt_trad_reservoir"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
from make_rt_trad_reservoir_ics import make_rt_trad_reservoir_ics, in_slab  # noqa: E402

T_HOT, T_COLD = 1000.0, 10.0  # K
U_HOT_EV = 3.9e5  # eV/cm^3
TOL_T_BOX, TOL_T_PHOTON, TOL_T_MEDIAN, MIN_E_OUTSIDE = 0.02, 0.05, 0.10, 0.5


def load(snapshot):
    with h5py.File(snapshot, "r") as F:
        g = F["PartType0"]
        x = g["Coordinates"][:]
        e = g["PhotonEnergy"][:].reshape(len(x), -1)[:, -1].astype(np.float64)
        return float(F["Header"].attrs["Time"]), x, e, g["IRBand_Radiation_Temperature"][:].astype(np.float64)


def t_photon(e, trad):
    return e.sum() / np.sum(e / trad)


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_trad_reservoir(num_mpi_ranks):
    t_box_initial = make_rt_trad_reservoir_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), u_hot_ev=U_HOT_EV, t_hot=T_HOT, t_cold=T_COLD)
    build_gizmo_for_test(TEST_NAME, 0)
    shutil.rmtree(TEST_DIR / "output", ignore_errors=True)
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks, 0, timeout=1200, restart_flag=2)  # the photon energies are only read from a snapshot
    finally:
        chdir(cwd)
    snaps = sorted(glob(f"{TEST_DIR}/output/snapshot_*.hdf5"))
    assert_final_time(snaps[-1], TEST_NAME)

    print(f"\n   time   photon-weighted T_rad [K]: box (initial {t_box_initial:.3f})   outside the slab   "
          "outside: median [min] T_rad [K]   outside's share of the energy")
    for snap in snaps:
        t, x, e, trad = load(snap)
        out = ~in_slab(x)
        print(f"  {t:6.3f}   {t_photon(e, trad):9.3f}   {t_photon(e[out], trad[out]):9.3f}   "
              f"{np.median(trad[out]):9.3f} [{trad[out].min():9.3f}]   {e[out].sum() / e.sum():.4f}")
    ratio_box, ratio_photon = t_photon(e, trad) / t_box_initial, t_photon(e[out], trad[out]) / t_box_initial
    ratio_median, share = np.median(trad[out]) / T_HOT, e[out].sum() / e.sum()
    print(f"final: photon-weighted T_rad of the box = {ratio_box:.4f} x initial; outside the slab: photon-weighted "
          f"{ratio_photon:.4f} x the box's initial, median {ratio_median:.4f} x T_hot, share of the energy {share:.4f}")
    assert share > MIN_E_OUTSIDE, f"the region outside the slab did not fill: it holds {share:.3f} of the energy"
    assert abs(ratio_box - 1) < TOL_T_BOX, \
        f"photons not conserved: the box's photon-weighted mean T_rad is {ratio_box:.4f} x its initial {t_box_initial:.2f} K"
    assert abs(ratio_photon - 1) < TOL_T_PHOTON, \
        f"the radiation that filled the box was relabelled: photon-weighted T_rad outside the slab {ratio_photon:.4f} x the box's initial"
    assert abs(ratio_median - 1) < TOL_T_MEDIAN, \
        f"median T_rad outside the slab {ratio_median * T_HOT:.2f} K = {ratio_median:.3f} x the {T_HOT:g} K of the radiation that filled it"
