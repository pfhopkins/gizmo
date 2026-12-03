"""The IR radiation temperature is carried by the radiation: a static (FREEZE_HYDRO), transparent box of metal-free gas
(32^3 glass, 8 pc, IR optical depth per cell ~1e-10) starts with a weak, cold IR field (T_rad = 10 K). The cells within
10% of the box edge are held by RT_ISRF_BACKGROUND at the interstellar background, 1e4 times the initial energy density
(0.39 eV/cm^3 x InterstellarRadiationFieldStrength + 0.26 eV/cm^3 of CMB) at T_rad = InitRadiationTemp = 100 K. A front
runs in from the edge and the interior fills to the edge's energy density.

Nothing absorbs or emits, so transport conserves the photons: T_rad is the energy per photon, and the interior must end
with the photon-weighted mean temperature sum(E) / sum(E / T_rad) of what it holds, i.e. of its own initial radiation
(1e-4 of the final energy, at 10 K) and the radiation that came in from the edge (at 100 K): 99.9 K.

Pass: (a) the interior's energy density is within 5% of the edge's (the fill completed); (b) the photon-weighted mean
T_rad of the interior (the cells that are not held) is within 5% of the expected value; (c) the median T_rad of the inner
half of the box (|x - centre| < L/4 in each coordinate, at least 5 cells from the edge) is within 10% of the edge's.
Measured on 2 and 4 ranks: (b) 98.4-98.6 K and (c) 96-98 K when the mixed temperature is bounded by the temperature of
the incoming radiation; (b) 38-45 K and (c) 30-32 K when it is bounded by the ratio of the net (inflow - outflow) rates,
which admits a rise only while inflow / outflow > T_inflow / T_cell."""

import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path

import h5py
import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks

TEST_NAME = "rt_trad_advection"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
from make_rt_trad_advection_ics import make_rt_trad_advection_ics, BOX_SIZE, EGY_DENSITY_UNIT, EV_ERG  # noqa: E402

T_COLD, T_EDGE_ISRF, T_CMB = 10.0, 100.0, 2.73  # K; T_EDGE_ISRF is InitRadiationTemp in the params
STRENGTH = 1e6  # InterstellarRadiationFieldStrength in the params
# get_background_isrf_urad and background_isrf_cmb_Teff: the held edge's IR energy density [eV/cm^3] and T_rad [K]
U_EDGE_EV = STRENGTH * 0.39 + 0.26
T_EDGE = (STRENGTH * 0.39 * T_EDGE_ISRF + 0.262 * T_CMB) / (STRENGTH * 0.39 + 0.262)
U_START_EV = 1e-4 * U_EDGE_EV
EDGE = 0.1  # fraction of the box held at each face (rt_apply_boundary_conditions)
TOL_U, TOL_T_PHOTON, TOL_T_MEDIAN = 0.05, 0.05, 0.10


def load(snapshot):
    with h5py.File(snapshot, "r") as F:
        g = F["PartType0"]
        x = g["Coordinates"][:]
        e = g["PhotonEnergy"][:].reshape(len(x), -1)[:, -1].astype(np.float64)
        u = e * g["Density"][:] / g["Masses"][:] * EGY_DENSITY_UNIT / EV_ERG
        return float(F["Header"].attrs["Time"]), x, e, u, g["IRBand_Radiation_Temperature"][:].astype(np.float64)


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=8),))
def test_rt_trad_advection(num_mpi_ranks):
    make_rt_trad_advection_ics(str(TEST_DIR / f"{TEST_NAME}_ics.hdf5"), u_ir_ev=U_START_EV, t_rad=T_COLD)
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

    print("\n   time    T_rad [K]: inner-half median [min, max]   photon-weighted mean of the interior   u_IR / u_edge (interior median)")
    for snap in snaps:
        t, x, e, u, trad = load(snap)
        interior = np.all((x > EDGE * BOX_SIZE) & (x < (1 - EDGE) * BOX_SIZE), axis=1)
        inner = np.all(np.abs(x - 0.5 * BOX_SIZE) < 0.25 * BOX_SIZE, axis=1)
        t_photon = e[interior].sum() / np.sum(e[interior] / trad[interior])
        print(f"  {t:6.3f}   {np.median(trad[inner]):8.3f} [{trad[inner].min():8.3f}, {trad[inner].max():8.3f}]          {t_photon:8.3f}"
              f"                          {np.median(u[interior]) / U_EDGE_EV:.4f}")
    # what the interior holds: its initial radiation and what came in from the edge
    f_initial = U_START_EV / np.mean(u[interior])
    t_expected = 1 / (f_initial / T_COLD + (1 - f_initial) / T_EDGE)
    ratio_u, ratio_photon, ratio_median = np.median(u[interior]) / U_EDGE_EV, t_photon / t_expected, np.median(trad[inner]) / T_EDGE
    print(f"final: interior u_IR / edge u_IR = {ratio_u:.4f}; photon-weighted mean T_rad of the interior {t_photon:.3f} K = "
          f"{ratio_photon:.4f} x the expected {t_expected:.3f} K; inner-half median T_rad = {ratio_median:.4f} x the edge's {T_EDGE:.2f} K "
          f"(initial {T_COLD:g} K)")
    assert abs(ratio_u - 1) < TOL_U, f"the interior did not fill: u_IR = {ratio_u:.3f} x the edge's"
    assert abs(ratio_photon - 1) < TOL_T_PHOTON, \
        f"photons not conserved by transport: photon-weighted mean T_rad of the interior is {t_photon:.2f} K, expected {t_expected:.2f} K"
    assert abs(ratio_median - 1) < TOL_T_MEDIAN, \
        f"interior T_rad = {np.median(trad[inner]):.2f} K = {ratio_median:.3f} x the {T_EDGE:.2f} K of the radiation that filled it"
