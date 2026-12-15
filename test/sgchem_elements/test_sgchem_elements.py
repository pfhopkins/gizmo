"""SGCHEM carries the 10 element slots: their values and the mean molecular weight of the gas.

The network does not act yet, so switching SGCHEM on must leave gas with the composition of its metallicity. 512 cells of hot,
fully ionized gas at solar and at zero metallicity: every element slot of the snapshot against the solar mass fractions written
out below, the mean molecular weight that Temperature / InternalEnergy implies against ionized gas of that composition (with an
empty helium slot it is 18 per cent too low), and the start-up line that says that the network does not act.
"""

import glob
from os import chdir, getcwd

import numpy as np
import pytest

from gizmo.test import (
    build_gizmo_for_test, clean_test_outputs, default_mpi_ranks, default_omp_threads, run_test, variant_output_dir,
)

TEST_NAME = "sgchem_elements"
TEST_DIR = f"test/{TEST_NAME}"
# mass fractions of total metals, He, C, N, O, Ne, Mg, Si, S, Ca, Fe at solar metallicity (core/init.cc) and in primordial gas
SOLAR = np.array([0.02, 0.28, 3.26e-3, 1.32e-3, 8.65e-3, 2.22e-3, 9.31e-4, 1.08e-3, 6.44e-4, 1.01e-4, 1.73e-3])
PRIMORDIAL = np.array([0, 0.24] + [0] * 9)
BOLTZMANN, PROTONMASS = 1.380649e-16, 1.67262192e-24
SPECIFIC_ENERGY = 2e5   # (km/s)^2, about 1e7 K


def write_ics(filename, ngas=512):
    import h5py
    rng = np.random.default_rng(1)
    with h5py.File(filename, "w") as f:
        h = f.create_group("Header")
        for key, value in dict(NumPart_ThisFile=[ngas, 0, 0, 0, 0, 0], NumPart_Total=[ngas, 0, 0, 0, 0, 0], NumPart_Total_HighWord=[0] * 6,
                               MassTable=[0.0] * 6, Time=0.0, Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0,
                               HubbleParam=1.0, Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0,
                               Flag_DoublePrecision=1).items():
            h.attrs[key] = value
        g = f.create_group("PartType0")
        g["Coordinates"] = rng.uniform(0, 1, (ngas, 3))
        g["Velocities"] = np.zeros((ngas, 3))
        g["ParticleIDs"] = np.arange(1, ngas + 1, dtype=np.uint32)
        g["Masses"] = np.full(ngas, 3.3e-3 / ngas)
        g["InternalEnergy"] = np.full(ngas, SPECIFIC_ENERGY)


def ionized_mean_molecular_weight(helium, metals):
    """Mass per particle of fully ionized gas as the default cooling counts it: electrons from H and He, metals as neutral atoms of mass 16."""
    hydrogen = 1 - helium - metals
    electrons_per_h = 1 + 2 * helium / (4 * (1 - helium))
    return 1 / (hydrogen * (1 + electrons_per_h) + helium / 4 + metals / 16)


@pytest.mark.parametrize("metallicity,expected", [(1, SOLAR), (0, PRIMORDIAL)], ids=["solar", "primordial"])
def test_elements(metallicity, expected):
    import h5py
    clean_test_outputs(TEST_NAME)
    build_gizmo_for_test(TEST_NAME, default_omp_threads())
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        write_ics(f"{TEST_NAME}_ics.hdf5")
        run_test(TEST_NAME, min(default_mpi_ranks(), 2), default_omp_threads(), param_overrides={"InitMetallicity": metallicity})
    finally:
        chdir(cwd)
    with h5py.File(sorted(glob.glob(variant_output_dir(TEST_NAME) + "/snapshot_*.hdf5"))[-1], "r") as f:
        z, t, u = (f["PartType0"][k][:] for k in ("Metallicity", "Temperature", "InternalEnergy"))
    problems = []
    if z.shape[1] != 11:
        problems.append(f"{z.shape[1]} element slots, expected 11")
    else:
        for name, got, want in zip("Z He C N O Ne Mg Si S Ca Fe".split(), z.T, expected):
            if not np.allclose(got, want, rtol=1e-5, atol=1e-12):
                problems.append(f"mass fraction of {name} {got.min():.4g}..{got.max():.4g}, expected {want:.4g}")
    mu = t * BOLTZMANN / (2 / 3 * u * 1e10 * PROTONMASS)
    want = ionized_mean_molecular_weight(expected[1], expected[0])
    print(f"RESULT Z={metallicity}: He {z[0, 1]:.5f}, mean molecular weight {mu.min():.5f}..{mu.max():.5f}, expected {want:.5f}, T {t.min():.3e}..{t.max():.3e} K")
    if not np.all(np.abs(mu / want - 1) < 2e-3):
        problems.append(f"mean molecular weight {mu.min():.5f}..{mu.max():.5f}, expected {want:.5f}")
    if "SGCHEM: chemistry network 5 is compiled in but does not act yet" not in open(f"{TEST_DIR}/test_{TEST_NAME}.out", errors="replace").read():
        problems.append("the log does not say that the network does not act")
    assert not problems, "; ".join(problems)
