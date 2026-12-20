"""Sedov-Taylor blast wave test (Hopkins 2015)

Compares radial profiles of the blast wave against the analytic Sedov solution.
The exact solution file has columns: radius, temperature, density, radial_velocity.
"""

from glob import glob
from os import chdir, getcwd
from os.path import isfile
import pytest
import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import binned_statistic
from matplotlib import pyplot as plt
import h5py

from meshoid import Meshoid
from gizmo.test import (
    assert_energy_conserved,
    build_and_run_test,
    default_mpi_ranks,
    download_test_files,
    flush_colorbar,
    assert_final_time,
    get_final_snapshot,
    default_omp_threads,
    variant_output_dir,
)


def plot_sedov_density_slice(coords, rho, output_dir="."):
    """Plot a density slice through the Sedov blast center."""
    box_center = 3.0
    M = Meshoid(coords)
    center = np.array([box_center, box_center, box_center])
    rho_slice = M.Slice(np.log10(rho), res=1024, plane="z", center=center, size=4.0, order=0)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(rho_slice.T, origin="lower", cmap="inferno", extent=[-2, 2, -2, 2])
    flush_colorbar(im, ax=ax, label="log10(Density)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Sedov Blast - Density Slice")
    fig.savefig(output_dir + "/Density_2D.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# MFV energy check, merging on: kicks that applied the mass budget with the cell's own u and v created 7e-3 of the blast
# energy here (first order in the step) and merges discarded the merged pairs' centre-of-mass kinetic energy (-2.8e-3);
# with both fixed, about 2e-4 remains.
MFV_ENERGY_TOL = 1e-3
# Galilean check: the same blast in a bulk flow of Mach 90 (in the ambient gas), merging off so that no merge decision
# differs from the run at rest; profiles and energy are taken in the frame of the flow. A kick that is exactly
# conservative in the lab frame fails this (it heats the ambient gas, 3.4e-2 of the blast energy at this speed).
SEDOV_BOOST = 30.0
# per case: extra Config flags, parameter overrides, energy-conservation tolerance, bulk velocity of the ICs. The MFV
# cases run a 32^3 cut-out of the same glass (make_sedov_small_ics.py), to stay cheap; it has the same blast energy and
# exact solution.
CASES = [
    pytest.param((), None, 0.1, 0.0, id="mfm"),
    pytest.param(("HYDRO_MESHLESS_FINITE_VOLUME",), {"InitCondFile": "sedov_small_ics"}, MFV_ENERGY_TOL, 0.0, id="mfv_small"),
    pytest.param(("HYDRO_MESHLESS_FINITE_VOLUME", "PREVENT_PARTICLE_MERGE_SPLIT"), {"InitCondFile": "sedov_small_ics_boosted"},
                 MFV_ENERGY_TOL, SEDOV_BOOST, id="mfv_small_boosted"),
]


def rest_frame_energy(snapshot_file, v_frame):
    """Thermal + kinetic gas energy in the frame moving at v_frame."""
    with h5py.File(snapshot_file, "r") as F:
        g = F["PartType0"]
        v = g["Velocities"][:] - v_frame
        return np.sum(g["Masses"][:] * (g["InternalEnergy"][:] + 0.5 * np.sum(v**2, axis=1)))


def generate_small_ics(test_name, ic_name, boost=0.0):
    """Cut the small ICs out of the downloaded glass (once)."""
    if isfile(f"test/{test_name}/{ic_name}.hdf5"):
        return
    from make_sedov_small_ics import make_sedov_small_ics
    cwd = getcwd()
    chdir(f"test/{test_name}/")
    try:
        download_test_files(test_name)
        make_sedov_small_ics(f"{test_name}_ics.hdf5", f"{ic_name}.hdf5", boost=boost)
    finally:
        chdir(cwd)


# Sedov is the control for the wakeup kick-reversal work: a strong adiabatic shock generates many hydro
# wakeups, but with no sinks, spawning or merging the reversal never fires, so it conserves here and any
# candidate mitigation must leave the L1 error against the exact Sedov-Taylor solution untouched.
@pytest.mark.parametrize(
    "num_mpi_ranks,num_omp_threads",
    [(default_mpi_ranks(), default_omp_threads())],
)
@pytest.mark.parametrize("extra_config_flags,param_overrides,energy_tol,boost", CASES)
def test_sedov(num_mpi_ranks, num_omp_threads, extra_config_flags, param_overrides, energy_tol, boost):
    test_name = "sedov"
    if param_overrides:
        generate_small_ics(test_name, param_overrides["InitCondFile"], boost)
    build_and_run_test(test_name, num_mpi_ranks, num_omp_threads, extra_config_flags, param_overrides=param_overrides)
    plot_dir = variant_output_dir(test_name, extra_config_flags) if extra_config_flags else f"test/{test_name}"

    final_snap = get_final_snapshot(test_name, extra_config_flags)
    assert_final_time(final_snap, test_name)

    # Load simulation data (in the frame of the bulk flow, if any)
    from make_sedov_small_ics import BOOST_DIR
    with h5py.File(final_snap, "r") as F:
        coords = F["PartType0/Coordinates"][:]
        rho_sim = F["PartType0/Density"][:]
        vel = F["PartType0/Velocities"][:] - boost * BOOST_DIR
        coords = (coords - boost * BOOST_DIR * F["Header"].attrs["Time"]) % F["Header"].attrs["BoxSize"]

    # Compute radius from box center
    box_center = 3.0  # BoxSize/2
    r_sim = np.sqrt(np.sum((coords - box_center) ** 2, axis=1))
    vr_sim = np.sum(vel * (coords - box_center), axis=1) / (r_sim + 1e-30)

    # Load exact solution: radius, temperature, density, radial_velocity
    exact = np.loadtxt(f"test/{test_name}/sedov_exact.txt")
    r_exact = exact[:, 0]
    rho_exact = exact[:, 2]
    vr_exact = exact[:, 3]

    # Bin simulation data by radius and compute median
    r_bins = np.linspace(0, r_exact.max() * 0.9, 30)
    rho_binned = binned_statistic(r_sim, rho_sim, "median", r_bins)[0]
    vr_binned = binned_statistic(r_sim, vr_sim, "median", r_bins)[0]
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])

    # Interpolate exact solution to bin centers
    rho_exact_interp = interp1d(r_exact, rho_exact, bounds_error=False, fill_value="extrapolate")(r_centers)
    vr_exact_interp = interp1d(r_exact, vr_exact, bounds_error=False, fill_value="extrapolate")(r_centers)

    plot_sedov_density_slice(coords, rho_sim, output_dir=plot_dir)

    # Plot comparison
    for label, binned, exact_vals in [
        ("Density", rho_binned, rho_exact_interp),
        ("RadialVelocity", vr_binned, vr_exact_interp),
    ]:
        plt.figure()
        plt.plot(r_centers, binned, "o", markersize=3, label="GIZMO")
        plt.plot(r_centers, exact_vals, "-", color="red", label="Exact")
        plt.xlabel("r")
        plt.ylabel(label)
        plt.legend()
        plt.savefig(f"{plot_dir}/{label}.png")
        plt.close()

    # Check that the binned density profile roughly matches the exact solution
    # Use bins where the exact solution has significant density (post-shock)
    good = rho_exact_interp > 0.01
    if np.any(good):
        L1_rho = np.nanmean(np.abs(rho_binned[good] - rho_exact_interp[good])) / np.nanmean(
            np.abs(rho_exact_interp[good])
        )
        assert L1_rho < 0.3, f"Density profile L1 error {L1_rho:.4f} exceeds tolerance"

    # Energy conservation: Sedov deposits its blast energy in the ICs with no source afterwards, so the
    # total must be constant. Checked separately, since a failure shows up in the profile only indirectly.
    if boost:
        snaps = sorted(glob(f"{variant_output_dir(test_name, extra_config_flags)}/snapshot_*.hdf5"))
        e0, e1 = (rest_frame_energy(f, boost * BOOST_DIR) for f in (snaps[0], snaps[-1]))
        e_ratio = e1 / e0
        assert abs(e_ratio - 1) < energy_tol, f"sedov: rest-frame energy not conserved: E_final/E_initial = {e_ratio:.6f}"
    else:
        e_ratio = assert_energy_conserved(test_name, extra_config_flags, tol=energy_tol)
    print(f"sedov[{extra_config_flags}]: E_final/E_initial - 1 = {e_ratio - 1:.3e}")
