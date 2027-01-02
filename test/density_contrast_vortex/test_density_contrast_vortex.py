"""2D density-contrast low-Mach vortex test (natural adaptive timesteps).

Evolves a smooth Mach ~ 0.05 2D Taylor-Green vortex on a periodic [0, 1)^2
amorphous glass with a smooth entropy/density contrast rho in [0.3, 1.7] at
nearly uniform pressure. Because the sound speed varies by ~2.4x across equal-
volume cells, the problem naturally populates 3 discrete timestep bins (dt,
2*dt, 4*dt) without forcing a timestep split, directly testing low-Mach
accuracy and cross-timebin consistency.

Compares default MFV (Config.sh) and dual-moment closed MFV with
HYDRO_FIX_MESH_MOTION=8 and HYDRO_TIMEBIN_CONSISTENT_EXCHANGE
(Config_mfv_closed.sh) against a self-contained 2D compressible Euler
pseudospectral RK4 reference solution, checked against a finer spectral/time resolution.
"""

from glob import glob
from pathlib import Path
import sys
import h5py
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import cKDTree
import pytest

from gizmo.test import (
    assert_final_time,
    build_and_run_test,
    default_mpi_ranks,
    default_omp_threads,
    gas_conservation_errors,
    get_final_snapshot,
    variant_output_dir,
    variant_suffix,
)

TEST_NAME = "density_contrast_vortex"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_density_contrast_vortex_ics import (  # noqa: E402
    GAMMA,
    V0,
    make_density_contrast_vortex_ics,
    vortex_fields,
)

NX = 64
T_MAX = 0.5
_SPEC_CACHE = {}


def generate_ics():
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        make_density_contrast_vortex_ics(ic_file, nx=NX)


def _pseudospectral_reference(n_spec=64, tmax=T_MAX, nsteps=400):
    """Solve 2D compressible Euler to t = tmax via 2/3-dealiased RK4 FFT."""
    key = (n_spec, tmax, nsteps)
    if key in _SPEC_CACHE:
        return _SPEC_CACHE[key]

    x1 = (np.arange(n_spec) + 0.5) / n_spec
    X, Y = np.meshgrid(x1, x1, indexing="ij")
    rho, vx, vy, P = vortex_fields(X, Y, v0=V0, gamma=GAMMA)
    U = np.stack(
        [rho, rho * vx, rho * vy, P / (GAMMA - 1.0) + 0.5 * rho * (vx**2 + vy**2)],
        axis=0,
    )

    k1 = 2.0 * np.pi * np.fft.fftfreq(n_spec, d=1.0 / n_spec)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kmax = np.max(np.abs(k1))
    dealias = (np.abs(KX) < (2.0 / 3.0) * kmax) & (np.abs(KY) < (2.0 / 3.0) * kmax)
    iKX = 1j * KX * dealias
    iKY = 1j * KY * dealias

    def rhs(u):
        r = u[0]
        ux = u[1] / r
        uy = u[2] / r
        p = (GAMMA - 1.0) * (u[3] - 0.5 * r * (ux**2 + uy**2))
        Fx = np.stack([u[1], u[1] * ux + p, u[1] * uy, (u[3] + p) * ux], axis=0)
        Fy = np.stack([u[2], u[2] * ux, u[2] * uy + p, (u[3] + p) * uy], axis=0)
        return -np.fft.ifft2(
            iKX * np.fft.fft2(Fx, axes=(1, 2)) + iKY * np.fft.fft2(Fy, axes=(1, 2)),
            axes=(1, 2),
        ).real

    dt = tmax / nsteps
    for _ in range(nsteps):
        k1r = rhs(U)
        k2r = rhs(U + 0.5 * dt * k1r)
        k3r = rhs(U + 0.5 * dt * k2r)
        k4r = rhs(U + dt * k3r)
        U = U + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        U = np.fft.ifft2(dealias * np.fft.fft2(U, axes=(1, 2)), axes=(1, 2)).real

    rho_f = U[0]
    vx_f = U[1] / rho_f
    vy_f = U[2] / rho_f

    # Store significant Fourier modes for exact off-grid trigonometric evaluation
    modes = {}
    shift = 0.5 / n_spec
    for name, field in (("rho", rho_f), ("vx", vx_f), ("vy", vy_f)):
        F = np.fft.fft2(field) / field.size
        keep = np.abs(F) > 1e-12 * np.abs(F).max()
        kv = np.column_stack([KX[keep], KY[keep]])
        coeff = F[keep] * np.exp(-1j * (KX[keep] * shift + KY[keep] * shift))
        modes[name] = (kv, coeff)

    _SPEC_CACHE[key] = modes
    return modes


def _eval_modes(modes, key, pos_xy):
    kv, coeff = modes[key]
    return (np.exp(1j * (pos_xy @ kv.T)) @ coeff).real


@pytest.mark.parametrize("config_file", ("Config.sh", "Config_mfv_closed.sh"))
@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(max_ranks=4),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_density_contrast_vortex(num_mpi_ranks, num_omp_threads, config_file):
    generate_ics()
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, config_file=config_file)

    final_snap = get_final_snapshot(TEST_NAME, config_file=config_file)
    assert_final_time(final_snap, TEST_NAME)

    with h5py.File(final_snap, "r") as f:
        p = f["PartType0"]
        pos = p["Coordinates"][:, :2] % 1.0
        vel = p["Velocities"][:, :2]
        rho = p["Density"][:]
        mass = p["Masses"][:]
        dt_part = p["TimeStep"][:]

    vol = mass / rho
    vol_err = abs(float(np.sum(vol)) - 1.0)

    # Confirm the density contrast genuinely populates >= 3 discrete timestep bins
    dt_min = float(np.min(dt_part))
    dt_levels = np.unique(np.rint(np.log2(np.maximum(dt_part / dt_min, 1.0))).astype(int))
    assert len(dt_levels) >= 3, (
        f"Expected >= 3 active adaptive timestep bins, got levels {dt_levels.tolist()}"
    )

    # Evaluate exact pseudospectral reference at final particle positions
    modes = _pseudospectral_reference()
    vx_ref = _eval_modes(modes, "vx", pos)
    vy_ref = _eval_modes(modes, "vy", pos)
    rho_ref = _eval_modes(modes, "rho", pos)

    dv = np.hypot(vel[:, 0] - vx_ref, vel[:, 1] - vy_ref)
    drho = np.abs(rho - rho_ref)
    l1_v = float(np.sum(vol * dv) / np.sum(vol))
    l1_rho = float(np.sum(vol * drho) / np.sum(vol))

    dnn_min = float(cKDTree(pos, boxsize=1.0).query(pos, k=2)[0][:, 1].min() * NX)

    # Save diagnostic comparison plot
    suffix = variant_suffix(config_file=config_file)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    sc0 = ax0.scatter(pos[:, 0], pos[:, 1], c=rho, s=4, cmap="viridis", vmin=0.3, vmax=1.7)
    fig.colorbar(sc0, ax=ax0, label=r"$\rho$")
    ax0.set_aspect("equal")
    ax0.set_xlabel("x")
    ax0.set_ylabel("y")
    sc1 = ax1.scatter(pos[:, 0], pos[:, 1], c=dv, s=4, cmap="magma")
    fig.colorbar(sc1, ax=ax1, label=r"$|\mathbf{v} - \mathbf{v}_{\rm ref}|$")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    fig.savefig(f"test/{TEST_NAME}/vortex{suffix}.png", dpi=150)
    plt.close(fig)

    # Conservation checks between first and final snapshot (MFV writes predicted snapshot states)
    snaps = sorted(glob(f"{variant_output_dir(TEST_NAME, config_file=config_file)}/snapshot_*.hdf5"))
    err = gas_conservation_errors(snaps[0], final_snap)

    # Physical accuracy, conservation, and particle-order assertions
    assert dnn_min > 0.55, f"Unexpected particle pairing: min(d_nn)/dx = {dnn_min:.3f}"
    if config_file == "Config.sh":
        # Default MFV: noisy at Mach 0.05 (~4.6e-3), sanity bar ensures stable evolution
        assert err["energy"] < 1e-5, f"Default MFV total energy changed by {err['energy']:.3e}"
        assert err["momentum"] < 1e-5, f"Default MFV total momentum changed by {err['momentum']:.3e}"
        assert l1_v < 1.0e-2, f"Default MFV L1(v) = {l1_v:.3e} exceeds 1e-2"
        assert l1_rho < 1.0e-2, f"Default MFV L1(rho) = {l1_rho:.3e} exceeds 1e-2"
    else:
        # Closed MFV (mode 8 + low-Mach + timebin fix): ~3.5e-5 in L1(v) (>130x below default)
        assert err["energy"] < 1e-6, f"Closed MFV total energy changed by {err['energy']:.3e}"
        assert err["momentum"] < 1e-7, f"Closed MFV total momentum changed by {err['momentum']:.3e}"
        assert l1_v < 8.0e-5, f"Closed MFV L1(v) = {l1_v:.3e} exceeds 8e-5"
        assert l1_rho < 2.5e-4, f"Closed MFV L1(rho) = {l1_rho:.3e} exceeds 2.5e-4"
        assert vol_err < 1e-7, f"Closed MFV total volume error {vol_err:.3e} exceeds 1e-7"
