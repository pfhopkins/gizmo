"""2D Gresho-Chan vortex dual-moment closure regression test (default MFM, closed MFM, closed MFV).

Fast, self-contained pytest regression guard on deterministic 2D damped-repulsion
pseudo-glasses (64^2 and 128^2, normalized 2D cubic-spline kernel area estimates)
verifying three core physical behaviors:
  1. Closed MFV with mesh steering converges cleanly, reduces effective numerical
     viscosity by >5x relative to default MFM at 128^2, and preserves regular
     particle spacing with zero particle pairing.
  2. Default MFM stays ordered (no pairing) via its unclosed-face repulsive force
     at the cost of high numerical dissipation.
  3. Closed MFM removes dissipation before pairing onset (t = 0.2, gamma = 2) but
     develops shear-driven kinematic pairing inside the sheared ring (r in [0.2, 0.4])
     by t = 1.0 (gamma = 10) because it lacks mesh regularization.
"""
from __future__ import annotations

from glob import glob
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree
import pytest

from gizmo.test import (
    build_and_run_test,
    assert_final_time,
    default_mpi_ranks,
    default_omp_threads,
    problem_output_dir,
)

TEST_NAME = "gresho_dual_moment"
TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from make_gresho_dual_moment_ics import gresho_vphi, make_gresho_dual_moment_ics  # noqa: E402

Z_ENSTROPHY = 17.40  # int omega^2 dA for unit-density Gresho vortex


def _ensure_ics():
    for nx in (64, 128):
        ic = TEST_DIR / f"gresho_{nx}_ics.hdf5"
        if not ic.exists():
            make_gresho_dual_moment_ics(str(ic), nx=nx, seed=42)


def _snaps(params_name: str, config_file: str) -> list[str]:
    odir = problem_output_dir(TEST_NAME, params_name=params_name, config_file=config_file)
    snaps = sorted(glob(f"{odir}/snapshot_*.hdf5"))
    assert snaps, f"No snapshots in {odir}"
    return snaps


def _ic_ekin(nx: int) -> float:
    with h5py.File(TEST_DIR / f"gresho_{nx}_ics.hdf5", "r") as h:
        m = h["PartType0/Masses"][:]
        v = h["PartType0/Velocities"][:, :2]
    return float(0.5 * np.sum(m * np.sum(v * v, axis=1)))


def _measure_gresho(snap_path: str, nx: int, ek0: float) -> dict:
    with h5py.File(snap_path, "r") as h:
        t = float(h["Header"].attrs["Time"])
        pos = np.mod(h["PartType0/Coordinates"][:, :2], 1.0)
        vel = h["PartType0/Velocities"][:, :2]
        m = h["PartType0/Masses"][:]
        rho = h["PartType0/Density"][:]
    vol = m / rho
    dx_v = pos[:, 0] - 0.5
    dy_v = pos[:, 1] - 0.5
    r = np.hypot(dx_v, dy_v)
    vphi_ex = gresho_vphi(r)
    inv_r = np.where(r > 1e-12, 1.0 / r, 0.0)
    ev = np.hypot(vel[:, 0] + vphi_ex * dy_v * inv_r, vel[:, 1] - vphi_ex * dx_v * inv_r)
    l1_v = float(np.sum(vol * ev) / np.sum(vol))
    ek = float(0.5 * np.sum(m * np.sum(vel * vel, axis=1)))
    nu_eff = -(ek - ek0) / (Z_ENSTROPHY * t) if t > 0 else 0.0

    dx = 1.0 / nx
    d, _ = cKDTree(pos, boxsize=1.0).query(pos, k=2, workers=-1)
    nn1 = d[:, 1] / dx
    ring = (r >= 0.2) & (r <= 0.4)
    return {
        "t": t,
        "l1_v": l1_v,
        "nu_eff": nu_eff,
        "nn1_min": float(np.min(nn1)),
        "nn1_ring_min": float(np.min(nn1[ring])),
        "n_paired_ring": int(np.sum(nn1[ring] < 0.3)),
    }


def _snap_near_time(snaps: list[str], target_t: float) -> str:
    def _t(p):
        with h5py.File(p, "r") as h:
            return float(h["Header"].attrs["Time"])
    return min(snaps, key=lambda p: abs(_t(p) - target_t))


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_gresho_dual_moment(num_mpi_ranks, num_omp_threads):
    _ensure_ics()
    ek0 = {64: _ic_ekin(64), 128: _ic_ekin(128)}

    res = {}
    for tag, cfg in [
        ("mfm_default", "Config_mfm_default.sh"),
        ("mfm_closed", "Config_mfm_closed.sh"),
        ("mfv_closed", "Config.sh"),
    ]:
        for nx in (64, 128):
            pname = f"gresho_{nx}"
            build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, params_name=pname, config_file=cfg)
            sn = _snaps(pname, cfg)
            assert_final_time(sn[-1], TEST_NAME, time_max=1.0)
            m_end = _measure_gresho(sn[-1], nx, ek0[nx])
            m_t02 = _measure_gresho(_snap_near_time(sn, 0.2), nx, ek0[nx])
            res[(tag, nx)] = (m_t02, m_end)
            print(f"Gresho {tag:11s} {nx:3d}^2 | t=0.2: nu={m_t02['nu_eff']:.2e} L1v={m_t02['l1_v']:.2e} | "
                  f"t=1.0: nu={m_end['nu_eff']:.2e} L1v={m_end['l1_v']:.2e} "
                  f"nn1_min={m_end['nn1_min']:.3f} pairs_ring={m_end['n_paired_ring']}")

    # 1. Closed MFV + steering: converges cleanly, low viscosity, zero pairing
    mfv64 = res[("mfv_closed", 64)][1]
    mfv128 = res[("mfv_closed", 128)][1]
    def128 = res[("mfm_default", 128)][1]
    slope_mfv = -float(np.log2(mfv128["l1_v"] / mfv64["l1_v"]))
    assert slope_mfv > 1.1, f"Closed MFV Gresho slope {slope_mfv:.2f} too shallow"
    assert mfv128["l1_v"] < 9.0e-3, f"Closed MFV 128^2 L1(v)={mfv128['l1_v']:.3e} exceeds 9e-3"
    assert mfv128["nn1_min"] > 0.70, f"Unexpected pairing in closed MFV: min d/dx={mfv128['nn1_min']:.3f}"
    assert mfv128["n_paired_ring"] == 0, f"Expected 0 pairs in closed MFV, got {mfv128['n_paired_ring']}"
    assert mfv128["nu_eff"] < 4.5e-5, f"Closed MFV 128^2 nu_eff={mfv128['nu_eff']:.2e} exceeds 4.5e-5"
    assert def128["nu_eff"] > 5.0 * mfv128["nu_eff"], (
        f"Expected >5x viscosity reduction: default={def128['nu_eff']:.2e}, closed_mfv={mfv128['nu_eff']:.2e}"
    )

    # 2. Default MFM: ordered by unclosed-face repulsion, high dissipation
    assert def128["nn1_min"] > 0.45, f"Default MFM unexpectedly paired: min d/dx={def128['nn1_min']:.3f}"
    assert def128["n_paired_ring"] == 0, f"Default MFM unexpectedly paired: {def128['n_paired_ring']}"

    # 3. Closed MFM: removes dissipation at low strain (t=0.2), pairs in shear ring by t=1.0
    mfm128_t02, mfm128_end = res[("mfm_closed", 128)]
    def128_t02 = res[("mfm_default", 128)][0]
    assert mfm128_t02["nu_eff"] < 0.35 * def128_t02["nu_eff"], (
        f"Closed MFM should reduce dissipation at t=0.2 (gamma=2): "
        f"closed={mfm128_t02['nu_eff']:.2e}, default={def128_t02['nu_eff']:.2e}"
    )
    assert mfm128_end["nn1_ring_min"] < 0.25 and mfm128_end["n_paired_ring"] > 0, (
        f"Expected shear-driven pairing in closed MFM at t=1.0: "
        f"nn1_ring_min={mfm128_end['nn1_ring_min']:.3f}, pairs={mfm128_end['n_paired_ring']}"
    )
