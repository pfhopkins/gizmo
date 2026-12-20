"""Deterministic 3D pseudo-glass and compactly supported C^6 isentropic vortex IC generator.

Builds a fast, self-contained periodic 3D pseudo-glass on [0, 1)^3 from a jittered
lattice via 35 damped short-range repulsive sweeps in NumPy/SciPy and initializes
the exact compactly supported C^6-pressure isentropic vortex (R_0 = 0.42,
V_max = 0.80, gamma = 1.4, centered at (0.5, 0.5)) with masses calibrated to
normalized cubic-spline kernel cell-volume estimates. Because the vortex has
identically constant background state for r >= R_0 < 0.5, periodic boundary-image
truncation error is identically zero.
"""
from __future__ import annotations

import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree

GAMMA = 1.4
R0 = 0.42
VMAX = 0.80
BOX = np.array([1.0, 1.0, 1.0], dtype=np.float64)


def make_periodic_cube_glass_3d(nx: int, seed: int = 42, n_iter: int = 35) -> np.ndarray:
    """Deterministic 3D periodic pseudo-glass (jittered lattice + damped repulsive sweeps) on [0, 1)^3."""
    dx = 1.0 / nx
    rng = np.random.default_rng(seed)
    g = (np.arange(nx) + 0.5) * dx
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pos = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    pos += rng.uniform(-0.35 * dx, 0.35 * dx, size=pos.shape)
    pos %= 1.0

    r_cut = 1.45 * dx
    for it in range(n_iter):
        tree = cKDTree(pos, boxsize=BOX)
        dists, nbrs = tree.query(pos, k=16, workers=-1)
        d = dists[:, 1:]
        j = nbrs[:, 1:]
        dp = pos[:, None, :] - pos[j]
        dp -= np.round(dp)
        w = np.maximum(0.0, 1.0 - d / r_cut) ** 2
        inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
        disp = np.sum((w * inv_d)[:, :, None] * dp, axis=1)
        step = 0.14 * dx / (1.0 + 0.03 * it)
        mag = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(mag > 0.25 * dx, disp * (0.25 * dx / np.maximum(mag, 1e-12)), disp)
        pos = (pos + step * disp / dx) % 1.0
    return pos


def estimate_cell_volumes_cube_3d(pos: np.ndarray, n_ngb: int = 32) -> np.ndarray:
    """3D cubic-spline kernel volume estimate normalized so sum(V) == 1.0."""
    tree = cKDTree(pos, boxsize=BOX)
    dists, _ = tree.query(pos, k=n_ngb + 1, workers=-1)
    h = dists[:, -1]
    q = dists / np.maximum(h[:, None], 1e-12)
    w = np.where(q < 0.5, 1.0 - 6.0 * q**2 + 6.0 * q**3,
                 np.where(q < 1.0, 2.0 * (1.0 - q)**3, 0.0))
    n_est = (8.0 / (np.pi * h**3)) * np.sum(w, axis=1)
    vol = 1.0 / n_est
    vol /= float(np.sum(vol))
    return vol


def compact_vortex_exact_state(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact steady C^6 compact isentropic vortex (rho, P, vel) on [0, 1)^3."""
    dx = pos[:, 0] - 0.5
    dx -= np.round(dx)
    dy = pos[:, 1] - 0.5
    dy -= np.round(dy)
    r = np.hypot(dx, dy)
    xi = r / R0
    inside = xi < 1.0
    one_m_xi2 = np.where(inside, 1.0 - xi * xi, 0.0)

    vphi = np.where(inside, VMAX * xi * (one_m_xi2 ** 3), 0.0)
    inv_r = np.where(r > 1e-12, 1.0 / r, 0.0)
    vel = np.zeros_like(pos)
    vel[:, 0] = -vphi * dy * inv_r
    vel[:, 1] = vphi * dx * inv_r

    T = 1.0 - ((GAMMA - 1.0) * VMAX * VMAX / 14.0) * (one_m_xi2 ** 7)
    rho = T ** (1.0 / (GAMMA - 1.0))
    P = (rho ** GAMMA) / GAMMA
    return rho, P, vel


def make_compact_vortex_ics(out_hdf5: str, nx: int = 32, seed: int = 42) -> None:
    pos = make_periodic_cube_glass_3d(nx, seed=seed)
    vol = estimate_cell_volumes_cube_3d(pos, n_ngb=32)
    rho, P, vel = compact_vortex_exact_state(pos)
    u = P / ((GAMMA - 1.0) * rho)
    mass = rho * vol
    ids = np.arange(1, len(pos) + 1, dtype=np.uint64)

    with h5py.File(out_hdf5, "w") as h:
        hdr = h.create_group("Header")
        n = len(pos)
        hdr.attrs["NumPart_ThisFile"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.int32)
        hdr.attrs["NumPart_Total"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.uint32)
        hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        hdr.attrs["Time"] = 0.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = 1.0
        hdr.attrs["NumFilesPerSnapshot"] = 1
        hdr.attrs["Omega0"] = 0.0
        hdr.attrs["OmegaLambda"] = 0.0
        hdr.attrs["HubbleParam"] = 1.0
        hdr.attrs["Flag_Sfr"] = 0
        hdr.attrs["Flag_Cooling"] = 0
        hdr.attrs["Flag_Feedback"] = 0
        hdr.attrs["Flag_DoublePrecision"] = 1

        g0 = h.create_group("PartType0")
        g0.create_dataset("Coordinates", data=pos.astype(np.float64))
        g0.create_dataset("Velocities", data=vel.astype(np.float64))
        g0.create_dataset("ParticleIDs", data=ids)
        g0.create_dataset("Masses", data=mass.astype(np.float64))
        g0.create_dataset("InternalEnergy", data=u.astype(np.float64))


if __name__ == "__main__":
    nx_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    out_arg = sys.argv[2] if len(sys.argv) > 2 else "compact_vortex_ics.hdf5"
    make_compact_vortex_ics(out_arg, nx=nx_arg)
