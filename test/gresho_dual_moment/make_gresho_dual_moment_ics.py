"""Deterministic 2D pseudo-glass and Gresho-Chan vortex IC generator.

Builds a fast, self-contained periodic 2D pseudo-glass on [0, 1)^2 from a
jittered lattice via 45 damped short-range repulsive sweeps in NumPy/SciPy and
initializes the exact 2D Gresho-Chan vortex (P_0 = 5, rho = 1, gamma = 1.4,
centered at (0.5, 0.5)) with masses calibrated to normalized 2D cubic-spline
kernel area estimates.
"""
from __future__ import annotations

import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree

GAMMA = 1.4
P0 = 5.0


def make_periodic_glass_2d(nx: int, seed: int = 42, n_iter: int = 45) -> np.ndarray:
    """Deterministic 2D periodic pseudo-glass (jittered lattice + damped repulsive sweeps) on [0, 1)^2 with N = nx^2 cells."""
    dx = 1.0 / nx
    rng = np.random.default_rng(seed)
    g = (np.arange(nx) + 0.5) * dx
    X, Y = np.meshgrid(g, g, indexing="ij")
    pos = np.column_stack([X.ravel(), Y.ravel()])
    pos += rng.uniform(-0.35 * dx, 0.35 * dx, size=pos.shape)
    pos %= 1.0

    r_cut = 1.35 * dx
    for it in range(n_iter):
        tree = cKDTree(pos, boxsize=1.0)
        dists, nbrs = tree.query(pos, k=10, workers=-1)
        d = dists[:, 1:]
        j = nbrs[:, 1:]
        dp = pos[:, None, :] - pos[j]
        dp -= np.round(dp)
        w = np.maximum(0.0, 1.0 - d / r_cut) ** 2
        inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
        disp = np.sum((w * inv_d)[:, :, None] * dp, axis=1)
        step = 0.16 * dx / (1.0 + 0.03 * it)
        mag = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(mag > 0.25 * dx, disp * (0.25 * dx / np.maximum(mag, 1e-12)), disp)
        pos = (pos + step * disp / dx) % 1.0
    return pos


def estimate_cell_volumes_2d(pos: np.ndarray, n_ngb: int = 24) -> np.ndarray:
    """2D cubic-spline kernel area estimate normalized so sum(V) == 1.0."""
    tree = cKDTree(pos, boxsize=1.0)
    dists, _ = tree.query(pos, k=n_ngb + 1, workers=-1)
    h = dists[:, -1]
    q = dists / np.maximum(h[:, None], 1e-12)
    w = np.where(q < 0.5, 1.0 - 6.0 * q**2 + 6.0 * q**3,
                 np.where(q < 1.0, 2.0 * (1.0 - q)**3, 0.0))
    n_est = (40.0 / (7.0 * np.pi * h**2)) * np.sum(w, axis=1)
    vol = 1.0 / n_est
    vol /= float(np.sum(vol))
    return vol


def gresho_vphi(r: np.ndarray) -> np.ndarray:
    return np.where(r < 0.2, 5.0 * r, np.where(r < 0.4, 2.0 - 5.0 * r, 0.0))


def gresho_pressure(r: np.ndarray, p0: float = P0) -> np.ndarray:
    p1 = p0 + 12.5 * r**2
    p2 = p0 + 4.0 + 12.5 * r**2 - 20.0 * r + 4.0 * np.log(np.maximum(r, 1e-12) / 0.2)
    p3 = p0 - 2.0 + 4.0 * np.log(2.0)
    return np.where(r < 0.2, p1, np.where(r < 0.4, p2, p3))


def make_gresho_dual_moment_ics(out_hdf5: str, nx: int = 64, seed: int = 42) -> None:
    pos2 = make_periodic_glass_2d(nx, seed=seed)
    vol = estimate_cell_volumes_2d(pos2, n_ngb=24)

    dx = pos2[:, 0] - 0.5
    dy = pos2[:, 1] - 0.5
    r = np.hypot(dx, dy)
    vphi = gresho_vphi(r)
    inv_r = np.where(r > 1e-12, 1.0 / r, 0.0)

    pos = np.zeros((len(pos2), 3), dtype=np.float64)
    pos[:, :2] = pos2
    vel = np.zeros_like(pos)
    vel[:, 0] = -vphi * dy * inv_r
    vel[:, 1] = vphi * dx * inv_r

    P = gresho_pressure(r, P0)
    u = P / (GAMMA - 1.0)  # rho = 1
    mass = vol.copy()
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
        g0.create_dataset("Coordinates", data=pos)
        g0.create_dataset("Velocities", data=vel)
        g0.create_dataset("ParticleIDs", data=ids)
        g0.create_dataset("Masses", data=mass.astype(np.float64))
        g0.create_dataset("InternalEnergy", data=u.astype(np.float64))


if __name__ == "__main__":
    nx_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    out_arg = sys.argv[2] if len(sys.argv) > 2 else f"gresho_{nx_arg}_ics.hdf5"
    make_gresho_dual_moment_ics(out_arg, nx=nx_arg)
