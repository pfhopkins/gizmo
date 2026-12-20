"""Deterministic 3D pseudo-glass and helical Arnold-Beltrami-Childress (ABC) IC generator.

Builds a fast, self-contained periodic 3D pseudo-glass on [0, 1)^3 from a jittered
lattice via 35 damped short-range repulsive sweeps in NumPy/SciPy and initializes
the 3D helical Beltrami eigenmode (curl v = 2 pi v, A = B = C = v_0 / sqrt(3),
v_0 = 0.05, gamma = 1.4, P = 1/gamma - 0.5 ||v||^2) with masses calibrated to
normalized cubic-spline kernel cell-volume estimates.
"""
from __future__ import annotations

import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree

GAMMA = 1.4
V0 = 0.05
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


def abc_beltrami_exact_vel(pos: np.ndarray, v0: float = V0) -> np.ndarray:
    """Exact 3D Beltrami eigenmode velocity (curl v = 2 pi v) on [0, 1)^3."""
    amp = v0 / np.sqrt(3.0)
    twopi = 2.0 * np.pi
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    vel = np.empty_like(pos, dtype=np.float64)
    vel[:, 0] = amp * (np.sin(twopi * z) + np.cos(twopi * y))
    vel[:, 1] = amp * (np.sin(twopi * x) + np.cos(twopi * z))
    vel[:, 2] = amp * (np.sin(twopi * y) + np.cos(twopi * x))
    return vel


def make_abc_beltrami_ics(out_hdf5: str, nx: int = 32, seed: int = 42) -> None:
    pos = make_periodic_cube_glass_3d(nx, seed=seed)
    vol = estimate_cell_volumes_cube_3d(pos, n_ngb=32)
    vel = abc_beltrami_exact_vel(pos, V0)
    rho = np.ones(len(pos), dtype=np.float64)
    P0 = 1.0 / GAMMA
    P = P0 - 0.5 * rho * np.sum(vel * vel, axis=1)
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
    out_arg = sys.argv[2] if len(sys.argv) > 2 else "abc_beltrami_ics.hdf5"
    make_abc_beltrami_ics(out_arg, nx=nx_arg)
