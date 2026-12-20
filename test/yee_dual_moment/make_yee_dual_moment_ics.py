"""Deterministic 3D pseudo-glass and Yee isentropic vortex IC generator.

Builds a fast, self-contained periodic 3D pseudo-glass on [0, 10)^2 x [0, 2.5)
from a jittered lattice via 35 damped short-range repulsive sweeps in NumPy/SciPy
and initializes the exact 3D Yee isentropic vortex (beta = 5, gamma = 1.4,
centered at (5, 5)) with masses calibrated to normalized cubic-spline kernel
cell-volume estimates (distinct from the GIZMO-relaxed glasses used in full
convergence studies).
"""
from __future__ import annotations

import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree

GAMMA = 1.4
BETA = 5.0
BOX = np.array([10.0, 10.0, 2.5], dtype=np.float64)


def make_periodic_glass_3d(nx: int, box: np.ndarray = BOX, seed: int = 42, n_iter: int = 35) -> np.ndarray:
    """Deterministic 3D periodic pseudo-glass (jittered lattice + damped repulsive sweeps) with N = nx * nx * (nx // 4) cells."""
    nz = max(4, int(round(nx * box[2] / box[0])))
    dx = box[0] / nx
    rng = np.random.default_rng(seed)

    # Start from a jittered lattice and relax with short-range repulsive kicks
    gx = (np.arange(nx) + 0.5) * dx
    gy = (np.arange(nx) + 0.5) * dx
    gz = (np.arange(nz) + 0.5) * (box[2] / nz)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    pos = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    pos += rng.uniform(-0.35 * dx, 0.35 * dx, size=pos.shape)
    pos %= box

    r_cut = 1.45 * dx
    for it in range(n_iter):
        tree = cKDTree(pos, boxsize=box)
        dists, nbrs = tree.query(pos, k=16, workers=-1)
        # Skip self (index 0)
        d = dists[:, 1:]
        j = nbrs[:, 1:]
        dp = pos[:, None, :] - pos[j]
        dp -= box[None, None, :] * np.round(dp / box[None, None, :])
        w = np.maximum(0.0, 1.0 - d / r_cut) ** 2
        inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
        disp = np.sum((w * inv_d)[:, :, None] * dp, axis=1)
        step = 0.14 * dx / (1.0 + 0.03 * it)
        mag = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(mag > 0.25 * dx, disp * (0.25 * dx / np.maximum(mag, 1e-12)), disp)
        pos = (pos + step * disp / dx) % box
    return pos


def estimate_cell_volumes_3d(pos: np.ndarray, box: np.ndarray = BOX, n_ngb: int = 32) -> np.ndarray:
    """Cubic-spline kernel volume estimate normalized so sum(V) == prod(box)."""
    tree = cKDTree(pos, boxsize=box)
    dists, _ = tree.query(pos, k=n_ngb + 1, workers=-1)
    h = dists[:, -1]
    q = dists / np.maximum(h[:, None], 1e-12)
    # 3D cubic spline kernel W(q) = (8 / (pi h^3)) * w(q)
    w = np.where(q < 0.5, 1.0 - 6.0 * q**2 + 6.0 * q**3,
                 np.where(q < 1.0, 2.0 * (1.0 - q)**3, 0.0))
    n_est = (8.0 / (np.pi * h**3)) * np.sum(w, axis=1)
    vol = 1.0 / n_est
    vol *= float(np.prod(box)) / float(np.sum(vol))
    return vol


def yee_exact_rho(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = x - 5.0
    dx -= 10.0 * np.round(dx / 10.0)
    dy = y - 5.0
    dy -= 10.0 * np.round(dy / 10.0)
    r2 = dx * dx + dy * dy
    dT = -((GAMMA - 1.0) * BETA * BETA / (8.0 * GAMMA * np.pi * np.pi)) * np.exp(1.0 - r2)
    return (1.0 + dT) ** (1.0 / (GAMMA - 1.0))


def make_yee_dual_moment_ics(out_hdf5: str, nx: int = 32, seed: int = 42) -> None:
    pos = make_periodic_glass_3d(nx, BOX, seed=seed)
    vol = estimate_cell_volumes_3d(pos, BOX, n_ngb=32)

    dx = pos[:, 0] - 5.0
    dy = pos[:, 1] - 5.0
    r2 = dx * dx + dy * dy
    fac = (BETA / (2.0 * np.pi)) * np.exp(0.5 * (1.0 - r2))
    vel = np.zeros_like(pos)
    vel[:, 0] = -dy * fac
    vel[:, 1] = dx * fac

    rho = yee_exact_rho(pos[:, 0], pos[:, 1])
    P = rho ** GAMMA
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
        hdr.attrs["BoxSize"] = float(BOX[0])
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
    out_arg = sys.argv[2] if len(sys.argv) > 2 else f"yee_{nx_arg}_ics.hdf5"
    make_yee_dual_moment_ics(out_arg, nx=nx_arg)
