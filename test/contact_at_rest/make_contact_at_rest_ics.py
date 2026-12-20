"""Deterministic 2D equal-mass 8:1 density contact-at-rest IC generator.

Builds a self-contained periodic two-density 2D pseudo-glass on [0, 2) x [0, 0.25)
(BoxSize = 0.25 with BOX_LONG_X = 8, V_box = 0.5) with strictly equal particle
masses m_L == m_R, an 8:1 jump in particle number density between rho_L = 1.0 on
x in [0, 1) and rho_R = 0.125 on x in [1, 2), uniform pressure P_0 = 1.0, and
zero velocity v = 0. Writes PartType0/Density alongside Masses and InternalEnergy
so builds with HYDRO_EXPLICIT_SWEPT_VOLUME + INPUT_READ_IC_DENSITY initialize
exact initial cell volumes V_i(0) = m_i / rho_i(0) summing to V_box.
"""
from __future__ import annotations

import sys
import h5py
import numpy as np
from scipy.spatial import cKDTree

GAMMA = 1.4
P0 = 1.0
RHO_L = 1.0
RHO_R = 0.125
BOX_Y = 0.25
BOX = np.array([2.0, BOX_Y], dtype=np.float64)


def _relax_strip_2d(pos: np.ndarray, x_lo: float, x_hi: float, dx_loc: float, n_iter: int = 40) -> np.ndarray:
    """Damped short-range 2D repulsion inside strip [x_lo, x_hi) x [0, BOX_Y), periodic in y."""
    margin = 0.42 * dx_loc
    r_cut = 1.35 * dx_loc
    pos = pos.copy()
    pos[:, 0] = np.clip(pos[:, 0], x_lo + margin, x_hi - margin)
    pos[:, 1] %= BOX_Y
    for it in range(n_iter):
        # Tile 3 periodic images in y so KDTree captures y-wrap neighbors without wrapping x
        pts_tile = np.vstack([
            pos - np.array([0.0, BOX_Y]),
            pos,
            pos + np.array([0.0, BOX_Y]),
        ])
        tree = cKDTree(pts_tile)
        n = len(pos)
        dists, nbrs = tree.query(pts_tile[n:2 * n], k=10)
        d = dists[:, 1:]
        j = nbrs[:, 1:]
        dp = pts_tile[n:2 * n, None, :] - pts_tile[j]
        w = np.maximum(0.0, 1.0 - d / r_cut) ** 2
        inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
        disp = np.sum((w * inv_d)[:, :, None] * dp, axis=1)
        step = 0.14 * dx_loc / (1.0 + 0.03 * it)
        mag = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = np.where(mag > 0.22 * dx_loc, disp * (0.22 * dx_loc / np.maximum(mag, 1e-12)), disp)
        pos[:, 0] = np.clip(pos[:, 0] + step * disp[:, 0] / dx_loc, x_lo + margin, x_hi - margin)
        pos[:, 1] = (pos[:, 1] + step * disp[:, 1] / dx_loc) % BOX_Y
    return pos


def make_contact_at_rest_ics(out_hdf5: str, ny_coarse: int = 12, seed: int = 42) -> None:
    """Create equal-mass 8:1 two-density contact-at-rest ICs on [0, 2) x [0, 0.25)."""
    rng = np.random.default_rng(seed)

    # Rarefied half [1, 2) x [0, 0.25): square grid 4*ny_coarse x ny_coarse (N_R = 4 * ny_coarse^2)
    nx_r = 4 * ny_coarse
    dx_r = 1.0 / nx_r
    xr = 1.0 + (np.arange(nx_r) + 0.5) * dx_r
    yr = (np.arange(ny_coarse) + 0.5) * (BOX_Y / ny_coarse)
    XR, YR = np.meshgrid(xr, yr, indexing="ij")
    pos_r = np.column_stack([XR.ravel(), YR.ravel()])
    pos_r += rng.uniform(-0.28 * dx_r, 0.28 * dx_r, size=pos_r.shape)
    pos_r = _relax_strip_2d(pos_r, 1.0, 2.0, dx_r, n_iter=40)

    # Dense half [0, 1) x [0, 0.25): 2-point checkerboard basis on (8*ny_coarse) x (2*ny_coarse)
    # giving N_L = 2 * 16 * ny_coarse^2 = 8 * N_R with isotropic spacing dx_l = dx_r / sqrt(8).
    nx_cell = 8 * ny_coarse
    ny_cell = 2 * ny_coarse
    h_cell = 1.0 / nx_cell
    dx_l = dx_r / np.sqrt(8.0)
    xc = np.arange(nx_cell, dtype=np.float64) * h_cell
    yc = np.arange(ny_cell, dtype=np.float64) * h_cell
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    p_a = np.column_stack([XC.ravel() + 0.25 * h_cell, YC.ravel() + 0.25 * h_cell])
    p_b = np.column_stack([XC.ravel() + 0.75 * h_cell, YC.ravel() + 0.75 * h_cell])
    pos_l = np.vstack([p_a, p_b])
    pos_l += rng.uniform(-0.28 * dx_l, 0.28 * dx_l, size=pos_l.shape)
    pos_l = _relax_strip_2d(pos_l, 0.0, 1.0, dx_l, n_iter=40)

    n_l, n_r = len(pos_l), len(pos_r)
    assert n_l == 8 * n_r
    pos2 = np.vstack([pos_l, pos_r])
    n = len(pos2)

    pos = np.zeros((n, 3), dtype=np.float64)
    pos[:, :2] = pos2
    vel = np.zeros((n, 3), dtype=np.float64)

    # Equal particle mass m_0: V_L = 1.0 * 0.25 = 0.25, M_L = RHO_L * V_L = 0.25
    m0 = (RHO_L * 0.25) / n_l
    mass = np.full(n, m0, dtype=np.float64)
    rho = np.concatenate([
        np.full(n_l, RHO_L, dtype=np.float64),
        np.full(n_r, RHO_R, dtype=np.float64),
    ])
    u = P0 / ((GAMMA - 1.0) * rho)
    ids = np.arange(1, n + 1, dtype=np.uint64)

    with h5py.File(out_hdf5, "w") as h:
        hdr = h.create_group("Header")
        hdr.attrs["NumPart_ThisFile"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.int32)
        hdr.attrs["NumPart_Total"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.uint32)
        hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        hdr.attrs["Time"] = 0.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = float(BOX_Y)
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
        g0.create_dataset("Masses", data=mass)
        g0.create_dataset("InternalEnergy", data=u)
        g0.create_dataset("Density", data=rho)


if __name__ == "__main__":
    ny_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out_arg = sys.argv[2] if len(sys.argv) > 2 else "contact_at_rest_ics.hdf5"
    make_contact_at_rest_ics(out_arg, ny_coarse=ny_arg)
