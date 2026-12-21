#!/usr/bin/env python3
"""Generate double-precision HDF5 initial conditions for a smooth periodic 2D Yee (2000)
isentropic vortex on a regular Cartesian mesh [0, L)^2 for HYDRO_PSEUDOSPECTRAL."""

import argparse
from pathlib import Path
import h5py
import numpy as np


def yee_vortex_exact(x, y, L=20.0, t=0.0, vx0=1.0, vy0=1.0, beta=2.5, gamma=1.4):
    """Exact smooth periodic Yee (2000) isentropic vortex fields (rho, vx, vy, P, u)."""
    dx = ((x - 0.5 * L - vx0 * t + 0.5 * L) % L) - 0.5 * L
    dy = ((y - 0.5 * L - vy0 * t + 0.5 * L) % L) - 0.5 * L
    r2 = dx * dx + dy * dy
    f = np.exp(0.5 * (1.0 - r2))
    gm1 = gamma - 1.0
    T = 1.0 - (gm1 * beta * beta / (8.0 * gamma * np.pi * np.pi)) * (f * f)
    rho = np.power(T, 1.0 / gm1)
    P = np.power(T, gamma / gm1)
    vx = vx0 - (beta / (2.0 * np.pi)) * dy * f
    vy = vy0 + (beta / (2.0 * np.pi)) * dx * f
    u = P / (gm1 * rho)
    return rho, vx, vy, P, u


def make_pseudospectral_vortex_ics(filename, N=64, L=20.0, vx0=1.0, vy0=1.0, beta=2.5, gamma=1.4):
    """Write an N x N cell-centered regular Cartesian HDF5 IC file for GIZMO."""
    dx = L / float(N)
    cell_vol = dx * dx
    xc = (np.arange(N, dtype=np.float64) + 0.5) * dx
    xx, yy = np.meshgrid(xc, xc, indexing="xy")
    x_flat = xx.ravel()
    y_flat = yy.ravel()
    n_gas = x_flat.size

    rho, vx, vy, _, u = yee_vortex_exact(x_flat, y_flat, L=L, t=0.0, vx0=vx0, vy0=vy0, beta=beta, gamma=gamma)
    coords = np.column_stack([x_flat, y_flat, np.zeros(n_gas, dtype=np.float64)])
    vels = np.column_stack([vx, vy, np.zeros(n_gas, dtype=np.float64)])
    masses = rho * cell_vol
    ids = np.arange(1, n_gas + 1, dtype=np.uint32)

    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        hdr = f.create_group("Header")
        npart = np.array([n_gas, 0, 0, 0, 0, 0], dtype=np.uint32)
        hdr.attrs["NumPart_ThisFile"] = npart
        hdr.attrs["NumPart_Total"] = npart
        hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        hdr.attrs["Time"] = 0.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = float(L)
        hdr.attrs["NumFilesPerSnapshot"] = 1
        hdr.attrs["Omega0"] = 0.0
        hdr.attrs["OmegaLambda"] = 0.0
        hdr.attrs["HubbleParam"] = 1.0
        hdr.attrs["Flag_Sfr"] = 0
        hdr.attrs["Flag_Cooling"] = 0
        hdr.attrs["Flag_StellarAge"] = 0
        hdr.attrs["Flag_Metals"] = 0
        hdr.attrs["Flag_Feedback"] = 0
        hdr.attrs["Flag_DoublePrecision"] = 1

        p0 = f.create_group("PartType0")
        p0.create_dataset("Coordinates", data=coords, dtype=np.float64)
        p0.create_dataset("Velocities", data=vels, dtype=np.float64)
        p0.create_dataset("Masses", data=masses, dtype=np.float64)
        p0.create_dataset("InternalEnergy", data=u, dtype=np.float64)
        p0.create_dataset("ParticleIDs", data=ids, dtype=np.uint32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="pseudospectral_vortex_ics.hdf5")
    parser.add_argument("-N", type=int, default=64)
    args = parser.parse_args()
    make_pseudospectral_vortex_ics(args.output, N=args.N)
