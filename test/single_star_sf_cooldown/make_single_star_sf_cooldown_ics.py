"""Periodic lattice of 20 Msun gas cells at n_H ~ 1.1e4 cm^-3 (pc, Msun, km/s), at rest or in the converging flow
v_x = -(rate / k) sin(k x), k = 2 pi / L, which compresses the layers near x = 0 first."""
import numpy as np
import h5py

SPACING, CELL_MASS = 0.384, 20.0


def make_single_star_sf_cooldown_ics(fname, n_side, u, flow_rate=0.0, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_side)
    grid = np.stack([g.ravel() for g in np.meshgrid(idx, idx, idx, indexing="ij")], 1)
    pos = (grid + 0.5 + rng.uniform(-0.05, 0.05, grid.shape)) * SPACING  # small jitter: no exact lattice ties
    n, box = len(pos), n_side * SPACING
    k = 2 * np.pi / box
    vel = np.zeros((n, 3))
    vel[:, 0] = -(flow_rate / k) * np.sin(k * pos[:, 0])
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        npart = np.array([n, 0, 0, 0, 0, 0])
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = box
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = h.attrs["OmegaLambda"] = h.attrs["HubbleParam"] = 0.0
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback"):
            h.attrs[flag] = 0
        h.attrs["Flag_DoublePrecision"] = 1
        g = f.create_group("PartType0")
        g["Coordinates"] = pos
        g["Velocities"] = vel
        g["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint32)
        g["Masses"] = np.full(n, CELL_MASS)
        g["InternalEnergy"] = np.full(n, u, dtype=float)  # one value, or one per cell
