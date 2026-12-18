"""Initial conditions for test/soundwave_mfv_fixedmesh: a linear sound wave rho = 1 + A sin(2 pi x), v = -c A sin(2 pi x),
adiabatic u, on N uniformly spaced cells in a periodic box of length 1. It travels in -x at c = 2/3 (gamma = 5/3,
u0 = 0.4), so the exact solution at time t is the initial profile evaluated at x + c t."""
import h5py
import numpy as np

AMPLITUDE, GAMMA, U0 = 1e-6, 5.0 / 3.0, 0.4
SOUND_SPEED = np.sqrt(GAMMA * (GAMMA - 1) * U0)


def exact_density(x, t):
    return 1 + AMPLITUDE * np.sin(2 * np.pi * (x + SOUND_SPEED * t))


def make_soundwave_mfv_fixedmesh_ics(filename, n_cells):
    x = (np.arange(n_cells) + 0.5) / n_cells
    s = np.sin(2 * np.pi * x)
    with h5py.File(filename, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = np.array([n_cells, 0, 0, 0, 0, 0], dtype=np.int32)
        h.attrs["NumPart_Total"] = np.array([n_cells, 0, 0, 0, 0, 0], dtype=np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = 1.0
        h.attrs["NumFilesPerSnapshot"] = np.int32(1)
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        h.attrs["Flag_DoublePrecision"] = np.int32(1)
        g = f.create_group("PartType0")
        pos = np.zeros((n_cells, 3))
        pos[:, 0] = x
        vel = np.zeros((n_cells, 3))
        vel[:, 0] = -SOUND_SPEED * AMPLITUDE * s
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("Masses", data=(1 + AMPLITUDE * s) / n_cells)
        g.create_dataset("InternalEnergy", data=U0 * (1 + (GAMMA - 1) * AMPLITUDE * s))
        g.create_dataset("ParticleIDs", data=np.arange(1, n_cells + 1, dtype=np.uint32))
        g.create_dataset("SmoothingLength", data=np.full(n_cells, 2.0 / n_cells))
