"""Initial conditions of test/energy_step_trace: a periodic box of gas at rest with a hot spot."""
import h5py
import numpy as np


def make_energy_step_trace_ics(path, n=16):
    """n^3 cells on a lattice in a periodic unit box (1 kpc), v = 0, n_H ~ 0.01 cm^-3 (total 3.25e5 Msun),
    u = u0 (1 + 0.5 exp(-r^2 / 2 sigma^2)) about the centre, sigma 0.1 kpc, u0 = 4126 (km/s)^2 (about 2e5 K)."""
    g = (np.arange(n) + 0.5) / n
    x = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    N = len(x)
    u = 4126.0 * (1 + 0.5 * np.exp(-((x - 0.5) ** 2).sum(1) / (2 * 0.1 ** 2)))
    with h5py.File(path, "w") as f:
        num = np.array([N, 0, 0, 0, 0, 0])
        h = f.create_group("Header")
        for k, v in dict(NumPart_ThisFile=num, NumPart_Total=num, NumPart_Total_HighWord=0 * num, MassTable=np.zeros(6), Time=0.0, Redshift=0.0,
                         BoxSize=1.0, NumFilesPerSnapshot=1, Flag_DoublePrecision=1).items():
            h.attrs[k] = v
        p = f.create_group("PartType0")
        p["Coordinates"] = x
        p["Velocities"] = np.zeros((N, 3))
        p["ParticleIDs"] = np.arange(1, N + 1, dtype=np.uint32)
        p["Masses"] = np.full(N, 3.25e-5 / N)
        p["InternalEnergy"] = u


if __name__ == "__main__":
    make_energy_step_trace_ics("energy_step_trace_ics.hdf5")
