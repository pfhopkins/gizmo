"""ICs for stella_imf_sampling: a periodic lattice of 6^3 gas cells of 200 Msun, 1.8 pc apart (n_H ~ 1e3 cm^-3), at 10 K and at rest,
with a metallicity gradient in x and a modulation in y. Units pc, Msun, km/s."""
import h5py
import numpy as np

N = 6
DX = 1.8          # pc
BOX = N * DX      # must match BoxSize in stella_imf_sampling.params
M_CELL = 200.0    # Msun
U = 0.1           # (km/s)^2: ~10 K


def make_stella_imf_sampling_ics(path):
    g1 = (np.arange(N) + 0.5) * DX
    pos = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    ngas = len(pos)
    Z = 0.01 * (1.0 + 0.5 * pos[:, 0] / BOX) + 0.002 * np.sin(2 * np.pi * pos[:, 1] / BOX)
    with h5py.File(path, "w") as F:
        npart = np.array([ngas, 0, 0, 0, 0, 0])
        h = F.create_group("Header")
        h.attrs.update(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6),
                       Time=0.0, Redshift=0.0, BoxSize=BOX, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=1, Flag_Feedback=0, Flag_DoublePrecision=1)
        p = F.create_group("PartType0")
        p["Coordinates"] = pos
        p["Velocities"] = np.zeros((ngas, 3))
        p["ParticleIDs"] = np.arange(1, ngas + 1, dtype=np.uint32)
        p["Masses"] = np.full(ngas, M_CELL)
        p["InternalEnergy"] = np.full(ngas, U)
        p["Metallicity"] = Z


if __name__ == "__main__":
    make_stella_imf_sampling_ics("stella_imf_sampling_ics.hdf5")
