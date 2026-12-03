"""ICs for wakeup_colliding_flow: uniform gas moving at +V0 for x < 1/2 and -V0 for x > 1/2 in a periodic unit box."""
import h5py
import numpy as np

GAMMA, V0, RHO0, MACH, N = 5.0 / 3.0, 1.0, 1.0, 10.0, 2048


def make_wakeup_colliding_flow_ics(filename, n=N):
    cs = V0 / MACH
    x = (np.arange(n) + 0.5) / n
    pos = np.zeros((n, 3))
    pos[:, 0] = x
    vel = np.zeros((n, 3))
    vel[:, 0] = np.where(x < 0.5, V0, -V0)
    npart = np.array([n, 0, 0, 0, 0, 0])
    with h5py.File(filename, "w") as F:
        h = F.create_group("Header")
        h.attrs["NumPart_ThisFile"] = npart.astype(np.int32)
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        for key, val in dict(Time=0.0, Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                             Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1,
                             Flag_IC_Info=0).items():
            h.attrs[key] = val
        g = F.create_group("PartType0")
        g["Coordinates"] = pos
        g["Velocities"] = vel
        g["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint32)
        g["Masses"] = np.full(n, RHO0 / n)
        g["Density"] = np.full(n, RHO0)
        g["InternalEnergy"] = np.full(n, cs * cs / (GAMMA * (GAMMA - 1.0)))
        g["SmoothingLength"] = np.full(n, 4.0 / n)
