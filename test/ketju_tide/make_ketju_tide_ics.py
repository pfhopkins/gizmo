"""ICs for test/ketju_tide: a 1 + 1 Msun pair (a = 200 AU, e = 0.5; IDs 1 and 2) and a 20 Msun star (ID 3) on a circular orbit
5000 AU from it, in the frame of their common centre of mass. The pair's orbit is tilted by 0.6 rad against the outer one, so
that the tide of the third star changes its shape and orientation. Set up in cgs with the code's G and written in kpc, 1e10 Msun,
km/s (h = 1)."""
import h5py
import numpy as np

G = 6.672e-8                                     # cgs, as GRAVITY_G_CGS
MSUN, AU, KPC, KMS = 1.989e33, 1.496e13, 3.085678e21, 1e5
UNIT_MASS = 1.989e43
UNIT_TIME = KPC / KMS
MASS = np.array([1.0, 1.0, 20.0]) * MSUN
SEMI_MAJOR_AXIS, ECCENTRICITY, TRUE_ANOMALY, TILT, DISTANCE = 200 * AU, 0.5, 0.7, 0.6, 5000 * AU
PERIOD = 2 * np.pi * np.sqrt(SEMI_MAJOR_AXIS**3 / (G * MASS[:2].sum()))


def state():
    """positions and velocities (cgs) of the three stars"""
    mu = G * MASS[:2].sum(); p = SEMI_MAJOR_AXIS * (1 - ECCENTRICITY**2); f = TRUE_ANOMALY
    r = p / (1 + ECCENTRICITY * np.cos(f)) * np.array([np.cos(f), np.sin(f), 0])
    w = np.sqrt(mu / p) * np.array([-np.sin(f), ECCENTRICITY + np.cos(f), 0])
    c, s = np.cos(TILT), np.sin(TILT); tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    r, w = tilt @ r, tilt @ w
    out, speed, M = np.array([DISTANCE, 0, 0]), np.array([0, np.sqrt(G * MASS.sum() / DISTANCE), 0]), MASS.sum()
    x = np.array([-0.5 * r, 0.5 * r, [0, 0, 0]]) + np.outer([-MASS[2] / M, -MASS[2] / M, MASS[:2].sum() / M], out)
    v = np.array([-0.5 * w, 0.5 * w, [0, 0, 0]]) + np.outer([-MASS[2] / M, -MASS[2] / M, MASS[:2].sum() / M], speed)
    return x, v


def write_ics(filename="ketju_tide_ics.hdf5"):
    x, v = state()
    with h5py.File(filename, "w") as f:
        n = [0, 0, 0, 0, 3, 0]
        f.create_group("Header").attrs.update(dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=[0] * 6, MassTable=[0.0] * 6, Time=0.0,
                                                   Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                                                   Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1))
        g = f.create_group("PartType4")
        g["Coordinates"], g["Velocities"], g["Masses"] = x / KPC, v / KMS, MASS / UNIT_MASS
        g["ParticleIDs"] = np.arange(1, 4, dtype=np.uint64)


if __name__ == "__main__":
    write_ics(); print(PERIOD / UNIT_TIME)
