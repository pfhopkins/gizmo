"""ICs for test/ketju_regions: four Kepler binaries some 3 pc apart (Type 4, IDs 2k+1 and 2k+2 for binary k), each with its own
masses, shape, orientation and phase, and eight light particles (Type 1) at the corners of a cube around them. The corners fix
the centre of the domain: binary 0 has its centre of mass there, and each of the others on one of the three planes through it,
so that a domain boundary along such a plane passes between the two stars of a pair. Set up in cgs with the code's G and
written in kpc, 1e10 Msun, km/s (h = 1)."""
import h5py
import numpy as np

G = 6.672e-8                                     # cgs, as GRAVITY_G_CGS
MSUN, AU, KPC, KMS = 1.989e33, 1.496e13, 3.085678e21, 1e5
UNIT_MASS = 1.989e43
UNIT_TIME = KPC / KMS
D = 4e5 * AU                                     # distance scale of the binaries (1.9 pc)
# masses [Msun], semi-major axis [AU], eccentricity, mean anomaly at t = 0, Euler angles, centre of mass [D]
BINARIES = [dict(m=(1.2, 0.8), a=50.0, e=0.6, M0=1.0, angles=(0.7, 1.1, 0.4), com=(0, 0, 0)),
            dict(m=(2.0, 0.5), a=120.0, e=0.3, M0=4.0, angles=(2.1, 0.5, 1.3), com=(0, 1, -1)),
            dict(m=(1.0, 1.0), a=20.0, e=0.9, M0=2.5, angles=(0.2, 2.0, 2.9), com=(1, 0, 1)),
            dict(m=(3.0, 1.0), a=80.0, e=0.5, M0=5.5, angles=(1.5, 0.9, 0.1), com=(-1, -1, 0))]
CORNER, CORNER_MASS = 2.0, 1e-3                  # corners of the cube [D], their mass [Msun]


def rotation(angles):
    """orbital plane to box axes"""
    def rz(t): return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    def rx(t): return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return rz(angles[0]) @ rx(angles[1]) @ rz(angles[2])


def relative_orbit(b, t):
    """separation and relative velocity (star 1 minus star 2, cgs) of binary b at time t [s]: the Kepler orbit"""
    a, e, mu = b["a"] * AU, b["e"], G * sum(b["m"]) * MSUN
    n = np.sqrt(mu / a**3); M = b["M0"] + n * t
    E = M + e * np.sin(M)
    for _ in range(100):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    q = np.sqrt(1 - e * e); Edot = n / (1 - e * np.cos(E)); R = rotation(b["angles"])
    return R @ np.array([a * (np.cos(E) - e), a * q * np.sin(E), 0]), R @ np.array([-a * np.sin(E) * Edot, a * q * np.cos(E) * Edot, 0])


def period(b):
    return 2 * np.pi * np.sqrt((b["a"] * AU)**3 / (G * sum(b["m"]) * MSUN))


def write_ics(filename="ketju_regions_ics.hdf5"):
    x, v, m = [], [], []
    for b in BINARIES:
        r, w = relative_orbit(b, 0.0); f = np.array(b["m"]) / sum(b["m"]); com = np.array(b["com"]) * D
        x += [com + f[1] * r, com - f[0] * r]; v += [f[1] * w, -f[0] * w]; m += list(b["m"])
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * CORNER * D
    with h5py.File(filename, "w") as f:
        n = [0, len(corners), 0, 0, len(m), 0]
        f.create_group("Header").attrs.update(dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=[0] * 6, MassTable=[0.0] * 6, Time=0.0,
                                                   Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                                                   Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1))
        g = f.create_group("PartType4")
        g["Coordinates"], g["Velocities"], g["Masses"] = np.array(x) / KPC, np.array(v) / KMS, np.array(m) * MSUN / UNIT_MASS
        g["ParticleIDs"] = np.arange(1, len(m) + 1, dtype=np.uint64)
        g = f.create_group("PartType1")
        g["Coordinates"], g["Velocities"], g["Masses"] = corners / KPC, np.zeros_like(corners), np.full(len(corners), CORNER_MASS * MSUN / UNIT_MASS)
        g["ParticleIDs"] = np.arange(101, 101 + len(corners), dtype=np.uint64)


if __name__ == "__main__":
    write_ics()
    for b in BINARIES: print(period(b) / UNIT_TIME)
