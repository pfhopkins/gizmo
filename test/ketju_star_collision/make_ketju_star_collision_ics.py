"""ICs for test/ketju_star_collision: a 1.0 + 0.5 Msun pair (IDs 1 and 2) 30 AU apart, approaching on a hyperbolic orbit
(5 km/s at infinity) whose pericentre is a given multiple of the contact distance R1 + R2 (0: head-on), and a 0.3 Msun star
(ID 3) one parsec away. With a third body, a 0.7 Msun star (ID 4) is added on a circular 600 AU orbit around the pair. The
radii are the code's main-sequence fit, R / Rsun = M^0.8 below 1 Msun and M^0.57 above. Set up in cgs with the code's G and
written in kpc, 1e10 Msun, km/s (h = 1)."""
import h5py
import numpy as np

G = 6.672e-8                                     # cgs, as GRAVITY_G_CGS
MSUN, RSUN, AU, KPC, KMS = 1.989e33, 6.957e10, 1.496e13, 3.085678e21, 1e5   # RSUN as SOLAR_RADIUS_CGS
UNIT_MASS = 1.989e43
UNIT_TIME = KPC / KMS
M1, M2, M_FAR, M_THIRD = 1.0, 0.5, 0.3, 0.7      # Msun
R_START, V_INF, R_THIRD = 30 * AU, 5 * KMS, 600 * AU
MU = G * (M1 + M2) * MSUN


def radius(m):
    """main-sequence radius [cm] of a star of m Msun, as ketju_contact_radius without the stellar tables"""
    return RSUN * (m**0.8 if m < 1 else m**0.57)


R_CONTACT = radius(M1) + radius(M2)


def pair(pericentre):
    """positions and velocities (cgs) of the two stars in their centre-of-mass frame: R_START apart and approaching, on the
    orbit with speed V_INF at infinity and the given pericentre distance [cm]"""
    a = MU / V_INF**2; e = 1 + pericentre / a
    spin = np.sqrt(MU * a * (e * e - 1)); speed = np.sqrt(V_INF**2 + 2 * MU / R_START)
    vt = spin / R_START; vr = -np.sqrt(speed**2 - vt**2)
    r, w, f = np.array([R_START, 0, 0]), np.array([vr, vt, 0]), np.array([M1, M2]) / (M1 + M2)
    return np.array([f[1] * r, -f[0] * r]), np.array([f[1] * w, -f[0] * w])


def write_ics(filename, pericentre, third_body=False):
    x, v = pair(pericentre); m = [M1, M2, M_FAR]
    x = np.vstack([x, [2e5 * AU, 0, 0]]); v = np.vstack([v, [0, 0, 0]])
    if third_body:  # the pair and the third star around their common centre of mass, the orbit of the third out of the pair's plane
        M = M1 + M2 + M_THIRD; r3 = np.array([0, 0, R_THIRD]); v3 = np.array([np.sqrt(G * M * MSUN / R_THIRD), 0, 0])
        x[:2] -= M_THIRD / M * r3; v[:2] -= M_THIRD / M * v3
        x = np.vstack([x, (M1 + M2) / M * r3]); v = np.vstack([v, (M1 + M2) / M * v3]); m.append(M_THIRD)
    with h5py.File(filename, "w") as f:
        n = [0, 0, 0, 0, len(m), 0]
        f.create_group("Header").attrs.update(dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=[0] * 6, MassTable=[0.0] * 6, Time=0.0,
                                                   Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                                                   Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1))
        g = f.create_group("PartType4")
        g["Coordinates"], g["Velocities"], g["Masses"] = x / KPC, v / KMS, np.array(m) * MSUN / UNIT_MASS
        g["ParticleIDs"] = np.arange(1, len(m) + 1, dtype=np.uint64)


if __name__ == "__main__":
    write_ics("ketju_star_collision_ics.hdf5", 0.0)
