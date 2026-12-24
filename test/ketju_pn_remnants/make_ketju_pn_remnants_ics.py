"""ICs for test/ketju_pn_remnants: two single stars (Type 4, IDs 1 and 2) with records of the stellar tables, formed long
before the start of the run, on a Kepler orbit of given semi-major axis and eccentricity, at apocentre, and a light third star
(ID 3) far away. Each star is given by its drawn mass and its present mass (for a dead star the remnant mass of the tables).
Units: km, Msun, km/s (h = 1), so the unit of time is the second."""
import h5py
import numpy as np

G_CGS, C_CGS, MSUN = 6.672e-8, 2.9979e10, 1.989e33   # GRAVITY_G_CGS, C_LIGHT_CGS and SOLAR_MASS_CGS of the code
UNITS = dict(UnitLength_in_cm=1e5, UnitMass_in_g=MSUN, UnitVelocity_in_cm_per_s=1e5, HubbleParam=1.0)
G = G_CGS * MSUN / 1e5 / 1e10                        # km (km/s)^2 / Msun
C = C_CGS / 1e5                                      # km/s
Z_BIRTH = 0.002
T_FORM = -3.155e7 * 2e9                              # formed 2 Gyr before the start: past the death of every star above 1.5 Msun


def gravitational_radius(mass):
    """G M / c^2 [km] of a mass [Msun]"""
    return G * mass / C**2


def write_ics(filename, masses, drawn, a, e):
    m = np.array(masses, dtype=float); M = m.sum()
    r, w = a * (1 + e), np.sqrt(G * M * (1 - e) / (a * (1 + e)))
    x = np.array([[m[1] / M * r, 0, 0], [-m[0] / M * r, 0, 0], [1e4 * a, 0, 0]])
    v = np.array([[0, m[1] / M * w, 0], [0, -m[0] / M * w, 0], [0, 0, 0]])
    m = np.append(m, 0.1); drawn = np.append(np.array(drawn, dtype=float), 0.1)
    with h5py.File(filename, "w") as f:
        n = [0, 0, 0, 0, 3, 0]
        f.create_group("Header").attrs.update(dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=[0] * 6, MassTable=[0.0] * 6, Time=0.0,
                                                   Redshift=0.0, BoxSize=1.0, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                                                   Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1))
        g = f.create_group("PartType4")
        g["Coordinates"], g["Velocities"], g["Masses"] = x, v, m
        g["ParticleIDs"] = np.arange(1, 4, dtype=np.uint64)
        g["StellarFormationTime"] = np.full(3, T_FORM)
        g["SingleStarDrawnMass"] = drawn
        g["SingleStarBirthMetallicity"] = np.full(3, Z_BIRTH)
