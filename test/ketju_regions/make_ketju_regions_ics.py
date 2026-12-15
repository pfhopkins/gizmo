"""ICs for test/ketju_regions: stars in groups that KETJU has to find, on a lattice of sites 52 region radii apart. The sites in the planes
x = 0, y = 0 and z = 0 lie across the edges of the box. Units: kpc, 1e10 Msun, km/s."""
import h5py
import numpy as np

G = 6.672e-8 * 1.989e43 / 3.085678e21 / 1e10     # with GRAVITY_G_CGS
R, BOX, MSUN = 5e-6, 1.3e-3, 1e-10               # region radius and box (physical), solar mass
SITES = 5                                        # per dimension, BOX / SITES = 52 R
H0 = 0.1


def direction(rng, n=None):
    d = rng.normal(size=(n or 1, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    return d if n else d[0]


def pair(rng, mass, distance, speed, angle):
    """two stars, their separation in R, relative speed in units of the parabolic one, angle between the two vectors"""
    m = np.array(mass) * MSUN; r = direction(rng); t = np.cross(r, direction(rng)); t /= np.linalg.norm(t)
    v = speed * np.sqrt(2 * G * m.sum() / (distance * R)) * (np.cos(angle) * r + np.sin(angle) * t)
    f = m / m.sum()
    return m, np.array([f[1] * distance * R * r, -f[0] * distance * R * r]), np.array([f[1] * v, -f[0] * v])


def chain(rng, n=30):
    """neighbours 0.9 R apart, the ends 26 R"""
    x = np.zeros((n, 3)); x[:, 0] = (np.arange(n) - 0.5 * (n - 1)) * 0.9 * R
    return np.full(n, 0.5 * MSUN), x, 10 * direction(rng, n)


def swarm(rng, sigma, n=25, central=None):
    """stars in a cube of 18 R, a fifth of them below KetjuMinStarMass"""
    m = 10**rng.uniform(-0.5, 0.5, n) * MSUN; m[:n // 5] = 0.05 * MSUN
    x = rng.uniform(-9, 9, (n, 3)) * R; v = sigma * rng.normal(size=(n, 3))
    if central:
        m[-1] = central * MSUN; x[-1] = 0
    return m, x, v


def stars():
    """masses, physical positions and peculiar velocities"""
    rng = np.random.default_rng(20261215)
    groups = [chain(rng), swarm(rng, 8.0, central=1000.0)]
    for _ in range(5):
        groups += [pair(rng, (1.0, 0.7), 1.5, 0.75, 1.55),           # bound, a = 1.7 R, pericentre 1.5 R
                   pair(rng, (1.0, 0.7), 1.6, 0.55, 1.4),            # bound, a = 1.15 R, pericentre inside R
                   pair(rng, (1.0, 0.7), 1.5, 0.4, 1.2),             # bound, a = 0.89 R
                   pair(rng, (1.0, 0.7), 10.0, 1.05, 3.05),          # passes at 0.1 R, joined
                   pair(rng, (1.0, 0.7), 10.0, 1.05, 1.9),           # passes far outside R
                   pair(rng, (1.0, 0.7), 10.0, 0.3, 3.1),            # passes inside R, too slow yet
                   pair(rng, (1.0, 0.7), 17.0, 1.2, 3.1),            # passes inside R, beyond the reach
                   pair(rng, (1.0, 0.04), 0.5, 1.0, 1.0)]            # close, but one is too light
    groups += [pair(rng, (1.0, 1.0), 1.5, 0.0, 0.0), pair(rng, (0.1, 0.1), 9.0, 0.0, 0.0)]  # at rest; the second is joined by the Hubble flow only
    while len(groups) < 70:
        groups.append(swarm(rng, rng.uniform(0.3, 4.0)))
    site = np.array(np.unravel_index(np.arange(SITES**3), (SITES,) * 3)).T * BOX / SITES
    order = np.append(0, 1 + rng.permutation(len(site) - 1))         # the chain goes to the corner of the box
    m, x, v = [np.concatenate(q) for q in zip(*[(g[0], g[1] + site[s], g[2]) for g, s in zip(groups, order)])]
    return rng.permutation(len(m)) + 1, m, x, v


def write_ics(filename="ketju_regions_ics.hdf5", a=None, periodic=True, shuffle=None):
    """a: scale factor of a comoving run, None without expansion. Returns IDs, masses, positions (file) and velocities (as the code holds them)"""
    ids, m, x, v = stars()
    if periodic:
        x = x % BOX
    if shuffle is not None:
        o = np.random.default_rng(shuffle).permutation(len(ids)); ids, m, x, v = ids[o], m[o], x[o], v[o]
    s = a or 1.0
    with h5py.File(filename, "w") as f:
        n = [0, 0, 0, 0, len(m), 0]
        f.create_group("Header").attrs.update(dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=[0] * 6, MassTable=[0.0] * 6, Time=a or 0.0,
                                                   Redshift=1 / s - 1, BoxSize=BOX / s, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                                                   Flag_Sfr=0, Flag_Cooling=0, Flag_StellarAge=0, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1))
        g = f.create_group("PartType4")
        g["Coordinates"], g["Velocities"], g["Masses"], g["ParticleIDs"] = x / s, v / np.sqrt(s), m, ids.astype(np.uint64)
    return ids, m, x / s, v * s


def omega_matter(a):
    """the density parameter that the stars of the box amount to at scale factor a"""
    return stars()[1].sum() * a**3 / BOX**3 / (3 * H0**2 / (8 * np.pi * G))


if __name__ == "__main__":
    write_ics()
