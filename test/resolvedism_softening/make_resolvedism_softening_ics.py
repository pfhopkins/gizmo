"""ICs for resolvedism_softening: an Evrard sphere (M = R = G = 1, rho = 1/(2 pi r), u = 0.05) and a few single stars at rest."""
import numpy as np
import h5py

N_SIDE = 30           # lattice points across the sphere diameter (~14k gas elements)
U0 = 0.05             # specific internal energy, Evrard (1988)
N_STARS = 8
STAR_MASS = 1e-3
STAR_DRAWN_MASSES = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 40.0])
STAR_BIRTH_Z = 0.014


def gas_positions(n_side=N_SIDE):
    """Cubic lattice inside the unit sphere, stretched r -> r^(3/2) so that M(<r) = r^2 (rho = 1/(2 pi r))."""
    x = (np.arange(n_side) + 0.5) / n_side * 2.0 - 1.0
    pos = np.array(np.meshgrid(x, x, x, indexing="ij")).reshape(3, -1).T
    r0 = np.sqrt((pos**2).sum(axis=1))
    pos = pos[r0 < 1.0]
    r0 = r0[r0 < 1.0]
    return pos * np.sqrt(r0)[:, None]


def star_positions(seed=7):
    """Stars at rest at radii 0.3..0.7, random directions."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.3, 0.7, N_STARS)
    mu = rng.uniform(-1.0, 1.0, N_STARS)
    phi = rng.uniform(0.0, 2.0 * np.pi, N_STARS)
    s = np.sqrt(1.0 - mu**2)
    return np.c_[r * s * np.cos(phi), r * s * np.sin(phi), r * mu]


def make_resolvedism_softening_ics(outfile):
    pos = gas_positions()
    n_gas = len(pos)
    spos = star_positions()
    npart = [n_gas, 0, 0, 0, N_STARS, 0]
    with h5py.File(outfile, "w") as F:
        h = F.create_group("Header").attrs
        h["NumPart_ThisFile"] = npart
        h["NumPart_Total"] = npart
        h["NumPart_Total_HighWord"] = [0] * 6
        h["MassTable"] = [0.0] * 6
        h["BoxSize"] = 10.0
        h["Time"] = 0.0
        h["Redshift"] = 0.0
        h["NumFilesPerSnapshot"] = 1
        g = F.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=np.zeros_like(pos))
        g.create_dataset("Masses", data=np.full(n_gas, 1.0 / n_gas))
        g.create_dataset("InternalEnergy", data=np.full(n_gas, U0))
        g.create_dataset("ParticleIDs", data=np.arange(1, n_gas + 1, dtype=np.uint32))
        s = F.create_group("PartType4")
        s.create_dataset("Coordinates", data=spos)
        s.create_dataset("Velocities", data=np.zeros_like(spos))
        s.create_dataset("Masses", data=np.full(N_STARS, STAR_MASS))
        s.create_dataset("ParticleIDs", data=np.arange(n_gas + 1, n_gas + N_STARS + 1, dtype=np.uint32))
        s.create_dataset("StellarFormationTime", data=np.zeros(N_STARS))
        s.create_dataset("SingleStarDrawnMass", data=STAR_DRAWN_MASSES)
        s.create_dataset("SingleStarBirthMetallicity", data=np.full(N_STARS, STAR_BIRTH_Z))


if __name__ == "__main__":
    make_resolvedism_softening_ics("resolvedism_softening_ics.hdf5")
