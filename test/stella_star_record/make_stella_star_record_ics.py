"""Initial conditions of test/stella_star_record: a periodic 1 kpc box with an 8^3 lattice of warm gas cells (n_H ~ 0.1), two
light dark-matter clumps drifting across the box, and single stars in PartType4: 20 ride the clumps (FOF/SUBFIND take them into
groups), 20 field stars cross the box about three times. One more Type-4 particle is not a single star (SingleStarDrawnMass 0).
Units kpc, 1e10 Msun, km/s. Every value the test compares is float32-exact, so it survives any MyFloat precision exactly."""
import h5py
import numpy as np

BOX = 1.0
NG = 8
N_CLUMP = 100
N_RIDE = 10          # stars riding each clump
N_FIELD = 20
V_FIELD = 300.0      # km/s: ~3 box lengths in TimeMax = 0.01
V_CLUMP = 100.0


def f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def stars(seed=7):
    """the single stars: positions, velocities, drawn mass [Msun], birth Z, formation time (all float32-exact)"""
    rng = np.random.default_rng(seed)
    n = 2 * N_RIDE + N_FIELD
    M = f32(rng.uniform(0.1, 100.0, n))
    Z = f32(rng.uniform(1e-4, 0.03, n))
    tform = f32(-rng.uniform(1e-4, 5e-2, n))
    return dict(n=n, M=M, Z=Z, tform=tform)


def make_ics(path, drop=(), alter=None, seed=7):
    """IC file at path; drop: PartType4 datasets left out; alter: {dataset: values} replacing them. Returns the single stars'
    IDs and their dict, and the ID of the Type-4 particle that is not a single star."""
    rng = np.random.default_rng(seed + 1)
    g1 = (np.arange(NG) + 0.5) * BOX / NG
    gpos = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3); ngas = len(gpos)
    centres = np.array([[0.3, 0.3, 0.5], [0.7, 0.6, 0.4]])
    vclump = np.array([[V_CLUMP, 0.3 * V_CLUMP, 0.0], [-0.5 * V_CLUMP, V_CLUMP, 0.2 * V_CLUMP]])
    dpos = np.vstack([c + rng.normal(0, 0.03, (N_CLUMP, 3)) for c in centres]) % BOX
    dvel = np.repeat(vclump, N_CLUMP, axis=0)
    s = stars(seed)
    spos = np.vstack([np.vstack([c + rng.normal(0, 0.02, (N_RIDE, 3)) for c in centres]) % BOX, rng.uniform(0, BOX, (N_FIELD, 3))])
    dirs = rng.normal(size=(N_FIELD, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    svel = np.vstack([np.repeat(vclump, N_RIDE, axis=0), V_FIELD * dirs])
    ndm = len(dpos)
    ids_star = np.arange(ngas + ndm + 1, ngas + ndm + 1 + s["n"], dtype=np.uint32)
    id_other = int(ids_star[-1] + 1)
    s4 = {"Coordinates": np.vstack([spos, [[0.5, 0.5, 0.5]]]), "Velocities": np.vstack([svel, [[0.0, 0.0, 0.0]]]),
          "ParticleIDs": np.append(ids_star, np.uint32(id_other)), "Masses": np.append(f32(s["M"] / 1e10), f32(1e-9)),
          "StellarFormationTime": np.append(s["tform"], f32(-1e-3)), "SingleStarDrawnMass": np.append(s["M"], 0.0),
          "SingleStarBirthMetallicity": np.append(s["Z"], 0.0)}
    for k in drop:
        s4.pop(k)
    for k, v in (alter or {}).items():
        s4[k] = np.asarray(v, dtype=np.float64)
    with h5py.File(path, "w") as F:
        npart = np.array([ngas, ndm, 0, 0, s["n"] + 1, 0])
        h = F.create_group("Header")
        h.attrs.update(NumPart_ThisFile=npart, NumPart_Total=npart, NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32), MassTable=np.zeros(6),
                       Time=0.0, Redshift=0.0, BoxSize=BOX, NumFilesPerSnapshot=1, Omega0=0.0, OmegaLambda=0.0, HubbleParam=1.0,
                       Flag_Sfr=1, Flag_Cooling=0, Flag_StellarAge=1, Flag_Metals=0, Flag_Feedback=0, Flag_DoublePrecision=1)
        p = F.create_group("PartType0")
        p["Coordinates"] = gpos; p["Velocities"] = np.zeros((ngas, 3)); p["ParticleIDs"] = np.arange(1, ngas + 1, dtype=np.uint32)
        p["Masses"] = np.full(ngas, f32(7e-7)); p["InternalEnergy"] = np.full(ngas, 150.0)
        p = F.create_group("PartType1")
        p["Coordinates"] = dpos; p["Velocities"] = dvel; p["ParticleIDs"] = np.arange(ngas + 1, ngas + ndm + 1, dtype=np.uint32)
        p["Masses"] = np.full(ndm, f32(1e-6))
        q = F.create_group("PartType4")
        for k, v in s4.items():
            q[k] = v
    return [int(i) for i in ids_star], s, id_other


if __name__ == "__main__":
    make_ics("stella_star_record_ics.hdf5")
