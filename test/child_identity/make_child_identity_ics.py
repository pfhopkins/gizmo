"""ICs of child_identity: 6^3 lattice of gas cells in a periodic unit box, cell mass 1e-6 (1e4 Msun), every 8th cell 8x heavier
(it splits above MERGE_SPLIT_HARDCODE_MAX_MASS 1.5e-6), small random velocities, u = 1 (km/s)^2.
children: write ParticleChildIDsNumber / ParticleIDGenerationNumber, a list of (child, generation) for the first cells (the rest 0);
read only by a build with KEEP_CHILD_IDS_IN_ICS."""
import h5py
import numpy as np


def make_child_identity_ics(fname, children=None, n=6):
    rng = np.random.default_rng(12345)
    g = (np.arange(n) + 0.5) / n
    pos = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T.copy()
    pos += rng.uniform(-0.05 / n, 0.05 / n, pos.shape)
    N = len(pos)
    mass = np.full(N, 1e-6)
    mass[::8] *= 8
    with h5py.File(fname, "w") as f:
        h = f.create_group("Header")
        npart = np.array([N, 0, 0, 0, 0, 0], dtype=np.int64)
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.int64)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = 1.0
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        h.attrs["Flag_Sfr"] = 1
        h.attrs["Flag_Cooling"] = 0
        h.attrs["Flag_StellarAge"] = 1
        h.attrs["Flag_Metals"] = 0
        h.attrs["Flag_Feedback"] = 0
        h.attrs["Flag_DoublePrecision"] = 1
        p = f.create_group("PartType0")
        p["Coordinates"] = pos
        p["Velocities"] = rng.normal(0, 1.0, pos.shape)
        p["ParticleIDs"] = np.arange(1, N + 1, dtype=np.uint64)
        p["Masses"] = mass
        p["InternalEnergy"] = np.ones(N)
        if children is not None:
            c = np.zeros(N, dtype=np.uint64)
            gen = np.zeros(N, dtype=np.uint64)
            for k, (ck, gk) in enumerate(children):
                c[k], gen[k] = ck, gk
            p["ParticleChildIDsNumber"] = c
            p["ParticleIDGenerationNumber"] = gen
