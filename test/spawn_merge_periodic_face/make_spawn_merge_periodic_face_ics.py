"""ICs for spawn_merge_periodic_face: a static 16^3 lattice of 0.01 Msun cells at 10 K in a periodic 1 pc box, plus one
light (0.001 Msun) cell carrying the spawned-cell ID, just inside the x = 0 face and drifting slowly towards it. Units
pc, Msun, km/s."""
import h5py
import numpy as np

SPAWNED_ID = 1913298393  # All.SpawnedWindCellID (begrun.cc)
N, M_CELL, M_SPAWN, U = 16, 0.01, 0.001, 0.0533  # u in (km/s)^2: 10 K at mu = 2.33, gamma = 5/3
X_SPAWN, V_SPAWN = 0.002, -0.02  # pc from the face (a lattice plane is at 1/32), km/s towards it (0.08 c_s)


def make_ics(path):
    g = (np.arange(N) + 0.5) / N
    x = np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], axis=1)
    x = np.vstack([x, [X_SPAWN, 0.5, 0.5]])
    n = len(x)
    v = np.zeros((n, 3)); v[-1, 0] = V_SPAWN
    m = np.full(n, M_CELL); m[-1] = M_SPAWN
    ids = np.arange(1, n + 1, dtype=np.uint32); ids[-1] = SPAWNED_ID
    with h5py.File(path, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.int32)
        h.attrs["NumPart_Total"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6); h.attrs["Time"] = 0.0; h.attrs["Redshift"] = 0.0; h.attrs["BoxSize"] = 1.0
        h.attrs["NumFilesPerSnapshot"] = 1; h.attrs["Omega0"] = 0.0; h.attrs["OmegaLambda"] = 0.0; h.attrs["HubbleParam"] = 1.0
        h.attrs["Flag_DoublePrecision"] = 0
        p = f.create_group("PartType0")
        p["Coordinates"] = x.astype(np.float32); p["Velocities"] = v.astype(np.float32); p["Masses"] = m.astype(np.float32)
        p["ParticleIDs"] = ids; p["InternalEnergy"] = np.full(n, U, dtype=np.float32)
    return SPAWNED_ID


if __name__ == "__main__":
    make_ics("spawn_merge_periodic_face_ics.hdf5")
