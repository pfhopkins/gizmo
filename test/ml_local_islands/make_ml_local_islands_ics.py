"""Deterministic IC generator for test/ml_local_islands.

Builds a 15,200-particle live multi-cluster galaxy:
  - Type 1: 12,000 live Hernquist dark-matter halo particles (M=10.0, a=2.0)
  - Type 2: 16 dense bound star clusters (200 stars each = 3,200 stars,
            M_c=0.04, a_c=0.025) orbiting inside the live halo, including a
            colliding cluster pair (clusters 0 and 1).
"""

import h5py
import numpy as np

BOXSIZE = 100.0
CENTER = np.array([50.0, 50.0, 50.0], dtype=np.float64)
N_CLUSTERS = 16
STARS_PER_CLUSTER = 200


def make_ics(out_path: str, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    n_h, m_h, a_h = 12000, 10.0, 2.0
    u = rng.uniform(1e-4, 0.985, n_h)
    r = np.minimum(a_h * np.sqrt(u) / (1.0 - np.sqrt(u)), 20.0)
    ct = rng.uniform(-1.0, 1.0, n_h)
    st = np.sqrt(np.maximum(0.0, 1.0 - ct**2))
    ph = rng.uniform(0.0, 2.0 * np.pi, n_h)
    p1 = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    sig1 = np.sqrt(m_h / (6.0 * (r + a_h)))
    v1 = rng.normal(0.0, 1.0, (n_h, 3)) * sig1[:, None]
    m1 = np.full(n_h, m_h / n_h, dtype=np.float64)

    p2_list, v2_list, m2_list = [], [], []
    m_c, a_c = 0.04, 0.025
    for k in range(N_CLUSTERS):
        if k == 0:
            cx = np.array([2.0, -0.35, 0.0])
            vc = np.sqrt(m_h * np.linalg.norm(cx) / (np.linalg.norm(cx) + a_h) ** 2)
            cv = np.array([-0.15, vc, 0.0])
        elif k == 1:
            cx = np.array([2.0, +0.35, 0.0])
            vc = np.sqrt(m_h * np.linalg.norm(cx) / (np.linalg.norm(cx) + a_h) ** 2)
            cv = np.array([-0.15, vc - 1.5, 0.0])
        else:
            rad = 1.6 + 0.25 * (k - 2)
            ang = 2.0 * np.pi * (k - 2) / (N_CLUSTERS - 2)
            z = 0.25 * np.sin(2.0 * ang)
            cx = np.array([rad * np.cos(ang), rad * np.sin(ang), z])
            rm = np.linalg.norm(cx)
            vc = np.sqrt(m_h * rm / (rm + a_h) ** 2)
            cv = np.array([-vc * np.sin(ang), vc * np.cos(ang), 0.1 * vc * np.cos(ang)])

        uc = rng.uniform(1e-4, 0.99, STARS_PER_CLUSTER)
        rc = np.minimum(a_c / np.sqrt(uc ** (-2.0 / 3.0) - 1.0), 6.0 * a_c)
        ctc = rng.uniform(-1.0, 1.0, STARS_PER_CLUSTER)
        stc = np.sqrt(np.maximum(0.0, 1.0 - ctc**2))
        phc = rng.uniform(0.0, 2.0 * np.pi, STARS_PER_CLUSTER)
        rx = np.column_stack([rc * stc * np.cos(phc), rc * stc * np.sin(phc), rc * ctc])
        sigc = np.sqrt(m_c / (6.0 * np.sqrt(rc**2 + a_c**2)))
        rv = rng.normal(0.0, 1.0, (STARS_PER_CLUSTER, 3)) * sigc[:, None]
        rx -= rx.mean(axis=0)
        rv -= rv.mean(axis=0)
        p2_list.append(cx + rx)
        v2_list.append(cv + rv)
        m2_list.append(np.full(STARS_PER_CLUSTER, m_c / STARS_PER_CLUSTER, dtype=np.float64))

    p2 = np.vstack(p2_list)
    v2 = np.vstack(v2_list)
    m2 = np.concatenate(m2_list)

    with h5py.File(out_path, "w") as f:
        h = f.create_group("Header")
        npart = np.array([0, len(m1), len(m2), 0, 0, 0], dtype=np.int32)
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = BOXSIZE
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0

        id_off = 1
        for pt, (pos, vel, mass) in [(1, (p1, v1, m1)), (2, (p2, v2, m2))]:
            g = f.create_group(f"PartType{pt}")
            g.create_dataset("Coordinates", data=(CENTER + pos).astype(np.float64))
            g.create_dataset("Velocities", data=vel.astype(np.float64))
            g.create_dataset("Masses", data=mass.astype(np.float64))
            g.create_dataset("ParticleIDs", data=np.arange(id_off, id_off + len(mass), dtype=np.uint64))
            id_off += len(mass)


if __name__ == "__main__":
    make_ics("ml_local_islands_ics.hdf5")
