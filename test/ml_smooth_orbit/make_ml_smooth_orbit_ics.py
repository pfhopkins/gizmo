"""Deterministic IC generator for test/ml_smooth_orbit.

Builds an 8,001-particle Galilean-boosted periodic-crossing system:
  - Type 1: 5,500 Hernquist dark-matter halo particles (M=1.0, a=1.0)
  - Type 2: 2,500 triaxial bulge stars (M=0.15, a=0.08, axis ratio 1:0.7:0.4)
  - Type 3: 1 plunging 3% perturber (M=0.03) diving through the bulge core at t~1.6

The system is initialized near x=99.8 with bulk velocity v_boost=(6.0, -3.5, 2.5)
so it crosses the periodic x=100 boundary immediately, exercising minimum-image
anchoring, translating CoM frames, smooth-potential orbit integration, and
unlabelled tidal-tensor OOD refusal during the core plunge.
"""

import h5py
import numpy as np

BOXSIZE = 100.0
V_BOOST = np.array([6.0, -3.5, 2.5], dtype=np.float64)
CENTER_INIT = np.array([99.8, 50.0, 50.0], dtype=np.float64)


def make_ics(out_path: str, seed: int = 12345) -> None:
    rng = np.random.default_rng(seed)

    def sample_hernquist(n: int, mass: float, a: float, axes=(1.0, 1.0, 1.0)):
        u = rng.uniform(1e-4, 0.992, n)
        r = a * np.sqrt(u) / (1.0 - np.sqrt(u))
        r = np.minimum(r, 12.0 * a)
        cos_t = rng.uniform(-1.0, 1.0, n)
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        pos = np.column_stack([
            r * sin_t * np.cos(phi) * axes[0],
            r * sin_t * np.sin(phi) * axes[1],
            r * cos_t * axes[2],
        ])
        r_eff = np.linalg.norm(pos, axis=1)
        sig = np.sqrt(mass / (6.0 * (r_eff + a)))
        vel = rng.normal(0.0, 1.0, (n, 3)) * sig[:, None]
        pos -= pos.mean(axis=0)
        vel -= vel.mean(axis=0)
        return pos, vel, np.full(n, mass / n, dtype=np.float64)

    p1, v1, m1 = sample_hernquist(5500, 1.00, 1.00, axes=(1.0, 1.0, 1.0))
    p2, v2, m2 = sample_hernquist(2500, 0.15, 0.08, axes=(1.0, 0.7, 0.4))
    p3 = np.array([[1.40, 0.35, 0.10]], dtype=np.float64)
    v3 = np.array([[-0.55, 0.12, -0.04]], dtype=np.float64)
    m3 = np.array([0.03], dtype=np.float64)

    with h5py.File(out_path, "w") as f:
        h = f.create_group("Header")
        npart = np.array([0, len(m1), len(m2), len(m3), 0, 0], dtype=np.int32)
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
        for pt, (pos, vel, mass) in [(1, (p1, v1, m1)), (2, (p2, v2, m2)), (3, (p3, v3, m3))]:
            g = f.create_group(f"PartType{pt}")
            g.create_dataset("Coordinates", data=((pos + CENTER_INIT) % BOXSIZE).astype(np.float64))
            g.create_dataset("Velocities", data=(vel + V_BOOST).astype(np.float64))
            g.create_dataset("Masses", data=mass.astype(np.float64))
            g.create_dataset("ParticleIDs", data=np.arange(id_off, id_off + len(mass), dtype=np.uint64))
            id_off += len(mass)


if __name__ == "__main__":
    make_ics("ml_smooth_orbit_ics.hdf5")
