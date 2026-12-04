"""Initial conditions for sink_formation_tidal: a cold uniform gas sphere next to a point mass.

The sphere is above the sink-formation density threshold, at rest, bound and Jeans-unstable at the
cell scale, so within a few steps every cell reaches the tidal (Hill) formation criterion. The point
mass (PartType3) sits at D = 2 R from the sphere's centre, so rho d^3 / M_p runs from x_min at the
near edge to 27 x_min at the far edge: the tide forbids sinks on the near side and is negligible on
the far side. Lengths in pc, masses in Msun. The gas is at rest and its temperature is set by
InitGasTemp, so the same file serves any velocity unit.
"""
import argparse

import h5py
import numpy as np

PC_CM, MSUN_G, MP_G, XH = 3.085678e18, 1.989e33, 1.6726e-24, 0.76


def make_sink_formation_tidal_ics(out, n_cells=20000, cell_mass=0.01, n_h=1e10, x_min=0.1, box=0.1, seed=7):
    rho = n_h * MP_G / XH / MSUN_G * PC_CM**3          # Msun / pc^3
    m_sphere = n_cells * cell_mass
    radius = (3 * m_sphere / (4 * np.pi * rho)) ** (1 / 3)
    m_point = rho * radius**3 / x_min
    dist = 2 * radius
    rng = np.random.default_rng(seed)
    d = radius * (4 * np.pi / (3 * n_cells)) ** (1 / 3)
    n = int(np.ceil(2 * radius / d)) + 2
    x1 = (np.arange(n) - (n - 1) / 2) * d
    pos = np.stack(np.meshgrid(x1, x1, x1, indexing="ij"), -1).reshape(-1, 3)
    pos += rng.uniform(-0.3, 0.3, pos.shape) * d         # jittered lattice
    pos = pos[np.linalg.norm(pos, axis=1) < radius]
    n_gas = len(pos)
    centre = np.array([box / 2 - dist / 2, box / 2, box / 2])
    with h5py.File(out, "w") as f:
        npart = np.array([n_gas, 0, 0, 1, 0, 0], dtype=np.int32)
        h = f.create_group("Header").attrs
        h["NumPart_ThisFile"] = npart
        h["NumPart_Total"] = npart.astype(np.uint32)
        h["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h["MassTable"] = np.zeros(6)
        h["Time"] = 0.0
        h["Redshift"] = 0.0
        h["BoxSize"] = box
        h["NumFilesPerSnapshot"] = 1
        h["Omega0"] = 0.0
        h["OmegaLambda"] = 0.0
        h["HubbleParam"] = 1.0
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback", "Flag_DoublePrecision"):
            h[flag] = 0
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos + centre)
        g.create_dataset("Velocities", data=np.zeros((n_gas, 3)))
        g.create_dataset("Masses", data=np.full(n_gas, m_sphere / n_gas))
        g.create_dataset("ParticleIDs", data=np.arange(1, n_gas + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=np.full(n_gas, 0.06))   # replaced by InitGasTemp
        g = f.create_group("PartType3")
        g.create_dataset("Coordinates", data=np.array([centre + [dist, 0, 0]]))
        g.create_dataset("Velocities", data=np.zeros((1, 3)))
        g.create_dataset("Masses", data=np.array([m_point]))
        g.create_dataset("ParticleIDs", data=np.array([n_gas + 1], dtype=np.uint32))
    return n_gas, radius, m_point


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="sink_formation_tidal_ics.hdf5")
    a = ap.parse_args()
    n_gas, radius, m_point = make_sink_formation_tidal_ics(a.out)
    print(f"wrote {a.out}: {n_gas} gas cells in R = {radius:.4g} pc, point mass {m_point:.4g} Msun at {2 * radius:.4g} pc")
