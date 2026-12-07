#!/usr/bin/env python3
"""ICs for test/hbt_onthefly (kpc, km/s, 1e10 Msun): a Plummer halo of 2000 particles (1e8 Msun, scale 1 kpc) at rest and a
satellite of 300 particles (1e7 Msun, scale 0.2 kpc) 6 kpc away, falling in at 6 km/s. Type 1. IDs 1..2000 halo, 2001..2300
satellite. Type 4: a cluster of 60 stars (IDs 2301..2360) at the halo's centre and one of 40 (2361..2400) at the satellite's, 50 Msun
each, Plummer scale 0.5 pc, for SUBCLUSTER."""
import numpy as np, h5py

G = 43007.1


def plummer(rng, n, a, mtot):
    x = np.zeros((n, 3)); v = np.zeros((n, 3)); i = 0
    while i < n:
        r = a / np.sqrt(rng.uniform(1e-10, 0.999) ** (-2.0 / 3.0) - 1.0)
        if r > 10 * a:
            continue
        while True:
            q, g = rng.uniform(), 0.1 * rng.uniform()
            if g <= q * q * (1 - q * q) ** 3.5:
                break
        vesc = np.sqrt(2 * G * mtot / a) * (1 + (r / a) ** 2) ** -0.25

        def direction():
            z = rng.uniform(-1, 1); p = rng.uniform(0, 2 * np.pi); s = np.sqrt(1 - z * z)
            return np.array([s * np.cos(p), s * np.sin(p), z])
        x[i] = r * direction(); v[i] = q * vesc * direction(); i += 1
    return x - x.mean(0), v - v.mean(0)


def main():
    rng = np.random.default_rng(20261126)
    x1, v1 = plummer(rng, 2000, 1.0, 1e-2); x2, v2 = plummer(rng, 300, 0.2, 1e-3)
    X = np.concatenate([x1, x2 + [6.0, 0.5, 0.0]]) + 50.0; V = np.concatenate([v1, v2 + [-6.0, 0.0, 0.0]])
    M = np.concatenate([np.full(2000, 1e-2 / 2000), np.full(300, 1e-3 / 300)])
    with h5py.File("hbt_onthefly_ics.hdf5", "w") as f:
        h = f.create_group("Header"); n = len(M)
        h.attrs["NumPart_ThisFile"] = [0, n, 0, 0, 0, 0]; h.attrs["NumPart_Total"] = [0, n, 0, 0, 0, 0]
        h.attrs["NumPart_Total_HighWord"] = [0] * 6; h.attrs["MassTable"] = [0.0] * 6
        h.attrs["Time"] = 0.0; h.attrs["Redshift"] = 0.0; h.attrs["BoxSize"] = 100.0; h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 1.0; h.attrs["OmegaLambda"] = 0.0; h.attrs["HubbleParam"] = 1.0; h.attrs["Flag_DoublePrecision"] = 1   # fields are float64
        for k in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback"):
            h.attrs[k] = 0
        g = f.create_group("PartType1")
        g["Coordinates"] = X; g["Velocities"] = V; g["Masses"] = M; g["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint64)
        # two star clusters for SUBCLUSTER: 60 stars at the halo centre, 40 at the satellite's centre; 50 Msun each, Plummer scale 0.5 pc
        xs1, vs1 = plummer(rng, 60, 5e-4, 3e-7); xs2, vs2 = plummer(rng, 40, 5e-4, 2e-7)
        XS = np.concatenate([xs1 + X[:2000].mean(0), xs2 + X[2000:].mean(0)]); VS = np.concatenate([vs1 + V[:2000].mean(0), vs2 + V[2000:].mean(0)])
        ns = len(XS); h.attrs["NumPart_ThisFile"] = [0, n, 0, 0, ns, 0]; h.attrs["NumPart_Total"] = [0, n, 0, 0, ns, 0]
        s = f.create_group("PartType4")
        s["Coordinates"] = XS; s["Velocities"] = VS; s["Masses"] = np.full(ns, 5e-9); s["ParticleIDs"] = np.arange(n + 1, n + ns + 1, dtype=np.uint64)


if __name__ == "__main__":
    main()
