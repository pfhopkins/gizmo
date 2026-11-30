#!/usr/bin/env python3
"""ICs for test/subcluster_ketju_pair (kpc, km/s, 1e10 Msun): a Plummer cluster of 100 stars of 0.5 Msun (scale 0.5 pc,
virial for the total mass of 60 Msun) with a circular 5 + 5 Msun binary of 200 AU at rest at its centre. All Type 4.
IDs 1 and 2: the binary. No cluster star starts within 0.02 pc of the binary (it would break the isolation of the pair)."""
import numpy as np, h5py

PC = 1e-3; AU = PC / 206264.806
G = 4.300710573e-6                   # kpc (km/s)^2 / Msun, as GIZMO
N, MSTAR, A_PL, MBIN, A_BIN = 100, 0.5, 0.5 * PC, 5.0, 200 * AU


def plummer(rng, n, a, mtot):
    x = np.zeros((n, 3)); v = np.zeros((n, 3)); i = 0
    while i < n:
        r = a / np.sqrt(rng.uniform(1e-10, 0.999) ** (-2.0 / 3.0) - 1.0)
        if r > 10 * a or r < 0.02 * PC:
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
    return x, v


def main():
    rng = np.random.default_rng(20261126)
    mtot = N * MSTAR + 2 * MBIN
    x, v = plummer(rng, N, A_PL, mtot)
    m = np.full(N, MSTAR); x -= (m[:, None] * x).sum(0) / m.sum(); v -= (m[:, None] * v).sum(0) / m.sum()
    vb = np.sqrt(G * 2 * MBIN / A_BIN)   # relative speed of the circular pair
    xb = np.array([[0.5 * A_BIN, 0, 0], [-0.5 * A_BIN, 0, 0]]); vbv = np.array([[0, 0.5 * vb, 0], [0, -0.5 * vb, 0]])
    X = np.concatenate([xb, x]); V = np.concatenate([vbv, v]); M = np.concatenate([[MBIN, MBIN], m])
    with h5py.File("subcluster_ketju_pair_ics.hdf5", "w") as f:
        h = f.create_group("Header"); n = len(M)
        h.attrs["NumPart_ThisFile"] = [0, 0, 0, 0, n, 0]; h.attrs["NumPart_Total"] = [0, 0, 0, 0, n, 0]
        h.attrs["NumPart_Total_HighWord"] = [0] * 6; h.attrs["MassTable"] = [0.0] * 6
        h.attrs["Time"] = 0.0; h.attrs["Redshift"] = 0.0; h.attrs["BoxSize"] = 1.0; h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 1.0; h.attrs["OmegaLambda"] = 0.0; h.attrs["HubbleParam"] = 1.0
        for k in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback"):
            h.attrs[k] = 0
        g = f.create_group("PartType4")
        g["Coordinates"] = X; g["Velocities"] = V; g["Masses"] = M / 1e10; g["ParticleIDs"] = np.arange(1, n + 1, dtype=np.uint64)


if __name__ == "__main__":
    main()
