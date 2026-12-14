"""Initial conditions of test/mass_metal_energy_ledger: a self-gravitating cloud of gas, type-1 and type-4 particles in an open box."""
import h5py
import numpy as np

N_GAS, N_DM, N_STARS = 4000, 1000, 1000


def make_mass_metal_energy_ledger_ics(path, seed=7, overflow=False):
    """Gaussian cloud (sigma 0.35 kpc) at the centre of a 10 kpc box; masses log-uniform over 3 decades (mean ~4 Msun at
    UnitMass 1e10 Msun), internal energies over 1 decade, metallicities (one species) over 2.5 decades, random velocities.
    overflow: the first type-1 particle (ID N_GAS + 1) moves at 1e160 km/s, a finite velocity whose kinetic energy is not finite."""
    r = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        n = np.array([N_GAS, N_DM, 0, 0, N_STARS, 0])
        h = f.create_group("Header")
        for k, v in dict(NumPart_ThisFile=n, NumPart_Total=n, NumPart_Total_HighWord=0 * n, MassTable=np.zeros(6), Time=0.0, Redshift=0.0,
                         BoxSize=10.0, NumFilesPerSnapshot=1, Flag_Metals=1, Flag_DoublePrecision=1).items():
            h.attrs[k] = v
        i0 = 1
        for t, m in ((0, N_GAS), (1, N_DM), (4, N_STARS)):
            g = f.create_group(f"PartType{t}")
            g["Coordinates"] = 5 + 0.35 * r.normal(size=(m, 3))
            v = r.normal(size=(m, 3))
            if overflow and t == 1:
                v[0] = (1e160, 0, 0)
            g["Velocities"] = v
            g["ParticleIDs"] = np.arange(i0, i0 + m, dtype=np.uint32)
            i0 += m
            g["Masses"] = 1e-10 * 10 ** r.uniform(-1.5, 1.5, m)
            if t == 0:
                g["InternalEnergy"] = 10 ** r.uniform(-0.5, 0.5, m)
            if t != 1:
                g["Metallicity"] = 10 ** r.uniform(-4, -1.5, m)


if __name__ == "__main__":
    make_mass_metal_energy_ledger_ics("mass_metal_energy_ledger_ics.hdf5")
