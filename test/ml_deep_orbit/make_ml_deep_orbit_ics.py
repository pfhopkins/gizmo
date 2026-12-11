"""Generate a self-contained deep-timestep-hierarchy galaxy + off-center satellite IC.

20,000 DM halo (PartType1, a=1.0, M=1.0) + 8,000 dense stellar bulge (PartType4, a=0.04, M=0.1)
in joint isotropic Jeans equilibrium, plus a 400-particle compact orbiting satellite (PartType4,
a=0.015, M=0.005) at r=0.60 on a near-circular orbit.
"""
import numpy as np
import h5py


def make_ml_deep_orbit_ics(filename, seed=20261211):
    rng = np.random.default_rng(seed)

    def sample_r(n, a):
        u = rng.uniform(0.0, 0.992, n)
        return a * np.sqrt(u) / (1.0 - np.sqrt(u))

    def rand_unit(n):
        cos_t = rng.uniform(-1.0, 1.0, n)
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        return np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])

    def jeans_sigma(r_arr, a_comp, m_tot_fn, r_grid):
        rho = 1.0 / (r_grid * (r_grid + a_comp) ** 3)
        integrand = rho * m_tot_fn(r_grid) / (r_grid**2)
        dr = np.diff(r_grid)
        trap = 0.5 * (integrand[:-1] + integrand[1:]) * dr
        cum = np.zeros_like(r_grid)
        cum[:-1] = np.cumsum(trap[::-1])[::-1]
        sig2 = np.maximum(cum / np.maximum(rho, 1e-300), 1e-12)
        return np.sqrt(np.interp(r_arr, r_grid, sig2))

    ctr = np.array([250.0, 250.0, 250.0])
    n_dm, m_dm, a_dm = 20000, 1.0, 1.0
    n_st, m_st, a_st = 8000, 0.1, 0.04
    n_sat, m_sat, a_sat = 400, 0.005, 0.015

    r_grid = np.geomspace(1e-4, 200.0, 4000)
    m_main = lambda r: m_dm * (r / (r + a_dm)) ** 2 + m_st * (r / (r + a_st)) ** 2

    r_dm = sample_r(n_dm, a_dm)
    r_st = sample_r(n_st, a_st)
    pos_dm = ctr + r_dm[:, None] * rand_unit(n_dm)
    vel_dm = rng.normal(0.0, jeans_sigma(r_dm, a_dm, m_main, r_grid)[:, None], (n_dm, 3))
    pos_st = ctr + r_st[:, None] * rand_unit(n_st)
    vel_st = rng.normal(0.0, jeans_sigma(r_st, a_st, m_main, r_grid)[:, None], (n_st, 3))

    # Compact orbiting satellite at r_orb = 0.60
    r_orb = 0.60
    v_circ = np.sqrt(m_main(r_orb) / r_orb)
    r_sat_grid = np.geomspace(1e-4, 20.0, 2000)
    m_sat_fn = lambda r: m_sat * (r / (r + a_sat)) ** 2
    r_sat = sample_r(n_sat, a_sat)
    sat_ctr = ctr + np.array([r_orb, 0.0, 0.0])
    sat_vel = np.array([0.0, v_circ, 0.0])
    pos_sat = sat_ctr + r_sat[:, None] * rand_unit(n_sat)
    vel_sat = sat_vel + rng.normal(0.0, jeans_sigma(r_sat, a_sat, m_sat_fn, r_sat_grid)[:, None], (n_sat, 3))

    pos_p4 = np.vstack([pos_st, pos_sat])
    vel_p4 = np.vstack([vel_st, vel_sat])
    mass_p4 = np.concatenate([np.full(n_st, m_st / n_st), np.full(n_sat, m_sat / n_sat)])
    mass_p1 = np.full(n_dm, m_dm / n_dm)

    with h5py.File(filename, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = np.array([0, n_dm, 0, 0, n_st + n_sat, 0], dtype=np.int32)
        h.attrs["NumPart_Total"] = np.array([0, n_dm, 0, 0, n_st + n_sat, 0], dtype=np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = 500.0
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        h.attrs["Flag_DoublePrecision"] = 1

        g1 = f.create_group("PartType1")
        g1.create_dataset("Coordinates", data=pos_dm)
        g1.create_dataset("Velocities", data=vel_dm)
        g1.create_dataset("Masses", data=mass_p1)
        g1.create_dataset("ParticleIDs", data=np.arange(1, n_dm + 1, dtype=np.uint64))

        g4 = f.create_group("PartType4")
        g4.create_dataset("Coordinates", data=pos_p4)
        g4.create_dataset("Velocities", data=vel_p4)
        g4.create_dataset("Masses", data=mass_p4)
        g4.create_dataset("ParticleIDs", data=np.arange(n_dm + 1, n_dm + n_st + n_sat + 1, dtype=np.uint64))


if __name__ == "__main__":
    make_ml_deep_orbit_ics("ml_deep_orbit_ics.hdf5")
