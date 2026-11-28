#!/usr/bin/env python3
"""Initial conditions for rt_dusty_envelope: a static periodic box of uniform solar-metallicity gas (glass) around one
main-sequence STARFORGE star at the box centre (between cells), with the IR field, the dust and the gas at a uniform
starting temperature, or at a given T(r). A snapshot, read with restart flag 2. Bands: ionizing, PE, NUV, OPT, IR."""

import os

import h5py
import numpy as np

from scipy.spatial import cKDTree
import urllib.request

X_H = 0.76
PC_CM, MSUN_G, PROTONMASS_CGS, BOLTZMANN_CGS = 3.085678e18, 1.989e33, 1.6726e-24, 1.38066e-16
RHO_UNIT = MSUN_G / PC_CM**3
EGY_DENSITY_UNIT = RHO_UNIT * 1e10
A_RAD = 7.5657e-15  # erg cm^-3 K^-4
Z_SOLAR_SPECIES = (0.02, 0.28, 3.26e-3, 1.32e-3, 8.65e-3, 2.22e-3, 9.31e-4, 1.08e-3, 6.44e-4, 1.01e-4, 1.73e-3)
N_BANDS, IR = 5, 4
GLASS_URL = "https://users.flatironinstitute.org/~mgrudic/glass/"


def ms_radius_solar(m):
    """ps_radius_MS_in_solar (galaxy_sf/stellar_evolution.cc), m in Msun"""
    return ((1.715359 * m**2.5 + 6.597788 * m**6.5 + 10.08855 * m**11 + 1.012495 * m**19 + 0.07490166 * m**19.5)
            / (0.01077422 + 3.082234 * m**2 + 17.84778 * m**8.5 + m**18.5 + 0.00022582 * m**19.5))


def glass_positions(n_side, directory):
    fn = os.path.join(directory, f"glass_{n_side}.hdf5")
    if not os.path.exists(fn):
        urllib.request.urlretrieve(GLASS_URL + f"glass_{n_side}.hdf5", fn)
    with h5py.File(fn, "r") as f:
        return f["Coordinates"][:].astype(np.float64)  # unit periodic glass


def star_offset(pos, box, star_on_cell):
    """shift to apply to the gas so that the star at the box centre sits on a cell or between cells"""
    dx = box / len(pos) ** (1 / 3)
    c = np.full(3, 0.5 * box)
    tree = cKDTree(pos, boxsize=box)
    if star_on_cell:
        _, j = tree.query(c)
        return c - pos[j] + np.array([1e-3, 0, 0]) * dx
    g = (np.arange(-4, 5) / 8.0) * dx
    cand = c + np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    d, _ = tree.query(cand)
    return c - cand[np.argmax(d)]


def make_rt_dusty_envelope_ics(output_file, n_side=16, box=4.0, n_h=7e5, t_init=20.0, t_of_r=None, star_mass=30.0,
                               glass_dir=None):
    """t_of_r: callable T(r [pc]) [K] for the starting IR, dust and gas temperature (uniform t_init if None)"""
    pos = glass_positions(n_side, glass_dir or os.path.dirname(os.path.abspath(output_file))) * box
    pos = (pos + star_offset(pos, box, False)) % box
    ngas = len(pos)
    d = pos - 0.5 * box
    r = np.sqrt((d * d).sum(1))
    T = np.full(ngas, t_init) if t_of_r is None else np.maximum(t_of_r(r), 5.0)
    rho = n_h * PROTONMASS_CGS / X_H / RHO_UNIT
    v_cell = box**3 / ngas
    u_gas = BOLTZMANN_CGS * T / ((5.0 / 3.0 - 1.0) * 2.3 * PROTONMASS_CGS) / 1e10  # molecular
    e = np.zeros((ngas, N_BANDS))
    e[:, IR] = A_RAD * T**4 / EGY_DENSITY_UNIT * v_cell
    z = np.asarray(Z_SOLAR_SPECIES, dtype=np.float32)
    with h5py.File(output_file, "w") as f:
        h = f.create_group("Header")
        npart = np.array([ngas, 0, 0, 0, 0, 1], dtype=np.int32)
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        for k, v in (("Time", 0.0), ("Redshift", 0.0), ("BoxSize", box), ("NumFilesPerSnapshot", 1), ("Omega0", 0.0),
                     ("OmegaLambda", 0.0), ("HubbleParam", 1.0)):
            h.attrs[k] = v
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Feedback", "Flag_DoublePrecision"):
            h.attrs[flag] = 0
        h.attrs["Flag_Metals"] = len(z)
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=np.zeros((ngas, 3), dtype=np.float32))
        g.create_dataset("Masses", data=np.full(ngas, rho * v_cell, dtype=np.float32))
        g.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=u_gas.astype(np.float32))
        g.create_dataset("Density", data=np.full(ngas, rho, dtype=np.float32))
        g.create_dataset("KernelMaxRadius", data=np.full(ngas, 2.0 * v_cell ** (1 / 3), dtype=np.float32))
        g.create_dataset("PhotonEnergy", data=e.astype(np.float32))
        g.create_dataset("IRBand_Radiation_Temperature", data=T.astype(np.float32))
        g.create_dataset("Dust_Temperature", data=T.astype(np.float32))
        g.create_dataset("Metallicity", data=np.tile(z, (ngas, 1)))
        g.create_dataset("MolecularMassFraction", data=np.full(ngas, 1.0, dtype=np.float32))
        g.create_dataset("NeutralHydrogenAbundance", data=np.full(ngas, 1.0, dtype=np.float32))
        g.create_dataset("HII", data=np.full(ngas, 1e-6, dtype=np.float32))
        g.create_dataset("ElectronAbundance", data=np.full(ngas, 1e-6, dtype=np.float32))
        m = np.array([star_mass], dtype=np.float32)
        s = f.create_group("PartType5")
        s.create_dataset("Coordinates", data=np.full((1, 3), 0.5 * box))
        s.create_dataset("Velocities", data=np.zeros((1, 3), dtype=np.float32))
        s.create_dataset("Masses", data=m)
        s.create_dataset("ParticleIDs", data=np.array([ngas + 1], dtype=np.uint32))
        s.create_dataset("Metallicity", data=z.reshape(1, -1))
        s.create_dataset("Sink_Mass", data=m)
        s.create_dataset("Sink_InitialMass", data=m)
        s.create_dataset("ZAMS_Mass", data=m)
        s.create_dataset("ProtoStellarStage", data=np.array([5], dtype=np.int32))
        s.create_dataset("ProtoStellarRadius_inSolar", data=np.array([ms_radius_solar(star_mass)], dtype=np.float32))
        s.create_dataset("Sink_Radius", data=np.array([1e-4], dtype=np.float32))
    return output_file
