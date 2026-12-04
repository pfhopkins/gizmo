#!/usr/bin/env python3
"""Initial conditions for rt_trad_reservoir: a static, uniform, periodic box of metal-free gas (32^3 glass) in which a
slab |x - L/2| < L/8 holds a strong IR radiation field at T_hot and the rest of the box a field F_EMPTY times weaker at
T_cold. The file is a snapshot (read with restart flag 2), because the photon energy and the radiation temperature are
only read from snapshots: a flag-0 start resets them."""

import os
import urllib.request

import h5py
import numpy as np

BOX_SIZE = 8.0  # pc
SLAB_HALF_WIDTH = BOX_SIZE / 8  # pc: the reservoir is a quarter of the box
F_EMPTY = 1e-4  # energy density outside the slab, relative to the slab's
N_H = 1.0  # cm^-3: with no metals the IR optical depth of a cell is ~1e-10
X_H = 0.76  # GIZMO's HYDROGEN_MASSFRAC
T_GAS = 10.0  # K
PC_CM, MSUN_G, PROTONMASS_CGS, BOLTZMANN_CGS, EV_ERG = 3.085678e18, 1.989e33, 1.6726e-24, 1.38066e-16, 1.602177e-12
RHO_UNIT = MSUN_G / PC_CM**3  # g cm^-3
EGY_DENSITY_UNIT = RHO_UNIT * 1e10  # erg cm^-3, with km/s velocities


def in_slab(pos):
    return np.abs(pos[:, 0] - 0.5 * BOX_SIZE) < SLAB_HALF_WIDTH


def make_rt_trad_reservoir_ics(output_file, u_hot_ev, t_hot, t_cold, glass="glass_32.hdf5"):
    """u_hot_ev: IR energy density of the slab [eV cm^-3]; t_hot, t_cold: radiation temperatures of the slab and of the
    rest of the box [K]. Returns the photon-weighted mean T_rad of the whole box, sum(E) / sum(E / T_rad)."""
    glass_file = os.path.join(os.path.dirname(output_file) or ".", glass)
    if not os.path.exists(glass_file):
        urllib.request.urlretrieve(f"https://users.flatironinstitute.org/~mgrudic/glass/{glass}", glass_file)
    with h5py.File(glass_file, "r") as f:
        pos = f["Coordinates"][:].astype(np.float64) * BOX_SIZE  # periodic unit glass
    ngas = len(pos)
    rho = N_H * PROTONMASS_CGS / X_H / RHO_UNIT  # code units
    m_gas = rho * BOX_SIZE**3 / ngas
    v_cell = m_gas / rho
    u_gas = BOLTZMANN_CGS * T_GAS / ((5.0 / 3.0 - 1.0) * 1.27 * PROTONMASS_CGS) / 1e10  # (km/s)^2
    hot = in_slab(pos)
    e_ir = np.where(hot, 1.0, F_EMPTY) * u_hot_ev * EV_ERG / EGY_DENSITY_UNIT * v_cell  # code energy per cell
    t_rad = np.where(hot, t_hot, t_cold)
    with h5py.File(output_file, "w") as f:
        h = f.create_group("Header")
        npart = np.array([ngas, 0, 0, 0, 0, 0], dtype=np.int32)
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = BOX_SIZE
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Feedback", "Flag_DoublePrecision"):
            h.attrs[flag] = 0
        h.attrs["Flag_Metals"] = 1
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=np.zeros((ngas, 3), dtype=np.float32))
        g.create_dataset("Masses", data=np.full(ngas, m_gas, dtype=np.float32))
        g.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=np.full(ngas, u_gas, dtype=np.float32))
        g.create_dataset("Density", data=np.full(ngas, rho, dtype=np.float32))
        g.create_dataset("KernelMaxRadius", data=np.full(ngas, 2.0 * v_cell ** (1 / 3), dtype=np.float32))
        g.create_dataset("PhotonEnergy", data=e_ir.astype(np.float32).reshape(ngas, 1))
        g.create_dataset("IRBand_Radiation_Temperature", data=t_rad.astype(np.float32))
        g.create_dataset("Dust_Temperature", data=t_rad.astype(np.float32))
        g.create_dataset("Metallicity", data=np.zeros((ngas, 1), dtype=np.float32))
    e32, t32 = e_ir.astype(np.float32).astype(np.float64), t_rad.astype(np.float32).astype(np.float64)
    return e32.sum() / np.sum(e32 / t32)
