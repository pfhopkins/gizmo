#!/usr/bin/env python3
"""Initial conditions for rt_isrf_edge: a static periodic box of solar-metallicity gas (glass) with no sources, at
n_h_edge within 10% of the box size of a face and n_h_interior inside, holding the background (ISRF) field of a
STARFORGE build everywhere. A snapshot, read with restart flag 2. Bands: ionizing, photoelectric, NUV, optical-NIR, IR."""

import os
import urllib.request

import h5py
import numpy as np

X_H = 0.76
PC_CM, MSUN_G, PROTONMASS_CGS, BOLTZMANN_CGS, EV_ERG = 3.085678e18, 1.989e33, 1.6726e-24, 1.38066e-16, 1.602177e-12
RHO_UNIT = MSUN_G / PC_CM**3
EGY_DENSITY_UNIT = RHO_UNIT * 1e10
Z_SOLAR_SPECIES = (0.02, 0.28, 3.26e-3, 1.32e-3, 8.65e-3, 2.22e-3, 9.31e-4, 1.08e-3, 6.44e-4, 1.01e-4, 1.73e-3)
GLASS_URL = "https://users.flatironinstitute.org/~mgrudic/glass/"


def isrf_ev_cm3(g0, z=0.0):
    """get_background_isrf_urad (rt_utilities.cc): energy densities [eV/cm^3] of the ionizing (none), photoelectric,
    NUV, optical-NIR and IR bands for InterstellarRadiationFieldStrength = g0"""
    habing_ev = 1.6e-3 / 2.99792458e10 / EV_ERG  # one Habing: HABING_FLUX_CGS / c
    return np.array([0.0, g0 * 1.7 * habing_ev, g0 * 0.024, g0 * 0.54, g0 * 0.39 + (1 + z) ** 4 * 0.26])


def make_rt_isrf_edge_ics(output_file, n_side=16, box=4.0, n_h_interior=1e5, n_h_edge=10.0, g0=100.0, t_gas=20.0,
                          glass_dir=None, dust_free_edge=True, start_fraction=1.0):
    """dust_free_edge: no metals (hence no dust opacity) in the edge layer, so the dense interior absorbs all of the
    background the layer passes on, and its absorption is the box's (the RT_DIAG_IR_DOUBLE_COUNT ledger)"""
    d = glass_dir or os.path.dirname(os.path.abspath(output_file))
    fn = os.path.join(d, f"glass_{n_side}.hdf5")
    if not os.path.exists(fn):
        urllib.request.urlretrieve(GLASS_URL + f"glass_{n_side}.hdf5", fn)
    with h5py.File(fn, "r") as f:
        pos = f["Coordinates"][:].astype(np.float64) * box
    ngas = len(pos)
    edge = (pos.max(1) > 0.9 * box) | (pos.min(1) < 0.1 * box)
    n_h = np.where(edge, n_h_edge, n_h_interior)
    rho = n_h * PROTONMASS_CGS / X_H / RHO_UNIT
    v_cell = box**3 / ngas
    m = rho * v_cell
    u_gas = BOLTZMANN_CGS * t_gas / ((5.0 / 3.0 - 1.0) * 1.27 * PROTONMASS_CGS) / 1e10
    e_bands = start_fraction * isrf_ev_cm3(g0) * EV_ERG / EGY_DENSITY_UNIT * v_cell
    z = np.asarray(Z_SOLAR_SPECIES, dtype=np.float32)
    with h5py.File(output_file, "w") as f:
        h = f.create_group("Header")
        npart = np.array([ngas, 0, 0, 0, 0, 0], dtype=np.int32)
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
        g.create_dataset("Masses", data=m.astype(np.float32))
        g.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=np.full(ngas, u_gas, dtype=np.float32))
        g.create_dataset("Density", data=rho.astype(np.float32))
        g.create_dataset("KernelMaxRadius", data=np.full(ngas, 2.0 * v_cell ** (1 / 3), dtype=np.float32))
        g.create_dataset("PhotonEnergy", data=np.tile(e_bands, (ngas, 1)).astype(np.float32))
        g.create_dataset("IRBand_Radiation_Temperature", data=np.full(ngas, t_gas, dtype=np.float32))
        g.create_dataset("Dust_Temperature", data=np.full(ngas, t_gas, dtype=np.float32))
        zz = np.tile(z, (ngas, 1))
        if dust_free_edge:
            zz[edge] = 0
        g.create_dataset("Metallicity", data=zz)
        g.create_dataset("NeutralHydrogenAbundance", data=np.full(ngas, 1.0, dtype=np.float32))
        g.create_dataset("HII", data=np.full(ngas, 1e-6, dtype=np.float32))
        g.create_dataset("ElectronAbundance", data=np.full(ngas, 1e-6, dtype=np.float32))
    return output_file
