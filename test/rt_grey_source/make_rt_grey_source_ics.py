#!/usr/bin/env python3
"""Initial conditions for rt_grey_source: a static, uniform, periodic box of gas (glass) with one STARFORGE star at the
box centre and no radiation. The grey test band (RT_GREY_ABSORBER_TEST) carries the star's test luminosity; the star's
own bands are switched off with StellarLuminosityFactor = 0. The file is a snapshot, read with restart flag 2.

star_on_cell: shift the gas so a glass cell sits 1e-3 cell sizes from the star (on a cell); otherwise the star sits at the
point of a small search grid around the centre that is farthest from any cell (between cells).
boost: velocity [km/s] given to the gas and the star alike."""

import os
import urllib.request

import h5py
import numpy as np
from scipy.spatial import cKDTree

BOX_SIZE = 8.0  # pc
N_H = 100.0  # cm^-3
X_H = 0.76  # HYDROGEN_MASSFRAC
T_GAS = 10.0  # K
Z_SOLAR = 0.02
N_BANDS = 6  # ionizing, photoelectric, NUV, optical-NIR, grey test band, IR
PC_CM, MSUN_G, PROTONMASS_CGS, BOLTZMANN_CGS = 3.085678e18, 1.989e33, 1.6726e-24, 1.38066e-16
RHO_UNIT = MSUN_G / PC_CM**3
STAR_MASS = 30.0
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


def cavity_positions(pos, box, n_side, radius, factor, near_cell, glass_dir, direction=(0.9, 0.4, 0.1)):
    """replace the cells within radius of the centre by a glass factor times coarser (equal cell masses, so the density
    there is factor^-3 of the outside), and move the cavity cell nearest the centre to near_cell x the cavity cell size
    from it, along direction"""
    c = np.full(3, 0.5 * box)
    coarse = pos.copy() if factor == 1 else glass_positions(int(round(n_side / factor)), glass_dir) * box
    keep = np.sqrt(((pos - c) ** 2).sum(1)) >= radius
    inner = coarse[np.sqrt(((coarse - c) ** 2).sum(1)) < radius]
    dx_cav = box / round(n_side / factor)
    j = np.argmin(((inner - c) ** 2).sum(1))
    n = np.asarray(direction, dtype=float); n /= np.sqrt((n * n).sum())
    inner[j] = c + near_cell * dx_cav * n
    return np.concatenate([pos[keep], inner]), dx_cav


def make_rt_grey_source_ics(output_file, n_side=32, box=BOX_SIZE, n_h=N_H, star_on_cell=False, boost=(0.0, 0.0, 0.0),
                            glass_dir=None, star_offsets=((0.0, 0.0, 0.0),), cavity=None):
    """star_offsets [pc]: positions of the stars relative to the box centre (one star at the centre by default).
    cavity: (radius [pc], coarsening factor, distance of the nearest cell from the star in cavity cell sizes): the star sits
    in a low-density cavity, as a star inside an HII region it has evacuated"""
    gdir = glass_dir or os.path.dirname(os.path.abspath(output_file))
    pos = glass_positions(n_side, gdir) * box
    pos = (pos + star_offset(pos, box, star_on_cell)) % box
    rho = n_h * PROTONMASS_CGS / X_H / RHO_UNIT
    m_gas = rho * box**3 / len(pos)
    if cavity is not None:
        pos, _ = cavity_positions(pos, box, n_side, *cavity, gdir)
    ngas = len(pos)
    v_cell = m_gas / rho
    u_gas = BOLTZMANN_CGS * T_GAS / ((5.0 / 3.0 - 1.0) * 1.27 * PROTONMASS_CGS) / 1e10
    vel = np.tile(np.asarray(boost, dtype=np.float64), (ngas, 1))
    with h5py.File(output_file, "w") as f:
        h = f.create_group("Header")
        nst = len(star_offsets)
        npart = np.array([ngas, 0, 0, 0, 0, nst], dtype=np.int32)
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart.astype(np.uint32)
        h.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["BoxSize"] = box
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Omega0"] = 0.0
        h.attrs["OmegaLambda"] = 0.0
        h.attrs["HubbleParam"] = 1.0
        for flag in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Feedback", "Flag_DoublePrecision"):
            h.attrs[flag] = 0
        h.attrs["Flag_Metals"] = 1
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel.astype(np.float32))
        g.create_dataset("Masses", data=np.full(ngas, m_gas, dtype=np.float32))
        g.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=np.full(ngas, u_gas, dtype=np.float32))
        g.create_dataset("Density", data=np.full(ngas, rho, dtype=np.float32))
        g.create_dataset("KernelMaxRadius", data=np.full(ngas, 2.0 * v_cell ** (1 / 3), dtype=np.float32))
        g.create_dataset("PhotonEnergy", data=np.zeros((ngas, N_BANDS), dtype=np.float32))
        g.create_dataset("IRBand_Radiation_Temperature", data=np.full(ngas, T_GAS, dtype=np.float32))
        g.create_dataset("Dust_Temperature", data=np.full(ngas, T_GAS, dtype=np.float32))
        g.create_dataset("Metallicity", data=np.full((ngas, 1), Z_SOLAR, dtype=np.float32))
        g.create_dataset("NeutralHydrogenAbundance", data=np.full(ngas, 1.0, dtype=np.float32))
        g.create_dataset("HII", data=np.full(ngas, 1e-6, dtype=np.float32))
        g.create_dataset("ElectronAbundance", data=np.full(ngas, 1e-6, dtype=np.float32))
        m = np.full(nst, STAR_MASS, dtype=np.float32)
        s = f.create_group("PartType5")
        s.create_dataset("Coordinates", data=0.5 * box + np.asarray(star_offsets, dtype=np.float64).reshape(nst, 3))
        s.create_dataset("Velocities", data=np.tile(np.asarray(boost, dtype=np.float32), (nst, 1)))
        s.create_dataset("Masses", data=m)
        s.create_dataset("ParticleIDs", data=np.arange(ngas + 1, ngas + 1 + nst, dtype=np.uint32))
        s.create_dataset("Metallicity", data=np.full((nst, 1), Z_SOLAR, dtype=np.float32))
        s.create_dataset("Sink_Mass", data=m)
        s.create_dataset("Sink_InitialMass", data=m)
        s.create_dataset("ZAMS_Mass", data=m)
        s.create_dataset("ProtoStellarStage", data=np.full(nst, 5, dtype=np.int32))
        s.create_dataset("ProtoStellarRadius_inSolar", data=np.full(nst, ms_radius_solar(STAR_MASS), dtype=np.float32))
        s.create_dataset("Sink_Radius", data=np.full(nst, 1e-4, dtype=np.float32))
    return output_file


if __name__ == "__main__":
    import sys
    make_rt_grey_source_ics(sys.argv[1], n_side=int(sys.argv[2]) if len(sys.argv) > 2 else 32)
