#!/usr/bin/env python3
"""Dark-matter-only cosmological box for the SUBFIND_HBT test: N^3 particles displaced from a grid by the Zel'dovich
approximation of a Gaussian field with the BBKS power spectrum (Bardeen et al. 1986, eq. G3), normalised to sigma_8,
in a flat LCDM cosmology. Units: kpc/h, 1e10 Msun/h, km/s (as the parameterfile)."""

import os
from pathlib import Path

import h5py
import numpy as np

OMEGA_M, OMEGA_L, H = 0.3, 0.7, 0.7
SIGMA8, A_START = 0.9, 0.02
H0 = 0.1                   # km/s per kpc/h
RHO_CRIT = 2.77536627e-8   # 1e10 Msun/h per (kpc/h)^3


def _bbks(k):
    """transfer function, k in h/kpc"""
    q = k * 1000.0 / (OMEGA_M * H)   # k in h/Mpc over Gamma
    return np.log(1 + 2.34 * q) / (2.34 * q) * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25


def _growth(a):
    """linear growth factor (Carroll, Press & Turner 1992), unnormalised"""
    om = OMEGA_M / (OMEGA_M + OMEGA_L * a ** 3)
    ol = OMEGA_L * a ** 3 / (OMEGA_M + OMEGA_L * a ** 3)
    return a * 2.5 * om / (om ** (4.0 / 7.0) - ol + (1 + om / 2) * (1 + ol / 70))


def _sigma8_unnormalised():
    k = np.logspace(-7, 0, 20000)   # h/kpc
    r = 8000.0
    x = k * r
    w = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return np.sqrt(integrate(k ** 2 * k * _bbks(k) ** 2 * w ** 2, k) / (2 * np.pi ** 2))


def make_subfind_hbt_ics(fname, n=40, box=25000.0, seed=1234):
    rng = np.random.default_rng(seed)
    amp = (SIGMA8 / _sigma8_unnormalised()) ** 2 * (_growth(A_START) / _growth(1.0)) ** 2   # P(k) = amp k T(k)^2 at A_START
    kf = 2 * np.pi * np.fft.fftfreq(n, d=box / n)
    kx, ky, kz = np.meshgrid(kf, kf, kf, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    pk = amp * np.sqrt(k2) * _bbks(np.sqrt(k2)) ** 2
    pk[0, 0, 0] = 0.0
    delta_k = np.fft.fftn(rng.standard_normal((n, n, n))) * np.sqrt(pk * n ** 3 / box ** 3)
    psi = [np.fft.ifftn(1j * kc / k2 * delta_k).real for kc in (kx, ky, kz)]   # delta = -div psi
    q = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (box / n)
    disp = np.stack([p.ravel() for p in psi], axis=1)
    pos = (q + disp) % box
    hubble = H0 * np.sqrt(OMEGA_M / A_START ** 3 + OMEGA_L)
    f = (OMEGA_M / A_START ** 3 / (OMEGA_M / A_START ** 3 + OMEGA_L)) ** 0.55
    vel = np.sqrt(A_START) * hubble * f * disp   # snapshot convention: peculiar velocity / sqrt(a)
    npart = np.array([0, n ** 3, 0, 0, 0, 0], dtype=np.uint32)
    mass = OMEGA_M * RHO_CRIT * box ** 3 / n ** 3
    with h5py.File(fname, "w") as fh:
        hd = fh.create_group("Header")
        hd.attrs["NumPart_ThisFile"] = npart
        hd.attrs["NumPart_Total"] = npart
        hd.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hd.attrs["MassTable"] = np.array([0, mass, 0, 0, 0, 0], dtype=np.float64)
        hd.attrs["Time"] = A_START
        hd.attrs["Redshift"] = 1 / A_START - 1
        hd.attrs["BoxSize"] = box
        hd.attrs["NumFilesPerSnapshot"] = 1
        hd.attrs["Omega0"] = OMEGA_M
        hd.attrs["OmegaLambda"] = OMEGA_L
        hd.attrs["HubbleParam"] = H
        g = fh.create_group("PartType1")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("ParticleIDs", data=np.arange(1, n ** 3 + 1, dtype=np.uint32))
    return fname


if __name__ == "__main__":
    make_subfind_hbt_ics(str(Path(os.path.dirname(os.path.abspath(__file__))) / "subfind_hbt_ics.hdf5"))
