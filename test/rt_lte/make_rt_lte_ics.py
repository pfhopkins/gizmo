"""Initial conditions for the RT_LTE_GREY tests (fresh start, restart flag 0). Every field is in code units; the tests use
cgs code units (UnitLength_in_cm = UnitMass_in_g = UnitVelocity_in_cm_per_s = 1). PhotonEnergy is the band energy of each
cell (energy density x cell volume); without it the band starts in LTE with the gas (a T^4)."""

import os
import urllib.request

import h5py
import numpy as np

GLASS_URL = "https://users.flatironinstitute.org/~mgrudic/glass/"


def glass_unit(n_side, directory):
    """periodic glass in the unit cube with n_side^3 points"""
    fn = os.path.join(directory, f"glass_{n_side}.hdf5")
    if not os.path.exists(fn):
        urllib.request.urlretrieve(GLASS_URL + f"glass_{n_side}.hdf5", fn)
    with h5py.File(fn, "r") as f:
        return f["Coordinates"][:].astype(np.float64)


def glass_tube(n_side, n_long, directory):
    """n_long unit glasses stacked along x: a periodic glass in [0, n_long) x [0, 1)^2"""
    g = glass_unit(n_side, directory)
    return np.concatenate([g + np.array([k, 0.0, 0.0]) for k in range(n_long)])


def write_ics(fn, pos, mass, u, vel=None, e_rad=None, box=1.0):
    n = len(pos)
    with h5py.File(fn, "w") as f:
        h = f.create_group("Header")
        npart = np.array([n, 0, 0, 0, 0, 0])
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
        h.attrs["Flag_Metals"] = 0
        g = f.create_group("PartType0")
        g.create_dataset("Coordinates", data=np.asarray(pos, dtype=np.float64))
        g.create_dataset("Velocities", data=np.zeros((n, 3)) if vel is None else np.asarray(vel, dtype=np.float64))
        g.create_dataset("Masses", data=np.broadcast_to(np.asarray(mass, dtype=np.float64), (n,)).copy())
        g.create_dataset("ParticleIDs", data=np.arange(1, n + 1, dtype=np.uint32))
        g.create_dataset("InternalEnergy", data=np.broadcast_to(np.asarray(u, dtype=np.float64), (n,)).copy())
        if e_rad is not None:
            g.create_dataset("PhotonEnergy", data=np.broadcast_to(np.asarray(e_rad, dtype=np.float64), (n,)).reshape(n, 1).copy())
