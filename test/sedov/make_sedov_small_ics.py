"""Small 3D Sedov ICs (32768 cells) cut from the test's glass: the central (BoxSize/4)^3 sub-cube of sedov_ics.hdf5,
stretched x4 to fill the box. Masses x64 keep the density; the specific energy above the ambient (median) value is
divided by 64, so the blast energy and the exact solution (sedov_exact.txt) are unchanged."""
import h5py
import numpy as np


def make_sedov_small_ics(src, dst, box_size=6.0):
    with h5py.File(src, "r") as F, h5py.File(dst, "w") as G:
        x = F["PartType0/Coordinates"][:].astype(np.float64)
        lo, hi = 0.375 * box_size, 0.625 * box_size
        sel = np.all((x >= lo) & (x < hi), axis=1)
        n = int(sel.sum())
        G.create_group("Header")
        for k, v in F["Header"].attrs.items():
            G["Header"].attrs[k] = v
        for k in ("NumPart_ThisFile", "NumPart_Total"):
            a = np.array(F["Header"].attrs[k]).copy()
            a[0] = n
            G["Header"].attrs[k] = a
        u0 = np.median(F["PartType0/InternalEnergy"][:])
        g = G.create_group("PartType0")
        for k in F["PartType0"].keys():
            d = F["PartType0/" + k][:][sel]
            if k == "Coordinates":
                d = ((x[sel] - lo) * 4.0).astype(F["PartType0/" + k].dtype)
            elif k == "Masses":
                d = d * 64.0
            elif k == "InternalEnergy":
                d = (u0 + (d - u0) / 64.0).astype(d.dtype)
            elif k == "SmoothingLength":
                d = d * 4.0
            g.create_dataset(k, data=d)
