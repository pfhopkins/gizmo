#!/usr/bin/env python3
"""ICs for sink_periodic_face_crossing: the shu1977 sphere placed in the periodic box with a bulk drift.

Two files, identical up to a translation by half a box length along the drift:
  *_ics_cross.hdf5   cloud centre 0.004 pc below the x = BoxSize face; the sink crosses it at t = 0.008
  *_ics_shift.hdf5   the same state moved by -BoxSize/2 in x; nothing reaches a face before TimeMax
"""
import os
import shutil
import urllib.request

import h5py
import numpy as np

BASE_IC_URL = "https://users.flatironinstitute.org/~mgrudic/gizmo_tests/shu1977/shu1977_ics.hdf5"
BOX = 4.34  # BoxSize in the params (pc)
DRIFT = 0.5  # km/s along +x
OFFSET = 0.004  # pc from the cloud centre to the face it will cross


def make_ics(out_dir="."):
    base = os.path.join(out_dir, "shu1977_ics.hdf5")
    if not os.path.exists(base):
        print(f"Downloading {BASE_IC_URL}...")
        urllib.request.urlretrieve(BASE_IC_URL, base)
    files = {}
    for tag, x_centre in (("cross", BOX - OFFSET), ("shift", 0.5 * BOX - OFFSET)):
        out = os.path.join(out_dir, f"sink_periodic_face_crossing_ics_{tag}.hdf5")
        shutil.copy(base, out)
        with h5py.File(out, "r+") as F:
            # the base sphere is centred on the origin
            x = F["PartType0/Coordinates"][:].astype(np.float64) + np.array([x_centre, 0.5 * BOX, 0.5 * BOX])
            v = F["PartType0/Velocities"][:].astype(np.float64)
            v[:, 0] += DRIFT
            del F["PartType0/Coordinates"], F["PartType0/Velocities"]
            F["PartType0"].create_dataset("Coordinates", data=x % BOX)
            F["PartType0"].create_dataset("Velocities", data=v)
            F["Header"].attrs["Time"] = 0.0
        files[tag] = out
    return files


if __name__ == "__main__":
    print(make_ics(os.path.dirname(os.path.abspath(__file__))))
