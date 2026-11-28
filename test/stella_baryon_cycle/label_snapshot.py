#!/usr/bin/env python3
"""Give every gas cell of a snapshot non-zero origin labels (in place), so a star that forms from it carries labels: metals by
channel and fresh yields below Z, recycled fractions in (0, 1) falling with generation.
Usage: label_snapshot.py SNAPSHOT [first-generation-only]
  first-generation-only: only slot 8 (mass that has been in a star once) is set, slots 0-7 and 9.. stay zero, so any mass in
  slot 9 later has gone through a star formed from that gas."""
import sys
import numpy as np
import h5py

first_only = len(sys.argv) > 2 and sys.argv[2] == "first-generation-only"
with h5py.File(sys.argv[1], "r+") as f:
    g = f["PartType0"]; mo = g["MetalOrigin"]; n, nl = mo.shape
    z = g["Metallicity"][:, 0].astype(np.float64)
    u = 1 + 0.2 * np.random.default_rng(7).random(n)
    lab = np.zeros((n, nl))
    if first_only:
        lab[:, 8] = 0.3 * u
    else:
        for k, w in enumerate((0.10, 0.05, 0.08, 0.02, 0.03, 0.02, 0.04, 0.01)):
            lab[:, k] = w * z * u
        for k in range(8, nl):
            lab[:, k] = 0.3 * u / 3 ** (k - 8)
    mo[...] = lab.astype(mo.dtype)
    print("labelled %d cells, %d slots, mean labels %s" % (n, nl, np.round(lab.mean(0), 6).tolist()))
