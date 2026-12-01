#!/usr/bin/env python3
"""Give every gas cell of a snapshot non-zero origin labels (in place; the Metallicity columns keyed -4, -5, ... in the Header's
Metals_Atomic_Number_Or_Key), so a star that forms from it carries labels: metals by
channel and fresh yields below Z, recycled fractions in (0, 1) falling with generation.
Usage: label_snapshot.py SNAPSHOT [first-generation-only | recycled-step]
  first-generation-only: only slot 8 (mass that has been in a star once) is set, slots 0-7 and 9.. stay zero, so any mass in
  slot 9 later has gone through a star formed from that gas.
  recycled-step: only slots 8.. set, as a sharp step in x: (1, 0.6, 0.2, ..) below the median x, 0 above it except a random tenth
  of those cells at 0.5 in every generation (equal generations: the ordering bound at equality)."""
import sys
import numpy as np
import h5py

mode = sys.argv[2] if len(sys.argv) > 2 else ""
first_only = mode == "first-generation-only"
with h5py.File(sys.argv[1], "r+") as f:
    key = np.asarray(f["Header"].attrs["Metals_Atomic_Number_Or_Key"]).ravel(); i0 = int(np.flatnonzero(key == -4)[0]); nl = 0
    while i0 + nl < key.size and key[i0 + nl] == -4 - nl:
        nl += 1
    g = f["PartType0"]; met = g["Metallicity"]; n = met.shape[0]
    z = g["Metallicity"][:, 0].astype(np.float64)
    u = 1 + 0.2 * np.random.default_rng(7).random(n)
    lab = np.zeros((n, nl))
    if first_only:
        lab[:, 8] = 0.3 * u
    elif mode == "recycled-step":
        x = g["Coordinates"][:, 0]; left = x < np.median(x); half = (~left) & (np.random.default_rng(11).random(n) < 0.1)
        for k in range(8, nl):
            lab[left, k] = max(1.0 - 0.4 * (k - 8), 0.0)
            lab[half, k] = 0.5
    else:
        for k, w in enumerate((0.10, 0.05, 0.08, 0.02, 0.03, 0.02, 0.04, 0.01)):
            lab[:, k] = w * z * u
        for k in range(8, nl):
            lab[:, k] = 0.3 * u / 3 ** (k - 8)
    full = met[...]; full[:, i0:i0 + nl] = lab.astype(met.dtype); met[...] = full
    print("labelled %d cells, %d slots, mean labels %s" % (n, nl, np.round(lab.mean(0), 6).tolist()))
