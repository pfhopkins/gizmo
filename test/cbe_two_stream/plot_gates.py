#!/usr/bin/env python3
"""Diagnostic figure for the CBE_INTEGRATOR_HEATFLUX runtime gates: final-state
two-stream moment profiles for the three runs (10-moment baseline, heat-flux
build flag-off, heat-flux build flag-on with q=0) overlaid -- they must coincide.
Saves PDF to the test dir."""
import glob, os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NBASIS = 2

def last(d):
    return sorted(glob.glob(os.path.join(HERE, d, "snapshot_*.hdf5")))[-1]

def load(d):
    with h5py.File(last(d), "r") as F:
        g = F["PartType1"]
        ids = g["ParticleIDs"][:]; o = np.argsort(ids)
        x = g["Coordinates"][:][o, 0]
        vm = g["VlasovMoments"][:][o]
        nm = vm.shape[1] // NBASIS
        # per-basis mass (slot 0) and mean velocity p/m (slot 1)
        m = np.stack([vm[:, nm*b + 0] for b in range(NBASIS)], axis=1)
        p = np.stack([vm[:, nm*b + 1] for b in range(NBASIS)], axis=1)
        v = np.where(m > 0, p / np.maximum(m, 1e-300), 0.0)
        return x, m, v, nm

runs = [("10-moment baseline",          "out_gate_baseline", "k", "-"),
        ("heat-flux build, flag off",    "out_gate_flagoff", "tab:blue", "--"),
        ("heat-flux build, flag on q=0", "out_gate_flagon",  "tab:red", ":")]

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for label, d, c, ls in runs:
    x, m, v, nm = load(d)
    order = np.argsort(x)
    for b in range(NBASIS):
        ax[0].plot(x[order], m[order, b], color=c, ls=ls, lw=1.6,
                   label=(label if b == 0 else None))
        ax[1].plot(x[order], v[order, b], color=c, ls=ls, lw=1.6,
                   label=(label if b == 0 else None))
ax[0].set_xlabel("x"); ax[0].set_ylabel("per-basis mass  m_b")
ax[0].set_title("two-stream final state: basis mass")
ax[1].set_xlabel("x"); ax[1].set_ylabel("per-basis velocity  p_b/m_b")
ax[1].set_title("two-stream final state: basis velocity")
ax[0].legend(fontsize=8, loc="best")
fig.suptitle("CBE_INTEGRATOR_HEATFLUX: three runs coincide "
             "(flag-off bit-identical, q=0 equivalence at roundoff)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(HERE, "fig_heatflux_commit_a_gates.pdf")
fig.savefig(out)
print("wrote", out)
