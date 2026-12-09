#!/usr/bin/env python3
"""ID-sorted magnitude comparison for the CBE_INTEGRATOR_HEATFLUX runtime gates
(method: ID-sort + max abs/rel over final snapshots, never element-wise h5diff).

Reads three run output dirs (produced by the caller):
  out_gate_baseline -- 10-moment build from before the heat-flux change
  out_gate_flagoff  -- 10-moment build with the heat-flux change (flag off)
  out_gate_flagon   -- heat-flux build (flag on) run with q=0 ICs

Gate 1 (flag-off regression): baseline vs flag-off, both 10-moment (NMOMENTS=3)
        -> every field must be bit-identical / roundoff.
Gate 2 (q=0 equivalence): flag-off 10-moment vs flag-on HEATFLUX with q=0 ICs
        -> shared m/p/T (+coords/vel/mass) must match at roundoff; the extra q
        slots in the HEATFLUX row are excluded from the m/p/T comparison and
        separately reported (should stay identically 0 when no q flux exists).
"""
import sys, glob, os
import numpy as np
import h5py

NBASIS = 2

def last_snap(d):
    s = sorted(glob.glob(os.path.join(d, "snapshot_*.hdf5")))
    if not s:
        raise SystemExit(f"no snapshots in {d}")
    return s[-1]

def load(d):
    f = last_snap(d)
    with h5py.File(f, "r") as F:
        g = F["PartType1"]
        ids = g["ParticleIDs"][:]
        o = np.argsort(ids)
        out = {"_file": f, "ids": ids[o]}
        for k in ("Coordinates", "Velocities", "Masses", "VlasovMoments"):
            if k in g:
                out[k] = g[k][:][o]
    return out

def maxdiff(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ad = np.abs(a - b)
    scale = np.maximum(np.abs(a), np.abs(b))
    rd = np.where(scale > 0, ad / scale, 0.0)
    return ad.max(), rd.max()

def mpt_slots(nm):
    """column indices of the m/p/T (first 3) slots per basis in a width-nm row."""
    idx = []
    for b in range(NBASIS):
        idx += [nm * b + k for k in range(3)]
    return idx

def report_common(A, B, fields):
    ok = True
    for k in fields:
        if k not in A or k not in B:
            print(f"    {k:14s} MISSING in one run"); ok = False; continue
        ad, rd = maxdiff(A[k], B[k])
        flag = "" if (ad <= 1e-12 or rd <= 1e-12) else "  <-- EXCEEDS 1e-12"
        print(f"    {k:14s} max|abs|={ad:.3e}  max|rel|={rd:.3e}{flag}")
        if ad > 1e-12 and rd > 1e-12: ok = False
    return ok

def gate1(base_dir, test_dir):
    print("== GATE 1: flag-off regression (10-moment baseline vs heat-flux build, flag off) ==")
    A, B = load(base_dir), load(test_dir)
    print(f"  base={A['_file']}\n  test={B['_file']}  N={len(A['ids'])}")
    if not np.array_equal(A["ids"], B["ids"]):
        print("    ID sets differ!"); return False
    ok = report_common(A, B, ["Coordinates", "Velocities", "Masses", "VlasovMoments"])
    print("  GATE 1:", "PASS" if ok else "FAIL")
    return ok

def gate2(ten_dir, hf_dir):
    print("== GATE 2: q=0 equivalence (10-moment vs HEATFLUX q=0) ==")
    A, B = load(ten_dir), load(hf_dir)
    print(f"  10mom={A['_file']}\n  hf   ={B['_file']}  N={len(A['ids'])}")
    if not np.array_equal(A["ids"], B["ids"]):
        print("    ID sets differ!"); return False
    ok = report_common(A, B, ["Coordinates", "Velocities", "Masses"])
    # VlasovMoments: compare the m/p/T slots only (exclude q).
    va, vb = A["VlasovMoments"], B["VlasovMoments"]
    nma, nmb = va.shape[1] // NBASIS, vb.shape[1] // NBASIS
    print(f"    VlasovMoments widths: 10mom NMOMENTS/basis={nma}, hf NMOMENTS/basis={nmb}")
    mpt = va[:, mpt_slots(nma)]
    mptb = vb[:, mpt_slots(nmb)]
    ad, rd = maxdiff(mpt, mptb)
    flag = "" if (ad <= 1e-12 or rd <= 1e-12) else "  <-- EXCEEDS 1e-12"
    print(f"    VlasovMoments[m,p,T] max|abs|={ad:.3e}  max|rel|={rd:.3e}{flag}")
    if ad > 1e-12 and rd > 1e-12: ok = False
    # q slots in the HEATFLUX run must remain identically 0.
    qcols = [nmb * b + 3 for b in range(NBASIS)]
    qmax = float(np.abs(vb[:, qcols]).max())
    print(f"    HEATFLUX q-slot max|.| = {qmax:.3e} (expect 0 when no q flux exists)")
    print("  GATE 2:", "PASS" if ok else "FAIL")
    return ok

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    g1 = gate1(os.path.join(here, "out_gate_baseline"), os.path.join(here, "out_gate_flagoff"))
    print()
    g2 = gate2(os.path.join(here, "out_gate_flagoff"), os.path.join(here, "out_gate_flagon"))
    print()
    print("OVERALL:", "PASS" if (g1 and g2) else "FAIL")
    sys.exit(0 if (g1 and g2) else 1)
