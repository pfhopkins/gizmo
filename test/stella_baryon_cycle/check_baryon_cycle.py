#!/usr/bin/env python3
"""Checks of the baryon-cycle flags on a stella_dense_sf run (work plan item 23; bars in reports/subfind_hbt_study.md 23.1).
  same OUT_A OUT_B            : every snapshot dataset and header attribute identical (flags-off twin)
  run OUT NSLOTS              : run with STELLA_WRITE_STAR_BIRTH_RECORDS and STELLA_ORIGIN_LABELS_THROUGH_STARS (B3)
  roundtrip SNAP CONVERTED    : MetalOrigin, BirthMetalOrigin, Masses, keys bitwise equal (B4)
Prints PASS / FAIL lines; exit code 1 on any failure."""
import glob, os, sys
import numpy as np
import h5py

FAILS = []


def bar(name, ok, info=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, info)); ok or FAILS.append(name)


def same(a, b):
    sa = sorted(os.path.basename(x) for x in glob.glob(os.path.join(a, "snapshot_*.hdf5")))
    sb = sorted(os.path.basename(x) for x in glob.glob(os.path.join(b, "snapshot_*.hdf5")))
    bar("same snapshot list", sa == sb and len(sa) > 0, "%d / %d files" % (len(sa), len(sb)))
    ndiff, nds = [], 0
    for fn in sa:
        with h5py.File(os.path.join(a, fn), "r") as fa, h5py.File(os.path.join(b, fn), "r") as fb:
            for k, v in fa["Header"].attrs.items():
                if k not in fb["Header"].attrs or not np.array_equal(np.asarray(v), np.asarray(fb["Header"].attrs[k])):
                    ndiff.append("%s Header.%s" % (fn, k))
            names = []
            fa.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
            nb = []
            fb.visititems(lambda n, o: nb.append(n) if isinstance(o, h5py.Dataset) else None)
            if sorted(names) != sorted(nb):
                ndiff.append("%s dataset lists" % fn)
            for n in names:
                nds += 1
                if n not in fb or not np.array_equal(fa[n][()], fb[n][()], equal_nan=True) or fa[n].dtype != fb[n].dtype:
                    ndiff.append("%s %s" % (fn, n))
    bar("snapshots identical", not ndiff, "%d datasets compared, differing: %s" % (nds, ndiff[:8]))


def keys(ids, ch):
    return (np.asarray(ids, np.uint64) << np.uint64(32)) | np.asarray(ch, np.uint64)


def run(out, nslots):
    nslots = int(nslots); nl = nslots
    snaps = sorted(glob.glob(os.path.join(out, "snapshot_[0-9]*.hdf5")))
    recs = sorted(glob.glob(os.path.join(out, "birth_records_*.hdf5")))
    bar("birth record files written", len(recs) >= 1 and len(recs) == len(snaps), "%d files, %d snapshots" % (len(recs), len(snaps)))
    rk, rid, rm, rmc, ror = [], [], [], [], []
    for r in recs:
        with h5py.File(r, "r") as f:
            if int(f.attrs["NumRecords"]) == 0:
                continue
            rk.append(keys(f["ParticleIDs"][:], f["ParticleChildIDsNumber"][:])); rid.append(f["ParticleIDs"][:])
            rm.append(f["BirthMassIMF_Msun"][:]); rmc.append(f["BirthMass"][:]); ror.append(f["MetalOrigin"][:])
    rk = np.concatenate(rk) if rk else np.zeros(0, np.uint64); rid = np.concatenate(rid) if rid else np.zeros(0)
    rm = np.concatenate(rm) if rm else np.zeros(0); rmc = np.concatenate(rmc) if rmc else np.zeros(0)
    ror = np.concatenate(ror) if ror else np.zeros((0, nl))
    bar("stars formed", rk.size > 0, "%d records" % rk.size)
    bar("no record twice", np.unique(rk).size == rk.size)
    with h5py.File(snaps[-1], "r") as f:
        s = f["PartType4"] if "PartType4" in f else None
        sk = keys(s["ParticleIDs"][:], s["ParticleChildIDsNumber"][:]) if s is not None else np.zeros(0, np.uint64)
        sm = s["Masses"][:] if s is not None else np.zeros(0)
        sbo = s["BirthMetalOrigin"][:] if (s is not None and "BirthMetalOrigin" in s) else None
        g = f["PartType0"]; gm = g["Masses"][:].astype(np.float64); mo = g["MetalOrigin"][:].astype(np.float64)
    live = sm > 0
    bar("record keys = stars with mass in the final snapshot", np.array_equal(np.sort(rk), np.sort(sk[live])),
        "%d records, %d stars with mass, %d placeholders" % (rk.size, np.count_nonzero(live), np.count_nonzero(~live)))
    # SFinfo also lists stars formed after the last output (pending records, in the restart files): every record must match
    # one SFinfo row (ID, IMF mass to 4 decimals); every unmatched row must be at or after the last output's time
    sf = np.loadtxt(os.path.join(out, "SFinfo.txt"), comments="#", ndmin=2)
    with h5py.File(snaps[-1], "r") as f:
        t_last = float(f["Header"].attrs["Time"])
    pool = {}
    for r_ in range(sf.shape[0]):
        pool.setdefault((int(sf[r_, 4]), round(float(sf[r_, 5]), 4)), []).append(r_)
    unmatched_rec = 0; used = []
    for i_, m_ in zip(np.asarray(rid, np.int64).tolist(), np.round(rm, 4).tolist()):
        lst = pool.get((i_, m_), [])
        if lst:
            used.append(lst.pop(0))
        else:
            unmatched_rec += 1
    rest = sorted(set(range(sf.shape[0])) - set(used))
    late = all(sf[r_, 0] >= t_last - 5e-7 for r_ in rest)
    bar("every record is an SFinfo star (ID, IMF mass)", unmatched_rec == 0, "%d SFinfo rows, %d records, %d records unmatched" % (sf.shape[0], len(rid), unmatched_rec))
    bar("SFinfo stars without record formed after the last output", late, "%d such rows, times %s, last output t = %g" % (len(rest), sorted(set(sf[rest, 0].tolist())), t_last))
    macc = sf[used, 6].sum(); mrec = rmc.sum() * 1.0e10
    bar("collected mass equals SFinfo.txt (matched rows)", abs(macc - mrec) <= 5e-5 * max(len(used), 1), "SFinfo %.6f Msun, records %.6f Msun" % (macc, mrec))
    if sbo is not None:
        order = np.argsort(sk); pos = np.searchsorted(sk[order], rk); idx = order[np.minimum(pos, sk.size - 1)]
        ok = np.array_equal(sbo[idx], ror.astype(np.float32))
        bar("BirthMetalOrigin of each star = its record (float32)", ok and sbo.shape[1] == nl)
    else:
        bar("BirthMetalOrigin block present", False)
    rows = [l.split() for l in open(os.path.join(out, "mass_balance_origin.txt")) if l.strip() and not l.startswith("#")]
    worst = max(max(abs(float(x)) for x in r[5:5 + nl]) for r in rows)
    n_above = max(float(r[5 + 2 * nl]) for r in rows); n_neg = max(float(r[6 + 2 * nl]) for r in rows)
    bar("origin ledger closes, all slots", worst <= 1e-12, "%d rows, worst |dL|/S %.3e" % (len(rows), worst))
    bar("no cell above Z, none below zero", n_above == 0 and n_neg == 0, "above %g, below zero %g" % (n_above, n_neg))
    tot = (gm[:, None] * mo).sum(0)
    print("gas mass by slot [code]: " + " ".join("%.4e" % x for x in tot))
    bar("gas holds recycled mass (slot 8)", tot[8] > 0)
    rec = mo[:, 8:]
    mono = np.all(rec[:, :-1] >= rec[:, 1:] - 1e-6) if rec.shape[1] > 1 else True
    bar("recycled fractions in [0, 1] and non-increasing with generation", np.all(rec >= -1e-6) and np.all(rec[:, 0] <= 1 + 1e-6) and mono,
        "max rec1 %.6f" % rec[:, 0].max())


def roundtrip(a, b):
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        print("times: %r -> %r" % (float(fa["Header"].attrs["Time"]), float(fb["Header"].attrs["Time"])))
        for t, names in ((0, ("ParticleIDs", "ParticleChildIDsNumber", "Masses", "Metallicity", "MetalOrigin")), (4, ("ParticleIDs", "ParticleChildIDsNumber", "Masses", "BirthMetalOrigin"))):
            g = "PartType%d/" % t
            oa = np.argsort(keys(fa[g + "ParticleIDs"][:], fa[g + "ParticleChildIDsNumber"][:]), kind="stable")
            ob = np.argsort(keys(fb[g + "ParticleIDs"][:], fb[g + "ParticleChildIDsNumber"][:]), kind="stable")
            for n in names:
                p = g + n
                ok = p in fa and p in fb and np.array_equal(fa[p][()][oa], fb[p][()][ob])
                info = ""
                if not ok and p in fa and p in fb:
                    x = fa[p][()][oa].astype(np.float64); y = fb[p][()][ob].astype(np.float64)
                    dif = (x != y).reshape(x.shape[0], -1).any(1)
                    info = "%d of %d rows differ, max |diff| %.3e, totals %s -> %s" % (dif.sum(), dif.size, np.abs(x - y).max(), np.round(x.reshape(x.shape[0], -1).sum(0), 8)[:12].tolist(), np.round(y.reshape(y.shape[0], -1).sum(0), 8)[:12].tolist())
                bar("round trip %s (paired by key)" % p, ok, info)


if __name__ == "__main__":
    {"same": same, "run": run, "roundtrip": roundtrip}[sys.argv[1]](*sys.argv[2:])
    print("RESULT %s (%d failures: %s)" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
    sys.exit(1 if FAILS else 0)
