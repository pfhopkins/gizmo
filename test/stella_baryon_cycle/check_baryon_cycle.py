#!/usr/bin/env python3
"""Checks of the baryon-cycle flags (GALSF_SINGLE_STARS_BIRTH_RECORDS, GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS) on a run with
star formation and feedback. The origin labels are the Metallicity columns keyed -4, -5, ... (Header Metals_Atomic_Number_Or_Key),
in gas and stars alike; the stars' columns are the labels they inherited at birth. The SN ejecta-cell modes read the ORIGINSPAWN
lines that TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS prints to stdout.
  same OUT_A OUT_B            : every snapshot dataset and header attribute identical (flags-off twin)
  run OUT NSLOTS              : run with GALSF_SINGLE_STARS_BIRTH_RECORDS and GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
  roundtrip SNAP CONVERTED [nolabels] : Metallicity (labels included), Masses, keys of gas and stars bitwise equal
  ledger OUT [SLOT ...]       : origin ledger over all slots, bounds per cell; the listed slots hold gas mass at the end
  spawn OUT LOG               : SN ejecta cells (ORIGINSPAWN lines): slots from the star's birth labels; star labels = record = snapshot
  restart OUT_A OUT_B T_STOP T_PREV : records of a run continued from restart files at T_STOP against the uninterrupted run
  replay OUT_B OUT_C          : a continuation replayed from the same restart files: no record twice, records = stars
  recycle OUT                 : a second recycling generation in the gas, formed through stars that formed from recycled gas
  ejecta OUT LOG              : SN ejecta-cell records (SNEjectaCells) against the ORIGINSPAWN lines of the run
  diffuse OUT SNAP0           : own flux of the recycled fractions from a sharp step (label_snapshot.py recycled-step): bounds exact
  records_same OUT_A OUT_B [info] : all birth records of two runs identical (info: printed, not a bar)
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


def label_cols(f):
    """columns of the origin labels in Metallicity (keys -4, -5, ... in Header Metals_Atomic_Number_Or_Key)"""
    key = np.asarray(f["Header"].attrs["Metals_Atomic_Number_Or_Key"]).ravel(); i0 = int(np.flatnonzero(key == -4)[0]); n = 0
    while i0 + n < key.size and key[i0 + n] == -4 - n:
        n += 1
    return slice(i0, i0 + n)


def labels(f, t):
    """origin labels of particle type t (gas: the cells' labels; stars: the labels inherited at birth)"""
    return f["PartType%d/Metallicity" % t][:, label_cols(f)]


def births(out):
    """single_star_births.txt rows of drawn stars that got their gas: time, ID, IMF mass [Msun], collected mass [Msun]"""
    sf = np.loadtxt(os.path.join(out, "single_star_births.txt"), comments="#", ndmin=2)
    sf = sf[sf[:, 8] == 1]
    return sf[:, [0, 1, 4, 5]]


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
        sbo = labels(f, 4) if s is not None else None
        g = f["PartType0"]; gm = g["Masses"][:].astype(np.float64); mo = labels(f, 0).astype(np.float64)
    live = sm > 0
    bar("record keys = stars with mass in the final snapshot", np.array_equal(np.sort(rk), np.sort(sk[live])),
        "%d records, %d stars with mass, %d placeholders" % (rk.size, np.count_nonzero(live), np.count_nonzero(~live)))
    # the birth log also lists stars formed after the last output (pending records, in the restart files): every record must match
    # one row (ID, IMF mass to 4 decimals); every unmatched row must be at or after the last output's time
    sf = births(out)
    with h5py.File(snaps[-1], "r") as f:
        t_last = float(f["Header"].attrs["Time"])
    pool = {}
    for r_ in range(sf.shape[0]):
        pool.setdefault((int(sf[r_, 1]), round(float(sf[r_, 2]), 4)), []).append(r_)
    unmatched_rec = 0; used = []
    for i_, m_ in zip(np.asarray(rid, np.int64).tolist(), np.round(rm, 4).tolist()):
        lst = pool.get((i_, m_), [])
        if lst:
            used.append(lst.pop(0))
        else:
            unmatched_rec += 1
    rest = sorted(set(range(sf.shape[0])) - set(used))
    late = all(sf[r_, 0] >= t_last - 5e-7 for r_ in rest)
    bar("every record is a star of single_star_births.txt (ID, IMF mass)", unmatched_rec == 0, "%d rows, %d records, %d records unmatched" % (sf.shape[0], len(rid), unmatched_rec))
    bar("logged stars without record formed after the last output", late, "%d such rows, times %s, last output t = %g" % (len(rest), sorted(set(sf[rest, 0].tolist())), t_last))
    macc = sf[used, 3].sum(); mrec = rmc.sum() * 1.0e10
    bar("collected mass equals single_star_births.txt (matched rows)", abs(macc - mrec) <= 5e-5 * max(len(used), 1), "log %.6f Msun, records %.6f Msun" % (macc, mrec))
    if sbo is not None:
        order = np.argsort(sk); pos = np.searchsorted(sk[order], rk); idx = order[np.minimum(pos, sk.size - 1)]
        ok = np.array_equal(sbo[idx], ror.astype(sbo.dtype))
        bar("label columns of each star = its record (output precision)", ok and sbo.shape[1] == nl)
    else:
        bar("star block present", False)
    rows = [l.split() for l in open(os.path.join(out, "mass_balance_origin.txt")) if l.strip() and not l.startswith("#")]
    worst = max(max(abs(float(x)) for x in r[5:5 + nl]) for r in rows)
    n_above = max(float(r[5 + 2 * nl]) for r in rows); n_neg = max(float(r[6 + 2 * nl]) for r in rows)
    bar("origin ledger closes, all slots", worst <= 1e-12, "%d rows, worst |dL|/S %.3e" % (len(rows), worst))
    bar("no cell above Z, none below zero", n_above == 0 and n_neg == 0, "above %g, below zero %g" % (n_above, n_neg))
    incode_counts(ledger_rows(out))
    tot = (gm[:, None] * mo).sum(0)
    print("gas mass by slot [code]: " + " ".join("%.4e" % x for x in tot))
    bar("gas holds recycled mass (slot 8)", tot[8] > 0)
    rec = mo[:, 8:]
    mono = np.all(rec[:, :-1] >= rec[:, 1:] - 1e-6) if rec.shape[1] > 1 else True
    bar("recycled fractions in [0, 1] and non-increasing with generation", np.all(rec >= -1e-6) and np.all(rec[:, 0] <= 1 + 1e-6) and mono,
        "max rec1 %.6f" % rec[:, 0].max())


def roundtrip(a, b, stars="labels"):
    """stars: 'labels' (their Metallicity with the label columns compared too) or 'nolabels' (flags-off build)."""
    star_names = ("ParticleIDs", "ParticleChildIDsNumber", "Masses") + (("Metallicity",) if stars == "labels" else ())
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        print("times: %r -> %r" % (float(fa["Header"].attrs["Time"]), float(fb["Header"].attrs["Time"])))
        bar("star block present", "PartType4" in fa and "PartType4" in fb)
        for t, names in ((0, ("ParticleIDs", "ParticleChildIDsNumber", "Masses", "Metallicity")), (4, star_names)):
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


def ledger_rows(out):
    """mass_balance_origin.txt rows: (dL/S by slot, gas by slot, cells above Z, cells below zero, cells with fresh yields above Z,
    cells with recycled fractions out of order or outside [0, 1]; the last two -1 where the build does not write them)."""
    rows = []
    for l in open(os.path.join(out, "mass_balance_origin.txt")):
        if not l.strip() or l.startswith("#"):
            continue
        r = l.split(); nl = (len(r) - 8) // 3; f = [float(x) for x in r[5:]]
        ex = (f[3 * nl + 3], f[3 * nl + 4]) if len(f) == 3 * nl + 5 else (-1.0, -1.0)
        rows.append((f[:nl], f[nl:2 * nl], f[2 * nl], f[2 * nl + 1]) + ex)
    return rows


def incode_counts(rows):
    """in-code counts of cells with fresh yields above Z and with recycled fractions out of order"""
    if rows and rows[0][4] >= 0:
        bar("in-code ledger: no cell with fresh yields above Z, none with recycled fractions out of order (every row)",
            max(r[4] for r in rows) == 0 and max(r[5] for r in rows) == 0, "fresh %g, recycled %g" % (max(r[4] for r in rows), max(r[5] for r in rows)))
    else:
        bar("in-code ledger counts written", False)


def last_snapshot(out):
    return sorted(glob.glob(os.path.join(out, "snapshot_[0-9]*.hdf5")))[-1]


def ledger(out, *need):
    rows = ledger_rows(out)
    bar("ledger rows", len(rows) > 0 and len(rows[0][0]) > 4, "%d rows, %d slots" % (len(rows), len(rows[0][0]) if rows else 0))
    if not rows:
        return
    worst = max(max(abs(x) for x in r[0]) for r in rows)
    bar("origin ledger closes, all slots (<= 1e-12)", worst <= 1e-12, "worst |dL|/S %.3e" % worst)
    bar("no cell above Z, none below zero", max(r[2] for r in rows) == 0 and max(r[3] for r in rows) == 0)
    incode_counts(rows)
    with h5py.File(last_snapshot(out), "r") as f:
        g = f["PartType0"]; m = g["Masses"][:].astype(np.float64); mo = labels(f, 0).astype(np.float64); z = g["Metallicity"][:, 0].astype(np.float64)
    tot = (m[:, None] * mo).sum(0)
    print("final gas mass by slot [code]: " + " ".join("%.4e" % x for x in tot))
    fr = mo[:, 4:8].sum(1)
    bar("fresh yields per cell <= Z (float32: 1e-6)", np.all(fr <= z * (1 + 1e-6) + 1e-12), "max (sum 4-7) / Z %.6f" % np.max(np.where(z > 0, fr / np.maximum(z, 1e-300), 0)))
    rec = mo[:, 8:]
    mono = np.all(rec[:, :-1] >= rec[:, 1:] - 1e-6) if rec.shape[1] > 1 else True
    bar("recycled fractions in [0, 1], non-increasing with generation", np.all(rec >= -1e-6) and np.all(rec[:, 0] <= 1 + 1e-6) and mono)
    for k in need:
        bar("slot %s holds gas mass" % k, tot[int(k)] > 0, "%.4e" % tot[int(k)])


def load_records(out):
    """All birth records of a run (every birth_records_NNN.hdf5), dataset name -> array, plus the file of each record."""
    cols, src = {}, []
    for fn in sorted(glob.glob(os.path.join(out, "birth_records_*.hdf5"))):
        with h5py.File(fn, "r") as f:
            n = int(f.attrs["NumRecords"])
            for k in f.keys():
                if isinstance(f[k], h5py.Dataset):  # group SNEjectaCells: mode ejecta
                    cols.setdefault(k, []).append(f[k][()])
            src += [os.path.basename(fn)] * n
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    cols["key"] = keys(cols["ParticleIDs"], cols["ParticleChildIDsNumber"]) if cols else np.zeros(0, np.uint64)
    return cols, np.array(src)


def spawn(out, log):
    lines = [l.split() for l in open(log) if l.startswith("ORIGINSPAWN ")]
    bar("SN ejecta cells made", len(lines) > 0, "%d" % len(lines))
    rec, _ = load_records(out)
    with h5py.File(last_snapshot(out), "r") as f:
        s = f["PartType4"]; sk = keys(s["ParticleIDs"][:], s["ParticleChildIDsNumber"][:]); sbo = labels(f, 4)
    for l in lines:
        kv = dict(x.split("=") for x in l[1:5]); i0 = l.index("star"); i1 = l.index("cell")
        star = np.array([float(x) for x in l[i0 + 1:i1]]); cell = np.array([float(x) for x in l[i1 + 1:]]); nl = star.size
        zb, z = float(kv["z_birth"]), float(kv["z_cell"]); key = keys([int(kv["star"])], [int(kv["child"])])[0]
        bar("star %s: birth labels all above zero (the test is not trivial)" % key, np.all(star > 0), str(star.tolist()))
        ret = min(z, zb); s_ = ret / zb if zb > 0 else 0.0; fresh = max(z - ret, 0.0)
        want = np.zeros(nl); want[0] = z
        for k in range(4, 8):
            want[k] = s_ * star[k] + (fresh if k == 4 else 0.0)
        want[8] = 1.0; want[9:] = star[8:nl - 1]
        dev = np.abs(cell - want) / np.maximum(np.abs(want), 1e-300)
        bar("star %s: ejecta cell slots = star's labels by hand (1e-14)" % key, np.all(np.where(want == 0, cell == 0, dev <= 1e-14)) and fresh > 0,
            "worst rel %.3e, fresh %.4e" % (np.max(np.where(want == 0, 0, dev)), fresh))
        j = np.nonzero(rec["key"] == key)[0] if "MetalOrigin" in rec else []
        bar("star %s: labels = its birth record (exact)" % key, len(j) == 1 and np.array_equal(rec["MetalOrigin"][j[0]], star))
        js = np.nonzero(sk == key)[0]
        bar("star %s: labels = its label columns in the final snapshot (output precision)" % key, len(js) == 1 and np.array_equal(sbo[js[0]], star.astype(sbo.dtype)))
    ledger(out, 4)


def records_equal(ra, rb, sel_a=None, sel_b=None):
    """Same records (paired by key), every dataset equal; returns (equal, number compared, differing datasets)."""
    ia = np.arange(ra["key"].size) if sel_a is None else sel_a; ib = np.arange(rb["key"].size) if sel_b is None else sel_b
    oa = ia[np.argsort(ra["key"][ia], kind="stable")]; ob = ib[np.argsort(rb["key"][ib], kind="stable")]
    if oa.size != ob.size or not np.array_equal(ra["key"][oa], rb["key"][ob]):
        return False, oa.size, ["key sets differ (%d / %d)" % (oa.size, ob.size)]
    bad = [k for k in ra if k != "key" and (k not in rb or not np.array_equal(ra[k][oa], rb[k][ob]))]
    return not bad, oa.size, bad


def restart(outA, outB, t_stop, t_prev):
    t_stop, t_prev = float(t_stop), float(t_prev)
    ra, _ = load_records(outA); rb, srcb = load_records(outB)
    pend = np.nonzero((rb["FormationTime"] > t_prev) & (rb["FormationTime"] <= t_stop))[0]
    bar("restart files carried pending records", pend.size > 0, "%d records formed after the output at %g and before the stop at %g" % (pend.size, t_prev, t_stop))
    early_same = True
    for fa in sorted(glob.glob(os.path.join(outA, "snapshot_[0-9]*.hdf5"))):
        with h5py.File(fa, "r") as f:
            t = float(f["Header"].attrs["Time"])
        fb = os.path.join(outB, os.path.basename(fa))
        if t <= t_stop:
            with h5py.File(fa, "r") as x, h5py.File(fb, "r") as y:
                for g in ("PartType0", "PartType4"):
                    if g in x:
                        for d in x[g]:
                            early_same = early_same and g in y and d in y[g] and np.array_equal(x[g][d][()], y[g][d][()], equal_nan=True)
    print("snapshots up to the stop identical in both runs: %s" % early_same)
    if not early_same:
        bar("records before the stop = uninterrupted run (NOT PROVEN: runs differ before the stop)", False)
    else:
        ok, n, bad = records_equal(ra, rb, np.nonzero(ra["FormationTime"] <= t_stop)[0], np.nonzero(rb["FormationTime"] <= t_stop)[0])
        bar("records formed up to the stop = uninterrupted run, every field", ok, "%d records, differing %s" % (n, bad))
    later = np.nonzero(rb["FormationTime"] > t_stop)[0]
    ok, n, bad = records_equal(ra, rb, np.nonzero(ra["FormationTime"] > t_stop)[0], later)
    print("INFO records formed after the stop identical to the uninterrupted run: %s (%d, %s)" % (ok, n, bad[:4]))


def stars_with_mass(out):
    with h5py.File(last_snapshot(out), "r") as f:
        s = f["PartType4"]; sk = keys(s["ParticleIDs"][:], s["ParticleChildIDsNumber"][:]); sm = s["Masses"][:]
    return np.sort(sk[sm > 0])


def replay(outB, outC):
    rc, srcc = load_records(outC)
    nsn = len(glob.glob(os.path.join(outC, "snapshot_[0-9]*.hdf5"))); nbr = len(glob.glob(os.path.join(outC, "birth_records_*.hdf5")))
    bar("one record file per snapshot", nsn == nbr and nsn > 0, "%d / %d" % (nbr, nsn))
    bar("no record twice after the replay", np.unique(rc["key"]).size == rc["key"].size, "%d records" % rc["key"].size)
    bar("record keys = stars with mass in the final snapshot", np.array_equal(np.sort(rc["key"]), stars_with_mass(outC)))
    rb, _ = load_records(outB)
    with h5py.File(last_snapshot(outB), "r") as x, h5py.File(last_snapshot(outC), "r") as y:
        same = all(np.array_equal(x[g][d][()], y[g][d][()], equal_nan=True) for g in ("PartType0", "PartType4") for d in x[g]) and \
            os.path.basename(last_snapshot(outB)) == os.path.basename(last_snapshot(outC))
    if same:
        ok, n, bad = records_equal(rb, rc)
        bar("replayed records = first continuation's (same final snapshot)", ok, "%d records, differing %s" % (n, bad))
    else:
        bar("replayed records = first continuation's (NOT PROVEN: the final snapshots differ)", False)


def recycle(out):
    rec, _ = load_records(out)
    n2 = int(np.count_nonzero(rec["MetalOrigin"][:, 8] > 0)) if "MetalOrigin" in rec else 0
    bar("stars formed from recycled gas (record slot 8 > 0)", n2 > 0, "%d of %d stars, largest birth rec1 %.3e" % (n2, rec["key"].size if "MetalOrigin" in rec else 0, rec["MetalOrigin"][:, 8].max() if "MetalOrigin" in rec else 0))
    ledger(out, 8, 9)


def n_between(out):
    """cells of the last snapshot with F_1 more than 1e-6 from the seeded values 0, 0.5, 1"""
    with h5py.File(last_snapshot(out), "r") as f:
        r1 = labels(f, 0)[:, 8].astype(np.float64)
    return int(np.count_nonzero((np.abs(r1) > 1e-6) & (np.abs(r1 - 0.5) > 1e-6) & (np.abs(r1 - 1) > 1e-6))), r1.size


def diffuse(out, snap0, control=None):
    """Recycled fractions move by their own bounded flux. From a sharp step every snapshot keeps 0 <= F_g <= 1 and
    F_1 >= F_2 >= F_3 exactly (float32 rounding is monotone), the ledger closes, the in-code counts stay zero, and the flux is
    exercised: cells with F_1 strictly between the seeded values 0, 0.5, 1; with CONTROL (the same run with
    TurbDiffusionCoefficient 0) at least 10 more such cells than there, so star formation, feedback and merge/split are not counted."""
    if not glob.glob(os.path.join(out, "snapshot_[0-9]*.hdf5")):
        bar("snapshots present", False); return
    if control is not None:
        n, _ = n_between(out); nc, _ = n_between(control)
        bar("own flux exercised: >= 10 more cells with F_1 between the seeded values than without diffusion", n - nc >= 10, "%d with, %d without" % (n, nc))
    rows = ledger_rows(out)
    worst = max(max(abs(x) for x in r[0]) for r in rows) if rows else 1
    bar("origin ledger closes, all slots (<= 1e-12)", worst <= 1e-12, "%d rows, worst |dL|/S %.3e" % (len(rows), worst))
    bar("no cell above Z, none below zero", bool(rows) and max(r[2] for r in rows) == 0 and max(r[3] for r in rows) == 0)
    incode_counts(rows)
    snaps = sorted(glob.glob(os.path.join(out, "snapshot_[0-9]*.hdf5")))
    bad = []
    for fn in snaps:
        with h5py.File(fn, "r") as f:
            r = labels(f, 0)[:, 8:]
        if not (np.all(r >= 0) and np.all(r <= 1) and np.all(r[:, :-1] >= r[:, 1:])):
            bad.append(os.path.basename(fn))
    bar("every snapshot: 0 <= F_g <= 1, F_1 >= F_2 >= ... exactly", len(snaps) > 1 and not bad, "%d snapshots, failing %s" % (len(snaps), bad))
    with h5py.File(snap0, "r") as f:
        r0 = labels(f, 0)[:, 8].astype(np.float64)
    with h5py.File(snaps[-1], "r") as f:
        r1 = labels(f, 0)[:, 8].astype(np.float64)
    mid = (np.abs(r1) > 1e-6) & (np.abs(r1 - 0.5) > 1e-6) & (np.abs(r1 - 1) > 1e-6)
    bar("own flux exercised: >= 10 cells with F_1 between the seeded values", np.count_nonzero(mid) >= 10,
        "%d of %d cells; seeded: %d at 1, %d at 0.5" % (np.count_nonzero(mid), r1.size, np.count_nonzero(r0 == 1), np.count_nonzero(r0 == 0.5)))


def ejecta(out, log):
    """Every SN ejecta cell spawned (ORIGINSPAWN line) has one SNEjectaCells record with its star's key, a mass > 0 and a
    cell key that is not a star key; the cell keys are unique."""
    sp = [l.split() for l in open(log) if l.startswith("ORIGINSPAWN ")]
    star_sp = sorted((int(r[1].split("=")[1]), int(r[2].split("=")[1])) for r in sp)
    ck, sk, m = [], [], []
    for fn in sorted(glob.glob(os.path.join(out, "birth_records_[0-9][0-9][0-9].hdf5"))):
        with h5py.File(fn, "r") as f:
            if "SNEjectaCells" not in f:
                continue
            g = f["SNEjectaCells"]
            ck += list(zip(g["ParticleIDs"][:].tolist(), g["ParticleChildIDsNumber"][:].tolist()))
            sk += list(zip(g["StarIDs"][:].tolist(), g["StarChildIDsNumber"][:].tolist())); m += g["Mass"][:].tolist()
    bar("ejecta-cell records = spawned cells", len(sp) > 0 and len(ck) == len(sp), "%d records, %d ORIGINSPAWN lines" % (len(ck), len(sp)))
    bar("record star keys = the spawning stars", sorted(sk) == star_sp)
    bar("record masses > 0, cell keys unique and not star keys", all(x > 0 for x in m) and len(set(ck)) == len(ck) and not (set(ck) & set(sk)))


def records_same(a, b, mode="bar"):
    ok, n, bad = records_equal(load_records(a)[0], load_records(b)[0])
    if mode == "info":
        print("INFO birth records identical: %s (%d records, differing %s)" % (ok, n, bad[:6]))
    else:
        bar("birth records identical", ok, "%d records, differing %s" % (n, bad[:6]))


if __name__ == "__main__":
    {"same": same, "run": run, "roundtrip": roundtrip, "ledger": ledger, "spawn": spawn, "restart": restart, "replay": replay,
     "recycle": recycle, "diffuse": diffuse, "ejecta": ejecta, "records_same": records_same}[sys.argv[1]](*sys.argv[2:])
    print("RESULT %s (%d failures: %s)" % ("PASS" if not FAILS else "FAIL", len(FAILS), FAILS))
    sys.exit(1 if FAILS else 0)
