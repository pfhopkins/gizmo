"""Independent check of SUBCLOUD output (h5py and numpy only; no code of the finder).

  subcloud_check.py structure <outdir> <num>
      subcloud_tab_NNN.hdf5 alone: counts and offsets, no member twice, minimum size from /Parameters, CloudMass from
      ParticleMass, star lists, and the link files of this number if present (numbers valid, chains consistent,
      shared masses within the cloud masses).
  subcloud_check.py snapshot <outdir> <num> <snapshot.hdf5>
      the above plus, against the snapshot by key (ID, child): every member is a gas cell that passes the selection
      recomputed from Density, SGChemTracAbund with the header's parameters; CloudMass, CloudMassH2, mean density and
      metallicity recomputed; the number of selected cells of the whole volume; every star of /Stars is a star;
      host subhalo and its most-bound key from fof_subhalo_tab_NNN.hdf5 of the same directory; clusters inside from
      subcluster_tab_NNN.hdf5. Prints the cloud table.
  subcloud_check.py same <fileA> <fileB>
      every dataset and attribute identical.
  subcloud_check.py close <fileA> <fileB> <rtol>
      the same objects; integers and strings identical, floating-point values within rtol (on-the-fly against snapshot run).
Exit 0 only if every check passes.
"""
import sys
from os.path import join, exists

import h5py
import numpy as np

PROTONMASS = 1.6726e-24
NFAIL = 0


def check(ok, what):
    global NFAIL
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        NFAIL += 1
    return ok


def tab(outdir, num, name):
    return join(outdir, "groups_%03d" % num, "%s_%03d.hdf5" % (name, num))


def pack(ids, child):
    ids = np.asarray(ids, dtype=np.uint64); child = np.asarray(child, dtype=np.uint64)
    if ids.size and (ids.max() >= 2**32 or child.max() >= 2**32):
        raise SystemExit("keys do not fit 32 + 32 bits")
    return (ids << np.uint64(32)) | child


def structure(outdir, num):
    f = h5py.File(tab(outdir, num, "subcloud_tab"), "r")
    hd, par, cl = dict(f["Header"].attrs), dict(f["Parameters"].attrs), f["Cloud"]
    n = int(hd["Nclouds_Total"]); ln = cl["CloudLen"][:]; off = cl["CloudOffset"][:]
    ids = f["IDs/ParticleIDs"][:]; ch = f["IDs/ParticleChildIDsNumber"][:]; pm = f["IDs/ParticleMass"][:]
    check(all(cl[k].shape[0] == n for k in cl), "every /Cloud dataset has Nclouds_Total = %d rows" % n)
    check(int(hd["Nmembers_Total"]) == ln.sum() == ids.size == ch.size == pm.size == f["IDs/ParticleIDGenerationNumber"].size, "sum CloudLen = Nmembers_Total = length of /IDs = %d" % ids.size)
    check(np.array_equal(off, np.concatenate(([0], np.cumsum(ln)[:-1])) if n else off), "CloudOffset = exclusive prefix sum of CloudLen")
    keys = pack(ids, ch)
    check(np.unique(keys).size == keys.size, "no member key twice")
    mass = cl["CloudMass"][:]
    msum = np.array([pm[o:o + l].sum() for o, l in zip(off, ln)])
    check(n == 0 or np.max(np.abs(msum / mass - 1)) < 1e-12, "CloudMass = sum of ParticleMass (1e-12)")
    check(n == 0 or (ln.min() >= par["MinCells"] and mass.min() >= par["MinMass"]), "every cloud has at least MinCells = %g cells and MinMass = %g" % (par["MinCells"], par["MinMass"]))
    ns = cl["CloudNstars"][:]; so = cl["CloudStarOffset"][:]; sid = f["Stars/ParticleIDs"][:]
    check(ns.sum() == sid.size == int(hd["Nstars_Total"]) and np.array_equal(so, np.concatenate(([0], np.cumsum(ns)[:-1])) if n else so), "star lists: counts and offsets consistent (%d stars)" % sid.size)
    skeys = pack(sid, f["Stars/ParticleChildIDsNumber"][:])
    check(np.unique(skeys).size == skeys.size, "no star in two clouds")
    cc = f["Clusters/ClusterCloudNr"][:]
    check(np.all((cc >= -1) & (cc < max(n, 1))) and (n == 0 or np.array_equal(np.bincount(cc[cc >= 0], minlength=n), cl["CloudNclusters"][:])), "ClusterCloudNr valid, CloudNclusters = number of clusters pointing at the cloud")
    e = cl["CloudEnergyKinetic"][:] + cl["CloudEnergyThermal"][:] + cl["CloudEnergyPotential"][:]
    check(np.array_equal(cl["CloudBoundFlag"][:] == 1, e < 0) and np.all(cl["CloudEnergyPotential"][:] <= 0), "bound flag = (kinetic + thermal + potential < 0)")
    prev = cl["CloudPrevNr"][:]
    pname = tab(outdir, num, "subcloud_prog")
    if exists(pname):
        p = h5py.File(pname, "r"); pn = int(p["Header"].attrs["ProgenitorCatalogueNumber"])
        d = h5py.File(tab(outdir, pn, "subcloud_desc"), "r"); q = h5py.File(tab(outdir, pn, "subcloud_tab"), "r")
        npv = int(q["Header"].attrs["Nclouds_Total"]); mprev = q["Cloud/CloudMass"][:]
        prog, fprog, ndesc, ps = (p["Cloud/" + k][:] for k in ("ProgCloudNr", "FirstProgCloudNr", "NextDescCloudNr", "ProgSharedMass"))
        desc, fdesc, nprog, ds = (d["Cloud/" + k][:] for k in ("DescCloudNr", "FirstDescCloudNr", "NextProgCloudNr", "DescSharedMass"))
        check(int(d["Header"].attrs["DescendantCatalogueNumber"]) == num and prog.size == n and desc.size == npv, "link files %03d -> %03d: sizes match the two catalogues (%d previous, %d current)" % (pn, num, npv, n))
        check(np.all((prog >= -1) & (prog < max(npv, 1))) and np.all((desc >= -1) & (desc < max(n, 1))) and np.array_equal(prog, prev), "ProgCloudNr and DescCloudNr are valid numbers or -1; CloudPrevNr = ProgCloudNr")
        ok = True
        for c in range(n):   # FirstProg / NextProg visits exactly the previous clouds whose descendant is c, in increasing number
            chain = []; x = fprog[c]
            while x >= 0 and len(chain) <= npv:
                chain.append(x); x = nprog[x]
            ok = ok and chain == list(np.nonzero(desc == c)[0])
        for x in range(npv):
            chain = []; c = fdesc[x]
            while c >= 0 and len(chain) <= n:
                chain.append(c); c = ndesc[c]
            ok = ok and chain == list(np.nonzero(prog == x)[0])
        check(ok, "FirstProg / NextProg and FirstDesc / NextDesc chains list exactly the linked clouds")
        fmin = float(p["Header"].attrs["MinSharedFraction"]); tol = 1 + 1e-12
        okp = all(ps[c] > 0 and ps[c] <= tol * min(mass[c], mprev[prog[c]]) and ps[c] * tol >= fmin * min(mass[c], mprev[prog[c]]) for c in range(n) if prog[c] >= 0)
        okd = all(ds[x] > 0 and ds[x] <= tol * min(mprev[x], mass[desc[x]]) and ds[x] * tol >= fmin * min(mprev[x], mass[desc[x]]) for x in range(npv) if desc[x] >= 0)
        check(okp and okd, "shared mass of every link is positive, at most the smaller cloud's mass and at least MinSharedFraction of it")
        check(np.all(d["Cloud/GasMassSurviving"][:] <= mprev * tol) and np.all(d["Cloud/StellarMassFormed"][:] >= 0), "GasMassSurviving <= previous cloud mass; StellarMassFormed >= 0")
        print("     links %03d -> %03d: %d of %d previous clouds have a descendant, %d of %d current clouds a progenitor, main branch kept %d; stellar mass formed %g" % (
            pn, num, (desc >= 0).sum(), npv, (prog >= 0).sum(), n, sum(1 for x in range(npv) if desc[x] >= 0 and prog[desc[x]] == x), d["Cloud/StellarMassFormed"][:].sum()))
    else:
        check(np.all(prev == -1) and hd["PreviousCatalogue"] in (b"", ""), "no link file: no cloud has a progenitor")
    return f, keys


def snapshot(outdir, num, snapname):
    f, keys = structure(outdir, num)
    hd, par, cl = dict(f["Header"].attrs), dict(f["Parameters"].attrs), f["Cloud"]
    n = int(hd["Nclouds_Total"]); ln = cl["CloudLen"][:]; off = cl["CloudOffset"][:]; xh = float(hd["HydrogenMassFraction"])
    s = h5py.File(snapname, "r"); sh = dict(s["Header"].attrs); g = s["PartType0"]
    como = int(sh.get("ComovingIntegrationOn", 1)); a = float(sh["Time"]) if como else 1.0; h = float(sh["HubbleParam"])   # non-cosmological: Time is a time, lengths physical
    # GIZMO writes UnitLength_In_CGS / UnitMass_In_CGS with the 1/h already applied (file_io/io.cc); the fallbacks are per h
    ul = float(sh["UnitLength_In_CGS"]) if "UnitLength_In_CGS" in sh else 3.085678e21 / h
    um = float(sh["UnitMass_In_CGS"]) if "UnitMass_In_CGS" in sh else 1.989e43 / h
    check(abs(float(sh["Time"]) / float(hd["Time"]) - 1) < 1e-12, "catalogue and snapshot at the same time (Time = %.6f%s)" % (float(sh["Time"]), ", z = %.3f" % (1 / a - 1) if como else ", not comoving"))
    gk = pack(g["ParticleIDs"][:], g["ParticleChildIDsNumber"][:]); order = np.argsort(gk, kind="stable"); gks = gk[order]
    pos = np.searchsorted(gks, keys); pos[pos >= gks.size] = 0
    found = gks[pos] == keys
    check(bool(found.all()), "every member is a gas cell of the snapshot (%d of %d)" % (found.sum(), keys.size))
    nh_all = g["Density"][:].astype(np.float64) * um / ul ** 3 / a ** 3 * xh / PROTONMASS
    ab = next((g[x] for x in ("SGChemTracAbund", "ChemcoolTracAbund") if x in g), None); fh2_all = 2.0 * ab[:, 0].astype(np.float64) if ab is not None else np.zeros(g["Density"].shape[0])   # no SGChem: the finder sees f_H2 = 0
    tol = 1e-9
    sel = np.ones(nh_all.size, bool); near = np.zeros(nh_all.size, bool)
    if par["MinDensityNH"] > 0:
        sel &= nh_all >= par["MinDensityNH"]; near |= np.abs(nh_all / par["MinDensityNH"] - 1) < tol
    if par["MinH2Fraction"] > 0:
        sel &= fh2_all >= par["MinH2Fraction"]; near |= np.abs(fh2_all / par["MinH2Fraction"] - 1) < tol
    check(par["MaxTemperature"] == 0, "no temperature cut in use (the tool does not recompute T)")
    nsel = int(sel.sum()); nnear = int(near.sum()); mall = g["Masses"][:].astype(np.float64)
    check(abs(int(hd["Nselected_AllCells"]) - nsel) <= nnear, "selected cells of the whole volume: header %d, snapshot %d (%d within 1e-9 of a threshold)" % (hd["Nselected_AllCells"], nsel, nnear))
    check(abs(float(hd["MassSelected_AllCells"]) / max(mall[sel].sum(), 1e-300) - 1) < 1e-6 or nsel == 0, "mass of the selected cells of the whole volume: header %.6e, snapshot %.6e" % (hd["MassSelected_AllCells"], mall[sel].sum()))
    midx = order[pos[found]]
    check(bool((sel[midx] | near[midx]).all()), "every member passes the selection recomputed from the snapshot")
    m = mall[midx]; nh = nh_all[midx]; fh2 = fh2_all[midx]; z = g["Metallicity"][...].astype(np.float64); z = (z[:, 0] if z.ndim > 1 else z)[midx]
    pmass = f["IDs/ParticleMass"][:]
    check(n == 0 or np.max(np.abs(pmass[found] / m - 1)) < 1e-12, "ParticleMass = snapshot mass of the member")
    if n and found.all():
        cm = np.array([m[o:o + l].sum() for o, l in zip(off, ln)]); ch2 = np.array([(m[o:o + l] * xh * fh2[o:o + l]).sum() for o, l in zip(off, ln)])
        cnh = np.array([(m[o:o + l] * nh[o:o + l]).sum() for o, l in zip(off, ln)]) / cm; cz = np.array([(m[o:o + l] * z[o:o + l]).sum() for o, l in zip(off, ln)]) / cm
        check(np.max(np.abs(cm / cl["CloudMass"][:] - 1)) < 1e-6, "CloudMass recomputed from the snapshot (1e-6): max deviation %.1e" % np.max(np.abs(cm / cl["CloudMass"][:] - 1)))
        check(np.max(np.abs(ch2 - cl["CloudMassH2"][:]) / cm) < 1e-6, "CloudMassH2 recomputed (1e-6 of the cloud mass)")
        check(np.max(np.abs(cnh / cl["CloudDensityMean"][:] - 1)) < 1e-6 and np.max(np.abs(cz - cl["CloudMetallicityMean"][:])) < 1e-6 * max(cz.max(), 1e-30) + 1e-12, "CloudDensityMean and CloudMetallicityMean recomputed (1e-6)")
        check(all(np.all(np.diff(nh[o:o + l]) <= 1e-9 * nh[o:o + l][:-1]) for o, l in zip(off, ln)), "members are listed densest first")
        check(np.max(np.abs(np.array([nh[o] for o in off]) / cl["CloudDensityMax"][:] - 1)) < 1e-6, "CloudDensityMax = density of the first member")
    if "PartType4" in s and f["Stars/ParticleIDs"].size:
        sk = pack(s["PartType4/ParticleIDs"][:], s["PartType4/ParticleChildIDsNumber"][:])
        check(bool(np.isin(pack(f["Stars/ParticleIDs"][:], f["Stars/ParticleChildIDsNumber"][:]), sk).all()), "every star inside a cloud is a star of the snapshot")
    hname = tab(outdir, num, "fof_subhalo_tab")
    if exists(hname) and n:
        hf = h5py.File(hname, "r"); hk = pack(hf["IDs/PartType0/ParticleIDs"][:], hf["IDs/PartType0/ParticleChildIDsNumber"][:])
        so = hf["Subhalo/SubhaloOffsetType"][:, 0]; sl = hf["Subhalo/SubhaloLenType"][:, 0]; go = hf["Group/GroupOffsetType"][:, 0]; gl = hf["Group/GroupLenType"][:, 0]
        subof = np.full(hk.size, -1, np.int64); grof = np.full(hk.size, -1, np.int64)
        for i in np.nonzero(sl > 0)[0]:
            subof[so[i]:so[i] + sl[i]] = i
        for i in np.nonzero(gl > 0)[0]:
            grof[go[i]:go[i] + gl[i]] = i
        ho = np.argsort(hk, kind="stable"); hp = np.searchsorted(hk[ho], keys); hp[hp >= hk.size] = 0
        check(bool((hk[ho][hp] == keys).all()), "every member is a gas member of a FOF group of fof_subhalo_tab")
        msub = subof[ho][hp]; mgr = grof[ho][hp]; okh = True; okg = True; okf = True; okk = True
        mb = hf["Subhalo/SubhaloIDMostbound"][:]; mbc = hf["Subhalo/SubhaloChildIDMostbound"][:]; gfs = hf["Group/GroupFirstSub"][:]
        hs = cl["CloudHostSubhaloNr"][:]; hg = cl["CloudHostGroupNr"][:]; hfr = cl["CloudHostMassFraction"][:]; hmb = cl["CloudHostMostBoundKey"][:]
        for c, (o, l) in enumerate(zip(off, ln)):
            subs = np.unique(msub[o:o + l]); tally = {int(x): m[o:o + l][msub[o:o + l] == x].sum() for x in subs}
            best = max(tally.values()); cand = [x for x in tally if tally[x] == best]
            okh = okh and int(hs[c]) in cand; okg = okg and np.all(mgr[o:o + l] == hg[c]); okf = okf and abs(hfr[c] - best / m[o:o + l].sum()) < 1e-6
            ref = int(hs[c]) if hs[c] >= 0 else int(gfs[hg[c]])
            okk = okk and (ref < 0 or (int(hmb[c, 0]) == int(mb[ref]) and int(hmb[c, 1]) == int(mbc[ref])))
        check(okh and okf, "host subhalo = the subhalo holding most of the cloud's mass; CloudHostMassFraction recomputed")
        check(okg, "all members of a cloud are in its host group")
        check(okk, "CloudHostMostBoundKey = most-bound key of the host subhalo (of the group's first subhalo for unbound gas)")
    cname = tab(outdir, num, "subcluster_tab")
    if exists(cname):
        c = h5py.File(cname, "r"); clen = c["Cluster/ClusterLen"][:]; coff = c["Cluster/ClusterOffset"][:]
        ck = pack(c["IDs/ParticleIDs"][:], c["IDs/ParticleChildIDsNumber"][:])
        sk = pack(f["Stars/ParticleIDs"][:], f["Stars/ParticleChildIDsNumber"][:]); scl = np.repeat(np.arange(n), cl["CloudNstars"][:])
        so_ = np.argsort(sk); exp = np.full(clen.size, -1, np.int64)
        for q in range(clen.size):
            mk = ck[coff[q]:coff[q] + clen[q]]; p = np.searchsorted(sk[so_], mk); p[p >= sk.size] = 0
            inc = scl[so_][p][sk[so_][p] == mk] if sk.size else np.array([], np.int64)
            if inc.size:
                cnt = np.bincount(inc); best = int(np.argmax(cnt))
                if cnt[best] >= par["ClusterMinFraction"] * clen[q]:
                    exp[q] = best
        check(np.array_equal(exp, f["Clusters/ClusterCloudNr"][:]), "ClusterCloudNr recomputed from the star lists and the cluster catalogue (%d clusters, %d inside a cloud)" % (clen.size, (exp >= 0).sum()))
    # report
    msun = um / 1.989e33; kpc_phys = ul / 3.085678e21 * a
    mass = cl["CloudMass"][:] * msun
    print("REPORT %s z=%.2f: selection n_H >= %g, f_H2 >= %g, whole group %d: selected cells %d in groups (%.3e Msun), %d in the volume; search sets %d searched, %d below the minimum, %d failed; linked sets %d" % (
        snapname.split("/")[-1], 1 / a - 1, par["MinDensityNH"], par["MinH2Fraction"], par["SearchWholeGroup"], hd["Nselected_InGroups"], hd["MassSelected_InGroups"] * msun, hd["Nselected_AllCells"],
        hd["Nsets_Searched"], hd["Nsets_Skipped"], hd["Nsets_Failed"], hd["Nlinked_Groups"]))
    if n:
        print("REPORT clouds %d, cells %d, total mass %.3e Msun, mass range %.3e .. %.3e Msun (median %.3e), H2 mass total %.3e Msun, bound %d, with stars inside %d (stars %d), clusters inside %d, hosts: %d subhaloes, %d clouds in unbound gas" % (
            n, ln.sum(), mass.sum(), mass.min(), mass.max(), np.median(mass), cl["CloudMassH2"][:].sum() * msun, cl["CloudBoundFlag"][:].sum(), (cl["CloudNstars"][:] > 0).sum(), cl["CloudNstars"][:].sum(),
            cl["CloudNclusters"][:].sum(), np.unique(cl["CloudHostSubhaloNr"][:][cl["CloudHostSubhaloNr"][:] >= 0]).size, (cl["CloudHostSubhaloNr"][:] < 0).sum()))
        print("REPORT  nr cells mass[Msun] H2[Msun] R_rms[pc] sigma[km/s] alpha n_H_mean n_H_max T[K] Z host frac stars clusters")
        for c in np.argsort(-mass)[:15]:
            print("REPORT  %3d %6d %9.3e %9.3e %7.2f %6.2f %8.3g %8.3g %8.3g %7.1f %8.2e %5d %.2f %4d %2d" % (
                c, ln[c], mass[c], cl["CloudMassH2"][c] * msun, cl["CloudRadius"][c] * kpc_phys * 1e3, cl["CloudVelDisp"][c], cl["CloudVirialParameter"][c], cl["CloudDensityMean"][c], cl["CloudDensityMax"][c],
                cl["CloudTemperatureMean"][c], cl["CloudMetallicityMean"][c], cl["CloudHostSubhaloNr"][c], cl["CloudHostMassFraction"][c], cl["CloudNstars"][c], cl["CloudNclusters"][c]))
    else:
        print("REPORT clouds 0")


def same(a, b):
    fa, fb = h5py.File(a, "r"), h5py.File(b, "r"); na, nb = [], []
    fa.visit(na.append); fb.visit(nb.append); diff = []
    if sorted(na) != sorted(nb):
        diff.append("object lists differ")
    for name in ["/"] + na:
        if name != "/" and name not in fb:
            continue
        xa, xb = dict(fa[name].attrs), dict(fb[name].attrs)
        if sorted(xa) != sorted(xb) or any(not np.array_equal(xa[k], xb[k]) for k in xa if k in xb):
            diff.append("attributes of " + name)
        if isinstance(fa[name], h5py.Dataset) and not (fa[name].shape == fb[name].shape and fa[name].dtype == fb[name].dtype and np.array_equal(fa[name][...], fb[name][...])):
            diff.append(name)
    check(not diff, "identical: %s and %s%s" % (a, b, "" if not diff else "; differing: " + ", ".join(diff[:12])))


def close(a, b, rtol):
    """same objects; integer and string data and attributes identical; floating-point ones within rtol (relative)"""
    fa, fb = h5py.File(a, "r"), h5py.File(b, "r"); na, nb = [], []
    fa.visit(na.append); fb.visit(nb.append); diff = []; worst = 0.0

    def eq(x, y):
        nonlocal worst
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            return False
        if x.dtype.kind == "f" and y.dtype.kind == "f":
            d = np.abs(x.astype(np.float64) - y.astype(np.float64)); s = np.maximum(np.abs(x.astype(np.float64)), np.abs(y.astype(np.float64)))
            r = float(np.max(np.where(d > 0, d / np.where(s > 0, s, 1.0), 0.0))) if d.size else 0.0
            worst = max(worst, r); return r <= rtol
        return np.array_equal(x, y)
    if sorted(na) != sorted(nb):
        diff.append("object lists differ")
    for name in ["/"] + na:
        if name != "/" and name not in fb:
            continue
        xa, xb = dict(fa[name].attrs), dict(fb[name].attrs)
        if sorted(xa) != sorted(xb) or any(not eq(xa[k], xb[k]) for k in xa if k in xb):
            diff.append("attributes of " + name)
        if isinstance(fa[name], h5py.Dataset) and not eq(fa[name][...], fb[name][...]):
            diff.append(name)
    check(not diff, "equal within %g (largest relative difference %.2e; integers exact): %s and %s%s" % (rtol, worst, a, b, "" if not diff else "; differing: " + ", ".join(diff[:12])))


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "close":
        close(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "structure":
        structure(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) >= 5 and sys.argv[1] == "snapshot":
        snapshot(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) >= 4 and sys.argv[1] == "same":
        same(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
    print("%d checks failed" % NFAIL)
    sys.exit(1 if NFAIL else 0)
