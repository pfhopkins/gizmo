#!/usr/bin/env python3
"""T3 (subfind_hbt_study.md section 6): GIZMO SUBFIND_HBT against GADGET-4 SUBFIND-HBT.

seed  <g4 catalogue> <g4 snapshot> <out.hdf5>   GADGET-4 catalogue as a previous catalogue in our layout (member keys per type in the catalogue)
check <our catalogue> <g4 catalogue> <g4 snapshot> <json>
Bars (set in section 6): FOF groups with >= 100 particles: identical membership; GADGET-4 subhaloes with >= 100 particles matched by
most-bound key >= 95%; mass of matched subhaloes: median |dM|/M <= 2%, 90th percentile <= 10%. M_Crit200: see the check.
"""
import sys, json
import numpy as np, h5py

SH = np.uint64(32); LOW = np.uint64(0xFFFFFFFF)


def seed(cat, snap, out):
    with h5py.File(cat, "r") as f, h5py.File(snap, "r") as s, h5py.File(out, "w") as o:
        glt = f["Group/GroupLenType"][...].astype(np.int64)
        for name in ("Group/GroupLenType", "Group/GroupOffsetType", "Subhalo/SubhaloLenType", "Subhalo/SubhaloOffsetType", "Subhalo/SubhaloLen"):
            o.create_dataset(name, data=f[name][...].astype(np.int64))
        hd = o.create_group("Header"); hd.attrs["Source"] = "GADGET-4 catalogue %s" % cat
        for t in range(glt.shape[1]):
            n = int(glt[:, t].sum())
            if n == 0:
                continue
            ids = s["PartType%d/ParticleIDs" % t][:n].astype(np.uint64)  # the GADGET-4 snapshot is group ordered: the first n of each type are the group members
            o.create_dataset("IDs/PartType%d/ParticleIDs" % t, data=ids >> SH); o.create_dataset("IDs/PartType%d/ParticleChildIDsNumber" % t, data=ids & LOW)
        print("seed %s: %d groups, %d subhaloes, member keys by type %s" % (out, glt.shape[0], f["Subhalo/SubhaloLen"].shape[0], glt.sum(0).tolist()))


def keys_of(f, t):
    return (f["IDs/PartType%d/ParticleIDs" % t][...].astype(np.uint64) << SH) | f["IDs/PartType%d/ParticleChildIDsNumber" % t][...].astype(np.uint64)


def check(ours, g4cat, g4snap, jsonfile):
    r = {}
    with h5py.File(ours, "r") as f:
        oGLT = f["Group/GroupLenType"][...].astype(np.int64); oGOT = f["Group/GroupOffsetType"][...].astype(np.int64); oGFS = f["Group/GroupFirstSub"][...].astype(np.int64); oGNS = f["Group/GroupNsubs"][...].astype(np.int64)
        oSL = f["Subhalo/SubhaloLen"][...].astype(np.int64); oSM = f["Subhalo/SubhaloMass"][...]; oSG = f["Subhalo/SubhaloGroupNr"][...].astype(np.int64)
        oMB = (f["Subhalo/SubhaloIDMostbound"][...].astype(np.uint64) << SH) | f["Subhalo/SubhaloChildIDMostbound"][...].astype(np.uint64)
        oHR = f["Subhalo/SubhaloHalfmassRad"][...]; oPos = f["Subhalo/SubhaloPos"][...]; oVD = f["Subhalo/SubhaloVelDisp"][...]; oFP = f["Subhalo/SubhaloFromBackground"][...]
        oK = {t: keys_of(f, t) for t in range(6) if "IDs/PartType%d" % t in f}
        r["header"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in f["Header"].attrs.items()}
    with h5py.File(g4cat, "r") as f:
        gGLT = f["Group/GroupLenType"][...].astype(np.int64); gGOT = f["Group/GroupOffsetType"][...].astype(np.int64); gGNS = f["Group/GroupNsubs"][...].astype(np.int64)
        gSL = f["Subhalo/SubhaloLen"][...].astype(np.int64); gSM = f["Subhalo/SubhaloMass"][...].astype(np.float64); gMB = f["Subhalo/SubhaloIDMostbound"][...].astype(np.uint64)
        gHR = f["Subhalo/SubhaloHalfmassRad"][...].astype(np.float64); gPos = f["Subhalo/SubhaloPos"][...].astype(np.float64); gVD = f["Subhalo/SubhaloVelDisp"][...].astype(np.float64)
        gSG = f["Subhalo/SubhaloGroupNr"][...].astype(np.int64)
    with h5py.File(g4snap, "r") as s:
        gK = {t: s["PartType%d/ParticleIDs" % t][:int(gGLT[:, t].sum())].astype(np.uint64) for t in range(6) if gGLT[:, t].sum() > 0}
        box = float(s["Header"].attrs["BoxSize"])
    # groups: name = smallest type-1 key; compare membership of GADGET-4 groups with >= 100 particles
    def names(GLT, GOT, K):
        return np.array([K[1][GOT[g, 1]:GOT[g, 1] + GLT[g, 1]].min() if GLT[g, 1] > 0 else 0 for g in range(GLT.shape[0])], dtype=np.uint64)
    on = names(oGLT, oGOT, oK); gn = names(gGLT, gGOT, gK); omap = {int(k): i for i, k in enumerate(on)}
    big = np.where(gGLT.sum(1) >= 100)[0]; ident = missing = 0; g2o = np.full(gGLT.shape[0], -1, dtype=np.int64)
    for g in range(gGLT.shape[0]):
        g2o[g] = omap.get(int(gn[g]), -1)
    for g in big:
        o = g2o[g]
        if o < 0:
            missing += 1; continue
        same = np.array_equal(oGLT[o], gGLT[g])
        for t in gK:
            if not same:
                break
            same = np.array_equal(np.sort(oK[t][oGOT[o, t]:oGOT[o, t] + oGLT[o, t]]), np.sort(gK[t][gGOT[g, t]:gGOT[g, t] + gGLT[g, t]]))
        ident += int(same)
    r["groups"] = {"ours": int(oGLT.shape[0]), "g4": int(gGLT.shape[0]), "g4_ge100": int(big.size), "identical_membership": int(ident), "not_found": int(missing), "pass": bool(ident == big.size)}
    # subhaloes
    ombmap = {int(k): i for i, k in enumerate(oMB)}
    sbig = np.where(gSL >= 100)[0]; m = np.array([ombmap.get(int(gMB[s]), -1) for s in sbig]); ok = m >= 0
    dm = np.abs(oSM[m[ok]] - gSM[sbig[ok]]) / gSM[sbig[ok]]; dl = np.abs(oSL[m[ok]] - gSL[sbig[ok]]) / gSL[sbig[ok]]
    dpos = np.abs(oPos[m[ok]] - gPos[sbig[ok]]); dpos = np.minimum(dpos, box - dpos); dpos = np.sqrt((dpos ** 2).sum(1))
    samegroup = g2o[gSG[sbig[ok]]] == oSG[m[ok]]
    r["subhaloes"] = {"ours": int(oSL.size), "g4": int(gSL.size), "ours_ge100": int((oSL >= 100).sum()), "g4_ge100": int(sbig.size), "matched_by_mostbound_key": int(ok.sum()),
                      "matched_fraction": float(ok.mean()), "matched_in_the_same_group": int(samegroup.sum()), "matched_identical_length": int((dl == 0).sum()),
                      "mass_diff_median": float(np.median(dm)), "mass_diff_p90": float(np.percentile(dm, 90)), "mass_diff_max": float(dm.max()),
                      "pos_diff_median_ckpch": float(np.median(dpos)), "pos_identical": int((dpos == 0).sum()),
                      "halfmassrad_ratio_ours_over_g4_median": float(np.median(oHR[m[ok]] / np.maximum(gHR[sbig[ok]], 1e-30))),
                      "veldisp_ratio_ours_over_g4_median": float(np.median(oVD[m[ok]] / np.maximum(gVD[sbig[ok]], 1e-30))),
                      "ours_ge100_without_g4_match": int((oSL >= 100).sum() - np.unique(m[ok][oSL[m[ok]] >= 100]).size),
                      "groups_with_equal_subhalo_count": int(sum(1 for g in range(gGLT.shape[0]) if g2o[g] >= 0 and oGNS[g2o[g]] == gGNS[g])),
                      "ours_rank0_from_background": int(oFP[oGFS[oGNS > 0]].sum()), "ours_groups_with_subhaloes": int((oGNS > 0).sum())}
    # a match counts only inside the same FOF group
    r["subhaloes"]["matched_fraction_same_group"] = float(samegroup.sum() / max(sbig.size, 1))
    dms = dm[samegroup] if samegroup.any() else np.array([1.0])
    r["subhaloes"]["mass_diff_median_same_group"] = float(np.median(dms)); r["subhaloes"]["mass_diff_p90_same_group"] = float(np.percentile(dms, 90))
    r["subhaloes"]["pass"] = bool(sbig.size > 0 and r["subhaloes"]["matched_fraction_same_group"] >= 0.95 and r["subhaloes"]["mass_diff_median_same_group"] <= 0.02 and r["subhaloes"]["mass_diff_p90_same_group"] <= 0.10)
    r["groups"]["pass"] = bool(r["groups"]["pass"] and big.size > 0 and oGLT.shape[0] == gGLT.shape[0])
    # the run itself: no failed unbinding (if the attribute exists); a previous catalogue must have given members a previous subhalo
    hd = r["header"]; failed = int(hd.get("FailedUnbindings", 0)); seeded = int(hd.get("PreviousCatalogueNumber", -1)) < 0 or int(hd.get("MembersWithPreviousSubhalo", 0)) > 0
    r["run"] = {"failed_unbindings": failed, "previous_catalogue_used": bool(seeded), "pass": bool(failed == 0 and seeded)}
    # spherical-overdensity masses (bar set 2026-11-26 before the first run that writes them): GADGET-4 groups with >= 100 members that we
    # have too: median |dM/M| of Group_M_Crit200 <= 1%, at least 90% of them within 1%, and at most 2% of them zero in one catalogue only;
    # the other three definitions are reported
    r["m_crit200"] = "not written by this version"; so_pass = True
    with h5py.File(ours, "r") as f, h5py.File(g4cat, "r") as g:
        if "Group/Group_M_Crit200" in f and "Group/Group_M_Crit200" in g:
            sel = np.array([x for x in big if g2o[x] >= 0], dtype=np.int64); so = {}
            for nm in ("Crit200", "Mean200", "TopHat200", "Crit500"):
                if "Group/Group_M_" + nm not in g:
                    continue
                gm_ = g["Group/Group_M_" + nm][...].astype(np.float64)[sel]; om_ = f["Group/Group_M_" + nm][...].astype(np.float64)[g2o[sel]]
                gr_ = g["Group/Group_R_" + nm][...].astype(np.float64)[sel]; or_ = f["Group/Group_R_" + nm][...].astype(np.float64)[g2o[sel]]
                both = np.logical_and(gm_ > 0, om_ > 0); d = np.abs(om_[both] / gm_[both] - 1)
                so[nm] = {"groups": int(sel.size), "both_nonzero": int(both.sum()), "only_g4_nonzero": int(np.logical_and(gm_ > 0, om_ == 0).sum()), "only_ours_nonzero": int(np.logical_and(gm_ == 0, om_ > 0).sum()),
                          "dM_median": float(np.median(d)) if d.size else None, "dM_p90": float(np.percentile(d, 90)) if d.size else None, "dM_max": float(d.max()) if d.size else None,
                          "within_1pct": float((d <= 0.01).mean()) if d.size else None, "dR_median": float(np.median(np.abs(or_[both] / gr_[both] - 1))) if d.size else None}
            c = so.get("Crit200", {}); so_pass = bool(c.get("both_nonzero", 0) > 0 and c["dM_median"] <= 0.01 and c["within_1pct"] >= 0.90 and c["only_g4_nonzero"] + c["only_ours_nonzero"] <= 0.02 * c["groups"])
            so["pass"] = so_pass; r["m_crit200"] = so
    r["pass"] = bool(r["groups"]["pass"] and r["subhaloes"]["pass"] and r["run"]["pass"] and so_pass)
    json.dump(r, open(jsonfile, "w"), indent=1, default=str); print(json.dumps(r, indent=1, default=str))
    return 0 if r["pass"] else 1


def same(a, b):
    """every dataset of catalogue a equal to that of catalogue b (bar: 0 differing datasets, same dataset names)"""
    def walk(f):
        out = {}
        f.visititems(lambda n, o: out.__setitem__(n, o) if isinstance(o, h5py.Dataset) else None)
        return out
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        da, db = walk(fa), walk(fb); diff = []
        for n in sorted(set(da) | set(db)):
            if n not in da or n not in db or da[n].shape != db[n].shape or not np.array_equal(da[n][...], db[n][...]):
                diff.append(n)
        attrs = [k for k in fa["Header"].attrs if k in fb["Header"].attrs and np.any(fa["Header"].attrs[k] != fb["Header"].attrs[k])]
    print("SAME %s vs %s: %d datasets, differing: %s; header attributes differing: %s" % (a, b, len(da), diff, attrs))
    return 0 if not diff and len(da) >= 4 else 1


def gas(ours, ref):
    """bound gas per subhalo with and without the thermal term: two catalogues of the same snapshot matched by most-bound key (ours may be GADGET-4 files)"""
    def load(fn):
        with h5py.File(fn, "r") as f:
            lt = f["Subhalo/SubhaloLenType"][...].astype(np.int64); mb = f["Subhalo/SubhaloIDMostbound"][...].astype(np.uint64)
            if "Subhalo/SubhaloChildIDMostbound" in f:
                mb = (mb << SH) | f["Subhalo/SubhaloChildIDMostbound"][...].astype(np.uint64)
            return lt, mb
    la, ma = load(ours); lb, mb_ = load(ref); mp = {int(k): i for i, k in enumerate(mb_)}
    j = np.array([mp.get(int(k), -1) for k in ma]); ok = (j >= 0) & (lb[np.maximum(j, 0), 0] > 0)
    fr = la[ok, 0] / lb[j[ok], 0]; n = la[ok].sum(1)
    r = {"subhaloes_a": int(la.shape[0]), "subhaloes_b": int(lb.shape[0]), "bound_gas_a": int(la[:, 0].sum()), "bound_gas_b": int(lb[:, 0].sum()), "bound_dm_a": int(la[:, 1].sum()), "bound_dm_b": int(lb[:, 1].sum()),
         "matched_with_gas_in_b": int(ok.sum()), "gas_fraction_kept_median": float(np.median(fr)), "gas_fraction_kept_p10": float(np.percentile(fr, 10)), "gas_fraction_kept_p90": float(np.percentile(fr, 90)),
         "subhaloes_losing_all_gas": int((fr == 0).sum())}
    for lo, hi in ((20, 100), (100, 1000), (1000, 10000), (10000, 10 ** 9)):
        m = (n >= lo) & (n < hi)
        r["kept_median_len_%d_%d" % (lo, hi)] = [int(m.sum()), float(np.median(fr[m])) if m.any() else None]
    print("GAS a=%s b=%s: %s" % (ours, ref, json.dumps(r)))
    return 0


def links(outdir, p, n):
    """T-D5 (a), (b): consistency of groups_PPP/subhalo_desc_PPP.hdf5 and groups_NNN/subhalo_prog_NNN.hdf5 of one of our runs"""
    with h5py.File("%s/groups_%03d/subhalo_desc_%03d.hdf5" % (outdir, p, p), "r") as f:
        D = {k: f["Subhalo/" + k][...].astype(np.int64) for k in f["Subhalo"]}
    with h5py.File("%s/groups_%03d/subhalo_prog_%03d.hdf5" % (outdir, n, n), "r") as f:
        P = {k: f["Subhalo/" + k][...].astype(np.int64) for k in f["Subhalo"]}
    with h5py.File("%s/groups_%03d/fof_subhalo_tab_%03d.hdf5" % (outdir, p, p), "r") as f:
        pl = f["Subhalo/SubhaloLen"][...].astype(np.int64)
    with h5py.File("%s/groups_%03d/fof_subhalo_tab_%03d.hdf5" % (outdir, n, n), "r") as f:
        cl = f["Subhalo/SubhaloLen"][...].astype(np.int64)
    npv, ncu = pl.size, cl.size; desc, prog = D["DescSubhaloNr"], P["ProgSubhaloNr"]
    ok = D["SubhaloNr"].size == npv and P["SubhaloNr"].size == ncu and np.array_equal(D["SubhaloNr"], np.arange(npv)) and np.array_equal(P["SubhaloNr"], np.arange(ncu))
    ok = ok and bool(np.all((desc >= -1) & (desc < ncu)) and np.all((prog >= -1) & (prog < npv)))
    # chains: following FirstProg / NextProg from every current subhalo visits exactly the previous subhaloes that have it as descendant, in increasing number
    visited = np.zeros(npv, dtype=np.int64); chain_bad = 0
    for c in np.where(P["FirstProgSubhaloNr"] >= 0)[0]:
        q = P["FirstProgSubhaloNr"][c]; last = -1
        while q >= 0:
            if desc[q] != c or q <= last:
                chain_bad += 1; break
            visited[q] += 1; last = q; q = D["NextProgSubhaloNr"][q]
    chain_bad += int(np.any(visited[desc >= 0] != 1)) + int(np.any(visited[desc < 0] != 0))
    visited = np.zeros(ncu, dtype=np.int64)
    for q in np.where(D["FirstDescSubhaloNr"] >= 0)[0]:
        c = D["FirstDescSubhaloNr"][q]; last = -1
        while c >= 0:
            if prog[c] != q or c <= last:
                chain_bad += 1; break
            visited[c] += 1; last = c; c = P["NextDescSubhaloNr"][c]
    chain_bad += int(np.any(visited[prog >= 0] != 1)) + int(np.any(visited[prog < 0] != 0))
    big = pl >= 100; fr = float((desc[big] >= 0).mean()) if big.any() else 0.0
    frt = float(((desc[big] >= 0) & (D["DescByFallback"][big] == 0)).mean()) if big.any() else 0.0  # through the tracked members alone
    r = {"pair": [p, n], "prev": int(npv), "curr": int(ncu), "structure_ok": bool(ok), "chain_errors": int(chain_bad), "with_descendant": int((desc >= 0).sum()), "desc_by_fallback": int(D["DescByFallback"].sum()),
         "with_progenitor": int((prog >= 0).sum()), "prog_by_fallback": int(P["ProgByFallback"].sum()), "prev_ge100": int(big.sum()), "prev_ge100_with_descendant": int((desc[big] >= 0).sum()),
         "fraction_ge100_with_descendant": fr, "fraction_ge100_with_descendant_by_tracked_members": frt, "ge100_by_fallback": int(D["DescByFallback"][big].sum()), "main_branch_kept": int((prog[desc[desc >= 0]] == np.where(desc >= 0)[0]).sum())}
    r["pass"] = bool(ok and chain_bad == 0 and frt >= 0.98)  # the 98% bar is met without the fallback links
    print("LINKS %s" % json.dumps(r))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "links":
        sys.exit(links(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
    if sys.argv[1] == "same":
        sys.exit(same(sys.argv[2], sys.argv[3]))
    if sys.argv[1] == "gas":
        sys.exit(gas(sys.argv[2], sys.argv[3]))
    if sys.argv[1] == "seed":
        seed(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(check(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]))
