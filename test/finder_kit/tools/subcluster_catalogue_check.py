#!/usr/bin/env python3
"""Finder kit copy of hbt_ref/tools/subcluster_catalogue_check.py (non-cosmological runs added). T-F7 (subfind_hbt_study.md 12.9): independent check of subcluster_tab_NNN.hdf5 written by GIZMO.

check <run output dir> <n> <zoom snapshot> <json> [<previous n>] [<standalone json of subcluster_host.py for the main host>]
Bars: (a) counts and offsets; (b) no member key twice, every member a star of the snapshot; (c) host references resolve in
fof_subhalo_tab_NNN.hdf5 of the same run (search host by host: all members in the host; search over whole groups: all members in the
host group and the host is the subhalo with most member mass, recomputed here); (d) ClusterMass = sum of member masses (1e-6: the snapshot stores float32 masses),
ClusterMetallicityMean recomputed (1e-5), ClusterAgeMean against the flat-LCDM age of the formation scale factor (1e-3),
ClusterMostBoundKey = first member; (e) with a previous file: every ClusterPrevNr is a cluster of it sharing at least one member key;
(f, set 2026-11-26 before the group-wide search ran, STL-372) with a previous file: every previous cluster of at least 100 stars is the
ClusterPrevNr of a cluster; (g) with the stand-alone result: the clusters of the main group with at least 100 stars are as many as the
stand-alone search of the main galaxy found, and sorted by size each differs by at most max(3, 2%) members. With the environment variable
SUBCLUSTER_EXPECT_N (comma list) instead of (g): the cluster sizes in file order equal the list (per-host search reproduces job 243388).
"""
import sys, json, os
import numpy as np, h5py

SH = np.uint64(32)


def age_gyr(a, om, ol, h):
    # flat LCDM: t(a) = 2 / (3 H0 sqrt(ol)) asinh(sqrt(ol / om) a^1.5); 1/H0 in GIZMO's Gyr (constants.h: SECONDS_PER_YEAR 3.155e7,
    # not the Julian 3.15576e7 behind the usual 9.7779 / h: that gave a constant 2.4e-4 offset in every age, job W 243524)
    return 2.0 / (3.0 * np.sqrt(ol)) * np.arcsinh(np.sqrt(ol / om) * a ** 1.5) * (3.085678e17 / 3.155e16) / h


def check(outdir, n, snap, jsonfile, prevn=None, standalone=None):
    r = {"n": n}
    f = h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (outdir, n, n), "r"); C = f["Cluster"]; hd = f["Header"].attrs
    ln = C["ClusterLen"][...].astype(np.int64); off = C["ClusterOffset"][...].astype(np.int64); nc = ln.size
    keys = (f["IDs/ParticleIDs"][...].astype(np.uint64) << SH) | f["IDs/ParticleChildIDsNumber"][...].astype(np.uint64)
    r["clusters"] = int(nc); r["members"] = int(keys.size)
    r["header"] = {k: (v.item() if hasattr(v, "item") else str(v)) for k, v in hd.items()}
    r["a"] = bool(ln.sum() == keys.size == hd["Nmembers_Total"] and hd["Nclusters_Total"] == nc and np.array_equal(off, np.cumsum(ln) - ln))
    with h5py.File(snap, "r") as s:
        sk = (s["PartType4/ParticleIDs"][...].astype(np.uint64) << SH) | s["PartType4/ParticleChildIDsNumber"][...].astype(np.uint64)
        sx = s["PartType4/Coordinates"][...].astype(np.float64); sv = s["PartType4/Velocities"][...].astype(np.float64); sbox = float(s["Header"].attrs["BoxSize"])
        sm = s["PartType4/Masses"][...].astype(np.float64); sz = s["PartType4/Metallicity"][...].astype(np.float64); sz = sz[:, 0] if sz.ndim > 1 else sz; sa = s["PartType4/StellarFormationTime"][...].astype(np.float64)
        sh = s["Header"].attrs; a_now = float(sh["Time"]); om = float(sh["Omega_Matter"]) if "Omega_Matter" in sh else float(sh["Omega0"]); ol = float(sh["Omega_Lambda"]) if "Omega_Lambda" in sh else float(sh["OmegaLambda"]); hub = float(sh["HubbleParam"])
        como = int(sh.get("ComovingIntegrationOn", 1)); t_now = a_now
        if not como:   # non-cosmological run (finder kit): Time is a time in code units, lengths physical, no Hubble flow
            a_now = 1.0
    o = np.argsort(sk); pos = np.searchsorted(sk[o], keys); pos[pos >= sk.size] = 0; hit = sk[o][pos] == keys; idx = o[pos]
    r["b"] = bool(np.unique(keys).size == keys.size and hit.all()); r["stars_in_snapshot"] = int(sk.size)
    # (c) host references
    with h5py.File("%s/groups_%03d/fof_subhalo_tab_%03d.hdf5" % (outdir, n, n), "r") as g:
        slt = g["Subhalo/SubhaloLenType"][...].astype(np.int64); sot = g["Subhalo/SubhaloOffsetType"][...].astype(np.int64); sg = g["Subhalo/SubhaloGroupNr"][...].astype(np.int64)
        smb = np.stack([g["Subhalo/SubhaloIDMostbound"][...].astype(np.uint64), g["Subhalo/SubhaloChildIDMostbound"][...].astype(np.uint64)], 1)
        glt = g["Group/GroupLenType"][...].astype(np.int64); got = g["Group/GroupOffsetType"][...].astype(np.int64); gfs = g["Group/GroupFirstSub"][...].astype(np.int64)
        hk = (g["IDs/PartType4/ParticleIDs"][...].astype(np.uint64) << SH) | g["IDs/PartType4/ParticleChildIDsNumber"][...].astype(np.uint64) if "IDs/PartType4" in g else np.zeros(0, np.uint64)
    hs = C["ClusterHostSubhaloNr"][...].astype(np.int64); hg = C["ClusterHostGroupNr"][...].astype(np.int64); hmb = C["ClusterHostMostBoundKey"][...].astype(np.uint64)
    cbad = 0
    pa = f["Parameters"].attrs; per_host = not ("SearchPerHost" in pa and float(pa["SearchPerHost"]) == 0.0); r["search"] = "host by host" if per_host else "whole FOF groups"
    for c in range(nc):
        mk = keys[off[c]:off[c] + ln[c]]
        if not per_host:
            # search over the whole group: members are stars of the host group; the host is the subhalo with most member mass (snapshot
            # masses, float32: the recorded host must hold the largest share to 1e-6 of the cluster mass), -1 = bound to no subhalo
            g0 = got[hg[c], 4]; grp = hk[g0:g0 + glt[hg[c], 4]]; lab = np.full(grp.size, -1, np.int64)
            for s_ in np.where(sg == hg[c])[0]:
                lab[sot[s_, 4] - g0:sot[s_, 4] - g0 + slt[s_, 4]] = s_
            og = np.argsort(grp); pg = np.searchsorted(grp[og], mk); pg[pg >= grp.size] = 0; ing = grp[og][pg] == mk
            ml = lab[og[pg]]; mm = sm[idx[off[c]:off[c] + ln[c]]]; share = {int(x): float(mm[ml == x].sum()) for x in np.unique(ml)}
            ok = bool(ing.all()) and int(hs[c]) in share and share[int(hs[c])] >= max(share.values()) - 1e-6 * mm.sum()
            ok = ok and (hs[c] < 0 or (sg[hs[c]] == hg[c] and np.array_equal(hmb[c], smb[hs[c]])))
            cbad += int(not ok); r.setdefault("host_mass_share", []).append(round(share.get(int(hs[c]), 0.0) / mm.sum(), 4))
        elif hs[c] >= 0:
            host = hk[sot[hs[c], 4]:sot[hs[c], 4] + slt[hs[c], 4]]
            cbad += int(not (np.isin(mk, host).all() and sg[hs[c]] == hg[c] and np.array_equal(hmb[c], smb[hs[c]])))
        else:  # group-diffuse: members among the group's stars that are in none of its subhaloes
            grp = hk[got[hg[c], 4]:got[hg[c], 4] + glt[hg[c], 4]]; inside = np.zeros(grp.size, bool)
            for s_ in np.where(sg == hg[c])[0]:
                inside[sot[s_, 4] - got[hg[c], 4]:sot[s_, 4] - got[hg[c], 4] + slt[s_, 4]] = True
            cbad += int(not np.isin(mk, grp[~inside]).all())
    r["c"] = bool(cbad == 0); r["host_reference_errors"] = int(cbad); r["clusters_in_group_diffuse_hosts"] = int((hs < 0).sum())
    # (d) recomputed properties
    cm = C["ClusterMass"][...]; cz = C["ClusterMetallicityMean"][...]; ca = C["ClusterAgeMean"][...]; mbk = (C["ClusterMostBoundKey"][:, 0].astype(np.uint64) << SH) | C["ClusterMostBoundKey"][:, 1].astype(np.uint64)
    ages = (age_gyr(a_now, om, ol, hub) - age_gyr(sa, om, ol, hub)) if como else (t_now - sa) * (3.085678e16 / 3.155e16) / hub   # code time unit (kpc/h)/(km/s) in GIZMO's Gyr
    dmax = dzmax = damax = 0.0; mbok = True
    for c in range(nc):
        ii = idx[off[c]:off[c] + ln[c]]; m = sm[ii]
        dmax = max(dmax, abs(cm[c] / m.sum() - 1)); dzmax = max(dzmax, abs(cz[c] - (m * sz[ii]).sum() / m.sum()) / max(cz[c], 1e-30)); damax = max(damax, abs(ca[c] / ((m * ages[ii]).sum() / m.sum()) - 1))
        mbok = mbok and mbk[c] == keys[off[c]]
    r["mass_maxrel"] = dmax; r["metallicity_maxrel"] = dzmax; r["age_maxrel"] = damax
    r["d"] = bool(nc == 0 or (dmax <= 1e-6 and dzmax <= 1e-5 and damax <= 1e-3 and mbok))
    # (e) previous
    r["e"] = True
    if prevn is not None:
        with h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (outdir, prevn, prevn), "r") as p:
            pl = p["Cluster/ClusterLen"][...].astype(np.int64); po = p["Cluster/ClusterOffset"][...].astype(np.int64)
            pk = (p["IDs/ParticleIDs"][...].astype(np.uint64) << SH) | p["IDs/ParticleChildIDsNumber"][...].astype(np.uint64)
        pn = C["ClusterPrevNr"][...].astype(np.int64); shared = []
        for c in range(nc):
            if pn[c] < 0:
                continue
            if pn[c] >= pl.size:
                r["e"] = False; continue
            sh_ = int(np.isin(keys[off[c]:off[c] + ln[c]], pk[po[pn[c]]:po[pn[c]] + pl[pn[c]]]).sum()); shared.append(sh_)
            r["e"] = r["e"] and sh_ > 0
        r["previous_clusters"] = int(pl.size); r["with_progenitor"] = int((pn >= 0).sum()); r["tracked"] = int(C["ClusterTracked"][...].sum()); r["shared_members_min"] = int(min(shared)) if shared else None
        r["links"] = [[int(c), int(pn[c]), int(ln[c]), int(pl[pn[c]]) if 0 <= pn[c] < pl.size else -1] for c in range(nc)]
        big = [int(c) for c in range(pl.size) if pl[c] >= 100]; r["previous_ge100_without_successor"] = [c for c in big if c not in set(pn.tolist())]
        r["f"] = len(r["previous_ge100_without_successor"]) == 0
    a = float(hd["Time"]) if como else 1.0; pcu = 1e-3 * hub  # one parsec in physical kpc/h
    rh = C["ClusterHalfmassRad"][...] * a / pcu; sig = C["ClusterVelDisp"][...]; R = C["ClusterHostDistance"][...] * a / pcu; rj = C["ClusterJacobiRad"][...] * a / pcu
    r["list"] = [{"N": int(ln[c]), "M_msun": float(cm[c] * 1e10 / hub), "rhalf_pc": float(rh[c]), "sigma_kms": float(sig[c]), "R_host_pc": float(R[c]), "rjacobi_pc": float(rj[c]), "host_sub": int(hs[c]), "host_group": int(hg[c]),
                  "age_mean_myr": float(ca[c] * 1e3), "age_min_myr": float(C["ClusterAgeMin"][c] * 1e3), "age_max_myr": float(C["ClusterAgeMax"][c] * 1e3), "Z_mean": float(cz[c])} for c in range(nc)]
    if standalone:
        st = json.load(open(standalone)); run = [x for x in st["runs"] if x["link_pc"] == 1.0 and x["min_stars"] == 10 and x["find_multiples"] == 1 and x["gas"] == 1 and x["isolation"] == 3.0 and x["attach_pc"] == 1.0][0]
        sN = sorted([c["N"] for c in run["list"]], reverse=True); oN = sorted([int(x) for x in ln[hs == 0]], reverse=True)
        r["standalone_main_host_N"] = sN; r["ours_main_host_N"] = oN
        gN = sorted([int(x) for x in ln[hg == hg[int(np.argmax(ln))]]], reverse=True); r["ours_main_group_N"] = gN
        a100, b100 = [x for x in sN if x >= 100], [x for x in gN if x >= 100]
        tol = float(os.environ.get("SUBCLUSTER_STANDALONE_TOL", "0.02")); r["standalone_tolerance"] = tol   # 0.05 for a run restarted from a snapshot (trajectories differ)
        r["g"] = bool(len(a100) == len(b100) and all(abs(x - y) <= max(3, tol * x) for x, y in zip(a100, b100)))
    exp = os.environ.get("SUBCLUSTER_EXPECT_N", "")
    if exp and int(exp.split(":")[0]) == n:   # "<snapshot number>:<N>,<N>,..."
        r["expected_N"] = [int(x) for x in exp.split(":")[1].split(",")]; r["g"] = bool([int(x) for x in ln] == r["expected_N"])
    # (h) cluster physics recomputed from the snapshot (set 2026-11-26 before the first run that writes it): for every cluster, from the positions,
    # velocities and masses of its members about ClusterPos: centre of mass, mean velocity, projected half-mass radii, effective radius, dispersion,
    # kinetic energy, angular momentum, axis ratios, age percentiles, young mass: relative difference <= 1e-4 (velocities are stored in single
    # precision); core radius and density (clusters up to 4000 members here) <= 1e-3; virial ratio = kinetic / |potential| as stored; relaxation and
    # crossing time from the stored radii and dispersions; /Hosts sums = sums over the clusters; header efficiency = ratio of the header masses
    if "ClusterVelDisp1D" in C:
        hx = float(hd["UnitTimeInGyr"]); win = float(hd["CFEWindowGyr"]); G = 43007.1
        Hz = 0.1 * np.sqrt(om / a_now ** 3 + ol + (1 - om - ol) / a_now ** 2) if como else 0.0   # code units: (km/s) / (kpc/h)
        cpos = C["ClusterPos"][...]; worst = {}; ncore = 0
        def upd(name, mine, theirs, floor=0.0):
            d = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs)) / np.maximum(np.abs(np.asarray(theirs)), floor + 1e-300)))
            worst[name] = max(worst.get(name, 0.0), d)
        def half(rr, mm):
            o_ = np.argsort(rr, kind="stable"); cs = np.cumsum(mm[o_]); return float(rr[o_][np.searchsorted(cs, 0.5 * mm.sum())])
        myoung_host = {}
        for c in range(nc):
            ii = idx[off[c]:off[c] + ln[c]]; m = sm[ii]; M = m.sum()
            dx = sx[ii] - cpos[c]; dx = ((dx + 0.5 * sbox) % sbox - 0.5 * sbox) if sbox > 0 else dx; x = a_now * dx; v = sv[ii] * np.sqrt(a_now) + Hz * x
            xc = (m[:, None] * x).sum(0) / M; vc = (m[:, None] * v).sum(0) / M
            scale_x = float(np.sqrt((x ** 2).sum(1)).max()) + 1e-300; var = float((m[:, None] * (v - vc) ** 2).sum()); s1 = np.sqrt(var / (3 * M))
            upd("cm", (C["ClusterCM"][c] - cpos[c] + 0.5 * sbox) % sbox - 0.5 * sbox, xc / a_now, scale_x / a_now); upd("vcm", C["ClusterVelCM"][c], vc, s1)
            rp = [half(np.sqrt(x[:, (k + 1) % 3] ** 2 + x[:, (k + 2) % 3] ** 2), m) for k in range(3)]
            upd("rhalf_proj", C["ClusterHalfmassRadProjected"][c] * a_now, rp); upd("reff", C["ClusterEffectiveRadius"][c] * a_now, np.mean(rp))
            upd("sigma1d", C["ClusterVelDisp1D"][c], s1); upd("ekin", C["ClusterKineticEnergy"][c], 0.5 * var)
            L = (m[:, None] * np.cross(x - xc, v - vc)).sum(0); upd("L", np.linalg.norm(C["ClusterAngularMomentum"][c]), np.linalg.norm(L), 1e-3 * M * scale_x * s1)
            upd("jspec", C["ClusterSpecificAngularMomentum"][c], np.linalg.norm(L) / M, 1e-3 * scale_x * s1)
            I = np.einsum("i,ij,ik->jk", m, x - xc, x - xc) / M; ev = np.sort(np.linalg.eigvalsh(I))[::-1]
            upd("axis_b", C["ClusterAxisRatioB"][c], np.sqrt(ev[1] / ev[0])); upd("axis_c", C["ClusterAxisRatioC"][c], np.sqrt(ev[2] / ev[0]))
            ag = np.sort(ages[ii]); n_ = ag.size
            upd("age_percentiles", C["ClusterAgePercentiles"][c], [ag[int(f_ * (n_ - 1) + 0.5)] for f_ in (0.1, 0.5, 0.9)], 1e-3)
            my = float(m[ages[ii] < win].sum()); upd("mass_young", C["ClusterMassYoung"][c], my, 1e-6 * M)
            upd("virial", C["ClusterVirialRatio"][c], C["ClusterKineticEnergy"][c] / max(-C["ClusterPotentialEnergy"][c], 1e-300))
            rh3 = half(np.sqrt((x ** 2).sum(1)), m); s3 = np.sqrt(var / M)
            upd("tcross", C["ClusterCrossingTime"][c], rh3 / s3 * hx)
            if 0.11 * n_ > 1:
                upd("trelax", C["ClusterRelaxationTime"][c], 0.138 * np.sqrt(n_) * rh3 ** 1.5 / (np.sqrt(G * M / n_) * np.log(0.11 * n_)) * hx)
            upd("rho_half", C["ClusterHalfmassDensity"][c], 0.5 * M / (4 * np.pi / 3 * rh3 ** 3))
            if 7 <= n_ <= 4000 and C["ClusterCoreRadius"][c] > 0:
                d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(2); np.fill_diagonal(d2, np.inf); o6 = np.argsort(d2, axis=1)[:, :6]
                r6 = np.sqrt(np.take_along_axis(d2, o6[:, 5:6], 1))[:, 0]; rho = m[o6[:, :5]].sum(1) / (4 * np.pi / 3 * r6 ** 3)
                xd = (rho[:, None] * x).sum(0) / rho.sum(); rc = np.sqrt((rho ** 2 * ((x - xd) ** 2).sum(1)).sum() / (rho ** 2).sum())
                d_ = max(abs(C["ClusterCoreRadius"][c] * a_now / rc - 1), abs(C["ClusterCoreDensity"][c] / ((rho ** 2).sum() / rho.sum()) - 1)); worst["core"] = max(worst.get("core", 0.0), float(d_)); ncore += 1
        bad_h = {k: v for k, v in worst.items() if v > (1e-3 if k == "core" else 1e-4)}
        H = f["Hosts"]; hgn = H["HostGroupNr"][...].astype(np.int64); hsn = H["HostSubhaloNr"][...].astype(np.int64)
        hostsum = float(H["HostClusterMass"][...].sum()); clsum = float(cm.sum()); eff = float(hd["ClusterFormationEfficiency"]); my_tot = float(hd["StellarMassYoungSearched"]); cy_tot = float(hd["ClusterMassYoungTotal"])
        hosts_ok = bool(abs(hostsum - clsum) <= 1e-9 * max(clsum, 1e-300) and abs(float(hd["ClusterMassTotal"]) - clsum) <= 1e-9 * max(clsum, 1e-300)
                        and (eff == -1 if my_tot == 0 else abs(eff - cy_tot / my_tot) <= 1e-12) and abs(float(C["ClusterMassYoung"][...].sum()) - cy_tot) <= 1e-9 * max(cy_tot, 1e-300))
        bf = C["ClusterBoundFraction"][...]; frac_ok = bool(((bf > 0) & (bf <= 1 + 1e-12)).all()) if nc else True
        r["physics"] = {"worst_relative_difference": worst, "outside": bad_h, "clusters_with_core_recomputed": ncore, "hosts_rows": int(hgn.size), "hosts_table_consistent": hosts_ok, "bound_fraction_in_0_1": frac_ok,
                        "cluster_formation_efficiency": eff, "cluster_mass_fraction": float(hd["ClusterMassFraction"]), "window_gyr": win,
                        "example": {k: (C[k][0].tolist() if hasattr(C[k][0], "tolist") else float(C[k][0])) for k in sorted(C.keys()) if nc and k not in ("ClusterPos", "ClusterMostBoundKey", "ClusterHostMostBoundKey")}}
        r["h"] = bool(len(bad_h) == 0 and hosts_ok and frac_ok)
    r["pass"] = bool(r["a"] and r["b"] and r["c"] and r["d"] and r["e"] and r.get("f", True) and r.get("g", True) and r.get("h", True))
    enc = lambda o: o.decode() if isinstance(o, bytes) else str(o)
    json.dump(r, open(jsonfile, "w"), indent=1, default=enc)
    print(json.dumps({k: v for k, v in r.items() if k not in ("list", "header", "links", "physics")}, default=enc))
    if "physics" in r:
        print("   physics: " + json.dumps({k: v for k, v in r["physics"].items() if k != "example"}, default=enc)[:1500]); print("   first cluster: " + json.dumps(r["physics"]["example"], default=enc)[:2500])
    for c in r["list"][:12]:
        print("   N %5d  M %8.1f Msun  r_half %.3f pc  sigma %.2f km/s  R %.0f pc  r_J %.2f pc  host subhalo %d (group %d)  age %.1f Myr (%.1f-%.1f)  Z %.3g" % (c["N"], c["M_msun"], c["rhalf_pc"], c["sigma_kms"], c["R_host_pc"], c["rjacobi_pc"], c["host_sub"], c["host_group"], c["age_mean_myr"], c["age_min_myr"], c["age_max_myr"], c["Z_mean"]))
    if "links" in r:
        print("   links (cluster, previous cluster, N, previous N):", r["links"][:12])
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    a = sys.argv
    sys.exit(check(a[2], int(a[3]), a[4], a[5], int(a[6]) if len(a) > 6 and a[6] != "none" else None, a[7] if len(a) > 7 else None))
