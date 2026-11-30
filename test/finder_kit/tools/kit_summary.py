#!/usr/bin/env python3
"""Finder kit: conservation and link summary of two consecutive catalogue sets of a snapshot run (README.md, 'what a pass looks like').
usage: kit_summary.py <output dir> <p> <n> <snapshot p> <snapshot n>     (p < n: catalogue numbers, snapshots of the converted run)
Bars (exit 1 if one fails), each also printed:
  M1 every member key appears once per catalogue (subhaloes, clusters, clouds) at p and n;
  M2 SubhaloMass = sum of the snapshot masses of its members (relative 1e-6, float32 snapshots), at p and n;
  M3 every dark-matter key of a previous subhalo with >= 100 members exists in snapshot n (dark matter is never created or destroyed);
  M4 clouds: for every previous cloud the shared mass of its main descendant (DescSharedMass) and GasMassSurviving do not exceed its mass (1e-6);
     DescSharedMass >= 0, StellarMassFormed >= 0;
Reported (no bar): objects per catalogue; previous objects with a descendant; current objects with two or more progenitors (merger
signature; the two galaxies of a merger: two subhaloes with >= 100 members at p having one descendant at n); fraction of the stars of
previous clusters still present as stars at n; total mass in clusters and clouds at p and n."""
import sys, json
import numpy as np, h5py

SH = np.uint64(32)


def keys(g, base):
    return (g[base + "/ParticleIDs"][...].astype(np.uint64) << SH) | g[base + "/ParticleChildIDsNumber"][...].astype(np.uint64)


def snap_index(fn):
    out = {}
    with h5py.File(fn, "r") as s:
        for t in range(6):
            b = "PartType%d" % t
            if b in s:
                k = keys(s, b); m = s[b + "/Masses"][...].astype(np.float64); o = np.argsort(k)
                out[t] = (k[o], m[o])
    return out


def lookup(idx, t, k):
    ks, ms = idx[t]; p = np.searchsorted(ks, k); p[p >= ks.size] = 0; hit = ks[p] == k
    return hit, np.where(hit, ms[p], 0.0)


def main(out, p, n, sp, sn):
    r = {"pair": [p, n]}; ok = {}
    I = {p: snap_index(sp), n: snap_index(sn)}
    for q in (p, n):
        with h5py.File("%s/groups_%03d/fof_subhalo_tab_%03d.hdf5" % (out, q, q), "r") as f:
            slt = f["Subhalo/SubhaloLenType"][...].astype(np.int64); sot = f["Subhalo/SubhaloOffsetType"][...].astype(np.int64); smass = f["Subhalo/SubhaloMass"][...].astype(np.float64)
            dup = 0; worst = 0.0
            for t in range(6):
                if "IDs/PartType%d" % t not in f:
                    continue
                k = keys(f, "IDs/PartType%d" % t); dup += int(k.size - np.unique(k).size)
            msum = np.zeros(slt.shape[0])
            for t in range(6):
                if "IDs/PartType%d" % t not in f or slt[:, t].sum() == 0:
                    continue
                k = keys(f, "IDs/PartType%d" % t); hit, m = lookup(I[q], t, k)
                for s_ in np.where(slt[:, t] > 0)[0]:
                    msum[s_] += m[sot[s_, t]:sot[s_, t] + slt[s_, t]].sum()
            if smass.size:
                worst = float(np.max(np.abs(msum / np.where(smass > 0, smass, 1) - 1)))
            r["subhaloes_%03d" % q] = int(smass.size); ok["M1 subhalo keys unique %03d" % q] = dup == 0; ok["M2 SubhaloMass = member masses %03d (worst %.2e)" % (q, worst)] = worst <= 1e-6
    # M3: dark matter of previous large subhaloes present at n
    with h5py.File("%s/groups_%03d/fof_subhalo_tab_%03d.hdf5" % (out, p, p), "r") as f:
        slt = f["Subhalo/SubhaloLenType"][...].astype(np.int64); sot = f["Subhalo/SubhaloOffsetType"][...].astype(np.int64); big = slt.sum(1) >= 100
        if "IDs/PartType1" in f and big.any():
            k = keys(f, "IDs/PartType1"); sel = np.concatenate([k[sot[s_, 1]:sot[s_, 1] + slt[s_, 1]] for s_ in np.where(big)[0]]) if big.any() else k[:0]
            hit, _ = lookup(I[n], 1, sel) if 1 in I[n] else (np.zeros(sel.size, bool), None)
            ok["M3 dark matter of previous subhaloes >= 100 present at %03d (%d of %d)" % (n, int(hit.sum()), sel.size)] = bool(hit.all())
    if not big.any():
        r["subhaloes_ge100_with_descendant"] = "no subhalo >= 100 members at p"
    else:
      with h5py.File("%s/groups_%03d/subhalo_desc_%03d.hdf5" % (out, p, p), "r") as d, h5py.File("%s/groups_%03d/subhalo_prog_%03d.hdf5" % (out, n, n), "r") as g:
        desc = d["Subhalo/DescSubhaloNr"][...].astype(np.int64)
        r["subhaloes_ge100_with_descendant"] = "%d of %d" % (int((desc[big] >= 0).sum()), int(big.sum()))
        dd = desc[big & (desc >= 0)]; u, c = np.unique(dd, return_counts=True); r["current_subhaloes_with_two_or_more_progenitors_ge100"] = int((c >= 2).sum())
    # clusters
    try:
        with h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (out, p, p), "r") as f, h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (out, n, n), "r") as g:
            for q, h in ((p, f), (n, g)):
                k = keys(h, "IDs"); ok["M1 cluster keys unique %03d" % q] = int(k.size - np.unique(k).size) == 0
                r["clusters_%03d" % q] = int(h["Cluster/ClusterLen"].shape[0]); r["cluster_mass_%03d" % q] = float(h["Cluster/ClusterMass"][...].sum())
            k = keys(f, "IDs"); hit, _ = lookup(I[n], 4, k) if 4 in I[n] else (np.zeros(k.size, bool), None)
            r["stars_of_previous_clusters_present_at_n"] = "%d of %d" % (int(hit.sum()), k.size)
    except (OSError, KeyError) as e:
        ok["cluster catalogues readable (%s)" % e] = False
    # clouds
    try:
        with h5py.File("%s/groups_%03d/subcloud_tab_%03d.hdf5" % (out, p, p), "r") as f, h5py.File("%s/groups_%03d/subcloud_tab_%03d.hdf5" % (out, n, n), "r") as g:
            for q, h in ((p, f), (n, g)):
                k = keys(h, "IDs"); ok["M1 cloud keys unique %03d" % q] = int(k.size - np.unique(k).size) == 0
                r["clouds_%03d" % q] = int(h["Cloud/CloudLen"].shape[0]); r["cloud_mass_%03d" % q] = float(h["Cloud/CloudMass"][...].sum())
            mp = f["Cloud/CloudMass"][...].astype(np.float64)
        if mp.size == 0:
            raise StopIteration
        with h5py.File("%s/groups_%03d/subcloud_desc_%03d.hdf5" % (out, p, p), "r") as d:
            C = {x: d["Cloud/" + x][...] for x in d["Cloud"]}
            # every link p -> c: the shared mass of the main descendant is DescSharedMass; the chain FirstDesc / NextProg lists all
            sh = C["DescSharedMass"].astype(np.float64); gs = C["GasMassSurviving"].astype(np.float64); sf = C["StellarMassFormed"].astype(np.float64)
            okm = bool(np.all(sh <= mp * (1 + 1e-6) + 1e-30) and np.all(gs <= mp * (1 + 1e-6) + 1e-30) and np.all(sh >= 0) and np.all(sf >= 0))
            ok["M4 cloud shared and surviving mass <= cloud mass, >= 0 (%d previous clouds)" % mp.size] = okm
            r["previous_clouds_with_descendant"] = "%d of %d" % (int((C["DescCloudNr"] >= 0).sum()), mp.size)
    except StopIteration:
        r["previous_clouds_with_descendant"] = "no cloud at p"
    except (OSError, KeyError) as e:
        ok["cloud catalogues and link file readable (%s)" % e] = False
    for k_, v in ok.items():
        print("%s %s" % ("PASS" if v else "FAIL", k_))
    print("REPORT " + json.dumps(r))
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    a = sys.argv
    sys.exit(main(a[1], int(a[2]), int(a[3]), a[4], a[5]))
