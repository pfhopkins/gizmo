"""Independent check of the cluster link files written by GIZMO (h5py only).

subcluster_links_check.py <output dir> <previous n> <n>
Bar (set 2026-11-26 before the first run that writes them): both files exist; ClusterNr = 0..N-1 in each; every DescClusterNr is -1 or a
current cluster, every ProgClusterNr -1 or a previous cluster; Dissolved = 1 exactly where DescClusterNr = -1; FirstProg chain: for every
current cluster c, following FirstProgClusterNr then NextProgClusterNr visits exactly the previous clusters whose DescClusterNr is c, each
once; every link (previous -> its descendant, current -> its main progenitor) shares at least one member key between the two catalogues.
A pair with no previous cluster fails (nothing compared)."""
import sys
import h5py
import numpy as np

SH = np.uint64(32)   # as subcluster_catalogue_check.py


def keys(f):
    return (f["IDs/ParticleIDs"][...].astype(np.uint64) << SH) | f["IDs/ParticleChildIDsNumber"][...].astype(np.uint64)


def main(out, p, n):
    cp = h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (out, p, p), "r"); cn = h5py.File("%s/groups_%03d/subcluster_tab_%03d.hdf5" % (out, n, n), "r")
    d = h5py.File("%s/groups_%03d/subcluster_desc_%03d.hdf5" % (out, p, p), "r")["Cluster"]; g = h5py.File("%s/groups_%03d/subcluster_prog_%03d.hdf5" % (out, n, n), "r")["Cluster"]
    npv = cp["Cluster/ClusterLen"].shape[0]; ncu = cn["Cluster/ClusterLen"].shape[0]
    desc = d["DescClusterNr"][...]; diss = d["Dissolved"][...]; fpg = g["FirstProgClusterNr"][...]; nxp = d["NextProgClusterNr"][...]; prog = g["ProgClusterNr"][...]
    ok = {"files": True, "nr": bool(np.array_equal(d["ClusterNr"][...], np.arange(npv)) and np.array_equal(g["ClusterNr"][...], np.arange(ncu))),
          "range": bool(((desc >= -1) & (desc < ncu)).all() and ((prog >= -1) & (prog < npv)).all()),
          "dissolved": bool(np.array_equal(diss == 1, desc == -1)), "nonempty": bool(npv > 0)}
    chain_ok = True
    for c in range(ncu):
        want = set(np.where(desc == c)[0].tolist()); seen = []; q = fpg[c]
        while q >= 0 and len(seen) <= npv:
            seen.append(int(q)); q = nxp[q]
        chain_ok = chain_ok and len(seen) == len(set(seen)) and set(seen) == want
    ok["chains"] = bool(chain_ok)
    lp, op, kp = cp["Cluster/ClusterLen"][...], cp["Cluster/ClusterOffset"][...], keys(cp)
    ln, on, kn = cn["Cluster/ClusterLen"][...], cn["Cluster/ClusterOffset"][...], keys(cn)
    share = lambda a, b: int(np.isin(kp[op[a]:op[a] + lp[a]], kn[on[b]:on[b] + ln[b]]).sum())
    ok["desc_share"] = bool(all(share(a, desc[a]) > 0 for a in range(npv) if desc[a] >= 0))
    ok["prog_share"] = bool(all(share(prog[b], b) > 0 for b in range(ncu) if prog[b] >= 0))
    allok = all(ok.values())
    print("cluster links %03d -> %03d: previous %d, current %d, with descendant %d, dissolved %d, with main progenitor %d; %s; %s"
          % (p, n, npv, ncu, int((desc >= 0).sum()), int(diss.sum()), int((prog >= 0).sum()), ok, "PASS" if allok else "FAIL"))
    return 0 if allok else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
    except (OSError, KeyError) as e:
        print("cluster links: FAIL (%s)" % e); sys.exit(1)
