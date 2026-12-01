#!/usr/bin/env python3
"""Baryon flow tables between catalogued objects of two outputs P < N.

Reads the snapshots P and N (gas type 0 and stars type 4: keys (ID, child), masses, origin labels), the catalogues of
both outputs that exist in groups_PPP/ and groups_NNN/ (fof_subhalo_tab: subhaloes and FOF groups; subcluster_tab:
clusters; subcloud_tab: clouds) and the birth records birth_records_(P+1..N).hdf5, and writes groups_NNN/baryon_flow_NNN.hdf5.

Carrier rule: a particle of N is carried by its own key if that key exists at P, else by its nearest ancestor at P
(child number with the highest set bit cleared, repeated; GIZMO's split and spawn rule), else it has no carrier ("new").
For a current object c with main progenitor p (the catalogue's ...PrevNr; -1: none) and m = mass:
  M_N(c) = M_P(p) + IN(c) - OUT(c), exact by construction, with
  IN : gas / stars carried by keys that were outside all objects at P (accreted from outside), carried by keys of
       another object at P (exchange), with no carrier, stars formed in place (new stars carried by gas keys of p),
       gas spawned in place by stars of p (SN ejecta cells, from the SNEjectaCells records: their keys come from a gas template,
       so each recorded cell key enters the P side as a massless star-typed carrier in its star's P object), gas gain in place (gas keys of p whose gas carriers in c
       weigh more than the key did: ejecta received, merges into it)
  OUT: mass of p's keys now carried outside all objects (gas: outflow or stripped; stars: dissolved or stripped),
       now in another object (exchange), gas loss in place (gas keys of p whose carriers weigh less, or that vanished:
       drawn into stars, merged away), star mass loss in place (stellar winds and ejecta of p's stars).
Reported besides (not in the balance): birth mass of stars formed with the parent cell in p (birth records), and the
change in place of the gas's labelled metal mass by origin slot (ejecta metals by channel, fresh yields, recycled mass).
SFR per current object: from the ages and IMF masses (BirthMassIMF_Msun) of the birth records of
stars that are members of the object at N, averaged over the last 1, 5, 10, 20 and 40 Myr (dataset SFR_Msun_per_yr, one column per
window), never from the gas StarFormationRate; ages from FormationTime (scale factor in comoving runs: the header cosmology).
Bars: per current object |M_N - (M_P + IN - OUT)| <= 1e-12 M; member mass of types 0+4 equals the catalogue's mass to 1e-6
(float32 snapshot masses). Hosts of the birth records: the objects at P of the parent cell's carrier.
Usage: baryon_flow_tables.py RUN_OUTPUT_DIR P N [--snapbase snapshot] [--out FILE]
"""
import argparse, glob, os, sys
import numpy as np
import h5py

TYPES = (0, 4)
SFR_WINDOWS_MYR = (1.0, 5.0, 10.0, 20.0, 40.0)
SEC_PER_MYR = 3.15576e13


def keys_of(ids, child):
    ids = np.asarray(ids, dtype=np.uint64); child = np.asarray(child, dtype=np.uint64)
    if ids.size and (ids.max() >= 2**32 or child.max() >= 2**32):
        raise SystemExit("baryon_flow_tables: ID or child number >= 2^32, key packing would collide")
    return (ids << np.uint64(32)) | child


def parent_child(child):
    """child number with its highest set bit cleared (0 stays 0)"""
    c = np.asarray(child, dtype=np.uint64).copy(); nz = c > 0
    hb = np.floor(np.log2(c[nz].astype(np.float64))).astype(np.uint64)
    c[nz] -= np.left_shift(np.uint64(1), hb)
    return c


def origin_label_columns(f):
    """columns of the origin labels in the Metallicity block (keys -4, -5, ... in Header Metals_Atomic_Number_Or_Key,
    GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS), or None"""
    key = f["Header"].attrs.get("Metals_Atomic_Number_Or_Key")
    if key is None:
        return None
    key = np.asarray(key).ravel(); first = np.flatnonzero(key == -4)
    if first.size == 0:
        return None
    i0 = int(first[0]); n = 0
    while i0 + n < key.size and key[i0 + n] == -4 - n:
        n += 1
    return slice(i0, i0 + n)


def origin_labels(f, g):
    """origin labels of the cells of group g: the MetalOrigin block, else the label columns of Metallicity"""
    if "MetalOrigin" in f[g]:
        return f[g]["MetalOrigin"][:].astype(np.float64)
    cols = origin_label_columns(f)
    if cols is None or "Metallicity" not in f[g]:
        return None
    return f[g]["Metallicity"][:, cols].astype(np.float64)


def read_snapshot(rundir, base, num):
    files = sorted(glob.glob(os.path.join(rundir, "%s_%03d.hdf5" % (base, num)))) or \
        sorted(glob.glob(os.path.join(rundir, "snapdir_%03d" % num, "%s_%03d.*.hdf5" % (base, num))))
    if not files:
        raise SystemExit("baryon_flow_tables: no snapshot %d in %s" % (num, rundir))
    out = {"key": [], "mass": [], "type": [], "lab": [], "time": None}
    for fn in files:
        with h5py.File(fn, "r") as f:
            out["time"] = float(f["Header"].attrs["Time"])
            for t in TYPES:
                g = "PartType%d" % t
                if g not in f or "ParticleIDs" not in f[g]:
                    continue
                n = f[g]["ParticleIDs"].shape[0]
                ch = f[g]["ParticleChildIDsNumber"][:] if "ParticleChildIDsNumber" in f[g] else np.zeros(n, np.uint64)
                out["key"].append(keys_of(f[g]["ParticleIDs"][:], ch)); out["mass"].append(f[g]["Masses"][:].astype(np.float64))
                out["type"].append(np.full(n, t, np.int8))
                lab = origin_labels(f, g) if t == 0 else None
                out["lab"].append(lab)
    nl = max([l.shape[1] for l in out["lab"] if l is not None] or [0])
    labs = [l if l is not None else np.zeros((k.size, nl)) for l, k in zip(out["lab"], out["key"])]
    s = {"key": np.concatenate(out["key"]), "mass": np.concatenate(out["mass"]), "type": np.concatenate(out["type"]),
         "lab": np.concatenate(labs) if nl else np.zeros((sum(k.size for k in out["key"]), 0)), "time": out["time"]}
    order = np.argsort(s["key"], kind="stable")
    for k in ("key", "mass", "type", "lab"):
        s[k] = s[k][order]
    if np.any(s["key"][1:] == s["key"][:-1]):
        raise SystemExit("baryon_flow_tables: duplicate (ID, child) key in snapshot %d" % num)
    return s


def read_levels(rundir, num):
    """per level: (member keys, object index per member, object masses from the catalogue, progenitor numbers)"""
    lev = {}
    fn = os.path.join(rundir, "groups_%03d" % num, "fof_subhalo_tab_%03d.hdf5" % num)
    if os.path.exists(fn):
        with h5py.File(fn, "r") as f:
            for name, grp, pre in (("Subhalo", "/Subhalo", "Subhalo"), ("Group", "/Group", "Group")):
                if grp not in f or (pre + "LenType") not in f[grp]:
                    continue
                lt = f[grp][pre + "LenType"][:].reshape(-1, 6); ot = f[grp][pre + "OffsetType"][:].reshape(-1, 6)
                mt = f[grp][pre + "MassType"][:].reshape(-1, 6)
                ks, ob = [], []
                for t in TYPES:
                    g = "/IDs/PartType%d" % t
                    if g not in f:
                        continue
                    allk = keys_of(f[g]["ParticleIDs"][:], f[g]["ParticleChildIDsNumber"][:])
                    for o in range(lt.shape[0]):
                        ks.append(allk[ot[o, t]:ot[o, t] + lt[o, t]]); ob.append(np.full(lt[o, t], o, np.int64))
                prev = f[grp]["SubhaloNrPrev"][:] if (pre == "Subhalo" and "SubhaloNrPrev" in f[grp]) else None
                lev[name] = (np.concatenate(ks) if ks else np.zeros(0, np.uint64), np.concatenate(ob) if ob else np.zeros(0, np.int64),
                             mt[:, 0] + mt[:, 4], prev)
    for name, fname, pre in (("Cluster", "subcluster_tab", "Cluster"), ("Cloud", "subcloud_tab", "Cloud")):
        fn = os.path.join(rundir, "groups_%03d" % num, "%s_%03d.hdf5" % (fname, num))
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, "r") as f:
            ln = f["/" + pre][pre + "Len"][:]; of = f["/" + pre][pre + "Offset"][:]
            allk = keys_of(f["/IDs/ParticleIDs"][:], f["/IDs/ParticleChildIDsNumber"][:])
            ob = np.full(allk.size, -1, np.int64)
            for o in range(ln.size):
                ob[of[o]:of[o] + ln[o]] = o
            lev[name] = (allk, ob, f["/" + pre][pre + "Mass"][:], f["/" + pre][pre + "PrevNr"][:])
    return lev


def object_of(snap, members):
    keys, ob = members[0], members[1]
    o = np.full(snap["key"].size, -1, np.int64)
    if keys.size:
        pos = np.searchsorted(snap["key"], keys)
        ok = (pos < snap["key"].size) & (snap["key"][np.minimum(pos, snap["key"].size - 1)] == keys)
        if not np.all(ok):
            raise SystemExit("baryon_flow_tables: %d catalogue members not in the snapshot" % np.count_nonzero(~ok))
        o[pos] = ob
    return o


def carriers(sP, sN):
    """index into P of each N particle's carrier (own key, else nearest ancestor), -1: none"""
    c = np.full(sN["key"].size, -1, np.int64)
    ids = sN["key"] >> np.uint64(32); ch = sN["key"] & np.uint64(0xffffffff)
    todo = np.arange(sN["key"].size)
    for _ in range(33):
        if todo.size == 0:
            break
        k = (ids[todo] << np.uint64(32)) | ch[todo]
        pos = np.searchsorted(sP["key"], k); posc = np.minimum(pos, max(sP["key"].size - 1, 0))
        hit = (pos < sP["key"].size) & (sP["key"][posc] == k) if sP["key"].size else np.zeros(todo.size, bool)
        c[todo[hit]] = posc[hit]
        todo = todo[~hit]; todo = todo[ch[todo] > 0]
        ch[todo] = parent_child(ch[todo])
    return c


IN_CLASSES = ["accreted_gas_from_outside", "accreted_stars_from_outside", "gas_from_other_objects", "stars_from_other_objects",
              "new_without_ancestor", "stars_formed_in_place", "gas_spawned_by_stars_in_place", "gas_gain_in_place"]
OUT_CLASSES = ["gas_lost_outside", "stars_lost_outside", "gas_to_other_objects", "stars_to_other_objects", "gas_loss_in_place",
               "star_mass_loss_in_place"]


def progenitor_by_mass(oP, oN, car, mN, ncur):
    """the P object whose keys carry most of each N object's member mass (ties: lower number); -1: none"""
    prev = np.full(ncur, -1, np.int64)
    a = np.where(car >= 0, oP[np.maximum(car, 0)], -1); sel = (a >= 0) & (oN >= 0)
    if ncur == 0 or not np.any(sel):
        return prev
    nP1 = int(a.max()) + 1; code = oN[sel] * nP1 + a[sel]
    u, inv = np.unique(code, return_inverse=True)
    w = np.bincount(inv, weights=mN[sel], minlength=u.size)
    c = u // nP1; p = u % nP1
    order = np.lexsort((p, -w, c))                              # per N object: largest mass first, then lower number
    first = np.ones(order.size, bool); first[1:] = c[order][1:] != c[order][:-1]
    prev[c[order][first]] = p[order][first]
    return prev


def flows(sP, sN, oP, oN, prev, ncur, car):
    """balance per current object c with progenitor p (see the module text); exchange rows over all particles.
    Own kind: a carrier of the same type as its key (the key itself, a split child); a star carried by a gas key was born
    since P, a gas cell carried by a star key is an SN ejecta cell; neither counts against the key's own mass."""
    IN = np.zeros((ncur, len(IN_CLASSES))); OUT = np.zeros((ncur, len(OUT_CLASSES)))
    mN = sN["mass"]; tN = sN["type"]; mP = sP["mass"]; tP = sP["type"]
    has = car >= 0; cs = np.maximum(car, 0)
    carobj = np.where(has, oP[cs], -1)
    prevx = np.append(np.asarray(prev, np.int64), -2)                   # index ncur: not in an object
    progN = prevx[np.where(oN >= 0, oN, ncur)]
    born = has & (tN == 4) & (tP[cs] == 0)
    spawned = has & (tN == 0) & (tP[cs] == 4)
    own = has & ~born & ~spawned
    inobj = oN >= 0
    gasN = tN == 0; starN = tN == 4

    def add(col, sel, arr=IN):
        np.add.at(arr[:, col], oN[sel], mN[sel])
    add(4, inobj & ~has)
    out_side = inobj & has & (carobj == -1); add(0, out_side & gasN); add(1, out_side & starN)
    other = inobj & has & (carobj >= 0) & (carobj != progN); add(2, other & gasN); add(3, other & starN)
    same = inobj & has & (carobj >= 0) & (carobj == progN); add(5, same & born); add(6, same & spawned)
    # change in place of each P key's own kind over all its carriers, summed per P object
    nP = max(int(oP.max()) + 1 if oP.size else 0, int(np.max(prev)) + 1 if ncur else 0, 0)
    s_own = np.zeros(mP.size); np.add.at(s_own, car[own], mN[own])
    d = s_own - mP; kP = oP >= 0; gP = tP == 0
    gain = np.zeros(nP + 1); loss = np.zeros(nP + 1); dstar = np.zeros(nP + 1)
    sel = kP & gP & (d > 0); np.add.at(gain, oP[sel], d[sel])
    sel = kP & gP & (d < 0); np.add.at(loss, oP[sel], -d[sel])
    sel = kP & ~gP; np.add.at(dstar, oP[sel], -d[sel])
    # own-kind carriers of each P object's keys, by destination (no object / some object) and type
    A = np.zeros((nP + 1, 4))                                           # gas none, stars none, gas in an object, stars in an object
    o2 = own & (carobj >= 0)
    for col, sel in ((0, o2 & ~inobj & gasN), (1, o2 & ~inobj & starN), (2, o2 & inobj & gasN), (3, o2 & inobj & starN)):
        np.add.at(A[:, col], carobj[sel], mN[sel])
    S = np.zeros((ncur, 2)); k2 = same & own                            # own-kind carriers in c of its progenitor's keys
    np.add.at(S[:, 0], oN[k2 & gasN], mN[k2 & gasN]); np.add.at(S[:, 1], oN[k2 & starN], mN[k2 & starN])
    hp = np.asarray(prev) >= 0; p = np.asarray(prev)[hp]
    IN[hp, 7] = gain[p]; OUT[hp, 4] = loss[p]; OUT[hp, 5] = dstar[p]
    OUT[hp, 0] = A[p, 0]; OUT[hp, 1] = A[p, 1]; OUT[hp, 2] = A[p, 2] - S[hp, 0]; OUT[hp, 3] = A[p, 3] - S[hp, 1]
    # exchange rows: (P object of the carrier or -1, N object or -1), gas and star mass, both -1 left out
    a = np.where(has, carobj, -1); keep = (a >= 0) | (oN >= 0)
    nN1 = ncur + 1; code = (a[keep] + 1) * nN1 + (oN[keep] + 1)
    u, inv = np.unique(code, return_inverse=True)
    gm = np.bincount(inv, weights=np.where(gasN[keep], mN[keep], 0.0), minlength=u.size)
    sm = np.bincount(inv, weights=np.where(starN[keep], mN[keep], 0.0), minlength=u.size)
    rows = {(int(c // nN1) - 1, int(c % nN1) - 1): [g, s] for c, g, s in zip(u, gm, sm)}
    return IN, OUT, rows


def snapshot_header(rundir, base, num):
    fn = (sorted(glob.glob(os.path.join(rundir, "%s_%03d.hdf5" % (base, num)))) or
          sorted(glob.glob(os.path.join(rundir, "snapdir_%03d" % num, "%s_%03d.*.hdf5" % (base, num)))))[0]
    with h5py.File(fn, "r") as f:
        return dict(f["Header"].attrs)


def ages_myr(t_form, hdr):
    """time since formation at the header's time [Myr]; t_form = code time, or scale factor in comoving runs"""
    t_now = float(hdr["Time"]); t_form = np.asarray(t_form, np.float64)
    if int(hdr.get("ComovingIntegrationOn", 0)):
        h = float(hdr["HubbleParam"]); om = float(hdr["Omega0"]); ol = float(hdr["OmegaLambda"])
        H0 = h * 100.0e5 / 3.085678e24                                  # 1/s
        def cosmic_time(a):                                             # t(a) for flat or curved LCDM by quadrature in ln a
            x = np.linspace(-30.0, 0.0, 20001); aa = np.exp(x)
            ok = 1.0 - om - ol
            dt = 1.0 / (H0 * np.sqrt(om / aa**3 + ok / aa**2 + ol))      # dt / dln a
            ct = np.concatenate([[0.0], np.cumsum(0.5 * (dt[1:] + dt[:-1]) * np.diff(x))])
            return np.interp(np.log(np.maximum(a, 1e-13)), x, ct)
        return (cosmic_time(t_now) - cosmic_time(t_form)) / SEC_PER_MYR
    tu = float(hdr["UnitLength_In_CGS"]) / float(hdr["UnitVelocity_In_CGS"]) / float(hdr.get("HubbleParam", 1.0) or 1.0)
    return (t_now - t_form) * tu / SEC_PER_MYR


def sfr_by_object(rundir, N, hdr, sN, onow):
    """SFR [Msun/yr] per object and window from the birth records (files up to N) of member stars at N"""
    tf, mi, sk = [], [], []
    for r in sorted(glob.glob(os.path.join(rundir, "birth_records_[0-9][0-9][0-9].hdf5"))):
        if int(os.path.basename(r)[14:17]) > N:
            continue
        with h5py.File(r, "r") as h:
            if h.attrs["NumRecords"] == 0:
                continue
            tf.append(h["FormationTime"][:]); mi.append(h["BirthMassIMF_Msun"][:])
            sk.append(keys_of(h["ParticleIDs"][:], h["ParticleChildIDsNumber"][:]))
    out = {}
    if not tf:
        return out
    tf = np.concatenate(tf); mi = np.concatenate(mi); sk = np.concatenate(sk)
    age = ages_myr(tf, hdr)
    pos = np.searchsorted(sN["key"], sk); posc = np.minimum(pos, max(sN["key"].size - 1, 0))
    hit = (pos < sN["key"].size) & (sN["key"][posc] == sk) & (sN["type"][posc] == 4)
    for name, (oN, ncur) in onow.items():
        o = np.where(hit, oN[posc], -1); sfr = np.zeros((ncur, len(SFR_WINDOWS_MYR)))
        for w, win in enumerate(SFR_WINDOWS_MYR):
            sel = (o >= 0) & (age >= 0) & (age < win)
            np.add.at(sfr[:, w], o[sel], mi[sel] / (win * 1.0e6))
        out[name] = sfr
    return out


def read_ejecta_cells(rundir, P, N):
    """SN ejecta cells spawned in (P, N]: cell keys and the keys of their stars (birth_records_NNN.hdf5, group SNEjectaCells)"""
    ck, sk = [], []
    for k in range(P + 1, N + 1):
        fn = os.path.join(rundir, "birth_records_%03d.hdf5" % k)
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, "r") as h:
            if "SNEjectaCells" in h and h["SNEjectaCells/ParticleIDs"].shape[0]:
                g = h["SNEjectaCells"]
                ck.append(keys_of(g["ParticleIDs"][:], g["ParticleChildIDsNumber"][:])); sk.append(keys_of(g["StarIDs"][:], g["StarChildIDsNumber"][:]))
    return (np.concatenate(ck), np.concatenate(sk)) if ck else (np.zeros(0, np.uint64), np.zeros(0, np.uint64))


def add_ejecta_carriers(sP, ck, sk):
    """P side plus one massless type-4 entry per ejecta-cell key ; returns it, the entries' indices, their stars' carriers"""
    if ck.size == 0:
        return sP, np.zeros(0, np.int64), np.zeros(0, np.int64)
    scar = carriers(sP, {"key": sk})
    n0 = sP["key"].size; nl = sP["lab"].shape[1]
    a = {"key": np.concatenate([sP["key"], ck]), "mass": np.concatenate([sP["mass"], np.zeros(ck.size)]),
         "type": np.concatenate([sP["type"], np.full(ck.size, 4, np.int8)]), "lab": np.concatenate([sP["lab"], np.zeros((ck.size, nl))]), "time": sP["time"]}
    order = np.argsort(a["key"], kind="stable"); inv = np.empty_like(order); inv[order] = np.arange(order.size)
    for k in ("key", "mass", "type", "lab"):
        a[k] = a[k][order]
    if np.any(a["key"][1:] == a["key"][:-1]):
        raise SystemExit("baryon_flow_tables: an ejecta-cell key exists at P")
    return a, inv[n0 + np.arange(ck.size)], np.where(scar >= 0, inv[np.maximum(scar, 0)], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rundir"); ap.add_argument("P", type=int); ap.add_argument("N", type=int)
    ap.add_argument("--snapbase", default="snapshot"); ap.add_argument("--out", default=None)
    ap.add_argument("--prog", choices=("catalogue", "mass"), default="catalogue",
                    help="main progenitor: the catalogue's ...PrevNr (needs P = the previous catalogue output), or the P object "
                         "that carries most of the object's mass (always used for FOF groups, which have no PrevNr)")
    a = ap.parse_args()
    sP = read_snapshot(a.rundir, a.snapbase, a.P); sN = read_snapshot(a.rundir, a.snapbase, a.N)
    levP = read_levels(a.rundir, a.P); levN = read_levels(a.rundir, a.N)
    ej_ck, ej_sk = read_ejecta_cells(a.rundir, a.P, a.N)
    sP, ej_idx, ej_star = add_ejecta_carriers(sP, ej_ck, ej_sk)
    car = carriers(sP, sN)
    out = a.out or os.path.join(a.rundir, "groups_%03d" % a.N, "baryon_flow_%03d.hdf5" % a.N)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fails = 0
    with h5py.File(out, "w") as f:
        f.attrs["TimePrevious"] = sP["time"]; f.attrs["Time"] = sN["time"]; f.attrs["OutputPrevious"] = a.P; f.attrs["Output"] = a.N
        f.attrs["InClasses"] = np.array(IN_CLASSES, dtype="S"); f.attrs["OutClasses"] = np.array(OUT_CLASSES, dtype="S")
        f.attrs["CarriedByAncestor"] = int(np.count_nonzero((car >= 0) & (sP["key"][np.maximum(car, 0)] != sN["key"])))
        f.attrs["WithoutCarrier"] = int(np.count_nonzero(car < 0))
        onow = {}
        for name in sorted(set(levP) | set(levN)):
            if name not in levN:
                continue
            kN = levN[name]; ncur = kN[2].size
            oN = object_of(sN, kN); oP = object_of(sP, levP[name]) if name in levP else np.full(sP["key"].size, -1, np.int64)
            if ej_idx.size:
                oP[ej_idx] = np.where(ej_star >= 0, oP[np.maximum(ej_star, 0)], -1)  # an ejecta cell belongs to its star's object
            use_cat = (a.prog == "catalogue") and kN[3] is not None and name in levP
            prev = np.asarray(kN[3], np.int64) if use_cat else progenitor_by_mass(oP, oN, car, sN["mass"], ncur) if name in levP else np.full(ncur, -1, np.int64)
            nPo = max(int(oP.max()) + 1 if oP.size else 0, int(prev.max()) + 1 if ncur else 0, 1)
            mP_obj = np.zeros(nPo); np.add.at(mP_obj, oP[oP >= 0], sP["mass"][oP >= 0])
            mN_obj = np.zeros(ncur); np.add.at(mN_obj, oN[oN >= 0], sN["mass"][oN >= 0])
            onow[name] = (oN, ncur)
            before = np.where(prev >= 0, mP_obj[np.maximum(prev, 0)], 0.0)
            IN, OUT, rows = flows(sP, sN, oP, oN, prev, ncur, car)
            resid = mN_obj - (before + IN.sum(1) - OUT.sum(1))
            scale = np.maximum(np.maximum(mN_obj, before), 1e-300)
            bad_bal = int(np.count_nonzero(np.abs(resid) > 1e-12 * scale))
            catm = np.asarray(kN[2], np.float64)
            bad_cat = int(np.count_nonzero(np.abs(mN_obj - catm) > 1e-6 * np.maximum(catm, 1e-300)))
            fails += bad_bal + bad_cat
            g = f.create_group(name)
            g["MassNow"] = mN_obj; g["MassBefore"] = before; g["ProgenitorNr"] = prev
            g["In"] = IN; g["Out"] = OUT; g["Residual"] = resid
            # labelled metal / recycled mass in the gas of each object, now and in its progenitor (change = ejecta by channel etc.)
            if sN["lab"].shape[1]:
                gas = (oN >= 0) & (sN["type"] == 0); L = np.zeros((ncur, sN["lab"].shape[1]))
                np.add.at(L, oN[gas], sN["lab"][gas] * sN["mass"][gas, None]); g["LabelledGasMassNow"] = L
            if sP["lab"].shape[1] and name in levP:
                gas = (oP >= 0) & (sP["type"] == 0); L = np.zeros((mP_obj.size, sP["lab"].shape[1]))
                np.add.at(L, oP[gas], sP["lab"][gas] * sP["mass"][gas, None])
                g["LabelledGasMassBefore"] = np.where(prev[:, None] >= 0, L[np.clip(prev, 0, L.shape[0] - 1)], 0.0)
            r = sorted(rows.items())
            g["ExchangeFrom"] = np.array([k[0] for k, v in r], np.int64); g["ExchangeTo"] = np.array([k[1] for k, v in r], np.int64)
            g["ExchangeGasMass"] = np.array([v[0] for k, v in r]); g["ExchangeStarMass"] = np.array([v[1] for k, v in r])
            g.attrs["BalanceFailures"] = bad_bal; g.attrs["CatalogueMassFailures"] = bad_cat
            g.attrs["MaxRelResidual"] = float(np.max(np.abs(resid) / scale)) if ncur else 0.0
            print("%s: %d objects, balance failures %d (max rel %.2e), catalogue-mass failures %d" % (name, ncur, bad_bal, g.attrs["MaxRelResidual"], bad_cat))
        # birth records of the stars formed in (P, N]: hosts at P through the parent cell's carrier, birth mass per object
        recs = [os.path.join(a.rundir, "birth_records_%03d.hdf5" % k) for k in range(a.P + 1, a.N + 1)]
        recs = [r for r in recs if os.path.exists(r)]
        if recs:
            pk, bm, sk = [], [], []
            for r in recs:
                with h5py.File(r, "r") as h:
                    if h.attrs["NumRecords"] == 0:
                        continue
                    pk.append(keys_of(h["ParentIDs"][:], h["ParentChildIDsNumber"][:])); bm.append(h["BirthMass"][:])
                    sk.append(keys_of(h["ParticleIDs"][:], h["ParticleChildIDsNumber"][:]))
            b = f.create_group("BirthRecords")
            pk = np.concatenate(pk) if pk else np.zeros(0, np.uint64); bm = np.concatenate(bm) if bm else np.zeros(0)
            b["StarKey"] = np.concatenate(sk) if sk else np.zeros(0, np.uint64); b["BirthMass"] = bm
            car_r = carriers(sP, {"key": pk})
            for name in levP:
                oP = object_of(sP, levP[name]); host = np.where(car_r >= 0, oP[np.maximum(car_r, 0)], -1)
                b["Host" + name + "Nr"] = host
                if name in f:
                    prev = f[name]["ProgenitorNr"][:]
                    n_fp = max(int(host.max()) + 1 if host.size else 0, int(prev.max()) + 1 if prev.size else 0, 1)
                    fp = np.zeros(n_fp); np.add.at(fp, host[host >= 0], bm[host >= 0])
                    f[name]["BirthMassOfStarsFormedFromProgenitor"] = np.where(prev >= 0, fp[np.maximum(prev, 0)], 0.0)
            f.attrs["StarsFormed"] = int(bm.size); f.attrs["StarMassFormed"] = float(bm.sum())
        for name, sfr in sfr_by_object(a.rundir, a.N, snapshot_header(a.rundir, a.snapbase, a.N), sN, onow).items():
            f[name]["SFR_Msun_per_yr"] = sfr; f[name]["SFR_Msun_per_yr"].attrs["WindowsMyr"] = np.array(SFR_WINDOWS_MYR)
        f.attrs["SFRWindowsMyr"] = np.array(SFR_WINDOWS_MYR)
        f.attrs["SNEjectaCells"] = int(ej_ck.size)
        f.attrs["Failures"] = fails
    print("baryon_flow_tables: %s, failures %d" % (out, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
