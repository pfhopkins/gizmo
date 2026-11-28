#!/usr/bin/env python3
"""Converter for the finder kit: writes one GIZMO-readable HDF5 snapshot (single file) with the fields SUBFIND_HBT, SUBCLUSTER and
SUBCLOUD read, in the kit's standard units (kpc/h, 1e10 Msun/h, km/s), from a snapshot of GIZMO, GADGET-2/3/4 or Arepo.

usage: python3 convert.py <in: file | snapdir_NNN/ | snap_NNN.0.hdf5> <out snapshot_NNN.hdf5> [options]
  --units L M V        source units per h in cgs (length cm, mass g, velocity cm/s) when the file does not say (default: from the
                       header or Parameters group; else kpc/h, 1e10 Msun/h, km/s)
  --comoving 0|1       comoving integration of the source run (default: header ComovingIntegrationOn, else 1 if Redshift > 0)
  --keep-sgchem        copy SGChemTracAbund / ChemicalAbundances as SGChemTracAbund (only for a build with SGCHEM and the same network)
  --keep-metal-columns keep every Metallicity column (only for a build with the same number of metal species); default: column 0 (total Z)
  --nngb N             neighbour number for a missing SmoothingLength, H = (3 N m / (4 pi rho))^(1/3) (default 32, GIZMO's DesNumNgb)
  --box B              BoxSize to write (code length after conversion) for a non-periodic run (default: the source BoxSize, or twice the
                       extent of the particles if that is larger)
  --id-map MAP.npy     replace every ID by 1 + its position in MAP (needed when IDs reach 2^32: the check tools pack (ID, child) into
                       64 bits; the finder itself keeps 64-bit IDs). Build MAP once over ALL snapshots of the run, so that a particle keeps
                       its number in every snapshot:  python3 convert.py --build-id-map MAP.npy <snapshot> [<snapshot> ...]
What it does, nothing else: joins the files; maps other names of a field to GIZMO's (preflight.py lists them); fills Masses from the
MassTable; gives particles with a duplicate (ID, child) key the next free child numbers (keys must be unique); computes a missing
SmoothingLength; drops Arepo wind particles (GFM_StellarFormationTime <= 0) from type 4; rescales lengths, masses, velocities,
densities, internal energies, smoothing lengths and (non-comoving) formation times; writes a GIZMO header (Time, Redshift, BoxSize,
HubbleParam, Omega_*, NumPart_*, MassTable 0, UnitLength_In_CGS etc. with 1/h applied as GIZMO writes them, Flag_DoublePrecision,
ComovingIntegrationOn). Writes float32 positions and velocities as in the source unless the source is float64."""
import sys, os, glob, json
import numpy as np, h5py

ALIASES = {"SmoothingLength": ["SmoothingLength", "KernelRadius", "Hsml"], "StellarFormationTime": ["StellarFormationTime", "GFM_StellarFormationTime", "BirthTime", "FormationTime"],
           "Metallicity": ["Metallicity", "GFM_Metallicity", "GFM_Metals"], "SGChemTracAbund": ["SGChemTracAbund", "ChemcoolTracAbund", "ChemicalAbundances"]}
KPC, MSUN10, KMS = 3.085678e21, 1.989e43, 1e5


def files_of(path):
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.hdf5")), key=lambda s: int(s.rsplit(".", 2)[-2]) if s.count(".") >= 2 else 0)
    if path.endswith(".0.hdf5"):
        return sorted(glob.glob(path[:-len("0.hdf5")] + "*.hdf5"), key=lambda s: int(s.rsplit(".", 2)[-2]))
    return [path]


def opt(a, name, n=1, default=None):
    if name not in a:
        return default
    i = a.index(name); v = a[i + 1:i + 1 + n]; del a[i:i + 1 + n]
    return v if n > 1 else (v[0] if n == 1 else True)


def main():
    a = sys.argv[1:]
    if a and a[0] == "--build-id-map":
        allid = []
        for snap in a[2:]:
            for fn in files_of(snap):
                with h5py.File(fn, "r") as f:
                    allid += [f["PartType%d/ParticleIDs" % t][...].astype(np.uint64) for t in range(6) if "PartType%d/ParticleIDs" % t in f]
        m = np.unique(np.concatenate(allid)); np.save(a[1], m)
        print("ID map %s: %d distinct IDs over %d snapshots, largest %d" % (a[1], m.size, len(a) - 2, int(m.max()))); return
    idmap = opt(a, "--id-map"); idmap = np.load(idmap) if idmap else None
    units = opt(a, "--units", 3); como = opt(a, "--comoving"); keep_chem = opt(a, "--keep-sgchem", 0) is not None
    keep_z = opt(a, "--keep-metal-columns", 0) is not None; nngb = float(opt(a, "--nngb", 1, 32)); boxw = opt(a, "--box")
    if len(a) != 2:
        print(__doc__); sys.exit(2)
    fs = files_of(a[0]); out = a[1]
    with h5py.File(fs[0], "r") as f0:
        H = dict(f0["Header"].attrs); P = dict(f0["Parameters"].attrs) if "Parameters" in f0 else {}
    h = float(H.get("HubbleParam", 1.0)) or 1.0
    if units:
        ul, um, uv = [float(x) for x in units]
    elif "UnitLength_In_CGS" in H:   # GIZMO: 1/h applied
        ul, um, uv = float(H["UnitLength_In_CGS"]) * h, float(H["UnitMass_In_CGS"]) * h, float(H["UnitVelocity_In_CGS"])
    elif "UnitLength_in_cm" in P or "UnitLength_in_cm" in H:
        Q = P if "UnitLength_in_cm" in P else H
        ul, um, uv = float(Q["UnitLength_in_cm"]), float(Q["UnitMass_in_g"]), float(Q["UnitVelocity_in_cm_per_s"])
    else:
        ul, um, uv = KPC, MSUN10, KMS
    fl, fm, fv = ul / KPC, um / MSUN10, uv / KMS
    if como is None:
        como = H.get("ComovingIntegrationOn", P.get("ComovingIntegrationOn", 1 if float(H.get("Redshift", 0)) > 0 else 0))
    como = int(como)
    data = {t: {} for t in range(6)}; mt = np.array(H.get("MassTable", [0] * 6), dtype=np.float64)
    for fn in fs:
        with h5py.File(fn, "r") as f:
            for t in range(6):
                g = f.get("PartType%d" % t)
                if g is None:
                    continue
                for name in list(g.keys()):
                    gname = next((k for k, al in ALIASES.items() if name in al), name)
                    data[t].setdefault(gname, []).append(g[name][...])
    log = {"files": len(fs), "units_per_h_cgs": [ul, um, uv], "comoving": como, "actions": []}
    outd = {t: {} for t in range(6)}; fdt = np.float32
    for t in range(6):
        d = {k: np.concatenate(v) for k, v in data[t].items()}
        if "Coordinates" not in d:
            continue
        if d["Coordinates"].dtype == np.float64:
            fdt = np.float64
        n = d["Coordinates"].shape[0]; keep = np.ones(n, bool)
        if t == 4 and "StellarFormationTime" in d:
            w = d["StellarFormationTime"] <= 0
            if w.any():
                keep &= ~w; log["actions"].append("type 4: %d particles with formation time <= 0 (Arepo wind particles) dropped" % int(w.sum()))
        o = outd[t]
        o["Coordinates"] = d["Coordinates"][keep] * fl; o["Velocities"] = d["Velocities"][keep] * fv
        o["ParticleIDs"] = d["ParticleIDs"][keep].astype(np.uint64)
        if idmap is not None:
            j = np.searchsorted(idmap, o["ParticleIDs"])
            if np.any(j >= idmap.size) or np.any(idmap[np.minimum(j, idmap.size - 1)] != o["ParticleIDs"]):
                sys.exit("an ID of type %d is not in the ID map: build the map over every snapshot" % t)
            o["ParticleIDs"] = (j + 1).astype(np.uint64)
        if "Masses" in d:
            o["Masses"] = d["Masses"][keep] * fm
        else:
            o["Masses"] = np.full(int(keep.sum()), mt[t] * fm); log["actions"].append("type %d: Masses from MassTable" % t)
        o["ParticleChildIDsNumber"] = d["ParticleChildIDsNumber"][keep].astype(np.uint64) if "ParticleChildIDsNumber" in d else np.zeros(int(keep.sum()), np.uint64)
        if "ParticleIDGenerationNumber" in d:
            o["ParticleIDGenerationNumber"] = d["ParticleIDGenerationNumber"][keep]
        if t == 0:
            for k, s in (("Density", fm / fl ** 3), ("InternalEnergy", fv ** 2)):
                if k in d:
                    o[k] = d[k][keep] * s
            if "SmoothingLength" in d:
                o["SmoothingLength"] = d["SmoothingLength"][keep] * fl
            elif "Density" in o:
                o["SmoothingLength"] = (3 * nngb * o["Masses"] / (4 * np.pi * o["Density"])) ** (1 / 3.); log["actions"].append("type 0: SmoothingLength from mass and density, N = %g" % nngb)
            if keep_chem and "SGChemTracAbund" in d:
                o["SGChemTracAbund"] = d["SGChemTracAbund"][keep]
        if t == 4 and "StellarFormationTime" in d:
            o["StellarFormationTime"] = d["StellarFormationTime"][keep] * (1.0 if como else fl / fv)
        if "Metallicity" in d and t in (0, 4):
            z = d["Metallicity"][keep]
            o["Metallicity"] = z if (keep_z or z.ndim == 1) else z[:, 0]
            if z.ndim > 1 and not keep_z:
                log["actions"].append("type %d: Metallicity column 0 of %d kept (total Z)" % (t, z.shape[1]))
        if "KetjuChainID" in d:
            o["KetjuChainID"] = d["KetjuChainID"][keep]
    # unique keys over all types
    ids = np.concatenate([outd[t]["ParticleIDs"] for t in range(6) if outd[t]]); ch = np.concatenate([outd[t]["ParticleChildIDsNumber"] for t in range(6) if outd[t]])
    key = (ids << np.uint64(32)) | ch; order = np.argsort(key, kind="stable"); ks = key[order]
    dup = np.zeros(key.size, bool); dup[order[1:][ks[1:] == ks[:-1]]] = True
    if dup.any():
        maxch = {}; sub = np.isin(ids, np.unique(ids[dup]))
        for i_, c_ in zip(ids[sub], ch[sub]):
            maxch[int(i_)] = max(maxch.get(int(i_), 0), int(c_))
        for j in np.where(dup)[0]:
            maxch[int(ids[j])] += 1; ch[j] = maxch[int(ids[j])]
        k0 = 0
        for t in range(6):
            if outd[t]:
                nt = outd[t]["ParticleIDs"].size; outd[t]["ParticleChildIDsNumber"] = ch[k0:k0 + nt]; k0 += nt
        log["actions"].append("%d duplicate (ID, child) keys given the next free child numbers" % int(dup.sum()))
    box = float(H.get("BoxSize", 0)) * fl
    ext = max((float(np.abs(outd[t]["Coordinates"]).max()) for t in range(6) if outd[t]), default=0.0)
    if boxw is not None:
        box = float(boxw)
    elif not como and box < 2 * ext:
        box = 2 * ext; log["actions"].append("non-periodic run: BoxSize set to twice the largest coordinate, %g" % box)
    npart = np.array([outd[t]["ParticleIDs"].size if outd[t] else 0 for t in range(6)], dtype=np.uint32)
    with h5py.File(out, "w") as g:
        hd = g.create_group("Header")
        for k in ("Time", "Redshift"):
            hd.attrs[k] = float(H.get(k, 0.0))
        hd.attrs["BoxSize"] = box; hd.attrs["HubbleParam"] = h
        hd.attrs["Omega_Matter"] = float(H.get("Omega_Matter", H.get("Omega0", P.get("Omega0", 1.0 if not como else 0.3))))
        hd.attrs["Omega_Lambda"] = float(H.get("Omega_Lambda", H.get("OmegaLambda", P.get("OmegaLambda", 0.0 if not como else 0.7))))
        hd.attrs["Omega_Baryon"] = float(H.get("Omega_Baryon", P.get("OmegaBaryon", 0.0)))
        hd.attrs["NumPart_ThisFile"] = npart; hd.attrs["NumPart_Total"] = npart; hd.attrs["NumPart_Total_HighWord"] = np.zeros(6, np.uint32)
        hd.attrs["MassTable"] = np.zeros(6); hd.attrs["NumFilesPerSnapshot"] = 1; hd.attrs["Flag_DoublePrecision"] = int(fdt == np.float64)
        hd.attrs["UnitLength_In_CGS"] = KPC / h; hd.attrs["UnitMass_In_CGS"] = MSUN10 / h; hd.attrs["UnitVelocity_In_CGS"] = KMS
        hd.attrs["ComovingIntegrationOn"] = como
        for k in ("Flag_Sfr", "Flag_Cooling", "Flag_StellarAge", "Flag_Metals", "Flag_Feedback"):
            hd.attrs[k] = 1
        for t in range(6):
            if not outd[t]:
                continue
            gt = g.create_group("PartType%d" % t)
            for k, v in outd[t].items():
                if k in ("Coordinates", "Velocities", "Masses", "Density", "InternalEnergy", "SmoothingLength", "StellarFormationTime", "Metallicity"):
                    v = v.astype(fdt)
                gt.create_dataset(k, data=v)
    log["particles_per_type"] = npart.tolist(); log["box"] = box
    print("CONVERTED %s -> %s: %s" % (a[0], out, json.dumps(log)))


if __name__ == "__main__":
    main()
