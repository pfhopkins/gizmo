#!/usr/bin/env python3
"""Converter for the finder kit: writes one GIZMO-readable HDF5 snapshot (single file, single precision) with the fields SUBFIND_HBT,
SUBCLUSTER and SUBCLOUD read, in the kit's standard units (kpc/h, 1e10 Msun/h, km/s), from a snapshot of GIZMO, GADGET-2/3/4 or Arepo.

usage: python3 convert.py <in: file | snapdir_NNN/ | snap_NNN.0.hdf5> <out snapshot_NNN.hdf5> [options]
  --comoving 0|1       comoving integration of the source run; required when the file does not say (ComovingIntegrationOn)
  --units L M V        source units per h in cgs (length cm, mass g, velocity cm/s) when the file does not say (default: from the
                       header or Parameters group, else kpc/h, 1e10 Msun/h, km/s)
  --omega OM OL OB     Omega_Matter, Omega_Lambda, Omega_Baryon of a comoving run whose file does not hold them
  --keep-sgchem        copy SGChemTracAbund / ChemcoolTracAbund / ChemicalAbundances as SGChemTracAbund (only for an SGCHEM build, same network)
  --keep-metal-columns keep every Metallicity column (only for a build with the same number of metal species); default: column 0
  --double             write float64 and Flag_DoublePrecision 1 (only for a build with INPUT_IN_DOUBLEPRECISION)
  --nngb N             neighbour number for a missing kernel radius, H = (3 N m / (4 pi rho))^(1/3) (default 32, GIZMO's DesNumNgb)
  --box B              BoxSize to write for a non-periodic run (default: the source BoxSize, or twice the largest coordinate if larger)
  --id-map MAP.npy     replace every ID by 1 + its position in MAP (needed when IDs reach 2^32: the check tools pack (ID, child) into 64
                       bits; the finder keeps 64-bit IDs). Build MAP once over ALL snapshots of the run, so that a particle keeps its number:
                       python3 convert.py --build-id-map MAP.npy <snapshot> [<snapshot> ...]
What it does, nothing else: joins the files; maps other names of a field to GIZMO's (preflight.py lists them; the gas kernel radius is
GIZMO's KernelMaxRadius); fills Masses from the MassTable; writes ParticleChildIDsNumber 0 and Metallicity 0 where missing; computes a
missing kernel radius; drops Arepo wind particles (GFM_StellarFormationTime <= 0) from type 4; rescales lengths, masses, velocities,
densities, internal energies, kernel radii and, for non-comoving runs, Time and formation times; writes a GIZMO header. It stops (does
not guess) on duplicate (ID, child) keys, on IDs from 2^32 without an ID map, and when comoving or not is unknown."""
import sys, os, glob, json
import numpy as np, h5py

ALIASES = {"KernelMaxRadius": ["KernelMaxRadius", "SmoothingLength", "Hsml"], "StellarFormationTime": ["StellarFormationTime", "GFM_StellarFormationTime", "BirthTime", "FormationTime"],
           "Metallicity": ["Metallicity", "GFM_Metallicity"], "SGChemTracAbund": ["SGChemTracAbund", "ChemcoolTracAbund", "ChemicalAbundances"]}
KPC, MSUN10, KMS = 3.085678e21, 1.989e43, 1e5
NEEDED = ("Coordinates", "Velocities", "ParticleIDs", "Masses", "ParticleChildIDsNumber", "ParticleIDGenerationNumber", "Density", "InternalEnergy",
          "KernelMaxRadius", "StellarFormationTime", "Metallicity", "SGChemTracAbund", "KetjuChainID")
FLOATS = ("Coordinates", "Velocities", "Masses", "Density", "InternalEnergy", "KernelMaxRadius", "StellarFormationTime", "Metallicity")


def files_of(path):
    if os.path.isdir(path):
        fs = glob.glob(os.path.join(path, "*.hdf5"))
        return sorted(fs, key=lambda s: int(os.path.basename(s).rsplit(".", 2)[-2]) if os.path.basename(s).count(".") >= 2 else 0)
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
    units = opt(a, "--units", 3); omega = opt(a, "--omega", 3); como = opt(a, "--comoving"); keep_chem = opt(a, "--keep-sgchem", 0) is not None
    keep_z = opt(a, "--keep-metal-columns", 0) is not None; dbl = opt(a, "--double", 0) is not None; nngb = float(opt(a, "--nngb", 1, 32)); boxw = opt(a, "--box")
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
    fl, fm, fv = ul / KPC, um / MSUN10, uv / KMS; ft = fl / fv   # time unit = length / velocity
    if como is None:
        como = H.get("ComovingIntegrationOn", P.get("ComovingIntegrationOn"))
        if como is None:
            sys.exit("the file does not say whether the run is comoving: give --comoving 0 or 1")
    como = int(como)
    if omega:
        om, ol, ob = [float(x) for x in omega]
    elif not como:
        om, ol, ob = 1.0, 0.0, 0.0   # GIZMO's non-cosmological defaults (begrun.cc)
    else:
        v = [H.get("Omega_Matter", H.get("Omega0", P.get("Omega0"))), H.get("Omega_Lambda", H.get("OmegaLambda", P.get("OmegaLambda"))), H.get("Omega_Baryon", P.get("OmegaBaryon"))]
        if any(x is None for x in v):
            sys.exit("comoving run without Omega_Matter / Omega_Lambda / Omega_Baryon in the file: give --omega OM OL OB")
        om, ol, ob = [float(x) for x in v]
    data = {t: {} for t in range(6)}; src = {t: {} for t in range(6)}; mt = np.array(H.get("MassTable", [0] * 6), dtype=np.float64)
    for fn in fs:
        with h5py.File(fn, "r") as f:
            for t in range(6):
                g = f.get("PartType%d" % t)
                if g is None:
                    continue
                for name in list(g.keys()):
                    gname = next((k for k, al in ALIASES.items() if name in al), name)
                    if gname not in NEEDED:
                        continue
                    if gname in src[t] and src[t][gname] != name:
                        continue   # two source names for one field: the first one met is kept (h5py lists names alphabetically)
                    src[t][gname] = name; data[t].setdefault(gname, []).append(g[name][...])
    log = {"files": len(fs), "units_per_h_cgs": [ul, um, uv], "comoving": como, "actions": []}
    outd = {t: {} for t in range(6)}
    for t in range(6):
        d = {k: np.concatenate(v) for k, v in data[t].items()}
        if "Coordinates" not in d or d["Coordinates"].shape[0] == 0:
            continue
        n = d["Coordinates"].shape[0]; keep = np.ones(n, bool)
        if t == 4 and src[4].get("StellarFormationTime") == "GFM_StellarFormationTime":
            w = d["StellarFormationTime"] <= 0
            if w.any():
                keep &= ~w; log["actions"].append("type 4: %d Arepo wind particles (GFM_StellarFormationTime <= 0) dropped" % int(w.sum()))
        o = outd[t]; k_ = int(keep.sum())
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
            o["Masses"] = np.full(k_, mt[t] * fm); log["actions"].append("type %d: Masses from MassTable" % t)
        if "ParticleChildIDsNumber" in d:
            o["ParticleChildIDsNumber"] = d["ParticleChildIDsNumber"][keep].astype(np.uint64)
        else:
            o["ParticleChildIDsNumber"] = np.zeros(k_, np.uint64); log["actions"].append("type %d: ParticleChildIDsNumber 0" % t)
        if "ParticleIDGenerationNumber" in d:
            o["ParticleIDGenerationNumber"] = d["ParticleIDGenerationNumber"][keep]
        if t == 0:
            for k, s in (("Density", fm / fl ** 3), ("InternalEnergy", fv ** 2)):
                if k in d:
                    o[k] = d[k][keep] * s
            if "KernelMaxRadius" in d:
                o["KernelMaxRadius"] = d["KernelMaxRadius"][keep] * fl
                if src[0]["KernelMaxRadius"] != "KernelMaxRadius":
                    log["actions"].append("type 0: %s -> KernelMaxRadius" % src[0]["KernelMaxRadius"])
            elif "Density" in o:
                o["KernelMaxRadius"] = (3 * nngb * o["Masses"] / (4 * np.pi * o["Density"])) ** (1 / 3.); log["actions"].append("type 0: KernelMaxRadius from mass and density, N = %g" % nngb)
            if keep_chem and "SGChemTracAbund" in d:
                o["SGChemTracAbund"] = d["SGChemTracAbund"][keep]
        if t == 4 and "StellarFormationTime" in d:
            o["StellarFormationTime"] = d["StellarFormationTime"][keep] * (1.0 if como else ft)
        if t in (0, 4):
            if "Metallicity" in d:
                z = d["Metallicity"][keep]; o["Metallicity"] = z if (keep_z or z.ndim == 1) else z[:, 0]
                if z.ndim > 1 and not keep_z:
                    log["actions"].append("type %d: Metallicity column 0 of %d kept" % (t, z.shape[1]))
            else:
                o["Metallicity"] = np.zeros(k_); log["actions"].append("type %d: Metallicity 0 (missing)" % t)
        if "KetjuChainID" in d:
            o["KetjuChainID"] = d["KetjuChainID"][keep]
    ids = np.concatenate([outd[t]["ParticleIDs"] for t in range(6) if outd[t]]); ch = np.concatenate([outd[t]["ParticleChildIDsNumber"] for t in range(6) if outd[t]])
    if idmap is None and ids.size and int(ids.max()) >= 2 ** 32:
        sys.exit("IDs reach 2^32 (largest %d): build an ID map over all snapshots (--build-id-map) and pass --id-map" % int(ids.max()))
    rec = np.empty(ids.size, dtype=[("i", np.uint64), ("c", np.uint64)]); rec["i"] = ids; rec["c"] = ch
    ndup = int(ids.size - np.unique(rec).size)
    if ndup:
        sys.exit("%d duplicate (ID, child) keys: history and links need unique keys that persist between snapshots; ask for the run's child IDs" % ndup)
    box = float(H.get("BoxSize", 0)) * fl
    ext = max((float(np.abs(outd[t]["Coordinates"]).max()) for t in range(6) if outd[t]), default=0.0)
    if boxw is not None:
        box = float(boxw)
    elif not como and box < 2 * ext:
        box = 2 * ext; log["actions"].append("non-periodic run: BoxSize = twice the largest coordinate, %g (set the parameter file's BoxSize to it)" % box)
    npart = np.array([outd[t]["ParticleIDs"].size if outd[t] else 0 for t in range(6)], dtype=np.int64)
    fdt = np.float64 if dbl else np.float32
    with h5py.File(out, "w") as g:
        hd = g.create_group("Header")
        hd.attrs["Time"] = float(H.get("Time", 0.0)) * (1.0 if como else ft); hd.attrs["Redshift"] = float(H.get("Redshift", 0.0))
        hd.attrs["BoxSize"] = box; hd.attrs["HubbleParam"] = h
        hd.attrs["Omega_Matter"], hd.attrs["Omega_Lambda"], hd.attrs["Omega_Baryon"] = om, ol, ob
        lo = (npart % 2 ** 32).astype(np.uint32); hi = (npart >> 32).astype(np.uint32)
        hd.attrs["NumPart_ThisFile"] = lo; hd.attrs["NumPart_Total"] = lo; hd.attrs["NumPart_Total_HighWord"] = hi
        hd.attrs["MassTable"] = np.zeros(6); hd.attrs["NumFilesPerSnapshot"] = 1; hd.attrs["Flag_DoublePrecision"] = int(dbl)
        hd.attrs["UnitLength_In_CGS"] = KPC / h; hd.attrs["UnitMass_In_CGS"] = MSUN10 / h; hd.attrs["UnitVelocity_In_CGS"] = KMS
        hd.attrs["ComovingIntegrationOn"] = como
        for t in range(6):
            if not outd[t]:
                continue
            gt = g.create_group("PartType%d" % t)
            for k, v in outd[t].items():
                gt.create_dataset(k, data=v.astype(fdt) if k in FLOATS else v)
    log["particles_per_type"] = npart.tolist(); log["box"] = box; log["Time"] = float(H.get("Time", 0.0)) * (1.0 if como else ft)
    print("CONVERTED %s -> %s: %s" % (a[0], out, json.dumps(log)))


if __name__ == "__main__":
    main()
