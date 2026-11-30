#!/usr/bin/env python3
"""Pre-flight for a post-processing run of SUBFIND_HBT + SUBCLUSTER + SUBCLOUD on a snapshot from another simulation.

usage: python3 preflight.py <snapshot.hdf5 | snapdir_NNN/ | first file snap_NNN.0.hdf5> [--linking-kpc B]

Opens one snapshot (all files of a multi-file snapshot), lists for every field the three finders and the kit's check tools need whether
it is present, under which name and with which shape, reads the header and its units, checks that the particle keys (ID, child number)
are unique, and ends with one verdict line. Exit code:
  0  READ AS IS      the kit's build (Config_finder_kit.sh) reads the file directly in a snapshot run (RestartFlag 3)
  3  CONVERT         convert.py fixes the gaps listed as CONVERT; run on the converted file
  4  NOT SUPPORTED   a gap the converter cannot fix (listed as MISSING): what is needed is said there
  any other code: the script itself failed (traceback). Needs python3 with numpy and h5py; reads only."""
import sys, os, glob
import numpy as np, h5py

# GIZMO name first (what GIZMO's reader opens, file_io/io.cc), then the names other codes use for the same quantity
FIELDS = {
    "all": [("Coordinates", ["Coordinates"]), ("Velocities", ["Velocities"]), ("ParticleIDs", ["ParticleIDs"]), ("Masses", ["Masses"]),
            ("ParticleChildIDsNumber", ["ParticleChildIDsNumber"])],
    0: [("Density", ["Density"]), ("InternalEnergy", ["InternalEnergy"]), ("KernelMaxRadius", ["KernelMaxRadius", "SmoothingLength", "Hsml"]),
        ("SGChemTracAbund", ["SGChemTracAbund", "ChemcoolTracAbund", "ChemicalAbundances"]), ("MolecularMassFraction", ["MolecularMassFraction", "H2Fraction", "GFM_H2Fraction"]),
        ("NeutralHydrogenAbundance", ["NeutralHydrogenAbundance", "HI"]), ("Metallicity", ["Metallicity", "GFM_Metallicity"])],
    4: [("StellarFormationTime", ["StellarFormationTime", "GFM_StellarFormationTime", "BirthTime", "FormationTime"]),
        ("Metallicity", ["Metallicity", "GFM_Metallicity"]), ("KetjuChainID", ["KetjuChainID"])],
}
NEED = {"Coordinates": "all finders", "Velocities": "binding energies", "ParticleIDs": "keys, history, links", "Masses": "all finders (or MassTable)",
        "ParticleChildIDsNumber": "keys of split cells / spawned stars (GIZMO reads 0 if missing; the check tools need the dataset)",
        "Density": "SUBCLOUD selection", "InternalEnergy": "thermal energy in the binding (missing: 0)",
        "KernelMaxRadius": "SUBCLOUD linking and the start-up density (GIZMO's name; missing: computed by convert.py)",
        "SGChemTracAbund": "SUBCLOUD H2 selection (GIZMO/Arepo SGChem: column 0 = x_H2; SGCHEM build only)",
        "MolecularMassFraction": "H2 in another form (only the density-only selection can be used)", "NeutralHydrogenAbundance": "reported only",
        "StellarFormationTime": "cluster ages, young mass, stellar mass formed in clouds", "Metallicity": "cluster and cloud metallicity (total Z)",
        "KetjuChainID": "KETJU runs only (force law of chain stars)"}
VERDICT_CODE = {0: 0, 1: 3, 2: 4}


def files_of(path):
    if os.path.isdir(path):
        fs = glob.glob(os.path.join(path, "*.hdf5"))
        return sorted(fs, key=lambda s: int(os.path.basename(s).rsplit(".", 2)[-2]) if os.path.basename(s).count(".") >= 2 else 0)
    if path.endswith(".0.hdf5"):
        return sorted(glob.glob(path[:-len("0.hdf5")] + "*.hdf5"), key=lambda s: int(s.rsplit(".", 2)[-2]))
    return [path]


def attrs(h):
    return {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h.attrs.items()}


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    blink = float(a[a.index("--linking-kpc") + 1]) if "--linking-kpc" in a else None
    fs = files_of(a[0])
    if not fs or not os.path.exists(fs[0]):
        sys.exit("no snapshot file at %s" % a[0])
    F = [h5py.File(fn, "r") for fn in fs]; H = attrs(F[0]["Header"])
    P = attrs(F[0]["Parameters"]) if "Parameters" in F[0] else {}
    print("PREFLIGHT %s (%d file%s)" % (a[0], len(fs), "s" if len(fs) > 1 else ""))
    ntot = np.array(H.get("NumPart_Total", [0] * 6), dtype=np.int64) + (np.array(H.get("NumPart_Total_HighWord", [0] * 6), dtype=np.int64) << 32)
    mt = np.array(H.get("MassTable", [0] * 6), dtype=np.float64)
    print("header: Time %s  Redshift %s  BoxSize %s  HubbleParam %s  Omega_Matter %s  Omega_Lambda %s  Omega_Baryon %s" % (H.get("Time"), H.get("Redshift"), H.get("BoxSize"),
          H.get("HubbleParam"), H.get("Omega_Matter", H.get("Omega0")), H.get("Omega_Lambda", H.get("OmegaLambda")), H.get("Omega_Baryon", P.get("OmegaBaryon"))))
    print("particles per type %s, MassTable %s" % (ntot.tolist(), mt.tolist()))
    como = H.get("ComovingIntegrationOn", P.get("ComovingIntegrationOn"))
    print("comoving integration: %s" % ("NOT IN THE FILE: decide by hand (convert.py --comoving 0|1)" if como is None else int(como)))
    gaps_conv, gaps_hard, notes = [], [], []
    if como is None:
        gaps_conv.append("comoving or not is not in the file: give convert.py --comoving 0 or 1")
    dp = int(H.get("Flag_DoublePrecision", 0))
    print("Flag_DoublePrecision %d" % dp)
    if dp:
        gaps_conv.append("double-precision file: the kit's build reads single precision (read_ic.cc stops otherwise); convert.py writes float32 (or build with INPUT_IN_DOUBLEPRECISION and convert.py --double)")
    # units
    gz = {k: H[k] for k in ("UnitLength_In_CGS", "UnitMass_In_CGS", "UnitVelocity_In_CGS") if k in H}
    ar = {k: P[k] for k in ("UnitLength_in_cm", "UnitMass_in_g", "UnitVelocity_in_cm_per_s") if k in P}
    ar.update({k: H[k] for k in ("UnitLength_in_cm", "UnitMass_in_g", "UnitVelocity_in_cm_per_s") if k in H})
    h = float(H.get("HubbleParam", 1.0)) or 1.0
    if gz:
        ul, um, uv = gz.get("UnitLength_In_CGS"), gz.get("UnitMass_In_CGS"), gz.get("UnitVelocity_In_CGS")
        print("units (GIZMO header, 1/h included): length %s cm, mass %s g, velocity %s cm/s" % (ul, um, uv)); ul, um = ul * h, um * h
    elif ar:
        ul, um, uv = ar.get("UnitLength_in_cm"), ar.get("UnitMass_in_g"), ar.get("UnitVelocity_in_cm_per_s")
        print("units (Arepo / GADGET-4 parameters, per h): length %s cm, mass %s g, velocity %s cm/s" % (ul, um, uv))
    else:
        ul = um = uv = None
        print("units: NOT IN THE FILE: ask the author (convert.py --units); the kit assumes kpc/h, 1e10 Msun/h, km/s")
    std = ul is not None and abs(ul / 3.085678e21 - 1) < 1e-3 and abs(um / 1.989e43 - 1) < 1e-3 and abs(uv / 1e5 - 1) < 1e-3
    print("units are the kit's standard (kpc/h, 1e10 Msun/h, km/s): %s" % ("yes" if std else ("no: convert.py rescales" if ul else "unknown")))
    if not std and ul is not None:
        gaps_conv.append("units rescaled to kpc/h, 1e10 Msun/h, km/s")
    if len(fs) > 1:
        gaps_conv.append("%d files joined into one" % len(fs))
    # fields: for each type, the first file that holds particles of it
    present = {}
    for t in range(6):
        if ntot[t] == 0:
            continue
        g = next((f["PartType%d" % t] for f in F if "PartType%d" % t in f and "ParticleIDs" in f["PartType%d" % t] and f["PartType%d/ParticleIDs" % t].shape[0] > 0), None)
        if g is None:
            gaps_hard.append("type %d: %d particles in the header, none in the files" % (t, ntot[t])); continue
        for gname, alts in FIELDS["all"] + FIELDS.get(t, []):
            hit = next((n for n in alts if n in g), None); present[(t, gname)] = hit; shape = g[hit].shape if hit else None
            if gname == "Masses" and hit is None and mt[t] > 0:
                tag = "from MassTable (%g)" % mt[t]
            elif hit is None:
                tag = "MISSING"
            elif hit != gname:
                tag = "as %s %s (name differs)" % (hit, shape)
            else:
                tag = "present %s" % (shape,)
            print("  type %d %-25s %-45s %s" % (t, gname, tag, NEED.get(gname, "")))
            if hit is None:
                if gname in ("Coordinates", "Velocities", "ParticleIDs") or (gname == "Masses" and mt[t] == 0):
                    gaps_hard.append("type %d %s missing" % (t, gname))
                elif gname == "Density":
                    gaps_hard.append("type 0 Density missing (SUBCLOUD needs it; an estimate needs a neighbour search: not built)")
                elif gname == "KernelMaxRadius":
                    gaps_conv.append("type 0 KernelMaxRadius: computed from mass and density")
                elif gname == "ParticleChildIDsNumber":
                    gaps_conv.append("type %d ParticleChildIDsNumber: written as 0 (the check tools read it)" % t)
                elif gname == "Masses":
                    gaps_conv.append("type %d Masses from MassTable" % t)
                elif gname == "StellarFormationTime":
                    gaps_hard.append("type 4 StellarFormationTime missing: cluster ages, young mass and the stellar mass formed in clouds need it (ask for the field)")
                elif gname == "Metallicity":
                    gaps_conv.append("type %d Metallicity: written as 0 (metallicities in the catalogues then mean nothing)" % t)
            elif hit != gname and gname not in ("MolecularMassFraction", "NeutralHydrogenAbundance"):
                gaps_conv.append("type %d %s -> %s" % (t, hit, gname))
            if hit == "GFM_StellarFormationTime":
                notes.append("GFM_StellarFormationTime <= 0 marks wind particles in Arepo: convert.py drops them from type 4")
        for gname in ("Metallicity",):
            hit = present.get((t, gname))
            if hit and len(g[hit].shape) > 1:
                gaps_conv.append("type %d Metallicity has %d columns: the kit's build reads one (convert.py keeps column 0: check that it is total Z)" % (t, g[hit].shape[1]))
    if "GFM_Metals" in (F[0].get("PartType0") or {}) and not present.get((0, "Metallicity")):
        notes.append("Arepo GFM_Metals holds element fractions (H first), not total Z: give GFM_Metallicity, or Z = 1 - X_H - X_He by hand")
    for t in (2, 3):
        if ntot[t] > 0:
            notes.append("type %d holds %d particles (old disk / bulge stars of merger ICs, or low-resolution dark matter of a zoom): Config_finder_kit.sh links types 2, 3 to the groups; a zoom must remove them from FOF_SECONDARY_LINK_TYPES" % (t, ntot[t]))
    # H2
    h2 = present.get((0, "SGChemTracAbund")); h2o = present.get((0, "MolecularMassFraction"))
    if h2:
        print("H2: %s present: default selection possible with an SGCHEM build (the run's own config, OWN_CONFIG=1); the kit's build: density-only" % h2)
    elif h2o:
        print("H2: %s present, not in SGChem form: density-only selection (an input path for this field is not built)" % h2o)
    else:
        print("H2: none: density-only selection (finder_kit_density_only.params)")
    # keys
    ids, ch = [], []
    for f in F:
        for t in range(6):
            g = f.get("PartType%d" % t)
            if g is None or "ParticleIDs" not in g:
                continue
            ids.append(g["ParticleIDs"][...].astype(np.uint64))
            ch.append(g["ParticleChildIDsNumber"][...].astype(np.uint64) if "ParticleChildIDsNumber" in g else np.zeros(g["ParticleIDs"].shape[0], np.uint64))
    ids = np.concatenate(ids); ch = np.concatenate(ch); nmax = int(ids.max()) if ids.size else 0
    rec = np.empty(ids.size, dtype=[("i", np.uint64), ("c", np.uint64)]); rec["i"] = ids; rec["c"] = ch
    ndup = int(ids.size - np.unique(rec).size)
    print("keys: %d particles, %d duplicate (ID, child) keys, largest ID %d" % (ids.size, ndup, nmax))
    if ndup:
        gaps_hard.append("%d duplicate (ID, child) keys: the IDs do not identify particles, so history and links between snapshots cannot work (child numbers invented per snapshot would differ between snapshots); ask for the run's child IDs" % ndup)
    if nmax >= 2 ** 32:
        gaps_conv.append("IDs reach 2^32 (largest %d): the finder keeps 64-bit IDs, the check tools pack (ID, child) into 64 bits: one ID map over all snapshots (convert.py --build-id-map, then --id-map)" % nmax)
    # FOF linking length as structure/fof.cc computes it: mean primary (type 1) mass, (Omega_M - Omega_b) if there is gas
    if ntot[1] > 0:
        m1 = []
        for f in F:
            g = f.get("PartType1")
            if g is not None and g["ParticleIDs"].shape[0] > 0:
                m1.append(g["Masses"][...].astype(np.float64) if "Masses" in g else np.full(g["ParticleIDs"].shape[0], mt[1]))
        mdm = float(np.concatenate(m1).mean())
        nonco = como is not None and int(como) == 0
        om = 1.0 if nonco else float(H.get("Omega_Matter", H.get("Omega0", P.get("Omega0", 1.0))))
        ob = 0.0 if nonco else float(H.get("Omega_Baryon", P.get("OmegaBaryon", 0.0)))
        rho = (om - (ob if ntot[0] > 0 else 0.0)) * 3 * 0.1 * 0.1 / (8 * np.pi * 43007.1)
        if ul is not None and not std:
            print("FOF: linking length after conversion (run preflight.py on the converted file)")
        else:
            l = (mdm / rho) ** (1 / 3.)
            print("FOF: LINKLENGTH=0.2 gives %.4g kpc/h with Omega_M %g, Omega_b %g (the parameter file's values must be these)%s" % (0.2 * l, om, ob, "" if blink is None else "; for %g kpc/h set LINKLENGTH=%.4g" % (blink, blink / l)))
    verdict = 2 if gaps_hard else (1 if gaps_conv else 0)
    for x in notes:
        print("NOTE " + x)
    for x in gaps_conv:
        print("CONVERT " + x)
    for x in gaps_hard:
        print("MISSING " + x)
    print("VERDICT " + ["READ AS IS", "CONVERT (python3 convert.py ...)", "NOT SUPPORTED (see MISSING)"][verdict])
    sys.exit(VERDICT_CODE[verdict])


if __name__ == "__main__":
    main()
