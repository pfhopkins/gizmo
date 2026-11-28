#!/usr/bin/env python3
"""Pre-flight for a post-processing run of SUBFIND_HBT + SUBCLUSTER + SUBCLOUD on a snapshot from another simulation.

usage: python3 preflight.py <snapshot.hdf5 | snapdir_NNN/ | first file snap_NNN.0.hdf5> [--linking-kpc B]

Opens one snapshot (all files of a multi-file snapshot), lists for every field the three finders need whether it is present,
under which name, and with which shape, reads the header and its units, checks that the particle keys (ID, child number) are
unique, and ends with one verdict line:
  READ AS IS          the GIZMO reader (RestartFlag 3) can read the file directly with the kit's configuration
  CONVERT             convert.py fixes the gaps (listed), then run on the converted file
  NOT SUPPORTED       a gap the converter cannot fix (listed); say what is needed
Exit code 0, 1, 2 for the three verdicts. Needs python3 with numpy and h5py; reads only."""
import sys, os, glob
import numpy as np, h5py

# GIZMO name first, then the names other codes use for the same quantity (converter maps them to the GIZMO name)
FIELDS = {
    "all": [("Coordinates", ["Coordinates"]), ("Velocities", ["Velocities"]), ("ParticleIDs", ["ParticleIDs"]), ("Masses", ["Masses"]),
            ("ParticleChildIDsNumber", ["ParticleChildIDsNumber"])],
    0: [("Density", ["Density"]), ("InternalEnergy", ["InternalEnergy"]), ("SmoothingLength", ["SmoothingLength", "KernelRadius", "Hsml"]),
        ("SGChemTracAbund", ["SGChemTracAbund", "ChemcoolTracAbund", "ChemicalAbundances"]), ("MolecularMassFraction", ["MolecularMassFraction", "H2Fraction", "GFM_H2Fraction"]),
        ("NeutralHydrogenAbundance", ["NeutralHydrogenAbundance", "HI"]), ("Metallicity", ["Metallicity", "GFM_Metallicity", "GFM_Metals"])],
    4: [("StellarFormationTime", ["StellarFormationTime", "GFM_StellarFormationTime", "BirthTime", "FormationTime"]),
        ("Metallicity", ["Metallicity", "GFM_Metallicity", "GFM_Metals"]), ("KetjuChainID", ["KetjuChainID"])],
}
NEED = {"Coordinates": "all finders", "Velocities": "binding energies", "ParticleIDs": "keys, history, links", "Masses": "all finders (or MassTable)",
        "ParticleChildIDsNumber": "keys of split cells / spawned stars (missing: 0; fine if the IDs are unique)", "Density": "SUBCLOUD selection",
        "InternalEnergy": "thermal energy in the binding (missing: 0)", "SmoothingLength": "SUBCLOUD linking (missing: computed by convert.py)",
        "SGChemTracAbund": "SUBCLOUD H2 selection (GIZMO/Arepo SGChem: column 0 = x_H2)", "MolecularMassFraction": "H2 in another form (only the density-only selection is supported for it)",
        "NeutralHydrogenAbundance": "reported only", "StellarFormationTime": "cluster ages, young mass, StellarMassFormed of clouds",
        "Metallicity": "cluster and cloud metallicity (column 0 = total Z is used)", "KetjuChainID": "KETJU runs only (force law of chain stars)"}


def files_of(path):
    if os.path.isdir(path):
        fs = sorted(glob.glob(os.path.join(path, "*.hdf5")))
    elif path.endswith(".0.hdf5"):
        fs = sorted(glob.glob(path[:-len("0.hdf5")] + "*.hdf5"), key=lambda s: int(s.rsplit(".", 2)[-2]))
    else:
        fs = [path]
    if not fs:
        sys.exit("no snapshot file at %s" % path)
    return fs


def attrs(h):
    return {k: (v.decode() if isinstance(v, bytes) else v) for k, v in h.attrs.items()}


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    blink = float(a[a.index("--linking-kpc") + 1]) if "--linking-kpc" in a else None
    fs = files_of(a[0]); f0 = h5py.File(fs[0], "r"); H = attrs(f0["Header"])
    P = attrs(f0["Parameters"]) if "Parameters" in f0 else {}
    print("PREFLIGHT %s (%d file%s)" % (a[0], len(fs), "s" if len(fs) > 1 else ""))
    ntot = np.array(H.get("NumPart_Total", [0] * 6), dtype=np.int64) + (np.array(H.get("NumPart_Total_HighWord", [0] * 6), dtype=np.int64) << 32)
    mt = np.array(H.get("MassTable", [0] * 6), dtype=np.float64)
    print("header: Time %s  Redshift %s  BoxSize %s  HubbleParam %s  Omega_Matter %s  Omega_Lambda %s" % (H.get("Time"), H.get("Redshift"), H.get("BoxSize"), H.get("HubbleParam"),
          H.get("Omega_Matter", H.get("Omega0")), H.get("Omega_Lambda", H.get("OmegaLambda"))))
    print("particles per type %s, MassTable %s" % (ntot.tolist(), mt.tolist()))
    como = H.get("ComovingIntegrationOn", P.get("ComovingIntegrationOn"))
    print("comoving integration: %s" % ("not in the file (cosmological if Redshift > 0 and Time < 1: decide by hand)" if como is None else int(como)))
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
        print("units: NOT IN THE FILE: ask the author; the kit assumes kpc/h, 1e10 Msun/h, km/s unless told otherwise")
    std = ul is not None and abs(ul / 3.085678e21 - 1) < 1e-3 and abs(um / 1.989e43 - 1) < 1e-3 and abs(uv / 1e5 - 1) < 1e-3
    print("units are the kit's standard (kpc/h, 1e10 Msun/h, km/s): %s" % ("yes" if std else ("no: convert.py rescales" if ul else "unknown")))
    # fields
    gaps_conv, gaps_hard, notes = [], [], []
    present = {}
    for t in range(6):
        if ntot[t] == 0:
            continue
        g = f0.get("PartType%d" % t)
        if g is None:
            gaps_hard.append("PartType%d missing in the first file" % t); continue
        want = FIELDS["all"] + FIELDS.get(t, [])
        for gname, alts in want:
            hit = next((n for n in alts if n in g), None)
            present[(t, gname)] = hit
            shape = g[hit].shape if hit else None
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
                elif gname in ("Density",):
                    gaps_hard.append("type 0 Density missing (SUBCLOUD needs it; convert.py could estimate it only with a neighbour search: not built)")
                elif gname == "SmoothingLength":
                    gaps_conv.append("type 0 SmoothingLength: computed from mass and density")
                elif gname == "ParticleChildIDsNumber":
                    notes.append("type %d: no child numbers (keys = (ID, 0))" % t)
                elif gname == "Masses":
                    gaps_conv.append("type %d Masses from MassTable" % t)
            elif hit != gname and gname not in ("MolecularMassFraction", "NeutralHydrogenAbundance"):
                gaps_conv.append("type %d %s -> %s" % (t, hit, gname))
            if hit == "GFM_StellarFormationTime":
                notes.append("GFM_StellarFormationTime <= 0 marks wind particles in Arepo: convert.py drops them from type 4")
    # metallicity layout
    for t in (0, 4):
        hit = present.get((t, "Metallicity"))
        if hit and len(f0["PartType%d/%s" % (t, hit)].shape) > 1:
            gaps_conv.append("type %d Metallicity has %d columns: the kit's build reads one (total Z, column 0)" % (t, f0["PartType%d/%s" % (t, hit)].shape[1]))
    if not std and ul is not None:
        gaps_conv.append("units rescaled to kpc/h, 1e10 Msun/h, km/s")
    if len(fs) > 1:
        gaps_conv.append("%d files joined into one" % len(fs))
    for t in (2, 3):
        if ntot[t] > 0:
            notes.append("type %d holds %d particles (old disk / bulge stars of merger ICs?): they join the FOF groups (FOF_SECONDARY_LINK_TYPES) but are not cluster candidates (only type 4)" % (t, ntot[t]))
    # H2
    h2 = present.get((0, "SGChemTracAbund")); h2o = present.get((0, "MolecularMassFraction"))
    if h2:
        print("H2: %s present: default selection possible with an SGCHEM build (the run's own config), density-only with the kit's generic build" % h2)
    elif h2o:
        print("H2: %s present, not in SGChem form: the generic build selects by density only (an input block for it is not built)" % h2o)
    else:
        print("H2: none: use the density-only SUBCLOUD variant (finder_kit_density_only.params)")
    # keys
    ids = []; ch = []
    for fn in fs:
        with h5py.File(fn, "r") as f:
            for t in range(6):
                g = f.get("PartType%d" % t)
                if g is None or "ParticleIDs" not in g:
                    continue
                ids.append(g["ParticleIDs"][...].astype(np.uint64))
                ch.append(g["ParticleChildIDsNumber"][...].astype(np.uint64) if "ParticleChildIDsNumber" in g else np.zeros(g["ParticleIDs"].shape[0], np.uint64))
    ids = np.concatenate(ids); ch = np.concatenate(ch); key = (ids << np.uint64(32)) | ch
    ndup = int(key.size - np.unique(key).size); nmax = int(ids.max()) if ids.size else 0
    print("keys: %d particles, %d duplicate (ID, child) keys, largest ID %d" % (key.size, ndup, nmax))
    if ndup:
        gaps_conv.append("%d duplicate keys: convert.py gives the duplicates child numbers 1, 2, ... (FOF_UNIQUE_KEY_CHECK would stop the run)" % ndup)
    if nmax >= 2 ** 32:
        gaps_conv.append("IDs reach 2^32 (largest %d): the finder keeps 64-bit IDs, but the check tools pack (ID, child) into 64 bits: renumber with one ID map over all snapshots (convert.py --build-id-map, then --id-map)" % nmax)
    # linking length
    if ntot[1] > 0:
        g = f0["PartType1"]; mdm = float(g["Masses"][0]) if "Masses" in g else mt[1]
        Gc = 43007.1; H0 = 0.1; om = float(H.get("Omega_Matter", H.get("Omega0", 1.0)) or 1.0); ob = float(H.get("Omega_Baryon", 0.0) or 0.0)
        if como in (0, None) and not (float(H.get("Redshift", 0)) > 0):
            om, ob = 1.0, 0.0
        rho = (om - (ob if ntot[0] > 0 else 0.0)) * 3 * H0 * H0 / (8 * np.pi * Gc)
        if ul is not None and not std:
            print("linking length: computed after conversion (run preflight.py on the converted file)")
        else:
            l = (mdm / rho) ** (1 / 3.)
            print("FOF: LINKLENGTH=0.2 gives %.4g kpc/h with these Omega (non-cosmological: Omega0 1, OmegaBaryon 0)%s" % (0.2 * l, "" if blink is None else "; for %g kpc/h set LINKLENGTH=%.4g" % (blink, blink / l)))
    verdict = 2 if gaps_hard else (1 if gaps_conv else 0)
    for x in notes:
        print("NOTE " + x)
    for x in gaps_conv:
        print("CONVERT " + x)
    for x in gaps_hard:
        print("MISSING " + x)
    print("VERDICT " + ["READ AS IS", "CONVERT (python3 convert.py ...)", "NOT SUPPORTED (see MISSING)"][verdict])
    sys.exit(verdict)


if __name__ == "__main__":
    main()
