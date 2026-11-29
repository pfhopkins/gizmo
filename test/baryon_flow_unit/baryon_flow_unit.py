#!/usr/bin/env python3
"""Unit test of scripts/baryon_flow_tables.py on two hand-made outputs (masses exact in float32).
P: subhalo 0 = gas A 1, B 1, D 1, E 0.5, star S 0.5; subhalo 1 = gas F 2, G 1; outside: gas C 1.
N: A 0.625 + split child A' 0.5 (gain 0.125); B 0.75 and its spawned star T 0.25 (loss 0.25, star formed 0.25);
   S 0.4375 and its SN cell s' 0.0625; C now in subhalo 0 (accreted 1); D outside (lost 1); E merged away (loss 0.5);
   F moved to subhalo 0 (exchange 2); G stays in subhalo 1; H new without ancestor 0.25 in subhalo 0; a Stella SN ejecta cell
   g' 0.0625 of S, keyed from the gas template G (7, 2), in subhalo 0, listed in SNEjectaCells (STL-510): spawned in place.
   Control without the SNEjectaCells record: g' is booked as gas from subhalo 1 (the class the record corrects).
Bars: every In / Out class, mass before / now, exchange row and the birth-record host equal the hand values to 1e-12;
control: a catalogue mass off by 1e-3 is reported as a failure (exit code 1)."""
import os, subprocess, sys, tempfile
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "..", "scripts", "baryon_flow_tables.py")

P_GAS = [(1, 0, 1.0, 0), (2, 0, 1.0, 0), (4, 0, 1.0, 0), (5, 0, 0.5, 0), (3, 0, 1.0, -1), (6, 0, 2.0, 1), (7, 0, 1.0, 1)]
P_STAR = [(8, 0, 0.5, 0)]
N_GAS = [(1, 0, 0.625, 0), (1, 1, 0.5, 0), (2, 0, 0.75, 0), (8, 1, 0.0625, 0), (3, 0, 1.0, 0), (4, 0, 1.0, -1), (6, 0, 2.0, 0),
         (7, 0, 1.0, 1), (9, 0, 0.25, 0), (7, 2, 0.0625, 0)]
N_STAR = [(2, 2, 0.25, 0), (8, 0, 0.4375, 0)]


TU_MYR = 3.085678e21 / 1.0e5 / 3.15576e13  # code time unit [Myr]


def write_output(d, num, gas, star, prev, time, catmass_bias=0.0):
    with h5py.File(os.path.join(d, "snapshot_%03d.hdf5" % num), "w") as f:
        hd = f.create_group("Header"); hd.attrs["Time"] = time
        hd.attrs["UnitLength_In_CGS"] = 3.085678e21; hd.attrs["UnitVelocity_In_CGS"] = 1.0e5; hd.attrs["HubbleParam"] = 1.0
        for t, lst in ((0, gas), (4, star)):
            g = f.create_group("PartType%d" % t)
            g["ParticleIDs"] = np.array([r[0] for r in lst], np.uint32); g["ParticleChildIDsNumber"] = np.array([r[1] for r in lst], np.uint32)
            g["Masses"] = np.array([r[2] for r in lst], np.float32)
    os.makedirs(os.path.join(d, "groups_%03d" % num), exist_ok=True)
    with h5py.File(os.path.join(d, "groups_%03d" % num, "fof_subhalo_tab_%03d.hdf5" % num), "w") as f:
        ns = 2; lt = np.zeros((ns, 6), np.int64); ot = np.zeros((ns, 6), np.int64); mt = np.zeros((ns, 6))
        for t, lst in ((0, gas), (4, star)):
            ids, ch = [], []
            for s in range(ns):
                mem = [r for r in lst if r[3] == s]
                ot[s, t] = len(ids); lt[s, t] = len(mem); mt[s, t] = sum(r[2] for r in mem)
                ids += [r[0] for r in mem]; ch += [r[1] for r in mem]
            g = f.create_group("IDs/PartType%d" % t)
            g["ParticleIDs"] = np.array(ids, np.uint64); g["ParticleChildIDsNumber"] = np.array(ch, np.uint64)
        mt[0, 0] += catmass_bias
        f["Subhalo/SubhaloLenType"] = lt; f["Subhalo/SubhaloOffsetType"] = ot; f["Subhalo/SubhaloMassType"] = mt
        f["Subhalo/SubhaloNrPrev"] = np.array(prev, np.int64)


def run(bias, ejecta=True):
    d = tempfile.mkdtemp(prefix="baryon_flow_unit_")
    write_output(d, 0, P_GAS, P_STAR, [-1, -1], 0.1)
    write_output(d, 1, N_GAS, N_STAR, [0, 1], 0.2, bias)
    with h5py.File(os.path.join(d, "birth_records_001.hdf5"), "w") as f:
        f.attrs["NumRecords"] = 1
        f["ParentIDs"] = np.array([2], np.uint64); f["ParentChildIDsNumber"] = np.array([0], np.uint64)
        f["ParticleIDs"] = np.array([2], np.uint64); f["ParticleChildIDsNumber"] = np.array([2], np.uint64); f["BirthMass"] = np.array([0.25])
        f["FormationTime"] = np.array([0.2 - 3.0 / TU_MYR]); f["BirthMassIMF_Msun"] = np.array([2.0])  # age 3 Myr, IMF mass 2 Msun
        if ejecta:
            g = f.create_group("SNEjectaCells")
            g["ParticleIDs"] = np.array([7], np.uint64); g["ParticleChildIDsNumber"] = np.array([2], np.uint64)
            g["StarIDs"] = np.array([8], np.uint64); g["StarChildIDsNumber"] = np.array([0], np.uint64)
            g["Time"] = np.array([0.15]); g["Mass"] = np.array([0.0625])
    r = subprocess.run([sys.executable, TOOL, d, "0", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)  # python 3.6
    print(r.stdout.strip()); print(r.stderr.strip())
    return d, r.returncode


def main():
    fails = 0

    def check(name, got, want):
        nonlocal fails
        ok = np.allclose(np.asarray(got, float), np.asarray(want, float), rtol=0, atol=1e-12)
        fails += not ok
        print("%s %s: got %s want %s" % ("PASS" if ok else "FAIL", name, np.round(np.asarray(got, float), 12).tolist(), want))
    d, rc = run(0.0)
    check("exit code", rc, 0)
    with h5py.File(os.path.join(d, "groups_001", "baryon_flow_001.hdf5"), "r") as f:
        g = f["Subhalo"]
        check("mass before", g["MassBefore"][:], [4.0, 3.0]); check("mass now", g["MassNow"][:], [5.9375, 1.0])
        #           outside gas, outside stars, gas other, stars other, new, stars formed, gas spawned, gas gain
        check("In[0]", g["In"][0], [1.0, 0, 2.0, 0, 0.25, 0.25, 0.125, 0.125]); check("In[1]", g["In"][1], [0] * 8)
        #           gas lost, stars lost, gas to other, stars to other, gas loss in place, star mass loss
        check("Out[0]", g["Out"][0], [1.0, 0, 0, 0, 0.75, 0.0625]); check("Out[1]", g["Out"][1], [0, 0, 2.0, 0, 0, 0])
        check("residual", g["Residual"][:], [0, 0])
        rows = {(a, b): (x, y) for a, b, x, y in zip(g["ExchangeFrom"][:], g["ExchangeTo"][:], g["ExchangeGasMass"][:], g["ExchangeStarMass"][:])}
        want = {(-1, 0): (1.25, 0), (0, -1): (1.0, 0), (0, 0): (2.0, 0.6875), (1, 0): (2.0, 0), (1, 1): (1.0, 0)}
        check("exchange keys", [len(set(rows) ^ set(want))], [0])
        for k, v in want.items():
            check("exchange %s" % (k,), rows.get(k, (np.nan, np.nan)), v)
        check("birth host", f["BirthRecords/HostSubhaloNr"][:], [0]); check("birth mass from progenitor", g["BirthMassOfStarsFormedFromProgenitor"][:], [0.25, 0])
        # star (2, 2) of subhalo 0, age 3 Myr, IMF mass 2 Msun: nothing in 1 Myr, 2 Msun / window in 5, 10, 20, 40 Myr
        check("SFR windows", f.attrs["SFRWindowsMyr"], [1, 5, 10, 20, 40])
        check("SFR subhalo 0 [Msun/yr]", f["Subhalo/SFR_Msun_per_yr"][0], [0, 4e-7, 2e-7, 1e-7, 5e-8])
        check("SFR subhalo 1", f["Subhalo/SFR_Msun_per_yr"][1], [0, 0, 0, 0, 0])
    d, rc = run(0.0, ejecta=False)
    with h5py.File(os.path.join(d, "groups_001", "baryon_flow_001.hdf5"), "r") as f:
        g = f["Subhalo"]
        check("control without the ejecta record: In[0]", g["In"][0], [1.0, 0, 2.0625, 0, 0.25, 0.25, 0.0625, 0.125])
        check("control without the ejecta record: In[1], Out[1]", np.concatenate([g["In"][1], g["Out"][1]]), [0] * 7 + [0.0625] + [0, 0, 2.0625, 0, 0, 0])
        check("control without the ejecta record: residual", g["Residual"][:], [0, 0])
    d, rc = run(1e-3)
    check("control: wrong catalogue mass fails", rc, 1)
    print("baryon_flow_unit: %s (%d failures)" % ("PASS" if fails == 0 else "FAIL", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
