"""stella_ic_star_read: a fresh start (RestartFlag 0) with INPUT_READ_STELLA_STARS keeps the single stars of the initial conditions.

Problem: the gas of the Sedov SN test (12^3 lattice of 1 Msun cells at n_H = 10, about 100 K, at rest) with single stars in
PartType4 (make_stella_ic_star_read_ics.py), 2 ranks, TimeMax 2.375e-6 (largest step 5.9375e-7, the Sedov test's timeline).
The reference is the stellar tables.

Bars:
- a 12 Msun star (Z 0.014) aged to die 1.5e-6 after the start (the build of this run has no winds, so the mass at the trigger is
  its birth mass, 12 = ejecta + remnant) explodes within one MaxSizeTimestep after its table death time
  (formation time + t_PMS + lifetime), at 1.78125e-6 (the first star step after it, as the Sedov SN test); its event record has
  the table's remnant type and remnant mass and ejects the rest of its 12 Msun with 1e51 erg; the energy step trace books it
  at that SYNC;
- snapshot_000 holds the IC values of the single stars bit for bit (formation time included) and their records (drawn mass > 0);
  their Metallicity is their birth metallicity (0.014, to 1e-12) although the ICs give them 0.02 and InitMetallicity is 0.5 solar
  (0.007), with and without GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY;
- a Type 4 particle that is not a single star gets the formation time it gets without the flag, bit for bit: the deterministic
  draw -2 InitStellarAge x U[0,1) of init.cc (particle_random_number, replicated here), or 0 in a build without
  INIT_STELLAR_METALS_AGES_DEFINED;
- a white dwarf from the ICs fires no Type Ia at the start (its record starts empty, as at formation); with the Type Ia hazard
  scaled up (TEST_SINGLE_STARS_TYPE_IA_RATE_MULTIPLIER) it fires one, which needs its age over 40 Myr: the Type Ia clock runs
  from the read formation time;
- a 40 Msun star half way through its life, from ICs without SingleStarLastWindLogAge / SingleStarBirthMass, owes no wind at the
  start: snapshot_000 holds the derived state (last wind age = its table age, birth mass = mass + the table's cumulative wind),
  its first wind delivery is the table's wind between its age at the start and at the delivery (rel 1e-6, tables read as GIZMO
  does) and under 1 % of its past wind, the energy trace books wind energy, and it does not die;
- a white dwarf after its Type Ia (event bits 3 = supernova done + white dwarf) reads back unchanged and fires nothing, also under
  the raised Type Ia rate;
- the same star with 0 in both SingleStarLastWindLogAge and SingleStarBirthMass is put back on its track from the tables (one line),
  with the same first delivery, while a newborn star with 0 is left as it is; and the same star from a two-file IC whose other file
  holds a plain Type 4 particle without any SingleStar* dataset (that particle: init.cc's draw);
- of two living wind stars whose ICs hold a SingleStarBirthMass, the one off by 0.5 Msun from mass + table wind returned gets one
  warning line (count 1, the difference), and the run goes on with it; no warning where the wind state is derived;
- ICs without SingleStarDrawnMass (an old FIRE-style IC: plain Type 4 particles) run: one line says no Type 4 particle is a single
  star, and the Type 4 particles get init.cc's draw as without the flag;
- initial conditions that lack a needed dataset of a single star, or carry an invalid star (event bits 4, a formation time after
  TimeBegin, a formation scale factor 0 under ComovingIntegrationOn, ...), stop the run before "Reading done" with a message.

Inputs: tables from GIZMO_STELLA_TABLES_DIR (else scripts/get_stella_tables.sh)."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from gizmo.test import build_gizmo_for_test, get_stellar_evolution_tables, mpi_launch_command

NAME = "stella_ic_star_read"
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "treecol_pixels"))
import make_stella_ic_star_read_ics as mk  # noqa: E402
from stella_table_bands import Tables  # noqa: E402

RANKS = 2
PLAIN = ("SingleStarDrawnMass", "SingleStarBirthMetallicity", "SingleStarEventBits", "SingleStarBirthMass", "SingleStarLastWindLogAge")
RUN_TIMEOUT = 600  # s
MAX_STEP = 1.0e-6  # MaxSizeTimestep
T_SN = 1.78125e-6  # first star step after the death at 1.5e-6 (largest step TimeMax / 4 = 5.9375e-7), as the Sedov SN test
# + GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY, as in the Stella production Configs: the other branch of init.cc's IC metallicity
WIND_IA_FLAGS = ("GALSF_RESOLVEDISM_WINDS", "GALSF_RESOLVEDISM_WINDS_CONTINUOUS", "TEST_SINGLE_STARS_TYPE_IA_RATE_MULTIPLIER=(1.e8)",
                 "GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY")
UNIT_TIME_IN_GYR = (3.085678e21 / 1.0) / 1.0e5 / (1.e9 * 3.155e7)  # constants.h, HubbleParam 1
INIT_STELLAR_AGE_GYR = 10.0  # InitStellarAge of the parameter file
STAR_FIELDS = ("Coordinates", "Velocities", "Masses", "StellarFormationTime", "SingleStarDrawnMass", "SingleStarBirthMetallicity",
               "SingleStarEventBits", "SingleStarLastWindLogAge", "SingleStarBirthMass")
UNIT_E = 1.989e43 * 1e10  # erg per code energy


def build(tag, flags=(), config_file="Config.sh"):
    build_gizmo_for_test(NAME, extra_config_flags=flags, config_file=config_file)
    shutil.move(HERE / "GIZMO", HERE / f"GIZMO_{tag}")
    return HERE / f"GIZMO_{tag}"


def run(binary, tag, tables_file, write_ics, params=None):
    """write the ICs (write_ics(path) -> star IDs) and run them, with the parameters in params ({name: value}) replaced or added; returns
    (return code, output dir, log text, star IDs)"""
    d = HERE / f"run_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    ids = write_ics(str(d / "ics.hdf5"))
    p = (HERE / f"{NAME}.params").read_text().replace("BoxSize                      SET_BY_TEST", f"BoxSize                      {mk.BOX!r}")
    for k, v in (params or {}).items():
        p, n = re.subn(rf"^{k}\s.*$", f"{k} {v}", p, flags=re.M)
        p = p if n else p + f"{k} {v}\n"
    (d / f"{NAME}.params").write_text(p.replace("StellarTablesFile            SET_BY_TEST", f"StellarTablesFile            {tables_file}"))
    with open(d / "run.out", "w") as o:
        rc = subprocess.run(mpi_launch_command(RANKS) + [str(binary), f"{NAME}.params"], cwd=d, stdout=o, stderr=subprocess.STDOUT,
                            env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=RUN_TIMEOUT).returncode
    return rc, d / "output", (d / "run.out").read_text(), ids


def by_id(fname, ptype=4):
    with h5py.File(fname, "r") as f:
        g = f[f"PartType{ptype}"]
        ids = g["ParticleIDs"][:]
        return {k: {int(i): g[k][n] for n, i in enumerate(ids)} for k in g.keys()}


def event_rows(out, star_id, kind=None):
    """rows of single_star_events.txt for one star: time ID kind remnant_type M_drawn M_trigger M_ejecta M_remnant E M_Z
    residual no_deposit_steps; optionally of one kind (1 SN, 2 AGB, 3 wind, 4 Ia)"""
    f = out / "single_star_events.txt"
    if not f.exists():
        return []
    rows = [l.split() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return [r for r in rows if int(r[1]) == star_id and (kind is None or int(r[2]) == kind)]


def sync_lines(out):
    rows = []
    for line in open(out / "energy_step_trace.txt"):
        if line.startswith("SYNC"):
            rows.append(dict(t.split("=", 1) for t in line.split()[1:]))
    return rows


def stochastic_age(star_id, pos):
    """init.cc's formation time of a Type 4 particle that is not a single star: -2 InitStellarAge / UNIT_TIME_IN_GYR x
    particle_random_number(i, gizmo_loop_rng_salt("initial_stellar_age"), 0, 0), in the code's order of operations
    (declarations/gpu_rng.h, system/system.cc; key = identity (ID, child 0, generation 0), type 4, single-precision position)"""
    M = (1 << 64) - 1

    def splitmix(x):
        z = (x + 0x9e3779b97f4a7c15) & M
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & M
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & M
        return z ^ (z >> 31)

    def combine(s, v):
        return splitmix((s ^ v) & M)

    def bits(x):
        return int(np.array([x], dtype=np.float64).view(np.uint64)[0])

    salt = 0xcbf29ce484222325
    for ch in b"initial_stellar_age":
        salt = ((salt ^ ch) * 0x100000001b3) & M
    cx, cy, cz = (bits(float(np.float32(x))) for x in pos)
    h = (cx * 0x9E3779B97F4A7C15) & M
    h ^= (cy + 0xBF58476D1CE4E5B9 + ((h << 6) & M) + (h >> 2)) & M
    h ^= (cz + 0x94D049BB133111EB + ((h << 6) & M) + (h >> 2)) & M
    h ^= h >> 31
    key = combine(combine(combine(combine(combine(0, 0), 0), star_id), 4), h)
    counter = combine(combine(salt, 0), 0)
    k = ((key << 32) | (key >> 32)) & M
    r = (splitmix(splitmix(k ^ counter)) >> 11) * (1.0 / 9007199254740992.0)
    return -2.0 * INIT_STELLAR_AGE_GYR / UNIT_TIME_IN_GYR * r


@pytest.fixture(scope="module")
def tables():
    return get_stellar_evolution_tables()["StellarTablesFile"]


@pytest.fixture(scope="module")
def base(tables):
    """Sedov SN test flags + INPUT_READ_STELLA_STARS: the 12 Msun star, a Type 4 that is not a single star and a white dwarf
    (Metallicity 0.02 in the ICs); and the ICs that must stop the run"""
    b = build("base")
    st = mk.stars(tables)
    full = [st["sn_star"], st["other"], st["wd"]]
    r = {"stars": st}
    r["gas"] = run(b, "gas_only", tables, lambda p: mk.make_ics(p, []))
    with h5py.File(r["gas"][1] / "snapshot_000.hdf5", "r") as f:  # Metallicity of this build's width, total Z 0.02 (birth Z 0.014)
        zcol = np.zeros((3,) + f["PartType0/Metallicity"].shape[1:])
    zcol.reshape(3, -1)[:, 0] = 0.02
    r["zcol"] = zcol
    r["r0"] = run(b, "flag0", tables, lambda p: mk.make_ics(p, full, star_metallicity=zcol))
    r["ic"] = HERE / "run_flag0" / "ics.hdf5"
    dead = dict(st["sn_star"], tform=st["sn_star"]["tform"] - 2.0 * mk.T_DEATH_CODE)
    r["fire"] = run(b, "fire_style", tables, lambda p: mk.make_ics(p, [st["sn_star"], st["other"]], drop=PLAIN))
    bad = {"no_age": dict(drop=("StellarFormationTime",)),
           "no_birth_z": dict(drop=("SingleStarBirthMetallicity",)),
           "negative_age": dict(alter={"StellarFormationTime": [1e-6, -1e-4, st["wd"]["tform"]]}),
           "bad_event_bits": dict(alter={"SingleStarEventBits": [0.0, 0.0, 4.0]})}
    r["bad"] = {k: run(b, f"bad_{k}", tables, lambda p, kw=kw: mk.make_ics(p, full, **kw)) for k, kw in bad.items()}
    r["bad"]["dead_on_arrival"] = run(b, "bad_dead_on_arrival", tables, lambda p: mk.make_ics(p, [dead, st["other"], st["wd"]]))
    comoving = {"ComovingIntegrationOn": 1, "TimeBegin": 0.5, "TimeMax": 0.51, "TimeBetSnapshot": 1.1, "TimeOfFirstSnapshot": 0.5,
                "SofteningGasMaxPhys": 1.0e-7, "SofteningHaloMaxPhys": 0.05, "SofteningDiskMaxPhys": 0.02, "SofteningBulgeMaxPhys": 0.02,
                "SofteningStarsMaxPhys": 1.0e-4, "SofteningBndryMaxPhys": 0.005}
    r["bad"]["comoving_zero"] = run(b, "bad_comoving_zero", tables, lambda p: mk.make_ics(p, [dict(st["sn_star"], tform=0.0)]), comoving)
    return r


@pytest.fixture(scope="module")
def winds(tables):
    """+ winds, a scaled-up Type Ia hazard and IC elements from the IC metallicity: the 40 Msun star without its wind state
    (IC Metallicity 0.02, one column); the white dwarf alone"""
    b = build("winds_ia", WIND_IA_FLAGS)
    st = mk.stars(tables)
    ws = st["wind_star"]
    away = (0.25 * mk.BOX + 0.37 * mk.DX,) * 3
    t_pms, _, _, _ = mk.table_star(tables, 40.0)
    la0 = np.log10(max(-ws["tform"] * UNIT_TIME_IN_GYR * 1e9 - t_pms, 100.0))
    mb = 40.0 + Tables(tables).wind_cumulative(40.0, mk.Z0, la0) + 0.5  # 0.5 Msun more than mass + the wind returned
    return {"stars": st, "wind": run(b, "wind", tables, lambda p: mk.make_ics(p, [ws], star_metallicity=[0.02])),
            # + a second wind star whose read birth mass is consistent (no warning for it)
            "wind_mb": run(b, "wind_mb", tables, lambda p: mk.make_ics(p, [ws, dict(ws, x=away)], alter={"SingleStarBirthMass": [mb, mb - 0.5],
                                                                                                         "SingleStarLastWindLogAge": [la0, la0]})),
            # + a newborn wind star (age 0) with 0 in both: on its track already, left as it is
            "wind_zero": run(b, "wind_zero", tables, lambda p: mk.make_ics(p, [ws, dict(ws, x=away, tform=0.0)],
                                                                          alter={"SingleStarBirthMass": [0.0, 0.0], "SingleStarLastWindLogAge": [0.0, 0.0]})),
            # two IC files: the wind star without its wind state in file 0, a plain Type 4 particle (no SingleStar* datasets) in file 1
            "two_files": run(b, "two_files", tables, lambda p: mk.make_two_file_ics(p, [ws], [dict(st["other"], x=away)], drop1=PLAIN)),
            "ia": run(b, "ia", tables, lambda p: mk.make_ics(p, [st["wd"]])),
            "ia_done": run(b, "ia_done", tables, lambda p: mk.make_ics(p, [dict(st["wd"], bits=3)]))}


def test_runs_complete(base):
    for k in ("gas", "r0"):
        rc, out, log, _ = base[k]
        assert rc == 0 and "Final time=" in log, f"{k}: rc {rc}\n{log[-3000:]}"
    assert "INPUT_READ_STELLA_STARS: 2 single stars in the initial conditions keep their formation time and record" in base["r0"][2]


def test_supernova_at_its_table_death(base, tables):
    sid = base["r0"][3][0]
    t_pms, life, rtype, m_rem = mk.table_star(tables, 12.0)
    t_death = base["stars"]["sn_star"]["tform"] + (t_pms + life) / mk.YR_PER_CODE
    e = event_rows(base["r0"][1], sid, 1)
    print(f"table death at t = {t_death!r}; SN rows {e}")
    assert len(e) == 1
    t = float(e[0][0])
    assert 0 <= t - t_death <= MAX_STEP and t == T_SN
    assert int(e[0][3]) == rtype and float(e[0][4]) == 12.0 and float(e[0][5]) == 12.0
    assert abs(float(e[0][7]) - m_rem) < 1e-9 and abs(float(e[0][6]) - (12.0 - m_rem)) < 1e-9 and float(e[0][8]) == 1e51
    syncs = sync_lines(base["r0"][1])
    first = next((s["t"] for s in syncs if float(s.get("b_fb_sn", 0)) != 0), None)
    print(f"first SYNC record at t = {syncs[0]['t']}; first SYNC with b_fb_sn != 0: {first}; booked {float(syncs[-1]['b_fb_sn']) * UNIT_E:.6e} erg")
    assert first is not None and float(first) == t and abs(float(syncs[-1]["b_fb_sn"]) * UNIT_E / 1e51 - 1) < 1e-6


def test_snapshot_000_holds_the_ic_stars(base):
    ic, snap = by_id(base["ic"]), by_id(base["r0"][1] / "snapshot_000.hdf5")
    sid, oid, wid = base["r0"][3]
    for i in (sid, wid):
        for k in STAR_FIELDS:
            assert np.array_equal(np.asarray(snap[k][i]), np.asarray(ic[k][i])), f"ID {i} {k}: {snap[k][i]} vs IC {ic[k][i]}"
        assert snap["SingleStarDrawnMass"][i] > 0  # the record exists
        z = np.atleast_1d(snap["Metallicity"][i])[0]
        print(f"ID {i}: Metallicity {z!r}, birth Z {ic['SingleStarBirthMetallicity'][i]!r}, IC Metallicity {np.atleast_1d(ic['Metallicity'][i])[0]!r}")
        assert abs(z / ic["SingleStarBirthMetallicity"][i] - 1) < 1e-12  # the birth Z wins over the IC's 0.02
    assert np.atleast_1d(snap["Metallicity"][oid])[0] == 0.02  # not a single star: the IC's Metallicity, kept


def test_other_type4_gets_the_draw(base):
    _, oid, _ = base["r0"][3]
    snap = by_id(base["r0"][1] / "snapshot_000.hdf5")
    expect = stochastic_age(oid, base["stars"]["other"]["x"])
    got = snap["StellarFormationTime"][oid]
    print(f"other Type 4: formation time {got!r}, draw {expect!r}, IC {base['stars']['other']['tform']!r}")
    assert got == expect
    assert snap.get("SingleStarDrawnMass", {}).get(oid, 0) == 0  # no record


def test_ics_without_drawn_mass_have_no_single_stars(base):
    """an IC without SingleStarDrawnMass (plain Type 4 particles): no stop, one line, and init.cc's draw as without the flag"""
    rc, out, log, ids = base["fire"]
    assert rc == 0 and "Final time=" in log, log[-3000:]
    assert "INPUT_READ_STELLA_STARS: the ICs have no SingleStarDrawnMass: no Type 4 particle is treated as a single star (2 Type 4" in log
    snap = by_id(out / "snapshot_000.hdf5")
    for i, k in zip(ids, ("sn_star", "other")):
        got, expect = snap["StellarFormationTime"][i], stochastic_age(i, base["stars"][k]["x"])
        print(f"plain Type 4 {i}: formation time {got!r}, draw {expect!r}")
        assert got == expect and snap.get("SingleStarDrawnMass", {}).get(i, 0) == 0
    assert event_rows(out, ids[0]) == []


def test_white_dwarf_fires_no_type_ia_at_start(base):
    _, _, wid = base["r0"][3]
    assert event_rows(base["r0"][1], wid) == []
    last = sorted(base["r0"][1].glob("snapshot_*.hdf5"))[-1]
    assert by_id(last)["SingleStarEventBits"][wid] == 2


@pytest.mark.parametrize("case,message", [
    ("no_age", "have no StellarFormationTime dataset"),
    ("no_birth_z", "have no SingleStarBirthMetallicity dataset"),
    ("negative_age", "have a StellarFormationTime after TimeBegin"),
    ("bad_event_bits", "have SingleStarEventBits other than 0"),
    ("dead_on_arrival", "are alive (SingleStarEventBits 0) but older than their table lifetime"),
    ("comoving_zero", "have a formation scale factor of zero or below (ComovingIntegrationOn)"),
])
def test_invalid_ics_stop(base, case, message):
    rc, _, log, _ = base["bad"][case]
    assert rc != 0 and message in log and "Reading done" not in log, f"{case}: rc {rc}\n{log[-2000:]}"


@pytest.mark.parametrize("case", ["wind", "wind_zero", "two_files"])
def test_aged_wind_star_owes_no_past_wind(winds, tables, case):
    """wind: ICs without the wind-state datasets; wind_zero: ICs with 0 in both (put back on the track, with one line; a newborn
    star with 0 is left as it is); two_files: the star's file without the wind state, the other file without any SingleStar*"""
    rc, out, log, ids = winds[case]
    put_back = "INPUT_READ_STELLA_STARS: 1 living stars with an age had a SingleStarBirthMass or SingleStarLastWindLogAge of 0 or below"
    assert (put_back in log) == (case == "wind_zero")
    assert rc == 0 and "Final time=" in log, log[-3000:]
    wid, s = ids[0], winds["stars"]["wind_star"]
    tab = Tables(tables)
    t_pms, _, _, _ = mk.table_star(tables, 40.0)
    age_yr = lambda t: (t - s["tform"]) * UNIT_TIME_IN_GYR * 1e9  # noqa: E731
    la = lambda t: np.log10(max(age_yr(t) - t_pms, 100.0))  # noqa: E731
    snap = by_id(out / "snapshot_000.hdf5")
    la0, mb0 = snap["SingleStarLastWindLogAge"][wid], snap["SingleStarBirthMass"][wid]
    c0 = tab.wind_cumulative(40.0, mk.Z0, la(0.0))
    print(f"snapshot_000: last wind log age {la0!r} (expected {la(0.0)!r}), birth mass {mb0!r} (expected {40.0 + c0!r})")
    assert abs(la0 - la(0.0)) < 1e-9 and abs(mb0 / (40.0 + c0) - 1) < 1e-6
    rows = []
    for l in (out / "WINDinfo.txt").read_text().splitlines():
        w = l.split()
        if w and not l.startswith("#") and int(w[4]) == wid:
            rows.append((float(w[0]), float(w[6])))
    rows.sort()
    assert rows, "no wind delivery"
    t1, m1 = rows[0]
    expect = tab.wind_cumulative(40.0, mk.Z0, la(t1)) - c0
    print(f"first delivery at t {t1!r}: {m1!r} Msun, table {expect!r} Msun; past wind {c0!r} Msun")
    assert t1 > 0 and abs(m1 / expect - 1) < 1e-6 and m1 < 0.01 * c0
    assert float(sync_lines(out)[-1]["b_fb_wind"]) > 0
    assert event_rows(out, wid) == []
    last = sorted(out.glob("snapshot_*.hdf5"))[-1]
    assert by_id(last)["SingleStarEventBits"][wid] == 0
    if case == "wind_zero":  # the newborn star keeps its 0s
        nb = ids[1]
        print(f"newborn star: last wind log age {snap['SingleStarLastWindLogAge'][nb]!r}, birth mass {snap['SingleStarBirthMass'][nb]!r}")
        assert snap["SingleStarLastWindLogAge"][nb] == 0 and snap["SingleStarBirthMass"][nb] == 0
    if case == "two_files":  # the plain Type 4 particle of file 1: not a single star, init.cc's draw
        pid = ids[1]
        assert "INPUT_READ_STELLA_STARS: the ICs have no SingleStarDrawnMass: no Type 4 particle is treated as a single star (1 Type 4" in log
        assert "INPUT_READ_STELLA_STARS: 1 single stars in the initial conditions keep their formation time and record" in log
        got, expect = snap["StellarFormationTime"][pid], stochastic_age(pid, (0.25 * mk.BOX + 0.37 * mk.DX,) * 3)
        print(f"plain Type 4 of file 1: formation time {got!r}, draw {expect!r}")
        assert got == expect and snap.get("SingleStarDrawnMass", {}).get(pid, 0) == 0


def test_birth_z_wins_with_ic_elements(winds):
    """GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY (the Stella Configs' branch): the wind star's IC Metallicity 0.02 gives way
    to its birth Z 0.014"""
    rc, out, log, ids = winds["wind"]
    z = np.atleast_1d(by_id(out / "snapshot_000.hdf5")["Metallicity"][ids[0]])[0]
    print(f"wind star: Metallicity {z!r}, birth Z {mk.Z0!r}")
    assert abs(z / mk.Z0 - 1) < 1e-12


def test_type_ia_clock_from_read_age(winds):
    rc, out, log, ids = winds["ia"]
    assert rc == 0 and "Final time=" in log, log[-3000:]
    e = event_rows(out, ids[0], 4)
    print("Type Ia rows:", e)
    assert len(e) >= 1 and float(e[0][8]) == 1e51


def test_white_dwarf_after_its_type_ia(winds):
    """event bits 3 (supernova done + white dwarf) are accepted, read back unchanged, and fire nothing under the raised Ia rate"""
    rc, out, log, ids = winds["ia_done"]
    assert rc == 0 and "Final time=" in log, log[-3000:]
    snaps = sorted(out.glob("snapshot_*.hdf5"))
    bits = [by_id(f)["SingleStarEventBits"][ids[0]] for f in (snaps[0], snaps[-1])]
    print(f"white dwarf after its Ia: event bits {bits}, rows {event_rows(out, ids[0])}")
    assert bits == [3, 3] and event_rows(out, ids[0]) == []


def test_read_birth_mass_warning(winds):
    """a read SingleStarBirthMass 0.5 Msun above mass + table wind: one warning line with the difference, the run goes on with it;
    none where the wind state is derived"""
    rc, out, log, ids = winds["wind_mb"]
    assert rc == 0 and "Final time=" in log, log[-3000:]
    m = re.search(r"INPUT_READ_STELLA_STARS: warning: (\d+) living stars have a SingleStarBirthMass .* by up to (\S+) Msun", log)
    print("warning:", m and m.group(0))
    assert m and int(m.group(1)) == 1 and abs(float(m.group(2)) - 0.5) < 1e-4
    assert "INPUT_READ_STELLA_STARS: warning" not in winds["wind"][2]


def test_zero_age_path(tables):
    """a build without INIT_STELLAR_METALS_AGES_DEFINED: the other Type 4 particle gets 0, the single star keeps its IC age"""
    b = build("noinitages", config_file="Config_noinitages.sh")
    st = mk.stars(tables)
    rc, out, log, ids = run(b, "noinitages", tables, lambda p: mk.make_ics(p, [st["sn_star"], st["other"]]))
    assert rc == 0 and "Final time=" in log, log[-3000:]
    snap = by_id(out / "snapshot_000.hdf5")
    assert snap["StellarFormationTime"][ids[1]] == 0.0
    assert snap["StellarFormationTime"][ids[0]] == st["sn_star"]["tform"]
