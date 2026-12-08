"""Is the 1.15%-of-a-supernova remainder the documented default-build residual, or a real
feedback-coupling defect?

Orion, 2026-12-05: stella_dev docs/stella_options.md:309-312 records a 1-3% residual after hot
deposits as a strict expected failure of the DEFAULT build (test_default_build_integration_residual,
STL-55, STL-127), whose cure is HYDRO_EXACT_PAIR_FLUX_EXCHANGE + HYDRO_TIMESTEP_FROM_PAIR_FORCE
(the first auto-defines HYDRO_KICK_TOTAL_ENERGY_EXACT, precompiler_logic.h:2788-2790).
stella_dev's own feedback tests build with those flags for this reason.

Probe 1147909 measured, on gku test/energy_step_trace_sn: a step change of +1.15 to +1.39% of the
1e51 erg deposit appearing one or two steps after it, then flat, arm-invariant under
FORCE_EQUAL_TIMESTEPS, with merges, splits, spawns, outflow and E_mag all identically zero and
E_pot 8 orders too small to matter. That profile sits inside the documented 1-3%.

BAR, SET BEFORE THE RUN (Orion's, and I accept it): the post-deposit remainder must fall below
0.1% of the deposit in the cured arm. At 0.1% or above it is NOT the documented residual and
becomes a real feedback-coupling finding.

Two arms, because dropping MAGNETIC is itself a change: gku refuses the exact pair flux only
together with MAGNETIC (the #error at precompiler_logic.h:2792 sits inside #if defined(MAGNETIC)),
and this case's field is identically zero anyway, so both arms drop it and only the cure differs.
Without MAGNETIC there is no b_info_mhd_num, so the remainder reduces to int_res.

Verified before writing this: COOLING is on but so is COOLING_OPERATOR_SPLIT, so the
"(COOLING && !COOLING_OPERATOR_SPLIT)" exclusion does not bite, and nothing else on that
#error's exclusion list is in the build. The IC carries PartType4 StellarFormationTime,
SingleStarDrawnMass and SingleStarBirthMetallicity, so the RestartFlag 0 start keeps the
pre-aged star and the supernova still fires.

RestartFlag 0, not 2: Uli's rule, and the reason the case had no magnetic field at all
(init.cc:921 sets B only when RestartFlag == 0).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

import test_energy_step_trace_sn as C

HERE = Path(__file__).resolve().parent
CONFIG = "Config_nomhd.sh"
CURE = ("HYDRO_EXACT_PAIR_FLUX_EXCHANGE", "HYDRO_TIMESTEP_FROM_PAIR_FORCE")
ARMS = (("cure_off", ()), ("cure_on", CURE),
        # The missing cell of the 2x2 (Uli, 2026-12-05). Cured + equal steps removes the timestep
        # hierarchy while keeping the exact kick. Round-off here puts the 0.17% in the timebin
        # changes (cells changing bin, woken receivers); 0.17% again puts it in the deposit.
        # Orion's K5 already showed the exact kick closes to 1.2e-16 E0 under a 100x jump in u,
        # but every step of K5 was a sync, so it could not see a hierarchy either way.
        ("cure_equal", CURE + ("FORCE_EQUAL_TIMESTEPS",)))
BAR = 1.0e-3            # 0.1% of the deposit


def build_and_run_flag0(tag, flags):
    """The case's own build_and_run, with RestartFlag 0 instead of 2 and an alternative Config.
    Copied rather than called so the shipped test is untouched."""
    tables = C.get_stellar_evolution_tables()
    C.get_cooling_tables(str(C.HERE))
    C.build_gizmo_for_test(C.NAME, extra_config_flags=flags, config_file=CONFIG)
    d = C.HERE / tag
    shutil.rmtree(d, ignore_errors=True)
    (d / "output").mkdir(parents=True)
    tab = C.Tables(tables["StellarTablesFile"])
    lM, lZ = np.log10(C.M_STAR), np.log10(C.Z)
    age = tab._i2(tab.t_pms, lM, lZ) + tab._i2(tab.life, lM, lZ) - C.T_DEATH
    m_gas = C.N_H * 1.6726e-24 / 0.7065 * (3.085678e18 ** 3) / 1.989e33 * C.L ** 3 / C.NG ** 3
    C.make_treecol_pixels_ics(
        str(d / "output" / "snapshot_000.hdf5"), C.L, C.lattice(C.NG, C.L),
        [(C.M_STAR, age, (0.5 * C.L + 0.11, 0.5 * C.L + 0.07, 0.5 * C.L)),
         (C.M_WIND, C.AGE_WIND, (0.25 * C.L + 0.11, 0.25 * C.L + 0.07, 0.5 * C.L))],
        gas_mass=m_gas, z=C.Z, T=100.0, hsml=2 * C.L / C.NG,
        tracabund=np.tile([0.0, 1.0e-4, 0.0], (C.NG ** 3, 1)))
    for f in ("TREECOOL", "spcool_tables"):
        if (C.HERE / f).exists():
            os.symlink(C.HERE / f, d / f)
    T = tables["StellarTablesFile"]
    p = (C.HERE / f"{C.NAME}.params").read_text().replace(
        "StellarTablesFile           SET_BY_TEST", f"StellarTablesFile           {T}")
    p = p.replace("SGChemTablesPath            SET_BY_TEST",
                  "SGChemTablesPath            %s" % os.environ.get("SGCHEM_TABLES_DIR", os.path.dirname(T)))
    # RestartFlag 0 reads InitCondFile, not <OutputDir>/snapshot_<n>. The case ships
    # "InitCondFile snapshot" because RestartFlag 2 takes the snapshot number from argv instead,
    # so with flag 0 GIZMO looked for snapshot.hdf5 in the run directory and died at
    # read_ic.cc:2251 ("Can't find initial conditions file"). 1147930 lost both arms to this.
    # Point it at the IC the harness actually generated. The .hdf5 names in that error show
    # HDF5 format is already in effect, so ICFormat needs no change.
    import re as _re
    p = _re.sub(r"(?m)^InitCondFile\s+\S+\s*$", "InitCondFile                output/snapshot_000", p)
    assert "InitCondFile                output/snapshot_000" in p, "InitCondFile line not found"
    (d / f"{C.NAME}.params").write_text(p)
    with open(d / "run.out", "w") as o:
        subprocess.run(C.mpi_launch_command(2) + [str(C.HERE / "GIZMO"), f"{C.NAME}.params", "0"],
                       cwd=d, stdout=o, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True, timeout=C.RUN_TIMEOUT)
    assert "Final time=" in (d / "run.out").read_text(), "run did not reach TimeMax"
    return d / "output"


def _measure(rows):
    """Remainder after the deposit, as a fraction of the deposit."""
    dep = max(abs(r.get("s_fb_mech", 0.0)) for r in rows)
    if not dep:
        return {"deposit": 0.0, "error": "no mechanical feedback was booked"}
    i_dep = next(i for i, r in enumerate(rows) if abs(r.get("s_fb_mech", 0.0)) > 0.5 * dep)
    after = rows[i_dep + 1:]
    rem = [(r["int_res"] - r.get("b_info_mhd_num", 0.0)) / dep for r in after]
    return {"deposit": dep, "deposit_erg": dep * 1.989e43, "i_deposit": i_dep,
            "n_after": len(after), "n_syncs": len(rows),
            "worst_frac": max(rem, key=abs) if rem else None,
            "final_frac": rem[-1] if rem else None,
            "series": [(r["step"], r["t"], f) for r, f in zip(after, rem)][:40],
            "E_mag_max": max(abs(r.get("E_mag", 0.0)) for r in rows)}


def test_cure_probe():
    res = {"bar": BAR, "bar_meaning": "post-deposit remainder, fraction of the deposit"}
    for tag, flags in ARMS:
        rec = {"flags": list(flags), "config": CONFIG}
        try:
            rec.update(_measure(C.sync_lines(build_and_run_flag0(tag, flags))))
            rec["ok"] = True
        except Exception as exc:
            rec.update({"ok": False, "error": "%s: %s" % (exc.__class__.__name__, str(exc)[:500])})
        res[tag] = rec
        print("### %s -> %s" % (tag, json.dumps(rec, indent=1, default=str)))
    eq = res.get("cure_equal", {})
    if eq.get("ok") and eq.get("worst_frac") is not None:
        res["hierarchy_verdict"] = ("THE DEPOSIT (equal steps do not remove it)"
                                    if abs(eq["worst_frac"]) > 0.2 * abs(res["cure_on"]["worst_frac"])
                                    else "THE TIMEBIN HIERARCHY (equal steps remove it)")
        print("### HIERARCHY: %s  cured+equal worst %.6f%% vs cured %.6f%% of the deposit"
              % (res["hierarchy_verdict"], 100 * eq["worst_frac"], 100 * res["cure_on"]["worst_frac"]))
    on = res.get("cure_on", {})
    if on.get("ok") and on.get("worst_frac") is not None:
        res["verdict"] = ("DOCUMENTED RESIDUAL (cure works, below the 0.1% bar)"
                          if abs(on["worst_frac"]) < BAR else
                          "REAL FEEDBACK-COUPLING FINDING (cure does not take it below 0.1%)")
        print("### VERDICT: %s  worst %.4f%% of the deposit" % (res["verdict"], 100 * on["worst_frac"]))
    (HERE / "cure_result.json").write_text(json.dumps(res, indent=1, default=str))
    assert res.get("cure_on", {}).get("ok"), "the cured arm did not build or run"
