"""Is the integration residual a timestep error, a flux-asymmetry error, or neither?

Uli approved this probe 2026-12-05 after b_info_mhd_num turned out to be the hydro step's own
d(E_th+E_kin+E_B)/dt rather than an error term, which left the REMAINDER (int_res - mhd_num) as
the real finding: it crosses 1% of E0 within ~200 steps with no feedback booked, on both branches
and on Orion's independent cloud.

Three arms on this case, which already fails its own 1e-2 bar at kick_drift_grav with
max|rel| = 1.168e-02 from first_t = 1.875e-03 -- far cheaper than a cloud:

  probe_base   as the case ships
  probe_equal  + FORCE_EQUAL_TIMESTEPS   (core/timestep.cc:81,86,197 on sd; gku has it too)
  probe_pair   + HYDRO_EXACT_PAIR_FLUX_EXCHANGE, which switches on the REAL div-B error
               diagnostic: hydro_toplevel.cc:1098 computes TestPowellEgyRate = -divB*(v.B),
               accumulated by test_powell_work_add into conserved_totals.txt with explicit
               "[Powell work: momentum x y z, energy]" columns. Unlike mhd_num that term
               vanishes as divB -> 0, so it IS an error measure. NOTE it also changes the flux
               scheme, so this arm is not a pure diagnostic.

What each outcome means. Orion has already run the controlled lattice version on stella_dev and
found the MHD error FLAT in dt under equal steps (1.27e-3 / 1.26e-3 / 1.26e-3 E0 at dt halving
twice) while the non-MHD error converged at clean second order -- which refutes a timestep-drift
explanation for the MHD part. This arm asks the same question on gku, in a case with gravity,
cooling, chemistry and a real star, where the two codes have so far agreed to 3-4 digits.

Writes probe_result.json next to the case; asserts nothing about pass/fail, since the point is
the measurement and the bars are Uli's.
"""
import json
import os
from pathlib import Path

import test_energy_step_trace_sn as C

HERE = Path(__file__).resolve().parent
ARMS = (("probe_base", ()),
        ("probe_equal", ("FORCE_EQUAL_TIMESTEPS",)),
        ("probe_pair", ("HYDRO_EXACT_PAIR_FLUX_EXCHANGE",)))


def _powell(run_dir):
    """Cumulative Powell work from conserved_totals.txt, if this arm wrote one."""
    f = Path(run_dir).parent / "conserved_totals.txt"
    if not f.exists():
        f = Path(run_dir) / "conserved_totals.txt"
    if not f.exists():
        return None
    last = None
    for line in open(f):
        if not line.startswith("#") and line.strip():
            last = line.split()
    if not last or len(last) < 47:
        return None
    # header: ... [Powell work: momentum x y z, energy] at loc[43..46] -> columns 43..46 (0-based)
    try:
        return {"powell_mom": [float(x) for x in last[43:46]], "powell_egy": float(last[46])}
    except (ValueError, IndexError):
        return None


def _measure(rows):
    E0 = rows[0].get("E_scale") or 0.0
    out = {"E0": E0, "n_syncs": len(rows),
           "step_final": rows[-1].get("step"), "t_final": rows[-1].get("t")}
    if not E0:
        return out
    rem = [(abs(r.get("int_res", 0.0) - r.get("b_info_mhd_num", 0.0)) / E0, r) for r in rows]
    raw = [(abs(r.get("int_res", 0.0)) / E0, r) for r in rows]
    worst_rem = max(rem, key=lambda p: p[0])
    out.update({
        "int_res_final_over_E0": rows[-1].get("int_res", 0.0) / E0,
        "mhd_num_final_over_E0": rows[-1].get("b_info_mhd_num", 0.0) / E0,
        "remainder_final_over_E0": (rows[-1].get("int_res", 0.0)
                                    - rows[-1].get("b_info_mhd_num", 0.0)) / E0,
        "remainder_worst_over_E0": worst_rem[0],
        "remainder_worst_t": worst_rem[1].get("t"),
        "remainder_worst_step": worst_rem[1].get("step"),
        "raw_worst_over_E0": max(raw, key=lambda p: p[0])[0],
        # per-step rate over the whole run, the quantity that was ~5e-5 on the clouds
        "remainder_per_step": ((rows[-1].get("int_res", 0.0) - rows[-1].get("b_info_mhd_num", 0.0))
                               / E0 / rows[-1]["step"]) if rows[-1].get("step") else None,
        "E_mag_first_over_E0": rows[0].get("E_mag", 0.0) / E0,
        "E_mag_final_over_E0": rows[-1].get("E_mag", 0.0) / E0,
    })
    return out


def test_timestep_probe():
    res = {}
    for tag, flags in ARMS:
        rec = {"flags": list(flags)}
        try:
            out_dir = C.build_and_run(tag, flags)
            rec.update(_measure(C.sync_lines(out_dir)))
            rec["powell"] = _powell(out_dir)
            rec["ok"] = True
        except Exception as exc:                      # a build or run that refuses is a result
            rec.update({"ok": False, "error": "%s: %s" % (exc.__class__.__name__, str(exc)[:400])})
        res[tag] = rec
        print("### %s -> %s" % (tag, json.dumps(rec, indent=1, default=str)))
    (HERE / "probe_result.json").write_text(json.dumps(res, indent=1, default=str))
    assert any(r.get("ok") for r in res.values()), "every arm failed to build or run"
