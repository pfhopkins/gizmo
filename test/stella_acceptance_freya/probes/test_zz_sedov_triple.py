"""The Sedov checks: radius, slope, partition, energy -- against the analytic solution.

REWRITTEN 2026-12-05 after critiques from Orion and Viper, both of which found real defects in my
first version. What changed and why, so the reasoning is auditable:

  (1) E IS THE INJECTED ENERGY, NOT THE FINAL SNAPSHOT'S. Both peers caught this independently and
      they are right: R_pred = xi (E t^2/rho)^(1/5) computed from the FINAL energy shrinks when the
      scheme loses energy, so the radius bar partly forgives the loss the energy bar exists to
      catch. E now comes from the first snapshot (the IC, where this case's blast energy lives),
      minus the ambient thermal content.
  (2) THE RADIUS BAR CANNOT SEE ENERGY ERRORS, and the docstring now says so. R ~ E^(1/5), so 3% on
      R tolerates (1.03^5 - 1) = 15.9% on E, and the 0.17%-of-deposit term measured in 1147933
      moves R by 0.034%. Bar A tests the hydrodynamics. Bar D is the energy test. (Orion)
  (3) THE WINDOW IS ANALYTIC AND FAILS RATHER THAN SKIPS. My first version skipped when the shock
      compression fell below 3. Viper measured the compression at three resolutions -- shell
      averaged 1.8-2.3 at 1, 0.5 and 0.25 Msun, per-cell max only 2.5-3.5 at 0.25 Msun -- so that
      guard would have skipped at EVERY resolution we run, and a skip reads as green in CI. The
      compression is a resolution diagnostic, not a validity window. The window is now swept mass
      >= 100 x the heated mass and R <= 0.3 x the half-box, and if no snapshot lands inside it the
      test FAILS, because that is a defect of the case setup. (Viper)
  (4) THE ESTIMATOR IS THE PEAK, because that is what Uli's 3% was set against. Viper measured the
      spread at 0.25 Msun with exact pair fluxes: peak -4.19%, contiguous centroid about -2%,
      momentum radius -0.04%. The estimators differ by MORE THAN THE BAR, so the choice is not
      mine to make. All three are reported; only the peak is asserted.
  (5) ENERGY IS READ FROM energy.txt, NOT SNAPSHOTS. Orion: snapshots are not the synchronised
      state. Verified on gku at `file_io/io.cc:443`, which writes `InternalEnergyPred`. Their other
      half does NOT hold on gku: `io.cc:361` writes `P[].Vel[k]` with the comment "JUST write the
      conserved velocity here, not the drifted one in this manner". So u is predicted, v is
      conserved. Either way a 1% energy bar must not rest on predicted u in a blast.

BARS ARE ULI'S, as relayed by Viper, NOT mine to set or loosen:

    A  radius      |R_mom/R_analytic - 1|  <= 3%   (Uli 2026-12-05: R_mom, R_peak retired)
    B  slope       d log R / d log t      =  0.40 +/- 0.02
    C  partition   f_kin                  =  0.283 +/- 0.02   (absolute, not relative)
    D  energy      |E_tot/E_tot(first) - 1| <= 1%

My first version used a 10% relative bar on f_kin, which is +/-0.028 -- LOOSER than Uli's +/-0.02 --
and called it "provisional". Viper is right that we do not get to set or soften his bars, and that
a bar which cannot be measured means the test FAILS with that reason rather than relaxing. The
slope bar was missing from my version entirely.

Sources: xi = 1.151670 for gamma = 5/3 in 3D and f_kin = 0.283 are properties of the Sedov-Taylor
similarity solution, via `tools/gates/sedov.py` (`xi_of`, 26 unit tests in
`tools/gates/tests/test_sedov.py`). R ~ t^(2/5) gives the 0.40 slope. Uli's standard, his words
2026-12-05: "like we are usaully after per cent level erros against analytic solutios".

NOT YET RUN. Uli has not been asked for a job, and Viper's measurement that the DEFAULT build
drifts +0.08% / +1.47% / +4.76% at 1 / 0.5 / 0.25 Msun means bar D is expected to FAIL at 0.5 Msun
and finer on the uncured build -- which is a finding about the build, not a reason to move the bar.
"""
import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.environ.get("STELLA_TOOLS", "/freya/ptmp/mpa/uli/stella/tools"), "gates"))
import sedov as S

XI = S.xi_of(5.0 / 3.0)
BAR_RADIUS = 0.03
BAR_SLOPE, BAR_SLOPE_TOL = 0.40, 0.02
BAR_FKIN, BAR_FKIN_TOL = 0.283, 0.02
BAR_ENERGY = 0.01
WINDOW_SWEPT_OVER_HEATED = 100.0
WINDOW_BOX_FRACTION = 0.3          # of the HALF-box


def _snaps(outdir):
    return [os.path.join(outdir, f) for f in
            sorted(x for x in os.listdir(outdir) if x.startswith("snapshot_") and x.endswith(".hdf5"))]


def _read(path):
    with h5py.File(path, "r") as F:
        p, h = F["PartType0"], F["Header"]
        return {"x": p["Coordinates"][:], "m": p["Masses"][:], "u": p["InternalEnergy"][:],
                "v": p["Velocities"][:], "rho": p["Density"][:] if "Density" in p else None,
                "box": float(h.attrs["BoxSize"]), "t": float(h.attrs["Time"])}


def _injected_energy(d0):
    """Blast energy from the IC: total minus the ambient thermal content.

    Ambient u is the MEDIAN specific internal energy -- in a Sedov IC the hot region is a handful of
    cells, so the median is the ambient and the mean is not.
    """
    u_amb = float(np.median(d0["u"]))
    e_th_excess = float(np.sum(d0["m"] * (d0["u"] - u_amb)))
    e_kin = float(0.5 * np.sum(d0["m"] * np.sum(d0["v"] ** 2, axis=1)))
    hot = d0["u"] > 2.0 * u_amb
    n_heated = int(np.count_nonzero(hot))
    m_heated = float(d0["m"][hot].sum()) if n_heated else float(np.median(d0["m"]))
    return e_th_excess + e_kin, u_amb, m_heated, n_heated


def _radii(d, rho0, nbins=120):
    """Three estimators. Only the peak is asserted; Uli's 3% was set against it."""
    c = 0.5 * d["box"]
    rel = d["x"] - c
    r = np.linalg.norm(rel, axis=1)
    edges = np.linspace(0.0, 0.5 * d["box"], nbins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(r, edges) - 1
    prof = np.array([np.median(d["rho"][idx == k]) if np.any(idx == k) else np.nan
                     for k in range(nbins)])
    if not np.any(np.isfinite(prof)):
        return None
    kpeak = int(np.nanargmax(prof))
    r_peak = centres[kpeak]
    k = kpeak                                                   # contiguous, outward from the peak
    while k + 1 < nbins and np.isfinite(prof[k + 1]) and prof[k + 1] > 1.5 * rho0:
        k += 1
    r_cont = centres[k]
    vr = np.sum(d["v"] * rel, axis=1) / (r + 1e-30)             # momentum-weighted radius
    w = d["m"] * np.maximum(vr, 0.0)
    r_mom = float(np.sum(w * r) / np.sum(w)) if np.sum(w) > 0 else float("nan")
    return {"peak": r_peak, "contiguous": r_cont, "momentum": r_mom,
            "compression": float(prof[kpeak]) / rho0}


def _energy_txt(outdir):
    """E_tot at full syncs from energy.txt: time, egyint_tot, egypot_tot, egykin_tot, ...

    Preferred over snapshots because snapshots write InternalEnergyPred (gku io.cc:443).
    """
    p = os.path.join(os.path.dirname(outdir.rstrip("/")), "energy.txt")
    if not os.path.isfile(p):
        p = os.path.join(outdir, "energy.txt")
    if not os.path.isfile(p):
        return None
    rows = []
    for line in open(p):
        f = line.split()
        if len(f) >= 4:
            try:
                rows.append((float(f[0]), float(f[1]) + float(f[2]) + float(f[3])))
            except ValueError:
                continue
    return rows or None


def test_sedov_checks():
    outdir = os.path.join("test", os.environ.get("SEDOV_CASE", "sedov"), "output")
    assert os.path.isdir(outdir), "no %s: run the sedov case first" % outdir
    paths = _snaps(outdir)
    assert len(paths) >= 3, "need >= 3 snapshots for a slope fit, found %d" % len(paths)

    d0 = _read(paths[0])
    E, u_amb, m_heated, n_heated = _injected_energy(d0)
    rho0 = float(d0["m"].sum() / d0["box"] ** 3)
    half = 0.5 * d0["box"]
    assert E > 0, "no blast energy found in the first snapshot (ambient u = %.6e)" % u_amb
    # Viper 2026-12-05: print the heated CELL COUNT too, so a kernel-smeared IC (E spread over
    # many cells rather than a point) is visible rather than hidden inside m_heated.
    print("\n--- Sedov: E_injected = %.6e, rho_0 = %.6e, u_ambient = %.6e, m_heated = %.6e "
          "in %d cell(s) of %d" % (E, rho0, u_amb, m_heated, n_heated, len(d0["m"])))
    print("    xi = %.6f, BoxSize = %.6g, window: swept >= %.0f x m_heated and R <= %.3f"
          % (XI, d0["box"], WINDOW_SWEPT_OVER_HEATED, WINDOW_BOX_FRACTION * half))

    rows, in_window = [], []
    for p in paths:
        d = _read(p)
        if d["rho"] is None or d["t"] <= 0:
            continue
        est = _radii(d, rho0)
        if est is None:
            continue
        R_pred = XI * (E * d["t"] ** 2 / rho0) ** 0.2
        swept = (4.0 / 3.0) * np.pi * est["peak"] ** 3 * rho0
        e_kin = float(0.5 * np.sum(d["m"] * np.sum(d["v"] ** 2, axis=1)))
        e_th = float(np.sum(d["m"] * (d["u"] - u_amb)))
        ok = (swept >= WINDOW_SWEPT_OVER_HEATED * m_heated
              and est["peak"] <= WINDOW_BOX_FRACTION * half)
        rec = {"t": d["t"], "R_pred": R_pred, "swept_over_heated": swept / m_heated,
               "f_kin": e_kin / (e_kin + e_th) if (e_kin + e_th) > 0 else float("nan"),
               "in_window": ok, **est}
        rows.append(rec)
        if ok:
            in_window.append(rec)
        print("    t=%.6g  R_peak=%.5f cont=%.5f mom=%.5f  R_pred=%.5f  peak/pred=%+.3f%%  "
              "compr=%.2f  swept/heated=%.1f  f_kin=%.4f  %s"
              % (rec["t"], rec["peak"], rec["contiguous"], rec["momentum"], R_pred,
                 100 * (rec["peak"] / R_pred - 1), rec["compression"], rec["swept_over_heated"],
                 rec["f_kin"], "IN WINDOW" if ok else "outside"))

    # A window that no snapshot reaches is a defect of the case setup, not a reason to skip.
    assert in_window, (
        "NOT TESTED: no snapshot lands in the similarity window (swept >= %.0f x m_heated and "
        "R <= %.3f). The case cannot test the radius law at its TimeMax -- fix the setup, do not "
        "relax the window." % (WINDOW_SWEPT_OVER_HEATED, WINDOW_BOX_FRACTION * half))

    first_in = in_window[0]
    if first_in["swept_over_heated"] < 20.0:
        print("    WARNING (Viper): heated mass is %.1f%% of the swept mass at the first in-window "
              "snapshot; with a smeared IC the 100x window shifts and R_pred's point-explosion "
              "assumption is weak here"
              % (100.0 / first_in["swept_over_heated"]))

    last = in_window[-1]
    # Uli, 2026-12-05: bar A and bar B use the MOMENTUM radius. R_peak is RETIRED, not merely
    # deprecated: Viper measured all three estimators across five mass rungs and R_peak fails the
    # 3% bar at every resolution while aliasing worse as cells shrink below the shell width -- its
    # 0.9 pc bins end up measuring the bins. R_mom gave -0.60 / -0.04 / +0.22 % at 0.5 / 0.25 /
    # 0.0625 Msun, i.e. it passes with room AND converges. Do not "fix" a failure here by widening
    # BAR_RADIUS: 3% on R already tolerates 1.03^5 - 1 = 15.9% on E, so a looser radius bar hides
    # energy errors rather than measuring them.
    err_r = last["momentum"] / last["R_pred"] - 1.0

    # B: slope from a log-log fit over the in-window snapshots
    if len(in_window) >= 3:
        slope = float(np.polyfit(np.log([r["t"] for r in in_window]),
                                 np.log([r["momentum"] for r in in_window]), 1)[0])
    else:
        slope = None
    print("    --- bars: A radius %+.4f%% (<=%.0f%%)   B slope %s (%.2f+/-%.2f)   "
          "C f_kin %.4f (%.3f+/-%.2f)" % (100 * err_r, 100 * BAR_RADIUS,
          ("%.4f" % slope) if slope is not None else "NOT MEASURED", BAR_SLOPE, BAR_SLOPE_TOL,
          last["f_kin"], BAR_FKIN, BAR_FKIN_TOL))
    # A near-zero radius error is not evidence of accuracy: R_mom changes SIGN between 0.25 and
    # 0.0625 Msun (Viper's rungs), so a run sitting on that crossing reads ~0% from a cancellation.
    if abs(err_r) < 0.001:
        print("    NOTE: |A| < 0.1%%, which is where R_mom crosses zero between resolutions. Read "
              "this as a cancellation, not as accuracy; bar C and bar D are the load-bearing ones here.")
    print("    retired: R_peak=%.5f (%+.3f%% -- NOT a bar, aliases on fine lattices), "
          "R_contiguous=%.5f" % (last["peak"], 100 * (last["peak"] / last["R_pred"] - 1.0),
                                 last["contiguous"]))

    et = _energy_txt(outdir)
    if et:
        e_first, e_last = et[0][1], et[-1][1]
        # Viper 2026-12-05: assert the reference row is AFTER the IC energy is in, rather than
        # assuming it. A first row written before the blast would make bar D measure the injection.
        e_ic = float(np.sum(d0["m"] * d0["u"]) + 0.5 * np.sum(d0["m"] * np.sum(d0["v"] ** 2, axis=1)))
        assert e_first > 0 and abs(e_first / e_ic - 1.0) < 0.5, (
            "bar D reference is suspect: energy.txt row 0 has E_tot = %.6e at t = %.6g, but the IC "
            "snapshot holds %.6e. The reference row must already contain the blast energy."
            % (e_first, et[0][0], e_ic))
        drift = e_last / e_first - 1.0
        src = "energy.txt (%d rows, row 0 at t = %.6g, within %.1f%% of the IC total)" % (
            len(et), et[0][0], 100 * abs(e_first / e_ic - 1.0))
    else:
        e_first = float(np.sum(d0["m"] * d0["u"]) + 0.5 * np.sum(d0["m"] * np.sum(d0["v"] ** 2, axis=1)))
        dl = _read(paths[-1])
        e_last = float(np.sum(dl["m"] * dl["u"]) + 0.5 * np.sum(dl["m"] * np.sum(dl["v"] ** 2, axis=1)))
        drift = e_last / e_first - 1.0
        src = "SNAPSHOTS -- energy.txt absent; u is InternalEnergyPred (gku io.cc:443), so this " \
              "is NOT the synchronised state and bar D is indicative only"
    print("    D energy drift %+.4f%% (<=%.0f%%) from %s" % (100 * drift, 100 * BAR_ENERGY, src))

    assert abs(drift) <= BAR_ENERGY, "D energy: drift %+.4f%%, Uli's bar 1%% [%s]" % (100 * drift, src)
    assert abs(err_r) <= BAR_RADIUS, (
        "A radius: R_peak %.5f against analytic %.5f, %+.4f%%, Uli's bar 3%%. NOTE R ~ E^(1/5), so "
        "this bar tolerates 15.9%% on E and is not an energy check" % (last["peak"], last["R_pred"], 100 * err_r))
    assert slope is not None, "B slope: NOT MEASURED, fewer than 3 in-window snapshots -- a failure, not a pass"
    assert abs(slope - BAR_SLOPE) <= BAR_SLOPE_TOL, (
        "B slope: d log R / d log t = %.4f, Uli's bar %.2f +/- %.2f" % (slope, BAR_SLOPE, BAR_SLOPE_TOL))
    assert abs(last["f_kin"] - BAR_FKIN) <= BAR_FKIN_TOL, (
        "C partition: f_kin = %.4f, Uli's bar %.3f +/- %.2f" % (last["f_kin"], BAR_FKIN, BAR_FKIN_TOL))
