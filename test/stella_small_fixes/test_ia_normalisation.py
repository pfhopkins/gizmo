"""D63 (STL-396, STL-530): Type Ia realised 1.6e-3 per Msun formed (nominal IA_N_PER_MSUN 1.656e-3), Gronow+21 M10_03 yields per Z.

Table-only emulation of the code's hazard (resolvedism_fb.cc Type Ia block, stellar_ia_fdead*), as the D8 test of fcdc8e115:
a coeval Kroupa population (0.08..350 Msun); each WD from its progenitor's death on carries P = NORM / t * M * F_WD / f_dead(t)
per unit time and explodes at most once. NORM, F_WD, N and the delay limits are read from galaxy_sf/resolvedism_fb_shared.h
(the one place they live). Ia iron per Msun formed = Ia count x the table's Fe per event at that Z (type_ia_yields, linear in
log Z as stellar_type_ia_yield), from the tables in the tree (STELLA_AUDIT_TABLES overrides).
Bars (D63, fixed before the run), Zsun and 0.1 Zsun: Ia count per Msun formed within 1 % of IA_N_PER_MSUN_REALISED; Ia Fe per Msun
formed printed against ~1.0e-3 (reported, the "~" is not a bar)."""

import os
import re
from os.path import join

import h5py
import numpy as np

REPO = os.path.abspath(join(os.path.dirname(__file__), "..", ".."))
TABLES = os.environ.get("STELLA_AUDIT_TABLES", join(REPO, "galaxy_sf", "stellar_tables"))
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
HDR = open(join(REPO, "galaxy_sf", "resolvedism_fb_shared.h")).read()
C = {k: float(re.search(r"#define %s\s+([0-9.eE+-]+)" % k, HDR).group(1)) for k in ("IA_T_MIN_GYR", "IA_T_MAX_GYR", "IA_N_PER_MSUN", "IA_N_PER_MSUN_REALISED", "IA_F_WD")}
N_NOM, N_IA, F_WD = C["IA_N_PER_MSUN"], C["IA_N_PER_MSUN_REALISED"], C["IA_F_WD"]
NORM = N_NOM / (F_WD * np.log(C["IA_T_MAX_GYR"] / C["IA_T_MIN_GYR"]))
TMIN, TMAX = C["IA_T_MIN_GYR"] * 1e9, C["IA_T_MAX_GYR"] * 1e9
T = h5py.File(join(TABLES, "stellar_tables_unified.hdf5"), "r")
lZ, lM = T["log_Z"][:], T["log_M_init"][:]
LIFE, TPMS, RT = (T[k][:].reshape(len(lZ), len(lM)) for k in ("lifetime_yr", "t_PMS", "remnant_type"))
ELEMS = [e.decode() if isinstance(e, bytes) else str(e) for e in T["elements"][:]]
YIA = T["type_ia_yields"][:].reshape(-1, len(ELEMS))


def idx(g, v):
    v = np.asarray(v, dtype=float)
    i = np.clip(np.searchsorted(g, v, side="right") - 1, 0, len(g) - 2)
    f = np.where(v <= g[0], 0.0, np.where(v >= g[-1], 1.0, (v - g[i]) / (g[i + 1] - g[i])))
    return np.where(v <= g[0], 0, np.where(v >= g[-1], len(g) - 2, i)), f


def bil(a, lm, lz):
    iz, fz = idx(lZ, lz); im, fm = idx(lM, lm)
    return (1 - fz) * ((1 - fm) * a[iz, im] + fm * a[iz, im + 1]) + fz * ((1 - fm) * a[iz + 1, im] + fm * a[iz + 1, im + 1])


def remtype(lm, lz):
    iz, fz = idx(lZ, lz); im, fm = idx(lM, lm)
    return RT[np.minimum(np.where(fz > 0.5, iz + 1, iz), len(lZ) - 1), np.minimum(np.where(fm > 0.5, im + 1, im), len(lM) - 1)]


def grid(n):
    lmin, lmax = np.log10(0.08), np.log10(350.0)
    dl = (lmax - lmin) / n
    l = lmin + (np.arange(n) + 0.5) * dl
    M = 10 ** l
    return l, M, np.where(M < 0.5, 2.0 * M ** -0.3, M ** -1.3) * M * dl * np.log(10.0)


def total(lz):
    l4, _, w4 = grid(4000)
    td4 = np.where(remtype(l4, lz) == 0, bil(TPMS, l4, lz) + bil(LIFE, l4, lz), -1.0)
    fnode = np.array([w4[(td4 > 0) & (td4 <= t)].sum() for t in 10 ** np.linspace(6.5, 10.3, 96)]) / w4.sum()

    def fdead(t):
        x = np.clip((np.log10(t) - 6.5) / 3.8 * 95, 0, 95); it = np.minimum(x.astype(int), 94); ft = x - it
        return (1 - ft) * fnode[it] + ft * fnode[it + 1]

    lf, Mf, wf = grid(200000)
    tw = np.where(remtype(lf, lz) == 0, bil(TPMS, lf, lz) + bil(LIFE, lf, lz), np.inf)
    wd = np.isfinite(tw); tw, Mw, ww = tw[wd], Mf[wd], wf[wd] / wf.sum()
    t = np.concatenate([np.linspace(TMIN, 1.125 * TMIN, 50001)[:-1], 10 ** np.linspace(np.log10(1.125 * TMIN), np.log10(TMAX), 200000)])
    c = F_WD * NORM / (t / 1e9) / np.maximum(fdead(t), 1e-6)
    Cc = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(t) / 1e9)])
    Cstart = np.interp(np.maximum(tw, TMIN), t, Cc)
    tg = 10 ** np.arange(np.log10(TMIN), np.log10(TMAX) + 1e-9, 0.02)
    Cg = np.interp(tg, t, Cc)
    surv = np.array([(ww * np.where(tw <= tt, np.exp(-Mw * np.maximum(Cg[k] - Cstart, 0)), 0.0)).sum() for k, tt in enumerate(tg)])
    return TRAPZ(F_WD * NORM * surv / np.maximum(fdead(tg), 1e-6), np.log(tg))


def fe_per_event(lz):
    iz, fz = idx(lZ, lz)
    k = ELEMS.index("Fe")
    return (1 - fz) * YIA[iz, k] + fz * YIA[iz + 1, k]


def test_ia_normalisation():
    print(f"tables {TABLES}: type_ia_yields {YIA.shape}, {T['type_ia_yields'].attrs.get('source', '')}")
    print(f"IA_N_PER_MSUN (nominal) {N_NOM:.4e}, target {N_IA:.3e}, IA_F_WD {F_WD}, NORM {NORM:.5e} per Msun (delays {TMIN:.3g}-{TMAX:.3g} yr)")
    ok = True
    for name, Z in (("Zsun", 0.014), ("0.1Zsun", 0.0014)):
        lz = np.log10(Z)
        n = total(lz); fe = fe_per_event(lz)
        good = abs(n / N_IA - 1) <= 0.01
        print(f"{name}: Ia per Msun formed {n:.4e} = {n / N_IA:.4f} of {N_IA:.1e} (bar 1 %: {'PASS' if good else 'FAIL'}); "
              f"Fe per event {fe:.4f} Msun; Ia Fe per Msun formed {n * fe:.4e} (target ~1.0e-3)")
        ok &= good
    assert ok
