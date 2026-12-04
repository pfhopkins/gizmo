"""Radiative-equilibrium diagnostics for rt_dusty_envelope (a star in a dusty envelope, open box boundary).

Code conventions: stored flux density = c_r/c x physical, stored energy density physical, force per unit mass kappa F/c_r
(physical). Shell s holds the cells with s <= r/dx < s+1 (dx the mean cell size). Exact in steady state:
  flux:      4 pi r^2 sum_b F_r,b (c/c_r) / L = 1
  force:     a_r / (kappa_IR F_IR / c_r) = 1 (the force rule) and a_r / (kappa_IR L / (4 pi r^2 c)) = 1
  diffusion: (E(r) - E(r_out)) / integral_r^r_out 3 kappa_IR rho F_IR / c_r dr' = 1 where kappa rho dx > 1
  outflow:   energy deleted at the faces per time / ((c_r/c) L) = 1
  LTE:       T_dust / T_rad = 1 where kappa rho dx > 1; T_gas / T_dust = 1 at these densities"""

import re
from glob import glob

import h5py
import numpy as np

C_KMS = 2.99792458e5
LSUN, UNIT_LUM = 3.826e33, 1.989e33 * 1e10 / (3.085678e18 / 1e5)
IR = 4


def c_ratio_of(config_h):
    return float(re.findall(r"RT_SPEEDOFLIGHT_REDUCTION\s+([0-9.eE+-]+)", open(config_h).read())[-1])


def load(fn):
    with h5py.File(fn, "r") as F:
        g, s = F["PartType0"], F["PartType5"]
        o = {"t": float(F["Header"].attrs["Time"]), "box": float(F["Header"].attrs["BoxSize"])}
        for k, n in (("x", "Coordinates"), ("m", "Masses"), ("rho", "Density"), ("E", "PhotonEnergy"), ("kap", "PhotonOpacity"),
                     ("Td", "Dust_Temperature"), ("Tr", "IRBand_Radiation_Temperature")):
            o[k] = g[n][:].astype(float)
        nb = o["E"].shape[1]
        fl = g["PhotonFluxDensity"][:].astype(float)
        o["F"] = np.stack([fl[:, nb * kk:nb * (kk + 1)] for kk in range(3)], -1)
        o["a"] = g["RadiativeAcceleration"][:].astype(float) if "RadiativeAcceleration" in g else None
        o["Tg"] = g["Temperature"][:].astype(float) if "Temperature" in g else None
        o["src"] = s["Coordinates"][0].astype(float)
        o["Lsun"] = float(s["StarLuminosity_Solar"][0])
    o["V"] = o["m"] / o["rho"]
    d = o["x"] - o["src"]
    d -= o["box"] * np.round(d / o["box"])
    o["d"], o["r"] = d, np.sqrt((d * d).sum(1))
    o["dx"] = o["V"].mean() ** (1 / 3)
    return o


def shells(s, c_r, lum_factor=1.0):
    """per-shell volume-weighted means and the exact-solution ratios listed in the module docstring"""
    L = s["Lsun"] * lum_factor * LSUN / UNIT_LUM
    rh = s["d"] / np.maximum(s["r"], 1e-30)[:, None]
    Fr = (s["F"] * rh[:, None, :]).sum(2)
    sh = np.floor(s["r"] / s["dx"]).astype(int)
    rows = []
    for k in range(1, int(0.5 * s["box"] / s["dx"])):
        m = sh == k
        if m.sum() < 5:
            continue
        w = s["V"][m]
        mean = lambda q: np.sum(w * q[m]) / w.sum()
        rm = mean(s["r"])
        fsum, fir, kap, rho = mean(Fr.sum(1)), mean(Fr[:, IR]), mean(s["kap"][:, IR]), mean(s["rho"])
        row = dict(shell=k, r=rm, tau_cell=kap * rho * s["dx"], flux=fsum * 4 * np.pi * rm**2 * (C_KMS / c_r) / L,
                   e=np.sum(s["E"][m, IR]) / w.sum(), Fir=fir, kap=kap, rho=rho, Td=mean(s["Td"]), Tr=mean(s["Tr"]))
        if s["a"] is not None:
            ar = mean((s["a"] * rh).sum(1))
            row["force_rule"] = ar / (kap * fir / c_r)
            row["force_exact"] = ar / (kap * L / (4 * np.pi * rm**2 * C_KMS))
        if s["Tg"] is not None:
            row["Tg"] = mean(s["Tg"])
        rows.append(row)
    r = np.array([q["r"] for q in rows]); e = np.array([q["e"] for q in rows])
    g = 3 * np.array([q["kap"] * q["rho"] * q["Fir"] / c_r for q in rows])
    for i, q in enumerate(rows):
        I = np.trapezoid(g[i:], r[i:]) if i < len(rows) - 1 else 0.0
        q["diffusion"] = (q["e"] - e[-1]) / I if I > 0 else np.nan
    return rows, L


def outflow(run_out, L, c_r, frac=0.5):
    """energy deleted at the faces per time over the last (1 - frac) of the run, over (c_r/c) L"""
    b = np.atleast_2d(np.loadtxt(f"{run_out}/rt_open_boundary.txt"))
    nb = (b.shape[1] - 1) // 3
    i0 = int(frac * len(b))
    rate = -(b[-1, 1:1 + nb] - b[i0, 1:1 + nb]).sum() / (b[-1, 0] - b[i0, 0])
    return rate / ((c_r / C_KMS) * L)


def summary(run_out, c_r, inner=2, thick_tau=1.0):
    """the scalar errors used by the test and the convergence tool"""
    s = load(sorted(glob(f"{run_out}/snapshot_*.hdf5"))[-1])
    rows, L = shells(s, c_r)
    use = [q for q in rows if q["shell"] >= inner]
    thick = [q for q in use if q["tau_cell"] > thick_tau]
    mean_abs = lambda key, qs: float(np.mean([abs(q[key] - 1) for q in qs])) if qs and key in qs[0] else np.nan
    out = dict(flux=mean_abs("flux", use), force_rule=mean_abs("force_rule", use), force_exact=mean_abs("force_exact", use),
               diffusion=mean_abs("diffusion", [q for q in thick if np.isfinite(q["diffusion"])]),
               lte=float(np.mean([abs(q["Td"] / q["Tr"] - 1) for q in thick])) if thick else np.nan,
               gas_dust=float(np.mean([abs(q["Tg"] / q["Td"] - 1) for q in use])) if use and "Tg" in use[0] else np.nan,
               outflow=outflow(run_out, L, c_r) - 1, t=s["t"], rows=rows)
    return out
