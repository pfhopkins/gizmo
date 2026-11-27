"""rt_grey_source as a problem for test/rt_convergence.py: the steady state of a point source in a uniform grey pure
absorber. Error measures (all against the exact solution of rt_grey_exact.py, signed where a sign means something):
  L1_e, L1_F     mean |shell mean / exact shell mean - 1| of e and of the radial flux, shells between 0.25 and 0.45 box
  fdev           mean of |F| / (c_r e) - 1 over the same shells (free streaming: 0)
  cosdev         1 - volume-weighted mean cosine between F and the radial direction
  mom_q, mom_h   (momentum given to the gas per time inside 0.25 and 0.5 box) / exact - 1 (exact: (L/c)(1 - e^-tau) + images)
  force_q        (M1 force alone inside 0.25 box) / exact - 1
  abs_q          (absorption rate c_r k E summed inside 0.25 box) / exact - 1
  dipole, quad   dipole and quadrupole of e / e_exact on the shell 0.25-0.35 box
  edge_e         (outermost shell mean, 0.45-0.5 box) / exact - 1
  ledger         1 - (absorbed + deleted at the faces + field) / injected over the run (RT_DIAG_IR_DOUBLE_COUNT)"""

import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS = HERE / "rt_grey_source.params"
BASE_OVERRIDES = {}
FLAGS = ["FREEZE_HYDRO"]
HYDRO = False  # static gas: no shell, no instability
REGIMES = {"thin": 0.25, "mid": 2.5, "thick": 30.0}  # kappa rho box/2
ERROR_KEYS = ("L1_e", "L1_F", "fdev", "cosdev", "mom_q", "mom_h", "force_q", "abs_q", "dipole", "edge_e", "ledger")
_state = {}


def configure(regime, extra_flags):
    import rt_grey_exact as X
    from make_rt_grey_source_ics import BOX_SIZE, N_H, X_H, PROTONMASS_CGS
    rho_cgs = N_H * PROTONMASS_CGS / X_H
    kappa = REGIMES[regime] / (BOX_SIZE / 2 * 3.085678e18) / rho_cgs
    BASE_OVERRIDES.update(GreyTest_Kappa_cgs=f"{kappa:.6g}", TimeMax="0.6" if regime != "thin" else "0.12",
                          TimeBetSnapshot="0.05" if regime != "thin" else "0.01")
    _state.update(obc="RT_OPEN_BOX_BOUNDARY" in extra_flags, X=X)


def make_ic(directory, n):
    from make_rt_grey_source_ics import make_rt_grey_source_ics
    directory.mkdir(parents=True, exist_ok=True)
    fn = directory / f"grey_{n}.hdf5"
    if not fn.exists():
        make_rt_grey_source_ics(str(fn), n_side=n)
    return fn


def metrics(run_dir, c_ratio):
    X = _state["X"]
    from glob import glob
    par = {l.split()[0]: l.split()[1] for l in open(run_dir / "run.params") if len(l.split()) > 1 and not l.startswith("%")}
    c_r = c_ratio * X.C_KMS
    L = X.lum_code(float(par["GreyTest_Luminosity_Lsun"]))
    snaps = sorted(glob(str(run_dir / "output" / "snapshot_*.hdf5")))
    s1, s0 = X.read_snapshot(snaps[-1]), X.read_snapshot(snaps[len(snaps) // 2])
    k = float(par["GreyTest_Kappa_cgs"]) * 1.989e33 / 3.085678e18**2 * s1["rho"].mean()
    box = s1["box"]
    X.N_IMAGE = 0 if _state["obc"] else 2
    pe = X.profile_errors(s1, L, k, c_r, 0.25 * box, 0.45 * box)
    pe2 = X.profile_errors(s1, L, k, c_r, 0.45 * box, 0.5 * box, n_edges=2)
    radii = np.array([0.25, 0.5]) * box
    sref = None if _state["obc"] else s1
    dp = (X.radial_momentum(s1, radii, s1["vsrc"]) - X.radial_momentum(s0, radii, s0["vsrc"])) / (s1["t"] - s0["t"])
    ex = X.exact_momentum_rate(L, k, radii, s=sref, c_r=c_r)
    fo = X.radial_force(s1, radii[:1]) if "a" in s1 else np.full(1, np.nan)
    ab = X.absorbed_inside(s1, k, c_r, radii[:1])
    abx = X.exact_absorbed_inside(L, k, c_r, radii[:1], s=sref)
    D, Q, _ = X.multipoles(s1, L, k, c_r, 0.25 * box, 0.35 * box)
    led = np.nan
    if (run_dir / "output" / "rt_ir_diag.txt").exists():
        d = np.atleast_2d(np.loadtxt(run_dir / "output" / "rt_ir_diag.txt"))
        nb = int(round((d.shape[1] - 9) / 7))
        inj, ab_tot, E = d[:, 7 + nb * 5 + X.GREY].sum(), d[:, 7 + nb + X.GREY].sum(), d[-1, 7 + X.GREY]
        dele = 0.0
        if (run_dir / "output" / "rt_open_boundary.txt").exists():
            dele = -np.atleast_2d(np.loadtxt(run_dir / "output" / "rt_open_boundary.txt"))[-1, 1 + X.GREY]
        led = 1 - (ab_tot + dele + E) / inj
    return dict(ledger=led, L1_e=pe["L1_e"], L1_F=pe.get("L1_F", np.nan), fdev=float(np.mean(pe["f_ratio"]) - 1),
                cosdev=1 - pe["cos_mean"], mom_q=dp[0] / ex[0] - 1, mom_h=dp[1] / ex[1] - 1, force_q=fo[0] / ex[0] - 1,
                abs_q=ab[0] / abx[0] - 1, dipole=D, quad=Q, edge_e=float(pe2["e"][0] / pe2["e_exact"][0] - 1),
                t_end=s1["t"])
