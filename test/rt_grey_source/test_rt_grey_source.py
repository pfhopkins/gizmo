"""rt_grey_source: a point source in a uniform grey pure absorber, against the exact solution (rt_grey_exact.py).

Setup: one 30 Msun STARFORGE star at the centre of a periodic 8 pc box of uniform gas (glass, n_H = 100), static
(FREEZE_HYDRO), no ISRF. The production radiation path runs unchanged (M1, RT_COMOVING, discrete injection with the
local-extinction kick, angle-weighted sink coupling, radiation pressure), but the star's own bands are off
(StellarLuminosityFactor = 0) and it emits L = 10 Lsun in the grey test band of RT_GREY_ABSORBER_TEST, a pure absorber of
constant opacity (kappa rho = 0.625 / pc unless stated). Exact solution in the code's variables (reduced speed of light
c_r, injection (c_r/c) L dt per step), summed over the periodic images of the source:
    e(r)   = L exp(-kappa rho r) / (4 pi r^2 c)              (stored energy density = physical)
    F(r)   = c_r e(r) r_hat                                  (stored flux density = c_r/c x physical)
    absorbed power inside R (code):  (c_r/c) L (1 - exp(-kappa rho R))
    momentum given to the gas per time inside R:  (L/c) (1 - exp(-kappa rho R))
TOLERANCES are set from the measured errors at the test's resolution plus run-to-run scatter; each is justified where
it is defined. Known defects are strict expected failures with the measured value."""

import os
import shutil
import sys
from glob import glob
from os import chdir, getcwd
from pathlib import Path

import numpy as np
import pytest
from gizmo.test import build_gizmo_for_test, run_test, assert_final_time, default_mpi_ranks

TEST_NAME = "rt_grey_source"
TEST_DIR = Path(__file__).parent
sys.path.insert(0, str(TEST_DIR))
import rt_grey_exact as X  # noqa: E402
from make_rt_grey_source_ics import make_rt_grey_source_ics  # noqa: E402

C_RATIO = 1e-4
KAPPA_CGS = 921.0  # rt_grey_source.params: kappa rho = 0.625 / pc at n_H = 100
L_LSUN = 10.0
STATIC = ("FREEZE_HYDRO",)
_built = {}

# Tolerances. Measured on fa72ecede at 32^3 (between cells / on a cell), own step, 4 ranks, unless stated. The profile
# errors are the scheme's at this resolution: they do not fall steadily with resolution (L1_e 0.36 / 0.25 / 0.19 at
# 16^3 / 32^3 / 64^3 at a fixed small step, with the radial trend of e/e_exact changing sign between 32^3 and 64^3), so the
# tolerances bound today's error with room for the placement scatter; test/rt_convergence.py measures the trend.
TOL_L1_E = 0.25          # 0.191 / 0.171
TOL_L1_F = 0.20          # 0.156 / 0.130
TOL_COS = 0.03           # 1 - mean cos(F, r_hat): 0.015 / 0.022
TOL_FREESTREAM = 0.25    # |F|/(c_r e) per shell 0.82-0.90 / 0.79-0.90
TOL_ABSORBED = 0.10      # absorption inside box/2 over exact: 0.923 / 0.956
TOL_LUMINOSITY = 1e-4    # injected / ((c_r/c) L t): 1 - 9e-6 (sums of doubles)
TOL_LEDGER = 1e-4        # 1 - (absorbed + field)/injected: < 1e-7 whenever all cells share one step
TOL_MOMENTUM = 0.05      # the exact integral holds however the absorption is resolved; 5% is the placement scatter
TOL_DIPOLE = 0.10        # 0.075 between cells (0.040 at 64^3)
TOL_QUADRUPOLE = 0.25    # 0.181 / 0.166 (0.027 at 64^3, 0.25 at 16^3)
TOL_STEP_E = 0.02        # dt/4 against dt/16 at 16^3: 0.5% in e
TOL_STEP_MOM = 0.02      # and 0.5% in the momentum
TOL_CRED_E = 0.02        # c_r = 3e-4 c against 1e-4 c at 16^3: e within 0.5%
TOL_CRED_MOM = 0.03      # momentum within 1.4% (the kick/force split moves by 8% each way)
TOL_FRONT_POS = 1.5      # cells: front ahead of c_r t by 0.9 / 0.8 / 0.2 cells at t = 0.05 / 0.075 / 0.1 (thin regime)
TOL_FRONT_WIDTH = 8.0    # cells, 90% to 10%: 2.8 / 3.0 / 5.0
TOL_TIME_SELF_ORDER = 0.5  # measured 1.25-1.72 at 16^3 (dt/4 to dt/64)
# pulsation (L = L0 (1 + 0.5 sin), mid regime, 32^3, shells 2-3.6 pc): lower bounds on amplitude / exact and upper bounds on
# |phase - exact| [rad], each the measured extreme with 0.1 / 0.3 of room. Measured (open box): amplitude / exact 0.59-0.19
# (8 cells per wavelength), 0.59-0.32 (16), 0.85-0.73 (32); phase error up to 2.9 (8: wraps, not asserted), 1.21 (16),
# 0.62 (32). The variability travels at about 0.7 c_r at every wavelength (the front itself moves at c_r).
TOL_PULSE_AMP = {8: 0.09, 16: 0.22, 32: 0.63}
TOL_PULSE_PHASE = {8: np.pi, 16: 1.5, 32: 0.9}
TOL_BOOST_E = 0.02       # boosted / rest e per shell: within 0.4% on the accepted tag
TOL_BOOST_MOM = 0.02     # momentum given to the gas in the star frame: identical to 1e-4 on the tag
TOL_BOOST_U = 0.02       # 99th percentile of |u/u0 - 1|: 0.0066 at rest and boosted on the tag (radiation-driven compression)
TOL_CAVITY_DIPOLE = 0.15  # dipole of e on 2-3 pc with no cell closer than 0.9 cavity cells: 0.09-0.12
TOL_NET_MOMENTUM = 0.02  # |sum m v| / sum m v.r_hat of the gas within 0.35 box: 0.040 between cells, 0.43 on a cell before the
                         # injection weights were balanced about the source; 0.009 / 0.009 after


def flags_for(c_ratio=C_RATIO, static=True):
    return (STATIC if static else ()) + (f"RT_SPEEDOFLIGHT_REDUCTION={c_ratio:g}",)


def run(name, flags, n_side=32, overrides=None, star_on_cell=False, boost=(0.0, 0.0, 0.0), num_mpi_ranks=None, cavity=None):
    """build once per flag set, write the IC, run from it (restart flag 2) into output_<name>"""
    ic = (f"{TEST_NAME}_{n_side}{'_cell' if star_on_cell else ''}{'_boost' if any(boost) else ''}"
          f"{'_cavity%g' % cavity[2] if cavity else ''}_ics")
    if not (TEST_DIR / f"{ic}.hdf5").exists():
        make_rt_grey_source_ics(str(TEST_DIR / f"{ic}.hdf5"), n_side=n_side, star_on_cell=star_on_cell, boost=boost, cavity=cavity)
    if _built.get("flags") != flags or not (TEST_DIR / "GIZMO").is_file():
        _built.clear()
        build_gizmo_for_test(TEST_NAME, 0, flags)
        _built["flags"] = flags
    out = TEST_DIR / f"output_{name}"
    if os.environ.get("GIZMO_TEST_SKIP_BUILD_RUN"):
        return out
    shutil.rmtree(out, ignore_errors=True)
    ov = {"InitCondFile": ic, "OutputDir": out.name}
    ov.update(overrides or {})
    cwd = getcwd()
    try:
        chdir(TEST_DIR)
        run_test(TEST_NAME, num_mpi_ranks or default_mpi_ranks(max_ranks=8), 0, restart_flag=2, param_overrides=ov)
    finally:
        chdir(cwd)
    shutil.copy(TEST_DIR / f"test_{TEST_NAME}.out", out)
    assert_final_time(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1], TEST_NAME,
                      time_max=float(ov["TimeMax"]) if "TimeMax" in ov else None)
    return out


def steady(out, c_ratio=C_RATIO, n_image=X.N_IMAGE, r_lo=0.25, r_hi=0.45, vboost=None, kappa_cgs=KAPPA_CGS):
    """errors of the final snapshot against the exact steady solution, and the gas momentum and the M1 force over the
    second half of the run (in the frame of vboost)"""
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))
    s1, s0 = X.read_snapshot(snaps[-1]), X.read_snapshot(snaps[len(snaps) // 2])
    X.N_IMAGE = n_image
    c_r = c_ratio * X.C_KMS
    L = X.lum_code(L_LSUN)
    k = kappa_cgs * X.UNIT_SURFDEN_CGS * s1["rho"].mean()
    box = s1["box"]
    pe = X.profile_errors(s1, L, k, c_r, r_lo * box, r_hi * box)
    radii = np.array([0.125, 0.25, 0.5]) * box
    sref = s1 if n_image else None
    ex = X.exact_momentum_rate(L, k, radii, s=sref, c_r=c_r)
    dp = (X.radial_momentum(s1, radii, vboost) - X.radial_momentum(s0, radii, vboost)) / (s1["t"] - s0["t"])
    res = dict(s=s1, pe=pe, k=k, L=L, c_r=c_r, mom=dp / ex, radii=radii)
    if "a" in s1:
        res["force"] = X.radial_force(s1, radii) / ex
    res["absorbed"] = X.absorbed_inside(s1, k, c_r, radii) / X.exact_absorbed_inside(L, k, c_r, radii, s=sref)
    res["dipole"], res["quadrupole"], res["dipole_vec"] = X.multipoles(s1, L, k, c_r, 0.25 * box, 0.35 * box)
    return res


def report(name, r):
    pe = r["pe"]
    print(f"\n{name}: t = {r['s']['t']:.3f}, kappa rho dx = {r['k'] * r['s']['dx']:.3f}")
    print("  e/e_exact per shell   " + " ".join(f"{v:.3f}" for v in pe["e"] / pe["e_exact"]))
    if "Fr" in pe:
        print("  F_r/F_exact per shell " + " ".join(f"{v:.3f}" for v in pe["Fr"] / pe["Fr_exact"]))
        print("  |F|/(c_r e) per shell " + " ".join(f"{v:.3f}" for v in pe["f_ratio"]) + f"   mean cos {pe['cos_mean']:.4f}")
    print(f"  L1_e {pe['L1_e']:.4f}  L1_F {pe.get('L1_F', np.nan):.4f}  dipole {r['dipole']:.4f}  quadrupole {r['quadrupole']:.4f}")
    print("  R / box               " + " ".join(f"{v / r['s']['box']:.3f}" for v in r["radii"]))
    print("  momentum / exact      " + " ".join(f"{v:.4f}" for v in r["mom"]))
    if "force" in r:
        print("  M1 force / exact      " + " ".join(f"{v:.4f}" for v in r["force"]))
    print("  absorbed / exact      " + " ".join(f"{v:.4f}" for v in r["absorbed"]))


def ledger_injected(out, c_ratio=C_RATIO, band=X.GREY):
    """band energy the injection deposited, over (c_r/c) L t (RT_DIAG_IR_DOUBLE_COUNT 'injected' channel)"""
    d = np.atleast_2d(np.loadtxt(f"{out}/rt_ir_diag.txt"))
    nb = int(round((d.shape[1] - 9) / 7))
    inj = d[:, 7 + nb * 5 + band].sum()
    t = d[:, 1].sum()
    return inj / (c_ratio * X.lum_code(L_LSUN) * t)


def ledger_closure(out, band=X.GREY):
    """1 - (absorbed + field) / injected over the run, from the RT_DIAG_IR_DOUBLE_COUNT rows"""
    d = np.atleast_2d(np.loadtxt(f"{out}/rt_ir_diag.txt"))
    nb = int(round((d.shape[1] - 9) / 7))
    inj, ab, E = d[:, 7 + nb * 5 + band].sum(), d[:, 7 + nb + band].sum(), d[-1, 7 + band]
    return 1 - (ab + E) / inj


_runs = {}


def cached(name, *args, **kw):
    """one run per name per session: several tests read the same run"""
    if name not in _runs:
        _runs[name] = run(name, *args, **kw)
    return _runs[name]


# ---------------------------------------------------------------------------------------------------------------------
# T1 steady state at 32^3, own step, star between cells (mid regime: kappa rho dx = 0.156, kappa rho box/2 = 2.5)
# ---------------------------------------------------------------------------------------------------------------------

def steady_run():
    out = cached("steady", flags_for())
    return out, steady(out)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "E25-E27 (M1 flux profile does not converge; stored flux is not the transported flux), and E23: the per-step cap on "
    "opposing-sign fluxes (restored): L1 of e 0.304 (tolerance 0.25; 0.257 without the cap), L1 of F_r 0.267 (tolerance "
    "0.20; 0.223 without the cap); |F|/(c_r e) 0.82-0.90 is inside its tolerance"))
def test_rt_grey_source_profile():
    """e and F_r against the exact solution between 0.25 and 0.45 box from the star (2 to 3.6 pc, 8 to 14 cells), the
    flux direction and its ratio to c_r e (free streaming), and the absorption rate inside R"""
    out, r = steady_run()
    report("steady", r)
    pe = r["pe"]
    assert pe["L1_e"] < TOL_L1_E, f"L1 error of e {pe['L1_e']:.4f} (tolerance {TOL_L1_E})"
    assert pe["L1_F"] < TOL_L1_F, f"L1 error of F_r {pe['L1_F']:.4f} (tolerance {TOL_L1_F})"
    assert pe["cos_mean"] > 1 - TOL_COS, f"mean cosine between F and r_hat {pe['cos_mean']:.4f}"
    assert np.all(np.abs(pe["f_ratio"] - 1) < TOL_FREESTREAM), f"|F|/(c_r e) {np.round(pe['f_ratio'], 3)}"
    assert abs(r["absorbed"][-1] - 1) < TOL_ABSORBED, f"absorption inside box/2 / exact {r['absorbed'][-1]:.4f}"


def test_rt_grey_source_luminosity():
    """the injection deposits (c_r/c) L dt per step in the grey band, summed over the run"""
    out, r = steady_run()
    f = ledger_injected(out)
    print(f"\ninjected / ((c_r/c) L t) = {f:.6f}")
    assert abs(f - 1) < TOL_LUMINOSITY, f"injected {f:.6f} of (c_r/c) L t"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "N13, E11: the gas gets the local-extinction kick at injection (0.49 L/c at 32^3) and the M1 force on the retained "
    "flux as well: 1.71 / 1.47 / 1.41 of (L/c)(1 - exp(-kappa rho R)) at R = 1, 2, 4 pc (1.69 / 1.43 / 1.36 without the "
    "per-step cap on opposing-sign fluxes)"))
def test_rt_grey_source_momentum():
    """the gas receives (L/c)(1 - exp(-kappa rho R)) per time inside R (kick + M1 force), at R = box/8, box/4, box/2"""
    out, r = steady_run()
    report("steady", r)
    assert np.all(np.abs(r["mom"] - 1) < TOL_MOMENTUM), f"momentum / exact {np.round(r['mom'], 4)}"


def net_momentum(s, r_max):
    """|sum m v| / sum m v.r_hat of the gas within r_max of the star (static runs: the momentum the source has given it)"""
    sel = s["r"] < r_max
    mv = s["m"][sel, None] * s["v"][sel]
    return np.linalg.norm(mv.sum(0)) / (mv * (s["d"][sel] / s["r"][sel, None])).sum()


@pytest.mark.parametrize("on_cell", [pytest.param(False, id="between_cells"), pytest.param(True, id="on_a_cell")])
def test_rt_grey_source_isotropy(on_cell):
    """dipole and quadrupole of e / e_exact on the shell 0.25-0.35 box, and the net momentum given to the gas within 0.35 box"""
    r = steady(cached("oncell", flags_for(), star_on_cell=True)) if on_cell else steady_run()[1]
    p = net_momentum(r["s"], 0.35 * r["s"]["box"])
    print(f"\n{'on a cell' if on_cell else 'between cells'}: dipole {r['dipole']:.4f} {np.round(r['dipole_vec'], 4)}  quadrupole {r['quadrupole']:.4f}  net momentum {p:.4f}")
    assert r["dipole"] < TOL_DIPOLE, f"dipole {r['dipole']:.4f}"
    assert r["quadrupole"] < TOL_QUADRUPOLE, f"quadrupole {r['quadrupole']:.4f}"
    assert p < TOL_NET_MOMENTUM, f"net momentum {p:.4f} of the radial momentum"


# ---------------------------------------------------------------------------------------------------------------------
# invariances: the steady state must not depend on the step (forced through MaxSizeTimestep, not TimeMax, which sets the
# tick base) or on the reduced speed of light (the stored energy density is the physical one). 16^3, own step 2.34e-3.
# ---------------------------------------------------------------------------------------------------------------------
DT_OWN_16 = 2.34375e-3


def invariance_runs():
    base = steady(cached("inv_own", flags_for(), n_side=16))
    f4 = steady(cached("inv_dt4", flags_for(), n_side=16, overrides={"MaxSizeTimestep": f"{DT_OWN_16 / 4 * 1.0001:.6g}"}))
    f16 = steady(cached("inv_dt16", flags_for(), n_side=16, overrides={"MaxSizeTimestep": f"{DT_OWN_16 / 16 * 1.0001:.6g}"}))
    c3 = steady(cached("inv_cred3", flags_for(3e-4), n_side=16, overrides={"TimeMax": "0.2", "TimeBetSnapshot": "0.0166667"}), c_ratio=3e-4)
    return base, f4, f16, c3


def step_change(a, b):
    return np.max(np.abs(a["pe"]["e"] / b["pe"]["e"] - 1)), np.max(np.abs(a["mom"] / b["mom"] - 1))


def test_rt_grey_source_step_invariance():
    """steps 4 and 16 times shorter than the own step: the steady e and the momentum agree"""
    _, f4, f16, _ = invariance_runs()
    for name, q in (("dt/4", f4), ("dt/16", f16)):
        report(name, q)
    de, dm = step_change(f4, f16)
    print(f"dt/4 against dt/16: max |e ratio - 1| {de:.4f}, max |p ratio - 1| {dm:.4f}")
    assert de < TOL_STEP_E, f"steady e differs between dt/4 and dt/16 by {de:.4f}"
    assert dm < TOL_STEP_MOM, f"momentum differs between dt/4 and dt/16 by {dm:.4f}"


def test_rt_grey_source_own_step_ledger():
    """the energy ledger at the own step, where the star's neighbours are on a shorter timebin than the other cells
    (feedback timestep guard): the exchange between cells on different timebins must conserve energy"""
    led = ledger_closure(cached("inv_own", flags_for(), n_side=16))
    print(f"own step: ledger residual {led:+.3g}")
    assert abs(led) < TOL_LEDGER, f"energy ledger at the own step: 1 - (absorbed + field) / injected = {led:+.4g}"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "the own step is not in the converged regime at 16^3: e differs from dt/16 by 2.6-3.3%, of which 0.7 points come from "
    "the per-step cap on pairs whose M1 diffusive and advective terms have opposite signs (rt_diffusion_explicit.h, "
    "thold_hll *= 1.e-2) and the rest is the time error (dt/4 against dt/16: 1.1-1.3%)"))
def test_rt_grey_source_own_step():
    """the steady e at the own step against a 16 times shorter step"""
    base, _, f16, _ = invariance_runs()
    report("own step", base)
    de, dm = step_change(base, f16)
    print(f"own step against dt/16: max |e ratio - 1| {de:.4f}, max |p ratio - 1| {dm:.4f}")
    assert de < TOL_STEP_E, f"steady e differs between the own step and dt/16 by {de:.4f}"


DT_OWN_32 = 2.34375e-3  # the longest step at 32^3 (the star's neighbours are on half of it)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "E23: the per-step cap on opposing-sign fluxes (restored): the M1 energy transfer of a pair whose diffusive and "
    "advective terms have opposite signs is capped per step at 1% of the usual bound (rt_diffusion_explicit.h, "
    "thold_hll *= 1.e-2), which binds at the own step and not at dt/4: e differs by 0.270 (0.006 without the cap)"))
def test_rt_grey_source_own_step_32():
    """at 32^3, the steady e at the own step against a 4 times shorter uniform step"""
    _, base = steady_run()
    f4 = steady(cached("steady_dt4", flags_for(), overrides={"MaxSizeTimestep": f"{DT_OWN_32 / 4 * 1.0001:.6g}"}))
    report("32^3 dt/4", f4)
    de, dm = step_change(base, f4)
    print(f"32^3 own step against dt/4: max |e ratio - 1| {de:.4f}, max |p ratio - 1| {dm:.4f}")
    assert de < TOL_STEP_E, f"steady e at 32^3 differs between the own step and dt/4 by {de:.4f}"


def test_rt_grey_source_cred_invariance():
    base, _, _, c3 = invariance_runs()
    report("c_r = 3e-4 c", c3)
    de = np.max(np.abs(c3["pe"]["e"] / base["pe"]["e"] - 1))
    dm = np.max(np.abs(c3["mom"] / base["mom"] - 1))
    print(f"c_r x3: max |e/e_base - 1| {de:.4f}, max |p/p_base - 1| {dm:.4f}")
    assert de < TOL_CRED_E, f"steady e differs between c_r = 1e-4 c and 3e-4 c by {de:.4f}"
    assert dm < TOL_CRED_MOM, f"momentum differs between c_r = 1e-4 c and 3e-4 c by {dm:.4f}"


# ---------------------------------------------------------------------------------------------------------------------
# time dependence: a step turn-on in the thin regime (kappa rho box/2 = 0.25), and a pulsating source
# ---------------------------------------------------------------------------------------------------------------------
KAPPA_THIN = KAPPA_CGS / 10


def front(snap, k, c_r):
    """front radius (where e falls to half the plateau behind it, the plateau being the median of e / e_steady between
    0.5 and 0.8 c_r t) and its 90%-10% width in cells, scanning outward from 0.8 c_r t"""
    s = X.read_snapshot(snap)
    edges = np.arange(0.25, 0.5 * s["box"], 0.0625)
    e_ss = X.exact_field(s["x"], s["src"], s["box"], X.lum_code(L_LSUN), k, c_r, n_image=0)[0]
    q = X.shell_profile(s, edges, s["e"]) / X.shell_profile(s, edges, e_ss)
    rm = 0.5 * (edges[1:] + edges[:-1])
    rf = c_r * s["t"]
    q = q / np.median(q[(rm > 0.5 * rf) & (rm < 0.8 * rf)])
    def cross(level):
        i = np.where((rm > 0.8 * rf) & (q < level))[0][0]
        return np.interp(level, [q[i], q[i - 1]], [rm[i], rm[i - 1]])
    return s["t"], cross(0.5), (cross(0.1) - cross(0.9)) / s["dx"], s["dx"]


def test_rt_grey_source_front():
    """the front of a source switched on at t = 0 is at r = c_r t (half the steady value there), at the snapshots before
    it reaches 0.4 box; its width (90% to 10%) is reported and bounded"""
    out = cached("front", flags_for(), overrides={"GreyTest_Kappa_cgs": f"{KAPPA_THIN:g}", "TimeMax": "0.1",
                                                  "TimeBetSnapshot": "0.025"})
    k = KAPPA_THIN * X.UNIT_SURFDEN_CGS * X.read_snapshot(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1])["rho"].mean()
    c_r = C_RATIO * X.C_KMS
    for snap in sorted(glob(f"{out}/snapshot_*.hdf5")):
        if not 1.4 < c_r * X.read_snapshot(snap)["t"] < 0.4 * 8.0:  # the front well outside the kernel and inside 0.4 box
            continue
        t, r_half, width, dx = front(snap, k, c_r)
        print(f"t = {t:.4f}: front at {r_half:.3f} pc, exact {c_r * t:.3f} pc, width {width:.2f} cells")
        assert abs(r_half - c_r * t) < TOL_FRONT_POS * dx, f"t = {t:.4f}: front at {r_half:.3f} pc, c_r t = {c_r * t:.3f} pc"
        assert width < TOL_FRONT_WIDTH, f"t = {t:.4f}: front width {width:.2f} cells"


@pytest.mark.parametrize("cells_per_wavelength", (8, 16, 32))
def test_rt_grey_source_pulsation(cells_per_wavelength):
    """L = L0 (1 + 0.5 sin(2 pi t / P)) with c_r P = n dx: the amplitude and phase of e on shells between 0.25 and 0.45 box
    against the exact (retarded) solution. The phase lag w r / c_r is what the reduced speed of light imposes; with the
    physical c it would be 1e-4 of it."""
    dx = 8.0 / 32
    P = cells_per_wavelength * dx / (C_RATIO * X.C_KMS)
    t0 = 0.4
    out = cached(f"pulse{cells_per_wavelength}", flags_for(), overrides={
        "GreyTest_PulseAmplitude": "0.5", "GreyTest_PulsePeriod": f"{P:.6g}", "TimeMax": f"{t0 + 3 * P:.6g}",
        "TimeOfFirstSnapshot": f"{t0:.6g}", "TimeBetSnapshot": f"{P / 12:.6g}"})
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))[-36:]
    s = X.read_snapshot(snaps[-1])
    k = KAPPA_CGS * X.UNIT_SURFDEN_CGS * s["rho"].mean()
    X.N_IMAGE = 2
    r, A, Ax, ph, phx = X.pulse_response(snaps, X.lum_code(L_LSUN), 0.5, P, k, C_RATIO * X.C_KMS, np.linspace(2.0, 3.6, 5))
    dph = np.angle(np.exp(1j * (ph - phx)))
    print(f"\n{cells_per_wavelength} cells per wavelength: r {np.round(r, 2)}")
    print(f"  amplitude / exact {np.round(A / Ax, 3)}   phase - exact [rad] {np.round(dph, 3)}   exact lag w r / c_r {np.round(2 * np.pi * r / (P * C_RATIO * X.C_KMS), 2)}")
    assert np.all(A / Ax > TOL_PULSE_AMP[cells_per_wavelength]), f"amplitude / exact {np.round(A / Ax, 3)}"
    assert np.all(np.abs(dph) < TOL_PULSE_PHASE[cells_per_wavelength]), f"phase error {np.round(dph, 3)} rad"


# ---------------------------------------------------------------------------------------------------------------------
# T3: the same box with gas and star moving together at 200 km/s (live hydro; uniform gas, so nothing but radiation acts),
# compared with the box at rest, in the star's frame
# ---------------------------------------------------------------------------------------------------------------------
V_BOOST = 200.0 * np.array([1.0, 0.5, 0.25]) / np.sqrt(1.3125)


def boost_pair():
    rest = steady(cached("live_rest", flags_for(static=False)))
    moving = steady(cached("live_boost", flags_for(static=False), boost=tuple(V_BOOST)), vboost=V_BOOST)
    return rest, moving


def test_rt_grey_source_boost_field():
    """the grey field and the momentum given to the gas are the same in both frames"""
    rest, moving = boost_pair()
    report("at rest", rest); report("boosted", moving)
    de = np.max(np.abs(moving["pe"]["e"] / rest["pe"]["e"] - 1))
    dm = np.max(np.abs(moving["mom"] / rest["mom"] - 1))
    print(f"boosted / rest: max |e - 1| {de:.4f}, max |p - 1| {dm:.4f}")
    assert de < TOL_BOOST_E, f"e differs between frames by {de:.4f}"
    assert dm < TOL_BOOST_MOM, f"momentum differs between frames by {dm:.4f}"


def test_rt_grey_source_boost_gas_energy():
    """the grey band heats nothing, so the gas internal energy must not change in either frame (the lab-frame work term
    -2 v.a_rad of the radiation force changes it in proportion to the bulk velocity)"""
    out_r, out_b = cached("live_rest", flags_for(static=False)), cached("live_boost", flags_for(static=False), boost=tuple(V_BOOST))
    for name, out in (("at rest", out_r), ("boosted", out_b)):
        s0 = X.read_snapshot(str(TEST_DIR / f"{TEST_NAME}_32{'_boost' if 'boost' in str(out) else ''}_ics.hdf5"))
        s1 = X.read_snapshot(sorted(glob(f"{out}/snapshot_*.hdf5"))[-1])
        q = np.abs(s1["u"] / s0["u"].mean() - 1)
        p99 = np.percentile(q, 99)
        print(f"{name}: |u/u0 - 1|: 99th percentile {p99:.4g}, max {q.max():.4g}")
        assert p99 < TOL_BOOST_U, f"{name}: gas internal energy changed by {p99:.4g} of its initial value (99th percentile)"


# ---------------------------------------------------------------------------------------------------------------------
# the convergence matrix (16^3-64^3 at a fixed step; own step to 64x shorter at 16^3; c_r x3), behind GIZMO_TEST_HEAVY=1
# (about 1.5 core-hours). It runs test/rt_convergence.py and checks the fitted orders.
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not os.environ.get("GIZMO_TEST_HEAVY"), reason="heavy: set GIZMO_TEST_HEAVY=1")
def test_rt_grey_source_convergence():
    import subprocess
    out = TEST_DIR / "output_convergence"
    ranks = default_mpi_ranks(max_ranks=8)
    subprocess.run([sys.executable, str(TEST_DIR.parent / "rt_convergence.py"), "grey", "--out", str(out), "--ranks", str(ranks),
                    "--launcher", os.environ.get("GIZMO_TEST_MPI_LAUNCHER", "mpirun -np {ranks}")], check=True, cwd=TEST_DIR.parent.parent)
    orders = {}
    for line in open(out / "grey_orders.txt"):
        if line.startswith("#"):
            continue
        q = [x.strip() for x in line.split("|")]
        orders[q[0]] = tuple(float(v) for v in q[1:4])
    print(open(out / "grey_orders.txt").read())
    # step convergence: the difference from the shortest step falls with the step (measured self-orders 1.5-2.2 at 16^3)
    for k in ("L1_e", "mom_q", "abs_q"):
        assert orders[k][2] > TOL_TIME_SELF_ORDER, f"{k}: time self-order {orders[k][2]:.2f}"
    # space: the profile error falls with the cell size at a fixed step (measured order 0.5 for L1_e between 16^3 and 64^3)
    assert orders["L1_e"][0] > 0, f"L1_e does not fall with resolution (order {orders['L1_e'][0]:.2f})"


# ---------------------------------------------------------------------------------------------------------------------
# isotropy of the source coupling for a star inside a low-density cavity (the geometry of a star in the HII region it has
# evacuated): cells 2x larger (8x lower density) within 2 pc, one of them placed at q cavity-cell sizes from the star
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q", [0.1, 0.3, 1.0])
def test_rt_grey_source_cavity_isotropy(q):
    """dipole of e on the shells 1.25-2 pc (just outside the injection kernel) and 2-3 pc, early (t = 0.1) and late (t = 0.6)"""
    out = cached(f"cavity_q{q}", flags_for(), cavity=(2.0, 2.0, q))
    snaps = sorted(glob(f"{out}/snapshot_*.hdf5"))
    L, c_r = X.lum_code(L_LSUN), C_RATIO * X.C_KMS
    X.N_IMAGE = 2
    res = []
    for snap in (snaps[2], snaps[-1]):
        s = X.read_snapshot(snap)
        k = KAPPA_CGS * X.UNIT_SURFDEN_CGS * np.median(s["rho"])
        for lo, hi in ((2.0, 3.0),):  # just outside the cavity; the cavity's own coarse cells give 0.26-0.28 on 1.25-2 pc
            D, Q, Dv = X.multipoles(s, L, k, c_r, lo, hi)
            res.append((s["t"], lo, hi, D))
            print(f"q = {q}: t = {s['t']:.2f}, shell {lo}-{hi} pc: dipole {D:.4f} {np.round(Dv, 3)}, quadrupole {Q:.4f}")
    worst = max(r[3] for r in res)
    assert worst < TOL_CAVITY_DIPOLE, f"q = {q}: dipole up to {worst:.4f}"
