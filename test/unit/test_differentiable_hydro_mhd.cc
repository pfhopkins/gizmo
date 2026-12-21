#include "differentiable_hydro_mhd.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace gizmo_diff;

namespace {

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(uint64_t seed) : gen(seed) {}
    double unif(double a, double b) {
        std::uniform_real_distribution<double> d(a, b);
        return d(gen);
    }
    double norm() {
        std::normal_distribution<double> d(0.0, 1.0);
        return d(gen);
    }
};

double rel_err(double a, double b) {
    return std::abs(a - b) / std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

void check_bar(const char* name, double val, double tol) {
    std::printf("  %-56s : %.3e (tol %.1e) -> %s\n", name, val, tol, (val <= tol) ? "PASS" : "FAIL");
    if (!(val <= tol) || std::isnan(val)) {
        std::fprintf(stderr, "FAILED BAR: %s = %.6e > %.6e\n", name, val, tol);
        std::exit(1);
    }
}

// Generic asymmetric smooth 2D/3D MHD initial state (no flat directions or exact grid-symmetric crests)
void fill_generic_mhd_ic(const CartesianGridSpec& g, const DiffConfig& cfg,
                         const Kokkos::View<double**>& U0)
{
    const int nc = g.ncells(), nv = cfg.mhd ? 9 : 5;
    auto hU = Kokkos::create_mirror_view(U0);
    for (int i = 0; i < nc; ++i) {
        int ix, iy, iz;
        g.coords(i, ix, iy, iz);
        double fx = (ix + 0.5) / g.nx, fy = (iy + 0.5) / g.ny;
        double fz = (cfg.dim == 3 && g.nz > 1) ? ((iz + 0.5) / g.nz) : 0.0;
        double rho = 1.0 + 0.22 * std::sin(2 * kPi * fx + 0.137) * std::cos(2 * kPi * fy + 0.419)
                         + 0.09 * std::sin(2 * kPi * (fx + fy + fz) + 0.613);
        double ux  = 0.24 + 0.11 * std::cos(2 * kPi * fy + 0.271) + 0.06 * std::sin(2 * kPi * (fx + fz) + 0.313);
        double uy  = 0.18 - 0.10 * std::sin(2 * kPi * fx + 0.523) + 0.07 * std::cos(2 * kPi * (fy + fz) + 0.719);
        double uz  = 0.13 + 0.08 * std::sin(2 * kPi * (fx + fy + fz) + 0.531);
        double P   = 1.15 + 0.26 * std::cos(2 * kPi * (fx + fy - fz) + 0.173);
        double Bx  = 0.42 + 0.08 * std::sin(2 * kPi * fy + 0.617) + 0.05 * std::cos(2 * kPi * (fx + fz) + 0.223);
        double By  = 0.27 - 0.06 * std::cos(2 * kPi * fx + 0.811) + 0.05 * std::sin(2 * kPi * (fy - fz) + 0.431);
        double Bz  = 0.17 + 0.06 * std::cos(2 * kPi * (fx - fy + fz) + 0.917);
        double psi = 0.03 * std::sin(2 * kPi * fx + 0.113) + 0.025 * std::cos(2 * kPi * (fy + fz) + 0.631);
        double W[9] = {rho, ux, uy, uz, P, Bx, By, Bz, psi};
        double U[9];
        PrimConsDiff::prim_to_cons(W, U, cfg);
        for (int v = 0; v < nv; ++v) hU(i, v) = U[v];
    }
    Kokkos::deep_copy(U0, hU);
}

// ============================================================================
// [1] Piece-by-Piece Micro-Kernel Verification (FD, Transpose, Degeneracies, Teeth)
// ============================================================================
void test_microkernels() {
    std::printf("[1] Piece-by-Piece Micro-Kernels (PrimCons, C^1 Limiter, HalfStep, Riemann, Meshless+IFT, Gravity, Feedback):\n");
    Rng rng(20261221ULL);
    const double h = 1e-6;

    // 1a. PrimConsDiff (Hydro + MHD + floor clamps)
    double max_pc_fd = 0.0, max_pc_adj = 0.0;
    for (int trial = 0; trial < 40; ++trial) {
        DiffConfig cfg;
        cfg.mhd = (trial % 2 == 1);
        int nv = cfg.mhd ? 9 : 5;
        double U[9] = {}, dU[9] = {}, W_bar[9] = {};
        U[0] = (trial == 3) ? 1e-10 : rng.unif(0.4, 2.5);
        double rho_eff = std::max(U[0], cfg.rho_floor);
        U[1] = rho_eff * rng.unif(-0.8, 0.8); U[2] = rho_eff * rng.unif(-0.8, 0.8); U[3] = rho_eff * rng.unif(-0.8, 0.8);
        if (cfg.mhd) {
            U[5] = rng.unif(-0.9, 0.9); U[6] = rng.unif(-0.9, 0.9);
            U[7] = rng.unif(-0.9, 0.9); U[8] = rng.unif(-0.5, 0.5);
        }
        double ke = 0.5 * (U[1]*U[1] + U[2]*U[2] + U[3]*U[3]) / std::max(U[0], cfg.rho_floor);
        double me = cfg.mhd ? 0.5 * (U[5]*U[5] + U[6]*U[6] + U[7]*U[7]) : 0.0;
        U[4] = (trial == 5) ? (ke + me - 0.1) : (ke + me + rng.unif(0.5, 3.0));
        for (int k = 0; k < nv; ++k) { dU[k] = rng.norm(); W_bar[k] = rng.norm(); }

        double W[9] = {}, dW[9] = {}, U_bar[9] = {};
        uint32_t mask = PrimConsDiff::cons_to_prim(U, W, cfg);
        PrimConsDiff::cons_to_prim_tangent(U, dU, W, dW, mask, cfg);
        PrimConsDiff::cons_to_prim_adjoint(U, W_bar, U_bar, mask, cfg);

        double lhs = 0.0, rhs = 0.0;
        for (int k = 0; k < nv; ++k) {
            if (std::isnan(dW[k]) || std::isnan(U_bar[k])) std::exit(2);
            lhs += W_bar[k] * dW[k]; rhs += U_bar[k] * dU[k];
        }
        max_pc_adj = std::max(max_pc_adj, rel_err(lhs, rhs));

        if (trial != 3 && trial != 5) {
            double Up[9], Um[9], Wp[9], Wm[9];
            for (int k = 0; k < nv; ++k) { Up[k] = U[k] + h*dU[k]; Um[k] = U[k] - h*dU[k]; }
            PrimConsDiff::cons_to_prim_t(Up, Wp, mask, cfg);
            PrimConsDiff::cons_to_prim_t(Um, Wm, mask, cfg);
            for (int k = 0; k < nv; ++k)
                max_pc_fd = std::max(max_pc_fd, rel_err(dW[k], (Wp[k] - Wm[k]) / (2.0 * h)));
        }
        // Also verify prim_to_cons_adjoint
        double U2[9] = {}, dU2[9] = {}, Wb2[9] = {}, Ub2[9] = {};
        for (int k = 0; k < nv; ++k) Ub2[k] = rng.norm();
        PrimConsDiff::prim_to_cons_tangent(W, dW, U2, dU2, cfg);
        PrimConsDiff::prim_to_cons_adjoint(W, Ub2, Wb2, cfg);
        double l2 = 0.0, r2 = 0.0;
        for (int k = 0; k < nv; ++k) { l2 += Ub2[k] * dU2[k]; r2 += Wb2[k] * dW[k]; }
        max_pc_adj = std::max(max_pc_adj, rel_err(l2, r2));
    }
    check_bar("PrimConsDiff (Hydro+MHD) tangent vs FD", max_pc_fd, 1e-8);
    check_bar("PrimConsDiff (Hydro+MHD+clamps) <y_bar, J dx>", max_pc_adj, 1e-13);

    // 1b. GradientLimiterDiff (true C^1 squared van Albada at exact extremum dm=0!) & HalfStepDiff (with d/d(half_dt)!)
    {
        // Exact crest/extremum C^1 continuity check: dm = 0, dp = 0.4 -> central FD must be O(h) -> 0!
        double wm = 1.0, w0 = 1.0, wp = 1.4;
        uint32_t lm = GradientLimiterDiff::branches(wm, w0, wp);
        double s = 0.0, ds = 0.0;
        GradientLimiterDiff::limit_tangent(wm, w0, wp, 0.0, 1.0, 0.0, 10.0, 1, lm, s, ds);
        double hm = 1e-7;
        uint32_t lmp = GradientLimiterDiff::branches(wm, w0 + hm, wp);
        uint32_t lmm = GradientLimiterDiff::branches(wm, w0 - hm, wp);
        double fd_ext = (GradientLimiterDiff::limit(wm, w0 + hm, wp, 10.0, 1, lmp)
                       - GradientLimiterDiff::limit(wm, w0 - hm, wp, 10.0, 1, lmm)) / (2.0 * hm);
        check_bar("C^1 Squared van-Albada zero kink at exact crest dm=0", std::abs(ds - fd_ext), 1e-5);

        // Explicit TVD/MC value-correctness assertions (kills branches_mc relational/sign mutants!)
        double mc_err = 0.0;
        auto chk_mc = [&](double a_wm, double a_w0, double a_wp, double expected) {
            uint32_t m = GradientLimiterDiff::branches(a_wm, a_w0, a_wp);
            double got = GradientLimiterDiff::limit(a_wm, a_w0, a_wp, 1.0, 2, m);
            mc_err = std::max(mc_err, std::abs(got - expected));
        };
        chk_mc(1.0, 2.0, 1.0, 0.0);    // extremum (dm*dp < 0 -> 0)
        chk_mc(1.0, 1.1, 2.0, 0.2);    // sel=0: 2*dm = 0.2 < 2*dp=1.8, 0.5*(dm+dp)=0.5
        chk_mc(0.0, 0.9, 1.0, 0.2);    // sel=1: 2*dp = 0.2 < 2*dm=1.8, 0.5*(dm+dp)=0.5
        chk_mc(1.0, 2.0, 3.0, 1.0);    // sel=2: 0.5*(dm+dp) = 1.0 < 2*dm=2, 2*dp=2
        chk_mc(3.0, 2.0, 0.5, -1.25);  // negative slope (dm=-1, dp=-1.5 -> -min(2,3,1.25) = -1.25)
        check_bar("GradientLimiterDiff MC exact TVD branch values", mc_err, 1e-14);
    }

    double max_hs_fd = 0.0, max_hs_adj = 0.0;
    for (int trial = 0; trial < 40; ++trial) {
        DiffConfig cfg;
        cfg.mhd = (trial % 2 == 1);
        cfg.limiter_mode = (trial % 3 == 0) ? 2 : 1;
        int nv = cfg.mhd ? 9 : 5;

        double wm = rng.unif(0.5, 2.0), w0 = rng.unif(0.5, 2.0), wp = rng.unif(0.5, 2.0);
        double dwm = rng.norm(), dw0 = rng.norm(), dwp = rng.norm(), sb = rng.norm();
        uint32_t lm = GradientLimiterDiff::branches(wm, w0, wp);
        double s = 0.0, ds = 0.0, bm = 0.0, b0 = 0.0, bp = 0.0;
        GradientLimiterDiff::limit_tangent(wm, w0, wp, dwm, dw0, dwp, 32.0, cfg.limiter_mode, lm, s, ds);
        GradientLimiterDiff::limit_adjoint(wm, w0, wp, sb, 32.0, cfg.limiter_mode, lm, bm, b0, bp);
        max_hs_adj = std::max(max_hs_adj, rel_err(sb * ds, bm * dwm + b0 * dw0 + bp * dwp));

        double W[9] = {}, sx[9] = {}, sy[9] = {}, sz[9] = {};
        double dW[9] = {}, dsx[9] = {}, dsy[9] = {}, dsz[9] = {}, obar[9] = {};
        W[0] = rng.unif(0.6, 2.0); W[4] = rng.unif(0.6, 2.5);
        for (int k = 1; k < 4; ++k) W[k] = rng.unif(-0.5, 0.5);
        for (int k = 5; k < nv; ++k) W[k] = rng.unif(-0.6, 0.6);
        for (int k = 0; k < nv; ++k) {
            sx[k] = rng.unif(-1.0, 1.0); sy[k] = rng.unif(-1.0, 1.0); sz[k] = rng.unif(-1.0, 1.0);
            dW[k] = rng.norm(); dsx[k] = rng.norm(); dsy[k] = rng.norm(); dsz[k] = rng.norm();
            obar[k] = rng.norm();
        }
        double hdt = 0.002, dhdt = rng.norm() * 0.1;
        double Wout[9] = {}, dWout[9] = {};
        uint32_t hm = HalfStepDiff::predict(W, sx, sy, sz, 0.015, -0.01, 0.005, hdt, cfg, Wout);
        HalfStepDiff::predict_tangent(W, sx, sy, sz, dW, dsx, dsy, dsz, 0.015, -0.01, 0.005, hdt, dhdt, cfg, hm, Wout, dWout);
        double Wb[9] = {}, sxb[9] = {}, syb[9] = {}, szb[9] = {}, hdt_b = 0.0;
        HalfStepDiff::predict_adjoint(W, sx, sy, sz, obar, 0.015, -0.01, 0.005, hdt, cfg, hm, Wb, sxb, syb, szb, &hdt_b);

        double lhs = 0.0, rhs = hdt_b * dhdt;
        for (int k = 0; k < nv; ++k) {
            lhs += obar[k] * dWout[k];
            rhs += Wb[k] * dW[k] + sxb[k] * dsx[k] + syb[k] * dsy[k] + szb[k] * dsz[k];
        }
        max_hs_adj = std::max(max_hs_adj, rel_err(lhs, rhs));

        double Wp_[9], sxp[9], syp[9], szp[9], Wm_[9], sxm[9], sym[9], szm[9], Op[9], Om[9];
        for (int k = 0; k < nv; ++k) {
            Wp_[k] = W[k] + h*dW[k]; sxp[k] = sx[k] + h*dsx[k]; syp[k] = sy[k] + h*dsy[k]; szp[k] = sz[k] + h*dsz[k];
            Wm_[k] = W[k] - h*dW[k]; sxm[k] = sx[k] - h*dsx[k]; sym[k] = sy[k] - h*dsy[k]; szm[k] = sz[k] - h*dsz[k];
        }
        HalfStepDiff::predict_face_t(Wp_, sxp, syp, szp, 0.015, -0.01, 0.005, hdt + h*dhdt, cfg, hm, Op);
        HalfStepDiff::predict_face_t(Wm_, sxm, sym, szm, 0.015, -0.01, 0.005, hdt - h*dhdt, cfg, hm, Om);
        for (int k = 0; k < nv; ++k)
            max_hs_fd = std::max(max_hs_fd, rel_err(dWout[k], (Op[k] - Om[k]) / (2.0 * h)));
    }
    check_bar("Limiter+HalfStepDiff (Hydro+MHD+dhdt) tangent vs FD", max_hs_fd, 1e-8);
    check_bar("Limiter+HalfStepDiff (zero-tape) <y_bar, J dx>", max_hs_adj, 1e-13);

    // 1c. RiemannDiff: exact HLL/HLLC/HLL_MHD/HLLD + smooth C^inf HLLC/HLLD + triple umbilic + B=0 + teeth check!
    double max_rm_fd = 0.0, max_rm_adj = 0.0;
    int max_exact_nodes = 0, max_smooth_nodes = 0;
    for (int trial = 0; trial < 100; ++trial) {
        DiffConfig cfg;
        cfg.mhd = (trial >= 30);
        cfg.use_hllc = (trial % 2 == 0);
        cfg.use_hlld = (trial % 3 != 0);
        cfg.mfm_lagrangian = (trial < 80 && trial % 7 == 0);
        cfg.smooth_riemann_eps = (trial >= 80) ? 0.08 : 0.0; // trials 80..99 test smooth C^inf HLLC & 5-wave HLLD!
        cfg.ch_dedner = 1.7;
        int nv = cfg.mhd ? 9 : 5;

        double WL[9] = {}, WR[9] = {}, dWL[9] = {}, dWR[9] = {};
        WL[0] = rng.unif(0.4, 2.2); WR[0] = rng.unif(0.4, 2.2);
        WL[4] = rng.unif(0.3, 2.5); WR[4] = rng.unif(0.3, 2.5);
        double drift = (trial - 50) * 0.05;
        for (int k = 1; k < 4; ++k) { WL[k] = drift + rng.unif(-0.5, 0.5); WR[k] = drift + rng.unif(-0.5, 0.5); }
        for (int k = 5; k < nv; ++k) { WL[k] = rng.unif(-1.1, 1.1); WR[k] = rng.unif(-1.1, 1.1); }
        double A_vec[3] = {rng.unif(-0.8, 0.8), rng.unif(-0.8, 0.8), rng.unif(-0.8, 0.8)};
        if (A_vec[0]*A_vec[0] + A_vec[1]*A_vec[1] + A_vec[2]*A_vec[2] < 0.05) A_vec[0] = 0.5;
        double w_vec[3] = {rng.unif(-0.3, 0.3), rng.unif(-0.3, 0.3), rng.unif(-0.3, 0.3)};

        bool degen = false;
        if (cfg.mhd && trial == 77) {
            // Exact B = 0 degeneracy
            degen = true;
            for (int k = 5; k < 9; ++k) WL[k] = WR[k] = 0.0;
        } else if (cfg.mhd && trial == 78) {
            // Exact MHD triple umbilic: Bt = 0 AND a^2 = Bn^2 / rho (gamma*P = Bn^2)!
            degen = true;
            A_vec[0] = 1.0; A_vec[1] = 0.0; A_vec[2] = 0.0;
            WL[0] = WR[0] = 1.0; WL[4] = WR[4] = 0.6; // a^2 = 5/3 * 0.6 = 1.0
            WL[5] = WR[5] = 1.0; WL[6] = WR[6] = 0.0; WL[7] = WR[7] = 0.0; WL[8] = WR[8] = 0.0;
        } else if (cfg.mhd && trial == 79) {
            // Exact Bn = 0, Bt != 0 degeneracy
            degen = true;
            A_vec[0] = 1.0; A_vec[1] = 0.0; A_vec[2] = 0.0;
            WL[5] = WR[5] = 0.0; WL[8] = WR[8] = 0.0;
        }

        double dA[3] = {rng.norm(), rng.norm(), rng.norm()};
        double dw[3] = {rng.norm(), rng.norm(), rng.norm()};
        for (int k = 0; k < nv; ++k) { dWL[k] = rng.norm(); dWR[k] = rng.norm(); }

        double F[9] = {}, dF[9] = {}, bnf = 0.0, dbnf = 0.0, unf = 0.0, dunf = 0.0;
        uint32_t rm = RiemannDiff::solve(WL, WR, A_vec, w_vec, cfg, F, bnf, unf);
        RiemannDiff::solve_tangent(WL, WR, A_vec, w_vec, dWL, dWR, dA, dw, rm, cfg, F, dF, bnf, dbnf, unf, dunf);

        double F_bar[9] = {}, bn_bar = rng.norm(), un_bar = rng.norm();
        for (int k = 0; k < nv; ++k) F_bar[k] = rng.norm();
        double WL_b[9] = {}, WR_b[9] = {}, A_b[3] = {}, w_b[3] = {};
        int nodes = RiemannDiff::solve_adjoint(WL, WR, A_vec, w_vec, F_bar, bn_bar, un_bar, rm, cfg, WL_b, WR_b, A_b, w_b);
        if (cfg.smooth_riemann_eps > 0.0) max_smooth_nodes = std::max(max_smooth_nodes, nodes);
        else max_exact_nodes = std::max(max_exact_nodes, nodes);

        double lhs = bn_bar * dbnf + un_bar * dunf;
        for (int k = 0; k < nv; ++k) {
            if (std::isnan(dF[k]) || std::isnan(WL_b[k]) || std::isnan(WR_b[k])) std::exit(3);
            lhs += F_bar[k] * dF[k];
        }
        double rhs = 0.0;
        for (int k = 0; k < nv; ++k) rhs += WL_b[k] * dWL[k] + WR_b[k] * dWR[k];
        for (int d = 0; d < 3; ++d) rhs += A_b[d] * dA[d] + w_b[d] * dw[d];
        max_rm_adj = std::max(max_rm_adj, rel_err(lhs, rhs));

        if (!degen) {
            double WLp[9], WRp[9], Ap[3], wp[3], WLm[9], WRm[9], Am[3], wm_[3], Fp[9], Fm[9], bnp, bnm, unp, unm;
            for (int k = 0; k < nv; ++k) {
                WLp[k] = WL[k] + h*dWL[k]; WRp[k] = WR[k] + h*dWR[k];
                WLm[k] = WL[k] - h*dWL[k]; WRm[k] = WR[k] - h*dWR[k];
            }
            for (int d = 0; d < 3; ++d) {
                Ap[d] = A_vec[d] + h*dA[d]; wp[d] = w_vec[d] + h*dw[d];
                Am[d] = A_vec[d] - h*dA[d]; wm_[d] = w_vec[d] - h*dw[d];
            }
            RiemannDiff::face_flux_t(WLp, WRp, Ap, wp, rm, cfg, Fp, bnp, unp);
            RiemannDiff::face_flux_t(WLm, WRm, Am, wm_, rm, cfg, Fm, bnm, unm);
            for (int k = 0; k < nv; ++k)
                max_rm_fd = std::max(max_rm_fd, rel_err(dF[k], (Fp[k] - Fm[k]) / (2.0 * h)));
            max_rm_fd = std::max(max_rm_fd, rel_err(dbnf, (bnp - bnm) / (2.0 * h)));
        }
    }
    std::printf("  RiemannDiff LocalTape peak nodes: exact=%d, smooth=%d (cap=%d, %zu B stack)\n",
                max_exact_nodes, max_smooth_nodes, RiemannDiff::kMaxRiemannNodes,
                sizeof(LocalTape<RiemannDiff::kMaxRiemannNodes>));
    check_bar("RiemannDiff (Exact+Smooth HLL/HLLC/HLLD+Dedner+ALE) FD", max_rm_fd, 1e-7);
    check_bar("RiemannDiff (all fans+umbilic+B=0+Bn=0) <y_bar, J dx>", max_rm_adj, 1e-13);

    // Deliberate corruption teeth check
    {
        DiffConfig cfg; cfg.mhd = true; cfg.use_hlld = true;
        double WL[9] = {1.2, 0.2, -0.1, 0.3, 1.4, 0.7, 0.4, -0.3, 0.1};
        double WR[9] = {0.8, -0.3, 0.2, -0.1, 0.9, 0.7, -0.5, 0.2, -0.2};
        double A[3] = {0.3, -0.2, 0.1}, w[3] = {0.05, -0.02, 0.01};
        double dWL[9], dWR[9], dA[3] = {0.1, -0.2, 0.3}, dw[3] = {-0.1, 0.2, -0.1};
        double F_bar[9];
        for (int k = 0; k < 9; ++k) { dWL[k] = 0.2 * (k + 1); dWR[k] = -0.15 * (k + 1); F_bar[k] = 0.3 * (9 - k); }
        double F[9], dF[9], bnf, dbnf, unf, dunf, WL_b[9] = {}, WR_b[9] = {}, A_b[3] = {}, w_b[3] = {};
        uint32_t rm = RiemannDiff::solve(WL, WR, A, w, cfg, F, bnf, unf);
        RiemannDiff::solve_tangent(WL, WR, A, w, dWL, dWR, dA, dw, rm, cfg, F, dF, bnf, dbnf, unf, dunf);
        RiemannDiff::solve_adjoint(WL, WR, A, w, F_bar, 0.2, -0.1, rm, cfg, WL_b, WR_b, A_b, w_b);
        WL_b[6] = -WL_b[6];
        double lhs = 0.2 * dbnf - 0.1 * dunf, rhs = 0.0;
        for (int k = 0; k < 9; ++k) { lhs += F_bar[k] * dF[k]; rhs += WL_b[k] * dWL[k] + WR_b[k] * dWR[k]; }
        for (int d = 0; d < 3; ++d) rhs += A_b[d] * dA[d] + w_b[d] * dw[d];
        double corrupted_err = rel_err(lhs, rhs);
        std::printf("  Deliberate corruption teeth check (flipped By_L bar)     : %.3e (> 1e-3 required) -> %s\n",
                    corrupted_err, (corrupted_err > 1e-3) ? "PASS" : "FAIL");
        if (!(corrupted_err > 1e-3)) std::exit(1);
    }

    // 1d. MeshlessGeometryDiff (2D & 3D V_i, B_i, A_ij + Adaptive h_i({x}) IFT, CubicSpline default + WendlandC2, 32 ngb, ZERO-TAPE!)
    double max_mg_fd = 0.0, max_mg_adj = 0.0, max_ift_fd = 0.0, max_ift_adj = 0.0;
    for (int kidx = 0; kidx < 2; ++kidx) {
        MeshlessKernel mk = (kidx == 0) ? MeshlessKernel::CubicSpline : MeshlessKernel::WendlandC2;
        for (int dim = 2; dim <= 3; ++dim) {
            const int M = 64;
            double dx[64][3] = {}, ddx[64][3] = {}, dx_bar[64][3] = {};
            uint8_t in_mask[64] = {};
            for (int m = 0; m < M; ++m) {
                for (int d = 0; d < dim; ++d) {
                    dx[m][d] = rng.unif(-0.35, 0.35);
                    ddx[m][d] = rng.norm();
                }
            }
            const double N_tgt = 32.0; // GIZMO default DesNumNgb = 32
            double hi = MeshlessGeometryDiff::solve_adaptive_h(M, dx, dim, N_tgt, 0.45, 40, mk);
            double dhi = MeshlessGeometryDiff::adaptive_h_tangent(M, dx, ddx, dim, hi, mk);
            for (int m = 0; m < M; ++m) {
                double r2 = dx[m][0]*dx[m][0] + dx[m][1]*dx[m][1] + ((dim == 3) ? dx[m][2]*dx[m][2] : 0.0);
                in_mask[m] = (r2 < hi * hi) ? 1u : 0u;
            }

            double Vi = 0.0, dVi = 0.0, Bi[3][3] = {}, dBi[3][3] = {};
            MeshlessGeometryDiff::cell_volume_and_matrix_tangent(M, dx, ddx, in_mask, hi, dhi, dim, Vi, dVi, Bi, dBi, mk);
            double Vb = rng.norm(), Bb[3][3] = {}, hb = 0.0;
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Bb[a][b] = rng.norm();
            MeshlessGeometryDiff::cell_volume_and_matrix_adjoint(M, dx, in_mask, hi, dim, Vb, Bb, dx_bar, &hb, mk);
            MeshlessGeometryDiff::adaptive_h_adjoint(M, dx, dim, hi, hb, dx_bar, mk);

            double lhs = Vb * dVi;
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) lhs += Bb[a][b] * dBi[a][b];
            double rhs = 0.0;
            for (int m = 0; m < M; ++m) for (int d = 0; d < dim; ++d) rhs += dx_bar[m][d] * ddx[m][d];
            max_ift_adj = std::max(max_ift_adj, rel_err(lhs, rhs));

            double dxp[64][3] = {}, dxm[64][3] = {}, Vp, Vm, Bp[3][3], Bm[3][3];
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < dim; ++d) { dxp[m][d] = dx[m][d] + h*ddx[m][d]; dxm[m][d] = dx[m][d] - h*ddx[m][d]; }
            double hp = MeshlessGeometryDiff::solve_adaptive_h(M, dxp, dim, N_tgt, hi, 40, mk);
            double hm_ = MeshlessGeometryDiff::solve_adaptive_h(M, dxm, dim, N_tgt, hi, 40, mk);
            // Cold-start convergence from tiny h (zero initial neighbors -> df_dh == 0 branch) and large h
            double h_cold_lo = MeshlessGeometryDiff::solve_adaptive_h(M, dx, dim, N_tgt, 0.02 * hi, 40, mk);
            double h_cold_hi = MeshlessGeometryDiff::solve_adaptive_h(M, dx, dim, N_tgt, 3.0 * hi, 40, mk);
            max_ift_fd = std::max(max_ift_fd, rel_err(h_cold_lo, hi));
            max_ift_fd = std::max(max_ift_fd, rel_err(h_cold_hi, hi));
            max_ift_fd = std::max(max_ift_fd, rel_err(dhi, (hp - hm_) / (2.0 * h)));
            MeshlessGeometryDiff::cell_volume_and_matrix(M, dxp, in_mask, hp, dim, Vp, Bp, mk);
            MeshlessGeometryDiff::cell_volume_and_matrix(M, dxm, in_mask, hm_, dim, Vm, Bm, mk);
            max_mg_fd = std::max(max_mg_fd, rel_err(dVi, (Vp - Vm) / (2.0 * h)));
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b)
                    max_mg_fd = std::max(max_mg_fd, rel_err(dBi[a][b], (Bp[a][b] - Bm[a][b]) / (2.0 * h)));
            max_mg_adj = max_ift_adj;
        }
    }
    check_bar("MeshlessGeometryDiff (CubicSpline+Wendland 32ngb IFT) FD", std::max(max_mg_fd, max_ift_fd), 1e-7);
    check_bar("MeshlessGeometryDiff (CubicSpline+Wendland IFT) <y_b,Jdx>", max_mg_adj, 1e-13);

    // 1e. GravityDiff: Periodic 2D/3D FFT Poisson Implicit Adjoint + KDK Kick + Softened N-Body Particle Gravity
    double max_pg_adj = 0.0, max_pk_fd = 0.0, max_pk_adj = 0.0;
    for (int dim = 2; dim <= 3; ++dim) {
        CartesianGridSpec g = (dim == 2) ? CartesianGridSpec{12, 8, 1, 1.2, 0.8, 1.0}
                                         : CartesianGridSpec{8, 6, 8, 1.0, 0.9, 1.1};
        DiffConfig cfg; cfg.dim = dim; cfg.mhd = true;
        GravityConfig gc; gc.enabled = true; gc.G = 0.75;
        int nc = g.ncells(), nv = 9;
        Kokkos::View<double*> rho("r", nc), drho("dr", nc), rbar("rb", nc);
        Kokkos::View<double**> g_acc("ga", nc, 3), dg_acc("dga", nc, 3), gbar("gb", nc, 3);
        auto hr = Kokkos::create_mirror_view(rho), hdr = Kokkos::create_mirror_view(drho);
        auto hgb = Kokkos::create_mirror_view(gbar);
        for (int i = 0; i < nc; ++i) {
            hr(i) = rng.unif(0.5, 2.0); hdr(i) = rng.norm();
            for (int d = 0; d < 3; ++d) hgb(i, d) = rng.norm();
        }
        Kokkos::deep_copy(rho, hr); Kokkos::deep_copy(drho, hdr); Kokkos::deep_copy(gbar, hgb);
        GravityDiff::periodic_gravity_accel(g, dim, gc.G, drho, dg_acc);
        GravityDiff::periodic_gravity_adjoint(g, dim, gc.G, gbar, rbar);
        auto hdg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dg_acc);
        auto hrb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rbar);
        double lhs = 0.0, rhs = 0.0, sum_rb = 0.0;
        for (int i = 0; i < nc; ++i) {
            rhs += hrb(i) * hdr(i); sum_rb += hrb(i);
            for (int d = 0; d < 3; ++d) lhs += hgb(i, d) * hdg(i, d);
        }
        max_pg_adj = std::max(max_pg_adj, rel_err(lhs, rhs));
        max_pg_adj = std::max(max_pg_adj, std::abs(sum_rb) / nc); // zero-mean gauge conservation!

        // KDK Gravity Kick (including tau derivative!)
        Kokkos::View<double**> U("U", nc, nv), dU("dU", nc, nv), Uo("Uo", nc, nv), dUo("dUo", nc, nv), Uob("Uob", nc, nv), Uib("Uib", nc, nv);
        fill_generic_mhd_ic(g, cfg, U);
        auto hdU = Kokkos::create_mirror_view(dU), hUob = Kokkos::create_mirror_view(Uob);
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hdU(i, v) = rng.norm(); hUob(i, v) = rng.norm(); }
        Kokkos::deep_copy(dU, hdU); Kokkos::deep_copy(Uob, hUob);
        double tau = 0.05, dtau = rng.norm() * 0.2, tau_bar = 0.0;
        GravityDiff::kick_forward(g, cfg, gc, U, tau, Uo);
        GravityDiff::kick_tangent(g, cfg, gc, U, dU, tau, dtau, dUo);
        GravityDiff::kick_adjoint(g, cfg, gc, U, tau, Uob, Uib, &tau_bar);
        auto hdUo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dUo);
        auto hUib = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Uib);
        double lk = 0.0, rk = tau_bar * dtau;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { lk += hUob(i, v)*hdUo(i, v); rk += hUib(i, v)*hdU(i, v); }
        max_pk_adj = std::max(max_pk_adj, rel_err(lk, rk));

        Kokkos::View<double**> Up("Up", nc, nv), Um("Um", nc, nv), Uop("Uop", nc, nv), Uom("Uom", nc, nv);
        auto hU = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U);
        auto hUp = Kokkos::create_mirror_view(Up), hUm = Kokkos::create_mirror_view(Um);
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hUp(i,v)=hU(i,v)+h*hdU(i,v); hUm(i,v)=hU(i,v)-h*hdU(i,v); }
        Kokkos::deep_copy(Up, hUp); Kokkos::deep_copy(Um, hUm);
        GravityDiff::kick_forward(g, cfg, gc, Up, tau + h*dtau, Uop);
        GravityDiff::kick_forward(g, cfg, gc, Um, tau - h*dtau, Uom);
        auto hUop = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Uop);
        auto hUom = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Uom);
        double fd_k = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) fd_k += hUob(i, v)*(hUop(i, v) - hUom(i, v))/(2.0 * h);
        max_pk_fd = std::max(max_pk_fd, rel_err(rk, fd_k));
    }
    check_bar("GravityDiff Periodic 2D/3D FFT Implicit Adj <g_b, J dr>", max_pg_adj, 1e-13);
    check_bar("GravityDiff KDK Kick (2D+3D+dtau) vs FD", max_pk_fd, 1e-7);
    check_bar("GravityDiff KDK Kick (2D+3D+dtau) <y_bar, J dx>", max_pk_adj, 1e-13);

    // Softened N-Body Particle Gravity (g = -grad Phi, FD, transpose)
    {
        const int Np = 12;
        std::vector<double> m(Np), dm(Np), x(3*Np), dx(3*Np), g(3*Np), dg(3*Np), phi(Np), dphi(Np);
        std::vector<double> g_bar(3*Np), phi_bar(Np), m_bar(Np, 0.0), x_bar(3*Np, 0.0);
        for (int i = 0; i < Np; ++i) {
            m[i] = rng.unif(0.2, 2.0); dm[i] = rng.norm(); phi_bar[i] = rng.norm();
            for (int d = 0; d < 3; ++d) {
                x[3*i+d] = rng.unif(-1.0, 1.0); dx[3*i+d] = rng.norm(); g_bar[3*i+d] = rng.norm();
            }
        }
        double G = 1.3, eps = 0.08;
        GravityDiff::particle_tangent(Np, m.data(), x.data(), dm.data(), dx.data(), G, eps, g.data(), dg.data(), phi.data(), dphi.data());
        GravityDiff::particle_adjoint(Np, m.data(), x.data(), G, eps, g_bar.data(), phi_bar.data(), m_bar.data(), x_bar.data());
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < Np; ++i) { lhs += phi_bar[i]*dphi[i]; rhs += m_bar[i]*dm[i]; }
        for (int k = 0; k < 3*Np; ++k) { lhs += g_bar[k]*dg[k]; rhs += x_bar[k]*dx[k]; }
        check_bar("GravityDiff Softened N-Body <bar, J(dm,dx)>", rel_err(lhs, rhs), 1e-13);

        // Conservative check g_i == -grad_{x_i} Phi_i AND FD check
        std::vector<double> mp(Np), mm(Np), xp(3*Np), xm(3*Np), gp(3*Np), gm(3*Np), pp(Np), pm(Np);
        for (int i = 0; i < Np; ++i) { mp[i] = m[i] + h*dm[i]; mm[i] = m[i] - h*dm[i]; }
        for (int k = 0; k < 3*Np; ++k) { xp[k] = x[k] + h*dx[k]; xm[k] = x[k] - h*dx[k]; }
        GravityDiff::particle_forward(Np, mp.data(), xp.data(), G, eps, gp.data(), pp.data());
        GravityDiff::particle_forward(Np, mm.data(), xm.data(), G, eps, gm.data(), pm.data());
        double fd_n = 0.0;
        for (int i = 0; i < Np; ++i) fd_n += phi_bar[i]*(pp[i] - pm[i])/(2.0*h);
        for (int k = 0; k < 3*Np; ++k) fd_n += g_bar[k]*(gp[k] - gm[k])/(2.0*h);
        check_bar("GravityDiff Softened N-Body (g + Phi) vs central FD", rel_err(rhs, fd_n), 1e-7);

        double max_cons_g = 0.0;
        for (int d = 0; d < 3; ++d) {
            auto x1 = x, x2 = x;
            x1[d] += h; x2[d] -= h;
            GravityDiff::particle_forward(Np, m.data(), x1.data(), G, eps, gp.data(), pp.data());
            GravityDiff::particle_forward(Np, m.data(), x2.data(), G, eps, gm.data(), pm.data());
            max_cons_g = std::max(max_cons_g, rel_err(g[d], -(pp[0] - pm[0]) / (2.0 * h)));
        }
        check_bar("GravityDiff Softened N-Body conservative g == -grad Phi", max_cons_g, 1e-8);
    }

    // 1f. FeedbackDiff (Shepard mechanical + thermal + SK, zero net momentum, full (U, x_i, x_s, theta, tau) AD!)
    {
        const int N = 20, nv = 9, dim = 3;
        const double Lbox[3] = {1.0, 1.0, 1.0};
        FeedbackConfig fcfg;
        fcfg.enabled = true; fcfg.h_fb = 0.55; fcfg.r_soft = 0.03; fcfg.G_sk = 1.2; fcfg.e_sk = 0.8;
        fcfg.sources = {{{0.35, 0.45, 0.5}, 1.4}, {{0.68, 0.52, 0.42}, 0.9}};
        FeedbackParams th{0.25, 0.4, 0.65, 0.15}, dth{rng.norm(), rng.norm(), rng.norm(), rng.norm()};
        std::vector<double> xc(3*N), dxc(3*N), vol(N), U(nv*N), dU(nv*N), Uo(nv*N), dUo(nv*N), Uob(nv*N);
        std::vector<double> dx_src(6);
        for (int k = 0; k < 6; ++k) dx_src[k] = rng.norm() * 0.2;
        for (int i = 0; i < N; ++i) {
            vol[i] = 1.0 / N;
            for (int d = 0; d < 3; ++d) { xc[3*i+d] = rng.unif(0.05, 0.95); dxc[3*i+d] = rng.norm() * 0.2; }
            double W[9] = {rng.unif(0.6, 1.8), rng.unif(-0.3, 0.3), rng.unif(-0.3, 0.3), rng.unif(-0.3, 0.3),
                           rng.unif(0.5, 1.5), rng.unif(-0.4, 0.4), rng.unif(-0.4, 0.4), rng.unif(-0.4, 0.4), 0.0};
            DiffConfig dc; dc.mhd = true;
            PrimConsDiff::prim_to_cons(W, &U[nv*i], dc);
            for (int v = 0; v < nv; ++v) { dU[nv*i+v] = rng.norm(); Uob[nv*i+v] = rng.norm(); }
        }
        double tau = 0.03, dtau = rng.norm() * 0.1;
        FeedbackDiff::step_tangent(N, nv, dim, Lbox, xc.data(), dxc.data(), vol.data(), fcfg, dx_src.data(),
                                   th, dth, U.data(), dU.data(), tau, dtau, Uo.data(), dUo.data());
        // Verify exact zero net momentum injection: sum_i V_i (p_out - p_in) == 0!
        double dp_net[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < N; ++i)
            for (int d = 0; d < 3; ++d) dp_net[d] += vol[i] * (Uo[nv*i + 1 + d] - U[nv*i + 1 + d]);
        double max_net_p = std::max({std::abs(dp_net[0]), std::abs(dp_net[1]), std::abs(dp_net[2])});
        check_bar("FeedbackDiff exact zero net momentum |sum V dp|", max_net_p, 1e-14);

        std::vector<double> Uib(nv*N, 0.0), xcb(3*N, 0.0), xsb(6, 0.0);
        FeedbackParams thb{}; double tb = 0.0;
        FeedbackDiff::step_adjoint(N, nv, dim, Lbox, xc.data(), vol.data(), fcfg, th, U.data(), tau, Uob.data(),
                                   Uib.data(), xcb.data(), xsb.data(), &thb, &tb);
        double lhs = 0.0, rhs = thb.eta_M*dth.eta_M + thb.eta_p*dth.eta_p + thb.eta_E*dth.eta_E + thb.eps_ff*dth.eps_ff + tb*dtau;
        for (int k = 0; k < nv*N; ++k) { lhs += Uob[k]*dUo[k]; rhs += Uib[k]*dU[k]; }
        for (int k = 0; k < 3*N; ++k) rhs += xcb[k]*dxc[k];
        for (int k = 0; k < 6; ++k)   rhs += xsb[k]*dx_src[k];
        check_bar("FeedbackDiff (U,x_i,x_s,theta,tau) <y_bar, J dx>", rel_err(lhs, rhs), 1e-13);

        // Central FD check on all inputs jointly
        auto xcp = xc, xcm = xc, Up = U, Um = U, Uop = U, Uom = U;
        for (int k = 0; k < 3*N; ++k) { xcp[k] += h*dxc[k]; xcm[k] -= h*dxc[k]; }
        for (int k = 0; k < nv*N; ++k) { Up[k] += h*dU[k]; Um[k] -= h*dU[k]; }
        auto fp = fcfg, fm = fcfg;
        for (int s = 0; s < 2; ++s) for (int d = 0; d < 3; ++d) {
            fp.sources[s].x[d] += h*dx_src[3*s+d]; fm.sources[s].x[d] -= h*dx_src[3*s+d];
        }
        FeedbackParams thp{th.eta_M+h*dth.eta_M, th.eta_p+h*dth.eta_p, th.eta_E+h*dth.eta_E, th.eps_ff+h*dth.eps_ff};
        FeedbackParams thm{th.eta_M-h*dth.eta_M, th.eta_p-h*dth.eta_p, th.eta_E-h*dth.eta_E, th.eps_ff-h*dth.eps_ff};
        FeedbackDiff::step_forward(N, nv, dim, Lbox, xcp.data(), vol.data(), fp, thp, Up.data(), tau + h*dtau, Uop.data());
        FeedbackDiff::step_forward(N, nv, dim, Lbox, xcm.data(), vol.data(), fm, thm, Um.data(), tau - h*dtau, Uom.data());
        double fd_fb = 0.0;
        for (int k = 0; k < nv*N; ++k) fd_fb += Uob[k]*(Uop[k] - Uom[k])/(2.0*h);
        check_bar("FeedbackDiff (U,x_i,x_s,theta,tau) vs central FD", rel_err(rhs, fd_fb), 1e-7);
    }
}

// ============================================================================
// [2] Multi-step 2D/3D Hydro & Ideal MHD + Moving Meshless MFM/MFV + Revolve
// ============================================================================
void test_multistep_rollouts_and_revolve() {
    std::printf("\n[2] Multi-step 2D/3D Ideal MHD Rollouts (Cartesian + Moving Meshless MFM/MFV+IFT + Revolve):\n");
    Rng rng(987654321ULL);

    for (int dim = 2; dim <= 3; ++dim) {
        CartesianGridSpec g = (dim == 2) ? CartesianGridSpec{12, 8, 1, 1.2, 0.8, 1.0}
                                         : CartesianGridSpec{6, 6, 6, 1.0, 1.0, 1.0};
        DiffConfig cfg;
        cfg.dim = dim; cfg.mhd = true; cfg.use_hlld = true;
        cfg.powell_source = true; cfg.dedner_damping = true; cfg.ch_dedner = 1.5;
        cfg.limiter_mode = 1; // True C^1 squared van Albada

        CartesianDiffSolver solver(g, cfg);
        int nc = g.ncells(), nv = solver.nvar(), K = (dim == 2) ? 8 : 5;
        double dt = 0.008, h_roll = 1e-7;

        Kokkos::View<double**> U0("U0", nc, nv), dU0("dU0", nc, nv), UK_bar("UK_bar", nc, nv);
        fill_generic_mhd_ic(g, cfg, U0);
        auto h_U0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0);
        auto h_dU0 = Kokkos::create_mirror_view(dU0), h_UKb = Kokkos::create_mirror_view(UK_bar);
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) { h_dU0(i, v) = rng.norm(); h_UKb(i, v) = rng.norm(); }
        Kokkos::deep_copy(dU0, h_dU0); Kokkos::deep_copy(UK_bar, h_UKb);

        std::vector<CartesianStepTape> tapes;
        Kokkos::View<double**> UK("UK", nc, nv), U0_bar("U0_bar", nc, nv);
        int peak_nodes = 0;
        solver.rollout_forward_with_tape(U0, K, dt, UK, tapes);
        solver.rollout_adjoint_from_tape(tapes, UK_bar, U0_bar, nullptr, &peak_nodes);

        Kokkos::View<double**> dU_cur("dU_cur", nc, nv), dU_nxt("dU_nxt", nc, nv);
        Kokkos::deep_copy(dU_cur, dU0);
        for (int s = 0; s < K; ++s) { solver.step_tangent(tapes[s], dU_cur, dU_nxt); Kokkos::deep_copy(dU_cur, dU_nxt); }

        auto h_dUK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dU_cur);
        auto h_U0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0_bar);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) { lhs += h_UKb(i, v)*h_dUK(i, v); rhs += h_U0b(i, v)*h_dU0(i, v); }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%dD Ideal MHD %d-step rollout <UK_bar, J dU0>", dim, K);
        check_bar(buf, rel_err(lhs, rhs), 1e-13);

        Kokkos::View<double**> Up("Up", nc, nv), Um("Um", nc, nv), tmp("tmp", nc, nv);
        auto h_Up = Kokkos::create_mirror_view(Up), h_Um = Kokkos::create_mirror_view(Um);
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) { h_Up(i,v)=h_U0(i,v)+h_roll*h_dU0(i,v); h_Um(i,v)=h_U0(i,v)-h_roll*h_dU0(i,v); }
        Kokkos::deep_copy(Up, h_Up); Kokkos::deep_copy(Um, h_Um);
        for (int s = 0; s < K; ++s) {
            solver.step_forward(Up, dt, tmp); Kokkos::deep_copy(Up, tmp);
            solver.step_forward(Um, dt, tmp); Kokkos::deep_copy(Um, tmp);
        }
        auto h_UKp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Up);
        auto h_UKm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Um);
        double fd_proj = 0.0;
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) fd_proj += h_UKb(i, v)*(h_UKp(i, v) - h_UKm(i, v))/(2.0 * h_roll);
        std::snprintf(buf, sizeof(buf), "%dD Ideal MHD %d-step adjoint vs central FD", dim, K);
        check_bar(buf, rel_err(rhs, fd_proj), 1e-6);

        if (dim == 2) {
            Kokkos::View<double**> mass_bar("mass_bar", nc, nv), mass_g0("mass_g0", nc, nv);
            auto h_mb = Kokkos::create_mirror_view(mass_bar);
            for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) h_mb(i, v) = (v == 0) ? 1.0 : 0.0;
            Kokkos::deep_copy(mass_bar, h_mb);
            solver.rollout_adjoint_from_tape(tapes, mass_bar, mass_g0);
            auto h_mg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mass_g0);
            double max_mass_err = 0.0;
            for (int i = 0; i < nc; ++i) {
                max_mass_err = std::max(max_mass_err, std::abs(h_mg(i, 0) - 1.0));
                for (int v = 1; v < nv; ++v) max_mass_err = std::max(max_mass_err, std::abs(h_mg(i, v)));
            }
            check_bar("Mass-conservation grad d(sum rho^K)/dU^0 == e_rho", max_mass_err, 1e-13);

            const int K_rev = 40, S_rev = 5;
            std::vector<CartesianStepTape> full_tapes;
            Kokkos::View<double**> UK_full("UK_full", nc, nv), U0b_full("U0b_full", nc, nv);
            Kokkos::View<double**> UK_rev("UK_rev", nc, nv), U0b_rev("U0b_rev", nc, nv);
            solver.rollout_forward_with_tape(U0, K_rev, 0.004, UK_full, full_tapes);
            solver.rollout_adjoint_from_tape(full_tapes, UK_bar, U0b_full);
            int fwd_evals = 0;
            solver.rollout_adjoint_revolve(U0, K_rev, 0.004, S_rev, UK_rev, UK_bar, U0b_rev, &fwd_evals);
            auto h_full = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b_full);
            auto h_rev  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b_rev);
            double max_rev = 0.0;
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) max_rev = std::max(max_rev, rel_err(h_full(i, v), h_rev(i, v)));
            std::printf("  Revolve (K=%d, S=%d) used %d fwd evals (peak Riemann tape = %d nodes)\n",
                        K_rev, S_rev, fwd_evals, peak_nodes);
            check_bar("Revolve (K=40, S=5) vs Full-Tape MHD Adjoint", max_rev, 1e-14);
        }
    }

    // 2b. Meshless MFM & MFV 2D Ideal MHD (default CubicSpline + 32 ngb, fixed-h AND adaptive-h IFT, sparse hash O(N) path!)
    for (int mode = 0; mode < 3; ++mode) {
        bool mfm_flag = (mode >= 1);
        bool adap_h   = (mode == 2);
        DiffConfig cfg;
        cfg.dim = 2; cfg.mhd = true; cfg.use_hlld = true; cfg.mfm_lagrangian = mfm_flag;
        cfg.powell_source = true; cfg.dedner_damping = true; cfg.ch_dedner = 1.4;
        // Default cfg.meshless_kernel == MeshlessKernel::CubicSpline, default N_ngb_target == 32.0!

        const int nx_p = 9, ny_p = 9, N = nx_p * ny_p, nv = 9, K = 4; // N=81 exercises sparse spatial-hash + 32 ngb!
        const double h_init = std::sqrt(32.0 / (kPi * N)); // exact cubic-spline radius for 32 neighbors
        MeshlessDiffSolver msolver(N, 1.0, 1.0, 1.0, h_init, true, cfg, adap_h, 32.0);
        std::vector<double> x0(3*N, 0.0), Q0(nv*N, 0.0), dx0(3*N, 0.0), dQ0(nv*N, 0.0), xKb(3*N, 0.0), QKb(nv*N, 0.0);
        for (int j = 0; j < ny_p; ++j) {
            for (int i = 0; i < nx_p; ++i) {
                int p = j * nx_p + i;
                x0[3*p+0] = (i + 0.5)/nx_p + 0.025*rng.unif(-1.0, 1.0);
                x0[3*p+1] = (j + 0.5)/ny_p + 0.025*rng.unif(-1.0, 1.0);
                double Vapprox = 1.0 / N;
                double xx = x0[3*p+0], yy = x0[3*p+1];
                double W[9] = {1.0 + 0.2*std::sin(2*kPi*xx + 0.13) + 0.1*std::cos(2*kPi*yy + 0.37),
                               0.21 + 0.10*std::cos(2*kPi*yy + 0.29) + 0.05*std::sin(2*kPi*xx + 0.71),
                               0.16 - 0.08*std::sin(2*kPi*xx + 0.47) + 0.06*std::cos(2*kPi*yy + 0.19),
                               0.05 + 0.07*std::sin(2*kPi*(xx + yy) + 0.53),
                               1.2 + 0.2*std::cos(2*kPi*xx + 0.61) + 0.12*std::sin(2*kPi*yy + 0.23),
                               0.35 + 0.08*std::cos(2*kPi*yy + 0.83) + 0.04*std::sin(2*kPi*xx + 0.11),
                               0.20 + 0.07*std::sin(2*kPi*xx + 0.41) - 0.05*std::cos(2*kPi*yy + 0.97),
                               0.10 + 0.06*std::cos(2*kPi*(xx - yy) + 0.17),
                               0.02 + 0.04*std::sin(2*kPi*xx + 0.67) + 0.03*std::cos(2*kPi*yy + 0.31)};
                double U[9]; PrimConsDiff::prim_to_cons(W, U, cfg);
                for (int v = 0; v < nv; ++v) { Q0[nv*p+v] = Vapprox*U[v]; dQ0[nv*p+v] = rng.norm(); QKb[nv*p+v] = rng.norm(); }
                dx0[3*p+0] = 0.1*rng.norm(); dx0[3*p+1] = 0.1*rng.norm();
                xKb[3*p+0] = rng.norm(); xKb[3*p+1] = rng.norm();
            }
        }
        std::vector<MeshlessStepTape> mtapes(K);
        auto xc = x0, Qc = Q0; std::vector<double> xn(3*N), Qn(nv*N);
        double dt = 0.005;
        for (int s = 0; s < K; ++s) { msolver.step_forward(xc.data(), Qc.data(), dt, xn.data(), Qn.data(), &mtapes[s]); xc = xn; Qc = Qn; }
        auto dxc = dx0, dQc = dQ0; std::vector<double> dxn(3*N), dQn(nv*N);
        for (int s = 0; s < K; ++s) { msolver.step_tangent(mtapes[s], dxc.data(), dQc.data(), dxn.data(), dQn.data()); dxc = dxn; dQc = dQn; }
        auto xbc = xKb, Qbc = QKb; std::vector<double> xbp(3*N), Qbp(nv*N);
        for (int s = K - 1; s >= 0; --s) { msolver.step_adjoint(mtapes[s], xbc.data(), Qbc.data(), xbp.data(), Qbp.data()); xbc = xbp; Qbc = Qbp; }

        double lhs = 0.0, rhs = 0.0;
        for (int k = 0; k < 3*N; ++k) { lhs += xKb[k]*dxc[k]; rhs += xbc[k]*dx0[k]; }
        for (int k = 0; k < nv*N; ++k) { lhs += QKb[k]*dQc[k]; rhs += Qbc[k]*dQ0[k]; }
        const char* tag = (mode == 0) ? "2nd-Order MFV" : ((mode == 1) ? "2nd-Order MFM" : "2nd-Order MFM+AdaptiveH-IFT");
        char label[128];
        std::snprintf(label, sizeof(label), "Meshless %s MHD 4-step <bar, J dx>", tag);
        check_bar(label, rel_err(lhs, rhs), 1e-13);

        const double h_m = 1e-8;
        std::vector<double> xp(3*N), xm(3*N), Qp(nv*N), Qm(nv*N);
        for (int k = 0; k < 3*N; ++k) { xp[k] = x0[k] + h_m*dx0[k]; xm[k] = x0[k] - h_m*dx0[k]; }
        for (int k = 0; k < nv*N; ++k) { Qp[k] = Q0[k] + h_m*dQ0[k]; Qm[k] = Q0[k] - h_m*dQ0[k]; }
        for (int s = 0; s < K; ++s) {
            msolver.step_forward(xp.data(), Qp.data(), dt, xn.data(), Qn.data()); xp = xn; Qp = Qn;
            msolver.step_forward(xm.data(), Qm.data(), dt, xn.data(), Qn.data()); xm = xn; Qm = Qn;
        }
        double fd_p = 0.0;
        for (int k = 0; k < 3*N; ++k) fd_p += xKb[k]*(xp[k] - xm[k])/(2.0*h_m);
        for (int k = 0; k < nv*N; ++k) fd_p += QKb[k]*(Qp[k] - Qm[k])/(2.0*h_m);
        std::snprintf(label, sizeof(label), "Meshless %s MHD 4-step vs central FD", tag);
        check_bar(label, rel_err(rhs, fd_p), 1e-6);

        // Verify exact mass conservation gradient & non-zero cross-step x_bar <-> Q_bar coupling
        if (mode == 1) {
            std::vector<double> zm_x(3*N, 0.0), zm_Q(nv*N, 0.0);
            for (int i = 0; i < N; ++i) zm_Q[nv*i + 0] = 1.0;
            xbc = zm_x; Qbc = zm_Q;
            for (int s = K - 1; s >= 0; --s) { msolver.step_adjoint(mtapes[s], xbc.data(), Qbc.data(), xbp.data(), Qbp.data()); xbc = xbp; Qbc = Qbp; }
            double m_err = 0.0;
            for (int i = 0; i < N; ++i) {
                m_err = std::max(m_err, std::abs(Qbc[nv*i+0] - 1.0));
                for (int v = 1; v < nv; ++v) m_err = std::max(m_err, std::abs(Qbc[nv*i+v]));
                for (int d = 0; d < 3; ++d) m_err = std::max(m_err, std::abs(xbc[3*i+d]));
            }
            check_bar("Meshless 2nd-Order MFM MHD mass-conservation grad", m_err, 1e-13);
        }
    }
}

// ============================================================================
// [3] Coupled Self-Gravitating MHD + Stellar Feedback Strang-Split + Revolve
// ============================================================================
void test_coupled_gravity_feedback_mhd() {
    std::printf("\n[3] Coupled Self-Gravitating MHD + Stellar Feedback Strang-Split Palindrome + Revolve:\n");
    Rng rng(11223344ULL);

    CartesianGridSpec g{12, 8, 1, 1.2, 0.8, 1.0};
    DiffConfig cfg;
    cfg.dim = 2; cfg.mhd = true; cfg.use_hlld = true; cfg.limiter_mode = 1; cfg.ch_dedner = 1.5;
    GravityConfig gc; gc.enabled = true; gc.G = 0.6;
    FeedbackConfig fc; fc.enabled = true; fc.h_fb = 0.35; fc.r_soft = 0.03; fc.G_sk = 0.8; fc.e_sk = 0.5;
    fc.sources = {{{0.55, 0.42, 0.0}, 1.2}, {{0.25, 0.65, 0.0}, 0.7}};
    FeedbackParams fp{0.15, 0.25, 0.45, 0.08};
    FeedbackParams dfp{rng.norm()*0.3, rng.norm()*0.3, rng.norm()*0.3, rng.norm()*0.3};

    CartesianDiffSolver solver(g, cfg, gc, fc, fp);
    const int nc = g.ncells(), nv = 9, K = 8;
    const double dt = 0.008, h_c = 1e-7;

    Kokkos::View<double**> U0("U0", nc, nv), dU0("dU0", nc, nv), UKb("UKb", nc, nv);
    fill_generic_mhd_ic(g, cfg, U0);
    auto hU0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0);
    auto hdU0 = Kokkos::create_mirror_view(dU0), hUKb = Kokkos::create_mirror_view(UKb);
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hdU0(i, v) = rng.norm(); hUKb(i, v) = rng.norm(); }
    Kokkos::deep_copy(dU0, hdU0); Kokkos::deep_copy(UKb, hUKb);

    std::vector<CartesianStepTape> tapes;
    Kokkos::View<double**> UK("UK", nc, nv), U0b("U0b", nc, nv);
    FeedbackParams fbb{};
    solver.rollout_forward_with_tape(U0, K, dt, UK, tapes);
    solver.rollout_adjoint_from_tape(tapes, UKb, U0b, &fbb);

    Kokkos::View<double**> dUc("dUc", nc, nv), dUn("dUn", nc, nv);
    Kokkos::deep_copy(dUc, dU0);
    for (int s = 0; s < K; ++s) { solver.step_tangent(tapes[s], dUc, dUn, dfp); Kokkos::deep_copy(dUc, dUn); }

    auto hdUK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dUc);
    auto hU0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b);
    double lhs = 0.0, rhs = fbb.eta_M*dfp.eta_M + fbb.eta_p*dfp.eta_p + fbb.eta_E*dfp.eta_E + fbb.eps_ff*dfp.eps_ff;
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { lhs += hUKb(i, v)*hdUK(i, v); rhs += hU0b(i, v)*hdU0(i, v); }
    check_bar("Coupled Grav+FB+MHD 8-step <bar, J(dU0,dtheta)>", rel_err(lhs, rhs), 1e-13);

    // Joint central FD on (U0, eta_M, eta_p, eta_E, eps_ff)
    FeedbackParams fpp{fp.eta_M+h_c*dfp.eta_M, fp.eta_p+h_c*dfp.eta_p, fp.eta_E+h_c*dfp.eta_E, fp.eps_ff+h_c*dfp.eps_ff};
    FeedbackParams fpm{fp.eta_M-h_c*dfp.eta_M, fp.eta_p-h_c*dfp.eta_p, fp.eta_E-h_c*dfp.eta_E, fp.eps_ff-h_c*dfp.eps_ff};
    CartesianDiffSolver sp(g, cfg, gc, fc, fpp), sm(g, cfg, gc, fc, fpm);
    Kokkos::View<double**> Up("Up", nc, nv), Um("Um", nc, nv), tmp("tmp", nc, nv);
    auto hUp = Kokkos::create_mirror_view(Up), hUm = Kokkos::create_mirror_view(Um);
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hUp(i,v)=hU0(i,v)+h_c*hdU0(i,v); hUm(i,v)=hU0(i,v)-h_c*hdU0(i,v); }
    Kokkos::deep_copy(Up, hUp); Kokkos::deep_copy(Um, hUm);
    for (int s = 0; s < K; ++s) {
        sp.step_forward(Up, dt, tmp); Kokkos::deep_copy(Up, tmp);
        sm.step_forward(Um, dt, tmp); Kokkos::deep_copy(Um, tmp);
    }
    auto hUKp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Up);
    auto hUKm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Um);
    double fd = 0.0;
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) fd += hUKb(i, v)*(hUKp(i, v) - hUKm(i, v))/(2.0*h_c);
    check_bar("Coupled Grav+FB+MHD 8-step adjoint vs central FD", rel_err(rhs, fd), 1e-6);

    // Revolve vs full-tape on coupled Grav+FB+MHD (K=16, S=4)
    const int Kr = 16, Sr = 4;
    std::vector<CartesianStepTape> ft;
    Kokkos::View<double**> UKf("UKf", nc, nv), U0bf("U0bf", nc, nv), UKr("UKr", nc, nv), U0br("U0br", nc, nv);
    FeedbackParams fb_f{}, fb_r{};
    solver.rollout_forward_with_tape(U0, Kr, 0.005, UKf, ft);
    solver.rollout_adjoint_from_tape(ft, UKb, U0bf, &fb_f);
    solver.rollout_adjoint_revolve(U0, Kr, 0.005, Sr, UKr, UKb, U0br, nullptr, &fb_r);
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0bf);
    auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0br);
    double rdiff = std::max({rel_err(fb_f.eta_M, fb_r.eta_M), rel_err(fb_f.eta_p, fb_r.eta_p),
                             rel_err(fb_f.eta_E, fb_r.eta_E), rel_err(fb_f.eps_ff, fb_r.eps_ff)});
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) rdiff = std::max(rdiff, rel_err(hf(i,v), hr(i,v)));
    check_bar("Coupled Grav+FB+MHD Revolve (K=16,S=4) vs Full-Tape", rdiff, 1e-14);

    // 3d. Coupled 2nd-order Meshless MFM + Plummer N-Body Self-Gravity + Shepard Feedback + Revolve!
    {
        DiffConfig mcfg;
        mcfg.dim = 2; mcfg.mhd = true; mcfg.use_hlld = true; mcfg.mfm_lagrangian = true;
        mcfg.limiter_mode = 1; mcfg.ch_dedner = 1.4;
        GravityConfig mgc; mgc.enabled = true; mgc.G = 0.25; mgc.softening = 0.12;
        FeedbackConfig mfc; mfc.enabled = true; mfc.h_fb = 0.32; mfc.r_soft = 0.04; mfc.G_sk = 0.25; mfc.e_sk = 0.2;
        mfc.sources = {{{0.48, 0.52, 0.0}, 1.0}};
        FeedbackParams mfp{0.20, 0.35, 0.60, 0.08};
        FeedbackParams dmf{0.15, -0.22, 0.31, -0.05};

        const int nx_p = 9, ny_p = 9, Np = nx_p * ny_p, Km = 3;
        const double h_m = std::sqrt(32.0 / (kPi * Np));
        const double dt_m = 0.004;
        MeshlessDiffSolver msolver(Np, 1.0, 1.0, 1.0, h_m, true, mcfg, true, 32.0, mgc, mfc, mfp);

        std::vector<double> x0(3 * Np, 0.0), Q0(nv * Np, 0.0);
        std::vector<double> dx0(3 * Np, 0.0), dQ0(nv * Np, 0.0);
        std::vector<double> xKb(3 * Np, 0.0), QKb(nv * Np, 0.0);
        for (int j = 0; j < ny_p; ++j) {
            for (int i = 0; i < nx_p; ++i) {
                int p = j * nx_p + i;
                double px = (i + 0.5) / nx_p + 0.015 * rng.unif(-1.0, 1.0);
                double py = (j + 0.5) / ny_p + 0.015 * rng.unif(-1.0, 1.0);
                x0[3 * p + 0] = px; x0[3 * p + 1] = py;
                double W[9] = {
                    1.0 + 0.25 * std::sin(2 * kPi * px) + 0.15 * std::cos(2 * kPi * py),
                    0.22 * std::cos(2 * kPi * py) - 0.10 * std::sin(2 * kPi * px),
                    -0.18 * std::sin(2 * kPi * px) + 0.12 * std::cos(2 * kPi * py),
                    0.07 * std::sin(2 * kPi * (px + py)),
                    1.10 + 0.20 * std::cos(2 * kPi * px) + 0.12 * std::sin(2 * kPi * py),
                    0.35 + 0.10 * std::sin(2 * kPi * py),
                    0.20 + 0.08 * std::cos(2 * kPi * px),
                    0.05 + 0.04 * std::sin(2 * kPi * (px - py)),
                    0.02 * std::cos(2 * kPi * (px + py))
                };
                double U[9]; PrimConsDiff::prim_to_cons(W, U, mcfg);
                for (int v = 0; v < nv; ++v) {
                    Q0[nv * p + v] = (1.0 / Np) * U[v];
                    dQ0[nv * p + v] = 0.01 * rng.norm();
                    QKb[nv * p + v] = rng.norm();
                }
                for (int d = 0; d < 2; ++d) {
                    dx0[3 * p + d] = 0.002 * rng.norm();
                    xKb[3 * p + d] = rng.norm();
                }
            }
        }

        std::vector<MeshlessStepTape> mtapes;
        std::vector<double> xK(3 * Np), QK(nv * Np), x0b(3 * Np, 0.0), Q0b(nv * Np, 0.0);
        FeedbackParams mfb_bar{};
        msolver.rollout_forward_with_tape(x0.data(), Q0.data(), Km, dt_m, xK.data(), QK.data(), mtapes);
        msolver.rollout_adjoint_from_tape(mtapes, xKb.data(), QKb.data(), x0b.data(), Q0b.data(), &mfb_bar);

        std::vector<double> dxc = dx0, dQc = dQ0, dxn(3 * Np), dQn(nv * Np);
        for (int s = 0; s < Km; ++s) {
            msolver.step_tangent(mtapes[s], dxc.data(), dQc.data(), dxn.data(), dQn.data(), dmf);
            dxc.swap(dxn); dQc.swap(dQn);
        }
        double mlhs = 0.0, mrhs = mfb_bar.eta_M * dmf.eta_M + mfb_bar.eta_p * dmf.eta_p
                                + mfb_bar.eta_E * dmf.eta_E + mfb_bar.eps_ff * dmf.eps_ff;
        for (int k = 0; k < 3 * Np; ++k) { mlhs += xKb[k] * dxc[k]; mrhs += x0b[k] * dx0[k]; }
        for (int k = 0; k < nv * Np; ++k) { mlhs += QKb[k] * dQc[k]; mrhs += Q0b[k] * dQ0[k]; }
        check_bar("Coupled Grav+FB+2nd-Order MFM 3-step <bar, J(dx0,dQ0,dth)>", rel_err(mlhs, mrhs), 1e-13);

        // Central FD on joint (x0, Q0, theta_fb)
        const double h_fd = 1e-8;
        FeedbackParams mfpp{mfp.eta_M + h_fd * dmf.eta_M, mfp.eta_p + h_fd * dmf.eta_p,
                            mfp.eta_E + h_fd * dmf.eta_E, mfp.eps_ff + h_fd * dmf.eps_ff};
        FeedbackParams mfpm{mfp.eta_M - h_fd * dmf.eta_M, mfp.eta_p - h_fd * dmf.eta_p,
                            mfp.eta_E - h_fd * dmf.eta_E, mfp.eps_ff - h_fd * dmf.eps_ff};
        MeshlessDiffSolver msp(Np, 1.0, 1.0, 1.0, h_m, true, mcfg, true, 32.0, mgc, mfc, mfpp);
        MeshlessDiffSolver msm(Np, 1.0, 1.0, 1.0, h_m, true, mcfg, true, 32.0, mgc, mfc, mfpm);
        std::vector<double> xp(3 * Np), xm(3 * Np), Qp(nv * Np), Qm(nv * Np);
        for (int k = 0; k < 3 * Np; ++k) { xp[k] = x0[k] + h_fd * dx0[k]; xm[k] = x0[k] - h_fd * dx0[k]; }
        for (int k = 0; k < nv * Np; ++k) { Qp[k] = Q0[k] + h_fd * dQ0[k]; Qm[k] = Q0[k] - h_fd * dQ0[k]; }
        std::vector<double> xKp(3 * Np), QKp(nv * Np), xKm(3 * Np), QKm(nv * Np);
        std::vector<MeshlessStepTape> tp_dummy, tm_dummy;
        msp.rollout_forward_with_tape(xp.data(), Qp.data(), Km, dt_m, xKp.data(), QKp.data(), tp_dummy);
        msm.rollout_forward_with_tape(xm.data(), Qm.data(), Km, dt_m, xKm.data(), QKm.data(), tm_dummy);
        double mfd = 0.0;
        for (int k = 0; k < 3 * Np; ++k) mfd += xKb[k] * (xKp[k] - xKm[k]) / (2.0 * h_fd);
        for (int k = 0; k < nv * Np; ++k) mfd += QKb[k] * (QKp[k] - QKm[k]) / (2.0 * h_fd);
        check_bar("Coupled Grav+FB+2nd-Order MFM 3-step adjoint vs central FD", rel_err(mrhs, mfd), 1e-6);

        // Meshless Revolve (K=10, S=3) vs Full-Tape on Coupled Grav+FB+2nd-Order MFM
        const int Kmr = 10, Smr = 3;
        std::vector<MeshlessStepTape> mft;
        std::vector<double> xKf(3 * Np), QKf(nv * Np), x0bf(3 * Np, 0.0), Q0bf(nv * Np, 0.0);
        std::vector<double> xKr(3 * Np), QKr(nv * Np), x0br(3 * Np, 0.0), Q0br(nv * Np, 0.0);
        FeedbackParams mfb_f{}, mfb_r{};
        int fwd_evals = 0;
        msolver.rollout_forward_with_tape(x0.data(), Q0.data(), Kmr, dt_m, xKf.data(), QKf.data(), mft);
        msolver.rollout_adjoint_from_tape(mft, xKb.data(), QKb.data(), x0bf.data(), Q0bf.data(), &mfb_f);
        msolver.rollout_adjoint_revolve(x0.data(), Q0.data(), Kmr, dt_m, Smr, xKr.data(), QKr.data(),
                                        xKb.data(), QKb.data(), x0br.data(), Q0br.data(), &fwd_evals, &mfb_r);
        double mrdiff = std::max({rel_err(mfb_f.eta_M, mfb_r.eta_M), rel_err(mfb_f.eta_p, mfb_r.eta_p),
                                  rel_err(mfb_f.eta_E, mfb_r.eta_E), rel_err(mfb_f.eps_ff, mfb_r.eps_ff)});
        for (int k = 0; k < 3 * Np; ++k) mrdiff = std::max(mrdiff, rel_err(x0bf[k], x0br[k]));
        for (int k = 0; k < nv * Np; ++k) mrdiff = std::max(mrdiff, rel_err(Q0bf[k], Q0br[k]));
        std::printf("  Coupled Grav+FB+MFM Revolve (K=%d, S=%d): fwd_evals=%d (vs %d naive)\n",
                    Kmr, Smr, fwd_evals, Kmr * (Kmr + 1) / 2);
        check_bar("Coupled Grav+FB+2nd-Order MFM Revolve (K=10,S=3) vs Full-Tape", mrdiff, 1e-14);
    }
}

// ============================================================================
// [4] Autodiff Pitfalls & Dual-Regime Verification (Ulli's Pitfalls #1-#6!)
// ============================================================================
void test_autodiff_pitfalls_and_modes() {
    std::printf("\n[4] Autodiff Pitfalls (AdaptiveDiff vs StopGrad + T_end Clamp + Smooth LSE CFL + Smooth vs Exact Riemann):\n");
    Rng rng(55667788ULL);

    CartesianGridSpec g{12, 8, 1, 1.2, 0.8, 1.0};
    const int nc = g.ncells(), nv = 9;
    Kokkos::View<double**> U0("U0", nc, nv), dU0("dU0", nc, nv), UKb("UKb", nc, nv);
    DiffConfig base;
    base.dim = 2; base.mhd = true; base.use_hlld = true; base.limiter_mode = 1; base.ch_dedner = 1.5;
    base.cfl = 0.25; base.t_end = 0.045; // Fixed physical end time T_end -> final step clamps dt = T_end - t!
    fill_generic_mhd_ic(g, base, U0);
    auto hU0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0);
    auto hdU0 = Kokkos::create_mirror_view(dU0), hUKb = Kokkos::create_mirror_view(UKb);
    for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hdU0(i, v) = rng.norm(); hUKb(i, v) = rng.norm(); }
    Kokkos::deep_copy(dU0, hdU0); Kokkos::deep_copy(UKb, hUKb);

    // 4a. AdaptiveDiff (hard arg-max CFL AND smooth LSE CFL) with T_end clamp + Revolve!
    for (int lse_mode = 0; lse_mode <= 1; ++lse_mode) {
        DiffConfig cfg = base;
        cfg.dt_mode = DtMode::AdaptiveDiff;
        cfg.smooth_cfl_beta = (lse_mode == 1) ? 40.0 : 0.0;
        GravityConfig gc; gc.enabled = true; gc.G = 0.5;
        CartesianDiffSolver solver(g, cfg, gc);

        std::vector<CartesianStepTape> tapes;
        Kokkos::View<double**> UK("UK", nc, nv), U0b("U0b", nc, nv);
        double t_fin = 0.0;
        solver.rollout_forward_with_tape(U0, 50, 0.0, UK, tapes, &t_fin);
        solver.rollout_adjoint_from_tape(tapes, UKb, U0b);

        // Multi-step adaptive tangent
        Kokkos::View<double**> dUc("dUc", nc, nv), dUn("dUn", nc, nv);
        Kokkos::deep_copy(dUc, dU0);
        double dt_tan = 0.0;
        for (size_t s = 0; s < tapes.size(); ++s) {
            double dt_tan_next = 0.0;
            solver.step_tangent(tapes[s], dUc, dUn, {}, dt_tan, &dt_tan_next);
            dt_tan = dt_tan_next;
            Kokkos::deep_copy(dUc, dUn);
        }
        auto hdUK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dUc);
        auto hU0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { lhs += hUKb(i, v)*hdUK(i, v); rhs += hU0b(i, v)*hdU0(i, v); }

        // Unfrozen adaptive-dt central FD!
        const double h_a = 1e-7;
        Kokkos::View<double**> Up("Up", nc, nv), Um("Um", nc, nv), UKp("UKp", nc, nv), UKm("UKm", nc, nv);
        auto hUp = Kokkos::create_mirror_view(Up), hUm = Kokkos::create_mirror_view(Um);
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hUp(i,v)=hU0(i,v)+h_a*hdU0(i,v); hUm(i,v)=hU0(i,v)-h_a*hdU0(i,v); }
        Kokkos::deep_copy(Up, hUp); Kokkos::deep_copy(Um, hUm);
        std::vector<CartesianStepTape> tp, tm;
        solver.rollout_forward_with_tape(Up, 50, 0.0, UKp, tp);
        solver.rollout_forward_with_tape(Um, 50, 0.0, UKm, tm);
        auto hUKp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UKp);
        auto hUKm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UKm);
        double fd_a = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) fd_a += hUKb(i, v)*(hUKp(i, v) - hUKm(i, v))/(2.0*h_a);

        // Revolve on AdaptiveDiff!
        Kokkos::View<double**> UKr("UKr", nc, nv), U0br("U0br", nc, nv);
        solver.rollout_adjoint_revolve(U0, 50, 0.0, 3, UKr, UKb, U0br);
        auto hU0br = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0br);
        double rdiff = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) rdiff = std::max(rdiff, rel_err(hU0b(i,v), hU0br(i,v)));

        const char* tag = (lse_mode == 0) ? "AdaptiveDiff (ArgMax+T_end)" : "AdaptiveDiff (Smooth-LSE+T_end)";
        char buf[128];
        std::printf("  %s: %zu steps, t_fin=%.4f, d(t_fin)=%.2e\n", tag, tapes.size(), t_fin, dt_tan);
        // Physical CFL invariants: multi-step rollout reaches exact T_end and respects max_rate & dt_max!
        if (tapes.size() < 4 || std::abs(t_fin - cfg.t_end) > 1e-12) {
            std::fprintf(stderr, "FAILED CFL T_end invariant: steps=%zu t_fin=%.8f\n", tapes.size(), t_fin);
            std::exit(1);
        }
        if (lse_mode == 0) {
            // Verify hard arg-max picked the true maximum rate across all cells & respects dt_max cap
            int am = -1; double mr = 0.0; uint32_t cm = 0u;
            double dt_uncap = solver.compute_cfl_dt(U0, 0.0, am, mr, cm);
            double true_max_rate = 0.0;
            for (int i = 0; i < nc; ++i) {
                double u[9], w[9];
                for (int v = 0; v < nv; ++v) u[v] = hU0(i, v);
                PrimConsDiff::cons_to_prim(u, w, cfg);
                double cf_x = RiemannDiff::fast_speed_t(w[0], w[4], w[5], w[6], w[7], cfg.gamma, true);
                double cf_y = RiemannDiff::fast_speed_t(w[0], w[4], w[6], w[7], w[5], cfg.gamma, true);
                double r = (std::abs(w[1]) + cf_x) / g.dx() + (std::abs(w[2]) + cf_y) / g.dy();
                true_max_rate = std::max(true_max_rate, r);
            }
            check_bar("AdaptiveDiff CFL exact argmax rate vs direct scan", rel_err(mr, true_max_rate), 1e-12);
            DiffConfig cap_cfg = cfg; cap_cfg.dt_max = 0.5 * dt_uncap;
            CartesianDiffSolver cap_solver(g, cap_cfg, gc);
            double dt_cap = cap_solver.compute_cfl_dt(U0, 0.0, am, mr, cm);
            check_bar("AdaptiveDiff CFL dt_max upper clamp exactness", std::abs(dt_cap - cap_cfg.dt_max), 1e-14);

            // 3D CFL invariant check (exercises 3rd-axis wave speed & active_axes == 3 branch)
            CartesianGridSpec g3{4, 4, 4, 1.0, 0.9, 0.8};
            DiffConfig cfg3 = cfg; cfg3.dim = 3;
            Kokkos::View<double**> U3("U3_cfl", g3.ncells(), nv);
            fill_generic_mhd_ic(g3, cfg3, U3);
            CartesianDiffSolver s3(g3, cfg3);
            int am3 = -1; double mr3 = 0.0; uint32_t cm3 = 0u;
            (void)s3.compute_cfl_dt(U3, 0.0, am3, mr3, cm3);
            auto hU3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U3);
            double true_mr3 = 0.0;
            for (int i = 0; i < g3.ncells(); ++i) {
                double u[9], w[9];
                for (int v = 0; v < nv; ++v) u[v] = hU3(i, v);
                PrimConsDiff::cons_to_prim(u, w, cfg3);
                double cfx = RiemannDiff::fast_speed_t(w[0], w[4], w[5], w[6], w[7], cfg3.gamma, true);
                double cfy = RiemannDiff::fast_speed_t(w[0], w[4], w[6], w[7], w[5], cfg3.gamma, true);
                double cfz = RiemannDiff::fast_speed_t(w[0], w[4], w[7], w[5], w[6], cfg3.gamma, true);
                double r3 = (std::abs(w[1]) + cfx) / g3.dx()
                          + (std::abs(w[2]) + cfy) / g3.dy()
                          + (std::abs(w[3]) + cfz) / g3.dz();
                true_mr3 = std::max(true_mr3, r3);
            }
            check_bar("AdaptiveDiff 3D CFL exact argmax rate vs direct scan", rel_err(mr3, true_mr3), 1e-12);
        }
        std::snprintf(buf, sizeof(buf), "%s <UK_bar, J dU0>", tag);
        check_bar(buf, rel_err(lhs, rhs), 1e-13);
        std::snprintf(buf, sizeof(buf), "%s vs unfrozen adaptive-dt FD", tag);
        check_bar(buf, rel_err(rhs, fd_a), 1e-6);
        std::snprintf(buf, sizeof(buf), "%s Revolve vs Full-Tape", tag);
        check_bar(buf, rdiff, 1e-14);

        // Also quantify AdaptiveStopGrad bias on free vs fixed T_end (honest diagnostic!)
        if (lse_mode == 0) {
            DiffConfig sg_cfg = cfg; sg_cfg.dt_mode = DtMode::AdaptiveStopGrad;
            CartesianDiffSolver sg_solver(g, sg_cfg, gc);
            Kokkos::View<double**> U0b_sg("U0b_sg", nc, nv);
            sg_solver.rollout_adjoint_from_tape(tapes, UKb, U0b_sg);
            auto hsg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b_sg);
            double rhs_sg = 0.0;
            for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) rhs_sg += hsg(i, v)*hdU0(i, v);
            // Without T_end clamp (free final time), StopGrad misses dt(U) bias by O(1%)!
            DiffConfig free_cfg = base; free_cfg.t_end = -1.0; free_cfg.dt_mode = DtMode::AdaptiveDiff;
            CartesianDiffSolver free_ad(g, free_cfg, gc);
            std::vector<CartesianStepTape> ftapes;
            free_ad.rollout_forward_with_tape(U0, 6, 0.0, UK, ftapes);
            free_ad.rollout_adjoint_from_tape(ftapes, UKb, U0b);
            auto hf_ad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b);
            DiffConfig free_sg_cfg = free_cfg; free_sg_cfg.dt_mode = DtMode::AdaptiveStopGrad;
            CartesianDiffSolver free_sg(g, free_sg_cfg, gc);
            free_sg.rollout_adjoint_from_tape(ftapes, UKb, U0b_sg);
            auto hf_sg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b_sg);
            double r_ad = 0.0, r_sg = 0.0;
            for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) {
                r_ad += hf_ad(i, v)*hdU0(i, v); r_sg += hf_sg(i, v)*hdU0(i, v);
            }
            std::printf("  [Pitfall #1 Diag] AdaptiveStopGrad vs AdaptiveDiff bias: fixed T_end=%.2e, free 6-step=%.2e\n",
                        rel_err(rhs_sg, rhs), rel_err(r_sg, r_ad));
        }
    }

    // 4b. Dual-Regime Exact Piecewise MC (production) vs Smooth C^1/C^inf Surrogate (autodiff)
    for (int smooth_mode = 0; smooth_mode <= 1; ++smooth_mode) {
        DiffConfig cfg = base;
        cfg.dt_mode = DtMode::Fixed;
        cfg.limiter_mode = (smooth_mode == 0) ? 2 : 1; // 2=exact piecewise MC, 1=smooth C^1 squared van Albada
        cfg.smooth_riemann_eps = (smooth_mode == 0) ? 0.0 : 0.05;
        CartesianDiffSolver solver(g, cfg);
        std::vector<CartesianStepTape> tapes;
        Kokkos::View<double**> UK("UK", nc, nv), U0b("U0b", nc, nv), dUc("dUc", nc, nv), dUn("dUn", nc, nv);
        solver.rollout_forward_with_tape(U0, 6, 0.008, UK, tapes);
        solver.rollout_adjoint_from_tape(tapes, UKb, U0b);
        Kokkos::deep_copy(dUc, dU0);
        for (int s = 0; s < 6; ++s) { solver.step_tangent(tapes[s], dUc, dUn); Kokkos::deep_copy(dUc, dUn); }
        auto hdUK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dUc);
        auto hU0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { lhs += hUKb(i,v)*hdUK(i,v); rhs += hU0b(i,v)*hdU0(i,v); }

        const double h_d = 1e-8;
        Kokkos::View<double**> Up("Up", nc, nv), Um("Um", nc, nv), tmp("tmp", nc, nv);
        auto hUp = Kokkos::create_mirror_view(Up), hUm = Kokkos::create_mirror_view(Um);
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) { hUp(i,v)=hU0(i,v)+h_d*hdU0(i,v); hUm(i,v)=hU0(i,v)-h_d*hdU0(i,v); }
        Kokkos::deep_copy(Up, hUp); Kokkos::deep_copy(Um, hUm);
        for (int s = 0; s < 6; ++s) {
            solver.step_forward(Up, 0.008, tmp); Kokkos::deep_copy(Up, tmp);
            solver.step_forward(Um, 0.008, tmp); Kokkos::deep_copy(Um, tmp);
        }
        auto hUKp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Up);
        auto hUKm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Um);
        double fd = 0.0;
        for (int i = 0; i < nc; ++i) for (int v = 0; v < nv; ++v) fd += hUKb(i, v)*(hUKp(i, v) - hUKm(i, v))/(2.0*h_d);
        const char* tag = (smooth_mode == 0) ? "Exact Piecewise MC+HLLD (prod)" : "Smooth C^1+C^inf HLLD (AD)";
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s 6-step <UK_bar, J dU0>", tag);
        check_bar(buf, rel_err(lhs, rhs), 1e-13);
        std::snprintf(buf, sizeof(buf), "%s 6-step vs central FD", tag);
        check_bar(buf, rel_err(rhs, fd), 1e-6);
    }
}

// ============================================================================
// [5] Inverse Inference Demo A: MHD Brio-Wu 6-Parameter Recovery
// ============================================================================
void test_brio_wu_inverse_recovery() {
    std::printf("\n[5] Inverse Demo A — MHD Brio-Wu 6-Parameter Recovery (rho_L, P_L, By_L, rho_R, P_R, By_R):\n");
    CartesianGridSpec g{64, 2, 1, 1.0, 1.0 / 32.0, 1.0};
    DiffConfig cfg;
    cfg.dim = 2; cfg.mhd = true; cfg.use_hlld = true; cfg.gamma = 2.0; cfg.ch_dedner = 2.0; cfg.limiter_mode = 1;
    CartesianDiffSolver solver(g, cfg);
    const int nc = g.ncells(), nv = 9, K = 24;
    const double dt = 0.0025, Bx0 = 0.75;
    const double theta_true[6] = {1.0, 1.0, 1.0, 0.125, 0.1, -1.0};

    auto build_ic = [&](const double th[6], Kokkos::View<double**>& U0, std::vector<double>& sig_w) {
        auto h_U = Kokkos::create_mirror_view(U0);
        sig_w.resize(nc);
        for (int idx = 0; idx < nc; ++idx) {
            int i, j, k; g.coords(idx, i, j, k);
            double x = (i + 0.5) * g.dx();
            double sR = 0.5 * (1.0 + std::tanh((x - 0.5) / 0.025)) * 0.5 * (1.0 + std::tanh((0.88 - x) / 0.025));
            sig_w[idx] = sR;
            double rho = (1.0 - sR) * th[0] + sR * th[3];
            double P   = (1.0 - sR) * th[1] + sR * th[4];
            double By  = (1.0 - sR) * th[2] + sR * th[5];
            double W[9] = {rho, 0.0, 0.0, 0.0, P, Bx0, By, 0.0, 0.0}, U[9];
            PrimConsDiff::prim_to_cons(W, U, cfg);
            for (int v = 0; v < nv; ++v) h_U(idx, v) = U[v];
        }
        Kokkos::deep_copy(U0, h_U);
    };

    Kokkos::View<double**> U_true0("U_true0", nc, nv), U_target("U_target", nc, nv);
    std::vector<double> sig_w; std::vector<CartesianStepTape> tapes;
    build_ic(theta_true, U_true0, sig_w);
    solver.rollout_forward_with_tape(U_true0, K, dt, U_target, tapes);
    auto h_Utgt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_target);

    double theta[6] = {0.72, 1.32, 0.65, 0.22, 0.18, -0.62};
    double m_adam[6] = {}, v_adam[6] = {};

    auto eval_loss_grad = [&](const double th[6], double grad[6]) -> double {
        Kokkos::View<double**> U0("U0_bw", nc, nv), UK("UK_bw", nc, nv), UK_b("UK_b", nc, nv), U0_b("U0_b", nc, nv);
        std::vector<double> sw;
        build_ic(th, U0, sw);
        solver.rollout_forward_with_tape(U0, K, dt, UK, tapes);
        auto h_UK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UK);
        auto h_UKb = Kokkos::create_mirror_view(UK_b);
        double loss = 0.0;
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) {
                double diff = h_UK(i, v) - h_Utgt(i, v);
                loss += 0.5 * diff * diff / nc;
                h_UKb(i, v) = diff / nc;
            }
        Kokkos::deep_copy(UK_b, h_UKb);
        solver.rollout_adjoint_from_tape(tapes, UK_b, U0_b);
        auto h_U0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0_b);

        for (int p = 0; p < 6; ++p) grad[p] = 0.0;
        for (int i = 0; i < nc; ++i) {
            double sR = sw[i], sL = 1.0 - sR;
            double By = sL * th[2] + sR * th[5];
            double g_rho = h_U0b(i, 0), g_P = h_U0b(i, 4) / (cfg.gamma - 1.0), g_By = h_U0b(i, 6) + h_U0b(i, 4) * By;
            grad[0] += g_rho * sL; grad[3] += g_rho * sR;
            grad[1] += g_P   * sL; grad[4] += g_P   * sR;
            grad[2] += g_By  * sL; grad[5] += g_By  * sR;
        }
        return loss;
    };

    double g0[6] = {};
    double L0 = eval_loss_grad(theta, g0);
    double max_bw_fd = 0.0;
    for (int p = 0; p < 6; ++p) {
        double tp[6], tm[6], gp[6], gm[6];
        for (int q = 0; q < 6; ++q) tp[q] = tm[q] = theta[q];
        tp[p] += 1e-6; tm[p] -= 1e-6;
        double fd = (eval_loss_grad(tp, gp) - eval_loss_grad(tm, gm)) / 2e-6;
        max_bw_fd = std::max(max_bw_fd, rel_err(g0[p], fd));
    }
    check_bar("Brio-Wu 6-param adjoint grad vs central FD", max_bw_fd, 1e-6);

    double L_cur = L0;
    for (int it = 1; it <= 140; ++it) {
        double g_it[6]; L_cur = eval_loss_grad(theta, g_it);
        double lr = (it < 90) ? 0.06 : 0.025;
        for (int p = 0; p < 6; ++p) {
            m_adam[p] = 0.9 * m_adam[p] + 0.1 * g_it[p];
            v_adam[p] = 0.999 * v_adam[p] + 0.001 * g_it[p] * g_it[p];
            double mh = m_adam[p] / (1.0 - std::pow(0.9, it));
            double vh = v_adam[p] / (1.0 - std::pow(0.999, it));
            theta[p] -= lr * mh / (std::sqrt(vh) + 1e-10);
            if (p == 0 || p == 1 || p == 3 || p == 4) theta[p] = std::max(0.03, theta[p]);
        }
    }
    double max_param_err = 0.0;
    for (int p = 0; p < 6; ++p) max_param_err = std::max(max_param_err, std::abs(theta[p] - theta_true[p]));
    std::printf("  Brio-Wu loss: %.3e -> %.3e; recovered = [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]\n",
                L0, L_cur, theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]);
    check_bar("Brio-Wu 6-parameter recovery max|theta - true|", max_param_err, 5e-3);
    check_bar("Brio-Wu loss reduction L_final / L_init", L_cur / L0, 1e-5);
}

// ============================================================================
// [6] Inverse Inference Demo B: Coupled Self-Gravitating MHD + Stellar Feedback
//     Recover (eta_M, eta_p, eta_E) from a synthetic magnetized superbubble!
// ============================================================================
void test_superbubble_feedback_inverse_recovery() {
    std::printf("\n[6] Inverse Demo B — Coupled Self-Gravitating MHD + Feedback (eta_M, eta_p, eta_E) Recovery:\n");
    CartesianGridSpec g{16, 16, 1, 1.0, 1.0, 1.0};
    DiffConfig cfg;
    cfg.dim = 2; cfg.mhd = true; cfg.use_hlld = true; cfg.limiter_mode = 1; cfg.ch_dedner = 1.6;
    GravityConfig gc; gc.enabled = true; gc.G = 0.4;
    FeedbackConfig fc; fc.enabled = true; fc.h_fb = 0.28; fc.r_soft = 0.025; fc.G_sk = 0.4; fc.e_sk = 0.2;
    fc.sources = {{{0.5, 0.5, 0.0}, 1.0}};

    const FeedbackParams th_true{0.35, 0.55, 0.80, 0.0};
    const int nc = g.ncells(), nv = 9, K = 16;
    const double dt = 0.006;

    Kokkos::View<double**> U0("U0_sb", nc, nv);
    {
        auto hU = Kokkos::create_mirror_view(U0);
        for (int idx = 0; idx < nc; ++idx) {
            int i, j, k; g.coords(idx, i, j, k);
            double x = (i + 0.5) * g.dx(), y = (j + 0.5) * g.dy();
            double r2 = (x - 0.5)*(x - 0.5) + (y - 0.5)*(y - 0.5);
            double rho = 1.0 + 0.35 * std::exp(-r2 / 0.08);
            double W[9] = {rho, 0.02*std::sin(2*kPi*y), -0.02*std::sin(2*kPi*x), 0.0, 0.9, 0.3, 0.15, 0.0, 0.0};
            double U[9]; PrimConsDiff::prim_to_cons(W, U, cfg);
            for (int v = 0; v < nv; ++v) hU(idx, v) = U[v];
        }
        Kokkos::deep_copy(U0, hU);
    }

    CartesianDiffSolver s_true(g, cfg, gc, fc, th_true);
    Kokkos::View<double**> U_tgt("U_tgt_sb", nc, nv);
    std::vector<CartesianStepTape> tapes;
    s_true.rollout_forward_with_tape(U0, K, dt, U_tgt, tapes);
    auto h_Utgt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_tgt);

    double th[3] = {0.10, 0.15, 0.25}; // ~70% off on all 3 feedback loadings!
    double m_a[3] = {}, v_a[3] = {};

    auto eval_sb = [&](const double p[3], double grad[3]) -> double {
        FeedbackParams fp{p[0], p[1], p[2], 0.0};
        CartesianDiffSolver s(g, cfg, gc, fc, fp);
        Kokkos::View<double**> UK("UK_sb", nc, nv), UKb("UKb_sb", nc, nv), U0b("U0b_sb", nc, nv);
        s.rollout_forward_with_tape(U0, K, dt, UK, tapes);
        auto hUK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UK);
        auto hUKb = Kokkos::create_mirror_view(UKb);
        double loss = 0.0;
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) {
                double d = hUK(i, v) - h_Utgt(i, v);
                loss += 0.5 * d * d / nc;
                hUKb(i, v) = d / nc;
            }
        Kokkos::deep_copy(UKb, hUKb);
        FeedbackParams fbb{};
        s.rollout_adjoint_from_tape(tapes, UKb, U0b, &fbb);
        grad[0] = fbb.eta_M; grad[1] = fbb.eta_p; grad[2] = fbb.eta_E;
        return loss;
    };

    double g0[3] = {};
    double L0 = eval_sb(th, g0);
    double max_sb_fd = 0.0;
    for (int k = 0; k < 3; ++k) {
        double tp[3] = {th[0], th[1], th[2]}, tm[3] = {th[0], th[1], th[2]}, gp[3], gm[3];
        tp[k] += 1e-6; tm[k] -= 1e-6;
        double fd = (eval_sb(tp, gp) - eval_sb(tm, gm)) / 2e-6;
        max_sb_fd = std::max(max_sb_fd, rel_err(g0[k], fd));
    }
    check_bar("Superbubble (eta_M,eta_p,eta_E) adjoint grad vs FD", max_sb_fd, 1e-6);

    double L_cur = L0;
    for (int it = 1; it <= 130; ++it) {
        double gi[3]; L_cur = eval_sb(th, gi);
        double lr = (it < 75) ? 0.06 : 0.02;
        for (int k = 0; k < 3; ++k) {
            m_a[k] = 0.9 * m_a[k] + 0.1 * gi[k];
            v_a[k] = 0.999 * v_a[k] + 0.001 * gi[k] * gi[k];
            double mh = m_a[k] / (1.0 - std::pow(0.9, it));
            double vh = v_a[k] / (1.0 - std::pow(0.999, it));
            th[k] = std::max(0.0, th[k] - lr * mh / (std::sqrt(vh) + 1e-10));
        }
    }
    double max_perr = std::max({std::abs(th[0] - th_true.eta_M), std::abs(th[1] - th_true.eta_p), std::abs(th[2] - th_true.eta_E)});
    std::printf("  Superbubble loss: %.3e -> %.3e; recovered (eta_M,eta_p,eta_E) = (%.4f, %.4f, %.4f)\n",
                L0, L_cur, th[0], th[1], th[2]);
    check_bar("Superbubble (eta_M,eta_p,eta_E) max|theta - true|", max_perr, 5e-3);
    check_bar("Superbubble loss reduction L_final / L_init", L_cur / L0, 1e-5);
}

// ============================================================================
// [6] Noether / Unit-Scaling Symmetry Test (CGS ISM vs Code Units, 10^-27 rho!)
// ============================================================================
void test_unit_scaling_noether_symmetry() {
    std::printf("\n[6] Unit-Scaling (Noether) Symmetry Test (alpha_L=1e20, alpha_M=1e33, alpha_T=1e14 -> rho~1e-27):\n");
    Rng rng(314159265ULL);

    // Extreme astrophysical unit rescaling (sim -> CGS ISM scale!)
    const double aL = 1.0e20;
    const double aM = 1.0e33;
    const double aT = 1.0e14;
    const double aV = aL / aT;                       // 1e6  (velocity)
    const double aRho = aM / (aL * aL * aL);         // 1e-27 (3D density scale)
    const double aP = aRho * aV * aV;                // 1e-15 (pressure / energy density)
    const double aB = std::sqrt(aP);                 // 3.16e-8 (magnetic field)
    const double aPsi = aB * aV;                     // 3.16e-2 (Dedner psi)
    const double u_scale[9] = {aRho, aRho * aV, aRho * aV, aRho * aV, aP, aB, aB, aB, aPsi};

    // 6a. Cartesian 2D Ideal MHD (smooth_riemann + AdaptiveDiff + L_p smooth CFL)
    {
        CartesianGridSpec g1{10, 8, 1, 1.0, 0.8, 1.0};
        CartesianGridSpec g2{10, 8, 1, 1.0 * aL, 0.8 * aL, 1.0 * aL};
        DiffConfig c1, c2;
        c1.dim = 2; c1.mhd = true; c1.use_hlld = true; c1.limiter_mode = 1;
        c1.ch_dedner = 1.5; c1.smooth_riemann_eps = 0.02;
        c1.dt_mode = DtMode::AdaptiveDiff; c1.cfl = 0.25; c1.t_end = 0.03; c1.smooth_cfl_beta = 20.0;
        c2 = c1; c2.ch_dedner = c1.ch_dedner * aV; c2.t_end = c1.t_end * aT;

        const int nc = g1.ncells(), nv = 9;
        Kokkos::View<double**> U1("ns_U1", nc, nv), U2("ns_U2", nc, nv);
        Kokkos::View<double**> UK1("ns_UK1", nc, nv), UK2("ns_UK2", nc, nv);
        Kokkos::View<double**> bK1("ns_bK1", nc, nv), bK2("ns_bK2", nc, nv);
        Kokkos::View<double**> b01("ns_b01", nc, nv), b02("ns_b02", nc, nv);
        fill_generic_mhd_ic(g1, c1, U1);
        auto h1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U1);
        auto h2 = Kokkos::create_mirror_view(U2);
        auto hb1 = Kokkos::create_mirror_view(bK1), hb2 = Kokkos::create_mirror_view(bK2);
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) {
                h2(i, v) = h1(i, v) * u_scale[v];
                double gval = rng.norm();
                hb1(i, v) = gval;
                hb2(i, v) = gval / u_scale[v]; // dimensionless loss J = sum bK * UK
            }
        Kokkos::deep_copy(U2, h2); Kokkos::deep_copy(bK1, hb1); Kokkos::deep_copy(bK2, hb2);

        CartesianDiffSolver s1(g1, c1), s2(g2, c2);
        std::vector<CartesianStepTape> t1, t2;
        s1.rollout_forward_with_tape(U1, 40, 0.0, UK1, t1);
        s2.rollout_forward_with_tape(U2, 40, 0.0, UK2, t2);
        s1.rollout_adjoint_from_tape(t1, bK1, b01);
        s2.rollout_adjoint_from_tape(t2, bK2, b02);

        auto hK1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UK1);
        auto hK2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UK2);
        auto h01 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b01);
        auto h02 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b02);
        double max_fwd = 0.0, max_adj = 0.0;
        for (int i = 0; i < nc; ++i)
            for (int v = 0; v < nv; ++v) {
                max_fwd = std::max(max_fwd, rel_err(hK1(i, v), hK2(i, v) / u_scale[v]));
                max_adj = std::max(max_adj, rel_err(h01(i, v), h02(i, v) * u_scale[v]));
            }
        check_bar("Noether unit-scaling Cartesian MHD forward (rho~1e-27)", max_fwd, 1e-12);
        check_bar("Noether unit-scaling Cartesian MHD adjoint (rho~1e-27)", max_adj, 1e-12);
    }

    // 6b. 2nd-Order Meshless MFM & MFV (CubicSpline, 32 ngb, Adaptive-H IFT)
    for (int mfm_mode = 0; mfm_mode <= 1; ++mfm_mode) {
        DiffConfig c1, c2;
        c1.dim = 2; c1.mhd = true; c1.use_hlld = true; c1.mfm_lagrangian = (mfm_mode == 1);
        c1.limiter_mode = 1; c1.ch_dedner = 1.4;
        c2 = c1; c2.ch_dedner = c1.ch_dedner * aV;

        const int nx_p = 9, ny_p = 9, N = nx_p * ny_p, nv = 9, K = 3;
        const double h1 = std::sqrt(32.0 / (kPi * N));
        const double aVol2 = aL * aL; // 2D cell volume scales as aL^2
        MeshlessDiffSolver ms1(N, 1.0, 1.0, 1.0, h1, true, c1, true, 32.0);
        MeshlessDiffSolver ms2(N, aL, aL, aL, h1 * aL, true, c2, true, 32.0);

        std::vector<double> x1(3*N, 0), Q1(nv*N, 0), x2(3*N, 0), Q2(nv*N, 0);
        std::vector<double> bxK1(3*N, 0), bQK1(nv*N, 0), bxK2(3*N, 0), bQK2(nv*N, 0);
        for (int j = 0; j < ny_p; ++j)
            for (int i = 0; i < nx_p; ++i) {
                int p = j * nx_p + i;
                x1[3*p+0] = (i + 0.5) / nx_p + 0.02 * rng.unif(-1.0, 1.0);
                x1[3*p+1] = (j + 0.5) / ny_p + 0.02 * rng.unif(-1.0, 1.0);
                x2[3*p+0] = x1[3*p+0] * aL;
                x2[3*p+1] = x1[3*p+1] * aL;
                double W[9] = {1.0 + 0.25*std::sin(2*kPi*x1[3*p]), 0.2*std::cos(2*kPi*x1[3*p+1]),
                               -0.15*std::sin(2*kPi*x1[3*p]), 0.0, 1.1 + 0.2*std::cos(2*kPi*x1[3*p]),
                               0.35, 0.2, 0.05, 0.0};
                double U[9]; PrimConsDiff::prim_to_cons(W, U, c1);
                for (int v = 0; v < nv; ++v) {
                    Q1[nv*p+v] = (1.0 / N) * U[v];
                    Q2[nv*p+v] = Q1[nv*p+v] * (aVol2 * u_scale[v]);
                    double gv = rng.norm();
                    bQK1[nv*p+v] = gv;
                    bQK2[nv*p+v] = gv / (aVol2 * u_scale[v]);
                }
                for (int d = 0; d < 2; ++d) {
                    double gx = rng.norm();
                    bxK1[3*p+d] = gx;
                    bxK2[3*p+d] = gx / aL;
                }
            }
        std::vector<MeshlessStepTape> mt1(K), mt2(K);
        auto xc1 = x1, Qc1 = Q1, xc2 = x2, Qc2 = Q2;
        std::vector<double> xn1(3*N), Qn1(nv*N), xn2(3*N), Qn2(nv*N);
        const double dt1 = 0.004, dt2 = dt1 * aT;
        for (int s = 0; s < K; ++s) {
            ms1.step_forward(xc1.data(), Qc1.data(), dt1, xn1.data(), Qn1.data(), &mt1[s]); xc1 = xn1; Qc1 = Qn1;
            ms2.step_forward(xc2.data(), Qc2.data(), dt2, xn2.data(), Qn2.data(), &mt2[s]); xc2 = xn2; Qc2 = Qn2;
        }
        std::vector<double> bx01(3*N), bQ01(nv*N), bx02(3*N), bQ02(nv*N);
        ms1.rollout_adjoint_from_tape(mt1, bxK1.data(), bQK1.data(), bx01.data(), bQ01.data());
        ms2.rollout_adjoint_from_tape(mt2, bxK2.data(), bQK2.data(), bx02.data(), bQ02.data());

        double max_fwd = 0.0, max_adj = 0.0;
        for (int p = 0; p < N; ++p) {
            for (int d = 0; d < 2; ++d) {
                max_fwd = std::max(max_fwd, rel_err(xc1[3*p+d], xc2[3*p+d] / aL));
                max_adj = std::max(max_adj, rel_err(bx01[3*p+d], bx02[3*p+d] * aL));
            }
            for (int v = 0; v < nv; ++v) {
                double qs = aVol2 * u_scale[v];
                max_fwd = std::max(max_fwd, rel_err(Qc1[nv*p+v], Qc2[nv*p+v] / qs));
                max_adj = std::max(max_adj, rel_err(bQ01[nv*p+v], bQ02[nv*p+v] * qs));
            }
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "Noether unit-scaling 2nd-order %s forward (rho~1e-27)", mfm_mode ? "MFM" : "MFV");
        check_bar(buf, max_fwd, 1e-12);
        std::snprintf(buf, sizeof(buf), "Noether unit-scaling 2nd-order %s adjoint (rho~1e-27)", mfm_mode ? "MFM" : "MFV");
        check_bar(buf, max_adj, 1e-12);
    }
}

} // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    {
        std::printf("=== GIZMO Differentiable Hydro + Ideal MHD + Self-Gravity + Feedback Suite ===\n");
        test_microkernels();
        test_multistep_rollouts_and_revolve();
        test_coupled_gravity_feedback_mhd();
        test_autodiff_pitfalls_and_modes();
        test_brio_wu_inverse_recovery();
        test_superbubble_feedback_inverse_recovery();
        test_unit_scaling_noether_symmetry();
        std::printf("\nALL DIFFERENTIABLE HYDRO + MHD + GRAVITY + FEEDBACK TESTS PASSED!\n");
    }
    Kokkos::finalize();
    return 0;
}
