/* ============================================================================
 * GIZMO-ML Epoch 3: Idealized N-Body Deep-Hierarchy Super-Stepping Adapter
 * (`ML_SUPERSTEP`) built natively on Engine 1 (`ml_engine`) + Engine 2
 * (`ml_deploy_engine`), with zero `particle_data` bytes.
 * ============================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/allvars.h"
#include "../core/proto.h"
#endif

#include "ml_superstep.h"

int g_ml_superstep_mode_param     = 0;
int g_ml_superstep_max_jump_param = ML_SS_MAX_JUMP_DEF;

/* ============================================================================
 * Deterministic Natural Cubic Spline in u = ln(r) + C^1 Core Splice + Exact Min
 * ============================================================================ */

bool ml_ss_spline_build(double r_min, double r_max, const double phi_knots[ML_SS_SPLINE_KNOTS],
                        MlSsMonopoleSpline &out)
{
    out = MlSsMonopoleSpline{};
    if(!phi_knots || !isfinite(r_min) || !isfinite(r_max) || !(r_min > 0.0) || !(r_max > r_min)) {
        return false;
    }
    constexpr int K = ML_SS_SPLINE_KNOTS;
    for(int k = 0; k < K; k++) {
        if(!isfinite(phi_knots[k])) {return false;}
        out.y[k] = phi_knots[k];
        out.m[k] = 0.0;
    }
    out.r_min = r_min;
    out.r_max = r_max;
    out.u_min = log(r_min);
    out.u_max = log(r_max);
    out.du    = (out.u_max - out.u_min) / (double)(K - 1);
    if(!isfinite(out.du) || !(out.du > 0.0)) {return false;}

    /* Natural cubic spline on uniform grid u_k = u_min + k * du:
     * m[0] = m[K-1] = 0, and for k = 1..K-2:
     *   m[k-1] + 4*m[k] + m[k+1] = (6/du^2) * (y[k+1] - 2*y[k] + y[k-1]). */
    const double inv_du2_6 = 6.0 / (out.du * out.du);
    double c_prime[K] = {0.0};
    double d_prime[K] = {0.0};
    for(int k = 1; k < K - 1; k++) {
        const double rhs = inv_du2_6 * (out.y[k + 1] - 2.0 * out.y[k] + out.y[k - 1]);
        const double a = (k == 1) ? 0.0 : 1.0;
        const double b = 4.0;
        const double c = (k == K - 2) ? 0.0 : 1.0;
        const double denom = b - a * c_prime[k - 1];
        c_prime[k] = c / denom;
        d_prime[k] = (rhs - a * d_prime[k - 1]) / denom;
    }
    for(int k = K - 2; k >= 1; k--) {
        out.m[k] = d_prime[k] - c_prime[k] * out.m[k + 1];
        if(!isfinite(out.m[k])) {return false;}
    }

    /* Exact derivative dPhi/du at u_0 = ln(r_min):
     * S'_0(u_0) = (y[1] - y[0]) / du - (du / 6) * (2*m[0] + m[1]). */
    const double s_prime_0 = (out.y[1] - out.y[0]) / out.du - (out.du / 6.0) * (2.0 * out.m[0] + out.m[1]);
    out.phi_rmin_dr = s_prime_0 / r_min;
    out.core_c0     = out.phi_rmin_dr / r_min;
    out.core_phi0   = out.y[0] - 0.5 * r_min * out.phi_rmin_dr;
    out.valid       = isfinite(out.core_phi0) && isfinite(out.core_c0) ? 1 : 0;
    return out.valid != 0;
}

void ml_ss_spline_eval_d012(const MlSsMonopoleSpline &sp, double r,
                            double &phi_out, double &dphi_dr_out, double &d2phi_dr2_out)
{
    if(!sp.valid || !(r >= 0.0)) {
        phi_out = dphi_dr_out = d2phi_dr2_out = 0.0;
        return;
    }
    if(r < sp.r_min) {
        /* Explicit C^1 even-quadratic core splice on [0, r_min]. */
        phi_out       = sp.core_phi0 + 0.5 * sp.core_c0 * r * r;
        dphi_dr_out   = sp.core_c0 * r;
        d2phi_dr2_out = sp.core_c0;
        return;
    }
    constexpr int K = ML_SS_SPLINE_KNOTS;
    const double r_clamped = (r > sp.r_max) ? sp.r_max : r;
    const double u = log(r_clamped);
    double pos = (u - sp.u_min) / sp.du;
    int k = (int)floor(pos);
    if(k < 0) {k = 0;}
    if(k >= K - 1) {k = K - 2;}

    const double h  = sp.du;
    const double uk = sp.u_min + (double)k * h;
    const double a  = (uk + h - u) / h;
    const double b  = (u - uk) / h;
    const double h2_6 = (h * h) / 6.0;

    const double s0 = a * sp.y[k] + b * sp.y[k + 1]
                    + ((a * a * a - a) * sp.m[k] + (b * b * b - b) * sp.m[k + 1]) * h2_6;
    const double s1 = (sp.y[k + 1] - sp.y[k]) / h
                    + (-(3.0 * a * a - 1.0) * sp.m[k] + (3.0 * b * b - 1.0) * sp.m[k + 1]) * (h / 6.0);
    const double s2 = a * sp.m[k] + b * sp.m[k + 1];

    if(r <= sp.r_max) {
        const double inv_r = 1.0 / r;
        phi_out       = s0;
        dphi_dr_out   = s1 * inv_r;
        d2phi_dr2_out = (s2 - s1) * inv_r * inv_r;
    } else {
        /* Linearly extrapolate in u only if queried strictly beyond r_max (out-of-domain guard). */
        const double du_ext = log(r) - sp.u_max;
        const double inv_r  = 1.0 / r;
        phi_out       = s0 + s1 * du_ext;
        dphi_dr_out   = s1 * inv_r;
        d2phi_dr2_out = -s1 * inv_r * inv_r;
    }
}

double ml_ss_spline_global_min(const MlSsMonopoleSpline &sp, double r_cut)
{
    if(!sp.valid || !(r_cut > 0.0)) {return 0.0;}
    double phi_min = 1.0e300;
    auto check_r = [&](double r) {
        double p = 0.0, dp = 0.0, d2p = 0.0;
        ml_ss_spline_eval_d012(sp, r, p, dp, d2p);
        if(isfinite(p) && p < phi_min) {phi_min = p;}
    };

    /* 1. Clipped endpoints {0, min(r_min, r_cut), r_cut} (note core quadratic has stationary point at r=0). */
    check_r(0.0);
    check_r(r_cut < sp.r_min ? r_cut : sp.r_min);
    check_r(r_cut);
    if(r_cut <= sp.r_min) {return phi_min;}

    /* 2. Exact analytic minimum over every cubic segment overlapping [r_min, min(r_cut, r_max)]. */
    constexpr int K = ML_SS_SPLINE_KNOTS;
    const double u_hi_all = log(r_cut < sp.r_max ? r_cut : sp.r_max);
    const double h = sp.du;
    for(int k = 0; k < K - 1; k++) {
        const double uk0 = sp.u_min + (double)k * h;
        const double uk1 = uk0 + h;
        if(uk0 > u_hi_all) {break;}
        const double seg_hi = (uk1 < u_hi_all) ? uk1 : u_hi_all;

        /* Check segment endpoints. */
        check_r(exp(uk0));
        check_r(exp(seg_hi));

        /* Solve S_k'(u) = A*t^2 + B*t + C = 0 on t = (u - uk0)/h in [0, (seg_hi - uk0)/h]:
         * S_k'(u) = (y_{k+1}-y_k)/h + (h/6)*[-(3*(1-t)^2 - 1)*m_k + (3*t^2 - 1)*m_{k+1}]
         *         = (h/2)*(m_{k+1} - m_k)*t^2 + h*m_k*t + [(y_{k+1}-y_k)/h - (h/6)*(2*m_k + m_{k+1})]. */
        const double A = 0.5 * h * (sp.m[k + 1] - sp.m[k]);
        const double B = h * sp.m[k];
        const double C = (sp.y[k + 1] - sp.y[k]) / h - (h / 6.0) * (2.0 * sp.m[k] + sp.m[k + 1]);
        const double t_max = (seg_hi - uk0) / h;

        if(fabs(A) < 1.0e-14) {
            if(fabs(B) > 1.0e-14) {
                const double t = -C / B;
                if(t > 0.0 && t < t_max) {check_r(exp(uk0 + t * h));}
            }
        } else {
            const double disc = B * B - 4.0 * A * C;
            if(disc >= 0.0) {
                const double sq = sqrt(disc);
                const double t1 = (-B - sq) / (2.0 * A);
                const double t2 = (-B + sq) / (2.0 * A);
                if(t1 > 0.0 && t1 < t_max) {check_r(exp(uk0 + t1 * h));}
                if(t2 > 0.0 && t2 < t_max) {check_r(exp(uk0 + t2 * h));}
            }
        }
    }
    return phi_min;
}

/* ============================================================================
 * Exact 3D Elliptic Kepler Propagator (Lagrange f,g,fdot,gdot — Singularity-Free
 * Down to Exact e = 0 Circular Orbits, Machine-Precision E & L Conservation)
 * ============================================================================ */

bool ml_ss_kepler_propagate_3d(double gm, const double r0[3], const double v0[3], double dt,
                               double r1[3], double v1[3])
{
    if(!(gm > 0.0) || !isfinite(dt)) {return false;}
    const double r0_norm = sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
    const double v0_sq   = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2];
    if(!(r0_norm > 1.0e-30) || !isfinite(v0_sq)) {return false;}
    if(fabs(dt) == 0.0) {
        for(int d = 0; d < 3; d++) {r1[d] = r0[d]; v1[d] = v0[d];}
        return true;
    }

    const double eps = 0.5 * v0_sq - gm / r0_norm;
    if(!(eps < -1.0e-12 * gm / r0_norm)) {return false;} /* bound elliptic orbits only */

    const double a      = -0.5 * gm / eps;
    const double n_mean = sqrt(gm / (a * a * a));
    const double rv0    = r0[0]*v0[0] + r0[1]*v0[1] + r0[2]*v0[2];
    const double sigma0 = rv0 / sqrt(gm * a);      /* = e * sin(E0) */
    const double c0     = 1.0 - r0_norm / a;       /* = e * cos(E0) */

    /* Reduce dM = n * dt modulo 2*pi cleanly into [-pi, pi] to preserve phase precision. */
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double PI_VAL = 3.1415926535897932384626433832795;
    double dM = fmod(n_mean * dt, TWO_PI);
    if(dM >  PI_VAL) {dM -= TWO_PI;}
    if(dM < -PI_VAL) {dM += TWO_PI;}

    /* Solve f(dE) = dE + sigma0*(1 - cos dE) - c0*sin dE - dM = 0.
     * Note f'(dE) = 1 + sigma0*sin dE - c0*cos dE = r(dE)/a > 0 everywhere (strictly monotone!). */
    double lo = -TWO_PI, hi = TWO_PI;
    double dE = dM;
    for(int it = 0; it < 32; it++) {
        const double s = sin(dE);
        const double c = cos(dE);
        const double one_m_c = 2.0 * sin(0.5 * dE) * sin(0.5 * dE); /* cancellation-free 1 - cos(dE) */
        const double f  = dE + sigma0 * one_m_c - c0 * s - dM;
        const double fp = 1.0 + sigma0 * s - c0 * c;
        if(f < 0.0) {lo = dE;} else {hi = dE;}
        if(fabs(f) < 1.0e-14) {break;}
        double dE_new = (fp > 1.0e-14) ? (dE - f / fp) : (0.5 * (lo + hi));
        if(!(dE_new > lo && dE_new < hi)) {dE_new = 0.5 * (lo + hi);}
        dE = dE_new;
    }

    const double s_dE    = sin(dE);
    const double one_m_c = 2.0 * sin(0.5 * dE) * sin(0.5 * dE);
    const double r1_norm = a * (1.0 + sigma0 * s_dE - c0 * (1.0 - one_m_c));
    if(!(r1_norm > 1.0e-30) || !isfinite(r1_norm)) {return false;}

    /* Cancellation-free Lagrange coefficients:
     * f    = 1 - (a / r0) * (1 - cos dE)
     * g    = (dM / n) - (a^(3/2)/sqrt(gm)) * (dE - sin dE)  [using reduced dM/n = (dE + sigma0*(1-cos dE) - c0*sin dE)/n]
     *      = (1 / n) * (sigma0*(1 - cos dE) + (1 - c0)*sin dE)
     * fdot = -sqrt(gm * a) * sin(dE) / (r0 * r1)
     * gdot = 1 - (a / r1) * (1 - cos dE). */
    const double f_c  = 1.0 - (a / r0_norm) * one_m_c;
    const double g_c  = (sigma0 * one_m_c + (1.0 - c0) * s_dE) / n_mean;
    const double fd_c = -sqrt(gm * a) * s_dE / (r0_norm * r1_norm);
    const double gd_c = 1.0 - (a / r1_norm) * one_m_c;

    for(int d = 0; d < 3; d++) {
        r1[d] = f_c  * r0[d] + g_c  * v0[d];
        v1[d] = fd_c * r0[d] + gd_c * v0[d];
        if(!isfinite(r1[d]) || !isfinite(v1[d])) {return false;}
    }
    return true;
}

#ifdef ML_SUPERSTEP
/* ============================================================================
 * Engine 1 Operator Registration & Engine 2 Super-Step Spine (Phase 3.1a)
 * ============================================================================ */

namespace {
int g_ss_op_pot3d     = -1;
int g_ss_op_torus     = -1;
int g_ss_op_secular   = -1;
int g_ss_op_classical = -1;
int g_ss_region_ids[ML_SS_MAX_REGIONS] = {-1, -1, -1, -1};
int g_ss_modeb_active = 0;
}

void ml_superstep_set_params(int mode, int max_jump_bins)
{
    g_ml_superstep_mode_param     = (mode >= 0 && mode <= 3) ? mode : 0;
    g_ml_superstep_max_jump_param = (max_jump_bins >= 1 && max_jump_bins <= 30) ? max_jump_bins : ML_SS_MAX_JUMP_DEF;
}

int ml_superstep_get_mode(void)
{
    return g_ml_superstep_mode_param;
}

bool ml_superstep_register_operators(MPI_Comm comm)
{
    (void)comm;
    /* 1. ss_pot_3d: 3 -> 16 -> 16 -> 1 conservative potential residual (4 slots, 353 params). */
    MlOperatorSpec op_pot{};
    snprintf(op_pot.name, sizeof(op_pot.name), "ss_pot_3d");
    op_pot.n_slots = ML_SS_MAX_REGIONS;
    op_pot.topology_invariant = 1;
    op_pot.arch.in_dim = 3; op_pot.arch.raw_out_dim = 1;
    op_pot.arch.val_target_dim = 0; op_pot.arch.grad_target_dim = 3;
    op_pot.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op_pot.arch.n_layers = 3;
    op_pot.arch.layers[0] = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_pot.loss = {ML_LOSS_HUBER_REL, 0.25, 0.05, 0.0, 1.0};
    op_pot.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_pot.gate = {0.02, 0.05, 0.15, 2.0, 0.05};

    /* 2. ss_torus_map: 2 -> 16 -> 16 -> 10 monotone phase map + 64-double bundle aux (4 slots). */
    MlOperatorSpec op_tor{};
    snprintf(op_tor.name, sizeof(op_tor.name), "ss_torus_map");
    op_tor.n_slots = ML_SS_MAX_REGIONS;
    op_tor.topology_invariant = 1;
    op_tor.arch.in_dim = 2; op_tor.arch.raw_out_dim = 10;
    op_tor.arch.val_target_dim = 10; op_tor.arch.grad_target_dim = 0;
    op_tor.arch.head_kind = ML_HEAD_VECTOR;
    op_tor.arch.n_layers = 3;
    op_tor.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_tor.arch.layers[0] = {ML_LAYER_DENSE, 2,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[2] = {ML_LAYER_DENSE, 16, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_tor.loss = {ML_LOSS_HUBER_ABS, 0.05, 0.01, 1.0, 0.0};
    op_tor.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_tor.gate = {0.005, 0.02, 0.05, 2.0, 0.05};

    /* 3. ss_secular_3d: 8 -> 16 -> 16 -> 6 Cartesian secular rates (4 slots). */
    MlOperatorSpec op_sec{};
    snprintf(op_sec.name, sizeof(op_sec.name), "ss_secular_3d");
    op_sec.n_slots = ML_SS_MAX_REGIONS;
    op_sec.topology_invariant = 1;
    op_sec.arch.in_dim = 8; op_sec.arch.raw_out_dim = 6;
    op_sec.arch.val_target_dim = 6; op_sec.arch.grad_target_dim = 0;
    op_sec.arch.head_kind = ML_HEAD_VECTOR;
    op_sec.arch.n_layers = 3;
    op_sec.arch.layers[0] = {ML_LAYER_DENSE, 8,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[2] = {ML_LAYER_DENSE, 16,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_sec.loss = {ML_LOSS_HUBER_ABS, 0.05, 0.01, 1.0, 0.0};
    op_sec.opt  = {ML_OPT_ADAM, 0.01, 1.0e-5, 10.0};
    op_sec.gate = {0.02, 0.05, 0.15, 2.0, 0.05};

    /* 4. ss_classical_field: 1 -> 1 trivial identity carrying 64-double classical field aux (4 slots). */
    MlOperatorSpec op_cls{};
    snprintf(op_cls.name, sizeof(op_cls.name), "ss_classical_field");
    op_cls.n_slots = ML_SS_MAX_REGIONS;
    op_cls.topology_invariant = 1;
    op_cls.arch.in_dim = 1; op_cls.arch.raw_out_dim = 1;
    op_cls.arch.val_target_dim = 1; op_cls.arch.grad_target_dim = 0;
    op_cls.arch.head_kind = ML_HEAD_VECTOR;
    op_cls.arch.n_layers = 1;
    op_cls.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_cls.arch.layers[0] = {ML_LAYER_DENSE, 1, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_cls.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    op_cls.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
    op_cls.gate = {1.0, 2.0, 4.0, 0.0, 0.05};

    g_ss_op_pot3d     = ml_engine_register_operator(op_pot, false);
    g_ss_op_torus     = ml_engine_register_operator(op_tor, false);
    g_ss_op_secular   = ml_engine_register_operator(op_sec, false);
    g_ss_op_classical = ml_engine_register_operator(op_cls, false);
    return (g_ss_op_pot3d >= 0 && g_ss_op_torus >= 0 &&
            g_ss_op_secular >= 0 && g_ss_op_classical >= 0);
}

bool ml_superstep_register_deploy_regions(MPI_Comm comm)
{
    (void)comm;
    for(int r = 0; r < ML_SS_MAX_REGIONS; r++) {g_ss_region_ids[r] = -1;}
    return true;
}

void ml_superstep_preflight_bytes(long long *dev_bytes, long long *pin_bytes)
{
    if(dev_bytes) {*dev_bytes = 0;}
    if(pin_bytes) {*pin_bytes = 0;}
}

bool ml_superstep_is_modeb_active(void) {return g_ss_modeb_active != 0;}
bool ml_superstep_tree_source_excluded(int i) {(void)i; return false;}
bool ml_superstep_is_window_open(void) {return false;}
bool ml_superstep_is_inflight_member(int i) {(void)i; return false;}
bool ml_superstep_has_kick_suppression(int mode) {(void)mode; return false;}
bool ml_superstep_is_kick_suppressed(int i, int mode) {(void)i; (void)mode; return false;}
void ml_superstep_clear_closing_suppression(void) {}
void ml_superstep_prepare_and_vote(const int *native_bins, int n_act) {(void)native_bins; (void)n_act;}
int  ml_superstep_maybe_promote_bin(int i, int native_bin) {(void)i; (void)native_bin; return 0;}
void ml_superstep_arm_drift_after_opening_kick(void) {}
void ml_superstep_close_due_windows(void) {}
void ml_superstep_before_domain_decomp(uint64_t next_topo_epoch) {(void)next_topo_epoch;}
void ml_superstep_finalize(void) {}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_superstep_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    /* 1. Lossless 64-bit identity finite round-trip (including NaN-like bit patterns!) */
    {
        MlModelIdentity orig{};
        orig.generation     = 0x7FF80000DEADBEEFULL; /* NaN bit pattern if bit-cast as double! */
        orig.topology_epoch = 0xFFF0000012345678ULL; /* -Inf bit pattern if bit-cast! */
        orig.content_hash   = 0xFFFFFFFFFFFFFFFFULL;
        double enc[6] = {0};
        ml_ss_encode_identity(orig, enc);
        for(int i = 0; i < 6; i++) {if(!isfinite(enc[i])) {ok = 0;}}
        MlModelIdentity dec{};
        if(!ml_ss_decode_identity(enc, dec) ||
           dec.generation != orig.generation ||
           dec.topology_epoch != orig.topology_epoch ||
           dec.content_hash != orig.content_hash) {ok = 0;}
    }

    /* 2. Natural cubic spline + C^1 core splice + exact analytic global minimum over [0, R_cut] */
    {
        const double r_min = 0.01, r_max = 10.0, a_pl = 0.5;
        double knots[ML_SS_SPLINE_KNOTS];
        const double u0 = log(r_min), u1 = log(r_max);
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
            const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
            knots[k] = -1.0 / sqrt(r * r + a_pl * a_pl);
        }
        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build(r_min, r_max, knots, sp)) {ok = 0;}
        const double pmin = ml_ss_spline_global_min(sp, 5.0);
        for(int j = 0; j <= 200; j++) {
            const double r = 5.0 * (double)j / 200.0;
            double p = 0, dp = 0, d2p = 0;
            ml_ss_spline_eval_d012(sp, r, p, dp, d2p);
            if(p < pmin - 1.0e-12) {ok = 0;}
        }
        /* Verify C^1 continuity across r_min */
        double pl, dpl, d2pl, pr, dpr, d2pr;
        ml_ss_spline_eval_d012(sp, r_min * (1.0 - 1.0e-12), pl, dpl, d2pl);
        ml_ss_spline_eval_d012(sp, r_min, pr, dpr, d2pr);
        if(fabs(pl - pr) > 1.0e-10 || fabs(dpl - dpr) > 1.0e-8) {ok = 0;}
    }

    /* 3. Exact 3D Kepler propagator: exact circular (e=0), near-circular (e=5e-5, 1e-4, 2e-4), and e=0.85 over 10^4 orbits! */
    {
        const double eccs[5] = {0.0, 5.0e-5, 1.0e-4, 2.0e-4, 0.85};
        const double gm = 1.0;
        for(int ie = 0; ie < 5; ie++) {
            const double e = eccs[ie];
            const double a = 0.25;
            const double rp = a * (1.0 - e);
            const double vp = sqrt(gm * (1.0 + e) / (a * (1.0 - e)));
            const double r0[3] = {rp, 0.0, 0.0};
            const double v0[3] = {0.0, vp * 0.8, vp * 0.6};
            const double T_orb = 6.283185307179586476925286766559 * sqrt(a * a * a / gm);
            const double dt = 10000.0 * T_orb; /* 10,000 exact orbits -> returns to exact (r0, v0)! */
            double r1[3], v1[3];
            if(!ml_ss_kepler_propagate_3d(gm, r0, v0, dt, r1, v1)) {ok = 0;}
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) - gm / rp;
            const double r1n = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2]);
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) - gm / r1n;
            const double dE = fabs(E1 - E0) / fabs(E0);
            const double dr = sqrt((r1[0]-r0[0])*(r1[0]-r0[0]) + (r1[1]-r0[1])*(r1[1]-r0[1]) + (r1[2]-r0[2])*(r1[2]-r0[2])) / rp;
            if(!(dE < 1.0e-12) || !(dr < 1.0e-10)) {ok = 0;}
        }
    }

    /* 4. Operator registration (16 slots + dense-aux 64) & companion-identity rotation veto in Engine 2! */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        if(!ml_superstep_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}
        const uint64_t topo1 = ml_engine_pack_topology_epoch(1, 0);

        auto pub_op = [&](int op_id, int slot_id, uint64_t tok, uint64_t pgen, const double *aux_p) -> bool {
            MlOperatorSpec sp{};
            if(!ml_engine_get_operator_spec(op_id, sp)) {return false;}
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 10.0; mm.topology_epoch = topo1;
            const int max_in = (int)(sizeof(mm.in_min) / sizeof(mm.in_min[0]));
            for(int d = 0; d < sp.arch.in_dim && d < max_in; d++) {mm.in_min[d] = -10.0; mm.in_max[d] = 10.0;}
            for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
            std::vector<double> par(sp.arch.n_params, 0.01 * (double)tok);
            int st_ok = 1;
            if(!ml_engine_set_slot_owner(op_id, slot_id, 0)) {st_ok = 0;}
            if(st_ok && rank == 0) {
                if(!ml_engine_stage_publish_candidate(op_id, slot_id, tok, pgen, topo1, mm,
                                                      aux_p, par.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
            }
            int st_all = 0;
            MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
            return st_all != 0 && ml_engine_collective_publish(comm, topo1) == 1;
        };

        /* Publish companions ss_pot_3d (gen1) & ss_secular_3d (gen1), encode their identities in ss_torus_map aux[0..11] */
        if(!pub_op(g_ss_op_pot3d, 0, 1ULL, 0ULL, nullptr)) {ok = 0;}
        if(!pub_op(g_ss_op_secular, 0, 2ULL, 0ULL, nullptr)) {ok = 0;}
        MlModelIdentity id_pot1{}, id_sec1{};
        if(!ml_engine_get_published_identity(g_ss_op_pot3d, 0, id_pot1) ||
           !ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec1)) {ok = 0;}
        double tor_aux[ML_SS_USER_AUX_COUNT] = {0.0};
        ml_ss_encode_identity(id_pot1, &tor_aux[0]);
        ml_ss_encode_identity(id_sec1, &tor_aux[6]);
        if(!pub_op(g_ss_op_torus, 0, 3ULL, 0ULL, tor_aux)) {ok = 0;}

        /* Register minimal companion-pinning adapter on ss_torus_map slot 0 */
        struct CompCtx {
            int op_pot, op_sec;
            double x[2] = {1.0, 2.0};
        } cctx{g_ss_op_pot3d, g_ss_op_secular};
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.default_multi_step = 1;
        MlDeployAdapter ad{};
        ad.user_ctx = &cctx;
        ad.capture_snapshot = [](void *v, const MlParticleKey *, int n, void *b, size_t cap, size_t *ob, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            memcpy(b, c->x, need); *ob = need; return true;
        };
        ad.propose_into_scratch = [](void *v, const MlModelLease &lease, const MlParticleKey *, int n,
                                     double, int, void *b, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(!lease.active || !lease.host_aux || lease.arch.n_aux < 12u || need > cap) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            MlModelIdentity exp_pot{}, exp_sec{};
            if(!ml_ss_decode_identity(&lease.host_aux[0], exp_pot) ||
               !ml_ss_decode_identity(&lease.host_aux[6], exp_sec)) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            MlModelLease lpot{}, lsec{};
            const bool p_ok = ml_engine_acquire_lease_pinned_raw(c->op_pot, 0, nullptr, exp_pot, lpot, true);
            const bool s_ok = p_ok && ml_engine_acquire_lease_pinned_raw(c->op_sec, 0, nullptr, exp_sec, lsec, true);
            if(s_ok) { (void)ml_engine_release_lease_raw(lsec, nullptr); }
            if(p_ok) { (void)ml_engine_release_lease_raw(lpot, nullptr); }
            if(!p_ok || !s_ok) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            memcpy(b, c->x, need);
            rep.valid = 1; rep.scratch_bytes_used = need; rep.eval_ms = 0.01;
            return true;
        };
        ad.apply_scratch = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};
        ad.restore_snapshot = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};

        const int rid = ml_deploy_register_region("ss_comp_test", g_ss_op_torus, 0, pol, ad);
        MlParticleKey k0{(uint64_t)(900 + rank), 0ULL, 0ULL};
        if(rid != 0 || !ml_deploy_finalize_registry(comm) || !ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        /* Shadow succeeds while companion ss_pot_3d is at gen 1 */
        if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        /* Rotate companion ss_pot_3d to gen 2 -> live deploy proposal MUST veto with ML_DEPLOY_VETO_LEASE! */
        if(!pub_op(g_ss_op_pot3d, 0, 4ULL, 1ULL, nullptr)) {ok = 0;}
        uint64_t gveto = 0;
        (void)ml_deploy_begin_window_raw(rid, 77ULL, &k0, 1, 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(rid);
        const MlDeployVoteOutcome vo = ml_deploy_global_vote(comm, rid, &gveto);
        if(vo != ML_DEPLOY_VOTE_REJECTED || (gveto & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        /* Also test companion rotation during SHADOW_VERIFY (new torus bundle pointing to stale pot gen 1 -> VETO_LEASE)! */
        if(!pub_op(g_ss_op_torus, 0, 5ULL, 1ULL, tor_aux)) {ok = 0;}
        if(!ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        MlDeployRegionStatus st{};
        if(!ml_deploy_get_region_status(rid, st) || (st.last_veto_mask & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {printf("ML_SUPERSTEP_CORE_UNIT ok=%d\n", all_ok); fflush(stdout);}
    return all_ok == 1;
}
#endif
#endif /* ML_SUPERSTEP */
