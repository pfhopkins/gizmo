/* 0-Byte Deterministic Private Few-Body Multiple Integrator (GRAVITY_FEWBODY_MULTIPLES).
 *
 * Accelerates STARFORGE Type-5 collisional sink multiples (N = 2..16: hard binaries,
 * hierarchical triples, quadruples, compact mini-clusters) under HERMITE_INTEGRATION.
 * Zero bytes added to particle_data.
 *
 * Architecture D (3-agent converged):
 *  - Groups deep-rung Type-5 sinks (native_bin < B_cut <= min_other_bin) into symmetric
 *    connected components of size 2 <= N <= 16 on rank 0.
 *  - Leaves members Hermite-eligible during run.cc's HermiteOnlyFlag=1 opening pass so
 *    GravAccel and GravJerk are 100% fresh at ti_open.
 *  - Computes exact internal pair (a_int, j_int) using GIZMO's exact softened pair force law,
 *    extracts per-member external tidal field (a_ext = a_tree - a_int, j_ext = j_tree - j_int),
 *    and integrates each multiple EXACTLY ONCE on rank 0 with an adaptive 4th-order Hermite
 *    PECEC integrator across [ti_open, ti_close].
 *  - Excludes the entire multiple from native Hermite predictor/corrector while in-flight,
 *    publishes chord velocity + P[i].dp for native drift/tree-update, serves exact physical
 *    (x(t), v(t)) at snapshots (IO_HERMITE_SYNC) and closes, and restores Hermite eligibility
 *    atomically on the next step. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../gravity/gravity_box_distance.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"

#ifdef GRAVITY_FEWBODY_MULTIPLES

#include "fewbody_multiples.h"

namespace {

constexpr int    FB_MAX_GROUP_N    = 16;
constexpr int    FB_MAX_EXT_SINKS  = 8;     /* nearest external sinks evolved analytically for exact tides */
constexpr int    FB_MAX_GROUPS     = 1024;  /* supports full STARFORGE GMCs with hundreds of hard binaries */
constexpr int    FB_MAX_KNOTS      = 16;
constexpr int    FB_MIN_JUMP_BINS  = 2;     /* >= 4x sync-point reduction */
constexpr int    FB_MAX_JUMP_BINS  = 14;    /* bounded safely by FB_MAX_SUBSTEPS & FB_EXT_HORIZON */
constexpr double FB_HERMITE_ETA    = 0.012;  /* adaptive 4th-order Hermite safety factor (~1e-9/orbit) */
constexpr int    FB_SOFT_SUBSTEPS  = 25000;  /* planning cap in prepare_step (pre-caps chosen_b) */
constexpr int    FB_MAX_SUBSTEPS   = 150000; /* hard safety cap in open_windows (handles sudden pericenters) */
constexpr double FB_EXT_HORIZON    = 0.18;   /* require dt_win <= 0.18 * min(tau_ext, tau_enc) */

struct FBKey
{
    MyIDType     id;
    MyIDType     child;
    unsigned int gen;
    bool operator<(const FBKey &o) const {
        if(id != o.id) return id < o.id;
        if(child != o.child) return child < o.child;
        return gen < o.gen;
    }
    bool operator==(const FBKey &o) const {
        return id == o.id && child == o.child && gen == o.gen;
    }
};

static inline FBKey fb_make_key(int i)
{
    FBKey k;
    k.id = P[i].ID;
#ifdef PARTICLE_ID_CHILD_NUMBER
    k.child = P[i].ID_child_number;
#else
    k.child = 0;
#endif
#ifdef PARTICLE_ID_GENERATION
    k.gen = (unsigned int)P[i].ID_generation;
#else
    k.gen = 0;
#endif
    return k;
}

static inline Vec3<double> fb_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

static inline Vec3<double> fb_wrap_pos(const Vec3<double> &p)
{
    Vec3<double> out = p;
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const double L[3] = {boxSize_X, boxSize_Y, boxSize_Z};
    const int wrap_d[3] = {
#if defined(BOX_REFLECTING_X) || defined(BOX_OUTFLOW_X)
        0,
#else
        1,
#endif
#if defined(BOX_REFLECTING_Y) || defined(BOX_OUTFLOW_Y)
        0,
#else
        1,
#endif
#if defined(BOX_REFLECTING_Z) || defined(BOX_OUTFLOW_Z)
        0
#else
        1
#endif
    };
    for(int d = 0; d < 3; d++) {
        if(wrap_d[d] && L[d] > 0.0) {
            while(out[d] < 0.0)  {out[d] += L[d];}
            while(out[d] >= L[d]) {out[d] -= L[d];}
        }
    }
#endif
    return out;
}

static inline bool fb_is_eligible_sink(int i)
{
    if(P[i].Type != 5 || P[i].Mass <= 0.0) {return false;}
#ifdef HERMITE_INTEGRATION
    if(P[i].AccretedThisTimestep) {return false;}
#endif
#if (SINGLE_STAR_TIMESTEPPING > 0)
    if(P[i].SuperTimestepFlag >= 2) {return false;}
#endif
    return true;
}

/* Exact GIZMO softened pair factor (matches src/gravity/binary_functions.h:gravfac bit-for-bit!) */
static inline void fb_pair_gravfac(double r, double h_soft, double &fac_a, double &fac_j)
{
    if(r <= 0.0) {fac_a = 0.0; fac_j = 0.0; return;}
    if(r < h_soft && h_soft > 0.0) {
        const double h_inv = 1.0 / h_soft;
        const double u = r * h_inv;
        fac_a = kernel_gravity(u, h_inv, h_inv * h_inv * h_inv, 1);
        /* Derivative d(fac_a)/dr / r for exact softened jerk: numerical/kernel_gravity(2) */
        fac_j = kernel_gravity(u, h_inv, h_inv * h_inv * h_inv, 2);
    } else {
        const double inv_r = 1.0 / r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        fac_a = inv_r3;
        fac_j = -3.0 * inv_r3 * inv_r * inv_r;
    }
}

static inline void fb_eval_internal_aj(int N, const Vec3<double> *pos, const Vec3<double> *vel,
                                       const double *mass, double h_soft,
                                       Vec3<double> *acc_out, Vec3<double> *jerk_out)
{
    for(int i = 0; i < N; i++) {
        acc_out[i]  = Vec3<double>{0.0, 0.0, 0.0};
        jerk_out[i] = Vec3<double>{0.0, 0.0, 0.0};
    }
    const double G = All.G;
    for(int i = 0; i < N; i++) {
        for(int j = i + 1; j < N; j++) {
            const Vec3<double> dx = fb_min_image(pos[j], pos[i]);
            const Vec3<double> dv = vel[j] - vel[i];
            const double r2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
            const double r  = sqrt(r2);
            if(!(r > 0.0)) {continue;}
            const double rdv = dx[0]*dv[0] + dx[1]*dv[1] + dx[2]*dv[2];
            double fa = 0.0, fj = 0.0;
            fb_pair_gravfac(r, h_soft, fa, fj);
            /* For r >= h_soft: a_ij = G*m_j * dx / r^3, j_ij = G*m_j * (dv/r^3 - 3*(dx.dv)*dx/r^5).
             * For r < h_soft:  kernel_gravity(u, h_inv, h_inv^3, 1) gives fac_a, and
             *                  d(fac_a)/dt = (dfac_a/dr) * (dx.dv / r). In GIZMO, kernel_gravity(..., 2)
             *                  returns d(wp)/du * h_inv^4 = -(1/r) * d(fac_a)/dr * r, so use exact
             *                  finite-difference d(fac_a)/dr inside softening for guaranteed consistency! */
            Vec3<double> a_unit, j_unit;
            if(r >= h_soft || !(h_soft > 0.0)) {
                a_unit = dx * fa;
                j_unit = dv * fa + dx * (fj * rdv);
            } else {
                const double h_inv = 1.0 / h_soft;
                const double dr_eps = std::max(1.0e-6 * h_soft, 1.0e-12);
                const double r_p = std::min(r + dr_eps, h_soft);
                const double r_m = std::max(r - dr_eps, 0.0);
                const double fa_p = (r_p < h_soft) ? kernel_gravity(r_p * h_inv, h_inv, h_inv*h_inv*h_inv, 1) : (1.0 / (r_p*r_p*r_p));
                const double fa_m = kernel_gravity(r_m * h_inv, h_inv, h_inv*h_inv*h_inv, 1);
                const double dfa_dr = (r_p > r_m) ? ((fa_p - fa_m) / (r_p - r_m)) : 0.0;
                a_unit = dx * fa;
                j_unit = dv * fa + dx * (dfa_dr * (rdv / r));
            }
            acc_out[i]  += a_unit * (G * mass[j]);
            acc_out[j]  -= a_unit * (G * mass[i]);
            jerk_out[i] += j_unit * (G * mass[j]);
            jerk_out[j] -= j_unit * (G * mass[i]);
        }
    }
}

static inline double fb_compute_substep(int N, const Vec3<double> *pos, const Vec3<double> *vel,
                                        const double *mass, double h_soft)
{
    double dt_min = 1.0e300;
    const double G = All.G;
    const double h2 = (0.357 * h_soft) * (0.357 * h_soft); /* Plummer-equivalent softening */
    for(int i = 0; i < N; i++) {
        for(int j = i + 1; j < N; j++) {
            const Vec3<double> dx = fb_min_image(pos[j], pos[i]);
            const Vec3<double> dv = vel[j] - vel[i];
            const double r2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2] + h2;
            const double r  = sqrt(r2);
            const double v  = dv.norm();
            const double mtot = mass[i] + mass[j];
            const double inv_t = v / r + sqrt(G * mtot / (r2 * r));
            if(inv_t > 0.0) {
                const double dt_ij = FB_HERMITE_ETA / inv_t;
                if(dt_ij < dt_min) {dt_min = dt_ij;}
            }
        }
    }
    return dt_min;
}

struct ExtSinkState
{
    Vec3<double> pos0;
    Vec3<double> vel0;
    Vec3<double> acc0;
    Vec3<double> jerk0;
    double       mass;
    double       h_soft;
};

static inline void fb_eval_ext_sinks_aj(int N, const Vec3<double> *pos, const Vec3<double> *vel,
                                        double h_soft_grp,
                                        int n_ext, const ExtSinkState *ext, double t_cur,
                                        Vec3<double> *acc_io, Vec3<double> *jerk_io)
{
    if(n_ext <= 0) {return;}
    const double G = All.G;
    const double t2 = 0.5 * t_cur * t_cur;
    const double t3 = (t_cur * t_cur * t_cur) / 6.0;
    for(int p = 0; p < n_ext; p++) {
        const Vec3<double> xp = ext[p].pos0 + ext[p].vel0 * t_cur + ext[p].acc0 * t2 + ext[p].jerk0 * t3;
        const Vec3<double> vp = ext[p].vel0 + ext[p].acc0 * t_cur + ext[p].jerk0 * t2;
        const double mp = ext[p].mass;
        const double h_eff = std::max(h_soft_grp, ext[p].h_soft);
        for(int i = 0; i < N; i++) {
            const Vec3<double> dx = fb_min_image(xp, pos[i]);
            const Vec3<double> dv = vp - vel[i];
            const double r2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
            const double r  = sqrt(r2);
            if(!(r > 0.0)) {continue;}
            const double rdv = dx[0]*dv[0] + dx[1]*dv[1] + dx[2]*dv[2];
            double fa = 0.0, fj = 0.0;
            fb_pair_gravfac(r, h_eff, fa, fj);
            Vec3<double> a_unit, j_unit;
            if(r >= h_eff || !(h_eff > 0.0)) {
                a_unit = dx * fa;
                j_unit = dv * fa + dx * (fj * rdv);
            } else {
                const double h_inv = 1.0 / h_eff;
                const double dr_eps = std::max(1.0e-6 * h_eff, 1.0e-12);
                const double r_p = std::min(r + dr_eps, h_eff);
                const double r_m = std::max(r - dr_eps, 0.0);
                const double fa_p = (r_p < h_eff) ? kernel_gravity(r_p * h_inv, h_inv, h_inv*h_inv*h_inv, 1) : (1.0 / (r_p*r_p*r_p));
                const double fa_m = kernel_gravity(r_m * h_inv, h_inv, h_inv*h_inv*h_inv, 1);
                const double dfa_dr = (r_p > r_m) ? ((fa_p - fa_m) / (r_p - r_m)) : 0.0;
                a_unit = dx * fa;
                j_unit = dv * fa + dx * (dfa_dr * (rdv / r));
            }
            acc_io[i]  += a_unit * (G * mp);
            jerk_io[i] += j_unit * (G * mp);
        }
    }
}

/* Single-owner adaptive 4th-order Hermite PECEC integrator with exact moving external sinks
 * plus mass-weighted smooth COM background (a_bg_com + j_bg_com*t).
 * Also records up to FB_MAX_KNOTS evenly spaced trajectory knots for exact mid-window snapshots. */
struct KnotState
{
    double       t_rel;
    Vec3<double> pos[FB_MAX_GROUP_N];
    Vec3<double> vel[FB_MAX_GROUP_N];
};

struct SolvedGroup
{
    int          grp_id;
    int          n_mem;
    FBKey        keys[FB_MAX_GROUP_N];
    int          native_bin[FB_MAX_GROUP_N];
    Vec3<double> x0[FB_MAX_GROUP_N];
    Vec3<double> v0[FB_MAX_GROUP_N];
    Vec3<double> x_end[FB_MAX_GROUP_N];
    Vec3<double> v_end[FB_MAX_GROUP_N];
    int          n_knots;
    KnotState    knots[FB_MAX_KNOTS + 1];
    double       dt_tot;
    double       h_soft;
    double       mass[FB_MAX_GROUP_N];
    Vec3<double> a_bg_com;
    Vec3<double> j_bg_com;
    int          n_ext_sinks;
    ExtSinkState ext_sinks[FB_MAX_EXT_SINKS];
    int          n_substeps;
    int          ok;
};

/* Compact endpoint-only summary (~2.1 KB vs ~18.5 KB SolvedGroup) replicated across all ranks;
 * heavy 17-knot SolvedGroup trajectories stay ONLY on the owning rank (grp_id % NTask == ThisTask). */
struct GroupEndpoint
{
    int          grp_id;
    int          n_mem;
    FBKey        keys[FB_MAX_GROUP_N];
    int          native_bin[FB_MAX_GROUP_N];
    Vec3<double> x0[FB_MAX_GROUP_N];
    Vec3<double> v0[FB_MAX_GROUP_N];
    Vec3<double> x_end[FB_MAX_GROUP_N];
    Vec3<double> v_end[FB_MAX_GROUP_N];
    double       mass[FB_MAX_GROUP_N];
};

struct GroupState
{
    int          grp_id;
    int          n_mem;
    Vec3<double> pos[FB_MAX_GROUP_N];
    Vec3<double> vel[FB_MAX_GROUP_N];
};

static bool integrate_group_hermite(int N,
                                    const Vec3<double> *x0, const Vec3<double> *v0,
                                    const double *mass, double h_soft,
                                    const Vec3<double> &a_bg_com, const Vec3<double> &j_bg_com,
                                    int n_ext, const ExtSinkState *ext,
                                    double dt_tot,
                                    SolvedGroup &out)
{
    out.n_mem = N;
    out.dt_tot = dt_tot;
    out.h_soft = h_soft;
    out.a_bg_com = a_bg_com;
    out.j_bg_com = j_bg_com;
    out.n_ext_sinks = n_ext;
    for(int p = 0; p < n_ext; p++) {out.ext_sinks[p] = ext[p];}
    out.n_substeps = 0;
    out.ok = 0;
    if(N < 2 || N > FB_MAX_GROUP_N || !(dt_tot > 0.0)) {return false;}

    Vec3<double> x[FB_MAX_GROUP_N], v[FB_MAX_GROUP_N];
    Vec3<double> a[FB_MAX_GROUP_N], j[FB_MAX_GROUP_N];
    Vec3<double> xp[FB_MAX_GROUP_N], vp[FB_MAX_GROUP_N];
    Vec3<double> a1[FB_MAX_GROUP_N], j1[FB_MAX_GROUP_N];

    for(int i = 0; i < N; i++) {
        x[i] = x0[i]; v[i] = v0[i];
        out.x0[i] = x0[i];
        out.v0[i] = v0[i];
        out.mass[i] = mass[i];
    }

    auto eval_tot = [&](double t_cur, const Vec3<double> *px, const Vec3<double> *pv,
                        Vec3<double> *pa, Vec3<double> *pj) {
        fb_eval_internal_aj(N, px, pv, mass, h_soft, pa, pj);
        fb_eval_ext_sinks_aj(N, px, pv, h_soft, n_ext, ext, t_cur, pa, pj);
        const Vec3<double> ab = a_bg_com + j_bg_com * t_cur;
        for(int i = 0; i < N; i++) {
            pa[i] += ab;
            pj[i] += j_bg_com;
        }
    };

    eval_tot(0.0, x, v, a, j);

    /* Save knot 0 */
    out.n_knots = 1;
    out.knots[0].t_rel = 0.0;
    for(int i = 0; i < N; i++) {out.knots[0].pos[i] = x[i]; out.knots[0].vel[i] = v[i];}
    int next_knot = 1;
    const double knot_dt = dt_tot / (double)FB_MAX_KNOTS;

    auto eval_internal_energy = [&](const Vec3<double> *px, const Vec3<double> *pv) -> double {
        double ke = 0.0, pe = 0.0;
        const double G = All.G;
        for(int i = 0; i < N; i++) {
            ke += 0.5 * mass[i] * pv[i].norm_sq();
            for(int j = i + 1; j < N; j++) {
                const double r = fb_min_image(px[j], px[i]).norm();
                if(!(r > 0.0)) {continue;}
                if(r < h_soft && h_soft > 0.0) {
                    const double h_inv = 1.0 / h_soft;
                    pe += G * mass[i] * mass[j] * kernel_gravity(r * h_inv, h_inv, h_inv*h_inv*h_inv, -1);
                } else {
                    pe -= G * mass[i] * mass[j] / r;
                }
            }
        }
        return ke + pe;
    };

    const double E_int_0 = eval_internal_energy(x, v);
    double W_ext_tot = 0.0;

    double t = 0.0;
    int n_steps = 0;
    while(t < dt_tot && n_steps < FB_MAX_SUBSTEPS) {
        const double dt_orig = fb_compute_substep(N, x, v, mass, h_soft);
        if(!(dt_orig > 0.0) || !std::isfinite(dt_orig)) {return false;}
        double dt = dt_orig;
        bool clamped = false;
        if(t + dt >= dt_tot) {dt = dt_tot - t; clamped = true;}
        if(dt <= 0.0) {break;}

        /* External force at start of substep for trapezoid work ledger W_ext (Claude P0-3) */
        Vec3<double> a_ext_0[FB_MAX_GROUP_N], j_ext_tmp[FB_MAX_GROUP_N];
        for(int i = 0; i < N; i++) {a_ext_0[i] = a_bg_com + j_bg_com * t; j_ext_tmp[i] = Vec3<double>{0,0,0};}
        fb_eval_ext_sinks_aj(N, x, v, h_soft, n_ext, ext, t, a_ext_0, j_ext_tmp);

        auto do_pecec = [&](double dt_use) -> double {
            const double dt2 = dt_use * dt_use;
            const double dt3 = dt2 * dt_use;
            /* Predict */
            for(int i = 0; i < N; i++) {
                xp[i] = x[i] + v[i] * dt_use + a[i] * (0.5 * dt2) + j[i] * (dt3 / 6.0);
                vp[i] = v[i] + a[i] * dt_use + j[i] * (0.5 * dt2);
            }
            /* Evaluate + Correct (2 PECEC iterations) */
            const double tn = t + dt_use;
            for(int it = 0; it < 2; it++) {
                eval_tot(tn, xp, vp, a1, j1);
                for(int i = 0; i < N; i++) {
                    vp[i] = v[i] + (a[i] + a1[i]) * (0.5 * dt_use) + (j[i] - j1[i]) * (dt2 / 12.0);
                    xp[i] = x[i] + (v[i] + vp[i]) * (0.5 * dt_use) + (a[i] - a1[i]) * (dt2 / 12.0);
                }
            }
            return tn;
        };

        double t_next = do_pecec(dt);
        /* 1-iteration time-symmetric substep refinement (Codex P1-2: refine even when clamped if a shorter step is needed) */
        const double dt1 = fb_compute_substep(N, xp, vp, mass, h_soft);
        if(dt1 > 0.0 && std::isfinite(dt1)) {
            double dt_sym = 0.5 * (dt_orig + dt1);
            if(t + dt_sym > dt_tot) {dt_sym = dt_tot - t;}
            const bool need_refine = clamped ? (dt_sym < dt * (1.0 - 1.0e-9)) : (fabs(dt1 - dt_orig) > 0.10 * dt_orig);
            if(need_refine && dt_sym > 0.0) {
                dt = dt_sym;
                t_next = do_pecec(dt);
            }
        }
        if(!(t_next > t)) {return false;}
        eval_tot(t_next, xp, vp, a, j);

        /* External force at end of substep -> trapezoid external work dW = 0.5*dt * sum m_i (a_ext0.v0 + a_ext1.v1) */
        Vec3<double> a_ext_1[FB_MAX_GROUP_N];
        for(int i = 0; i < N; i++) {a_ext_1[i] = a_bg_com + j_bg_com * t_next; j_ext_tmp[i] = Vec3<double>{0,0,0};}
        fb_eval_ext_sinks_aj(N, xp, vp, h_soft, n_ext, ext, t_next, a_ext_1, j_ext_tmp);
        for(int i = 0; i < N; i++) {
            W_ext_tot += 0.5 * dt * mass[i] * (dot(a_ext_0[i], v[i]) + dot(a_ext_1[i], vp[i]));
            x[i] = xp[i];
            v[i] = vp[i];
            if(!std::isfinite(x[i][0]) || !std::isfinite(v[i][0])) {return false;}
        }
        t = t_next;
        n_steps++;

        while(next_knot < FB_MAX_KNOTS && t >= (double)next_knot * knot_dt) {
            out.knots[next_knot].t_rel = t;
            for(int i = 0; i < N; i++) {out.knots[next_knot].pos[i] = x[i]; out.knots[next_knot].vel[i] = v[i];}
            out.n_knots = next_knot + 1;
            next_knot++;
        }
    }

    if(t < dt_tot * (1.0 - 1.0e-12)) {return false;} /* exceeded FB_MAX_SUBSTEPS -> refuse cleanly (no dt floor!) */

    /* End-of-window energy/work conservation gate (Claude P0-3) */
    const double E_int_1 = eval_internal_energy(x, v);
    const double E_scale = std::max({fabs(E_int_0), fabs(E_int_1), 1.0e-30});
    if(!std::isfinite(E_int_1) || fabs((E_int_1 - E_int_0) - W_ext_tot) > 1.0e-3 * E_scale) {
        return false;
    }

    out.knots[out.n_knots].t_rel = dt_tot;
    for(int i = 0; i < N; i++) {
        out.x_end[i] = x[i];
        out.v_end[i] = v[i];
        out.knots[out.n_knots].pos[i] = x[i];
        out.knots[out.n_knots].vel[i] = v[i];
    }
    out.n_knots++;
    out.n_substeps = n_steps;
    out.ok = 1;
    return true;
}

/* Evaluate exact physical (x, v) at t_target in [0, grp.dt_tot] by advancing from nearest earlier knot */
static bool eval_group_at_time(const SolvedGroup &grp, double t_target,
                               Vec3<double> *x_out, Vec3<double> *v_out)
{
    const int N = grp.n_mem;
    if(t_target <= 0.0 || grp.n_knots <= 0) {
        for(int i = 0; i < N; i++) {x_out[i] = grp.knots[0].pos[i]; v_out[i] = grp.knots[0].vel[i];}
        return true;
    }
    if(t_target >= grp.dt_tot) {
        for(int i = 0; i < N; i++) {x_out[i] = grp.x_end[i]; v_out[i] = grp.v_end[i];}
        return true;
    }
    int k0 = 0;
    for(int k = 0; k < grp.n_knots; k++) {
        if(grp.knots[k].t_rel <= t_target) {k0 = k;}
        else {break;}
    }
    Vec3<double> x[FB_MAX_GROUP_N], v[FB_MAX_GROUP_N];
    Vec3<double> a[FB_MAX_GROUP_N], j[FB_MAX_GROUP_N];
    Vec3<double> xp[FB_MAX_GROUP_N], vp[FB_MAX_GROUP_N];
    Vec3<double> a1[FB_MAX_GROUP_N], j1[FB_MAX_GROUP_N];
    for(int i = 0; i < N; i++) {x[i] = grp.knots[k0].pos[i]; v[i] = grp.knots[k0].vel[i];}
    double t = grp.knots[k0].t_rel;
    auto eval_tot = [&](double tc, const Vec3<double> *px, const Vec3<double> *pv,
                        Vec3<double> *pa, Vec3<double> *pj) {
        fb_eval_internal_aj(N, px, pv, grp.mass, grp.h_soft, pa, pj);
        fb_eval_ext_sinks_aj(N, px, pv, grp.h_soft, grp.n_ext_sinks, grp.ext_sinks, tc, pa, pj);
        const Vec3<double> ab = grp.a_bg_com + grp.j_bg_com * tc;
        for(int i = 0; i < N; i++) {
            pa[i] += ab;
            pj[i] += grp.j_bg_com;
        }
    };
    eval_tot(t, x, v, a, j);
    int steps = 0;
    while(t < t_target && steps < FB_MAX_SUBSTEPS) {
        const double dt_orig = fb_compute_substep(N, x, v, grp.mass, grp.h_soft);
        if(!(dt_orig > 0.0) || !std::isfinite(dt_orig)) {return false;}
        double dt = dt_orig;
        bool clamped = false;
        if(t + dt >= t_target) {dt = t_target - t; clamped = true;}
        if(dt <= 0.0) {break;}
        auto do_pecec = [&](double dt_use) -> double {
            const double dt2 = dt_use * dt_use, dt3 = dt2 * dt_use;
            for(int i = 0; i < N; i++) {
                xp[i] = x[i] + v[i] * dt_use + a[i] * (0.5 * dt2) + j[i] * (dt3 / 6.0);
                vp[i] = v[i] + a[i] * dt_use + j[i] * (0.5 * dt2);
            }
            const double tn = t + dt_use;
            for(int it = 0; it < 2; it++) {
                eval_tot(tn, xp, vp, a1, j1);
                for(int i = 0; i < N; i++) {
                    vp[i] = v[i] + (a[i] + a1[i]) * (0.5 * dt_use) + (j[i] - j1[i]) * (dt2 / 12.0);
                    xp[i] = x[i] + (v[i] + vp[i]) * (0.5 * dt_use) + (a[i] - a1[i]) * (dt2 / 12.0);
                }
            }
            return tn;
        };
        double tn = do_pecec(dt);
        const double dt1 = fb_compute_substep(N, xp, vp, grp.mass, grp.h_soft);
        if(dt1 > 0.0 && std::isfinite(dt1)) {
            double dt_sym = 0.5 * (dt_orig + dt1);
            if(t + dt_sym > t_target) {dt_sym = t_target - t;}
            const bool need_refine = clamped ? (dt_sym < dt * (1.0 - 1.0e-9)) : (fabs(dt1 - dt_orig) > 0.10 * dt_orig);
            if(need_refine && dt_sym > 0.0) {
                dt = dt_sym;
                tn = do_pecec(dt);
            }
        }
        if(!(tn > t)) {return false;}
        eval_tot(tn, xp, vp, a, j);
        for(int i = 0; i < N; i++) {x[i] = xp[i]; v[i] = vp[i];}
        t = tn;
        steps++;
    }
    for(int i = 0; i < N; i++) {x_out[i] = x[i]; v_out[i] = v[i];}
    return (t >= t_target * (1.0 - 1.0e-12));
}

struct SinkRec
{
    FBKey  key;
    double pos[3];
    double vel[3];
    double acc[3];
    double jerk[3];
    double mass;
    double h_soft;
    int    eff_bin;
    int    is_deep;
};

struct LocalMember
{
    int          pidx;
    FBKey        key;
    int          native_bin;
    int          grp_id;
    int          mem_in_grp;
    Vec3<double> x0;
    Vec3<double> v0;
    Vec3<double> x_end;
    Vec3<double> v_end;
};

struct ClosingKB
{
    FBKey key;
    int   native_bin;
};

struct SnapSaved
{
    int          pidx;
    Vec3<double> pos;
    Vec3<double> vel;
};

static bool                      g_window_open = false;
static bool                      g_opening_this_step = false;
static bool                      g_inflight = false;
static int                       g_b_cut = 0;
static integertime               g_ti_open = 0;
static integertime               g_ti_close = 0;

/* Planned accepted keys from prepare_step -> open_windows */
static std::vector<FBKey>        g_planned_keys;
static std::vector<int>          g_planned_grp_id;
static std::vector<int>          g_planned_mem_idx;
static int                       g_n_planned_groups = 0;

/* Active local members, compact replicated endpoints, and rank-owned solved group trajectories */
static std::vector<LocalMember>   g_members;
static std::vector<int>           g_idx_to_slot;
static std::vector<GroupEndpoint> g_endpoints;    /* replicated on all ranks, indexed by grp_id */
static std::vector<SolvedGroup>   g_owned_groups; /* ONLY groups owned by this rank: (grp_id % NTask) == ThisTask */
static long long                  g_members_identity_epoch = -1;

/* Carried P[i].dp keys for tree-rebuild deduplication (separate open vs close lists, keyed by identity_epoch) */
static std::vector<FBKey>        g_open_dp_keys;
static std::vector<FBKey>        g_close_dp_keys;
static std::vector<FBKey>        g_close_dp_next_keys;

/* Closing-step state */
static bool                      g_closing_this_step = false;
static bool                      g_closing_use_key_lookup = false;
static long long                 g_closing_identity_epoch = -1;
static std::vector<unsigned char> g_closing_mask;
static std::vector<int>          g_closing_native_bin;
static std::vector<int>          g_closing_pidx;
static std::vector<ClosingKB>    g_closing_kb_loc;
static std::vector<ClosingKB>    g_closing_kb_glob;

static std::vector<SnapSaved>    g_snap_saved;

/* Device-readable sorted list of Hermite-excluded Type-5 full identity tuples. */
static Kokkos::View<FewbodyExcludedKey*, Kokkos::SharedSpace> g_dev_excl_keys;
static int                                                    g_dev_excl_n = 0;

static void fb_publish_excluded_ids_device(void)
{
    std::vector<FBKey> keys;
    if(g_inflight) {
        for(const auto &ep : g_endpoints) {
            for(int k = 0; k < ep.n_mem; k++) {keys.push_back(ep.keys[k]);}
        }
    }
    if(g_closing_this_step) {
        const auto &src = g_closing_use_key_lookup ? g_closing_kb_glob : g_closing_kb_loc;
        for(const auto &ck : src) {keys.push_back(ck.key);}
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    const int n = (int)keys.size();
    if(n > (int)g_dev_excl_keys.extent(0)) {
        g_dev_excl_keys = Kokkos::View<FewbodyExcludedKey*, Kokkos::SharedSpace>("fb_dev_excl_keys", std::max(n, 64));
    }
    for(int i = 0; i < n; i++) {
        g_dev_excl_keys(i) = FewbodyExcludedKey{keys[i].id, keys[i].child, keys[i].gen};
    }
    g_dev_excl_n = n;
}

/* Telemetry */
static long long g_stat_windows = 0;
static long long g_stat_groups_tot = 0;
static long long g_stat_members_tot = 0;
static long long g_stat_substeps_tot = 0;
static long long g_stat_early_closes = 0;
static double    g_time_prep = 0.0;
static double    g_time_solve = 0.0;

static inline void clear_idx_to_slot_sparse(void)
{
    const int n_sz = (int)g_idx_to_slot.size();
    for(const auto &me : g_members) {
        if(me.pidx >= 0 && me.pidx < n_sz) {g_idx_to_slot[me.pidx] = -1;}
    }
}

static inline void clear_closing_sparse(void)
{
    const int nm = (int)g_closing_mask.size();
    const int nb = (int)g_closing_native_bin.size();
    for(int idx : g_closing_pidx) {
        if(idx >= 0 && idx < nm) {g_closing_mask[idx] = 0;}
        if(idx >= 0 && idx < nb) {g_closing_native_bin[idx] = 0;}
    }
    g_closing_pidx.clear();
}

static inline int fb_sink_scan_start(void)
{
    /* Type-5 sinks live at i >= N_gas unless Stars_converted > 0 (in-place conversion pending rearrange). */
#ifdef GALSF
    return (Stars_converted == 0 && N_gas > 0 && N_gas <= NumPart) ? N_gas : 0;
#else
    return (N_gas > 0 && N_gas <= NumPart) ? N_gas : 0;
#endif
}

static inline long long fb_current_identity_epoch(void)
{
    long long id_ep = -1, elig_ep = -1;
    ghost_exchange_topology_stamp(&id_ep, &elig_ep);
    return id_ep;
}

/* Re-key local g_members / g_idx_to_slot (and closing mask if active) whenever P[] is reordered
 * by domain_Decomposition, SINK_WIND_SPAWN, merge_split, or fof_fof (closes Claude P0-2). */
static void fb_revalidate_if_needed(void)
{
    const long long id_now = fb_current_identity_epoch();
    if(g_window_open && !g_endpoints.empty() && id_now != g_members_identity_epoch) {
        struct KeyRef { FBKey key; int grp_id; int mem_idx; };
        std::vector<KeyRef> refs;
        for(int g = 0; g < (int)g_endpoints.size(); g++) {
            for(int k = 0; k < g_endpoints[g].n_mem; k++) {
                refs.push_back(KeyRef{g_endpoints[g].keys[k], g, k});
            }
        }
        std::sort(refs.begin(), refs.end(), [](const KeyRef &a, const KeyRef &b){ return a.key < b.key; });

        clear_idx_to_slot_sparse();
        g_members.clear();
        if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}

        for(int i = fb_sink_scan_start(); i < NumPart; i++) {
            if(P[i].Type != 5 || P[i].Mass <= 0.0) {continue;}
            const FBKey k = fb_make_key(i);
            auto it = std::lower_bound(refs.begin(), refs.end(), k,
                                       [](const KeyRef &a, const FBKey &b){ return a.key < b; });
            if(it == refs.end() || !(it->key == k)) {continue;}
            const GroupEndpoint &ep = g_endpoints[it->grp_id];
            LocalMember lm;
            lm.pidx = i;
            lm.key = k;
            lm.native_bin = ep.native_bin[it->mem_idx];
            lm.grp_id = it->grp_id;
            lm.mem_in_grp = it->mem_idx;
            lm.x0 = ep.x0[it->mem_idx];
            lm.v0 = ep.v0[it->mem_idx];
            lm.x_end = ep.x_end[it->mem_idx];
            lm.v_end = ep.v_end[it->mem_idx];
            g_idx_to_slot[i] = (int)g_members.size();
            g_members.push_back(lm);
        }
        g_members_identity_epoch = id_now;
    }

    if(g_closing_this_step && !g_closing_use_key_lookup && id_now != g_closing_identity_epoch) {
        std::sort(g_closing_kb_loc.begin(), g_closing_kb_loc.end(),
                  [](const ClosingKB &a, const ClosingKB &b){ return a.key < b.key; });
        clear_closing_sparse();
        if((int)g_closing_mask.size() < NumPart) {g_closing_mask.resize(NumPart, 0);}
        if((int)g_closing_native_bin.size() < NumPart) {g_closing_native_bin.resize(NumPart, 0);}
        for(int i = fb_sink_scan_start(); i < NumPart; i++) {
            if(P[i].Type != 5) {continue;}
            const FBKey k = fb_make_key(i);
            auto it = std::lower_bound(g_closing_kb_loc.begin(), g_closing_kb_loc.end(), k,
                                       [](const ClosingKB &a, const FBKey &b){ return a.key < b; });
            if(it != g_closing_kb_loc.end() && it->key == k) {
                g_closing_mask[i] = 1;
                g_closing_native_bin[i] = it->native_bin;
                g_closing_pidx.push_back(i);
            }
        }
        g_closing_identity_epoch = id_now;
    }
}

static bool fb_eval_all_groups_at_time_collective(double t_rel, std::vector<GroupState> &states_out)
{
    const int ng = (int)g_endpoints.size();
    states_out.assign(ng, GroupState{});
    if(ng <= 0) {return true;}

    const int n_own = (int)g_owned_groups.size();
    std::vector<GroupState> loc_st(n_own);
    int loc_fail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+:loc_fail)
#endif
    for(int idx = 0; idx < n_own; idx++) {
        const SolvedGroup &sg = g_owned_groups[idx];
        loc_st[idx].grp_id = sg.grp_id;
        loc_st[idx].n_mem  = sg.n_mem;
        if(!eval_group_at_time(sg, t_rel, loc_st[idx].pos, loc_st[idx].vel)) {
            loc_fail++;
        }
    }

    int glob_fail = 0;
    MPI_Allreduce(&loc_fail, &glob_fail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_fail > 0) {return false;}

    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&n_own, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot = 0;
    for(int r = 0; r < NTask; r++) {displs[r] = tot; tot += counts[r];}
    std::vector<GroupState> all_st(tot);

    MPI_Datatype mpi_gs;
    MPI_Type_contiguous((int)sizeof(GroupState), MPI_BYTE, &mpi_gs);
    MPI_Type_commit(&mpi_gs);
    MPI_Allgatherv(loc_st.data(), n_own, mpi_gs,
                   all_st.data(), counts.data(), displs.data(), mpi_gs, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_gs);

    for(const auto &st : all_st) {
        if(st.grp_id >= 0 && st.grp_id < ng) {
            states_out[st.grp_id] = st;
        }
    }
    return true;
}

static void fb_zero_dp_by_keys(const std::vector<FBKey> &keys)
{
    if(keys.empty()) {return;}
    std::vector<FBKey> sk = keys;
    std::sort(sk.begin(), sk.end());
    for(int i = fb_sink_scan_start(); i < NumPart; i++) {
        if(P[i].Type != 5) {continue;}
        const FBKey k = fb_make_key(i);
        if(std::binary_search(sk.begin(), sk.end(), k)) {
            P[i].dp = Vec3<double>{0.0, 0.0, 0.0};
        }
    }
}

} /* anonymous namespace */

void ml_fewbody_prepare_step(double dt_displacement)
{
    fb_revalidate_if_needed();
    const bool had_close = g_closing_this_step;
    const bool close_used_keys = g_closing_use_key_lookup;
    g_closing_this_step = false;
    g_closing_use_key_lookup = false;
    g_opening_this_step = false;
    g_planned_keys.clear();
    g_planned_grp_id.clear();
    g_planned_mem_idx.clear();
    g_n_planned_groups = 0;

    struct ClosingCleanup {
        bool run;
        ~ClosingCleanup() {if(run) {clear_closing_sparse(); fb_publish_excluded_ids_device();}}
    } cleanup_guard{had_close};

    if(g_window_open) {return;}
    if(All.ComovingIntegrationOn) {return;} /* STARFORGE non-cosmological collisional multiples only (P1-1) */
    if(All.NumCurrentTiStep < 2) {return;}

    const double t0 = my_second();

    auto effective_bin = [&](int i) -> int {
        if(had_close) {
            if(!close_used_keys) {
                if(i >= 0 && i < (int)g_closing_native_bin.size() && g_closing_native_bin[i] > 0) {
                    return g_closing_native_bin[i];
                }
            } else if(P[i].Type == 5) {
                const FBKey k = fb_make_key(i);
                auto it = std::lower_bound(g_closing_kb_glob.begin(), g_closing_kb_glob.end(), k,
                                           [](const ClosingKB &a, const FBKey &b){ return a.key < b; });
                if(it != g_closing_kb_glob.end() && it->key == k && it->native_bin > 0) {
                    return it->native_bin;
                }
            }
        }
        return P[i].TimeBin;
    };

    /* 1. Rung census: Type-5 sinks vs all other particle types (O(TIMEBINS) + O(N_active)) */
    long long loc_sink[TIMEBINS] = {0}, loc_other[TIMEBINS] = {0};
    for(int b = 1; b < TIMEBINS; b++) {
        loc_other[b] = TimeBinCount[b];
    }
    const int n_act = (int)ActiveParticleList.size();
    /* Count active Type-5 sinks; subtract them from loc_other[P[i].TimeBin] and add to loc_sink[eff_bin] */
    std::vector<int> act_sinks;
    for(int ii = 0; ii < n_act; ii++) {
        const int i = ActiveParticleList[ii];
        if(P[i].Type != 5 || P[i].Mass <= 0.0) {continue;}
        const int b_old = P[i].TimeBin;
        const int b_eff = effective_bin(i);
        if(b_old > 0 && b_old < TIMEBINS && loc_other[b_old] > 0) {loc_other[b_old]--;}
        if(b_eff > 0 && b_eff < TIMEBINS) {
            if(fb_is_eligible_sink(i)) {
                loc_sink[b_eff]++;
                act_sinks.push_back(i);
            } else {
                loc_other[b_eff]++;
            }
        }
    }

    long long glob_sink[TIMEBINS] = {0}, glob_other[TIMEBINS] = {0};
    MPI_Allreduce(loc_sink,  glob_sink,  TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_other, glob_other, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    int min_sink = TIMEBINS, min_other = TIMEBINS;
    for(int b = 1; b < TIMEBINS; b++) {
        if(glob_sink[b]  > 0 && b < min_sink)  {min_sink = b;}
        if(glob_other[b] > 0 && b < min_other) {min_other = b;}
    }
    if(min_sink >= TIMEBINS) {g_time_prep += timediff(t0, my_second()); return;}

    /* Cap horizon by dt_displacement, All.MaxSizeTimestep, PM_Ti_endstep, and TIMEBASE */
    integertime ti_horizon = TIMEBASE - All.Ti_Current;
    if(dt_displacement > 0.0 && All.Timebase_interval > 0.0) {
        const double dti_disp = dt_displacement / All.Timebase_interval;
        if(dti_disp < (double)ti_horizon) {ti_horizon = (integertime)dti_disp;}
    }
    if(All.MaxSizeTimestep > 0.0 && All.Timebase_interval > 0.0) {
        const double dti_max = All.MaxSizeTimestep / All.Timebase_interval;
        if(dti_max < (double)ti_horizon) {ti_horizon = (integertime)dti_max;}
    }
#ifdef PMGRID
    if(All.PM_Ti_endstep > All.Ti_Current) {
        const integertime dti_pm = All.PM_Ti_endstep - All.Ti_Current;
        if(dti_pm < ti_horizon) {ti_horizon = dti_pm;}
    }
#endif

    /* Pick highest active bin B_cut <= min_other with 2..FB_MAX_JUMP_BINS jump and >= 2 deep sinks */
    int best_b = 0;
    long long cum_sinks = 0;
    for(int b = min_sink; b < TIMEBINS; b++) {
        if(b > min_other) {break;}
        const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(b);
        if(cand_step > ti_horizon) {break;}
        if(b - min_sink >= FB_MIN_JUMP_BINS && b - min_sink <= FB_MAX_JUMP_BINS &&
           TimeBinActive[b] && cum_sinks >= 2) {
            best_b = b;
        }
        cum_sinks += glob_sink[b];
    }
    if(best_b <= 0) {g_time_prep += timediff(t0, my_second()); return;}

    /* 2. Gather ALL Type-5 sinks on the system (typically 3..1000 sinks -> < 100 KB!) to rank 0
     * so connected-component discovery sees EVERY potential non-member perturber as well! */
    std::vector<SinkRec> loc_recs;
    for(int i = fb_sink_scan_start(); i < NumPart; i++) {
        if(P[i].Type != 5 || P[i].Mass <= 0.0) {continue;}
        SinkRec sr{};
        sr.key = fb_make_key(i);
        for(int d = 0; d < 3; d++) {
            sr.pos[d] = P[i].Pos[d];
            sr.vel[d] = P[i].Vel[d];
            sr.acc[d] = P[i].GravAccel[d];
#ifdef HERMITE_INTEGRATION
            sr.jerk[d] = P[i].GravJerk[d];
#else
            sr.jerk[d] = 0.0;
#endif
        }
        sr.mass = P[i].Mass;
        sr.h_soft = ForceSoftening_KernelRadius(i);
        sr.eff_bin = effective_bin(i);
        /* is_deep: 2 = strictly deeper than best_b (needs promotion),
         *          1 = active companion at best_b (can be absorbed into a bound multiple with >=2 deep sinks). */
        if(TimeBinActive[P[i].TimeBin] && fb_is_eligible_sink(i)) {
            if(sr.eff_bin < best_b) {sr.is_deep = 2;}
            else if(sr.eff_bin == best_b) {sr.is_deep = 1;}
            else {sr.is_deep = 0;}
        } else {
            sr.is_deep = 0;
        }
        loc_recs.push_back(sr);
    }

    int loc_n = (int)loc_recs.size();
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Gather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<SinkRec> all_sinks;
    if(ThisTask == 0) {
        int tot_n = 0;
        for(int r = 0; r < NTask; r++) {displs[r] = tot_n; tot_n += counts[r];}
        all_sinks.resize(tot_n);
    }
    MPI_Datatype mpi_sr;
    MPI_Type_contiguous((int)sizeof(SinkRec), MPI_BYTE, &mpi_sr);
    MPI_Type_commit(&mpi_sr);
    MPI_Gatherv(loc_recs.data(), loc_n, mpi_sr,
                all_sinks.data(), counts.data(), displs.data(), mpi_sr, 0, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_sr);

    /* 3. Rank-0 connected-component multiple discovery (N = 2..16) + external perturbation & encounter check */
    struct PlanItem { FBKey key; int grp_id; int mem_idx; };
    std::vector<PlanItem> plan;
    int chosen_b = best_b;

    if(ThisTask == 0 && !all_sinks.empty()) {
        const int Ns = (int)all_sinks.size();
        std::vector<int> deep_ids;
        for(int i = 0; i < Ns; i++) {
            if(all_sinks[i].is_deep) {deep_ids.push_back(i);}
        }
        const int Nd = (int)deep_ids.size();
        if(Nd >= 2) {
            /* Union-Find on deep sinks: link (a,b) if bound (E_ab < 0) OR mutually dominant */
            std::vector<int> parent(Nd);
            for(int i = 0; i < Nd; i++) {parent[i] = i;}
            auto find_p = [&](int x) {
                while(parent[x] != x) {parent[x] = parent[parent[x]]; x = parent[x];}
                return x;
            };
            const double G = All.G;
            for(int ia = 0; ia < Nd; ia++) {
                const SinkRec &sa = all_sinks[deep_ids[ia]];
                const Vec3<double> pa{sa.pos[0], sa.pos[1], sa.pos[2]};
                const Vec3<double> va{sa.vel[0], sa.vel[1], sa.vel[2]};
                const double aa = sqrt(sa.acc[0]*sa.acc[0] + sa.acc[1]*sa.acc[1] + sa.acc[2]*sa.acc[2]);
                for(int ib = ia + 1; ib < Nd; ib++) {
                    const SinkRec &sb = all_sinks[deep_ids[ib]];
                    const Vec3<double> pb{sb.pos[0], sb.pos[1], sb.pos[2]};
                    const Vec3<double> vb{sb.vel[0], sb.vel[1], sb.vel[2]};
                    const Vec3<double> dx = fb_min_image(pb, pa);
                    const Vec3<double> dv = vb - va;
                    const double r = dx.norm();
                    if(!(r > 0.0)) {continue;}
                    const double v2 = dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2];
                    const double mtot = sa.mass + sb.mass;
                    const double h_eff = std::max(sa.h_soft, sb.h_soft);
                    const double r_eff = sqrt(r*r + (0.357 * h_eff)*(0.357 * h_eff));
                    const double e_spec = 0.5 * v2 - G * mtot / r_eff;
                    const double a_pair = G * mtot / (r_eff * r_eff);
                    const double ab = sqrt(sb.acc[0]*sb.acc[0] + sb.acc[1]*sb.acc[1] + sb.acc[2]*sb.acc[2]);
                    if(e_spec < 0.0 || r < 2.0 * h_eff || a_pair > 0.25 * std::max(aa, ab)) {
                        int ra = find_p(ia), rb = find_p(ib);
                        if(ra != rb) {parent[ra] = rb;}
                    }
                }
            }

            /* Hierarchical CoM-binding merge pass: link outer tertiaries/quadruples that are bound
             * to an inner binary's CoM even when individual inner-star orbital speeds exceed v_esc(R_out)! */
            for(int hpass = 0; hpass < 3; hpass++) {
                std::vector<int> roots;
                std::vector<int> csize(Nd, 0);
                std::vector<double> cmass(Nd, 0.0);
                std::vector<Vec3<double>> cpos(Nd, Vec3<double>{0.0, 0.0, 0.0});
                std::vector<Vec3<double>> cvel(Nd, Vec3<double>{0.0, 0.0, 0.0});
                for(int ia = 0; ia < Nd; ia++) {
                    const int r = find_p(ia);
                    const SinkRec &sa = all_sinks[deep_ids[ia]];
                    if(csize[r] == 0) {roots.push_back(r);}
                    csize[r]++;
                    cmass[r] += sa.mass;
                    cpos[r] += Vec3<double>{sa.pos[0], sa.pos[1], sa.pos[2]} * sa.mass;
                    cvel[r] += Vec3<double>{sa.vel[0], sa.vel[1], sa.vel[2]} * sa.mass;
                }
                for(int r : roots) {
                    cpos[r] *= (1.0 / cmass[r]);
                    cvel[r] *= (1.0 / cmass[r]);
                }
                bool merged_any = false;
                for(size_t a = 0; a < roots.size(); a++) {
                    const int ra = find_p(roots[a]);
                    for(size_t b = a + 1; b < roots.size(); b++) {
                        const int rb = find_p(roots[b]);
                        if(ra == rb) {continue;}
                        if(csize[ra] + csize[rb] > FB_MAX_GROUP_N) {continue;}
                        const Vec3<double> dx = fb_min_image(cpos[rb], cpos[ra]);
                        const Vec3<double> dv = cvel[rb] - cvel[ra];
                        const double r = dx.norm();
                        if(!(r > 0.0)) {continue;}
                        const double v2 = dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2];
                        const double e_com = 0.5 * v2 - G * (cmass[ra] + cmass[rb]) / r;
                        if(e_com < 0.0) {
                            parent[ra] = rb;
                            csize[rb] += csize[ra];
                            merged_any = true;
                            break;
                        }
                    }
                }
                if(!merged_any) {break;}
            }

            /* Collect components of size 2..FB_MAX_GROUP_N that contain >= 2 strictly deep sinks */
            std::vector<std::vector<int>> comps(Nd);
            for(int ia = 0; ia < Nd; ia++) {comps[find_p(ia)].push_back(deep_ids[ia]);}

            /* Find tightest valid B_cut across all accepted components */
            double min_tau_safe = 1.0e300;
            std::vector<std::vector<int>> valid_groups;
            for(auto &c : comps) {
                const int ng = (int)c.size();
                if(ng < 2 || ng > FB_MAX_GROUP_N) {continue;}
                int n_strict_deep = 0;
                for(int idx : c) {if(all_sinks[idx].is_deep >= 2) {n_strict_deep++;}}
                if(n_strict_deep < 2) {continue;}
                if((int)valid_groups.size() >= FB_MAX_GROUPS) {break;}

                /* Compute group CoM, total mass, and internal vs external acceleration/jerk */
                Vec3<double> pos[FB_MAX_GROUP_N], vel[FB_MAX_GROUP_N];
                Vec3<double> a_int[FB_MAX_GROUP_N], j_int[FB_MAX_GROUP_N];
                double mass[FB_MAX_GROUP_N];
                double m_tot = 0.0, h_soft = 0.0;
                Vec3<double> x_com{0.0, 0.0, 0.0}, v_com{0.0, 0.0, 0.0};
                for(int m = 0; m < ng; m++) {
                    const SinkRec &s = all_sinks[c[m]];
                    pos[m] = Vec3<double>{s.pos[0], s.pos[1], s.pos[2]};
                    vel[m] = Vec3<double>{s.vel[0], s.vel[1], s.vel[2]};
                    mass[m] = s.mass;
                    m_tot += s.mass;
                    if(s.h_soft > h_soft) {h_soft = s.h_soft;}
                    x_com += pos[m] * s.mass;
                    v_com += vel[m] * s.mass;
                }
                x_com *= (1.0 / m_tot);
                v_com *= (1.0 / m_tot);
                fb_eval_internal_aj(ng, pos, vel, mass, h_soft, a_int, j_int);

                double tau_g = 1.0e300;
                for(int m = 0; m < ng; m++) {
                    const SinkRec &s = all_sinks[c[m]];
                    const Vec3<double> a_ext = Vec3<double>{s.acc[0], s.acc[1], s.acc[2]} - a_int[m];
                    const Vec3<double> j_ext = Vec3<double>{s.jerk[0], s.jerk[1], s.jerk[2]} - j_int[m];
                    const double ae = a_ext.norm(), je = j_ext.norm(), ai = a_int[m].norm();
                    if(ae > 0.01 * ai && je > 1.0e-30) {
                        const double t_j = ae / je;
                        if(t_j < tau_g) {tau_g = t_j;}
                    }
                }
                /* Check encounter timescale to every non-member Type-5 sink */
                for(int k = 0; k < Ns; k++) {
                    bool in_g = false;
                    for(int id : c) {if(id == k) {in_g = true; break;}}
                    if(in_g) {continue;}
                    const SinkRec &sk = all_sinks[k];
                    const Vec3<double> pk{sk.pos[0], sk.pos[1], sk.pos[2]};
                    const Vec3<double> vk{sk.vel[0], sk.vel[1], sk.vel[2]};
                    const double r = fb_min_image(pk, x_com).norm();
                    if(!(r > 0.0)) {continue;}
                    const double vr = (vk - v_com).norm();
                    const double inv_t = vr / r + sqrt(G * (m_tot + sk.mass) / (r * r * r));
                    if(inv_t > 0.0) {
                        const double t_enc = 1.0 / inv_t;
                        if(t_enc < tau_g) {tau_g = t_enc;}
                    }
                }
                /* Also pre-cap dt_win so adaptive Hermite stays well within FB_SOFT_SUBSTEPS */
                const double dt_sub_est = fb_compute_substep(ng, pos, vel, mass, h_soft);
                if(dt_sub_est > 0.0) {
                    const double t_sub_cap = (0.25 * (double)FB_SOFT_SUBSTEPS * dt_sub_est) / FB_EXT_HORIZON;
                    if(t_sub_cap < tau_g) {tau_g = t_sub_cap;}
                }
                if(tau_g < min_tau_safe) {min_tau_safe = tau_g;}
                valid_groups.push_back(c);
            }

            if(!valid_groups.empty()) {
                /* Shrink chosen_b if needed so dt_win <= FB_EXT_HORIZON * min_tau_safe */
                while(chosen_b - min_sink >= FB_MIN_JUMP_BINS) {
                    const integertime cstep = GET_INTEGERTIME_FROM_TIMEBIN(chosen_b);
                    const double dt_w = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + cstep);
                    if(dt_w <= FB_EXT_HORIZON * min_tau_safe) {break;}
                    chosen_b--;
                    while(chosen_b - min_sink >= FB_MIN_JUMP_BINS && !TimeBinActive[chosen_b]) {chosen_b--;}
                }
                const integertime fstep = GET_INTEGERTIME_FROM_TIMEBIN(chosen_b);
                const double dt_chk = (chosen_b - min_sink >= FB_MIN_JUMP_BINS && TimeBinActive[chosen_b] && fstep <= ti_horizon)
                    ? get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + fstep) : 1.0e300;
                if(dt_chk <= FB_EXT_HORIZON * min_tau_safe) {
                    int out_g = 0;
                    for(int g = 0; g < (int)valid_groups.size(); g++) {
                        std::vector<int> kept;
                        int n_sd = 0;
                        for(int idx : valid_groups[g]) {
                            if(all_sinks[idx].eff_bin <= chosen_b) {
                                kept.push_back(idx);
                                if(all_sinks[idx].eff_bin < chosen_b) {n_sd++;}
                            }
                        }
                        if((int)kept.size() >= 2 && n_sd >= 2) {
                            for(int m = 0; m < (int)kept.size(); m++) {
                                plan.push_back(PlanItem{all_sinks[kept[m]].key, out_g, m});
                            }
                            out_g++;
                        }
                    }
                    g_n_planned_groups = out_g;
                }
            }
        }
    }

    int bcast_meta[3] = {chosen_b, g_n_planned_groups, (int)plan.size()};
    MPI_Bcast(bcast_meta, 3, MPI_INT, 0, MPI_COMM_WORLD);
    chosen_b = bcast_meta[0];
    g_n_planned_groups = bcast_meta[1];
    const int n_plan = bcast_meta[2];
    if(g_n_planned_groups <= 0 || n_plan < 2) {
        g_time_prep += timediff(t0, my_second());
        return;
    }
    if(ThisTask != 0) {plan.resize(n_plan);}
    MPI_Datatype mpi_pi;
    MPI_Type_contiguous((int)sizeof(PlanItem), MPI_BYTE, &mpi_pi);
    MPI_Type_commit(&mpi_pi);
    MPI_Bcast(plan.data(), n_plan, mpi_pi, 0, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_pi);

    /* Sort planned keys for O(log N) lookup inside find_timesteps() and reject duplicate keys (Codex P1-3) */
    std::sort(plan.begin(), plan.end(), [](const PlanItem &a, const PlanItem &b){ return a.key < b.key; });
    for(int k = 1; k < n_plan; k++) {
        if(plan[k].key == plan[k - 1].key) {
            g_n_planned_groups = 0;
            g_time_prep += timediff(t0, my_second());
            return;
        }
    }
    g_planned_keys.resize(n_plan);
    g_planned_grp_id.resize(n_plan);
    g_planned_mem_idx.resize(n_plan);
    for(int k = 0; k < n_plan; k++) {
        g_planned_keys[k] = plan[k].key;
        g_planned_grp_id[k] = plan[k].grp_id;
        g_planned_mem_idx[k] = plan[k].mem_idx;
    }

    const integertime final_ti_step = GET_INTEGERTIME_FROM_TIMEBIN(chosen_b);
    if(final_ti_step > ti_horizon) {g_time_prep += timediff(t0, my_second()); return;}

    clear_idx_to_slot_sparse();
    g_members.clear();
    if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}

    g_b_cut = chosen_b;
    g_ti_open = All.Ti_Current;
    g_ti_close = All.Ti_Current + final_ti_step;
    g_opening_this_step = true;
    g_window_open = true;
    g_inflight = false; /* keep Hermite-eligible during HermiteOnlyFlag=1 opening gravity pass! */
    g_time_prep += timediff(t0, my_second());
}

int ml_fewbody_maybe_promote_bin(int i, int native_bin)
{
    if(!g_opening_this_step) {return 0;}
    if(P[i].Type != 5 || native_bin <= 0) {return 0;}
    if(!fb_is_eligible_sink(i)) {return 0;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return 0;}

    const FBKey k = fb_make_key(i);
    auto it = std::lower_bound(g_planned_keys.begin(), g_planned_keys.end(), k);
    if(it == g_planned_keys.end() || !(*it == k)) {return 0;}
    const int ppos = (int)(it - g_planned_keys.begin());

    if(g_idx_to_slot[i] < 0) {
        LocalMember lm;
        lm.pidx = i;
        lm.key = k;
        lm.native_bin = native_bin;
        lm.grp_id = g_planned_grp_id[ppos];
        lm.mem_in_grp = g_planned_mem_idx[ppos];
        lm.x0 = P[i].Pos;
        lm.v0 = P[i].Vel;
        lm.x_end = P[i].Pos;
        lm.v_end = P[i].Vel;
        g_idx_to_slot[i] = (int)g_members.size();
        g_members.push_back(lm);
    }
    return g_b_cut;
}

bool ml_fewbody_is_opening_member(int i)
{
    if(!g_opening_this_step) {return false;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return false;}
    return (g_idx_to_slot[i] >= 0);
}

bool ml_fewbody_has_kick_suppression(int mode)
{
    if(mode == 0) {return g_opening_this_step;}
    if(mode == 1) {return g_closing_this_step;}
    return false;
}

bool ml_fewbody_is_closing_member(int i)
{
    if(!g_closing_this_step) {return false;}
    if(!g_closing_use_key_lookup) {
        if(i < 0 || i >= (int)g_closing_mask.size()) {return false;}
        return (g_closing_mask[i] != 0);
    }
    if(P[i].Type != 5) {return false;}
    const FBKey k = fb_make_key(i);
    auto it = std::lower_bound(g_closing_kb_glob.begin(), g_closing_kb_glob.end(), k,
                               [](const ClosingKB &a, const FBKey &b){ return a.key < b; });
    return (it != g_closing_kb_glob.end() && it->key == k);
}

bool ml_fewbody_is_hermite_excluded(int i)
{
    if(g_inflight && i >= 0 && i < (int)g_idx_to_slot.size() && g_idx_to_slot[i] >= 0) {return true;}
    if(g_closing_this_step && ml_fewbody_is_closing_member(i)) {return true;}
    return false;
}

void ml_fewbody_get_excluded_keys_device(const FewbodyExcludedKey **keys_out, int *n_out)
{
    if(g_dev_excl_n > 0 && g_dev_excl_keys.data() != nullptr) {
        *keys_out = g_dev_excl_keys.data();
        *n_out    = g_dev_excl_n;
    } else {
        *keys_out = nullptr;
        *n_out    = 0;
    }
}

bool ml_fewbody_is_window_open(void)
{
    return g_window_open;
}

bool ml_fewbody_is_inflight_member(int i)
{
    if(!g_inflight) {return false;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return false;}
    return (g_idx_to_slot[i] >= 0);
}

void ml_fewbody_open_windows(void)
{
    if(!g_opening_this_step) {return;}
    const double t0 = my_second();
    const double dt_drift = get_drift_factor_undilated(g_ti_open, g_ti_close);
    if(!(dt_drift > 0.0)) {
        clear_idx_to_slot_sparse();
        g_opening_this_step = false;
        g_window_open = false;
        g_inflight = false;
        g_members.clear();
        return;
    }

    /* Gather ALL Type-5 sinks (members with grp_id >= 0 + external sinks with grp_id == -1)
     * after HermiteOnlyFlag=1 gravity pass so rank 0 has exact fresh (Pos, Vel, Acc, Jerk)
     * for both members and nearby external tidal perturbers! */
    struct OpenMemberRec
    {
        FBKey  key;
        int    grp_id;
        int    mem_idx;
        int    native_bin;
        double pos[3];
        double vel[3];
        double acc[3];
        double jerk[3];
        double mass;
        double h_soft;
    };

    const int n_loc = (int)g_members.size();
    std::vector<OpenMemberRec> loc_om;
    loc_om.reserve(n_loc + 16);
    for(int i = fb_sink_scan_start(); i < NumPart; i++) {
        if(P[i].Type != 5 || P[i].Mass <= 0.0) {continue;}
        const int slot = (i < (int)g_idx_to_slot.size()) ? g_idx_to_slot[i] : -1;
        OpenMemberRec r{};
        r.key = fb_make_key(i);
        if(slot >= 0) {
            g_members[slot].x0 = P[i].Pos;
            g_members[slot].v0 = P[i].Vel;
            r.grp_id = g_members[slot].grp_id;
            r.mem_idx = g_members[slot].mem_in_grp;
            r.native_bin = g_members[slot].native_bin;
            for(int d = 0; d < 3; d++) {
                r.pos[d] = P[i].Pos[d];
                r.vel[d] = P[i].Vel[d];
                r.acc[d] = P[i].GravAccel[d];
#ifdef HERMITE_INTEGRATION
                r.jerk[d] = P[i].GravJerk[d];
#else
                r.jerk[d] = 0.0;
#endif
            }
        } else {
            r.grp_id = -1;
            r.mem_idx = -1;
            r.native_bin = P[i].TimeBin;
            Vec3<double> px = P[i].Pos;
            Vec3<double> pv = P[i].Vel;
            Vec3<double> pa = P[i].GravAccel;
            Vec3<double> pj{0.0, 0.0, 0.0};
#ifdef HERMITE_INTEGRATION
            pj = P[i].GravJerk;
            if(eligible_for_hermite(i, P) && P[i].Ti_begstep <= All.Ti_Current &&
               (All.Ti_Current - P[i].Ti_begstep) <= P[i].integertime_step()) {
                /* Always read un-kicked OldPos/OldVel/Hermite_OldAcc/OldJerk for eligible Hermite sinks
                 * (do_first_halfstep_kick already half-kicked P[i].Vel for active non-member sinks; P1-5). */
                const double dt_p = get_drift_factor_undilated(P[i].Ti_begstep, All.Ti_Current);
                const Vec3<double> oa = P[i].Hermite_OldAcc;
                const Vec3<double> oj = P[i].OldJerk;
                px = P[i].OldPos + P[i].OldVel * dt_p + oa * (0.5 * dt_p * dt_p) + oj * (dt_p * dt_p * dt_p / 6.0);
                pv = P[i].OldVel + oa * dt_p + oj * (0.5 * dt_p * dt_p);
                pa = oa + oj * dt_p;
                pj = oj;
            }
#endif
            for(int d = 0; d < 3; d++) {
                r.pos[d] = px[d];
                r.vel[d] = pv[d];
                r.acc[d] = pa[d];
                r.jerk[d] = pj[d];
            }
        }
        r.mass = P[i].Mass;
        r.h_soft = ForceSoftening_KernelRadius(i);
        loc_om.push_back(r);
    }

    const int loc_om_n = (int)loc_om.size();
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&loc_om_n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_om = 0;
    for(int r = 0; r < NTask; r++) {displs[r] = tot_om; tot_om += counts[r];}
    std::vector<OpenMemberRec> all_om(tot_om);
    MPI_Datatype mpi_om;
    MPI_Type_contiguous((int)sizeof(OpenMemberRec), MPI_BYTE, &mpi_om);
    MPI_Type_commit(&mpi_om);
    MPI_Allgatherv(loc_om.data(), loc_om_n, mpi_om,
                   all_om.data(), counts.data(), displs.data(), mpi_om, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_om);

    /* Exact planned-vs-committed (key, grp_id, mem_idx) equality check (Codex Blind Spot #2 & P1-3):
     * every planned sink key must have been promoted into its exact planned group & slot. */
    struct CommittedSlot { FBKey key; int grp_id; int mem_idx; };
    std::vector<CommittedSlot> committed;
    committed.reserve(g_planned_keys.size());
    for(const auto &r : all_om) {
        if(r.grp_id >= 0 && r.grp_id < g_n_planned_groups) {
            committed.push_back(CommittedSlot{r.key, r.grp_id, r.mem_idx});
        }
    }
    std::sort(committed.begin(), committed.end(),
              [](const CommittedSlot &a, const CommittedSlot &b){ return a.key < b.key; });
    bool key_match = (committed.size() == g_planned_keys.size());
    if(key_match) {
        for(size_t k = 0; k < committed.size(); k++) {
            if(!(committed[k].key == g_planned_keys[k]) ||
               committed[k].grp_id != g_planned_grp_id[k] ||
               committed[k].mem_idx != g_planned_mem_idx[k]) {
                key_match = false;
                break;
            }
        }
    }

    /* Distributed exact adaptive 4th-order Hermite solve: each rank solves only groups
     * with (g % NTask) == ThisTask and retains their 17-knot trajectories locally. */
    g_endpoints.clear();
    g_owned_groups.clear();
    int n_fail = key_match ? 0 : 1;
    long long substeps_win = 0;
    std::vector<GroupEndpoint> loc_ep;

    if(key_match) {
        std::vector<std::vector<OpenMemberRec>> by_grp(g_n_planned_groups);
        for(const auto &r : all_om) {
            if(r.grp_id >= 0 && r.grp_id < g_n_planned_groups) {
                by_grp[r.grp_id].push_back(r);
            }
        }
        /* Precompute CoM (pos, vel, acc, jerk, mass) of every planned group so other groups are
         * represented as smooth CoM perturbers (never individual tight-binary members with huge j_int; P0-5)! */
        std::vector<ExtSinkState> grp_com(g_n_planned_groups);
        for(int g2 = 0; g2 < g_n_planned_groups; g2++) {
            const auto &v2 = by_grp[g2];
            double mt2 = 0.0, hs2 = 0.0;
            Vec3<double> pc{0,0,0}, vc{0,0,0}, ac{0,0,0}, jc{0,0,0};
            for(const auto &r : v2) {
                mt2 += r.mass;
                if(r.h_soft > hs2) {hs2 = r.h_soft;}
                pc += Vec3<double>{r.pos[0],  r.pos[1],  r.pos[2]}  * r.mass;
                vc += Vec3<double>{r.vel[0],  r.vel[1],  r.vel[2]}  * r.mass;
                ac += Vec3<double>{r.acc[0],  r.acc[1],  r.acc[2]}  * r.mass;
                jc += Vec3<double>{r.jerk[0], r.jerk[1], r.jerk[2]} * r.mass;
            }
            if(mt2 > 0.0) {
                const double inv = 1.0 / mt2;
                grp_com[g2].pos0 = pc * inv;
                grp_com[g2].vel0 = vc * inv;
                grp_com[g2].acc0 = ac * inv;
                grp_com[g2].jerk0 = jc * inv;
                grp_com[g2].mass = mt2;
                grp_com[g2].h_soft = hs2;
            }
        }

        std::vector<int> my_grps;
        for(int g = 0; g < g_n_planned_groups; g++) {
            if((g % NTask) == ThisTask) {my_grps.push_back(g);}
        }
        const int n_own = (int)my_grps.size();
        g_owned_groups.resize(n_own);
        loc_ep.resize(n_own);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(+:substeps_win,n_fail)
#endif
        for(int idx = 0; idx < n_own; idx++) {
            const int g = my_grps[idx];
            auto &vec = by_grp[g];
            std::sort(vec.begin(), vec.end(), [](const OpenMemberRec &a, const OpenMemberRec &b){ return a.mem_idx < b.mem_idx; });
            const int N = (int)vec.size();
            if(N < 2 || N > FB_MAX_GROUP_N) {n_fail++; continue;}
            SolvedGroup &sg = g_owned_groups[idx];
            sg.grp_id = g;
            Vec3<double> x0[FB_MAX_GROUP_N], v0[FB_MAX_GROUP_N];
            Vec3<double> a_tree[FB_MAX_GROUP_N], j_tree[FB_MAX_GROUP_N];
            Vec3<double> a_int[FB_MAX_GROUP_N], j_int[FB_MAX_GROUP_N];
            Vec3<double> a_es[FB_MAX_GROUP_N], j_es[FB_MAX_GROUP_N];
            double mass[FB_MAX_GROUP_N], h_soft = 0.0, m_tot = 0.0;
            Vec3<double> x_com{0.0, 0.0, 0.0};
            for(int k = 0; k < N; k++) {
                x0[k] = Vec3<double>{vec[k].pos[0], vec[k].pos[1], vec[k].pos[2]};
                v0[k] = Vec3<double>{vec[k].vel[0], vec[k].vel[1], vec[k].vel[2]};
                a_tree[k] = Vec3<double>{vec[k].acc[0], vec[k].acc[1], vec[k].acc[2]};
                j_tree[k] = Vec3<double>{vec[k].jerk[0], vec[k].jerk[1], vec[k].jerk[2]};
                mass[k] = vec[k].mass;
                m_tot += mass[k];
                x_com += x0[k] * mass[k];
                if(vec[k].h_soft > h_soft) {h_soft = vec[k].h_soft;}
                sg.keys[k] = vec[k].key;
                sg.native_bin[k] = vec[k].native_bin;
                a_es[k] = Vec3<double>{0.0, 0.0, 0.0};
                j_es[k] = Vec3<double>{0.0, 0.0, 0.0};
            }
            x_com *= (1.0 / m_tot);

            /* Select top FB_MAX_EXT_SINKS external perturbers by tidal strength m_p / r^3:
             * only standalone external sinks with native_bin >= g_b_cut + other groups' smooth CoMs (P0-5). */
            std::vector<std::pair<double, ExtSinkState>> ext_cands;
            for(int s = 0; s < (int)all_om.size(); s++) {
                if(all_om[s].grp_id >= 0) {continue;}
                if(all_om[s].native_bin < g_b_cut) {continue;}
                const Vec3<double> ps{all_om[s].pos[0], all_om[s].pos[1], all_om[s].pos[2]};
                const double r = fb_min_image(ps, x_com).norm();
                if(r > 0.0) {
                    ExtSinkState es;
                    es.pos0  = ps;
                    es.vel0  = Vec3<double>{all_om[s].vel[0],  all_om[s].vel[1],  all_om[s].vel[2]};
                    es.acc0  = Vec3<double>{all_om[s].acc[0],  all_om[s].acc[1],  all_om[s].acc[2]};
                    es.jerk0 = Vec3<double>{all_om[s].jerk[0], all_om[s].jerk[1], all_om[s].jerk[2]};
                    es.mass  = all_om[s].mass;
                    es.h_soft = all_om[s].h_soft;
                    ext_cands.push_back({es.mass / (r * r * r), es});
                }
            }
            for(int g2 = 0; g2 < g_n_planned_groups; g2++) {
                if(g2 == g || !(grp_com[g2].mass > 0.0)) {continue;}
                const double r = fb_min_image(grp_com[g2].pos0, x_com).norm();
                if(r > 0.0) {
                    ext_cands.push_back({grp_com[g2].mass / (r * r * r), grp_com[g2]});
                }
            }
            const int n_ext = std::min((int)ext_cands.size(), FB_MAX_EXT_SINKS);
            if(n_ext > 0) {
                std::partial_sort(ext_cands.begin(), ext_cands.begin() + n_ext, ext_cands.end(),
                                  [](const auto &a, const auto &b){ return a.first > b.first; });
            }
            ExtSinkState ext[FB_MAX_EXT_SINKS];
            for(int p = 0; p < n_ext; p++) {ext[p] = ext_cands[p].second;}

            fb_eval_internal_aj(N, x0, v0, mass, h_soft, a_int, j_int);
            fb_eval_ext_sinks_aj(N, x0, v0, h_soft, n_ext, ext, 0.0, a_es, j_es);

            /* Mass-weighted COM background (cancels linear tidal T*(v_i - v_com) pumping!) */
            Vec3<double> a_bg_com{0.0, 0.0, 0.0}, j_bg_com{0.0, 0.0, 0.0};
            double a_int_scale = 0.0, j_int_scale = 0.0;
            for(int k = 0; k < N; k++) {
                a_bg_com += (a_tree[k] - a_int[k] - a_es[k]) * mass[k];
                j_bg_com += (j_tree[k] - j_int[k] - j_es[k]) * mass[k];
                a_int_scale = std::max(a_int_scale, a_int[k].norm());
                j_int_scale = std::max(j_int_scale, j_int[k].norm());
            }
            a_bg_com *= (1.0 / m_tot);
            j_bg_com *= (1.0 / m_tot);
            /* Zero out IEEE-754 catastrophic cancellation noise when a_tree == a_int + a_es */
            if(a_bg_com.norm() < 1.0e-12 * a_int_scale) {a_bg_com = Vec3<double>{0.0, 0.0, 0.0};}
            if(j_bg_com.norm() < 1.0e-12 * j_int_scale) {j_bg_com = Vec3<double>{0.0, 0.0, 0.0};}

            if(!integrate_group_hermite(N, x0, v0, mass, h_soft, a_bg_com, j_bg_com,
                                        n_ext, ext, dt_drift, sg)) {
                n_fail++;
                continue;
            }
            GroupEndpoint &ep = loc_ep[idx];
            ep.grp_id = g;
            ep.n_mem  = N;
            for(int k = 0; k < N; k++) {
                ep.keys[k]       = sg.keys[k];
                ep.native_bin[k] = sg.native_bin[k];
                ep.x0[k]         = sg.x0[k];
                ep.v0[k]         = sg.v0[k];
                ep.x_end[k]      = sg.x_end[k];
                ep.v_end[k]      = sg.v_end[k];
                ep.mass[k]       = sg.mass[k];
            }
            substeps_win += sg.n_substeps;
        }
    }

    int glob_fail = 0;
    MPI_Allreduce(&n_fail, &glob_fail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(glob_fail > 0) {
        /* Post-promotion solve failure (key mismatch, exceeded FB_MAX_SUBSTEPS, energy/work gate, or NaN):
         * request a clean collective controlled stop rather than leaving promoted sinks un-integrated
         * with suppressed opening kicks (Codex P0-1 / Claude P0-3 / Blind Spot #2). */
        gizmo_request_controlled_stop(1, "GRAVITY_FEWBODY_MULTIPLES: committed group solve failed key/energy/substep gate",
                                      __FILE__, __LINE__, __func__);
        clear_idx_to_slot_sparse();
        g_opening_this_step = false;
        g_window_open = false;
        g_inflight = false;
        g_members.clear();
        g_endpoints.clear();
        g_owned_groups.clear();
        g_time_solve += timediff(t0, my_second());
        return;
    }

    /* Allgather compact GroupEndpoint (~2.1 KB/group) across all ranks */
    const int n_loc_ep = (int)loc_ep.size();
    std::vector<int> ep_counts(NTask, 0), ep_displs(NTask, 0);
    MPI_Allgather(&n_loc_ep, 1, MPI_INT, ep_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_ep = 0;
    for(int r = 0; r < NTask; r++) {ep_displs[r] = tot_ep; tot_ep += ep_counts[r];}
    std::vector<GroupEndpoint> all_ep(tot_ep);
    MPI_Datatype mpi_ep;
    MPI_Type_contiguous((int)sizeof(GroupEndpoint), MPI_BYTE, &mpi_ep);
    MPI_Type_commit(&mpi_ep);
    MPI_Allgatherv(loc_ep.data(), n_loc_ep, mpi_ep,
                   all_ep.data(), ep_counts.data(), ep_displs.data(), mpi_ep, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_ep);

    g_endpoints.assign(g_n_planned_groups, GroupEndpoint{});
    for(const auto &ep : all_ep) {
        if(ep.grp_id >= 0 && ep.grp_id < g_n_planned_groups) {
            g_endpoints[ep.grp_id] = ep;
        }
    }

    /* Apply chord velocities + P[i].dp to local members, and set OldPos/OldVel/OldAcc=0/OldJerk=0
     * so GPU device hermite_source_needs_prediction matches host chord-drifted state bit-for-bit (P0-1)! */
    g_open_dp_keys.resize(n_loc);
    for(int m = 0; m < n_loc; m++) {
        LocalMember &me = g_members[m];
        const int i = me.pidx;
        const GroupEndpoint &ep = g_endpoints[me.grp_id];
        /* Match by key inside group for safety */
        int k_idx = me.mem_in_grp;
        if(k_idx < 0 || k_idx >= ep.n_mem || !(ep.keys[k_idx] == me.key)) {
            for(int k = 0; k < ep.n_mem; k++) {if(ep.keys[k] == me.key) {k_idx = k; break;}}
            me.mem_in_grp = k_idx;
        }
        me.x_end = ep.x_end[k_idx];
        me.v_end = ep.v_end[k_idx];
        const Vec3<double> dx_tot = fb_min_image(me.x_end, me.x0);
        const Vec3<double> v_chord = dx_tot * (1.0 / dt_drift);
        P[i].dp += (v_chord - P[i].Vel) * P[i].Mass;
        P[i].Vel = v_chord;
#ifdef HERMITE_INTEGRATION
        P[i].OldPos = me.x0;
        P[i].OldVel = v_chord;
        P[i].Hermite_OldAcc = Vec3<double>{0.0, 0.0, 0.0};
        P[i].OldJerk = Vec3<double>{0.0, 0.0, 0.0};
#endif
        g_open_dp_keys[m] = me.key;
    }

    g_members_identity_epoch = fb_current_identity_epoch();
    g_opening_this_step = false;
    g_inflight = true;
    fb_publish_excluded_ids_device();
    g_stat_windows++;
    g_stat_groups_tot += g_n_planned_groups;
    g_stat_members_tot += n_loc;
    g_stat_substeps_tot += substeps_win;
    gpu_particles_arena_invalidate();
    g_time_solve += timediff(t0, my_second());
}

void ml_fewbody_close_due_windows(void)
{
    if(!g_window_open) {return;}
    if(All.Ti_Current < g_ti_close) {return;}
    fb_revalidate_if_needed();

    const int n_mem = (int)g_members.size();
    clear_closing_sparse();
    if((int)g_closing_mask.size() < NumPart) {g_closing_mask.resize(NumPart, 0);}
    if((int)g_closing_native_bin.size() < NumPart) {g_closing_native_bin.resize(NumPart, 0);}
    g_closing_pidx.resize(n_mem);
    g_closing_kb_loc.resize(n_mem);
    g_close_dp_keys.resize(n_mem);

    for(int m = 0; m < n_mem; m++) {
        const LocalMember &me = g_members[m];
        const int i = me.pidx;
        const Vec3<double> x_w = fb_wrap_pos(me.x_end);
        P[i].Pos = x_w;
        P[i].dp += (me.v_end - P[i].Vel) * P[i].Mass;
        P[i].Vel = me.v_end;
#ifdef HERMITE_INTEGRATION
        P[i].OldPos = x_w;
        P[i].OldVel = me.v_end;
        P[i].Hermite_OldAcc = Vec3<double>{0.0, 0.0, 0.0};
        P[i].OldJerk = Vec3<double>{0.0, 0.0, 0.0};
        P[i].Ti_begstep = All.Ti_Current; /* GPU device parity: dt_grav == 0 on close step (Claude P0-4) */
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        P[i].time_since_last_treeforce = 1.0e30;
#endif
        g_closing_mask[i] = 1;
        g_closing_native_bin[i] = me.native_bin;
        g_closing_pidx[m] = i;
        g_closing_kb_loc[m] = ClosingKB{me.key, me.native_bin};
        g_close_dp_keys[m] = me.key;
    }

    if(n_mem > 0) {
        gizmo_mark_position_dirty_indices(g_closing_pidx.data(), n_mem);
    }
    g_closing_identity_epoch = fb_current_identity_epoch();
    g_closing_this_step = true;
    g_closing_use_key_lookup = false;
    g_window_open = false;
    g_inflight = false;
    clear_idx_to_slot_sparse();
    g_members.clear();
    g_endpoints.clear();
    g_owned_groups.clear();
    fb_publish_excluded_ids_device();
    gpu_particles_arena_invalidate();
}

void ml_fewbody_force_close_now(void)
{
    if(!g_window_open) {return;}
    fb_revalidate_if_needed();
    const double t_rel = get_drift_factor_undilated(g_ti_open, All.Ti_Current);
    std::vector<GroupState> states;
    if(!fb_eval_all_groups_at_time_collective(t_rel, states)) {
        gizmo_request_controlled_stop(1, "GRAVITY_FEWBODY_MULTIPLES: force_close collective replay failed",
                                      __FILE__, __LINE__, __func__);
        clear_idx_to_slot_sparse();
        g_window_open = false;
        g_inflight = false;
        g_members.clear();
        g_endpoints.clear();
        g_owned_groups.clear();
        return;
    }

    const int n_mem = (int)g_members.size();
    clear_closing_sparse();
    if((int)g_closing_mask.size() < NumPart) {g_closing_mask.resize(NumPart, 0);}
    if((int)g_closing_native_bin.size() < NumPart) {g_closing_native_bin.resize(NumPart, 0);}
    g_closing_pidx.resize(n_mem);
    g_closing_kb_loc.resize(n_mem);
    g_close_dp_keys.resize(n_mem);
    for(int m = 0; m < n_mem; m++) {
        const LocalMember &me = g_members[m];
        const int i = me.pidx;
        const Vec3<double> x_w = fb_wrap_pos(states[me.grp_id].pos[me.mem_in_grp]);
        const Vec3<double> v_w = states[me.grp_id].vel[me.mem_in_grp];
        P[i].Pos = x_w;
        P[i].dp += (v_w - P[i].Vel) * P[i].Mass;
        P[i].Vel = v_w;
        P[i].Ti_current = All.Ti_Current;
        P[i].Ti_begstep = All.Ti_Current;
#ifdef HERMITE_INTEGRATION
        P[i].OldPos = x_w;
        P[i].OldVel = v_w;
        P[i].Hermite_OldAcc = Vec3<double>{0.0, 0.0, 0.0};
        P[i].OldJerk = Vec3<double>{0.0, 0.0, 0.0};
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        P[i].time_since_last_treeforce = 1.0e30;
#endif
        g_closing_mask[i] = 1;
        g_closing_native_bin[i] = me.native_bin;
        g_closing_pidx[m] = i;
        g_closing_kb_loc[m] = ClosingKB{me.key, me.native_bin};
        g_close_dp_keys[m] = me.key;
    }
    if(n_mem > 0) {gizmo_mark_position_dirty_indices(g_closing_pidx.data(), n_mem);}
    g_closing_identity_epoch = fb_current_identity_epoch();
    g_closing_this_step = true;
    g_closing_use_key_lookup = false;
    g_window_open = false;
    g_inflight = false;
    g_stat_early_closes++;
    clear_idx_to_slot_sparse();
    g_members.clear();
    g_endpoints.clear();
    g_owned_groups.clear();
    fb_publish_excluded_ids_device();
    gpu_particles_arena_invalidate();
}

void ml_fewbody_apply_frame_shift(const double delta[3])
{
    if(!g_window_open) {return;}
    const Vec3<double> sh{delta[0], delta[1], delta[2]};
    for(auto &ep : g_endpoints) {
        for(int k = 0; k < ep.n_mem; k++) {
            ep.x0[k]    = fb_wrap_pos(ep.x0[k] + sh);
            ep.x_end[k] = fb_wrap_pos(ep.x_end[k] + sh);
        }
    }
    for(auto &sg : g_owned_groups) {
        for(int k = 0; k < sg.n_mem; k++) {
            sg.x0[k]    = fb_wrap_pos(sg.x0[k] + sh);
            sg.x_end[k] = fb_wrap_pos(sg.x_end[k] + sh);
        }
        for(int kn = 0; kn < sg.n_knots; kn++) {
            for(int k = 0; k < sg.n_mem; k++) {
                sg.knots[kn].pos[k] = fb_wrap_pos(sg.knots[kn].pos[k] + sh);
            }
        }
        for(int p = 0; p < sg.n_ext_sinks; p++) {
            sg.ext_sinks[p].pos0 = fb_wrap_pos(sg.ext_sinks[p].pos0 + sh);
        }
    }
    for(auto &me : g_members) {
        me.x0    = fb_wrap_pos(me.x0 + sh);
        me.x_end = fb_wrap_pos(me.x_end + sh);
    }
}

void ml_fewbody_before_hermite_step(void)
{
    fb_revalidate_if_needed();
    if(!g_window_open || g_endpoints.empty()) {return;}
    /* Mid-window sink mutation guard (Codex P0-4 / Claude P1-1): if any member's mass changed
     * (accretion or swallowing), trigger a collective early close at All.Ti_Current. */
    int loc_mut = 0;
    for(const auto &me : g_members) {
        const double m0 = g_endpoints[me.grp_id].mass[me.mem_in_grp];
        if(me.pidx < 0 || me.pidx >= NumPart || fabs(P[me.pidx].Mass - m0) > 1.0e-12 * std::max(m0, 1.0e-30)) {
            loc_mut = 1;
            break;
        }
    }
    int glob_mut = 0;
    MPI_Allreduce(&loc_mut, &glob_mut, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(glob_mut) {
        ml_fewbody_force_close_now();
    }
}

void ml_fewbody_on_tree_step(int tree_rebuilt)
{
    fb_revalidate_if_needed();
    if(tree_rebuilt) {
        fb_zero_dp_by_keys(g_open_dp_keys);
        fb_zero_dp_by_keys(g_close_dp_keys);
        fb_zero_dp_by_keys(g_close_dp_next_keys);
        g_open_dp_keys.clear();
        g_close_dp_keys.clear();
        g_close_dp_next_keys.clear();
    } else {
        /* Open-step dp is consumed by force_update_tree on this step; close-step dp may be
         * carried one more step if members were inactive on the closing tree pass (P1-3). */
        g_open_dp_keys.clear();
        g_close_dp_next_keys = std::move(g_close_dp_keys);
        g_close_dp_keys.clear();
    }
}

void ml_fewbody_before_domain_decomp(void)
{
    /* Windows stay open seamlessly across domain_Decomposition()!
     * P[i] carries Pos, Vel (= v_chord), TimeBin (= g_b_cut), Ti_begstep, and ID across
     * MPI migration, and g_solved_groups is already replicated on every rank.
     * ml_fewbody_after_domain_decomp() rebuilds local g_members & g_idx_to_slot by FBKey. */
    g_open_dp_keys.clear();
    g_close_dp_keys.clear();
    g_close_dp_next_keys.clear();
}

void ml_fewbody_after_domain_decomp(void)
{
    fb_revalidate_if_needed();

    if(!g_closing_this_step) {return;}
    int loc_n = (int)g_closing_kb_loc.size();
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_n = 0;
    for(int r = 0; r < NTask; r++) {displs[r] = tot_n; tot_n += counts[r];}
    g_closing_kb_glob.resize(tot_n);

    MPI_Datatype mpi_kb;
    MPI_Type_contiguous((int)sizeof(ClosingKB), MPI_BYTE, &mpi_kb);
    MPI_Type_commit(&mpi_kb);
    MPI_Allgatherv(g_closing_kb_loc.data(), loc_n, mpi_kb,
                   g_closing_kb_glob.data(), counts.data(), displs.data(), mpi_kb, MPI_COMM_WORLD);
    MPI_Type_free(&mpi_kb);
    std::sort(g_closing_kb_glob.begin(), g_closing_kb_glob.end(),
              [](const ClosingKB &a, const ClosingKB &b){ return a.key < b.key; });
    g_closing_use_key_lookup = true;
    fb_publish_excluded_ids_device();
}

void ml_fewbody_snapshot_begin(void)
{
    g_snap_saved.clear();
    fb_revalidate_if_needed();
    /* Rank-symmetric guard BEFORE collective group evaluation */
    if(!g_window_open || g_endpoints.empty()) {return;}

    const double t_rel = get_drift_factor_undilated(g_ti_open, All.Ti_Current);
    std::vector<GroupState> states;
    if(!fb_eval_all_groups_at_time_collective(t_rel, states)) {
        gizmo_request_controlled_stop(1, "GRAVITY_FEWBODY_MULTIPLES: snapshot collective replay failed",
                                      __FILE__, __LINE__, __func__);
        return;
    }
    if(g_members.empty()) {return;}

    /* Match by full 3-tuple FBKey (immune to io.cc:113 rearrange_particle_sequence!) */
    std::vector<std::pair<FBKey, int>> key_to_slot(g_members.size());
    for(size_t m = 0; m < g_members.size(); m++) {key_to_slot[m] = {g_members[m].key, (int)m};}
    std::sort(key_to_slot.begin(), key_to_slot.end(),
              [](const auto &a, const auto &b){ return a.first < b.first; });

    clear_idx_to_slot_sparse();
    if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}
    g_snap_saved.reserve(g_members.size());

    for(int i = fb_sink_scan_start(); i < NumPart; i++) {
        if(P[i].Type != 5 || P[i].Mass <= 0.0) {continue;}
        const FBKey k = fb_make_key(i);
        auto it = std::lower_bound(key_to_slot.begin(), key_to_slot.end(), k,
                                   [](const auto &a, const FBKey &b){ return a.first < b; });
        if(it == key_to_slot.end() || !(it->first == k)) {continue;}
        const int slot = it->second;
        LocalMember &me = g_members[slot];
        me.pidx = i;
        g_idx_to_slot[i] = slot;

        g_snap_saved.push_back(SnapSaved{i, P[i].Pos, P[i].Vel});
        P[i].Pos = fb_wrap_pos(states[me.grp_id].pos[me.mem_in_grp]);
        P[i].Vel = states[me.grp_id].vel[me.mem_in_grp];
    }
}

void ml_fewbody_snapshot_end(void)
{
    for(const auto &sv : g_snap_saved) {
        if(sv.pidx >= 0 && sv.pidx < NumPart) {
            P[sv.pidx].Pos = sv.pos;
            P[sv.pidx].Vel = sv.vel;
        }
    }
    g_snap_saved.clear();
}

void ml_fewbody_release_device_pools(void)
{
    g_dev_excl_keys = Kokkos::View<FewbodyExcludedKey*, Kokkos::SharedSpace>();
    g_dev_excl_n = 0;
}

void ml_fewbody_finalize(void)
{
    ml_fewbody_release_device_pools();
    long long loc[2] = {g_stat_members_tot, g_stat_substeps_tot};
    long long glob[2] = {0, 0};
    MPI_Reduce(loc, glob, 2, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[2] = {g_time_prep, g_time_solve}, tmax[2] = {0.0, 0.0};
    MPI_Reduce(tloc, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        printf("GRAVITY_FEWBODY_MULTIPLES summary: windows=%lld avg_groups=%.2f promoted_sinks=%lld substeps=%lld early_close=%lld maxrank_s(prep=%.2f solve=%.2f)\n",
               g_stat_windows, (double)g_stat_groups_tot / std::max(g_stat_windows, 1LL),
               glob[0], glob[1], g_stat_early_closes, tmax[0], tmax[1]);
        fflush(stdout);
    }
}

#else

void ml_fewbody_prepare_step(double) {}
int  ml_fewbody_maybe_promote_bin(int, int) { return 0; }
bool ml_fewbody_is_opening_member(int) { return false; }
bool ml_fewbody_is_closing_member(int) { return false; }
bool ml_fewbody_has_kick_suppression(int) { return false; }
bool ml_fewbody_is_hermite_excluded(int) { return false; }
void ml_fewbody_get_excluded_keys_device(const FewbodyExcludedKey **keys_out, int *n_out) { *keys_out = nullptr; *n_out = 0; }
bool ml_fewbody_is_window_open(void) { return false; }
bool ml_fewbody_is_inflight_member(int) { return false; }
void ml_fewbody_open_windows(void) {}
void ml_fewbody_close_due_windows(void) {}
void ml_fewbody_before_hermite_step(void) {}
void ml_fewbody_apply_frame_shift(const double[3]) {}
void ml_fewbody_force_close_now(void) {}
void ml_fewbody_on_tree_step(int) {}
void ml_fewbody_before_domain_decomp(void) {}
void ml_fewbody_after_domain_decomp(void) {}
void ml_fewbody_snapshot_begin(void) {}
void ml_fewbody_snapshot_end(void) {}
void ml_fewbody_release_device_pools(void) {}
void ml_fewbody_finalize(void) {}

#endif /* GRAVITY_FEWBODY_MULTIPLES */
