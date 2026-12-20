/* Multi-Center On-the-Fly Learned Potential Deep-Rung Orbit Accelerator (GRAVITY_DEEP_ORBIT).
 *
 * Zero bytes added to particle_data. Eliminates deep-rung tiny-step global sync-points
 * by promoting deep-rung collisionless particles (Type 1..4, native_bin < B_cut) to B_cut,
 * sub-integrating them privately via symplectic KDK in on-the-fly multi-center learned
 * radial-spline + traceless-tide potentials Phi_{theta,c}(r - x_c), publishing chord
 * momentum deltas to P[i].dp for native tree-moment drift, and restoring exact (x, v)
 * for scheduled snapshots and window closes. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <set>
#include <algorithm>
#include <Kokkos_Core.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../gravity/gravity_box_distance.h"
#include "../system/gpu_particles_arena.h"
#include "../core/proto.h"

#ifdef GRAVITY_DEEP_ORBIT

#include "deep_orbit.h"
#include "ml_device_arena.h"
#ifdef ML_NEURAL_POTENTIAL
#include "ml_engine.h"
#endif
#include "ml_solvers.h"

namespace {

constexpr int    DO_MAX_PEAKS       = 16;
constexpr int    DO_N_KNOTS         = 24;
constexpr int    DO_N_PARAMS        = DO_N_KNOTS + 5; /* 24 radial knots + traceless sym T0[5] (a0 anchored to outer shell) */
constexpr int    DO_N_IRLS          = 6;
constexpr int    DO_MAX_SAMPLES     = 8192;
constexpr int    DO_MIN_PEAK_SAMPS  = 16;
constexpr int    DO_MIN_JUMP_BINS   = 2;     /* >= 4x step jump */
constexpr int    DO_MAX_JUMP_BINS   = 6;     /* <= 64x classical step jump (quality-gated: 4 default, 5 if res<=0.09, 6 if res<=0.05) */
constexpr int    DO_MAX_JUMP_BINS_ML = 8;    /* <= 256x ML-validated step jump (strict op0 collective inner+outer gate only) */
constexpr int    DO_N_SUB_CLASSES   = 6;     /* 16 / 32 / 64 / 128 / 256 / 512 KDK substeps */
constexpr int    DO_MIN_DEEP_PARTS  = 4;     /* minimum deep-rung particles to open a window */
constexpr int    DO_SHELL_SUPP_TGT  = 256;   /* supplement fit samples from bin==best_b when n_deep < this */
constexpr double DO_PEAK_REL_MAX    = 0.35;  /* unified relative acceleration residual threshold */
constexpr double DO_MAX_DEEP_FRAC   = 0.18;  /* classical: promote up to 18% deepest collisionless particles */
constexpr double DO_MAX_DEEP_FRAC_ML = 0.45; /* ML-validated op0: promote up to 45% deepest collisionless particles */
constexpr double DO_SMOOTH_REG      = 1.0e-2;

struct ParticleKey
{
    MyIDType id;
    MyIDType child;
    unsigned int gen;
    bool operator<(const ParticleKey &o) const {
        if(id != o.id) return id < o.id;
        if(child != o.child) return child < o.child;
        return gen < o.gen;
    }
    bool operator==(const ParticleKey &o) const {
        return id == o.id && child == o.child && gen == o.gen;
    }
};

static inline ParticleKey make_pkey(int i)
{
    ParticleKey k{};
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

#ifdef ML_NEURAL_POTENTIAL
/* Field-wise FNV-1a hash of ParticleKey (immune to trailing struct padding bytes). */
static inline uint64_t hash_pkey(const ParticleKey &k, uint64_t seed)
{
    uint64_t h = ml_fnv1a64_bytes(&k.id, sizeof(k.id), seed);
    h = ml_fnv1a64_bytes(&k.child, sizeof(k.child), h);
    h = ml_fnv1a64_bytes(&k.gen, sizeof(k.gen), h);
    return h;
}
#endif

static inline Vec3<double> do_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

static inline bool do_is_eligible(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t < 1 || t > 4) {return false;}
#ifdef DM_SIDM
    if(t == 1) {return false;}
#endif
#ifdef GRAIN_FLUID
    if(t == 3) {return false;}
#endif
#ifdef HERMITE_INTEGRATION
    if(eligible_for_hermite(i, P)) {return false;}
#endif
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(is_particle_a_special_zoom_target(i)) {return false;}
#endif
#if defined(STELLAR_DILATION_LOCAL_FRAME) || defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) || defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY)
    if(t == 4) {return false;}
#endif
#ifdef GALSF
    /* Exclude young (<50 Myr) feedback-clock stars (Type 4; and Type 2/3 in non-comoving disk/bulge runs if feedback-active) */
    if(t == 4 || (!All.ComovingIntegrationOn && (t == 2 || t == 3))) {
        const double age_gyr = evaluate_stellar_age_Gyr(i);
        if(age_gyr < 0.05) {return false;}
    }
#endif
    return true;
}

static bool solve_spd_cholesky_do(const double *A_in, const double *b, double *x, int n)
{
    double L[DO_N_PARAMS * DO_N_PARAMS];
    for(int i = 0; i < n * n; i++) {L[i] = 0.0;}
    for(int i = 0; i < n; i++) {
        for(int j = 0; j <= i; j++) {
            double s = A_in[i * n + j];
            for(int k = 0; k < j; k++) {s -= L[i * n + k] * L[j * n + k];}
            if(i == j) {
                if(!(s > 1.0e-30)) {return false;}
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    double y[DO_N_PARAMS];
    for(int i = 0; i < n; i++) {
        double s = b[i];
        for(int k = 0; k < i; k++) {s -= L[i * n + k] * y[k];}
        y[i] = s / L[i * n + i];
    }
    for(int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for(int k = i + 1; k < n; k++) {s -= L[k * n + i] * x[k];}
        x[i] = s / L[i * n + i];
    }
    return true;
}

struct SampleRec
{
    double pos[3];
    double vel[3];
    double acc[3];
    double anorm;
    double soft;
    ParticleKey key;
    int    is_deep; /* 1 = effective_bin < best_b (eligible seed); 0 = active bin==best_b shell sample */
};

static inline bool do_soft_compat(double soft, double soft_ref)
{
    return std::isfinite(soft) && std::isfinite(soft_ref) && soft >= 0.5 * soft_ref && soft <= 2.0 * soft_ref;
}

struct LearnedPeak
{
    Vec3<double> ctr;
    Vec3<double> v_ctr;
    Vec3<double> a0;
    double T0[3][3];
    double log_r[DO_N_KNOTS];
    double r_knots[DO_N_KNOTS];
    double g_knots[DO_N_KNOTS];
    double r_min, r_max, r_promote_max, a_scale;
    double soft_med, v_scale;
    double inner_gamma; /* inner radial force slope: 1 for a harmonic core, 0.5 for a shallower continuation */
    double med_rel_res;
    double omega_p[3];  /* co-rotating pattern angular velocity (non-comoving bars; {0,0,0} otherwise) */
    int    is_bar;      /* 1 if core triaxiality eta > 0.15 (caps initial jump to <=16x to resolve pattern phase) */
    int    valid;
    int    rescued_by_op0; /* 1 if peak required op0 neural residual to pass DO_PEAK_REL_MAX */
    int    neural_slot;    /* op0 slot index (0..DO_MAX_PEAKS-1), -1 => default peak index k */

    KOKKOS_INLINE_FUNCTION
    bool has_rotation() const
    {
        return (omega_p[0]*omega_p[0] + omega_p[1]*omega_p[1] + omega_p[2]*omega_p[2]) > 1.0e-24;
    }

    KOKKOS_INLINE_FUNCTION
    void eval_accel_dev(double px, double py, double pz,
                        double cx, double cy, double cz,
                        int wx, int wy, int wz, double bx, double by, double bz,
                        double &ax, double &ay, double &az) const
    {
        double dx = px - cx;
        double dy = py - cy;
        double dz = pz - cz;
        if(wx && bx > 0.0) { if(dx > 0.5*bx) dx -= bx; else if(dx < -0.5*bx) dx += bx; }
        if(wy && by > 0.0) { if(dy > 0.5*by) dy -= by; else if(dy < -0.5*by) dy += by; }
        if(wz && bz > 0.0) { if(dz > 0.5*bz) dz -= bz; else if(dz < -0.5*bz) dz += bz; }
        const double r = sqrt(dx*dx + dy*dy + dz*dz);
        const double r_safe = (r > 1.0e-12) ? r : 1.0e-12;
        double g = 0.0;
        if(r <= r_knots[0]) {
            const double r0s = (r_knots[0] > 1.0e-12) ? r_knots[0] : 1.0e-12;
            const double u = r_safe / r0s;
            g = g_knots[0] * pow(u, inner_gamma);
        } else if(r >= r_knots[DO_N_KNOTS - 1]) {
            const double rr = r_knots[DO_N_KNOTS - 1] / r_safe;
            g = g_knots[DO_N_KNOTS - 1] * rr * rr;
        } else {
            const double lr = log(r_safe);
            const double frac = (lr - log_r[0]) / (log_r[DO_N_KNOTS - 1] - log_r[0]) * (DO_N_KNOTS - 1);
            int idx = (int)floor(frac);
            if(idx < 0) {idx = 0;}
            if(idx >= DO_N_KNOTS - 1) {idx = DO_N_KNOTS - 2;}
            const double t = (lr - log_r[idx]) / (log_r[idx + 1] - log_r[idx]);
            g = (1.0 - t) * g_knots[idx] + t * g_knots[idx + 1];
        }
        const double inv_r = -g / r_safe;
        ax = inv_r * dx + a0[0] + T0[0][0]*dx + T0[0][1]*dy + T0[0][2]*dz;
        ay = inv_r * dy + a0[1] + T0[1][0]*dx + T0[1][1]*dy + T0[1][2]*dz;
        az = inv_r * dz + a0[2] + T0[2][0]*dx + T0[2][1]*dy + T0[2][2]*dz;
    }

    Vec3<double> eval_accel_at_ctr(const Vec3<double> &pos, const Vec3<double> &c_now) const
    {
        const Vec3<double> dx = do_min_image(pos, c_now);
        const double r = dx.norm();
        const double r_safe = std::max(r, 1.0e-12);
        double g = 0.0;
        if(r <= r_knots[0]) {
            const double u = r_safe / std::max(r_knots[0], 1.0e-12);
            g = g_knots[0] * pow(u, inner_gamma);
        } else if(r >= r_knots[DO_N_KNOTS - 1]) {
            const double rr = r_knots[DO_N_KNOTS - 1] / r_safe;
            g = g_knots[DO_N_KNOTS - 1] * rr * rr;
        } else {
            const double lr = log(r_safe);
            const double frac = (lr - log_r[0]) / (log_r[DO_N_KNOTS - 1] - log_r[0]) * (DO_N_KNOTS - 1);
            int idx = (int)floor(frac);
            if(idx < 0) {idx = 0;}
            if(idx >= DO_N_KNOTS - 1) {idx = DO_N_KNOTS - 2;}
            const double t = (lr - log_r[idx]) / (log_r[idx + 1] - log_r[idx]);
            g = (1.0 - t) * g_knots[idx] + t * g_knots[idx + 1];
        }
        const double inv_r = -g / r_safe;
        return Vec3<double>{
            inv_r * dx[0] + a0[0] + T0[0][0]*dx[0] + T0[0][1]*dx[1] + T0[0][2]*dx[2],
            inv_r * dx[1] + a0[1] + T0[1][0]*dx[0] + T0[1][1]*dx[1] + T0[1][2]*dx[2],
            inv_r * dx[2] + a0[2] + T0[2][0]*dx[0] + T0[2][1]*dx[1] + T0[2][2]*dx[2]
        };
    }
};

static inline bool do_concentric_species(const LearnedPeak &a, const LearnedPeak &b, double dist)
{
    return dist < 0.15 * std::min(a.r_max, b.r_max) &&
           dist < 2.0 * std::max(a.soft_med, b.soft_med) &&
           !do_soft_compat(a.soft_med, b.soft_med);
}

static bool fit_peak_potential(const std::vector<SampleRec> &samps,
                               const std::vector<int> &idx_list,
                               const Vec3<double> &ctr,
                               const Vec3<double> &v_ctr,
                               const Vec3<double> &a_com,
                               double r_min, double r_max,
                               LearnedPeak &pk)
{
    pk.med_rel_res = 0.0;
    pk.valid = 0;
    const int N = (int)idx_list.size();
    if(N < DO_MIN_PEAK_SAMPS || !(r_max > r_min * 1.5)) {return false;}
    pk.ctr   = ctr;
    pk.v_ctr = v_ctr;
    pk.a0    = a_com;
    pk.r_min = r_min;
    pk.r_max = r_max;
    pk.r_promote_max = 1.5 * r_max;
    pk.inner_gamma = 1.0;
    pk.omega_p[0] = pk.omega_p[1] = pk.omega_p[2] = 0.0;

    std::vector<double> w(N, 1.0);
    std::vector<double> an_arr(N);
    for(int n = 0; n < N; n++) {
        const SampleRec &sr = samps[idx_list[n]];
        const double ax = sr.acc[0] - pk.a0[0];
        const double ay = sr.acc[1] - pk.a0[1];
        const double az = sr.acc[2] - pk.a0[2];
        an_arr[n] = sqrt(ax*ax + ay*ay + az*az);
    }
    std::sort(an_arr.begin(), an_arr.end());
    const double a_scale = an_arr[N / 2] + 1.0e-30;
    pk.a_scale = a_scale;

    /* Huber-reweighted 3x3 force-ray intersection center refinement:
     * For any central potential (including softened cores where |a| peaks on a shell at r ~ soft),
     * every particle's internal force vector a_int = a - a_com points directly through the true
     * potential center c: minimize sum w_i ||(I - a_hat a_hat^T)(c - x_i)||^2.
     * Eliminates shrinking-sphere median jitter |dc| ~ 0.003-0.015 (which otherwise causes Brownian
     * random-walk heating 0.5*M*w^2*|dc|^2 per window and rejects core particles from promotion). */
    {
        std::vector<double> deep_r;
        deep_r.reserve(N);
        for(int n = 0; n < N; n++) {
            const SampleRec &sr = samps[idx_list[n]];
            if(!sr.is_deep) {continue;}
            deep_r.push_back(do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, ctr).norm());
        }
        /* With too few deep samples to refine the center, continue fitting at ctr. */
        if((int)deep_r.size() >= DO_MIN_PEAK_SAMPS) {
            const auto quartile = deep_r.begin() + (deep_r.size() - 1) / 4;
            std::nth_element(deep_r.begin(), quartile, deep_r.end());
            double r_ray_max = *quartile;
            const double r_ray_wide = 0.5 * r_max;
            const double r_soft    = std::max(2.0 * r_min, 1.0e-6);
            const double a_ray_min = 0.15 * a_scale;
            Vec3<double> c_cur = pk.ctr;
            std::vector<double> dperp_buf;
            dperp_buf.reserve(N);
            double h_del = 1.0e300;
            for(int rit = 0; rit < 3;) {
                double A[9] = {0.0};
                double b[3] = {0.0};
                int n_used = 0;
                dperp_buf.clear();
                for(int n = 0; n < N; n++) {
                    const SampleRec &sr = samps[idx_list[n]];
                    const Vec3<double> d = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, c_cur);
                    const double r = d.norm();
                    if(!sr.is_deep || r < 1.0e-12 || r > r_ray_max) {continue;}
                    const Vec3<double> ai{sr.acc[0] - pk.a0[0], sr.acc[1] - pk.a0[1], sr.acc[2] - pk.a0[2]};
                    const double an = ai.norm();
                    if(!(an >= a_ray_min)) {continue;}
                    const Vec3<double> ah = ai * (1.0 / an);
                    const double proj = d[0]*ah[0] + d[1]*ah[1] + d[2]*ah[2];
                    const double px = d[0] - proj*ah[0], py = d[1] - proj*ah[1], pz = d[2] - proj*ah[2];
                    const double dp = sqrt(px*px + py*py + pz*pz);
                    dperp_buf.push_back(dp);
                    const double wh = (dp <= h_del) ? 1.0 : (h_del / std::max(dp, 1.0e-30));
                    const double wt = wh / (r*r + r_soft*r_soft);
                    for(int p = 0; p < 3; p++) {
                        for(int q = 0; q < 3; q++) {
                            const double Ppq = ((p == q) ? 1.0 : 0.0) - ah[p] * ah[q];
                            A[3 * p + q] += wt * Ppq;
                            b[p] += wt * Ppq * d[q];
                        }
                    }
                    n_used++;
                }
                if(n_used < DO_MIN_PEAK_SAMPS) {
                    if(r_ray_max >= r_ray_wide) {break;}
                    r_ray_max = r_ray_wide;
                    continue;
                }
                const double tr = A[0] + A[4] + A[8];
                if(!(tr > 1.0e-30) || std::min(A[0], std::min(A[4], A[8])) < 0.05 * tr) {break;}
                /* Exact symmetric 3x3 determinant bound catches coplanar/collinear off-diagonal
                 * singularities (for PSD A, det <= lam_min * (tr/2)^2 => det >= 1e-4*(tr/3)^3
                 * guarantees well-conditioned smallest eigenvalue; Codex P1-3). */
                const double det = A[0] * (A[4] * A[8] - A[5] * A[7])
                                 - A[1] * (A[3] * A[8] - A[5] * A[6])
                                 + A[2] * (A[3] * A[7] - A[4] * A[6]);
                const double tr3 = tr * (1.0 / 3.0);
                if(!(det >= 1.0e-4 * tr3 * tr3 * tr3)) {break;}
                const double reg = 1.0e-8 * tr;
                A[0] += reg; A[4] += reg; A[8] += reg;
                double dc[3] = {0.0, 0.0, 0.0};
                if(!solve_spd_cholesky_do(A, b, dc, 3)) {break;}
                Vec3<double> step{dc[0], dc[1], dc[2]};
                Vec3<double> c_next = c_cur + step;
                const Vec3<double> tot_shift = do_min_image(c_next, ctr);
                const double max_shift = 0.25 * r_max;
                if(tot_shift.norm() > max_shift) {
                    c_next = ctr + tot_shift * (max_shift / tot_shift.norm());
                }
                c_cur = c_next;
                rit++;
                if(!dperp_buf.empty()) {
                    std::sort(dperp_buf.begin(), dperp_buf.end());
                    h_del = std::max(1.5 * dperp_buf[dperp_buf.size() / 2], 1.0e-4 * r_max);
                }
            }
            /* Accept c_cur strictly if it reduces unweighted perpendicular-ray residual over core rays */
            double obj_old = 0.0, obj_new = 0.0;
            int n_chk_ray = 0;
            for(int n = 0; n < N; n++) {
                const SampleRec &sr = samps[idx_list[n]];
                const Vec3<double> p{sr.pos[0], sr.pos[1], sr.pos[2]};
                const Vec3<double> d0 = do_min_image(p, ctr);
                const double r0 = d0.norm();
                if(!sr.is_deep || r0 < 1.0e-12 || r0 > r_ray_max) {continue;}
                const Vec3<double> ai{sr.acc[0] - pk.a0[0], sr.acc[1] - pk.a0[1], sr.acc[2] - pk.a0[2]};
                const double an = ai.norm();
                if(!(an >= a_ray_min)) {continue;}
                const Vec3<double> ah = ai * (1.0 / an);
                const double w0 = 1.0 / (r0*r0 + r_soft*r_soft);
                const double pr0 = d0[0]*ah[0] + d0[1]*ah[1] + d0[2]*ah[2];
                const Vec3<double> d1 = do_min_image(p, c_cur);
                const double pr1 = d1[0]*ah[0] + d1[1]*ah[1] + d1[2]*ah[2];
                obj_old += w0 * std::max(0.0, d0.norm_sq() - pr0*pr0);
                obj_new += w0 * std::max(0.0, d1.norm_sq() - pr1*pr1);
                n_chk_ray++;
            }
            if(n_chk_ray >= DO_MIN_PEAK_SAMPS && obj_new < obj_old) {
                pk.ctr = c_cur;
                std::vector<double> r_ref(N);
                for(int n = 0; n < N; n++) {
                    const SampleRec &sr = samps[idx_list[n]];
                    r_ref[n] = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr).norm();
                }
                std::sort(r_ref.begin(), r_ref.end());
                r_min = std::max(r_ref[std::min(N - 1, 4)], 1.0e-5);
                r_max = std::max(r_ref[N - 1] * 1.15, r_min * 2.0);
                pk.r_min = r_min;
                pk.r_max = r_max;
            }
        }
    }

    const double lr0 = log(r_min), lr1 = log(r_max);
    for(int k = 0; k < DO_N_KNOTS; k++) {
        pk.log_r[k] = lr0 + (lr1 - lr0) * ((double)k / (DO_N_KNOTS - 1));
        pk.r_knots[k] = exp(pk.log_r[k]);
    }

    /* Precompute invariant radial basis & geometry once after center refinement (eliminates 14x
     * redundant log/sqrt/min_image calls across IRLS iterations) and parallelize ATA/ATy via
     * deterministic per-thread OpenMP reduction on rank 0. */
    struct PreBasis {
        double dx[3], rh[3], yd[3], b0, b1, r2;
        int k0, k1;
    };
    std::vector<PreBasis> pre(N);
    const double a_floor = 0.05 * a_scale;
    std::vector<double> inv_a(N);
    double sum_inv_a2 = 0.0;
    double sum_r2_inv_a2 = 0.0;
    const double inv_dlr = (double)(DO_N_KNOTS - 1) / (lr1 - lr0);
    const double r_kn0 = std::max(pk.r_knots[0], 1.0e-12);
    const double r_kn1 = pk.r_knots[DO_N_KNOTS - 1];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(N >= 2048)
#endif
    for(int n = 0; n < N; n++) {
        const SampleRec &sr = samps[idx_list[n]];
        const Vec3<double> dx = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
        const double r2 = dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2];
        const double r = sqrt(r2);
        const double r_safe = std::max(r, 1.0e-12);
        const double inv_r = 1.0 / r_safe;
        PreBasis pb;
        pb.dx[0] = dx[0]; pb.dx[1] = dx[1]; pb.dx[2] = dx[2];
        pb.rh[0] = dx[0] * inv_r; pb.rh[1] = dx[1] * inv_r; pb.rh[2] = dx[2] * inv_r;
        pb.yd[0] = sr.acc[0] - pk.a0[0];
        pb.yd[1] = sr.acc[1] - pk.a0[1];
        pb.yd[2] = sr.acc[2] - pk.a0[2];
        pb.r2 = r2;
        if(r <= pk.r_knots[0]) {
            pb.k0 = 0; pb.k1 = 1;
            pb.b0 = r / r_kn0;
            pb.b1 = 0.0;
        } else if(r >= r_kn1) {
            pb.k0 = DO_N_KNOTS - 2; pb.k1 = DO_N_KNOTS - 1;
            const double rr = r_kn1 * inv_r;
            pb.b0 = 0.0;
            pb.b1 = rr * rr;
        } else {
            const double lr = log(r_safe);
            int k0 = (int)floor((lr - lr0) * inv_dlr);
            if(k0 < 0) k0 = 0;
            if(k0 >= DO_N_KNOTS - 1) k0 = DO_N_KNOTS - 2;
            const double t = (lr - pk.log_r[k0]) / (pk.log_r[k0 + 1] - pk.log_r[k0]);
            pb.k0 = k0; pb.k1 = k0 + 1;
            pb.b0 = 1.0 - t; pb.b1 = t;
        }
        pre[n] = pb;
        const double yd_n = sqrt(pb.yd[0]*pb.yd[0] + pb.yd[1]*pb.yd[1] + pb.yd[2]*pb.yd[2]);
        const double a_den = std::max(yd_n, a_floor);
        /* Dimensionless weight O(1) prevents ATA pivot underflow (<1e-30) on high-accel SMBH cusps */
        inv_a[n] = a_scale / a_den;
        w[n] = 1.0;
    }
    /* Deterministic serial scalar sums (thread-count-invariant regularization; Codex P2-1) */
    for(int n = 0; n < N; n++) {
        const double ia2 = inv_a[n] * inv_a[n];
        sum_inv_a2 += ia2;
        sum_r2_inv_a2 += pre[n].r2 * ia2;
    }
    double mean_inv_a2 = sum_inv_a2 / (double)std::max(N, 1);

    double c[DO_N_PARAMS] = {0.0};
    double ATA[DO_N_PARAMS * DO_N_PARAMS];
    double ATy[DO_N_PARAMS];
    std::vector<double> rn(N), rn_s(N);
#ifdef _OPENMP
    const int n_thr = (N >= 2048) ? omp_get_max_threads() : 1;
#else
    const int n_thr = 1;
#endif
    std::vector<double> thr_ATA((size_t)n_thr * DO_N_PARAMS * DO_N_PARAMS);
    std::vector<double> thr_ATy((size_t)n_thr * DO_N_PARAMS);

    for(int iter = 0; iter <= DO_N_IRLS; iter++) {
        memset(ATA, 0, sizeof(ATA));
        memset(ATy, 0, sizeof(ATy));

        if(n_thr > 1) {
            std::fill(thr_ATA.begin(), thr_ATA.end(), 0.0);
            std::fill(thr_ATy.begin(), thr_ATy.end(), 0.0);
#ifdef _OPENMP
#pragma omp parallel num_threads(n_thr)
            {
                const int tid = omp_get_thread_num();
                double *lA = thr_ATA.data() + (size_t)tid * DO_N_PARAMS * DO_N_PARAMS;
                double *ly = thr_ATy.data() + (size_t)tid * DO_N_PARAMS;
#pragma omp for schedule(static)
                for(int n = 0; n < N; n++) {
                    const PreBasis &pb = pre[n];
                    const double wk = w[n] * inv_a[n] * inv_a[n];
                    const int cols[3][6] = {
                        {pb.k0, pb.k1, DO_N_KNOTS + 0, DO_N_KNOTS + 2, DO_N_KNOTS + 3, -1},
                        {pb.k0, pb.k1, DO_N_KNOTS + 1, DO_N_KNOTS + 2, DO_N_KNOTS + 4, -1},
                        {pb.k0, pb.k1, DO_N_KNOTS + 0, DO_N_KNOTS + 1, DO_N_KNOTS + 3, DO_N_KNOTS + 4}
                    };
                    const double vals[3][6] = {
                        {-pb.b0 * pb.rh[0], -pb.b1 * pb.rh[0],  pb.dx[0],  pb.dx[1], pb.dx[2], 0.0},
                        {-pb.b0 * pb.rh[1], -pb.b1 * pb.rh[1],  pb.dx[1],  pb.dx[0], pb.dx[2], 0.0},
                        {-pb.b0 * pb.rh[2], -pb.b1 * pb.rh[2], -pb.dx[2], -pb.dx[2], pb.dx[0], pb.dx[1]}
                    };
                    const int nlen[3] = {5, 5, 6};
                    for(int d = 0; d < 3; d++) {
                        const double yd = pb.yd[d];
                        for(int a = 0; a < nlen[d]; a++) {
                            const int ca = cols[d][a];
                            const double wva = wk * vals[d][a];
                            ly[ca] += wva * yd;
                            for(int b = 0; b < nlen[d]; b++) {
                                lA[ca * DO_N_PARAMS + cols[d][b]] += wva * vals[d][b];
                            }
                        }
                    }
                }
            }
#endif
            for(int t = 0; t < n_thr; t++) {
                const double *lA = thr_ATA.data() + (size_t)t * DO_N_PARAMS * DO_N_PARAMS;
                const double *ly = thr_ATy.data() + (size_t)t * DO_N_PARAMS;
                for(int q = 0; q < DO_N_PARAMS * DO_N_PARAMS; q++) {ATA[q] += lA[q];}
                for(int q = 0; q < DO_N_PARAMS; q++) {ATy[q] += ly[q];}
            }
        } else {
            for(int n = 0; n < N; n++) {
                const PreBasis &pb = pre[n];
                const double wk = w[n] * inv_a[n] * inv_a[n];
                const int cols[3][6] = {
                    {pb.k0, pb.k1, DO_N_KNOTS + 0, DO_N_KNOTS + 2, DO_N_KNOTS + 3, -1},
                    {pb.k0, pb.k1, DO_N_KNOTS + 1, DO_N_KNOTS + 2, DO_N_KNOTS + 4, -1},
                    {pb.k0, pb.k1, DO_N_KNOTS + 0, DO_N_KNOTS + 1, DO_N_KNOTS + 3, DO_N_KNOTS + 4}
                };
                const double vals[3][6] = {
                    {-pb.b0 * pb.rh[0], -pb.b1 * pb.rh[0],  pb.dx[0],  pb.dx[1], pb.dx[2], 0.0},
                    {-pb.b0 * pb.rh[1], -pb.b1 * pb.rh[1],  pb.dx[1],  pb.dx[0], pb.dx[2], 0.0},
                    {-pb.b0 * pb.rh[2], -pb.b1 * pb.rh[2], -pb.dx[2], -pb.dx[2], pb.dx[0], pb.dx[1]}
                };
                const int nlen[3] = {5, 5, 6};
                for(int d = 0; d < 3; d++) {
                    const double yd = pb.yd[d];
                    for(int a = 0; a < nlen[d]; a++) {
                        const int ca = cols[d][a];
                        const double wva = wk * vals[d][a];
                        ATy[ca] += wva * yd;
                        for(int b = 0; b < nlen[d]; b++) {
                            ATA[ca * DO_N_PARAMS + cols[d][b]] += wva * vals[d][b];
                        }
                    }
                }
            }
        }
        /* Scale-consistent regularization: tiny diagonal ridge + local smoothness on sparsely
         * populated knots (scaled to local ATA diagonal so neither inner nor outer knots are biased),
         * and noise-scaled ridge on traceless T0 matched to relative-weighted sum(r^2 / a^2). */
        double kdiag[DO_N_KNOTS];
        for(int k = 0; k < DO_N_KNOTS; k++) {
            kdiag[k] = ATA[k * DO_N_PARAMS + k];
            ATA[k * DO_N_PARAMS + k] += std::max(1.0e-6 * kdiag[k], 1.0e-8 * mean_inv_a2);
        }
        for(int k = 1; k < DO_N_KNOTS - 1; k++) {
            const double dmin = std::min(kdiag[k - 1], std::min(kdiag[k], kdiag[k + 1]));
            const double sreg = (dmin > 0.0) ? (1.0e-3 * dmin) : (DO_SMOOTH_REG * mean_inv_a2);
            const int ids[3] = {k - 1, k, k + 1};
            const double v_s[3] = {1.0, -2.0, 1.0};
            for(int a = 0; a < 3; a++)
                for(int b = 0; b < 3; b++)
                    ATA[ids[a] * DO_N_PARAMS + ids[b]] += sreg * v_s[a] * v_s[b];
        }
        const double t_reg = std::max(0.05 * sum_r2_inv_a2, 1.0e-6 * r_max * r_max * mean_inv_a2);
        for(int m = DO_N_KNOTS; m < DO_N_PARAMS; m++) {ATA[m * DO_N_PARAMS + m] += t_reg;}

        if(!solve_spd_cholesky_do(ATA, ATy, c, DO_N_PARAMS)) {return false;}
        if(iter == DO_N_IRLS) {break;}

        for(int k = 0; k < DO_N_KNOTS; k++) {pk.g_knots[k] = std::max(0.0, c[k]);}
        pk.T0[0][0] = c[DO_N_KNOTS + 0];
        pk.T0[1][1] = c[DO_N_KNOTS + 1];
        pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
        pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
        pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
        pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(N >= 2048)
#endif
        for(int n = 0; n < N; n++) {
            const PreBasis &pb = pre[n];
            const double g = pb.b0 * pk.g_knots[pb.k0] + pb.b1 * pk.g_knots[pb.k1];
            const double apx = -g * pb.rh[0] + pk.T0[0][0]*pb.dx[0] + pk.T0[0][1]*pb.dx[1] + pk.T0[0][2]*pb.dx[2];
            const double apy = -g * pb.rh[1] + pk.T0[1][0]*pb.dx[0] + pk.T0[1][1]*pb.dx[1] + pk.T0[1][2]*pb.dx[2];
            const double apz = -g * pb.rh[2] + pk.T0[2][0]*pb.dx[0] + pk.T0[2][1]*pb.dx[1] + pk.T0[2][2]*pb.dx[2];
            const double ap_n = sqrt(apx*apx + apy*apy + apz*apz);
            const double a_den = std::max(ap_n, a_floor);
            inv_a[n] = a_scale / a_den;
            const double rx = apx - pb.yd[0];
            const double ry = apy - pb.yd[1];
            const double rz = apz - pb.yd[2];
            const double rv = sqrt(rx*rx + ry*ry + rz*rz) / a_den;
            rn[n] = rv;
            rn_s[n] = rv;
        }
        sum_inv_a2 = 0.0;
        sum_r2_inv_a2 = 0.0;
        for(int n = 0; n < N; n++) {
            const double ia2 = inv_a[n] * inv_a[n];
            sum_inv_a2 += ia2;
            sum_r2_inv_a2 += pre[n].r2 * ia2;
        }
        mean_inv_a2 = sum_inv_a2 / (double)std::max(N, 1);
        std::nth_element(rn_s.begin(), rn_s.begin() + N / 2, rn_s.end());
        const double delta = std::max(1.345 * rn_s[N / 2], 1.0e-3);
        for(int n = 0; n < N; n++) {
            w[n] = (rn[n] <= delta) ? 1.0 : (delta / std::max(rn[n], 1.0e-30));
        }
    }

    for(int k = 0; k < DO_N_KNOTS; k++) {pk.g_knots[k] = std::max(0.0, c[k]);}
    pk.T0[0][0] = c[DO_N_KNOTS + 0];
    pk.T0[1][1] = c[DO_N_KNOTS + 1];
    pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
    pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
    pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
    pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

    const auto relative_residual = [&](int n, double g) {
        const PreBasis &pb = pre[n];
        const double rx = (-g * pb.rh[0] + pk.T0[0][0]*pb.dx[0] + pk.T0[0][1]*pb.dx[1] + pk.T0[0][2]*pb.dx[2]) - pb.yd[0];
        const double ry = (-g * pb.rh[1] + pk.T0[1][0]*pb.dx[0] + pk.T0[1][1]*pb.dx[1] + pk.T0[1][2]*pb.dx[2]) - pb.yd[1];
        const double rz = (-g * pb.rh[2] + pk.T0[2][0]*pb.dx[0] + pk.T0[2][1]*pb.dx[1] + pk.T0[2][2]*pb.dx[2]) - pb.yd[2];
        /* The common acceleration a0 cancels. Normalize as in per-particle claiming. */
        return sqrt(rx*rx + ry*ry + rz*rz) / std::max(samps[idx_list[n]].anorm, 1.0e-30);
    };
    const double r0_sq = pk.r_knots[0] * pk.r_knots[0];
    const auto inner_force_half = [&](const PreBasis &pb) {
        return pk.g_knots[0] * sqrt(std::max(pb.b0, 1.0e-12 / r_kn0));
    };
    /* Keep the harmonic continuation unless the inner samples clearly favor a shallower
     * slope. Both slopes let the radial force go to zero at the center. */
    if(pk.g_knots[1] <= pk.g_knots[0] && pk.g_knots[0] > 0.0) {
        std::vector<double> rel_harmonic, rel_half;
        for(int n = 0; n < N; n++) {
            const PreBasis &pb = pre[n];
            if(pb.r2 >= r0_sq) {continue;}
            rel_harmonic.push_back(relative_residual(n, pb.b0 * pk.g_knots[0]));
            rel_half.push_back(relative_residual(n, inner_force_half(pb)));
        }
        if(rel_harmonic.size() >= 16) {
            const auto mid = rel_harmonic.size() / 2;
            std::nth_element(rel_harmonic.begin(), rel_harmonic.begin() + mid, rel_harmonic.end());
            std::nth_element(rel_half.begin(), rel_half.begin() + mid, rel_half.end());
            if(rel_harmonic[mid] > 0.0 && rel_half[mid] <= 0.75 * rel_harmonic[mid]) {pk.inner_gamma = 0.5;}
        }
    }

    std::vector<double> rels(N);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(N >= 2048)
#endif
    for(int n = 0; n < N; n++) {
        const PreBasis &pb = pre[n];
        const double g = (pb.r2 < r0_sq && pk.inner_gamma == 0.5)
                         ? inner_force_half(pb)
                         : (pb.b0 * pk.g_knots[pb.k0] + pb.b1 * pk.g_knots[pb.k1]);
        rels[n] = relative_residual(n, g);
    }
    int n_deep = 0;
    for(int n = 0; n < N; n++) {if(samps[idx_list[n]].is_deep) {n_deep++;}}
    const int n_med = (n_deep >= DO_MIN_PEAK_SAMPS) ? n_deep : N;
    if(n_deep >= DO_MIN_PEAK_SAMPS) {
        std::vector<double> deep_rels;
        deep_rels.reserve(n_deep);
        for(int n = 0; n < N; n++) {
            if(samps[idx_list[n]].is_deep) {deep_rels.push_back(rels[n]);}
        }
        std::nth_element(deep_rels.begin(), deep_rels.begin() + n_med / 2, deep_rels.end());
        pk.med_rel_res = deep_rels[n_med / 2];
    } else {
        std::nth_element(rels.begin(), rels.begin() + n_med / 2, rels.end());
        pk.med_rel_res = rels[n_med / 2];
    }
    pk.valid = (pk.med_rel_res <= DO_PEAK_REL_MAX) ? 1 : 0;
    return (pk.valid != 0);
}

struct MemberEntry
{
    int          pidx;
    ParticleKey  key;
    int          native_bin;
    int          peak_id;   /* -1 = smooth straggler */
    int          n_sub;
    uint8_t      used_op1 = 0;
    Vec3<double> x0;
    Vec3<double> v0;
    Vec3<double> a0_exact;
    Vec3<double> opening_residual{};
    Vec3<double> x_end;
    Vec3<double> v_end;
};

struct ClosingKeyBin
{
    ParticleKey key;
    int         native_bin;
    int         peak_id;
    int         substep_class;
};

struct SnapSavedEntry
{
    int          pidx;
    Vec3<double> pos;
    Vec3<double> vel;
};

static bool                       g_window_open = false;
static bool                       g_opening_this_step = false;
static int                        g_b_cut = 0;
static int                        g_max_jump_q = 0;
static bool                       g_window_ml_expanded = false;
static integertime                g_ti_open = 0;
static integertime                g_ti_close = 0;
static std::vector<LearnedPeak>   g_peaks;
static std::vector<MemberEntry>   g_members;
static std::vector<int>           g_idx_to_slot;

/* Carried P[i].dp indices for tree-rebuild deduplication (stamped with topology stamp) */
static std::vector<int>           g_carried_dp_idx;
static long long                  g_carried_dp_decomps = -1;
static long long                  g_carried_dp_rearranges = -1;

/* Closing-step mode-1 kick suppression state (full 3-tuple ParticleKey) */
static bool                       g_closing_this_step = false;
static bool                       g_closing_com_kick_applied = false;
static long long                  g_closing_decomps = -1;
static long long                  g_closing_rearranges = -1;
static std::vector<unsigned char> g_closing_mask;
static std::vector<int>           g_closing_native_bin;
static std::vector<int>           g_closing_pidx;
static std::vector<ClosingKeyBin> g_closing_kb_loc;
static std::vector<ClosingKeyBin> g_closing_kb_glob;

static inline bool closing_layout_changed()
{
    long long decomps, rearranges;
    ghost_exchange_topology_stamp(&decomps, &rearranges);
    return decomps != g_closing_decomps || rearranges != g_closing_rearranges;
}

static const ClosingKeyBin *find_closing_key(int i)
{
    if(i < 0 || i >= NumPart || !do_is_eligible(i)) {return nullptr;}
    const ParticleKey key = make_pkey(i);
    const auto it = std::lower_bound(g_closing_kb_glob.begin(), g_closing_kb_glob.end(), key,
        [](const ClosingKeyBin &a, const ParticleKey &b) {return a.key < b;});
    return it != g_closing_kb_glob.end() && it->key == key ? &*it : nullptr;
}

static void gather_closing_keys()
{
    if(!g_closing_kb_glob.empty()) {return;}
    if(NTask == 1) {
        g_closing_kb_glob = g_closing_kb_loc;
    } else {
        const int loc_n = (int)g_closing_kb_loc.size();
        std::vector<int> counts(NTask, 0), displs(NTask, 0);
        MPI_Allgather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        long long tot_n = 0;
        for(int r = 0; r < NTask; r++) {displs[r] = (int)tot_n; tot_n += counts[r];}
        g_closing_kb_glob.resize((size_t)tot_n);

        MPI_Datatype mpi_kb;
        MPI_Type_contiguous((int)sizeof(ClosingKeyBin), MPI_BYTE, &mpi_kb);
        MPI_Type_commit(&mpi_kb);
        MPI_Allgatherv(g_closing_kb_loc.data(), loc_n, mpi_kb,
                      g_closing_kb_glob.data(), counts.data(), displs.data(), mpi_kb, MPI_COMM_WORLD);
        MPI_Type_free(&mpi_kb);
    }
    std::sort(g_closing_kb_glob.begin(), g_closing_kb_glob.end(),
              [](const ClosingKeyBin &a, const ClosingKeyBin &b) {return a.key < b.key;});
}

struct OpeningPeakCOM
{
    Vec3<double> accel;
    Vec3<double> ctr;
    double mass;
    double count;
    double soft_med;
    integertime ti_open;
    Vec3<double> dx;
    Vec3<double> vel;
    double substep_mass_fraction[DO_N_SUB_CLASSES];
    Vec3<double> closing_center[DO_N_SUB_CLASSES];
    bool opening_residual_valid;
};
static OpeningPeakCOM g_opening_com[DO_MAX_PEAKS];
static int g_opening_com_count = 0;
static double g_closing_drift = 0.0;
static double g_opening_dk_half = 0.0;
static double g_closing_dk_half = 0.0;

/* Cached global eligible collisionless count (refreshed only on globally-synced full-active steps or init) */
static long long                  g_cached_tot_coll = -1;

/* Snapshot temporary state */
static std::vector<SnapSavedEntry> g_snap_saved;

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

static long long g_stat_windows = 0;
static long long g_stat_early_closes = 0;
static long long g_stat_promoted_parts = 0;
static long long g_stat_peaks_fit = 0;
static long long g_stat_stragglers = 0;
static long long g_stat_rot_windows = 0;
static long long g_stat_rej_r = 0, g_stat_rej_rel = 0;
static long long g_stat_fit_attempts = 0, g_stat_fit_ok = 0, g_stat_fit_rej_med = 0;
static double    g_time_fit = 0.0;
static double    g_time_sub = 0.0;
static double    g_time_sub_kern = 0.0;
static long long g_stat_qcap[5] = {0, 0, 0, 0, 0}; /* bins 4, 5, 6, 7, 8 */
static long long g_stat_op0_boost = 0;
static long long g_stat_op0_rescue = 0;
static long long g_stat_op0_expand_ok = 0;
static long long g_stat_op0_expand_rej = 0;
#ifdef ML_NEURAL_POTENTIAL
static long long g_stat_op1_dkd2_wins = 0;
static uint64_t  g_failed_expand_sig[TIMEBINS] = {0ULL};
static long long g_failed_expand_win[TIMEBINS] = {0};
static bool      g_has_failed_expand_sig[TIMEBINS] = {false};
#endif

/* Persistent bounded device pools via SSOT ml_device_arena.h (LayoutRight, pinned host, WithoutInitializing). */
using DOExecSpace = ml_arena::ExecSpace;
#if defined(KOKKOS_ENABLE_HIP)
using DORangePolicy = Kokkos::RangePolicy<DOExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
using DORangePolicy = Kokkos::RangePolicy<DOExecSpace>;
#endif
static constexpr int DO_SCHED_TOT = 16 + 32 + 64 + 128 + 256 + 512; /* 1008 packed entries */
static constexpr int do_sched_off[DO_N_SUB_CLASSES] = {0, 16, 48, 112, 240, 496};
static ml_arena::DeviceBuf1D<LearnedPeak>                                       g_do_peaks;
static Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, DOExecSpace>  g_do_dev_sched;
static Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_do_h_sched;
static bool                                                                     g_do_sched_inited = false;

static inline int do_nsub_class(int n_sub)
{
    if(n_sub <= 16)   {return 0;}
    if(n_sub <= 32)   {return 1;}
    if(n_sub <= 64)   {return 2;}
    if(n_sub <= 128)  {return 3;}
    if(n_sub <= 256)  {return 4;}
    return 5;
}
static ml_arena::DeviceBuf2D<double, 9>                                              g_do_in;
static ml_arena::DeviceBuf2D<int, 3>                                                 g_do_meta;
static ml_arena::DeviceBuf2D<double, 6>                                              g_do_out;

static constexpr int     DO_MAX_RESCUE_SLOTS = 4;
static constexpr int     DO_BASE_SLOTS       = 6; /* slots 0..5: classical-scale peaks */
static constexpr int     DO_SPEC_SLOT_OFF    = 6; /* slots 6..11: dedicated expanded-scale (q>=7) op0 models */
static constexpr int     DO_RESCUE_SLOT_OFF  = DO_SPEC_SLOT_OFF + DO_BASE_SLOTS; /* slots 12..15: op0 rescue tail */

#ifdef ML_NEURAL_POTENTIAL
static inline int do_spec_slot_for_base(int base_slot)
{
    if(base_slot >= 0 && base_slot < DO_BASE_SLOTS) {return DO_SPEC_SLOT_OFF + base_slot;}
    if(base_slot >= DO_SPEC_SLOT_OFF && base_slot < DO_SPEC_SLOT_OFF + DO_BASE_SLOTS) {return base_slot;}
    return -1;
}

/* MPI-consistent multi-peak neural residual state (all ranks hold identical g_active_neural[k]
 * and collective g_use_neural_pk[k] broadcast from owner rank k % NTask BEFORE promotion). */
static MLNeuralPotential g_active_neural[DO_MAX_PEAKS];
static MLNeuralPotential g_slot_neural[DO_MAX_PEAKS];
static int               g_use_neural_pk[DO_MAX_PEAKS] = {0};
static int               g_use_neural_kind[DO_MAX_PEAKS] = {0}; /* 0=spline, 1=full op0, 2=compact op0 */

/* Encode potential baseline operator identity + slot into op1_flow meta.omega[1]:
 *   -1        = classical radial spline
 *   0..15     = full op0 (preserves 100% compatibility with historical GML2 restart records)
 *   1000..1015 = compact op0 (strictly disjoint from spline and full op0) */
static inline double do_op1_baseline_slot_code(int use_kind, int neural_slot)
{
    if(use_kind == 1) {return (double)neural_slot;}
    if(use_kind == 2) {return (double)(neural_slot + 1000);}
    return -1.0;
}
struct RejRescueCand { LearnedPeak pk; int slot_id; };
static std::vector<RejRescueCand> g_rej_rescue_cands;
static double            g_hyb_med_rel[DO_MAX_PEAKS] = {
    1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0
};
static long long         g_neural_win_count = 0;
static long long         g_neural_last_enq_win[DO_MAX_PEAKS] = {
    -1000,-1000,-1000,-1000,-1000,-1000,-1000,-1000,
    -1000,-1000,-1000,-1000,-1000,-1000,-1000,-1000
};
static int               g_neural_init_tries[DO_MAX_PEAKS] = {0};
static int               g_neural_oor_streak[DO_MAX_PEAKS] = {0};
static int               g_peak_used_op1_flow[DO_MAX_PEAKS] = {0};
static int               g_peak_op1_streak[DO_MAX_PEAKS] = {0};
static int               g_op1_consec_fail[DO_MAX_PEAKS] = {0};
static long long         g_op1_next_try_win[DO_MAX_PEAKS] = {0};
static uint64_t          g_op1_last_seen_tok[DO_MAX_PEAKS] = {0};
static long long         g_stat_op1_windows = 0;
static long long         g_stat_op1_particles = 0;
static long long         g_stat_op1_refusals = 0;
static constexpr int DO_OP1_MAX_LOCAL_BATCH = 65536;
static constexpr int DO_OP1_MAX_TEAMS       = 64;
static ml_arena::DeviceBuf1D<MLNeuralPotential>                                      g_do_nn;
static ml_arena::DeviceBuf1D<int>                                                    g_do_use_nn;
static ml_arena::DeviceBuf1D<double>                                                 g_do_op1_mem;
static ml_arena::DeviceOnlyBuf1D<double>                                             g_do_op1_in;
static ml_arena::DeviceOnlyBuf1D<double>                                             g_do_op1_out;
static ml_arena::DeviceOnlyBuf1D<uint8_t>                                            g_do_op1_ood;
static ml_arena::DeviceBuf1D<double>                                                 g_do_op1_cand;
static ml_arena::DeviceBuf1D<double>                                                 g_do_op1_stat;
static std::vector<int>                                                              g_do_op1_mems;
static bool                                                                          g_do_op1_pools_alloc = false;

/* Out-of-line device neural evaluator prevents NVCC from hoisting all 353 weights (2,824 B)
 * onto thread-local stack across the serial KDK substep loop (fixes Claude v10 A1-2 4.1 KB spill). */
#if defined(__CUDACC__) || defined(__HIPCC__)
__noinline__
#endif
KOKKOS_FUNCTION
static void do_eval_nn_accel_noinline(const MLNeuralPotential * __restrict__ nn,
                                      double px, double py, double pz,
                                      double cx, double cy, double cz,
                                      int wx, int wy, int wz, double bx, double by, double bz,
                                      double &dax, double &day, double &daz)
{
    nn->eval_accel_dev(px, py, pz, cx, cy, cz, wx, wy, wz, bx, by, bz, dax, day, daz);
}
#endif

static void do_ensure_device_pools(int n_peaks, int n_mem)
{
    if(!g_do_sched_inited) {
        g_do_dev_sched = Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, DOExecSpace>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_do_sched"));
        g_do_h_sched   = Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_do_h_sched"));
        g_do_sched_inited = true;
    }
    const int need_pk = std::max(n_peaks, DO_MAX_PEAKS);
    g_do_peaks.ensure(need_pk, "ml_do_peaks", "ml_do_h_peaks", DO_MAX_PEAKS);
#ifdef ML_NEURAL_POTENTIAL
    g_do_nn.ensure(need_pk, "ml_do_nn", "ml_do_h_nn", DO_MAX_PEAKS);
    g_do_use_nn.ensure(need_pk, "ml_do_use_nn", "ml_do_h_use_nn", DO_MAX_PEAKS);
#endif
    g_do_in.ensure(n_mem, "ml_do_in", "ml_do_h_in", 1024);
    g_do_meta.ensure(n_mem, "ml_do_meta", "ml_do_h_meta", 1024);
    g_do_out.ensure(n_mem, "ml_do_out", "ml_do_h_out", 1024);
}

KOKKOS_INLINE_FUNCTION
static void do_eval_peak_corot_dev(const LearnedPeak &pk,
#ifdef ML_NEURAL_POTENTIAL
                                   const MLNeuralPotential * __restrict__ nn_ptr,
#endif
                                   double x, double y, double z,
                                   double cx, double cy, double cz,
                                   double dt_elap,
                                   int wx, int wy, int wz, double bx, double by, double bz,
                                   double &ax, double &ay, double &az)
{
    if(dt_elap != 0.0 && pk.has_rotation()) {
        double dx[3] = {x - cx, y - cy, z - cz};
        if(wx && bx > 0.0) { if(dx[0] > 0.5*bx) dx[0] -= bx; else if(dx[0] < -0.5*bx) dx[0] += bx; }
        if(wy && by > 0.0) { if(dx[1] > 0.5*by) dx[1] -= by; else if(dx[1] < -0.5*by) dx[1] += by; }
        if(wz && bz > 0.0) { if(dx[2] > 0.5*bz) dx[2] -= bz; else if(dx[2] < -0.5*bz) dx[2] += bz; }
        double dr[3];
        ml_rodrigues_rotate_dev(pk.omega_p, -dt_elap, dx, dr);
        pk.eval_accel_dev(cx + dr[0], cy + dr[1], cz + dr[2],
                          cx, cy, cz, 0, 0, 0, 0.0, 0.0, 0.0, ax, ay, az);
        double a_int[3] = {ax - pk.a0[0], ay - pk.a0[1], az - pk.a0[2]};
#ifdef ML_NEURAL_POTENTIAL
        if(nn_ptr != nullptr) {
            double dax = 0.0, day = 0.0, daz = 0.0;
            do_eval_nn_accel_noinline(nn_ptr,
                                      cx + dr[0], cy + dr[1], cz + dr[2],
                                      cx, cy, cz, 0, 0, 0, 0.0, 0.0, 0.0, dax, day, daz);
            a_int[0] += dax; a_int[1] += day; a_int[2] += daz;
        }
#endif
        double a_rot[3];
        ml_rodrigues_rotate_dev(pk.omega_p, dt_elap, a_int, a_rot);
        ax = a_rot[0] + pk.a0[0];
        ay = a_rot[1] + pk.a0[1];
        az = a_rot[2] + pk.a0[2];
    } else {
        pk.eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, ax, ay, az);
#ifdef ML_NEURAL_POTENTIAL
        if(nn_ptr != nullptr) {
            double dax = 0.0, day = 0.0, daz = 0.0;
            do_eval_nn_accel_noinline(nn_ptr, x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, dax, day, daz);
            ax += dax; ay += day; az += daz;
        }
#endif
    }
}

static inline Vec3<double> eval_peak_accel_host(int pk_id, const Vec3<double> &x,
                                                const Vec3<double> &c_now, double dt_elap = 0.0)
{
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
        0;
#else
        1;
#endif
    const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
        0;
#else
        1;
#endif
    const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
        0;
#else
        1;
#endif
    const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
    const int wx = 0, wy = 0, wz = 0;
    const double bx = 0.0, by = 0.0, bz = 0.0;
#endif
    const LearnedPeak &pk = g_peaks[pk_id];
#ifdef ML_NEURAL_POTENTIAL
    const MLNeuralPotential *nn_ptr = (pk_id >= 0 && pk_id < DO_MAX_PEAKS && g_use_neural_pk[pk_id])
        ? &g_active_neural[pk_id] : nullptr;
#endif
    double ax = 0.0, ay = 0.0, az = 0.0;
    do_eval_peak_corot_dev(pk,
#ifdef ML_NEURAL_POTENTIAL
                           nn_ptr,
#endif
                           x[0], x[1], x[2], c_now[0], c_now[1], c_now[2], dt_elap,
                           wx, wy, wz, bx, by, bz, ax, ay, az);
    return Vec3<double>{ax, ay, az};
}

#ifdef ML_NEURAL_POTENTIAL
static constexpr double DO_OP1_MIN_DT_N   = 1.0e-4;
static constexpr double DO_OP1_MAX_DT_N   = 0.25;
static constexpr double DO_OP1_DKD2_SPLIT = 0.06;

KOKKOS_INLINE_FUNCTION
static int do_op1_base_steps(double dt_n)
{
    return (dt_n > DO_OP1_DKD2_SPLIT) ? 2 : 1;
}

static inline double do_op1_mode_code(bool residual_valid, int n_base_steps)
{
    /* Encodes both baseline substep count and opening-residual flag inside meta.omega[0]:
     * 2/3 = 1-step DKD (no/with residual), 4/5 = 2-step DKD2 (no/with residual). */
    return (double)(2 * n_base_steps + (residual_valid ? 1 : 0));
}

static inline bool do_op1_member_smooth(const LearnedPeak &pk, const Vec3<double> &x0,
                                        const Vec3<double> &v0, double dt_drift)
{
    /* Member-specific smoothness & cusp-avoidance bound (shared by op1 training & inference):
     * compute the member's own relative speed |v - v_ctr| and conservative minimum radius over
     * the step r_min_est = r - max(0, -(dx . v_rel) / r) * dt_drift, requiring r_min_est >=
     * max(3.0 * max(|v_rel|, 0.5 * v_scale) * dt_drift, 4.0 * soft_med) so fast or inward-plunging
     * stars stay on exact GPU symplectic KDK while smooth outer orbits run op1_flow. */
    const Vec3<double> dx = do_min_image(x0, pk.ctr);
    const double r = dx.norm();
    if(!(r > 1.0e-30)) {return false;}
    const Vec3<double> vrel = v0 - pk.v_ctr;
    const double vmag = vrel.norm();
    const double v_rad = (dx[0] * vrel[0] + dx[1] * vrel[1] + dx[2] * vrel[2]) / r;
    const double v_in = (v_rad < 0.0) ? (-v_rad) : 0.0;
    const double r_min_est = r - v_in * dt_drift;
    const double step_dist = std::max(vmag, 0.5 * pk.v_scale) * dt_drift;
    return (r_min_est >= std::max(3.0 * step_dist, 4.0 * pk.soft_med));
}

/* Inline 1- or 2-step 2nd-order symplectic midpoint DKD baseline for op1_flow (shared by host training & device inference).
 * Delegates neural residual evaluation to zero-spill do_eval_nn_accel_noinline. */
KOKKOS_INLINE_FUNCTION
static void do_eval_op1_dkd_base_dev(const LearnedPeak &pk,
                                     const MLNeuralPotential * __restrict__ nn_ptr,
                                     double x0, double y0, double z0,
                                     double v0x, double v0y, double v0z,
                                     double dt_drift, double dk_tot, int n_base_steps,
                                     int wx, int wy, int wz, double bx, double by, double bz,
                                     double &xbx, double &xby, double &xbz,
                                     double &vbx, double &vby, double &vbz)
{
    const int ns = (n_base_steps >= 2) ? 2 : 1;
    const double dt_s = dt_drift / (double)ns;
    const double dk_s = dk_tot / (double)ns;
    const double half_dt = 0.5 * dt_s;
    double x = x0, y = y0, z = z0;
    double vx = v0x, vy = v0y, vz = v0z;
    double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
    double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
    /* op1_flow explicitly forbids rotating/bar peaks (pk.has_rotation()==false):
     * evaluate spline + out-of-line neural residual directly without duplicating the corotation branch. */
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for(int s = 0; s < ns; s++) {
        const double xm = x + vx * half_dt;
        const double ym = y + vy * half_dt;
        const double zm = z + vz * half_dt;
        const double cx_mid = cx + vcx * half_dt;
        const double cy_mid = cy + vcy * half_dt;
        const double cz_mid = cz + vcz * half_dt;
        double ax = 0.0, ay = 0.0, az = 0.0;
        pk.eval_accel_dev(xm, ym, zm, cx_mid, cy_mid, cz_mid, wx, wy, wz, bx, by, bz, ax, ay, az);
        if(nn_ptr != nullptr) {
            double dax = 0.0, day = 0.0, daz = 0.0;
            do_eval_nn_accel_noinline(nn_ptr, xm, ym, zm, cx_mid, cy_mid, cz_mid,
                                      wx, wy, wz, bx, by, bz, dax, day, daz);
            ax += dax; ay += day; az += daz;
        }
        vx += ax * dk_s;
        vy += ay * dk_s;
        vz += az * dk_s;
        x = xm + vx * half_dt;
        y = ym + vy * half_dt;
        z = zm + vz * half_dt;
        if(s + 1 < ns) {
            vcx += pk.a0[0] * dk_s;
            vcy += pk.a0[1] * dk_s;
            vcz += pk.a0[2] * dk_s;
            cx = cx_mid + vcx * half_dt;
            cy = cy_mid + vcy * half_dt;
            cz = cz_mid + vcz * half_dt;
        }
    }
    xbx = x; xby = y; xbz = z;
    vbx = vx; vby = vy; vbz = vz;
}

static inline void do_eval_op1_dkd_base_host(int pk_id, const LearnedPeak &pk,
                                             const Vec3<double> &x0, const Vec3<double> &vel0,
                                             double dt_drift, double dk_tot, int n_base_steps,
                                             Vec3<double> &x_base, Vec3<double> &v_base)
{
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
        0;
#else
        1;
#endif
    const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
        0;
#else
        1;
#endif
    const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
        0;
#else
        1;
#endif
    const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
    const int wx = 0, wy = 0, wz = 0;
    const double bx = 0.0, by = 0.0, bz = 0.0;
#endif
    const MLNeuralPotential *nn_ptr = (pk_id >= 0 && pk_id < DO_MAX_PEAKS && g_use_neural_pk[pk_id] != 0)
        ? &g_active_neural[pk_id] : nullptr;
    double xbx = 0.0, xby = 0.0, xbz = 0.0, vbx = 0.0, vby = 0.0, vbz = 0.0;
    do_eval_op1_dkd_base_dev(pk, nn_ptr, x0[0], x0[1], x0[2], vel0[0], vel0[1], vel0[2],
                             dt_drift, dk_tot, n_base_steps, wx, wy, wz, bx, by, bz,
                             xbx, xby, xbz, vbx, vby, vbz);
    x_base = Vec3<double>{xbx, xby, xbz};
    v_base = Vec3<double>{vbx, vby, vbz};
}
#endif

static inline bool finite_vector(const Vec3<double> &v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

static Vec3<double> endpoint_force_residual(int pk, const Vec3<double> &pos, const Vec3<double> &center,
                                            const Vec3<double> &exact, double drift = 0.0)
{
    if(!finite_vector(pos) || !finite_vector(center) || !finite_vector(exact) || !std::isfinite(drift)) {
        return Vec3<double>{NAN, 0.0, 0.0};
    }
    return exact - eval_peak_accel_host(pk, pos, center, drift);
}

static void comoving_substep_factors(integertime ti_a, integertime dti_tot, int n_sub, int s,
                                     double &dk0, double &dd, double &dk1)
{
    const integertime t0 = ti_a + (integertime)(((__int128)dti_tot * s) / n_sub);
    const integertime t1 = ti_a + (integertime)(((__int128)dti_tot * (s + 1)) / n_sub);
    if(t1 == t0) {dk0 = dd = dk1 = 0.0; return;}
    dd = get_drift_factor_undilated(t0, t1);
    if(t1 - t0 == 1) {
        /* Split the kick symmetrically when there is no interior integer tick. */
        dk0 = dk1 = 0.5 * get_gravkick_factor(t0, t1, -1, 0);
    } else {
        const integertime tm = t0 + (t1 - t0) / 2;
        dk0 = get_gravkick_factor(t0, tm, -1, 0);
        dk1 = get_gravkick_factor(tm, t1, -1, 0);
    }
}

static constexpr int do_substeps[DO_N_SUB_CLASSES] = {16, 32, 64, 128, 256, 512};
using DeepOrbitSchedule = double[DO_SCHED_TOT][3];

static void build_substep_schedule(integertime dti, double dk, double dd, DeepOrbitSchedule &schedule,
                                   int n_classes = DO_N_SUB_CLASSES)
{
    const int nc = std::max(1, std::min(n_classes, DO_N_SUB_CLASSES));
    for(int cls = 0; cls < nc; cls++) {
        const int off = do_sched_off[cls];
        const int ns = do_substeps[cls];
        for(int s = 0; s < ns; s++) {
            if(All.ComovingIntegrationOn) {
                comoving_substep_factors(g_ti_open, dti, ns, s, schedule[off + s][0],
                                         schedule[off + s][1], schedule[off + s][2]);
            } else {
                schedule[off + s][0] = schedule[off + s][2] = 0.5 * dk / ns;
                schedule[off + s][1] = dd / ns;
            }
        }
    }
}

/* Symplectic KDK sub-integration across [ti_a, ti_b] using undilated drift/kick factors.
 * Under ComovingIntegrationOn, evaluates native per-substep drift/kick integrals over actual
 * substep integer ticks so the a(t) factor between kick and drift is exact. */
static void sub_integrate_member_ticks(const MemberEntry &me, integertime ti_a, integertime ti_b,
                                       double opening_dk, Vec3<double> &x_out, Vec3<double> &v_out)
{
    Vec3<double> x = me.x0;
    Vec3<double> v = me.v0;
    if(ti_b <= ti_a) {x_out = x; v_out = v; return;}
    v += me.opening_residual * opening_dk;

    if(me.peak_id >= 0 && me.peak_id < (int)g_peaks.size()) {
        const LearnedPeak &pk = g_peaks[me.peak_id];
        const int n_sub = me.n_sub;
        Vec3<double> c_now = pk.ctr;
        Vec3<double> vc_now = pk.v_ctr;
        Vec3<double> a = eval_peak_accel_host(me.peak_id, x, c_now);
        if(All.ComovingIntegrationOn) {
            const integertime dti_tot = ti_b - ti_a;
            for(int s = 0; s < n_sub; s++) {
                double dk0, dd, dk1;
                comoving_substep_factors(ti_a, dti_tot, n_sub, s, dk0, dd, dk1);
                v += a * dk0;
                x += v * dd;
                vc_now += pk.a0 * dk0;
                c_now  += vc_now * dd;
                vc_now += pk.a0 * dk1;
                a = eval_peak_accel_host(me.peak_id, x, c_now);
                v += a * dk1;
            }
        } else {
            const double dt_s_d = get_drift_factor_undilated(ti_a, ti_b) / (double)n_sub;
            const double dt_s_k = get_gravkick_factor(ti_a, ti_b, -1, 0) / (double)n_sub;
            double dt_elap = 0.0;
            for(int s = 0; s < n_sub; s++) {
                v += a * (0.5 * dt_s_k);
                x += v * dt_s_d;
                vc_now += pk.a0 * (0.5 * dt_s_k);
                c_now  += vc_now * dt_s_d;
                vc_now += pk.a0 * (0.5 * dt_s_k);
                dt_elap += dt_s_d;
                a = eval_peak_accel_host(me.peak_id, x, c_now, dt_elap);
                v += a * (0.5 * dt_s_k);
            }
        }
    } else {
        const double dd = get_drift_factor_undilated(ti_a, ti_b);
        const double dk = get_gravkick_factor(ti_a, ti_b, -1, 0);
        v += me.a0_exact * (0.5 * dk);
        x += v * dd;
        v += me.a0_exact * (0.5 * dk);
    }
    x_out = x;
    v_out = v;
}

struct PrevPeakOrient
{
    Vec3<double> ctr;
    double soft_med;
    double e1[3];
    double omega_p[3];
    double time;
    int    has_omega;
};

/* Exact zero-noise macro-window COM jerk history populated on all ranks in apply_closing_com_kick_once(). */
struct MacroComJerk
{
    Vec3<double> ctr;
    double soft_med;
    double dt_win;
    double a0_mag;
    double da_mag;
    integertime ti_close;
};
static std::vector<MacroComJerk> g_prev_macro_jerk;
static double g_pk_a_ext_exact[DO_MAX_PEAKS] = {0.0};

#ifdef ML_NEURAL_POTENTIAL
/* Lazily allocated rank-0 bounded raw-sample ring buffer per peak slot (~2.25 MiB host RAM on rank 0
 * only, 0 B on non-zero ranks, 0 B device HBM). Stores absolute frame-stamped samples so generic op0
 * training reaches >= 2*P (883) on small-N cores without scanning NumPart, recomputing residuals against pk. */
struct Op0RawSample
{
    double pos[3];
    double ctr[3];
    double acc[3];
    double a0[3];
    double soft;
    double r_max;
    ParticleKey key;
    integertime ti;
};
struct Op0SampleRing
{
    static constexpr int CAP = 1024;
    Op0RawSample buf[CAP];
    int head = 0;
    int count = 0;
    Vec3<double> ref_ctr{0.0, 0.0, 0.0};
    double ref_soft = 0.0;
    double ref_r_max = 0.0;
    bool valid = false;
    void clear() { head = 0; count = 0; valid = false; }
};
static std::vector<Op0SampleRing> g_op0_ring;
static std::vector<Op0SampleRing> g_op0_spec_ring; /* separate bounded ring for speculative expanded-scale peaks so classical windows never evict expanded-scale history */
#endif

static std::vector<PrevPeakOrient> g_prev_orient;

/* Exact 3x3 symmetric Jacobi eigensolver returning principal major axis e1 and planar triaxiality
 * eta = (lam_max - lam_mid) / (lam_max + lam_mid). Used for co-rotating bar pattern-speed tracking. */
static bool do_major_axis_3x3(const double Q[3][3], double e1_out[3], double &eta_out)
{
    double A[3][3], V[3][3];
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            A[i][j] = 0.5 * (Q[i][j] + Q[j][i]);
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for(int sweep = 0; sweep < 20; sweep++) {
        double off = fabs(A[0][1]) + fabs(A[0][2]) + fabs(A[1][2]);
        double diag = fabs(A[0][0]) + fabs(A[1][1]) + fabs(A[2][2]) + 1.0e-30;
        if(off <= 1.0e-14 * diag) {break;}
        for(int k = 0; k < 3; k++) {
            const int p = pairs[k][0], q = pairs[k][1];
            const double apq = A[p][q];
            if(fabs(apq) <= 1.0e-15 * (fabs(A[p][p]) + fabs(A[q][q]) + 1.0e-30)) {continue;}
            const double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            const double t = ((tau >= 0.0) ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            const double c = 1.0 / sqrt(1.0 + t * t);
            const double s = t * c;
            const double app = A[p][p], aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
            for(int i = 0; i < 3; i++) {
                const double vip = V[i][p], viq = V[i][q];
                V[i][p] = c * vip - s * viq;
                V[i][q] = s * vip + c * viq;
            }
        }
    }
    int idx[3] = {0, 1, 2};
    if(A[idx[1]][idx[1]] > A[idx[0]][idx[0]]) {std::swap(idx[0], idx[1]);}
    if(A[idx[2]][idx[2]] > A[idx[1]][idx[1]]) {std::swap(idx[1], idx[2]);}
    if(A[idx[1]][idx[1]] > A[idx[0]][idx[0]]) {std::swap(idx[0], idx[1]);}
    const double l0 = A[idx[0]][idx[0]];
    const double l1 = std::max(A[idx[1]][idx[1]], 0.0);
    if(!(l0 > 1.0e-30)) {return false;}
    eta_out = (l0 - l1) / (l0 + l1 + 1.0e-30);
    const double nrm = sqrt(V[0][idx[0]]*V[0][idx[0]] + V[1][idx[0]]*V[1][idx[0]] + V[2][idx[0]]*V[2][idx[0]]);
    if(!(nrm > 1.0e-30)) {return false;}
    e1_out[0] = V[0][idx[0]] / nrm;
    e1_out[1] = V[1][idx[0]] / nrm;
    e1_out[2] = V[2][idx[0]] / nrm;
    return true;
}

struct DiscoveryStatsDelta
{
    long long fit_attempts = 0;
    long long fit_ok = 0;
    long long fit_rej_med = 0;
    long long rej_r = 0;
    long long rej_rel = 0;
    long long op0_rescue = 0;
};

static void discover_peaks_rank0(const std::vector<SampleRec> &all_samps, std::vector<LearnedPeak> &peaks_out,
                                 bool commit_state = true, std::vector<PrevPeakOrient> *next_orient_out = nullptr,
                                 DiscoveryStatsDelta *stats_out = nullptr
#ifdef ML_NEURAL_POTENTIAL
                                 , std::vector<RejRescueCand> *rescue_out = nullptr
                                 , const MLNeuralPotential *slot_neural_snap = nullptr
                                 , const MLNeuralPotential *slot_neural_cmp_snap = nullptr
#endif
)
{
    peaks_out.clear();
#ifdef ML_NEURAL_POTENTIAL
    std::vector<RejRescueCand> &rescue_vec = rescue_out ? *rescue_out : g_rej_rescue_cands;
    const MLNeuralPotential *slot_snap = slot_neural_snap ? slot_neural_snap : g_slot_neural;
    const MLNeuralPotential *slot_cmp_snap = slot_neural_cmp_snap;
    rescue_vec.clear();
    bool slot_taken[DO_MAX_PEAKS] = {false};
#endif
    DiscoveryStatsDelta dstat{};
    const int n_tot_samps = (int)all_samps.size();
    if(n_tot_samps < DO_MIN_PEAK_SAMPS) {
        if(stats_out) {*stats_out = dstat;}
        return;
    }

    const bool track_rot = (All.ComovingIntegrationOn == 0);
    const std::vector<PrevPeakOrient> empty_orient;
    const bool orient_valid = track_rot && !g_prev_orient.empty() && All.Time > g_prev_orient[0].time;
    const std::vector<PrevPeakOrient> &prev_orient_ref = orient_valid ? g_prev_orient : empty_orient;
    if(commit_state && track_rot && !orient_valid) {
        g_prev_orient.clear();
    }
    std::vector<PrevPeakOrient> next_orient;
    next_orient.reserve(DO_MAX_PEAKS);

    std::vector<int> order(n_tot_samps);
    for(int i = 0; i < n_tot_samps; i++) {order[i] = i;}
    std::sort(order.begin(), order.end(), [&](int a, int b) {return all_samps[a].anorm > all_samps[b].anorm;});

    std::vector<unsigned char> claimed(n_tot_samps, 0);
    std::vector<int> unclaimed_ids;
    unclaimed_ids.reserve(n_tot_samps);
    std::vector<double> ux, uy, uz, usoft;
    ux.reserve(n_tot_samps); uy.reserve(n_tot_samps); uz.reserve(n_tot_samps); usoft.reserve(n_tot_samps);

    for(int pk_try = 0; pk_try < DO_MAX_PEAKS; pk_try++) {
        unclaimed_ids.clear();
        ux.clear(); uy.clear(); uz.clear(); usoft.clear();
        for(int i = 0; i < n_tot_samps; i++) {
            if(!claimed[i]) {
                unclaimed_ids.push_back(i);
                ux.push_back(all_samps[i].pos[0]);
                uy.push_back(all_samps[i].pos[1]);
                uz.push_back(all_samps[i].pos[2]);
                usoft.push_back(all_samps[i].soft);
            }
        }
        const int n_unc = (int)unclaimed_ids.size();
        if(n_unc < DO_MIN_PEAK_SAMPS) {break;}

        /* Exact outward-conservative per-prev-peak unclaimed-count bound: if fewer than
         * DO_MIN_PEAK_SAMPS unclaimed samples lie inside 1.16 * prev.r_max, no seed inside
         * prev.r_max can have DO_MIN_PEAK_SAMPS neighbors inside 0.15 * d_pk <= 0.15 * prev.r_max. */
        const int n_prev = (int)peaks_out.size();
        std::vector<int> prev_unc_cnt(n_prev, 0);
        for(int p = 0; p < n_prev; p++) {
            const auto &prev = peaks_out[p];
            const double r_bound = 1.16 * prev.r_max;
            const double r_bound2 = r_bound * r_bound;
            int cnt = 0;
            for(int q = 0; q < n_unc; q++) {
                double ddx = ux[q] - prev.ctr[0], ddy = uy[q] - prev.ctr[1], ddz = uz[q] - prev.ctr[2];
                gravity_box_nearest_image(ddx, ddy, ddz, -1);
                if(ddx*ddx + ddy*ddy + ddz*ddz <= r_bound2) {
                    cnt++;
                    if(cnt >= DO_MIN_PEAK_SAMPS) {break;}
                }
            }
            prev_unc_cnt[p] = cnt;
        }

        struct RejIsoProbe { double x, y, z, soft, r_iso; };
        std::vector<RejIsoProbe> rej_probes;
        rej_probes.reserve(64);
        int seed = -1;
        for(int idx : order) {
            if(claimed[idx] || !all_samps[idx].is_deep) {continue;}
            const double sx0 = all_samps[idx].pos[0], sy0 = all_samps[idx].pos[1], sz0 = all_samps[idx].pos[2];
            const double s_soft = all_samps[idx].soft;
            const Vec3<double> sp{sx0, sy0, sz0};
            bool inside_prev_core = false;
            for(int p = 0; p < n_prev; p++) {
                const auto &prev = peaks_out[p];
                if(!do_soft_compat(s_soft, prev.soft_med)) {continue;}
                const double d_pk = do_min_image(sp, prev.ctr).norm();
                if(d_pk <= prev.r_max) {
                    int n_nb = 0;
                    if(prev_unc_cnt[p] >= DO_MIN_PEAK_SAMPS) {
                        const double r_iso = 0.15 * d_pk;
                        bool covered_by_rej = false;
                        for(const auto &rp : rej_probes) {
                            if(rp.r_iso >= r_iso && rp.soft == s_soft) {
                                double ddx = sx0 - rp.x, ddy = sy0 - rp.y, ddz = sz0 - rp.z;
                                gravity_box_nearest_image(ddx, ddy, ddz, -1);
                                const double margin = rp.r_iso - r_iso;
                                if(ddx*ddx + ddy*ddy + ddz*ddz <= margin * margin) {
                                    covered_by_rej = true;
                                    break;
                                }
                            }
                        }
                        if(!covered_by_rej) {
                            const double r_iso_hi = r_iso * (1.0 + 1.0e-12);
                            const double r_iso_hi2 = r_iso_hi * r_iso_hi;
                            for(int q = 0; q < n_unc; q++) {
                                if(claimed[unclaimed_ids[q]] || !do_soft_compat(usoft[q], s_soft)) {continue;}
                                double ddx = ux[q] - sx0, ddy = uy[q] - sy0, ddz = uz[q] - sz0;
                                gravity_box_nearest_image(ddx, ddy, ddz, -1);
                                const double r2 = ddx*ddx + ddy*ddy + ddz*ddz;
                                if(r2 <= r_iso_hi2 && sqrt(r2) <= r_iso) {
                                    n_nb++;
                                    if(n_nb >= DO_MIN_PEAK_SAMPS) {break;}
                                }
                            }
                            if(n_nb < DO_MIN_PEAK_SAMPS && (int)rej_probes.size() < 64) {
                                rej_probes.push_back(RejIsoProbe{sx0, sy0, sz0, s_soft, r_iso});
                            }
                        }
                    }
                    if(n_nb < DO_MIN_PEAK_SAMPS) {
                        claimed[idx] = 1;
                        inside_prev_core = true;
                        break;
                    }
                }
            }
            if(!inside_prev_core) {seed = idx; break;}
        }
        if(seed < 0) {break;}

        const double soft_seed = all_samps[seed].soft;
        Vec3<double> ctr{all_samps[seed].pos[0], all_samps[seed].pos[1], all_samps[seed].pos[2]};
        std::vector<double> dists;
        dists.reserve(unclaimed_ids.size());
        for(int q = 0; q < n_unc; q++) {
            const int i = unclaimed_ids[q];
            if(claimed[i] || !do_soft_compat(usoft[q], soft_seed)) {continue;}
            double ddx = ux[q] - ctr[0], ddy = uy[q] - ctr[1], ddz = uz[q] - ctr[2];
            gravity_box_nearest_image(ddx, ddy, ddz, -1);
            dists.push_back(sqrt(ddx*ddx + ddy*ddy + ddz*ddz));
        }
        if((int)dists.size() < DO_MIN_PEAK_SAMPS) {
            claimed[seed] = 1;
            continue;
        }
        const int k_core = std::min((int)dists.size() - 1, 23);
        std::nth_element(dists.begin(), dists.begin() + k_core, dists.end());
        double r_core = std::max(dists[k_core], 1.0e-6);

        double r_cap_pre = 1.0e300;
        for(const auto &prev : peaks_out) {
            if(!do_soft_compat(soft_seed, prev.soft_med)) {continue;}
            const double d_pk = do_min_image(ctr, prev.ctr).norm();
            if(0.45 * d_pk < r_cap_pre) {r_cap_pre = 0.45 * d_pk;}
        }

        double r_sh = std::min(3.0 * r_core, r_cap_pre);
        for(int it = 0; it < 5; it++) {
            const double r_sh_hi = r_sh * (1.0 + 1.0e-12);
            const double r_sh_hi2 = r_sh_hi * r_sh_hi;
            std::vector<double> sx, sy, sz;
            for(int q = 0; q < n_unc; q++) {
                const int i = unclaimed_ids[q];
                if(claimed[i] || !do_soft_compat(usoft[q], soft_seed)) {continue;}
                double ddx = ux[q] - ctr[0], ddy = uy[q] - ctr[1], ddz = uz[q] - ctr[2];
                gravity_box_nearest_image(ddx, ddy, ddz, -1);
                const double r2 = ddx*ddx + ddy*ddy + ddz*ddz;
                if(r2 <= r_sh_hi2 && sqrt(r2) <= r_sh) {
                    sx.push_back(ddx); sy.push_back(ddy); sz.push_back(ddz);
                }
            }
            if((int)sx.size() < DO_MIN_PEAK_SAMPS) {break;}
            const int mid = (int)sx.size() / 2;
            std::nth_element(sx.begin(), sx.begin() + mid, sx.end());
            std::nth_element(sy.begin(), sy.begin() + mid, sy.end());
            std::nth_element(sz.begin(), sz.begin() + mid, sz.end());
            ctr += Vec3<double>{sx[mid], sy[mid], sz[mid]};
            r_sh *= 0.65;
        }

        double r_cap = 1.0e300;
        for(const auto &prev : peaks_out) {
            if(!do_soft_compat(soft_seed, prev.soft_med)) {continue;}
            const double d_pk = do_min_image(ctr, prev.ctr).norm();
            if(0.45 * d_pk < r_cap) {r_cap = 0.45 * d_pk;}
        }

        std::vector<std::pair<double, int>> cands;
        cands.reserve(unclaimed_ids.size());
        const double r_cap_hi = (r_cap < 1.0e150) ? (r_cap * (1.0 + 1.0e-12)) : 1.0e150;
        const double r_cap_hi2 = (r_cap < 1.0e150) ? (r_cap_hi * r_cap_hi) : 1.0e300;
        for(int q = 0; q < n_unc; q++) {
            const int i = unclaimed_ids[q];
            if(claimed[i] || !do_soft_compat(usoft[q], soft_seed)) {continue;}
            double ddx = ux[q] - ctr[0], ddy = uy[q] - ctr[1], ddz = uz[q] - ctr[2];
            gravity_box_nearest_image(ddx, ddy, ddz, -1);
            const double r2 = ddx*ddx + ddy*ddy + ddz*ddz;
            if(r2 <= r_cap_hi2) {
                const double r = sqrt(r2);
                if(r <= r_cap) {cands.push_back({r, i});}
            }
        }
        if((int)cands.size() < DO_MIN_PEAK_SAMPS) {
            claimed[seed] = 1;
            continue;
        }
        std::sort(cands.begin(), cands.end());
        int n_take = (int)cands.size();
        double a_min_run = 1.0e300;
        for(int k = 32; k < (int)cands.size(); k++) {
            if(cands[k].first > 2.0 * std::max(cands[k - 8].first, 1.0e-6) && cands[k].first > 3.0 * r_core) {
                n_take = k;
                break;
            }
            if((k % 16) == 0 && k + 16 <= (int)cands.size() && cands[k].first > 2.5 * r_core) {
                double abuf[16];
                for(int j = 0; j < 16; j++) {abuf[j] = all_samps[cands[k + j].second].anorm;}
                std::sort(abuf, abuf + 16);
                const double a_med = abuf[8];
                if(a_med < a_min_run) {a_min_run = a_med;}
                else if(a_med > 2.0 * a_min_run) {
                    n_take = k;
                    break;
                }
            }
        }

        /* Use the neighborhood median as the final reference. A seed-compatible
         * sample can still lie outside the factor-of-two band about that median. */
        std::vector<double> softs(n_take);
        for(int k = 0; k < n_take; k++) {softs[k] = all_samps[cands[k].second].soft;}
        std::nth_element(softs.begin(), softs.begin() + n_take / 2, softs.end());
        const double soft_med = softs[n_take / 2];
        cands.resize(n_take);
        cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const auto &cand) {
            return !do_soft_compat(all_samps[cand.second].soft, soft_med);
        }), cands.end());
        n_take = (int)cands.size();
        if(n_take < DO_MIN_PEAK_SAMPS) {
            claimed[seed] = 1;
            continue;
        }

        std::vector<int> pk_idx;
        pk_idx.reserve(n_take);
        std::vector<double> vx, vy, vz;
        vx.reserve(n_take); vy.reserve(n_take); vz.reserve(n_take);
        /* Compute initial bulk external acceleration a_com via symmetric 10%-trimmed component mean
         * over the outer half of peak samples (where internal 1/r^2 gravity is much smaller while
         * external acceleration is uniform, avoiding inner-cusp Monte Carlo shot noise).
         * Exact all-member mass-weighted COM acceleration is computed in ml_deep_orbit_open_windows(). */
        const int k_outer = (n_take >= 64) ? (n_take / 2) : 0;
        const int n_outer = n_take - k_outer;
        std::vector<double> ax, ay, az;
        ax.reserve(n_outer); ay.reserve(n_outer); az.reserve(n_outer);
        for(int k = 0; k < n_take; k++) {
            const int id = cands[k].second;
            pk_idx.push_back(id);
            vx.push_back(all_samps[id].vel[0]);
            vy.push_back(all_samps[id].vel[1]);
            vz.push_back(all_samps[id].vel[2]);
            if(k >= k_outer) {
                ax.push_back(all_samps[id].acc[0]);
                ay.push_back(all_samps[id].acc[1]);
                az.push_back(all_samps[id].acc[2]);
            }
        }
        const int v_mid = n_take / 2;
        std::nth_element(vx.begin(), vx.begin() + v_mid, vx.end());
        std::nth_element(vy.begin(), vy.begin() + v_mid, vy.end());
        std::nth_element(vz.begin(), vz.begin() + v_mid, vz.end());
        const Vec3<double> v_ctr{vx[v_mid], vy[v_mid], vz[v_mid]};
        const int trim = n_outer / 10;
        const int trim_hi = n_outer - trim;
        auto trimmed_mean = [&](std::vector<double> &arr) -> double {
            if(trim > 0 && trim < trim_hi) {
                std::nth_element(arr.begin(), arr.begin() + trim, arr.end());
                std::nth_element(arr.begin() + trim, arr.begin() + trim_hi, arr.end());
            }
            /* Sort the retained middle interval so summation order is identical to full sort. */
            if(trim < trim_hi) {std::sort(arr.begin() + trim, arr.begin() + trim_hi);}
            double s = 0.0;
            for(int k = trim; k < trim_hi; k++) {s += arr[k];}
            return s / (double)std::max(1, trim_hi - trim);
        };
        const Vec3<double> a_com{trimmed_mean(ax), trimmed_mean(ay), trimmed_mean(az)};

        const double r_min = std::max(cands[std::min(n_take - 1, 4)].first, 1.0e-5);
        const double r_max = std::max(cands[n_take - 1].first * 1.15, r_min * 2.0);

        LearnedPeak pk{};
        pk.soft_med = soft_med;
        pk.neural_slot = -1;
        dstat.fit_attempts++;
        bool fit_ok = fit_peak_potential(all_samps, pk_idx, ctr, v_ctr, a_com, r_min, r_max, pk);
        /* External-basin truncation: if an outer radial knot rebounds upward (>1.5x its
         * inner post-peak minimum and >5% a_scale), r_max crossed into a heavier neighbor/host
         * halo; truncate to the bound core below that shell and re-fit cleanly. */
        if(fit_ok) {
            int k_pk = 0;
            for(int k = 1; k < DO_N_KNOTS; k++) {
                if(pk.g_knots[k] > pk.g_knots[k_pk]) {k_pk = k;}
            }
            double g_min_out = pk.g_knots[k_pk];
            int k_rebound = -1;
            for(int k = k_pk + 1; k < DO_N_KNOTS; k++) {
                if(pk.g_knots[k] > 1.5 * g_min_out && pk.g_knots[k] > 0.05 * pk.a_scale) {
                    k_rebound = k;
                    break;
                }
                if(pk.g_knots[k] > 0.0 && pk.g_knots[k] < g_min_out) {g_min_out = pk.g_knots[k];}
            }
            if(k_rebound >= 2) {
                const double r_trunc = pk.r_knots[k_rebound - 1];
                std::vector<int> pk_idx_trim;
                pk_idx_trim.reserve(pk_idx.size());
                int n_deep_trim = 0;
                for(int id : pk_idx) {
                    const SampleRec &sr = all_samps[id];
                    const double r = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr).norm();
                    if(r <= r_trunc) {
                        pk_idx_trim.push_back(id);
                        if(sr.is_deep) {n_deep_trim++;}
                    }
                }
                if((int)pk_idx_trim.size() >= DO_MIN_PEAK_SAMPS && n_deep_trim >= DO_MIN_DEEP_PARTS &&
                   r_trunc > r_min * 1.5) {
                    LearnedPeak pk_trim{};
                    pk_trim.soft_med = soft_med;
                    pk_trim.neural_slot = -1;
                    if(fit_peak_potential(all_samps, pk_idx_trim, pk.ctr, v_ctr, a_com, r_min, r_trunc, pk_trim)) {
                        pk = pk_trim;
                        pk.r_max = std::min(pk.r_max, r_trunc);
                        pk.r_promote_max = std::min(pk.r_promote_max, r_trunc);
                        pk_idx.swap(pk_idx_trim);
                        n_take = (int)pk_idx.size();
                    }
                }
            }
        }
#ifdef ML_NEURAL_POTENTIAL
        const MLNeuralPotential *rescue_nn = nullptr;
        if(!fit_ok && pk.med_rel_res > DO_PEAK_REL_MAX && pk.med_rel_res <= 0.55 &&
           (int)peaks_out.size() < DO_MAX_PEAKS) {
            const double a_fl = 0.02 * std::max(pk.a_scale, 1.0e-30);
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
            const int rwx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
                0;
#else
                1;
#endif
            const int rwy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
                0;
#else
                1;
#endif
            const int rwz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
                0;
#else
                1;
#endif
            const double rbx = boxSize_X, rby = boxSize_Y, rbz = boxSize_Z;
#else
            const int rwx = 0, rwy = 0, rwz = 0;
            const double rbx = 0.0, rby = 0.0, rbz = 0.0;
#endif
            int best_s = -1;
            int best_kind = 0;
            const MLNeuralPotential *best_nn_ptr = nullptr;
            double best_hyb = pk.med_rel_res;
            std::vector<double> h_rels;
            for(int s = 0; s < DO_MAX_PEAKS; s++) {
                if(slot_taken[s]) {continue;}
                const MLNeuralPotential *cands[2] = { &slot_snap[s], slot_cmp_snap ? &slot_cmp_snap[s] : nullptr };
                for(int ck = 0; ck < 2; ck++) {
                    if(!cands[ck] || cands[ck]->valid == 0) {continue;}
                    const MLNeuralPotential &nn = *cands[ck];
                    const double d_ctr = do_min_image(Vec3<double>{nn.ctr[0], nn.ctr[1], nn.ctr[2]}, pk.ctr).norm();
                    const double rr = (nn.r_scale > 1.0e-30) ? (pk.r_max / nn.r_scale) : 0.0;
                    if(d_ctr >= 0.35 * pk.r_max || rr < 0.4 || rr > 2.5) {continue;}
                    h_rels.clear();
                    h_rels.reserve(pk_idx.size());
                    for(int id : pk_idx) {
                        const SampleRec &sr = all_samps[id];
                        const Vec3<double> ap = pk.eval_accel_at_ctr(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
                        double dax = 0.0, day = 0.0, daz = 0.0;
                        nn.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2], pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                          rwx, rwy, rwz, rbx, rby, rbz, dax, day, daz);
                        const double rx = (ap[0] + dax) - sr.acc[0];
                        const double ry = (ap[1] + day) - sr.acc[1];
                        const double rz = (ap[2] + daz) - sr.acc[2];
                        h_rels.push_back(sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, a_fl));
                    }
                    if(!h_rels.empty()) {
                        const size_t mid = h_rels.size() / 2;
                        std::nth_element(h_rels.begin(), h_rels.begin() + mid, h_rels.end());
                        const double hyb_med = h_rels[mid];
                        if(std::isfinite(hyb_med) && hyb_med <= DO_PEAK_REL_MAX &&
                           hyb_med < 0.85 * pk.med_rel_res && hyb_med < best_hyb) {
                            best_hyb = hyb_med;
                            best_s = s;
                            best_kind = ck + 1; /* 1=full op0, 2=compact op2 */
                            best_nn_ptr = cands[ck];
                        }
                    }
                }
            }
            if(best_s >= 0 && best_nn_ptr != nullptr) {
                pk.med_rel_res = best_hyb;
                pk.valid = 1;
                pk.rescued_by_op0 = best_kind;
                pk.neural_slot = best_s;
                fit_ok = true;
                rescue_nn = best_nn_ptr;
                dstat.op0_rescue++;
            } else if((int)rescue_vec.size() < DO_MAX_RESCUE_SLOTS) {
                int n_deep_cand = 0;
                for(int id : pk_idx) {if(all_samps[id].is_deep) {n_deep_cand++;}}
                if(n_deep_cand >= DO_MIN_DEEP_PARTS) {
                    rescue_vec.push_back(RejRescueCand{pk, -1});
                }
            }
        }
#endif
        if(fit_ok) {
            dstat.fit_ok++;
            double v2_sum = 0.0;
            std::vector<int> claimed_now;
            claimed_now.reserve(pk_idx.size());
            int n_deep_in_pk = 0;
            int n_deep_claimed = 0;
            for(int id : pk_idx) {
                const SampleRec &sr = all_samps[id];
                const Vec3<double> v{sr.vel[0], sr.vel[1], sr.vel[2]};
                v2_sum += (v - v_ctr).norm_sq();
                if(sr.is_deep) {n_deep_in_pk++;}
                const Vec3<double> ap = pk.eval_accel_at_ctr(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
                double dax = 0.0, day = 0.0, daz = 0.0;
#ifdef ML_NEURAL_POTENTIAL
                if(rescue_nn) {
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
                    const int rwx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
                        0;
#else
                        1;
#endif
                    const int rwy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
                        0;
#else
                        1;
#endif
                    const int rwz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
                        0;
#else
                        1;
#endif
                    const double rbx = boxSize_X, rby = boxSize_Y, rbz = boxSize_Z;
#else
                    const int rwx = 0, rwy = 0, rwz = 0;
                    const double rbx = 0.0, rby = 0.0, rbz = 0.0;
#endif
                    rescue_nn->eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2], pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                              rwx, rwy, rwz, rbx, rby, rbz, dax, day, daz);
                }
#endif
                const double rx = (ap[0] + dax) - sr.acc[0], ry = (ap[1] + day) - sr.acc[1], rz = (ap[2] + daz) - sr.acc[2];
                const double rel = sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, 1.0e-30);
                if(rel <= DO_PEAK_REL_MAX) {
                    claimed_now.push_back(id);
                    if(sr.is_deep) {n_deep_claimed++;}
                }
            }
            const int min_deep_req = std::max(DO_MIN_DEEP_PARTS, (n_deep_in_pk + 1) / 2);
            if((int)claimed_now.size() >= DO_MIN_PEAK_SAMPS && n_deep_in_pk >= DO_MIN_DEEP_PARTS && n_deep_claimed >= min_deep_req) {
                pk.v_scale = sqrt(v2_sum / n_take);
                for(int id : claimed_now) {claimed[id] = 1;}
                /* Measure core bar triaxiality & pattern angular velocity omega_p (non-comoving only).
                 * Uses independent kinematic angular velocity omega_kin = sum(r x dv) / sum(r^2)
                 * to bound Nyquist sampling (|omega_kin| * dt_prev < 0.75 rad) and verify prograde sense
                 * (Codex P0-3), and clears stale history on ambiguous/skipped intervals. */
                if(track_rot && (int)claimed_now.size() >= 32) {
                    double Q[3][3] = {{0.0}};
                    double L_sum[3] = {0.0, 0.0, 0.0};
                    double r2_sum = 0.0;
                    int n_q = 0;
                    const double r_bar = 0.6 * pk.r_max;
                    for(int pass = 0; pass < 2 && n_q < 32; pass++) {
                        for(int a = 0; a < 3; a++) for(int b = 0; b < 3; b++) Q[a][b] = 0.0;
                        L_sum[0] = L_sum[1] = L_sum[2] = 0.0;
                        r2_sum = 0.0;
                        n_q = 0;
                        const double r_lim = (pass == 0) ? r_bar : (1.2 * pk.r_max);
                        for(int id : claimed_now) {
                            const SampleRec &sr = all_samps[id];
                            const Vec3<double> d = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
                            const double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
                            if(r2 <= r_lim * r_lim) {
                                for(int a = 0; a < 3; a++)
                                    for(int b = 0; b < 3; b++)
                                        Q[a][b] += d[a] * d[b];
                                const double dvx = sr.vel[0] - pk.v_ctr[0];
                                const double dvy = sr.vel[1] - pk.v_ctr[1];
                                const double dvz = sr.vel[2] - pk.v_ctr[2];
                                L_sum[0] += d[1]*dvz - d[2]*dvy;
                                L_sum[1] += d[2]*dvx - d[0]*dvz;
                                L_sum[2] += d[0]*dvy - d[1]*dvx;
                                r2_sum += r2;
                                n_q++;
                            }
                        }
                    }
                    double e1_now[3] = {0.0, 0.0, 0.0}, eta = 0.0;
                    if(n_q >= 32 && r2_sum > 1.0e-30 && do_major_axis_3x3(Q, e1_now, eta) && eta > 0.15) {
                        pk.is_bar = 1;
                        const double om_kin[3] = {L_sum[0] / r2_sum, L_sum[1] / r2_sum, L_sum[2] / r2_sum};
                        const double om_kin_mag = sqrt(om_kin[0]*om_kin[0] + om_kin[1]*om_kin[1] + om_kin[2]*om_kin[2]);
                        PrevPeakOrient no{};
                        no.ctr = pk.ctr;
                        no.soft_med = pk.soft_med;
                        no.time = All.Time;
                        no.e1[0] = e1_now[0]; no.e1[1] = e1_now[1]; no.e1[2] = e1_now[2];
                        no.omega_p[0] = no.omega_p[1] = no.omega_p[2] = 0.0;
                        no.has_omega = 0;
                        int best_p = -1;
                        double best_d = 0.5 * pk.r_max;
                        for(int p = 0; p < (int)prev_orient_ref.size(); p++) {
                            if(!do_soft_compat(pk.soft_med, prev_orient_ref[p].soft_med)) {continue;}
                            const double dp = do_min_image(pk.ctr, prev_orient_ref[p].ctr).norm();
                            if(dp < best_d && (All.Time - prev_orient_ref[p].time) > 1.0e-15) {
                                best_d = dp;
                                best_p = p;
                            }
                        }
                        if(best_p >= 0) {
                            const PrevPeakOrient &po = prev_orient_ref[best_p];
                            const double dt_prev = All.Time - po.time;
                            double dot = po.e1[0]*e1_now[0] + po.e1[1]*e1_now[1] + po.e1[2]*e1_now[2];
                            if(dot < 0.0) {
                                e1_now[0] = -e1_now[0]; e1_now[1] = -e1_now[1]; e1_now[2] = -e1_now[2];
                                no.e1[0] = e1_now[0]; no.e1[1] = e1_now[1]; no.e1[2] = e1_now[2];
                                dot = -dot;
                            }
                            const double cr[3] = {
                                po.e1[1]*e1_now[2] - po.e1[2]*e1_now[1],
                                po.e1[2]*e1_now[0] - po.e1[0]*e1_now[2],
                                po.e1[0]*e1_now[1] - po.e1[1]*e1_now[0]
                            };
                            const double sin_th = sqrt(cr[0]*cr[0] + cr[1]*cr[1] + cr[2]*cr[2]);
                            const double th = atan2(sin_th, std::min(dot, 1.0));
                            /* Require Nyquist-resolved sampling from independent kinematic speed (om_kin_mag * dt_prev < 0.75)
                             * and prograde orientation relative to core angular momentum (om_raw . om_kin > 0). */
                            const bool nyquist_ok = (om_kin_mag * dt_prev < 0.75) && (th < 0.75);
                            double om_raw[3] = {0.0, 0.0, 0.0};
                            if(sin_th > 1.0e-12) {
                                const double sc = (th / dt_prev) / sin_th;
                                om_raw[0] = cr[0] * sc; om_raw[1] = cr[1] * sc; om_raw[2] = cr[2] * sc;
                            }
                            const double prograde_dot = om_raw[0]*om_kin[0] + om_raw[1]*om_kin[1] + om_raw[2]*om_kin[2];
                            if(nyquist_ok && prograde_dot > 0.0) {
                                for(int d = 0; d < 3; d++) {
                                    const double om = po.has_omega ? (0.5 * po.omega_p[d] + 0.5 * om_raw[d]) : om_raw[d];
                                    pk.omega_p[d] = om;
                                    no.omega_p[d] = om;
                                }
                                no.has_omega = 1;
                            }
                        }
                        next_orient.push_back(no);
                    }
                }
#ifdef ML_NEURAL_POTENTIAL
                /* Allocate classical peaks 0..5 from base slots 0..DO_BASE_SLOTS-1 so expanded
                 * slots 6..11 stay free for scale-stratified expansion; for peaks 7..16, allocate
                 * from unused rescue slots 12..15 first, then remaining slots 6..11 (reserved_home_slot
                 * prevents any expanded training from overwriting an occupied peak home). */
                if(pk.neural_slot >= 0 && pk.neural_slot < DO_MAX_PEAKS && !slot_taken[pk.neural_slot]) {
                    slot_taken[pk.neural_slot] = true;
                } else {
                    const int pref = (int)peaks_out.size();
                    int chosen = -1;
                    if(pref < DO_BASE_SLOTS && !slot_taken[pref]) {chosen = pref;}
                    else {
                        for(int s = 0; s < DO_BASE_SLOTS && chosen < 0; s++) {
                            if(!slot_taken[s]) {chosen = s;}
                        }
                        for(int s = DO_RESCUE_SLOT_OFF; s < DO_MAX_PEAKS && chosen < 0; s++) {
                            if(!slot_taken[s]) {chosen = s;}
                        }
                        for(int s = DO_SPEC_SLOT_OFF; s < DO_RESCUE_SLOT_OFF && chosen < 0; s++) {
                            if(!slot_taken[s]) {chosen = s;}
                        }
                    }
                    pk.neural_slot = chosen;
                    if(chosen >= 0) {slot_taken[chosen] = true;}
                }
#endif
                peaks_out.push_back(pk);
            } else {
                if(n_deep_in_pk < DO_MIN_DEEP_PARTS || n_deep_claimed < min_deep_req) {dstat.rej_r++;}
                else {dstat.rej_rel++;}
                claimed[seed] = 1;
            }
        } else {
            if(pk.med_rel_res > DO_PEAK_REL_MAX) {dstat.fit_rej_med++;}
            if(pk.med_rel_res > DO_PEAK_REL_MAX) {dstat.rej_rel++;}
            else {dstat.rej_r++;}
            for(int k = 0; k < std::min(n_take, DO_MIN_PEAK_SAMPS); k++) {claimed[cands[k].second] = 1;}
        }
    }
    /* P1-1 guard: disable co-rotation if another massive peak lies within 5*r_max so external
     * tidal gradients from a close companion are never spuriously rotated with the bar. */
    for(size_t i = 0; i < peaks_out.size(); i++) {
        if(!peaks_out[i].has_rotation()) {continue;}
        for(size_t j = 0; j < peaks_out.size(); j++) {
            if(i == j) {continue;}
            const double dist = do_min_image(peaks_out[i].ctr, peaks_out[j].ctr).norm();
            if(dist < 5.0 * peaks_out[i].r_max && !do_concentric_species(peaks_out[i], peaks_out[j], dist)) {
                peaks_out[i].omega_p[0] = peaks_out[i].omega_p[1] = peaks_out[i].omega_p[2] = 0.0;
                break;
            }
        }
    }
    if(commit_state) {
        if(track_rot) {g_prev_orient.swap(next_orient);}
        g_stat_fit_attempts += dstat.fit_attempts;
        g_stat_fit_ok       += dstat.fit_ok;
        g_stat_fit_rej_med  += dstat.fit_rej_med;
        g_stat_rej_r        += dstat.rej_r;
        g_stat_rej_rel      += dstat.rej_rel;
        g_stat_op0_rescue   += dstat.op0_rescue;
    } else if(next_orient_out) {
        next_orient_out->swap(next_orient);
    }
    if(stats_out) {*stats_out = dstat;}
#ifdef ML_NEURAL_POTENTIAL
    /* Assign each rejected rescue candidate a strictly disjoint unclaimed slot from the tail. */
    std::vector<RejRescueCand> kept_rescue;
    kept_rescue.reserve(rescue_vec.size());
    for(auto &rc : rescue_vec) {
        int free_s = -1;
        for(int s = DO_MAX_PEAKS - 1; s >= 0; s--) {
            if(!slot_taken[s]) {free_s = s; break;}
        }
        if(free_s >= 0) {
            rc.slot_id = free_s;
            slot_taken[free_s] = true;
            kept_rescue.push_back(rc);
        }
    }
    rescue_vec.swap(kept_rescue);
#endif
}

/* The predicted COM already received A_ext(t_open) over the full window.
 * Replace its closing half-kick with the exact mass-weighted acceleration at
 * t_close. Summing over the complete cohort cancels its internal forces. */
static void apply_closing_com_kick_once()
{
    if(!g_closing_this_step || g_closing_com_kick_applied || All.Ti_Current != g_ti_close ||
       g_opening_com_count == 0 || !(g_closing_dk_half > 0.0) || !std::isfinite(g_closing_dk_half)) {return;}
    g_closing_com_kick_applied = true;
    constexpr int stride = 8; /* count, mass, mass-weighted acceleration and per-star residual */
    double local[DO_MAX_PEAKS * stride] = {0.0};
    double global[DO_MAX_PEAKS * stride] = {0.0};
    struct ClosingMember {int index, peak; Vec3<double> residual;};
    std::vector<ClosingMember> closing;
    closing.reserve(g_closing_pidx.size());
    const auto accumulate = [&](int idx, const ClosingKeyBin &member) {
        const int pk = member.peak_id;
        if(pk < 0 || pk >= g_opening_com_count || g_opening_com[pk].count == 0.0) {return;}
        const double mass = P[idx].Mass;
        if(!(mass > 0.0)) {return;}
        const auto &open = g_opening_com[pk];
        Vec3<double> residual{};
        if(open.opening_residual_valid) {
            const auto &center = open.closing_center[member.substep_class];
            residual = endpoint_force_residual(pk, P[idx].Pos, center, P[idx].GravAccel, g_closing_drift);
        }
        closing.push_back({idx, pk, residual});
        double *sum = local + pk * stride;
        sum[0] += 1.0;
        sum[1] += mass;
        for(int d = 0; d < 3; d++) {
            sum[2 + d] += mass * P[idx].GravAccel[d];
            sum[5 + d] += mass * residual[d];
        }
    };
    if(closing_layout_changed()) {
        for(int idx : ActiveParticleList) {
            if(const auto *member = find_closing_key(idx)) {accumulate(idx, *member);}
        }
    } else {
        for(size_t m = 0; m < g_closing_pidx.size(); m++) {
            const int idx = g_closing_pidx[m];
            if(idx >= 0 && idx < NumPart) {accumulate(idx, g_closing_kb_loc[m]);}
        }
    }
    MPI_Allreduce(local, global, g_opening_com_count * stride, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    Vec3<double> dv[DO_MAX_PEAKS];
    Vec3<double> residual_mean[DO_MAX_PEAKS];
    bool apply[DO_MAX_PEAKS] = {false};
    bool apply_residual[DO_MAX_PEAKS] = {false};
    std::vector<uint8_t> used_mj_close(g_prev_macro_jerk.size(), 0);
    for(int pk = 0; pk < g_opening_com_count; pk++) {
        const double *sum = global + pk * stride;
        const OpeningPeakCOM &open = g_opening_com[pk];
        if(sum[0] != open.count || !(sum[1] > 0.0) || !std::isfinite(sum[1]) ||
           fabs(sum[1] - open.mass) > 1.0e-10 * open.mass) {continue;}
        const Vec3<double> accel_close{sum[2] / sum[1], sum[3] / sum[1], sum[4] / sum[1]};
        dv[pk] = (accel_close - open.accel) * g_closing_dk_half;
        apply[pk] = finite_vector(dv[pk]);
        residual_mean[pk] = Vec3<double>{sum[5] / sum[1], sum[6] / sum[1], sum[7] / sum[1]};
        apply_residual[pk] = open.opening_residual_valid && finite_vector(residual_mean[pk]);
        /* Record exact zero-noise macro-window COM jerk history on all ranks (internal forces cancel). */
        if(apply[pk] && All.Ti_Current > open.ti_open) {
            const double dt_win = get_drift_factor_undilated(open.ti_open, All.Ti_Current);
            if(dt_win > 1.0e-15) {
                const double da_mac = (accel_close - open.accel).norm();
                const double a_mac = std::max(accel_close.norm(), open.accel.norm());
                Vec3<double> ctr_close = open.ctr;
                if(pk < (int)g_peaks.size()) {
                    ctr_close = open.ctr + g_peaks[pk].v_ctr * dt_win;
                }
                if(std::isfinite(da_mac) && std::isfinite(a_mac)) {
                    const double r_match = 2.0 * ((pk < (int)g_peaks.size()) ? g_peaks[pk].r_max : 1.0e30);
                    int best_mj = -1;
                    double best_d = r_match;
                    for(int j = 0; j < (int)g_prev_macro_jerk.size(); j++) {
                        if(j < (int)used_mj_close.size() && used_mj_close[j]) {continue;}
                        if(!do_soft_compat(open.soft_med, g_prev_macro_jerk[j].soft_med)) {continue;}
                        const double d = do_min_image(ctr_close, g_prev_macro_jerk[j].ctr).norm();
                        if(d < best_d) {best_d = d; best_mj = j;}
                    }
                    if(best_mj >= 0) {
                        g_prev_macro_jerk[best_mj] = MacroComJerk{ctr_close, open.soft_med, dt_win, a_mac, da_mac, All.Ti_Current};
                        if(best_mj < (int)used_mj_close.size()) {used_mj_close[best_mj] = 1;}
                    } else {
                        if((int)g_prev_macro_jerk.size() >= DO_MAX_PEAKS) {
                            g_prev_macro_jerk.erase(g_prev_macro_jerk.begin());
                            if(!used_mj_close.empty()) {used_mj_close.erase(used_mj_close.begin());}
                        }
                        g_prev_macro_jerk.push_back(MacroComJerk{ctr_close, open.soft_med, dt_win, a_mac, da_mac, All.Ti_Current});
                        used_mj_close.push_back(1);
                    }
                }
            }
        }
    }
    bool changed = false;
    for(const auto &member : closing) {
        const int pk = member.peak;
        if(!apply[pk]) {continue;}
        auto &p = P[member.index];
        auto kick = dv[pk];
        if(apply_residual[pk]) {
            kick += (member.residual - residual_mean[pk]) * g_closing_dk_half;
        }
        p.Vel += kick;
        p.dp += kick * p.Mass;
        changed = true;
    }
    if(changed) {gpu_particles_arena_invalidate();}
}

} /* anonymous namespace */

/* Per-particle peak selection & admission predicate called by ml_deep_orbit_maybe_promote_bin. */
static int do_select_peak_for_particle(
    int i, int native_bin, int b_cut, int max_jump_q, bool is_ml_expanded,
    const std::vector<LearnedPeak> &peaks,
#ifdef ML_NEURAL_POTENTIAL
    const MLNeuralPotential *active_nn, const int *use_nn, int n_nn_slots,
#endif
    const double *pk_a_ext, int n_ext_slots)
{
    if(native_bin <= 0 || native_bin >= b_cut) {return -1;}
    if(b_cut - native_bin > max_jump_q) {return -1;}
    if(!do_is_eligible(i)) {return -1;}
    const Vec3<double> x0 = P[i].Pos;
    const Vec3<double> a0 = P[i].GravAccel;
    const double soft_i = ForceSoftening_KernelRadius(i);
    const double anorm = std::max(a0.norm(), 1.0e-30);
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
        0;
#else
        1;
#endif
    const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
        0;
#else
        1;
#endif
    const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
        0;
#else
        1;
#endif
    const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
    const int wx = 0, wy = 0, wz = 0;
    const double bx = 0.0, by = 0.0, bz = 0.0;
    (void)wx; (void)wy; (void)wz; (void)bx; (void)by; (void)bz;
#endif
    auto eval_op_at = [&](int k, const Vec3<double> &pos, const Vec3<double> &ctr_use) -> Vec3<double> {
        Vec3<double> ap = peaks[k].eval_accel_at_ctr(pos, ctr_use);
#ifdef ML_NEURAL_POTENTIAL
        if(active_nn && use_nn && k >= 0 && k < n_nn_slots && use_nn[k] != 0) {
            double dax = 0.0, day = 0.0, daz = 0.0;
            active_nn[k].eval_accel_dev(pos[0], pos[1], pos[2],
                                        ctr_use[0], ctr_use[1], ctr_use[2],
                                        wx, wy, wz, bx, by, bz, dax, day, daz);
            ap[0] += dax; ap[1] += day; ap[2] += daz;
        }
#endif
        return ap;
    };

    int best_pk = -1;
    double best_rel = 1.0e300;
    double best_tol = DO_PEAK_REL_MAX;
    for(int k = 0; k < (int)peaks.size(); k++) {
        if(!peaks[k].valid) {continue;}
        if(!do_soft_compat(soft_i, peaks[k].soft_med)) {continue;}
        const double r = do_min_image(x0, peaks[k].ctr).norm();
        const double r_lim = is_ml_expanded
            ? std::min(peaks[k].r_promote_max, peaks[k].r_max)
            : peaks[k].r_promote_max;
        if(r > r_lim) {continue;}
        const Vec3<double> ap = eval_op_at(k, x0, peaks[k].ctr);
        const bool in_core = (r <= 2.0 * peaks[k].r_knots[0]);
        const double denom = std::max(anorm, 0.35 * peaks[k].a_scale);
        double rel = (ap - a0).norm() / denom;
        const double tol = (r <= 1.2 * peaks[k].r_max) ? 0.75 : DO_PEAK_REL_MAX;
        if(!in_core && pk_a_ext && k < n_ext_slots && pk_a_ext[k] >= 0.015 * peaks[k].a_scale) {
            const Vec3<double> dx = do_min_image(x0, peaks[k].ctr);
            const Vec3<double> a_tid{
                peaks[k].T0[0][0]*dx[0] + peaks[k].T0[0][1]*dx[1] + peaks[k].T0[0][2]*dx[2],
                peaks[k].T0[1][0]*dx[0] + peaks[k].T0[1][1]*dx[1] + peaks[k].T0[1][2]*dx[2],
                peaks[k].T0[2][0]*dx[0] + peaks[k].T0[2][1]*dx[1] + peaks[k].T0[2][2]*dx[2]
            };
            const double a_int_mag = (ap - peaks[k].a0 - a_tid).norm();
            if(a_tid.norm() > 0.35 * a_int_mag) {continue;}
        }
        bool core_jitter_ok = false;
        if(rel > tol && r <= 2.0 * peaks[k].r_knots[0] && anorm > 1.0e-30) {
            const Vec3<double> a_hat = a0 * (1.0 / anorm);
            const double r0 = peaks[k].r_knots[0];
            const Vec3<double> c_ray = x0 + a_hat * r0;
            if(do_min_image(c_ray, peaks[k].ctr).norm() <= 2.0 * r0) {
                const Vec3<double> ap_try = eval_op_at(k, x0, c_ray);
                const double ap_n = ap_try.norm();
                const double rel_try = (ap_try - a0).norm() / denom;
                if(rel_try < rel) {rel = rel_try;}
                if(ap_n >= 0.25 * peaks[k].a_scale &&
                   dot(ap_try, a0) > 0.5 * ap_n * anorm &&
                   anorm <= 3.0 * ap_n && ap_n <= 3.0 * anorm) {
                    core_jitter_ok = true;
                }
            }
        }
        if((rel <= tol || core_jitter_ok) && rel < best_rel) {
            best_rel = rel;
            best_pk = k;
            best_tol = core_jitter_ok ? 1.0e300 : tol;
        }
    }
    if(best_pk < 0 || best_rel > best_tol) {return -1;}
    return best_pk;
}

void ml_deep_orbit_apply_closing_com_kick(void)
{
    apply_closing_com_kick_once();
}

void ml_deep_orbit_prepare_step(double dt_displacement)
{
    apply_closing_com_kick_once();
    const bool had_close = g_closing_this_step;
    const bool close_used_keys = had_close && closing_layout_changed();
    g_closing_this_step = false;
    g_opening_this_step = false;
    struct ClosingCleanupGuard {
        bool active;
        ~ClosingCleanupGuard() {
            if(active) {
                clear_closing_sparse();
                g_closing_kb_loc.clear();
                g_closing_kb_glob.clear();
                g_opening_com_count = 0;
            }
        }
    } closing_guard{had_close};
    if(g_window_open) {return;}
    if(All.NumCurrentTiStep < 2) {return;}
#ifdef BOX_SHEARING
    return; /* shearing-box gravity displacement requires time-dependent shear offset */
#endif

    const double t0 = my_second();

    /* Cap window horizon by dt_displacement and PM_Ti_endstep (under PMGRID) so PM kicks are never lost */
    integertime ti_horizon = TIMEBASE - All.Ti_Current;
    if(dt_displacement > 0.0 && All.Timebase_interval > 0.0) {
        const double dti_disp = dt_displacement / All.Timebase_interval;
        if(dti_disp < (double)ti_horizon) {ti_horizon = (integertime)dti_disp;}
    }
#ifdef PMGRID
    if(All.PM_Ti_endstep > All.Ti_Current) {
        const integertime dti_pm = All.PM_Ti_endstep - All.Ti_Current;
        if(dti_pm < ti_horizon) {ti_horizon = dti_pm;}
    }
#endif

    int max_act_b = 0;
    for(int b = 1; b < TIMEBINS; b++) {
        if(TimeBinActive[b]) {max_act_b = b;}
    }
    if(max_act_b <= DO_MIN_JUMP_BINS) {
        g_time_fit += timediff(t0, my_second());
        return;
    }

    /* 0. O(TIMEBINS) fast-path skip: if no window just closed and no active candidate bin b can
     * possibly exist (gas occupies deepest bins, TimeBinActive[b] is false, ti_horizon is too short,
     * or fewer than DO_MIN_DEEP_PARTS non-gas particles lie below b), return immediately! */
    /* 0. O(TIMEBINS) fast-path skip using the widest possible jump bound (zero extra MPI_Allreduce
     * when op0 is cold and the step is rejected early; op0 readiness is resolved only if a candidate survives). */
    const int fast_max_q =
#ifdef ML_NEURAL_POTENTIAL
        DO_MAX_JUMP_BINS_ML;
#else
        DO_MAX_JUMP_BINS;
#endif
    if(!had_close) {
        long long loc_fast[2 * TIMEBINS];
        for(int b = 0; b < TIMEBINS; b++) {
            loc_fast[b]            = TimeBinCount[b];
            loc_fast[TIMEBINS + b] = TimeBinCountGas[b];
        }
        long long glob_fast[2 * TIMEBINS];
        MPI_Allreduce(loc_fast, glob_fast, 2 * TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        int min_all = TIMEBINS, min_gas = TIMEBINS;
        for(int b = 1; b < TIMEBINS; b++) {
            if(glob_fast[b] > 0 && b < min_all) {min_all = b;}
            if(glob_fast[TIMEBINS + b] > 0 && b < min_gas) {min_gas = b;}
        }
        bool any_cand = false;
        if(min_all < TIMEBINS && (min_gas >= TIMEBINS || min_gas - min_all >= DO_MIN_JUMP_BINS)) {
            long long cum_ng = 0;
            const int b_hi = std::min(max_act_b, std::min(min_gas, min_all + fast_max_q));
            for(int b = min_all; b <= b_hi; b++) {
                const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(b);
                if(cand_step > ti_horizon) {break;}
                if(b - min_all >= DO_MIN_JUMP_BINS && TimeBinActive[b] && cum_ng >= DO_MIN_DEEP_PARTS) {
                    any_cand = true;
                    break;
                }
                const long long ng_b = glob_fast[b] - glob_fast[TIMEBINS + b];
                if(ng_b > 0) {cum_ng += ng_b;}
            }
        }
        if(!any_cand) {
            g_time_fit += timediff(t0, my_second());
            return;
        }
    }

    auto effective_bin = [&](int i) -> int {
        if(had_close) {
            if(!close_used_keys) {
                if(i >= 0 && i < (int)g_closing_native_bin.size() && g_closing_native_bin[i] > 0) {
                    return g_closing_native_bin[i];
                }
            } else if(const auto *member = find_closing_key(i)) {
                if(member->native_bin > 0) {return member->native_bin;}
            }
        }
        return P[i].TimeBin;
    };

    /* 1. O(N_active) rung census over ActiveParticleList (exact for all bins <= max_act_b because
     * every particle with TimeBin <= max_act_b, including all closing members at g_b_cut, is active).
     * Total eligible collisionless count tot_coll is refreshed only on rank-symmetric full-active
     * top-level steps (or first entry), preventing both MPI deadlock and tiny-step O(NumPart) scans. */
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {
        long long loc_tot = 0;
        const int n_act_full = (int)ActiveParticleList.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:loc_tot)
#endif
        for(int ii = 0; ii < n_act_full; ii++) {
            const int i = ActiveParticleList[ii];
            if(P[i].Mass <= 0.0) {continue;}
            const int b = P[i].TimeBin;
            if(b <= 0 || b >= TIMEBINS) {continue;}
            if(do_is_eligible(i)) {loc_tot++;}
        }
        MPI_Allreduce(&loc_tot, &g_cached_tot_coll, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
    const long long tot_coll = (g_cached_tot_coll > 0)
        ? g_cached_tot_coll
        : std::max(1LL, (long long)All.TotNumPart - (long long)All.TotN_gas);
    if(tot_coll < 256) {g_time_fit += timediff(t0, my_second()); return;}

    const int n_act = (int)ActiveParticleList.size();
    long long loc_census[2 * TIMEBINS] = {0};
    for(int ii = 0; ii < n_act; ii++) {
        const int i = ActiveParticleList[ii];
        if(P[i].Mass <= 0.0) {continue;}
        const int b = effective_bin(i);
        if(b <= 0 || b >= TIMEBINS) {continue;}
        if(do_is_eligible(i)) {loc_census[b]++;}
        else {loc_census[TIMEBINS + b]++;}
    }
    long long glob_census[2 * TIMEBINS] = {0};
    MPI_Allreduce(loc_census, glob_census, 2 * TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const long long *glob_coll  = glob_census;
    const long long *glob_other = glob_census + TIMEBINS;

    int min_coll = TIMEBINS, min_other = TIMEBINS;
    for(int b = 1; b <= max_act_b; b++) {
        if(glob_coll[b] > 0 && b < min_coll) {min_coll = b;}
        if(glob_other[b] > 0 && b < min_other) {min_other = b;}
    }
    if(min_coll > max_act_b) {g_time_fit += timediff(t0, my_second()); return;}

    int best_b_cls = 0, best_b_ml = 0;
    bool can_open_cls[TIMEBINS] = {false};
    bool can_open_ml[TIMEBINS] = {false};
    long long cum = 0;
    for(int b = min_coll; b <= max_act_b; b++) {
        if(b > min_other) {break;}
        const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(b);
        if(cand_step > ti_horizon) {break;}
        const int db = b - min_coll;
        if(db >= DO_MIN_JUMP_BINS && TimeBinActive[b] && cum >= DO_MIN_DEEP_PARTS) {
            if(db <= DO_MAX_JUMP_BINS && (double)cum <= DO_MAX_DEEP_FRAC * (double)tot_coll) {
                can_open_cls[b] = true;
                best_b_cls = b;
            }
#ifdef ML_NEURAL_POTENTIAL
            /* Admit expanded-eligible bins for speculative discovery & op0 training even when
             * op0 slots are cold; opening an expanded window still requires a published model
             * passing strict inner+outer validation (n_op0_improved >= 1). */
            if(db <= DO_MAX_JUMP_BINS_ML && (double)cum <= DO_MAX_DEEP_FRAC_ML * (double)tot_coll) {
                can_open_ml[b] = true;
                best_b_ml = b;
            }
#endif
        }
        cum += glob_coll[b];
    }
    if(best_b_cls <= 0 && best_b_ml <= 0) {g_time_fit += timediff(t0, my_second()); return;}

    /* Widest eligible candidate horizon across classical and ML-expanded bins so neither
     * speculative trials nor live pruning ever discard a binding COM-jerk/tidal guard. */
    double dt_widest_elig = 0.0;
    {
        const int b_wide_hi = std::max(best_b_cls, best_b_ml);
        for(int b = b_wide_hi; b >= min_coll + DO_MIN_JUMP_BINS; b--) {
            if(!can_open_cls[b] && !can_open_ml[b]) {continue;}
            const integertime st_w = GET_INTEGERTIME_FROM_TIMEBIN(b);
            if(All.Ti_Current + st_w <= TIMEBASE) {
                dt_widest_elig = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + st_w);
                break;
            }
        }
    }

    /* Run speculative ML-expanded discovery first when best_b_ml > best_b_cls, keeping all model,
     * orientation, macro-jerk, and training state isolated until both strict collective op0
     * inner+outer validation AND all encounter/COM-jerk window safeguards select a bin > best_b_cls.
     * On any rejection (including 0 peaks), restore pre-attempt state and fall back cleanly to the
     * exact classical census. */
#ifdef ML_NEURAL_POTENTIAL
    bool try_spec_ml = (best_b_ml > best_b_cls);
    /* Single pre-attempt poll & read-only snapshot of BOTH full op0(353) and compact op0(35)
     * across all DO_MAX_PEAKS slots so a stale full model can never hide a valid compact model,
     * and neither speculative expansion nor classical fallback mutates ml_engine mid-attempt. */
    ml_engine_poll_and_publish();
    const int op0_id_snap = ml_engine_builtin_op_neural_potential();
    const int op0_cmp_id_snap = ml_engine_builtin_op_neural_potential_compact();
    const int n_snap_slots = std::min(DO_MAX_PEAKS, ML_ENGINE_MAX_SLOTS);
    MLNeuralPotential pre_slot_neural_full[DO_MAX_PEAKS] = {};
    MLNeuralPotential pre_slot_neural_cmp[DO_MAX_PEAKS]  = {};
    MLNeuralPotential pre_slot_neural[DO_MAX_PEAKS]      = {};
    int pre_has_full[DO_MAX_PEAKS] = {0};
    int pre_has_cmp[DO_MAX_PEAKS]  = {0};
    {
        int full_loc[DO_MAX_PEAKS] = {0}, full_all[DO_MAX_PEAKS] = {0};
        int cmp_loc[DO_MAX_PEAKS]  = {0}, cmp_all[DO_MAX_PEAKS]  = {0};
        if(op0_id_snap >= 0) {
            for(int s = 0; s < n_snap_slots; s++) {
                MlModelLease lease0{};
                if(ml_engine_acquire_lease(op0_id_snap, s, 1ULL, lease0, true)) {
                    MLNeuralPotential tmp{};
                    if(lease0.arch.n_params == (uint32_t)ML_MLP_NPARAMS &&
                       ml_engine_copy_leased_params_host(lease0, tmp.w, ML_MLP_NPARAMS)) {
                        for(int d = 0; d < 3; d++) {
                            tmp.ctr[d]   = lease0.meta.ctr[d];
                            tmp.v_ctr[d] = lease0.meta.v_ctr[d];
                            tmp.a0[d]    = lease0.meta.a0[d];
                        }
                        const double inv_r = fabs(lease0.meta.A_coord[0][0]);
                        tmp.r_scale = (inv_r > 1.0e-30) ? (1.0 / inv_r) : 1.0;
                        tmp.a_scale = (tmp.r_scale > 1.0e-30) ? (lease0.meta.phi_scale / tmp.r_scale) : 1.0;
                        tmp.valid = 1;
                        tmp.generation = (int)lease0.generation;
                        pre_slot_neural_full[s] = tmp;
                        full_loc[s] = 1;
                    }
                    (void)ml_engine_release_lease_raw(lease0, nullptr);
                }
            }
        }
        if(op0_cmp_id_snap >= 0) {
            MlOperatorSpec cmp_sp{};
            const int n_cmp_slots = ml_engine_get_operator_spec(op0_cmp_id_snap, cmp_sp)
                ? std::min(n_snap_slots, cmp_sp.n_slots) : 0;
            for(int s = 0; s < n_cmp_slots; s++) {
                MlModelLease leasec{};
                if(ml_engine_acquire_lease(op0_cmp_id_snap, s, 1ULL, leasec, true)) {
                    double w_cmp[64] = {0.0};
                    MLNeuralPotential tmp{};
                    if(leasec.arch.n_params == 35u &&
                       ml_engine_copy_leased_params_host(leasec, w_cmp, 35u) &&
                       ml_unpack_compact_potential_to_mlp(w_cmp, 35u, 4, 3, tmp.w)) {
                        for(int d = 0; d < 3; d++) {
                            tmp.ctr[d]   = leasec.meta.ctr[d];
                            tmp.v_ctr[d] = leasec.meta.v_ctr[d];
                            tmp.a0[d]    = leasec.meta.a0[d];
                        }
                        const double inv_r = fabs(leasec.meta.A_coord[0][0]);
                        tmp.r_scale = (inv_r > 1.0e-30) ? (1.0 / inv_r) : 1.0;
                        tmp.a_scale = (tmp.r_scale > 1.0e-30) ? (leasec.meta.phi_scale / tmp.r_scale) : 1.0;
                        tmp.valid = 1;
                        tmp.generation = (int)leasec.generation;
                        pre_slot_neural_cmp[s] = tmp;
                        cmp_loc[s] = 1;
                    }
                    (void)ml_engine_release_lease_raw(leasec, nullptr);
                }
            }
        }
        MPI_Allreduce(full_loc, full_all, n_snap_slots, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(cmp_loc,  cmp_all,  n_snap_slots, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        for(int s = 0; s < n_snap_slots; s++) {
            pre_has_full[s] = full_all[s];
            pre_has_cmp[s]  = cmp_all[s];
            if(!pre_has_full[s]) {pre_slot_neural_full[s] = MLNeuralPotential{};}
            if(!pre_has_cmp[s])  {pre_slot_neural_cmp[s]  = MLNeuralPotential{};}
            if(pre_has_full[s])      {pre_slot_neural[s] = pre_slot_neural_full[s];}
            else if(pre_has_cmp[s])  {pre_slot_neural[s] = pre_slot_neural_cmp[s];}
            else                     {pre_slot_neural[s] = MLNeuralPotential{};}
        }
    }
    /* Rank-identical signature of published full + compact op0 generations; combined per candidate
     * bin so publishing either model invalidates stale failed-expansion signatures cleanly. */
    uint64_t op0_gen_sig = 0xCBF29CE484222325ULL;
    for(int s = 0; s < n_snap_slots; s++) {
        const uint64_t vf = pre_has_full[s] ? (uint64_t)pre_slot_neural_full[s].generation : 0ULL;
        const uint64_t vc = pre_has_cmp[s]  ? (uint64_t)pre_slot_neural_cmp[s].generation  : 0ULL;
        const uint64_t v  = (vf << 32) ^ vc;
        op0_gen_sig = (op0_gen_sig ^ (v + (uint64_t)(s + 1) * 0x9E3779B97F4A7C15ULL)) * 0x100000001B3ULL;
    }
    auto make_bin_sig = [&](int b) -> uint64_t {
        return (op0_gen_sig ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL)) * 0x100000001B3ULL;
    };
    bool any_op0_pub = false;
    for(int s = 0; s < n_snap_slots; s++) {
        if(pre_has_full[s] || pre_has_cmp[s]) {any_op0_pub = true; break;}
    }
    std::vector<int> cand_bins;
    std::vector<int> deferred_cold_spec_bins;
    if(try_spec_ml) {
        for(int b = best_b_ml; b > best_b_cls; b--) {
            if(!can_open_ml[b]) {continue;}
            const uint64_t bsig = make_bin_sig(b);
            if(best_b_cls > 0 && b >= 0 && b < TIMEBINS && g_has_failed_expand_sig[b] &&
               bsig == g_failed_expand_sig[b] &&
               ((long long)All.NumCurrentTiStep - g_failed_expand_win[b]) < 16LL) {
                continue;
            }
            /* Epoch 3 Option (a): when zero op0/op2 models are published and a classical bin exists,
             * evaluate classical first and defer cold q=7,8 speculative discovery so it is skipped
             * whenever the final classical window actually opens (passing fit, encounter & COM-jerk),
             * while still falling back to cold speculative staging whenever classical fails. */
            if(!any_op0_pub && best_b_cls > 0) {
                deferred_cold_spec_bins.push_back(b);
            } else {
                cand_bins.push_back(b);
            }
        }
    }
    if(best_b_cls > 0) {cand_bins.push_back(best_b_cls);}
    if(cand_bins.empty()) {g_time_fit += timediff(t0, my_second()); return;}
    struct SpecTrainCand {
        int slot_id = -1;
        LearnedPeak pk{};
        MLNeuralPotential nn{};
        bool cand_ok = false;
        double r_95 = 0.0;
        std::vector<SampleRec> samps;
    };
    std::vector<SpecTrainCand> spec_train_cands;
    double op0_min_spp = 2.0;
    if(op0_id_snap >= 0) {
        MlOperatorSpec op0_spec_chk{};
        if(ml_engine_get_operator_spec(op0_id_snap, op0_spec_chk) && op0_spec_chk.gate.min_samples_per_param > 0.0) {
            op0_min_spp = op0_spec_chk.gate.min_samples_per_param;
        }
    }
    double op0_cmp_min_spp = 2.0;
    int op0_cmp_nparams = 35;
    int op0_cmp_nslots = 0;
    if(op0_cmp_id_snap >= 0) {
        MlOperatorSpec cmp_spec_chk{};
        if(ml_engine_get_operator_spec(op0_cmp_id_snap, cmp_spec_chk)) {
            if(cmp_spec_chk.gate.min_samples_per_param > 0.0) {op0_cmp_min_spp = cmp_spec_chk.gate.min_samples_per_param;}
            if(cmp_spec_chk.arch.n_params > 0u) {op0_cmp_nparams = (int)cmp_spec_chk.arch.n_params;}
            op0_cmp_nslots = cmp_spec_chk.n_slots;
        }
    }
    const int min_generic_op0_val = (int)ceil((op0_min_spp * (double)ML_MLP_NPARAMS) / 0.80);
    const int min_compact_op0_val = (op0_cmp_nslots > 0)
        ? (int)ceil((op0_cmp_min_spp * (double)op0_cmp_nparams) / 0.80) : 1000000000;

    /* Rank-symmetric staging & async DAG submission helper: staged training must be dispatched
     * symmetrically across all ranks both on accepted windows and when no window opens. */
    auto dispatch_staged_training = [&](int *need_train, int *train_warm, int *train_use_cmp,
                                        double *train_rscale, double *train_ascale,
                                        double train_ctr[DO_MAX_PEAKS][3], double train_vctr[DO_MAX_PEAKS][3],
                                        std::vector<MLForceSample> train_samps[DO_MAX_PEAKS],
                                        std::vector<uint64_t> train_pkeys[DO_MAX_PEAKS]) {
        const int n_bcast_slots = std::min(DO_MAX_PEAKS, ML_ENGINE_MAX_SLOTS);
        MPI_Bcast(need_train,    n_bcast_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_warm,    n_bcast_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_use_cmp, n_bcast_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_rscale,  n_bcast_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_ascale,  n_bcast_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_ctr,     n_bcast_slots * 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_vctr,    n_bcast_slots * 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for(int k = 0; k < n_bcast_slots; k++) {
            const int ns = need_train[k];
            if(ns <= 0) {continue;}
            const bool use_cmp = (train_use_cmp[k] != 0) && (op0_cmp_id_snap >= 0) && (k < op0_cmp_nslots);
            const int target_op = use_cmp ? op0_cmp_id_snap : op0_id_snap;
            const int min_req = use_cmp ? min_compact_op0_val : min_generic_op0_val;
            if(target_op < 0 || ns < min_req) {continue;}
            const int owner = k % NTask;
            const double c0[3] = {train_ctr[k][0], train_ctr[k][1], train_ctr[k][2]};
            const double vc0[3] = {train_vctr[k][0], train_vctr[k][1], train_vctr[k][2]};
            const int n_steps_train = train_warm[k] ? 150 : 300;
            long long topo_d = 0, topo_r = 0;
            ghost_exchange_topology_stamp(&topo_d, &topo_r);
            const uint64_t topo_ep = ml_engine_pack_topology_epoch(topo_d, topo_r);
            auto submit_on_owner = [&](const std::vector<MLForceSample> &sb, const std::vector<uint64_t> &kb) {
                std::vector<double> rec((size_t)ns * 7);
                std::vector<uint32_t> gids((size_t)ns);
                for(int s = 0; s < ns; s++) {
                    double *dst = rec.data() + (size_t)s * 7;
                    dst[0] = sb[s].u[0]; dst[1] = sb[s].u[1]; dst[2] = sb[s].u[2];
                    dst[3] = sb[s].a_target[0]; dst[4] = sb[s].a_target[1]; dst[5] = sb[s].a_target[2];
                    dst[6] = sb[s].weight;
                    gids[s] = (uint32_t)(kb[s] ^ (kb[s] >> 32));
                }
                if(ml_engine_stage_samples_host(target_op, k, rec.data(), kb.data(), gids.data(), ns, true)) {
                    MlDagRequest dreq{};
                    dreq.topology_epoch = topo_ep;
                    dreq.split_seed     = 0x9E3779B97F4A7C15ULL ^ (uint64_t)k;
                    dreq.total_steps    = n_steps_train;
                    dreq.quantum_steps  = std::min(15, n_steps_train);
                    dreq.priority       = 2.0;
                    dreq.warm_start     = train_warm[k];
                    dreq.meta.phi_scale = train_ascale[k] * train_rscale[k];
                    dreq.meta.ood_max_norm = 1.5;
                    dreq.meta.ti_ref    = (int64_t)All.Ti_Current;
                    dreq.meta.valid     = 1;
                    const double inv_r = (train_rscale[k] > 1.0e-30) ? (1.0 / train_rscale[k]) : 1.0;
                    for(int d = 0; d < 3; d++) {
                        dreq.meta.ctr[d] = c0[d]; dreq.meta.v_ctr[d] = vc0[d];
                        dreq.meta.A_coord[d][d] = inv_r;
                        dreq.meta.in_min[d] = -1.5; dreq.meta.in_max[d] = 1.5;
                    }
                    (void)ml_engine_dag_submit(target_op, k, dreq);
                }
            };
            if(owner == 0) {
                if(ThisTask == 0) {submit_on_owner(train_samps[k], train_pkeys[k]);}
            } else {
                if(ThisTask == 0) {
                    MPI_Send(train_samps[k].data(), ns * (int)sizeof(MLForceSample), MPI_BYTE, owner, 9100 + k, MPI_COMM_WORLD);
                    MPI_Send(train_pkeys[k].data(), ns, MPI_UINT64_T, owner, 9200 + k, MPI_COMM_WORLD);
                } else if(ThisTask == owner) {
                    std::vector<MLForceSample> rbuf(ns);
                    std::vector<uint64_t> rkeys(ns);
                    MPI_Recv(rbuf.data(), ns * (int)sizeof(MLForceSample), MPI_BYTE, 0, 9100 + k, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Recv(rkeys.data(), ns, MPI_UINT64_T, 0, 9200 + k, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    submit_on_owner(rbuf, rkeys);
                }
            }
        }
    };

    /* Shared op0 sample-ring & training-stage policy (used identically by BOTH accepted-window
     * staging and the no-window speculative flush so cold-slot retry caps, warm-start rules,
     * and full/compact model selection never diverge). */
    struct Op0TrainStageBuf {
        int    need_train[DO_MAX_PEAKS]    = {0};
        int    train_warm[DO_MAX_PEAKS]    = {0};
        int    train_use_cmp[DO_MAX_PEAKS] = {0};
        double train_rscale[DO_MAX_PEAKS]  = {0.0};
        double train_ascale[DO_MAX_PEAKS]  = {0.0};
        double train_ctr[DO_MAX_PEAKS][3]  = {{0.0}};
        double train_vctr[DO_MAX_PEAKS][3] = {{0.0}};
        bool   slot_staged[DO_MAX_PEAKS]   = {false};
        bool   slot_ring_touched[DO_MAX_PEAKS] = {false};
        std::vector<MLForceSample> train_samps[DO_MAX_PEAKS];
        std::vector<uint64_t>      train_pkeys[DO_MAX_PEAKS];
    };
    auto stage_slot_training = [&](Op0TrainStageBuf &tb, int slot_id, const LearnedPeak &pk,
                                   const MLNeuralPotential &nn, bool cand_ok, bool use_active, double r_95,
                                   const std::vector<SampleRec> &src_samps,
                                   const std::vector<int> &pk_idx, bool is_spec_cand) {
        if(slot_id < 0 || slot_id >= DO_MAX_PEAKS || tb.slot_staged[slot_id] || tb.slot_ring_touched[slot_id]) {return;}
        tb.slot_ring_touched[slot_id] = true;
        const double r_train = std::max(r_95, 1.0e-30);
        const bool has_pub = (nn.valid != 0);
        const double ctr_drift = has_pub
            ? do_min_image(Vec3<double>{nn.ctr[0], nn.ctr[1], nn.ctr[2]}, pk.ctr).norm()
            : 1.0e30;
        /* Never shrink a well-aligned larger-scale op0 model down to a tiny q=4 sub-window
         * when the smaller window either actively uses op0 OR is already accurately modeled
         * by the classical spline (med_rel_res <= 0.025); if a smaller window truly fails
         * accuracy without op0 or the model is oversized/drifted, allow retraining cleanly. */
        if(has_pub && (use_active || pk.med_rel_res <= 0.025) && !is_spec_cand &&
           r_train < 0.65 * nn.r_scale && nn.r_scale <= 12.0 * r_train &&
           ctr_drift < 0.35 * nn.r_scale) {return;}
        const bool scale_mismatch = has_pub && (nn.r_scale < 0.55 * r_train || nn.r_scale > 12.0 * r_train);
        const double r_ref = has_pub ? std::max(r_train, nn.r_scale) : r_train;
        std::vector<Op0SampleRing> &ring_vec = is_spec_cand ? g_op0_spec_ring : g_op0_ring;
        {
            if((int)ring_vec.size() < DO_MAX_PEAKS) {ring_vec.resize(DO_MAX_PEAKS);}
            Op0SampleRing &ring = ring_vec[slot_id];
            if(ring.valid &&
               (!do_soft_compat(pk.soft_med, ring.ref_soft) ||
                do_min_image(pk.ctr, ring.ref_ctr).norm() > 0.25 * std::max(r_train, ring.ref_r_max) ||
                r_train < 0.75 * ring.ref_r_max || r_train > 1.33 * ring.ref_r_max)) {
                ring.clear();
            }
            ring.ref_ctr   = pk.ctr;
            ring.ref_soft  = pk.soft_med;
            ring.ref_r_max = r_train;
            ring.valid     = true;
            const int n_pk_cur = (int)pk_idx.size();
            const int n_push   = std::min(n_pk_cur, 256);
            for(int u = 0; u < n_push; u++) {
                const int j = (int)(((long long)u * n_pk_cur) / n_push);
                const SampleRec &sr = src_samps[pk_idx[j]];
                Op0RawSample &dst = ring.buf[ring.head];
                dst.pos[0] = sr.pos[0]; dst.pos[1] = sr.pos[1]; dst.pos[2] = sr.pos[2];
                dst.ctr[0] = pk.ctr[0]; dst.ctr[1] = pk.ctr[1]; dst.ctr[2] = pk.ctr[2];
                dst.acc[0] = sr.acc[0]; dst.acc[1] = sr.acc[1]; dst.acc[2] = sr.acc[2];
                dst.a0[0]  = pk.a0[0];  dst.a0[1]  = pk.a0[1];  dst.a0[2]  = pk.a0[2];
                dst.soft   = sr.soft;
                dst.r_max  = r_train;
                dst.key    = sr.key;
                dst.ti     = All.Ti_Current;
                ring.head = (ring.head + 1) % Op0SampleRing::CAP;
                if(ring.count < Op0SampleRing::CAP) {ring.count++;}
            }
        }
        const long long wins_since = g_neural_win_count - g_neural_last_enq_win[slot_id];
        bool want = false;
        if(cand_ok) {
            g_neural_oor_streak[slot_id] = 0;
            if(!use_active) {
                want = (wins_since >= (is_spec_cand ? 4 : 16));
            } else {
                want = (wins_since >= 64) && ((ctr_drift > 0.15 * r_ref) || (wins_since >= 256));
            }
        } else if(has_pub) {
            g_neural_oor_streak[slot_id]++;
            if(scale_mismatch || is_spec_cand) {
                want = (wins_since >= (is_spec_cand ? 4 : 8));
            } else {
                want = (g_neural_oor_streak[slot_id] >= 4) && (wins_since >= 16);
            }
        } else {
            g_neural_oor_streak[slot_id] = 0;
            want = (g_neural_init_tries[slot_id] < 6) || (wins_since >= (is_spec_cand ? 4 : 16));
        }
        if(!want || (int)pk_idx.size() < 32) {return;}
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
        const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
            0;
#else
            1;
#endif
        const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
            0;
#else
            1;
#endif
        const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
            0;
#else
            1;
#endif
        const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
        const int wx = 0, wy = 0, wz = 0;
        const double bx = 0.0, by = 0.0, bz = 0.0;
#endif
        /* Select strictly in-ball samples (r <= r_train, |u| <= 1.0) so op0 training,
         * holdout evaluation, and inference share the exact identity coordinate domain
         * (ml_compact_u is exact identity on |u| <= 1.0 and C^2-bounded only outside). */
        std::vector<int> fit_idx;
        fit_idx.reserve(pk_idx.size());
        const double r_fit_max = r_train;
        for(int s_id : pk_idx) {
            const SampleRec &sr = src_samps[s_id];
            const Vec3<double> dx = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
            if(dx.norm() <= r_fit_max) {fit_idx.push_back(s_id);}
        }
        if((int)fit_idx.size() < 32) {return;}
        const int n_pk = (int)fit_idx.size();
        const int n_take = std::min(n_pk, 1024);
        const double inv_r = 1.0 / r_train;
        double res_rms2 = 0.0;
        auto &sbuf = tb.train_samps[slot_id];
        auto &kbuf = tb.train_pkeys[slot_id];
        std::vector<MLForceSample> s_tr, s_ho;
        std::vector<uint64_t> k_tr, k_ho;
        std::vector<ParticleKey> seen_keys;
        s_tr.reserve(1024); s_ho.reserve(260);
        k_tr.reserve(1024); k_ho.reserve(260);
        seen_keys.reserve(1024);
        int n_emitted = 0;
        for(int u = 0; u < n_take; u++) {
            const int j = (int)(((long long)u * n_pk) / n_take);
            const SampleRec &sr = src_samps[fit_idx[j]];
            const Vec3<double> dx = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
            double asx = 0.0, asy = 0.0, asz = 0.0;
            pk.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2],
                              pk.ctr[0], pk.ctr[1], pk.ctr[2],
                              wx, wy, wz, bx, by, bz, asx, asy, asz);
            const double rx = sr.acc[0] - asx, ry = sr.acc[1] - asy, rz = sr.acc[2] - asz;
            res_rms2 += rx*rx + ry*ry + rz*rz;
            MLForceSample fs;
            fs.u[0] = dx[0] * inv_r; fs.u[1] = dx[1] * inv_r; fs.u[2] = dx[2] * inv_r;
            fs.a_target[0] = rx; fs.a_target[1] = ry; fs.a_target[2] = rz;
            fs.weight = 1.0;
            const uint64_t kh = hash_pkey(sr.key, 0xCBF29CE484222325ULL);
            if((n_emitted % 5) == 2) {s_ho.push_back(fs); k_ho.push_back(kh);}
            else {s_tr.push_back(fs); k_tr.push_back(kh);}
            seen_keys.push_back(sr.key);
            n_emitted++;
        }
        const int n_fresh_only = n_emitted;
        std::sort(seen_keys.begin(), seen_keys.end());
        seen_keys.erase(std::unique(seen_keys.begin(), seen_keys.end()), seen_keys.end());
        std::vector<MLForceSample> s_ring_extra;
        std::vector<uint64_t> k_ring_extra;
        const Op0SampleRing &ring = ring_vec[slot_id];
        if(n_emitted < 1024 && ring.valid && ring.count > 0) {
            const double a_drift = std::max(
                pk.a_scale * (All.ComovingIntegrationOn ? std::max(All.Time, 1.0e-12) : 1.0), 1.0e-30);
            const double t_dyn = std::sqrt(std::max(r_train, 1.0e-12) / a_drift);
            const double max_age = 0.50 * t_dyn;
            s_ring_extra.reserve(1024 - n_emitted);
            k_ring_extra.reserve(1024 - n_emitted);
            std::set<ParticleKey> ring_added;
            for(int back = 1; back <= ring.count && n_emitted < 1024; back++) {
                const int idx_r = (ring.head - back + Op0SampleRing::CAP) % Op0SampleRing::CAP;
                const Op0RawSample &raw = ring.buf[idx_r];
                if(raw.ti >= All.Ti_Current) {continue;}
                if(raw.r_max < 0.80 * r_train || raw.r_max > 1.25 * r_train) {continue;}
                if(do_min_image(Vec3<double>{raw.ctr[0], raw.ctr[1], raw.ctr[2]}, pk.ctr).norm() > 0.10 * r_train) {continue;}
                const double age = get_drift_factor_undilated(raw.ti, All.Ti_Current);
                if(!(age > 0.0 && age <= max_age)) {continue;}
                if(!do_soft_compat(raw.soft, pk.soft_med)) {continue;}
                if(std::binary_search(seen_keys.begin(), seen_keys.end(), raw.key)) {continue;}
                if(ring_added.count(raw.key) != 0) {continue;}
                const Vec3<double> dx = do_min_image(Vec3<double>{raw.pos[0], raw.pos[1], raw.pos[2]},
                                                     Vec3<double>{raw.ctr[0], raw.ctr[1], raw.ctr[2]});
                if(dx.norm() > r_fit_max) {continue;}
                const double px = pk.ctr[0] + dx[0];
                const double py = pk.ctr[1] + dx[1];
                const double pz = pk.ctr[2] + dx[2];
                double asx = 0.0, asy = 0.0, asz = 0.0;
                pk.eval_accel_dev(px, py, pz, pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                  wx, wy, wz, bx, by, bz, asx, asy, asz);
                const double rx = (raw.acc[0] - raw.a0[0] + pk.a0[0]) - asx;
                const double ry = (raw.acc[1] - raw.a0[1] + pk.a0[1]) - asy;
                const double rz = (raw.acc[2] - raw.a0[2] + pk.a0[2]) - asz;
                MLForceSample fs;
                fs.u[0] = dx[0] * inv_r; fs.u[1] = dx[1] * inv_r; fs.u[2] = dx[2] * inv_r;
                fs.a_target[0] = rx; fs.a_target[1] = ry; fs.a_target[2] = rz;
                fs.weight = 1.0;
                const uint64_t kh = hash_pkey(raw.key, 0xCBF29CE484222325ULL);
                s_ring_extra.push_back(fs);
                k_ring_extra.push_back(kh);
                ring_added.insert(raw.key);
                n_emitted++;
            }
        }
        const int n_total_stage = (int)(s_tr.size() + s_ho.size() + s_ring_extra.size());
        const bool fits_full = (n_total_stage >= min_generic_op0_val);
        const bool fits_cmp  = (!fits_full) && (n_total_stage >= min_compact_op0_val) &&
                               (slot_id < op0_cmp_nslots);
        if(n_fresh_only >= 32 && (fits_full || fits_cmp)) {
            tb.slot_staged[slot_id] = true;
            sbuf.reserve(n_total_stage);
            sbuf.insert(sbuf.end(), s_tr.begin(), s_tr.end());
            sbuf.insert(sbuf.end(), s_ho.begin(), s_ho.end());
            sbuf.insert(sbuf.end(), s_ring_extra.begin(), s_ring_extra.end());
            kbuf.reserve(n_total_stage);
            kbuf.insert(kbuf.end(), k_tr.begin(), k_tr.end());
            kbuf.insert(kbuf.end(), k_ho.begin(), k_ho.end());
            kbuf.insert(kbuf.end(), k_ring_extra.begin(), k_ring_extra.end());
            const double res_scale = std::max(std::sqrt(res_rms2 / (double)n_fresh_only),
                                              0.02 * std::max(pk.a_scale, 1.0e-30));
            const double inv_res = 1.0 / res_scale;
            for(auto &fs : sbuf) {
                fs.a_target[0] *= inv_res; fs.a_target[1] *= inv_res; fs.a_target[2] *= inv_res;
            }
            tb.need_train[slot_id] = (int)sbuf.size();
            tb.train_use_cmp[slot_id] = fits_cmp ? 1 : 0;
            const bool same_kind_pub = fits_cmp ? (pre_has_cmp[slot_id] != 0)
                                                : (pre_has_full[slot_id] != 0);
            const MLNeuralPotential &warm_nn = fits_cmp ? pre_slot_neural_cmp[slot_id]
                                                        : pre_slot_neural_full[slot_id];
            const double warm_dr = same_kind_pub
                ? do_min_image(Vec3<double>{warm_nn.ctr[0], warm_nn.ctr[1], warm_nn.ctr[2]}, pk.ctr).norm()
                : 1.0e30;
            const bool warm_ok = same_kind_pub &&
                                 (warm_nn.r_scale >= 0.55 * r_train) && (warm_nn.r_scale <= 12.0 * r_train) &&
                                 (warm_dr < 0.35 * std::max(r_train, warm_nn.r_scale));
            tb.train_warm[slot_id] = warm_ok ? 1 : 0;
            tb.train_rscale[slot_id] = r_train;
            tb.train_ascale[slot_id] = res_scale;
            for(int d = 0; d < 3; d++) {tb.train_ctr[slot_id][d] = pk.ctr[d]; tb.train_vctr[slot_id][d] = pk.v_ctr[d];}
            g_neural_last_enq_win[slot_id] = g_neural_win_count;
            if(!has_pub) {g_neural_init_tries[slot_id]++;}
        }
    };
#endif
#ifndef ML_NEURAL_POTENTIAL
    std::vector<int> cand_bins;
    if(best_b_cls > 0) {cand_bins.push_back(best_b_cls);}
    if(cand_bins.empty()) {g_time_fit += timediff(t0, my_second()); return;}
#endif
    int best_b = 0;
    bool can_open_bin[TIMEBINS] = {false};
    std::vector<int> deep_idx;
    bool ml_expand_accepted = false;
    int  ml_expand_q_cap = DO_MAX_JUMP_BINS;
    int  final_n_peaks = 0;

    /* Shared per-bin COM-jerk matching helper: evaluates freshness strictly against the proposed
     * bin's own cand_dt, applies 1-to-1 g_prev_macro_jerk matching and (on ML-expanded windows)
     * isolated co-moving concentric-species inheritance, and returns (a_ext_out, max_dtdk_out, eff_q_out). */
    auto eval_bin_com_jerk = [&](const std::vector<LearnedPeak> &peaks_v, int b_prop, int max_q_in,
                                 const bool *can_open_arr, bool allow_conc, double cand_dt, double dt_wide_max,
                                 double *a_ext_out, double &max_dtdk_out, int &eff_q_out) {
        for(int k = 0; k < DO_MAX_PEAKS; k++) {a_ext_out[k] = 0.0;}
        max_dtdk_out = 1.0e300;
        eff_q_out = max_q_in;
        const int npk = (int)peaks_v.size();
        std::vector<uint8_t> used_mj(g_prev_macro_jerk.size(), 0);
        std::vector<uint8_t> pk_matched((size_t)npk, 0);
        std::vector<int> pk_prev_mj((size_t)npk, -1);
        for(int k = 0; k < npk; k++) {
            if(!peaks_v[k].valid) {continue;}
            const LearnedPeak &pk = peaks_v[k];
            int best_j = -1;
            double best_d = 2.0 * pk.r_max;
            for(int j = 0; j < (int)g_prev_macro_jerk.size(); j++) {
                const MacroComJerk &mj = g_prev_macro_jerk[j];
                if(used_mj[j] || All.Ti_Current < mj.ti_close) {continue;}
                const double age = get_drift_factor_undilated(mj.ti_close, All.Ti_Current);
                if(cand_dt > 0.0 && age > 8.0 * cand_dt) {continue;}
                if(!do_soft_compat(pk.soft_med, mj.soft_med)) {continue;}
                const double d = do_min_image(pk.ctr, mj.ctr).norm();
                if(d < best_d) {best_d = d; best_j = j;}
            }
            if(best_j >= 0) {
                used_mj[best_j] = 1;
                pk_matched[k] = 1;
                pk_prev_mj[k] = best_j;
            }
            /* Independently apply ALL wider-horizon records matching peak k (even when a fresher
             * record also matched k) so a shorter window can never evade a binding COM-jerk limit
             * or tidal acceleration guard. */
            const double dt_guard_max = std::max(cand_dt, dt_wide_max);
            for(int j = 0; j < (int)g_prev_macro_jerk.size(); j++) {
                const MacroComJerk &mj = g_prev_macro_jerk[j];
                if(All.Ti_Current < mj.ti_close) {continue;}
                const double age_w = get_drift_factor_undilated(mj.ti_close, All.Ti_Current);
                if(dt_guard_max > 0.0 && age_w > 8.0 * dt_guard_max) {continue;}
                if(!do_soft_compat(pk.soft_med, mj.soft_med)) {continue;}
                if(do_min_image(pk.ctr, mj.ctr).norm() >= 2.0 * pk.r_max) {continue;}
                if(k < DO_MAX_PEAKS) {a_ext_out[k] = std::max(a_ext_out[k], mj.a0_mag);}
                if(mj.da_mag > 1.0e-30 && mj.dt_win > 1.0e-30 &&
                   mj.a0_mag >= 0.03 * pk.a_scale && pk.v_scale > 1.0e-30) {
                    const double lim = (0.12 * pk.v_scale * mj.dt_win) / mj.da_mag;
                    if(std::isfinite(lim) && lim > 0.0) {max_dtdk_out = std::min(max_dtdk_out, lim);}
                }
            }
        }
        bool any_unmatched = false;
        for(int k = 0; k < npk; k++) {
            if(!peaks_v[k].valid || pk_matched[k]) {continue;}
            bool conc_to_matched = false;
            if(allow_conc) {
                for(int m = 0; m < npk; m++) {
                    if(m == k || pk_prev_mj[m] < 0) {continue;}
                    const double dist = do_min_image(peaks_v[k].ctr, peaks_v[m].ctr).norm();
                    const double vrel = (peaks_v[k].v_ctr - peaks_v[m].v_ctr).norm();
                    const double a0_k = peaks_v[k].a0.norm();
                    const double da0  = (peaks_v[k].a0 - peaks_v[m].a0).norm();
                    const double a_ref = std::max(peaks_v[k].a_scale, peaks_v[m].a_scale);
                    if(do_concentric_species(peaks_v[k], peaks_v[m], dist) &&
                       vrel < 0.5 * std::max(peaks_v[k].v_scale, peaks_v[m].v_scale) &&
                       a0_k <= 0.15 * a_ref &&
                       da0  <= 0.10 * a_ref) {
                        /* Keep candidate-fresh matching of host m as the requirement for inheritance,
                         * and apply ALL wider-horizon host records using species k's own scales so
                         * a shorter window can never bypass an older binding COM-jerk or tidal guard. */
                        const double dt_guard_max = std::max(cand_dt, dt_wide_max);
                        for(int j = 0; j < (int)g_prev_macro_jerk.size(); j++) {
                            const MacroComJerk &mj = g_prev_macro_jerk[j];
                            if(All.Ti_Current < mj.ti_close) {continue;}
                            const double age_w = get_drift_factor_undilated(mj.ti_close, All.Ti_Current);
                            if(dt_guard_max > 0.0 && age_w > 8.0 * dt_guard_max) {continue;}
                            if(!do_soft_compat(peaks_v[m].soft_med, mj.soft_med)) {continue;}
                            if(do_min_image(peaks_v[m].ctr, mj.ctr).norm() >= 2.0 * peaks_v[m].r_max) {continue;}
                            const double a_eff_k = std::max(mj.a0_mag, a0_k);
                            if(k < DO_MAX_PEAKS) {a_ext_out[k] = std::max(a_ext_out[k], a_eff_k);}
                            if(mj.da_mag > 1.0e-30 && mj.dt_win > 1.0e-30 && peaks_v[k].v_scale > 1.0e-30 &&
                               a_eff_k >= 0.03 * peaks_v[k].a_scale) {
                                const double lim_k = (0.12 * peaks_v[k].v_scale * mj.dt_win) / mj.da_mag;
                                if(std::isfinite(lim_k) && lim_k > 0.0) {max_dtdk_out = std::min(max_dtdk_out, lim_k);}
                            }
                        }
                        conc_to_matched = true;
                        break;
                    }
                }
            }
            if(!conc_to_matched) {any_unmatched = true;}
        }
        int min_open_b = -1;
        for(int b = min_coll + DO_MIN_JUMP_BINS; b <= b_prop; b++) {
            if(can_open_arr[b]) {min_open_b = b; break;}
        }
        if(any_unmatched && min_open_b > 0) {
            eff_q_out = std::min(eff_q_out, std::min(5, min_open_b - min_coll));
        }
    };

#ifdef ML_NEURAL_POTENTIAL
    /* Track slots that actually staged/dispatched a training request across the classical attempt
     * and any deferred cold-speculation fallback so at most one request is submitted per slot per
     * step, while a below-floor classical ring touch never blocks a viable deferred submission.
     * Guard g_neural_win_count so the retry clock advances at most once per prepare step. */
    bool step_slot_staged[DO_MAX_PEAKS] = {false};
    bool step_win_count_bumped = false;
#endif
    auto run_attempt_bins = [&](const std::vector<int> &attempt_bins) {
    for(size_t attempt = 0; attempt < attempt_bins.size(); attempt++) {
        const int cand_b = attempt_bins[attempt];
        const bool is_spec = (cand_b > best_b_cls);
        if(cand_b <= 0) {continue;}

        /* 2. Collect local deep-rung eligible particles (effective bin < cand_b) and, when deep count
         * is modest (< DO_SHELL_SUPP_TGT), also active bin==cand_b shell particles to stabilize the fit. */
        deep_idx.clear();
        std::vector<int> shell_idx;
        for(int ii = 0; ii < n_act; ii++) {
            const int i = ActiveParticleList[ii];
            if(!TimeBinActive[P[i].TimeBin]) {continue;}
            const int eb = effective_bin(i);
            if(eb > cand_b) {continue;}
            if(!do_is_eligible(i)) {continue;}
            if(eb < cand_b) {deep_idx.push_back(i);}
            else {shell_idx.push_back(i);}
        }

        /* 3. Rank-proportional sample quota -> Gatherv to rank 0 -> fit once on rank 0 -> Bcast <= 16 peaks! */
        long long n_loc_pair[2] = {(long long)deep_idx.size(), (long long)shell_idx.size()};
        long long n_glob_pair[2] = {0, 0};
        MPI_Allreduce(n_loc_pair, n_glob_pair, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const long long n_loc = n_loc_pair[0], n_glob = n_glob_pair[0];
        const long long n_shell_loc = n_loc_pair[1], n_shell_glob = n_glob_pair[1];
        if(n_glob < DO_MIN_DEEP_PARTS || (n_glob + n_shell_glob) < DO_MIN_PEAK_SAMPS) {
            if(is_spec) {g_stat_op0_expand_rej++; continue;}
            break;
        }

        std::vector<SampleRec> loc_samps;
        if(n_loc > 0) {
            int quota = (int)(((long long)DO_MAX_SAMPLES * n_loc + n_glob - 1) / n_glob);
            if(quota < 1) {quota = 1;}
            const int take = (int)std::min(n_loc, (long long)quota);
            loc_samps.reserve(take + 64);
            for(int k = 0; k < take; k++) {
                const int m = (int)(((long long)k * n_loc) / take);
                const int i = deep_idx[m];
                SampleRec sr{};
                for(int d = 0; d < 3; d++) {
                    sr.pos[d] = P[i].Pos[d];
                    sr.vel[d] = P[i].Vel[d];
                    sr.acc[d] = P[i].GravAccel[d];
                }
                sr.anorm = P[i].GravAccel.norm();
                sr.soft  = ForceSoftening_KernelRadius(i);
                sr.key   = make_pkey(i);
                sr.is_deep = 1;
                if(std::isfinite(sr.anorm) && sr.anorm > 0.0) {loc_samps.push_back(sr);}
            }
        }
        if(n_glob < DO_SHELL_SUPP_TGT && n_shell_loc > 0 && n_shell_glob > 0) {
            const long long need_glob = std::min((long long)DO_SHELL_SUPP_TGT - n_glob, n_shell_glob);
            int squota = (int)((need_glob * n_shell_loc + n_shell_glob - 1) / n_shell_glob);
            if(squota < 1) {squota = 1;}
            const int stake = (int)std::min(n_shell_loc, (long long)squota);
            /* Pick the highest-acceleration bin==cand_b shell particles (closest to the deep cores) */
            std::vector<std::pair<double, int>> shell_an;
            shell_an.reserve(n_shell_loc);
            for(int i : shell_idx) {
                const double an = P[i].GravAccel.norm();
                if(std::isfinite(an) && an > 0.0) {shell_an.push_back({an, i});}
            }
            const int n_valid_sh = (int)shell_an.size();
            const int take_sh = std::min(stake, n_valid_sh);
            if(take_sh > 0 && take_sh < n_valid_sh) {
                std::nth_element(shell_an.begin(), shell_an.begin() + take_sh, shell_an.end(),
                                 [](const auto &a, const auto &b){ return a.first > b.first; });
            }
            for(int k = 0; k < take_sh; k++) {
                const int i = shell_an[k].second;
                SampleRec sr{};
                for(int d = 0; d < 3; d++) {
                    sr.pos[d] = P[i].Pos[d];
                    sr.vel[d] = P[i].Vel[d];
                    sr.acc[d] = P[i].GravAccel[d];
                }
                sr.anorm = shell_an[k].first;
                sr.soft  = ForceSoftening_KernelRadius(i);
                sr.key   = make_pkey(i);
                sr.is_deep = 0;
                loc_samps.push_back(sr);
            }
        }

        int loc_bytes = (int)(loc_samps.size() * sizeof(SampleRec));
        std::vector<int> recv_bytes(NTask, 0), displs(NTask, 0);
        MPI_Gather(&loc_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::vector<SampleRec> all_samps;
        if(ThisTask == 0) {
            int tot_bytes = 0;
            for(int r = 0; r < NTask; r++) {displs[r] = tot_bytes; tot_bytes += recv_bytes[r];}
            all_samps.resize(tot_bytes / (int)sizeof(SampleRec));
        }
        MPI_Gatherv(loc_samps.data(), loc_bytes, MPI_BYTE,
                    all_samps.data(), recv_bytes.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);

        std::vector<LearnedPeak> try_peaks;
#ifdef ML_NEURAL_POTENTIAL
        std::vector<RejRescueCand> try_rej_rescue;
#endif
        std::vector<PrevPeakOrient> spec_orient;
        DiscoveryStatsDelta spec_dstat{};
        int peak_info[2 + DO_MAX_RESCUE_SLOTS] = {0};
        for(int r = 0; r < DO_MAX_RESCUE_SLOTS; r++) {peak_info[2 + r] = -1;}
        if(ThisTask == 0) {
            discover_peaks_rank0(all_samps, try_peaks, /*commit_state=*/!is_spec,
                                 is_spec ? &spec_orient : nullptr,
                                 is_spec ? &spec_dstat : nullptr
#ifdef ML_NEURAL_POTENTIAL
                                 , &try_rej_rescue, pre_slot_neural_full, pre_slot_neural_cmp
#endif
            );
            peak_info[0] = (int)try_peaks.size();
#ifdef ML_NEURAL_POTENTIAL
            peak_info[1] = std::min((int)try_rej_rescue.size(), DO_MAX_RESCUE_SLOTS);
            for(int r = 0; r < peak_info[1]; r++) {peak_info[2 + r] = try_rej_rescue[r].slot_id;}
#endif
        }
        MPI_Bcast(peak_info, 2 + DO_MAX_RESCUE_SLOTS, MPI_INT, 0, MPI_COMM_WORLD);
        const int n_peaks  = peak_info[0];
        const int n_rescue = peak_info[1];
        if(n_peaks <= 0 && n_rescue <= 0) {
            if(is_spec) {
                g_stat_op0_expand_rej++;
                continue;
            }
            g_peaks.clear();
#ifdef ML_NEURAL_POTENTIAL
            g_rej_rescue_cands.clear();
#endif
            break;
        }
        if(n_peaks > 0) {
            if(ThisTask != 0) {try_peaks.resize(n_peaks);}
            MPI_Bcast(try_peaks.data(), n_peaks * (int)sizeof(LearnedPeak), MPI_BYTE, 0, MPI_COMM_WORLD);
        }

#ifdef ML_NEURAL_POTENTIAL
        /* Read-only evaluation against pre-attempt snapshot pre_slot_neural[] — ZERO globals
         * or ml_engine state mutated until this attempt is accepted. */
        int op0_expand_ok_pk[DO_MAX_PEAKS] = {0};
        {
            const int n_slots = std::min(n_peaks, std::min(DO_MAX_PEAKS, ML_ENGINE_MAX_SLOTS));
            MLNeuralPotential try_active_neural[DO_MAX_PEAKS] = {};
            int try_use_neural_pk[DO_MAX_PEAKS] = {0};
            double try_hyb_med_rel[DO_MAX_PEAKS];
            double try_in_med_rel[DO_MAX_PEAKS];
            double try_out_med_rel[DO_MAX_PEAKS];
            for(int k = 0; k < DO_MAX_PEAKS; k++) {
                try_use_neural_pk[k] = 0;
                try_hyb_med_rel[k] = 1.0;
                try_in_med_rel[k] = 1.0;
                try_out_med_rel[k] = 1.0;
                op0_expand_ok_pk[k] = 0;
            }
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
            const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
                0;
#else
                1;
#endif
            const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
                0;
#else
                1;
#endif
            const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
                0;
#else
                1;
#endif
            const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
            const int wx = 0, wy = 0, wz = 0;
            const double bx = 0.0, by = 0.0, bz = 0.0;
#endif
            std::vector<int> pk_idx_cache[DO_MAX_PEAKS];
            double pk_r95_cache[DO_MAX_PEAKS] = {0.0};
            int orig_home_slot[DO_MAX_PEAKS];
            int spec_dst_slot[DO_MAX_PEAKS];
            int try_chosen_slot[DO_MAX_PEAKS];
            int try_chosen_kind[DO_MAX_PEAKS] = {0}; /* 0=none, 1=full op0, 2=compact op0 */
            bool reserved_home_slot[DO_MAX_PEAKS] = {false};
            for(int k = 0; k < DO_MAX_PEAKS; k++) {
                const int hs = (k < n_slots) ? try_peaks[k].neural_slot : -1;
                orig_home_slot[k]  = hs;
                spec_dst_slot[k]   = -1;
                try_chosen_slot[k] = hs;
                if(hs >= 0 && hs < DO_MAX_PEAKS) {reserved_home_slot[hs] = true;}
            }
            for(int r = 0; r < n_rescue && r < DO_MAX_RESCUE_SLOTS; r++) {
                const int rs = peak_info[2 + r];
                if(rs >= 0 && rs < DO_MAX_PEAKS) {reserved_home_slot[rs] = true;}
            }
            /* Compute ONE unique expanded destination map per attempt (identical across all ranks)
             * and reuse it across active-neural init, lookup, speculative staging, and live staging. */
            {
                bool claimed_spec[DO_MAX_PEAKS] = {false};
                for(int s = 0; s < DO_MAX_PEAKS; s++) {claimed_spec[s] = reserved_home_slot[s];}
                for(int k = 0; k < n_slots; k++) {
                    const int hs = orig_home_slot[k];
                    int dst = -1;
                    if(hs >= 0 && hs < DO_BASE_SLOTS) {
                        const int sp = do_spec_slot_for_base(hs);
                        if(sp >= 0 && sp < DO_MAX_PEAKS && !claimed_spec[sp]) {
                            dst = sp;
                        } else {
                            for(int alt = DO_SPEC_SLOT_OFF; alt < DO_SPEC_SLOT_OFF + DO_BASE_SLOTS && alt < DO_MAX_PEAKS; alt++) {
                                if(!claimed_spec[alt]) {dst = alt; break;}
                            }
                        }
                    } else if(hs >= DO_BASE_SLOTS && hs < DO_MAX_PEAKS) {
                        dst = hs;
                    }
                    if(dst >= 0 && dst < DO_MAX_PEAKS) {
                        spec_dst_slot[k] = dst;
                        claimed_spec[dst] = true;
                    }
                }
            }
            for(int k = 0; k < n_slots; k++) {
                const int base_s = orig_home_slot[k];
                const int pref_s = is_spec ? spec_dst_slot[k] : base_s;
                if(pref_s >= 0 && pref_s < n_snap_slots && pre_slot_neural[pref_s].valid != 0) {
                    try_active_neural[k] = pre_slot_neural[pref_s];
                } else if(base_s >= 0 && base_s < n_snap_slots && pre_slot_neural[base_s].valid != 0) {
                    try_active_neural[k] = pre_slot_neural[base_s];
                } else {
                    try_active_neural[k].valid = 0;
                }
            }
            if(ThisTask == 0) {
                for(int k = 0; k < n_slots; k++) {
                    const LearnedPeak &pk = try_peaks[k];

                    std::vector<int> &pk_idx = pk_idx_cache[k];
                    std::vector<double> pk_r;
                    const double r_cut = 1.2 * pk.r_max;
                    for(int s = 0; s < (int)all_samps.size(); s++) {
                        if(!do_soft_compat(all_samps[s].soft, pk.soft_med)) {continue;}
                        const Vec3<double> sp{all_samps[s].pos[0], all_samps[s].pos[1], all_samps[s].pos[2]};
                        const double r = do_min_image(sp, pk.ctr).norm();
                        if(r <= r_cut) {
                            pk_idx.push_back(s);
                            pk_r.push_back(r);
                        }
                    }
                    double r_95 = pk.r_max;
                    if(!pk_r.empty()) {
                        const size_t i90 = std::min(pk_r.size() - 1, (pk_r.size() * 90u) / 100u);
                        std::nth_element(pk_r.begin(), pk_r.begin() + i90, pk_r.end());
                        r_95 = std::max(0.05 * pk.r_max, std::min(pk.r_max, pk_r[i90] * 1.20));
                    }
                    pk_r95_cache[k] = r_95;

                    /* Scale-stratified candidate list trying BOTH full op0 and compact op0 per slot
                     * so a stale/failing full model can never block a usable compact model. For rescued
                     * peaks, evaluate the rescuing (slot, kind) FIRST and require any selected model
                     * to satisfy the full rescue acceptance criteria. */
                    const int base_s = (pk.neural_slot >= 0 && pk.neural_slot < n_snap_slots) ? pk.neural_slot : k;
                    const int spec_s = spec_dst_slot[k];
                    const int cand_slots[2] = { is_spec ? spec_s : base_s, is_spec ? base_s : spec_s };
                    struct CandOpt { int sid; int kind; };
                    CandOpt cands[4];
                    int n_cands = 0;
                    auto push_cand = [&](int sid, int kind) {
                        if(sid < 0 || sid >= n_snap_slots) {return;}
                        if(kind == 1 && !pre_has_full[sid]) {return;}
                        if(kind == 2 && !pre_has_cmp[sid])  {return;}
                        for(int i = 0; i < n_cands; i++) {
                            if(cands[i].sid == sid && cands[i].kind == kind) {return;}
                        }
                        if(n_cands < 4) {cands[n_cands++] = CandOpt{sid, kind};}
                    };
                    if(pk.rescued_by_op0 == 1 || pk.rescued_by_op0 == 2) {
                        push_cand(base_s, pk.rescued_by_op0);
                    }
                    for(int cs = 0; cs < 2; cs++) {
                        push_cand(cand_slots[cs], 1);
                        push_cand(cand_slots[cs], 2);
                    }

                    int picked_s = cand_slots[0];
                    int picked_k = 0;
                    bool any_frame_ok = false;
                    try_hyb_med_rel[k] = pk.med_rel_res;

                    if((int)pk_idx.size() >= 32) {
                        const double a_rel_fl = 0.02 * std::max(pk.a_scale, 1.0e-30);
                        const int n_pk = (int)pk_idx.size();
                        const int n_take = std::min(n_pk, 256);
                        std::vector<double> spl_ax((size_t)n_take, 0.0), spl_ay((size_t)n_take, 0.0), spl_az((size_t)n_take, 0.0);
                        std::vector<double> v_e2s((size_t)n_take, 0.0), v_ia2((size_t)n_take, 0.0), v_r2((size_t)n_take, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_take >= 64)
#endif
                        for(int u = 0; u < n_take; u++) {
                            const int j = (int)(((long long)u * n_pk) / n_take);
                            const SampleRec &sr = all_samps[pk_idx[j]];
                            double asx = 0.0, asy = 0.0, asz = 0.0;
                            pk.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2],
                                              pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                              wx, wy, wz, bx, by, bz, asx, asy, asz);
                            spl_ax[u] = asx; spl_ay[u] = asy; spl_az[u] = asz;
                            const double ex_s = sr.acc[0] - asx, ey_s = sr.acc[1] - asy, ez_s = sr.acc[2] - asz;
                            const double inv_a = 1.0 / std::max(sr.anorm, a_rel_fl);
                            v_e2s[u] = ex_s*ex_s + ey_s*ey_s + ez_s*ez_s;
                            v_ia2[u] = inv_a * inv_a;
                            const Vec3<double> sp{sr.pos[0], sr.pos[1], sr.pos[2]};
                            v_r2[u] = do_min_image(sp, pk.ctr).norm_sq();
                        }
                        std::vector<double> r2_sort = v_r2;
                        const size_t r_mid = r2_sort.size() / 2;
                        std::nth_element(r2_sort.begin(), r2_sort.begin() + r_mid, r2_sort.end());
                        const double r_in_cut = std::max(std::sqrt(r2_sort[r_mid]), 0.25 * r_95);
                        const double r_in_cut2 = r_in_cut * r_in_cut;
                        auto vec_med = [](std::vector<double> &v) -> double {
                            if(v.size() < 8u) {return 1.0;}
                            const size_t m = v.size() / 2u;
                            std::nth_element(v.begin(), v.begin() + m, v.end());
                            return std::isfinite(v[m]) ? v[m] : 1.0;
                        };
                        double err2_spl = 0.0, err2_spl_in = 0.0, rel2_spl = 0.0, rel2_spl_out = 0.0;
                        int n_chk = 0, n_chk_in = 0, n_chk_out = 0;
                        std::vector<double> spl_all_errs, spl_in_errs, spl_out_errs;
                        spl_all_errs.reserve((size_t)n_take);
                        spl_in_errs.reserve((size_t)n_take); spl_out_errs.reserve((size_t)n_take);
                        for(int u = 0; u < n_take; u++) {
                            const double e2s = v_e2s[u], ia2 = v_ia2[u];
                            const double es_rel = std::sqrt(e2s * ia2);
                            spl_all_errs.push_back(es_rel);
                            err2_spl += e2s; rel2_spl += e2s * ia2; n_chk++;
                            if(v_r2[u] < r_in_cut2) {
                                err2_spl_in += e2s; spl_in_errs.push_back(es_rel); n_chk_in++;
                            } else {
                                rel2_spl_out += e2s * ia2; spl_out_errs.push_back(es_rel); n_chk_out++;
                            }
                        }
                        const double spl_med_all = vec_med(spl_all_errs);
                        try_in_med_rel[k]  = vec_med(spl_in_errs);
                        try_out_med_rel[k] = vec_med(spl_out_errs);

                        std::vector<double> hyb_rel_errs((size_t)n_take, 0.0), v_e2h((size_t)n_take, 0.0);
                        std::vector<double> hyb_in_errs, hyb_out_errs;
                        hyb_in_errs.reserve((size_t)n_take); hyb_out_errs.reserve((size_t)n_take);
                        for(int ci = 0; ci < n_cands; ci++) {
                            const int sid = cands[ci].sid;
                            const int kind = cands[ci].kind;
                            const MLNeuralPotential &cand_nn = (kind == 1) ? pre_slot_neural_full[sid] : pre_slot_neural_cmp[sid];
                            if(cand_nn.valid == 0) {continue;}
                            const double c_drift = do_min_image(Vec3<double>{cand_nn.ctr[0], cand_nn.ctr[1], cand_nn.ctr[2]}, pk.ctr).norm();
                            const bool s_ok = (cand_nn.r_scale >= 0.55 * r_95) && (cand_nn.r_scale <= 12.0 * r_95);
                            if(!(s_ok && c_drift < 0.35 * std::max(r_95, cand_nn.r_scale))) {continue;}
                            if(!any_frame_ok) {picked_s = sid; picked_k = kind; any_frame_ok = true;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_take >= 64)
#endif
                            for(int u = 0; u < n_take; u++) {
                                const int j = (int)(((long long)u * n_pk) / n_take);
                                const SampleRec &sr = all_samps[pk_idx[j]];
                                double dax = 0.0, day = 0.0, daz = 0.0;
                                cand_nn.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2],
                                                       pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                                       wx, wy, wz, bx, by, bz, dax, day, daz);
                                const double ex_h = sr.acc[0] - (spl_ax[u] + dax);
                                const double ey_h = sr.acc[1] - (spl_ay[u] + day);
                                const double ez_h = sr.acc[2] - (spl_az[u] + daz);
                                const double e2h = ex_h*ex_h + ey_h*ey_h + ez_h*ez_h;
                                v_e2h[u] = e2h;
                                hyb_rel_errs[u] = std::sqrt(e2h * v_ia2[u]);
                            }
                            double err2_hyb = 0.0, err2_hyb_in = 0.0, rel2_hyb = 0.0, rel2_hyb_out = 0.0;
                            hyb_in_errs.clear(); hyb_out_errs.clear();
                            for(int u = 0; u < n_take; u++) {
                                const double e2h = v_e2h[u], ia2 = v_ia2[u];
                                err2_hyb += e2h; rel2_hyb += e2h * ia2;
                                if(v_r2[u] < r_in_cut2) {
                                    err2_hyb_in += e2h; hyb_in_errs.push_back(hyb_rel_errs[u]);
                                } else {
                                    rel2_hyb_out += e2h * ia2; hyb_out_errs.push_back(hyb_rel_errs[u]);
                                }
                            }
                            const bool inner_ok = (n_chk_in >= 4) && (err2_hyb_in <= 1.02 * err2_spl_in);
                            const bool outer_ok = (n_chk_out < 4) || (rel2_hyb_out <= 1.02 * rel2_spl_out);
                            if(n_chk >= 16 && std::isfinite(err2_hyb) && std::isfinite(rel2_hyb) &&
                               err2_hyb < 0.98 * err2_spl && rel2_hyb <= 0.98 * rel2_spl && inner_ok && outer_ok) {
                                const size_t mid = hyb_rel_errs.size() / 2;
                                std::nth_element(hyb_rel_errs.begin(), hyb_rel_errs.begin() + mid, hyb_rel_errs.end());
                                const double h_med = std::isfinite(hyb_rel_errs[mid]) ? hyb_rel_errs[mid] : 1.0;
                                const bool rescue_ok = (pk.rescued_by_op0 == 0) ||
                                    (std::isfinite(hyb_rel_errs[mid]) && h_med <= DO_PEAK_REL_MAX && h_med < 0.85 * spl_med_all);
                                const double in_m  = vec_med(hyb_in_errs);
                                const double out_m = vec_med(hyb_out_errs);
                                const double spec_med_lim = (is_spec && (cand_b - min_coll >= 8)) ? 0.025 : 0.040;
                                const bool strict_ok = (n_chk_in >= 8 && n_chk_out >= 8 &&
                                                        err2_hyb_in <= 0.98 * err2_spl_in &&
                                                        rel2_hyb_out <= 0.98 * rel2_spl_out &&
                                                        std::isfinite(hyb_rel_errs[mid]) &&
                                                        h_med <= spec_med_lim);
                                if(rescue_ok && (!is_spec || strict_ok)) {
                                    picked_s = sid;
                                    picked_k = kind;
                                    try_use_neural_pk[k] = 1;
                                    try_hyb_med_rel[k] = h_med;
                                    try_in_med_rel[k]  = in_m;
                                    try_out_med_rel[k] = out_m;
                                    op0_expand_ok_pk[k] = strict_ok ? 1 : 0;
                                    break;
                                }
                            }
                        }
                    } else {
                        for(int ci = 0; ci < n_cands; ci++) {
                            const int sid = cands[ci].sid;
                            const int kind = cands[ci].kind;
                            const MLNeuralPotential &cand_nn = (kind == 1) ? pre_slot_neural_full[sid] : pre_slot_neural_cmp[sid];
                            const double c_drift = do_min_image(Vec3<double>{cand_nn.ctr[0], cand_nn.ctr[1], cand_nn.ctr[2]}, pk.ctr).norm();
                            const bool s_ok = (cand_nn.r_scale >= 0.55 * r_95) && (cand_nn.r_scale <= 12.0 * r_95);
                            if(s_ok && c_drift < 0.35 * std::max(r_95, cand_nn.r_scale)) {
                                picked_s = sid; picked_k = kind; any_frame_ok = true; break;
                            }
                        }
                    }
                    try_chosen_slot[k] = picked_s;
                    try_chosen_kind[k] = picked_k;
                    (void)any_frame_ok;
                    if(picked_s >= 0 && picked_s < n_snap_slots && picked_k == 1) {
                        try_active_neural[k] = pre_slot_neural_full[picked_s];
                    } else if(picked_s >= 0 && picked_s < n_snap_slots && picked_k == 2) {
                        try_active_neural[k] = pre_slot_neural_cmp[picked_s];
                    } else if(picked_s >= 0 && picked_s < n_snap_slots) {
                        try_active_neural[k] = pre_slot_neural[picked_s];
                    } else {
                        try_active_neural[k].valid = 0;
                    }
                }
            }
            if(n_slots > 0) {
                MPI_Bcast(try_chosen_slot,   n_slots, MPI_INT,    0, MPI_COMM_WORLD);
                MPI_Bcast(try_chosen_kind,   n_slots, MPI_INT,    0, MPI_COMM_WORLD);
                MPI_Bcast(try_use_neural_pk, n_slots, MPI_INT,    0, MPI_COMM_WORLD);
                MPI_Bcast(op0_expand_ok_pk,  n_slots, MPI_INT,    0, MPI_COMM_WORLD);
                MPI_Bcast(try_hyb_med_rel,   n_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                MPI_Bcast(try_in_med_rel,    n_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                MPI_Bcast(try_out_med_rel,   n_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                for(int k = 0; k < n_slots; k++) {
                    const int sid = try_chosen_slot[k];
                    const int kind = try_chosen_kind[k];
                    if(sid >= 0 && sid < n_snap_slots && kind == 1) {
                        try_active_neural[k] = pre_slot_neural_full[sid];
                        if(try_use_neural_pk[k] != 0) {try_peaks[k].neural_slot = sid;}
                    } else if(sid >= 0 && sid < n_snap_slots && kind == 2) {
                        try_active_neural[k] = pre_slot_neural_cmp[sid];
                        if(try_use_neural_pk[k] != 0) {try_peaks[k].neural_slot = sid;}
                    } else if(sid >= 0 && sid < n_snap_slots) {
                        try_active_neural[k] = pre_slot_neural[sid];
                    } else {
                        try_active_neural[k].valid = 0;
                    }
                }
            }

            /* Evaluate whether speculative ML expansion clears BOTH the strict collective op0 gate
             * (at least one valid peak strictly improved <= 0.98 in BOTH inner & outer regions by
             * live op0, AND every valid peak either op0-improved or already at the <=2.5% shot-noise
             * floor with inner/outer <=4.0%, with overall worst <= 0.040) AND all encounter / COM-jerk safeguards. */
            int n_valid_check = 0;
            int n_op0_improved = 0;
            bool all_peaks_certified = true;
            bool spec_has_rot  = false;
            double worst_rel_hyb_own = 0.0;
            for(int k = 0; k < n_peaks; k++) {
                const bool v_ok = (try_peaks[k].valid != 0) &&
                    !(try_peaks[k].rescued_by_op0 != 0 && (k >= n_slots || try_use_neural_pk[k] == 0));
                if(!v_ok) {continue;}
                n_valid_check++;
                spec_has_rot = spec_has_rot || try_peaks[k].has_rotation() || (try_peaks[k].is_bar != 0);
                const bool op0_ok = (k < n_slots && op0_expand_ok_pk[k] != 0);
                const double eff_k = (k < n_slots && try_use_neural_pk[k] != 0)
                    ? try_hyb_med_rel[k]
                    : try_peaks[k].med_rel_res;
                const bool spl_already_tight = (k < n_slots &&
                    eff_k <= 0.025 && try_in_med_rel[k] <= 0.040 && try_out_med_rel[k] <= 0.040);
                if(op0_ok) {
                    n_op0_improved++;
                    worst_rel_hyb_own = std::max(worst_rel_hyb_own, try_hyb_med_rel[k]);
                } else if(spl_already_tight) {
                    worst_rel_hyb_own = std::max(worst_rel_hyb_own, eff_k);
                } else {
                    all_peaks_certified = false;
                }
            }
            const bool strict_expand_pass = (n_valid_check >= 1) && (n_op0_improved >= 1) &&
                                            !spec_has_rot && all_peaks_certified &&
                                            (worst_rel_hyb_own <= 0.040);
            const int strict_q_cap = strict_expand_pass
                ? ((worst_rel_hyb_own <= 0.025) ? 8 : 7)
                : DO_MAX_JUMP_BINS;

            if(is_spec) {
                bool spec_useful = false;
                if(strict_expand_pass) {
                    /* Finalize unvalidated rescued peaks BEFORE encounter and COM-jerk checks
                     * so speculative validation and live promotion evaluate the exact same peak set. */
                    for(int k = 0; k < n_peaks; k++) {
                        if(try_peaks[k].rescued_by_op0 != 0 && (k >= n_slots || try_use_neural_pk[k] == 0)) {
                            try_peaks[k].valid = 0;
                            try_peaks[k].r_max = 0.0;
                            try_peaks[k].r_promote_max = 0.0;
                        }
                    }
                    /* Run full non-mutating pairwise encounter, per-bin COM-jerk freshness, concentric-species
                     * inheritance, and unmatched-peak checks for each candidate bin in (best_b_cls, cand_b]. */
                    double spec_max_dt_enc = 1.0e300;
                    for(int j = 0; j < n_peaks; j++) {
                        if(!try_peaks[j].valid) {continue;}
                        const LearnedPeak &pa = try_peaks[j];
                        for(int k = j + 1; k < n_peaks; k++) {
                            if(!try_peaks[k].valid) {continue;}
                            const LearnedPeak &pb = try_peaks[k];
                            const double dist = do_min_image(pa.ctr, pb.ctr).norm();
                            const double vrel = (pa.v_ctr - pb.v_ctr).norm();
                            const bool conc = do_concentric_species(pa, pb, dist) &&
                                vrel < 0.5 * std::max(pa.v_scale, pb.v_scale);
                            const double v_eff = std::max(vrel, std::max(pa.v_scale, pb.v_scale));
                            if(!conc && v_eff > 1.0e-12) {
                                spec_max_dt_enc = std::min(spec_max_dt_enc, 0.10 * (dist / v_eff));
                            }
                        }
                    }
                    /* Certify ONLY cand_b itself (never let cand_b's force fit authorize a lower bin
                     * with a different particle population; lower bins are evaluated directly as
                     * subsequent cand_bins entries with their own discovery & force certification). */
                    if(cand_b <= min_coll + strict_q_cap && can_open_ml[cand_b]) {
                        const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(cand_b);
                        if(All.Ti_Current + cand_step <= TIMEBASE) {
                            const double cand_dt = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + cand_step);
                            const double cand_dk = get_gravkick_factor(All.Ti_Current, All.Ti_Current + cand_step, -1, 0);
                            double max_dtdk_b = 1.0e300;
                            int eff_q_b = strict_q_cap;
                            double tmp_a_ext[DO_MAX_PEAKS] = {0.0};
                            eval_bin_com_jerk(try_peaks, cand_b, strict_q_cap, can_open_ml, true, cand_dt,
                                              std::max(cand_dt, dt_widest_elig),
                                              tmp_a_ext, max_dtdk_b, eff_q_b);
                            if(cand_b <= min_coll + eff_q_b && cand_dt <= spec_max_dt_enc && (cand_dt * cand_dk) <= max_dtdk_b) {
                                spec_useful = true;
                            }
                        }
                    }
                }
                if(!spec_useful) {
                    /* Break the expanded-peak training deadlock: capture rank-0 samples for any
                     * valid expanded peak that lacked a scale-matched/validated op0 model into its
                     * dedicated expanded-scale slot (6..11) so classical q<=6 never overwrites it.
                     * When n_op0_improved == 0, keep at least one eligible peak in staging even if
                     * spline residuals are <=2% so op0 can unlock the strict n_op0_improved >= 1 gate. */
                    if(ThisTask == 0 && !strict_expand_pass) {
                        for(int k = 0; k < n_slots; k++) {
                            if(try_peaks[k].valid == 0 || op0_expand_ok_pk[k] != 0) {continue;}
                            const bool at_floor = (try_in_med_rel[k] <= 0.020 && try_out_med_rel[k] <= 0.020 && try_hyb_med_rel[k] <= 0.020);
                            if(at_floor && n_op0_improved > 0) {continue;}
                            if((int)pk_idx_cache[k].size() < 32) {continue;}
                            const int dst_slot = spec_dst_slot[k];
                            if(dst_slot < 0 || dst_slot >= DO_MAX_PEAKS) {continue;}
                            SpecTrainCand sc{};
                            sc.slot_id = dst_slot;
                            sc.pk      = try_peaks[k];
                            sc.nn      = (dst_slot < n_snap_slots) ? pre_slot_neural[dst_slot] : MLNeuralPotential{};
                            const bool sp_has = (sc.nn.valid != 0);
                            const double sp_dr = sp_has
                                ? do_min_image(Vec3<double>{sc.nn.ctr[0], sc.nn.ctr[1], sc.nn.ctr[2]}, sc.pk.ctr).norm()
                                : 1.0e30;
                            sc.cand_ok = sp_has && (sc.nn.r_scale >= 0.55 * pk_r95_cache[k]) &&
                                         (sc.nn.r_scale <= 12.0 * pk_r95_cache[k]) &&
                                         (sp_dr < 0.35 * std::max(pk_r95_cache[k], sc.nn.r_scale));
                            sc.r_95    = pk_r95_cache[k];
                            const int n_pk = (int)pk_idx_cache[k].size();
                            const int n_cp = std::min(n_pk, 1024);
                            sc.samps.reserve(n_cp);
                            for(int u = 0; u < n_cp; u++) {
                                const int j = (int)(((long long)u * n_pk) / n_cp);
                                sc.samps.push_back(all_samps[pk_idx_cache[k][j]]);
                            }
                            spec_train_cands.push_back(std::move(sc));
                        }
                        /* Also stage any rejected spline-rescue candidates from this speculative attempt
                         * so rescue models still receive training even when no classical bin opens. */
                        for(size_t r = 0; r < try_rej_rescue.size() && r < (size_t)DO_MAX_RESCUE_SLOTS; r++) {
                            const int rs = try_rej_rescue[r].slot_id;
                            if(rs < 0 || rs >= DO_MAX_PEAKS) {continue;}
                            const LearnedPeak &rpk = try_rej_rescue[r].pk;
                            std::vector<int> r_idx;
                            std::vector<double> r_rad;
                            const double r_cut = 1.2 * rpk.r_max;
                            for(int s = 0; s < (int)all_samps.size(); s++) {
                                if(!do_soft_compat(all_samps[s].soft, rpk.soft_med)) {continue;}
                                const Vec3<double> sp{all_samps[s].pos[0], all_samps[s].pos[1], all_samps[s].pos[2]};
                                const double rdist = do_min_image(sp, rpk.ctr).norm();
                                if(rdist <= r_cut) {r_idx.push_back(s); r_rad.push_back(rdist);}
                            }
                            if((int)r_idx.size() < 32) {continue;}
                            double r_95_r = rpk.r_max;
                            if(!r_rad.empty()) {
                                const size_t i85 = std::min(r_rad.size() - 1, (r_rad.size() * 85u) / 100u);
                                std::nth_element(r_rad.begin(), r_rad.begin() + i85, r_rad.end());
                                r_95_r = std::max(0.05 * rpk.r_max, std::min(rpk.r_max, r_rad[i85] * 1.15));
                            }
                            SpecTrainCand sc{};
                            sc.slot_id = rs;
                            sc.pk      = rpk;
                            sc.nn      = (rs < n_snap_slots) ? pre_slot_neural[rs] : MLNeuralPotential{};
                            const bool r_has = (sc.nn.valid != 0);
                            const double r_dr = r_has
                                ? do_min_image(Vec3<double>{sc.nn.ctr[0], sc.nn.ctr[1], sc.nn.ctr[2]}, rpk.ctr).norm()
                                : 1.0e30;
                            sc.cand_ok = r_has && (sc.nn.r_scale >= 0.55 * r_95_r) &&
                                         (sc.nn.r_scale <= 12.0 * r_95_r) &&
                                         (r_dr < 0.35 * std::max(r_95_r, sc.nn.r_scale));
                            sc.r_95    = r_95_r;
                            const int n_rk = (int)r_idx.size();
                            const int n_cp = std::min(n_rk, 1024);
                            sc.samps.reserve(n_cp);
                            for(int u = 0; u < n_cp; u++) {
                                const int j = (int)(((long long)u * n_rk) / n_cp);
                                sc.samps.push_back(all_samps[r_idx[j]]);
                            }
                            spec_train_cands.push_back(std::move(sc));
                        }
                    }
                    /* ZERO window/macro-jerk globals were modified during speculation — try next bin or fall back.
                     * Only arm the model-generation cooldown when op0 models themselves failed (!strict_expand_pass);
                     * COM-evidence / encounter rejections stay eligible on the next aligned step. */
                    g_stat_op0_expand_rej++;
                    if(!strict_expand_pass && cand_b >= 0 && cand_b < TIMEBINS) {
                        g_failed_expand_sig[cand_b] = make_bin_sig(cand_b);
                        g_failed_expand_win[cand_b] = (long long)All.NumCurrentTiStep;
                        g_has_failed_expand_sig[cand_b] = true;
                    }
                    continue;
                }
                /* Speculative attempt survived every collective gate and safeguard -> commit state. */
                if(cand_b >= 0 && cand_b < TIMEBINS) {g_has_failed_expand_sig[cand_b] = false;}
                g_stat_op0_expand_ok++;
                ml_expand_accepted = true;
                ml_expand_q_cap = strict_q_cap;
                if(ThisTask == 0) {
                    if(All.ComovingIntegrationOn == 0) {g_prev_orient.swap(spec_orient);}
                    g_stat_fit_attempts += spec_dstat.fit_attempts;
                    g_stat_fit_ok       += spec_dstat.fit_ok;
                    g_stat_fit_rej_med  += spec_dstat.fit_rej_med;
                    g_stat_rej_r        += spec_dstat.rej_r;
                    g_stat_rej_rel      += spec_dstat.rej_rel;
                    g_stat_op0_rescue   += spec_dstat.op0_rescue;
                }
            }

            /* Commit accepted attempt's discovery, validation, and active-model globals. */
            g_peaks.swap(try_peaks);
            g_rej_rescue_cands.swap(try_rej_rescue);
            for(int k = 0; k < DO_MAX_PEAKS; k++) {
                g_active_neural[k] = try_active_neural[k];
                g_use_neural_pk[k] = try_use_neural_pk[k];
                g_use_neural_kind[k] = (try_use_neural_pk[k] != 0) ? try_chosen_kind[k] : 0;
                g_hyb_med_rel[k]   = try_hyb_med_rel[k];
            }
            for(int s = 0; s < n_snap_slots; s++) {
                if(pre_slot_neural[s].valid != 0) {
                    g_slot_neural[s] = pre_slot_neural[s];
                }
            }
            for(int k = 0; k < n_slots; k++) {
                const int src_slot = g_peaks[k].neural_slot;
                if(src_slot >= 0 && src_slot < n_snap_slots) {
                    g_slot_neural[src_slot] = pre_slot_neural[src_slot];
                }
            }
            for(int r = 0; r < n_rescue && r < DO_MAX_RESCUE_SLOTS; r++) {
                const int rs = peak_info[2 + r];
                if(rs >= 0 && rs < n_snap_slots) {
                    g_slot_neural[rs] = pre_slot_neural[rs];
                }
            }

            /* Commit sample ring updates and training submissions ONLY for the chosen attempt! */
            if(!step_win_count_bumped) {g_neural_win_count++; step_win_count_bumped = true;}
            Op0TrainStageBuf tb{};
            if(ThisTask == 0) {
                for(int s = 0; s < DO_MAX_PEAKS; s++) {tb.slot_ring_touched[s] = step_slot_staged[s];}
                /* Reserve all accepted peak home/training/rescue slots BEFORE staging rejected
                 * speculative candidates so a throttled accepted peak's slot is never overwritten. */
                bool accepted_reserved_slot[DO_MAX_PEAKS] = {false};
                for(int s = 0; s < DO_MAX_PEAKS; s++) {accepted_reserved_slot[s] = step_slot_staged[s];}
                for(int k = 0; k < n_slots; k++) {
                    const LearnedPeak &pk = g_peaks[k];
                    const int home_s = orig_home_slot[k];
                    if(home_s >= 0 && home_s < DO_MAX_PEAKS) {accepted_reserved_slot[home_s] = true;}
                    int dst_slot = is_spec ? spec_dst_slot[k] : home_s;
                    if(dst_slot >= 0 && dst_slot < DO_MAX_PEAKS) {
                        accepted_reserved_slot[dst_slot] = true;
                        const bool dst_used = (g_use_neural_pk[k] != 0 && try_chosen_slot[k] == dst_slot);
                        const MLNeuralPotential &dst_nn = (dst_slot < n_snap_slots)
                            ? ((dst_used && g_use_neural_kind[k] == 2) ? pre_slot_neural_cmp[dst_slot]
                               : ((dst_used && g_use_neural_kind[k] == 1) ? pre_slot_neural_full[dst_slot]
                                  : pre_slot_neural[dst_slot]))
                            : MLNeuralPotential{};
                        const bool dst_has = (dst_nn.valid != 0);
                        const double dst_dr = dst_has
                            ? do_min_image(Vec3<double>{dst_nn.ctr[0], dst_nn.ctr[1], dst_nn.ctr[2]}, pk.ctr).norm()
                            : 1.0e30;
                        const bool dst_cand_ok = dst_has && (dst_nn.r_scale >= 0.55 * pk_r95_cache[k]) &&
                                                 (dst_nn.r_scale <= 12.0 * pk_r95_cache[k]) &&
                                                 (dst_dr < 0.35 * std::max(pk_r95_cache[k], dst_nn.r_scale));
                        stage_slot_training(tb, dst_slot, pk, dst_nn, dst_cand_ok, dst_used,
                                            pk_r95_cache[k], all_samps, pk_idx_cache[k], /*is_spec_cand=*/is_spec);
                    }
                }
                for(int r = 0; r < n_rescue && r < DO_MAX_RESCUE_SLOTS; r++) {
                    const int rs = peak_info[2 + r];
                    if(rs < 0 || rs >= DO_MAX_PEAKS) {continue;}
                    accepted_reserved_slot[rs] = true;
                    const LearnedPeak &rpk = g_rej_rescue_cands[r].pk;
                    const MLNeuralPotential &rnn = g_slot_neural[rs];
                    const bool r_has = (rnn.valid != 0);
                    std::vector<int> r_idx;
                    std::vector<double> r_rad;
                    const double r_cut = 1.2 * rpk.r_max;
                    for(int s = 0; s < (int)all_samps.size(); s++) {
                        if(!do_soft_compat(all_samps[s].soft, rpk.soft_med)) {continue;}
                        const Vec3<double> sp{all_samps[s].pos[0], all_samps[s].pos[1], all_samps[s].pos[2]};
                        const double rdist = do_min_image(sp, rpk.ctr).norm();
                        if(rdist <= r_cut) {r_idx.push_back(s); r_rad.push_back(rdist);}
                    }
                    double r_95_r = rpk.r_max;
                    if(!r_rad.empty()) {
                        const size_t i85 = std::min(r_rad.size() - 1, (r_rad.size() * 85u) / 100u);
                        std::nth_element(r_rad.begin(), r_rad.begin() + i85, r_rad.end());
                        r_95_r = std::max(0.05 * rpk.r_max, std::min(rpk.r_max, r_rad[i85] * 1.15));
                    }
                    const double r_drift = r_has
                        ? do_min_image(Vec3<double>{rnn.ctr[0], rnn.ctr[1], rnn.ctr[2]}, rpk.ctr).norm()
                        : 1.0e30;
                    const bool r_cand_ok = r_has && (rnn.r_scale >= 0.55 * r_95_r) &&
                                           (rnn.r_scale <= 12.0 * r_95_r) && (r_drift < 0.35 * std::max(r_95_r, rnn.r_scale));
                    stage_slot_training(tb, rs, rpk, rnn, r_cand_ok, false, r_95_r,
                                        all_samps, r_idx, /*is_spec_cand=*/false);
                }
                /* Two-pass reverse order (smallest viable bin first): Pass 1 prioritizes candidates
                 * with enough in-ball samples to stage immediately so a smaller sub-floor bin cannot
                 * block a larger viable bin; Pass 2 lets remaining unclaimed slots accumulate in ring. */
                for(int pass = 0; pass < 2; pass++) {
                    for(size_t ri = spec_train_cands.size(); ri > 0; ri--) {
                        const auto &sc = spec_train_cands[ri - 1];
                        if(sc.slot_id < 0 || sc.slot_id >= DO_MAX_PEAKS) {continue;}
                        if(accepted_reserved_slot[sc.slot_id] || tb.slot_ring_touched[sc.slot_id]) {continue;}
                        if(pass == 0) {
                            int n_in = 0;
                            const double rt = std::max(sc.r_95, 1.0e-30);
                            for(const auto &sr : sc.samps) {
                                if(do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, sc.pk.ctr).norm() <= rt) {n_in++;}
                            }
                            const int min_need = (sc.slot_id < op0_cmp_nslots) ? min_compact_op0_val : min_generic_op0_val;
                            if(n_in < min_need) {continue;}
                        }
                        std::vector<int> sc_idx(sc.samps.size());
                        for(size_t i = 0; i < sc.samps.size(); i++) {sc_idx[i] = (int)i;}
                        stage_slot_training(tb, sc.slot_id, sc.pk, sc.nn, sc.cand_ok, false, sc.r_95,
                                            sc.samps, sc_idx, /*is_spec_cand=*/true);
                    }
                }
                for(int s = 0; s < DO_MAX_PEAKS; s++) {
                    if(tb.need_train[s] != 0) {step_slot_staged[s] = true;}
                }
                spec_train_cands.clear();
            }
            dispatch_staged_training(tb.need_train, tb.train_warm, tb.train_use_cmp,
                                     tb.train_rscale, tb.train_ascale, tb.train_ctr, tb.train_vctr,
                                     tb.train_samps, tb.train_pkeys);

            /* Any peak rescued by op0 must pass full inner/outer g_use_neural_pk validation
             * after the collective op0 sync, or be invalidated on all ranks before any promotion. */
            int n_valid_peaks = 0;
            for(int k = 0; k < n_peaks; k++) {
                if(g_peaks[k].rescued_by_op0 != 0 && (k >= n_slots || g_use_neural_pk[k] == 0)) {
                    g_peaks[k].valid = 0;
                    g_peaks[k].r_max = 0.0;
                    g_peaks[k].r_promote_max = 0.0;
                }
                if(g_peaks[k].valid != 0) {n_valid_peaks++;}
            }
            if(n_valid_peaks == 0) {
                g_peaks.clear();
                break; /* exit attempt loop with best_b==0 so pending spec_train_cands still flush */
            }
        }
#else
        g_peaks.swap(try_peaks);
#endif
        final_n_peaks = n_peaks;
        best_b = cand_b;
        for(int b = 0; b < TIMEBINS; b++) {
            can_open_bin[b] = is_spec ? can_open_ml[b] : can_open_cls[b];
        }
        break;
    }
#ifdef ML_NEURAL_POTENTIAL
    /* Rank-symmetric flush of pending speculative training candidates even when no window opens,
     * using the exact same stage_slot_training policy as accepted windows. */
    {
        int has_spec_cands = (ThisTask == 0 && !spec_train_cands.empty()) ? 1 : 0;
        MPI_Bcast(&has_spec_cands, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if(has_spec_cands) {
            Op0TrainStageBuf tb{};
            if(!step_win_count_bumped) {g_neural_win_count++; step_win_count_bumped = true;} /* rank-symmetric increment under broadcast has_spec_cands, at most once per step */
            if(ThisTask == 0) {
                for(int s = 0; s < DO_MAX_PEAKS; s++) {tb.slot_ring_touched[s] = step_slot_staged[s];}
                for(int pass = 0; pass < 2; pass++) {
                    for(size_t ri = spec_train_cands.size(); ri > 0; ri--) {
                        const auto &sc = spec_train_cands[ri - 1];
                        if(sc.slot_id < 0 || sc.slot_id >= DO_MAX_PEAKS || tb.slot_ring_touched[sc.slot_id]) {continue;}
                        if(pass == 0) {
                            int n_in = 0;
                            const double rt = std::max(sc.r_95, 1.0e-30);
                            for(const auto &sr : sc.samps) {
                                if(do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, sc.pk.ctr).norm() <= rt) {n_in++;}
                            }
                            const int min_need = (sc.slot_id < op0_cmp_nslots) ? min_compact_op0_val : min_generic_op0_val;
                            if(n_in < min_need) {continue;}
                        }
                        std::vector<int> sc_idx(sc.samps.size());
                        for(size_t i = 0; i < sc.samps.size(); i++) {sc_idx[i] = (int)i;}
                        stage_slot_training(tb, sc.slot_id, sc.pk, sc.nn, sc.cand_ok, false, sc.r_95,
                                            sc.samps, sc_idx, /*is_spec_cand=*/true);
                    }
                }
                for(int s = 0; s < DO_MAX_PEAKS; s++) {
                    if(tb.need_train[s] != 0) {step_slot_staged[s] = true;}
                }
                spec_train_cands.clear();
            }
            dispatch_staged_training(tb.need_train, tb.train_warm, tb.train_use_cmp,
                                     tb.train_rscale, tb.train_ascale, tb.train_ctr, tb.train_vctr,
                                     tb.train_samps, tb.train_pkeys);
        }
    }
#endif
    };
    run_attempt_bins(cand_bins);
    if(final_n_peaks <= 0 || best_b <= 0) {
#ifdef ML_NEURAL_POTENTIAL
        if(!deferred_cold_spec_bins.empty()) {
            run_attempt_bins(deferred_cold_spec_bins);
        }
#endif
        g_time_fit += timediff(t0, my_second());
        return;
    }

    /* Gate the jump ceiling and pairwise encounter time from the same
     * broadcast peak data and undilated clock on every rank.
     * Classical control uses 4/5/6 bins; strict collective op0 expansion unlocks 7/8 bins. */
    double worst_rel_cls = 0.0, worst_rel = 0.0;
    bool has_rotating_peak = false;
    for(size_t k = 0; k < g_peaks.size(); k++) {
        const auto &pk = g_peaks[k];
        if(!pk.valid) {continue;}
        worst_rel_cls = std::max(worst_rel_cls, pk.med_rel_res);
        double eff_rel = pk.med_rel_res;
#ifdef ML_NEURAL_POTENTIAL
        if(k < (size_t)DO_MAX_PEAKS && g_use_neural_pk[k] != 0) {
            /* Always gate the jump cap with the selected integrating model's validated residual
             * (never retaining a different rescuing model's smaller pk.med_rel_res). */
            eff_rel = g_hyb_med_rel[k];
        }
#endif
        worst_rel = std::max(worst_rel, eff_rel);
        has_rotating_peak = has_rotating_peak || pk.has_rotation() || (pk.is_bar != 0);
    }
    /* Limit the window to a 16x jump when tracking a bar to resolve its pattern phase. */
    const int max_jump_q_cls = has_rotating_peak ? 4 : ((worst_rel_cls <= 0.05) ? DO_MAX_JUMP_BINS : ((worst_rel_cls <= 0.09) ? 5 : 4));
    int max_jump_q           = has_rotating_peak ? 4 : ((worst_rel <= 0.05) ? DO_MAX_JUMP_BINS : ((worst_rel <= 0.09) ? 5 : 4));
    if(ml_expand_accepted && !has_rotating_peak && ml_expand_q_cap > max_jump_q) {
        max_jump_q = ml_expand_q_cap;
    }
    if(max_jump_q >= 4 && max_jump_q <= 8) {g_stat_qcap[max_jump_q - 4]++;}
    if(max_jump_q > max_jump_q_cls) {g_stat_op0_boost++;}
    double max_dt_enc = 1.0e300;
    for(size_t j = 0; j < g_peaks.size(); j++) {
        const LearnedPeak &a = g_peaks[j];
        if(!a.valid) {continue;}
        for(size_t k = j + 1; k < g_peaks.size(); k++) {
            const LearnedPeak &b = g_peaks[k];
            if(!b.valid) {continue;}
            const double dist = do_min_image(a.ctr, b.ctr).norm();
            const double vrel = (a.v_ctr - b.v_ctr).norm();
            /* Co-moving concentric species share a center and can use separate force models. */
            const bool concentric_species = do_concentric_species(a, b, dist) &&
                vrel < 0.5 * std::max(a.v_scale, b.v_scale);
            const double v_eff = std::max(vrel, std::max(a.v_scale, b.v_scale));
            if(!concentric_species && v_eff > 1.0e-12) {
                /* Pairwise flyby cap using v_eff = max(vrel, v_scale) so apocenter
                 * turnaround (vrel -> 0) never disables encounter gating on interpenetrating peaks. */
                max_dt_enc = std::min(max_dt_enc, 0.10 * (dist / v_eff));
            }
        }
    }
    /* Exact zero-noise Newton's-3rd-law macro-window COM jerk gating (rank-symmetric,
     * Galilean-invariant, 1-to-1 closest-distance matched). Evaluates freshness strictly against
     * each proposed bin's own cand_dt and commits the selected bin with the exact evidence that
     * passed for it. */
    for(int k = 0; k < DO_MAX_PEAKS; k++) {g_pk_a_ext_exact[k] = 0.0;}
    double dt_wide_live = dt_widest_elig;
    {
        const integertime max_cand_dti = GET_INTEGERTIME_FROM_TIMEBIN(std::min(best_b, min_coll + max_jump_q));
        const double dt_cand_max = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + max_cand_dti);
        dt_wide_live = std::max(dt_wide_live, dt_cand_max);
        /* Prune entries that are rewound or older than 8x the widest eligible candidate window. */
        g_prev_macro_jerk.erase(
            std::remove_if(g_prev_macro_jerk.begin(), g_prev_macro_jerk.end(),
                           [&](const MacroComJerk &mj) {
                               if(All.Ti_Current < mj.ti_close) {return true;}
                               const double age = get_drift_factor_undilated(mj.ti_close, All.Ti_Current);
                               return (dt_wide_live > 0.0 && age > 8.0 * dt_wide_live);
                           }),
            g_prev_macro_jerk.end());
    }

    int eff_max_jump_q = max_jump_q;
    best_b = std::min(best_b, min_coll + max_jump_q);
    const int min_live_b = ml_expand_accepted ? best_b : (min_coll + DO_MIN_JUMP_BINS);
    integertime final_ti_step = 0;
    for(; best_b >= min_live_b; best_b--) {
        if(!can_open_bin[best_b]) {continue;}
        const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
        if(All.Ti_Current + cand_step > TIMEBASE) {continue;}
        const double cand_dt = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + cand_step);
        const double cand_dk = get_gravkick_factor(All.Ti_Current, All.Ti_Current + cand_step, -1, 0);
        double max_dtdk_b = 1.0e300;
        int eff_q_b = max_jump_q;
        eval_bin_com_jerk(g_peaks, best_b, max_jump_q, can_open_bin, ml_expand_accepted, cand_dt, dt_wide_live,
                          g_pk_a_ext_exact, max_dtdk_b, eff_q_b);
        if(best_b <= min_coll + eff_q_b && cand_dt <= max_dt_enc && (cand_dt * cand_dk) <= max_dtdk_b) {
            eff_max_jump_q = eff_q_b;
            final_ti_step = cand_step;
            break;
        }
    }
    if(final_ti_step == 0) {
#ifdef ML_NEURAL_POTENTIAL
        if(!deferred_cold_spec_bins.empty()) {
            g_peaks.clear();
            final_n_peaks = 0;
            best_b = 0;
            run_attempt_bins(deferred_cold_spec_bins);
        }
#endif
        g_time_fit += timediff(t0, my_second());
        return;
    }

    clear_idx_to_slot_sparse();
    g_members.clear();
    g_members.reserve(deep_idx.size() + 256);
    if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}

    g_b_cut = best_b;
    g_max_jump_q = eff_max_jump_q;
    g_window_ml_expanded = ml_expand_accepted;
    g_ti_open = All.Ti_Current;
    g_ti_close = All.Ti_Current + final_ti_step;
    g_opening_this_step = true;
    g_window_open = true;
    g_stat_windows++;
    g_stat_peaks_fit += (long long)g_peaks.size();
    g_time_fit += timediff(t0, my_second());
}

int ml_deep_orbit_maybe_promote_bin(int i, int native_bin)
{
    if(!g_opening_this_step) {return 0;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return 0;}
    const int best_pk = do_select_peak_for_particle(
        i, native_bin, g_b_cut, g_max_jump_q, g_window_ml_expanded, g_peaks,
#ifdef ML_NEURAL_POTENTIAL
        g_active_neural, g_use_neural_pk, DO_MAX_PEAKS,
#endif
        g_pk_a_ext_exact, DO_MAX_PEAKS);
    if(best_pk < 0) {return 0;}
    const Vec3<double> x0 = P[i].Pos;
    const Vec3<double> a0 = P[i].GravAccel;

    if(g_idx_to_slot[i] < 0) {
        MemberEntry me;
        me.pidx = i;
        me.key = make_pkey(i);
        me.native_bin = native_bin;
        me.peak_id = best_pk;
        const int db = g_b_cut - native_bin;
        me.n_sub = std::min(512, std::max(16, 2 * (1 << db)));
        me.x0 = x0;
        me.v0 = P[i].Vel;
        me.a0_exact = a0;
        me.x_end = x0;
        me.v_end = P[i].Vel;
        g_idx_to_slot[i] = (int)g_members.size();
        g_members.push_back(me);
    }
    return g_b_cut;
}

bool ml_deep_orbit_is_opening_member(int i)
{
    if(!g_opening_this_step) {return false;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return false;}
    return (g_idx_to_slot[i] >= 0);
}

bool ml_deep_orbit_has_kick_suppression(int mode)
{
    if(mode == 0) {return g_opening_this_step;}
    if(mode == 1) {return g_closing_this_step;}
    return false;
}

bool ml_deep_orbit_is_closing_member(int i)
{
    if(!g_closing_this_step) {return false;}
    if(!closing_layout_changed()) {
        if(i < 0 || i >= (int)g_closing_mask.size()) {return false;}
        return (g_closing_mask[i] != 0);
    }
    return find_closing_key(i) != nullptr;
}

bool ml_deep_orbit_is_window_open(void)
{
    return g_window_open;
}

bool ml_deep_orbit_is_inflight_member(int i)
{
    if(!g_window_open) {return false;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return false;}
    return (g_idx_to_slot[i] >= 0);
}

/* Project relative motion onto the exact opening cohort COM trajectory. The
 * same projection closes a window truncated at an intermediate sync tick. */
static void project_window_com(const DeepOrbitSchedule &sched_loc, double dk, double dd,
                               int n_sched_classes = DO_N_SUB_CLASSES)
{
    const int n_pk_com = g_opening_com_count;
    if(n_pk_com == 0) {return;}
    const int nc_sched = std::max(1, std::min(n_sched_classes, DO_N_SUB_CLASSES));
    const int n_mem = (int)g_members.size();
    double loc_e[DO_MAX_PEAKS * 7]  = {0.0};
    double glob_e[DO_MAX_PEAKS * 7] = {0.0};
    for(int m = 0; m < n_mem; m++) {
        const MemberEntry &me = g_members[m];
        const int pk = me.peak_id;
        if(pk < 0 || pk >= n_pk_com || g_opening_com[pk].count == 0.0) {continue;}
        const double mass = P[me.pidx].Mass;
        if(!(mass > 0.0)) {continue;}
        const Vec3<double> rel_xe = do_min_image(me.x_end, g_peaks[pk].ctr);
        double *b = loc_e + pk * 7;
        b[0] += mass;
        b[1] += mass * rel_xe[0];  b[2] += mass * rel_xe[1];  b[3] += mass * rel_xe[2];
        b[4] += mass * me.v_end[0]; b[5] += mass * me.v_end[1]; b[6] += mass * me.v_end[2];
    }
    MPI_Allreduce(loc_e, glob_e, n_pk_com * 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    Vec3<double> dx_corr[DO_MAX_PEAKS];
    Vec3<double> dv_corr[DO_MAX_PEAKS];
    for(int pk = 0; pk < n_pk_com; pk++) {
        dx_corr[pk] = Vec3<double>{0.0, 0.0, 0.0};
        dv_corr[pk] = Vec3<double>{0.0, 0.0, 0.0};
        const double *g = glob_e + pk * 7;
        if(g_opening_com[pk].count == 0.0 || !(g[0] > 0.0)) {continue;}
        const double invm = 1.0 / g[0];
        auto &open = g_opening_com[pk];
        const auto &a_ext = open.accel;
        double x_ti[DO_N_SUB_CLASSES][3] = {{0.0}}, v_ti[DO_N_SUB_CLASSES][3] = {{0.0}};
        for(int ti = 0; ti < nc_sched; ti++) {
            if(open.substep_mass_fraction[ti] <= 0.0) {continue;}
            for(int d = 0; d < 3; d++) {
                x_ti[ti][d] = open.dx[d];
                v_ti[ti][d] = open.vel[d];
            }
            const int off = do_sched_off[ti];
            for(int s = 0; s < do_substeps[ti]; s++) {
                const double dk0 = sched_loc[off + s][0];
                const double dd_s = sched_loc[off + s][1];
                const double dk1 = sched_loc[off + s][2];
                for(int d = 0; d < 3; d++) {
                    v_ti[ti][d] += a_ext[d] * dk0;
                    x_ti[ti][d] += v_ti[ti][d] * dd_s;
                    v_ti[ti][d] += a_ext[d] * dk1;
                }
            }
        }
        for(int cls = 0; cls < DO_N_SUB_CLASSES; cls++) {
            const Vec3<double> dx_center = (All.ComovingIntegrationOn && cls < nc_sched && open.substep_mass_fraction[cls] > 0.0)
                ? Vec3<double>{x_ti[cls][0], x_ti[cls][1], x_ti[cls][2]} - open.dx
                : (open.vel + a_ext * (0.5 * dk)) * dd;
            open.closing_center[cls] = g_peaks[pk].ctr + dx_center;
        }
        for(int d = 0; d < 3; d++) {
            double xt = 0.0, vt = 0.0;
            for(int ti = 0; ti < nc_sched; ti++) {
                if(open.substep_mass_fraction[ti] <= 0.0) {continue;}
                xt += open.substep_mass_fraction[ti] * x_ti[ti][d];
                vt += open.substep_mass_fraction[ti] * v_ti[ti][d];
            }
            dx_corr[pk][d] = xt - g[1 + d] * invm;
            dv_corr[pk][d] = vt - g[4 + d] * invm;
        }
    }
    for(int m = 0; m < n_mem; m++) {
        MemberEntry &me = g_members[m];
        const int pk = me.peak_id;
        if(pk >= 0 && pk < n_pk_com && g_opening_com[pk].count > 0.0) {
            me.x_end += dx_corr[pk];
            me.v_end += dv_corr[pk];
        }
    }
}

void ml_deep_orbit_open_windows(void)
{
    if(!g_opening_this_step) {return;}
    const double t0 = my_second();
    const int n_mem = (int)g_members.size();
    const double dt_drift = get_drift_factor_undilated(g_ti_open, g_ti_close);
    if(!(dt_drift > 0.0)) {
        clear_idx_to_slot_sparse();
        g_opening_this_step = false;
        g_window_open = false;
        g_members.clear();
        return;
    }

    g_stat_promoted_parts += (long long)n_mem;
    long long loc_strag = 0;
    g_carried_dp_idx.resize(n_mem);

    const int n_peaks = (int)g_peaks.size();
    const integertime dti_tot = g_ti_close - g_ti_open;
    const double dd_tot = dt_drift;
    const double dk_tot = get_gravkick_factor(g_ti_open, g_ti_close, -1, 0);
    int loc_max_cls = 0, glob_max_cls = 0;
    for(int m = 0; m < n_mem; m++) {
        const int c = do_nsub_class(g_members[m].n_sub);
        if(c > loc_max_cls) {loc_max_cls = c;}
    }
    MPI_Allreduce(&loc_max_cls, &glob_max_cls, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    const int n_sched_classes = std::max(1, std::min(glob_max_cls + 1, DO_N_SUB_CLASSES));
    DeepOrbitSchedule sched_loc;
    build_substep_schedule(dti_tot, dk_tot, dd_tot, sched_loc, n_sched_classes);
    g_closing_drift = dt_drift;

    /* Refresh member state from P[] and compute exact all-member Newton's-3rd-law COM frame
     * (X0_k, V0_k, A0_k) across all ranks unconditionally (rank-symmetric collective). */
    for(int m = 0; m < n_mem; m++) {
        MemberEntry &me = g_members[m];
        const int i = me.pidx;
        me.x0 = P[i].Pos;
        me.v0 = P[i].Vel;
        me.a0_exact = P[i].GravAccel;
        me.opening_residual = Vec3<double>{};
        if(me.peak_id < 0 || me.peak_id >= n_peaks) {loc_strag++;}
    }

    const int n_pk_com = std::min(n_peaks, DO_MAX_PEAKS);
    g_opening_com_count = 0;
    g_opening_dk_half = 0.0;
    g_closing_dk_half = 0.0;
    if(n_pk_com > 0) {
        constexpr int CSTRIDE = 11 + DO_N_SUB_CLASSES;
        double loc_c[DO_MAX_PEAKS * CSTRIDE]  = {0.0};
        double glob_c[DO_MAX_PEAKS * CSTRIDE] = {0.0};
        for(int m = 0; m < n_mem; m++) {
            const MemberEntry &me = g_members[m];
            const int pk = me.peak_id;
            if(pk < 0 || pk >= n_pk_com) {continue;}
            const double mass = P[me.pidx].Mass;
            if(!(mass > 0.0)) {continue;}
            const Vec3<double> rel_x = do_min_image(me.x0, g_peaks[pk].ctr);
            double *b = loc_c + pk * CSTRIDE;
            b[0] += 1.0;
            b[1] += mass;
            b[2] += mass * rel_x[0];     b[3] += mass * rel_x[1];     b[4] += mass * rel_x[2];
            b[5] += mass * me.v0[0];     b[6] += mass * me.v0[1];     b[7] += mass * me.v0[2];
            b[8] += mass * me.a0_exact[0]; b[9] += mass * me.a0_exact[1]; b[10] += mass * me.a0_exact[2];
            b[11 + do_nsub_class(me.n_sub)] += mass;
        }
        MPI_Allreduce(loc_c, glob_c, n_pk_com * CSTRIDE, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for(int pk = 0; pk < n_pk_com; pk++) {
            g_opening_com[pk] = OpeningPeakCOM{};
            const double *g = glob_c + pk * CSTRIDE;
            if(g[0] >= 1.0 && g[1] > 0.0) {
                const double invm = 1.0 / g[1];
                auto &open = g_opening_com[pk];
                open.dx = Vec3<double>{g[2], g[3], g[4]} * invm;
                open.vel = Vec3<double>{g[5], g[6], g[7]} * invm;
                open.accel = Vec3<double>{g[8], g[9], g[10]} * invm;
                open.ctr = g_peaks[pk].ctr;
                open.mass = g[1];
                open.count = g[0];
                open.soft_med = g_peaks[pk].soft_med;
                open.ti_open = g_ti_open;
                for(int cls = 0; cls < DO_N_SUB_CLASSES; cls++) {
                    open.substep_mass_fraction[cls] = g[11 + cls] * invm;
                }
                g_peaks[pk].v_ctr = open.vel;
                g_peaks[pk].a0 = open.accel;
                g_opening_com_count = pk + 1;
            }
        }
        if(g_opening_com_count > 0) {
            const integertime ti_mid = g_ti_open + dti_tot / 2;
            g_opening_dk_half = get_gravkick_factor(g_ti_open, ti_mid, -1, 0);
            g_closing_dk_half = get_gravkick_factor(ti_mid, g_ti_close, -1, 0);
        }
    }

    /* Rank-symmetric safety clamp executed once on EVERY rank before local integration/staging
     * (Codex P2-1): disables co-rotation if |omega_p| * dt_drift > 1.0 rad/window. */
    bool any_rot_win = false;
    for(int k = 0; k < n_peaks; k++) {
        const double om = sqrt(g_peaks[k].omega_p[0]*g_peaks[k].omega_p[0]
                             + g_peaks[k].omega_p[1]*g_peaks[k].omega_p[1]
                             + g_peaks[k].omega_p[2]*g_peaks[k].omega_p[2]);
        if(All.ComovingIntegrationOn != 0 || (om * dt_drift > 1.0)) {
            g_peaks[k].omega_p[0] = g_peaks[k].omega_p[1] = g_peaks[k].omega_p[2] = 0.0;
        } else if(g_peaks[k].has_rotation()) {
            any_rot_win = true;
        }
    }
    if(any_rot_win) {g_stat_rot_windows++;}

    /* Symmetric 2nd-order Wisdom-Holman per-star residual half-kicks for externally-accelerated
     * short coherent encounter windows (|a_ext| >= 0.015 * a_scale, a_scale * dk_tot <= 0.65 * v_scale).
     * Centered over the full promoted cohort (exact net momentum cancellation, zero extra tree walks).
     * Pre-gate by rank-identical short_coherent_win BEFORE evaluating per-member endpoint forces so
     * isolated/long windows skip millions of unused host evaluations and the Allreduce cleanly. */
    if(g_opening_com_count > 0 && std::isfinite(dk_tot)) {
        bool want_res[DO_MAX_PEAKS] = {false};
        bool any_want_res = false;
        for(int pk = 0; pk < g_opening_com_count; pk++) {
            const double mass = g_opening_com[pk].mass;
            if(!(mass > 0.0) || !std::isfinite(mass)) {continue;}
            const bool short_coherent_win = (g_opening_com[pk].substep_mass_fraction[0] >= 0.85)
                                         && (g_peaks[pk].a_scale > 0.0) && (g_peaks[pk].v_scale > 0.0)
                                         && (g_opening_com[pk].accel.norm() >= 0.015 * g_peaks[pk].a_scale)
                                         && (g_peaks[pk].a_scale * dk_tot <= 0.65 * g_peaks[pk].v_scale);
            want_res[pk] = short_coherent_win;
            if(short_coherent_win) {any_want_res = true;}
        }
        if(any_want_res) {
            double local_r[DO_MAX_PEAKS][3]{}, global_r[DO_MAX_PEAKS][3]{};
            for(auto &me : g_members) {
                const int pk = me.peak_id;
                if(pk < 0 || pk >= g_opening_com_count || !want_res[pk] || g_opening_com[pk].count == 0.0) {continue;}
                me.opening_residual = endpoint_force_residual(pk, me.x0, g_peaks[pk].ctr, me.a0_exact);
                for(int d = 0; d < 3; d++) {local_r[pk][d] += P[me.pidx].Mass * me.opening_residual[d];}
            }
            MPI_Allreduce(local_r, global_r, g_opening_com_count * 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            Vec3<double> mean_r[DO_MAX_PEAKS]{};
            for(int pk = 0; pk < g_opening_com_count; pk++) {
                if(!want_res[pk]) {continue;}
                const double mass = g_opening_com[pk].mass;
                mean_r[pk] = Vec3<double>{global_r[pk][0] / mass, global_r[pk][1] / mass, global_r[pk][2] / mass};
                g_opening_com[pk].opening_residual_valid = finite_vector(mean_r[pk]);
            }
            for(auto &me : g_members) {
                const int pk = me.peak_id;
                me.opening_residual = (pk >= 0 && pk < g_opening_com_count && g_opening_com[pk].opening_residual_valid)
                    ? (me.opening_residual - mean_r[pk]) : Vec3<double>{};
            }
        }
    }

#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const int wx =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
        0;
#else
        1;
#endif
    const int wy =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
        0;
#else
        1;
#endif
    const int wz =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
        0;
#else
        1;
#endif
    const double bx = boxSize_X, by = boxSize_Y, bz = boxSize_Z;
#else
    const int wx = 0, wy = 0, wz = 0;
    const double bx = 0.0, by = 0.0, bz = 0.0;
#endif

#ifdef ML_NEURAL_POTENTIAL
    /* Foreground device-owned MlModelLease + preallocated preflight-charged pools + atomic all-rank
     * admission for second live operator (orbit_flow_residual, 7->12->12->6): feature assembly,
     * inference, 1-eval symplectic DKD baseline, OOD/finiteness checks, and COM-centered internal KE
     * moment reduction all execute on device; candidates copy back only after collective admission. */
    for(int k = 0; k < DO_MAX_PEAKS; k++) {g_peak_used_op1_flow[k] = 0;}
    {
        const int op1 = ml_engine_builtin_op_orbit_flow();
        MlOperatorSpec sp1_fg{};
        const int op1_max_slots = (op1 >= 0 && ml_engine_get_operator_spec(op1, sp1_fg)) ? sp1_fg.n_slots : 0;
        const int n_op1_pk = std::min((int)g_peaks.size(), std::min(DO_MAX_PEAKS, op1_max_slots));
        if(op1 >= 0 && n_op1_pk > 0) {
            const double dt_drift_op1 = get_drift_factor_undilated(g_ti_open, g_ti_close);
            const double kd_ratio_op1 = (dt_drift_op1 > 1.0e-30) ? (dk_tot / dt_drift_op1) : 0.0;
            DOExecSpace op1_exec;
            bool peaks_uploaded = false;
            for(int k = 0; k < n_op1_pk; k++) {
                const LearnedPeak &pk = g_peaks[k];
                const bool pk_eligible = (k < g_opening_com_count && g_opening_com[k].count > 0.0 &&
                                          !pk.has_rotation() && pk.is_bar == 0 &&
                                          pk.r_max > 1.0e-30 && pk.v_scale > 1.0e-30 &&
                                          dt_drift_op1 > 1.0e-30);
                if(!pk_eligible || g_peak_op1_streak[k] >= 7) {
                    g_peak_op1_streak[k] = 0;
                    continue;
                }
                MlModelLease lease1{};
                int has_loc = ml_engine_acquire_lease(op1, k, 2ULL, lease1, true) ? 1 : 0;
                int has_all = 0;
                MPI_Allreduce(&has_loc, &has_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                if(!has_all) {
                    if(has_loc) {(void)ml_engine_release_lease_raw(lease1, nullptr);}
                    g_peak_op1_streak[k] = 0;
                    continue;
                }
                const double inv_r = 1.0 / pk.r_max;
                const double inv_v = 1.0 / pk.v_scale;
                const double t_orb = pk.r_max / pk.v_scale;
                const double dt_n  = (t_orb > 1.0e-30) ? (dt_drift_op1 / t_orb) : 0.0;
                const Vec3<double> m_ctr{lease1.meta.ctr[0], lease1.meta.ctr[1], lease1.meta.ctr[2]};
                const int n_base_op1      = do_op1_base_steps(dt_n);
                const double cur_mode     = do_op1_mode_code(g_opening_com[k].opening_residual_valid, n_base_op1);
                const double cur_op0_slot = do_op1_baseline_slot_code(g_use_neural_kind[k], pk.neural_slot);
                const double cur_op0_gen  = (g_use_neural_pk[k] != 0) ? (double)g_active_neural[k].generation : 0.0;
                /* Bind omega[0]=2/3 (DKD1) or 4/5 (DKD2), omega[1]=op0 baseline code (-1=spline, 0..15=full, 1000..1015=compact), omega[2]=op0 gen. */
                int ok_loc = ((g_do_op1_pools_alloc) &&
                              (lease1.meta.omega[0] == cur_mode) &&
                              (lease1.meta.omega[1] == cur_op0_slot) &&
                              (lease1.meta.omega[2] == cur_op0_gen) &&
                              (dt_n >= DO_OP1_MIN_DT_N && dt_n <= DO_OP1_MAX_DT_N) &&
                              do_min_image(m_ctr, pk.ctr).norm() < 0.15 * pk.r_max &&
                              lease1.meta.a0[0] > 0.0 && fabs(lease1.meta.a0[0] - pk.r_max) < 0.15 * pk.r_max &&
                              lease1.meta.a0[1] > 0.0 && fabs(lease1.meta.a0[1] - pk.v_scale) < 0.15 * pk.v_scale &&
                              lease1.meta.a0[2] > 0.0 && fabs(kd_ratio_op1 - lease1.meta.a0[2]) <= 0.05 * fabs(lease1.meta.a0[2]) &&
                              lease1.meta.phi_scale > 0.0 && do_soft_compat(pk.soft_med, lease1.meta.phi_scale) &&
                              dt_n >= lease1.meta.in_min[6] && dt_n <= lease1.meta.in_max[6]) ? 1 : 0;
                int n_k = 0;
                if(ok_loc) {
                    if((int)g_do_op1_mems.size() < DO_OP1_MAX_LOCAL_BATCH) {
                        ok_loc = 0;
                    } else {
                        for(int m = 0; m < n_mem; m++) {
                            if(g_members[m].peak_id == k &&
                               do_op1_member_smooth(pk, g_members[m].x0, g_members[m].v0, dt_drift_op1)) {
                                if(n_k >= DO_OP1_MAX_LOCAL_BATCH) {ok_loc = 0; break;}
                                g_do_op1_mems[n_k++] = m;
                            }
                        }
                    }
                }
                int n_k_glob = 0;
                MPI_Allreduce(&n_k, &n_k_glob, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                if(n_k_glob < 256) {ok_loc = 0;}
                bool submitted_dev = false;
                /* 3-state admission outcome: -1 = fatal GPU/copy failure, 0 = model refusal, +1 = pass. */
                int status_loc = ok_loc ? 1 : 0;
                /* [0]=m_tot, [1..3]=P_base, [4]=2*KE_base_raw, [5..7]=P_pred, [8]=2*KE_pred_raw (shifted by v_com_end). */
                double loc_mom[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                if(status_loc == 1 && n_k > 0) {
                    try {
                        if(!peaks_uploaded) {
                            for(int j = 0; j < n_op1_pk; j++) {
                                g_do_peaks.h(j)  = g_peaks[j];
                                g_do_nn.h(j)     = g_active_neural[j];
                                g_do_use_nn.h(j) = g_use_neural_pk[j];
                            }
                            g_do_peaks.copy_to_device(op1_exec, n_op1_pk);
                            g_do_nn.copy_to_device(op1_exec, n_op1_pk);
                            g_do_use_nn.copy_to_device(op1_exec, n_op1_pk);
                            peaks_uploaded = true;
                        }
                        for(int u = 0; u < n_k; u++) {
                            const MemberEntry &me = g_members[g_do_op1_mems[u]];
                            const Vec3<double> vel0 = me.v0 + me.opening_residual * g_opening_dk_half;
                            double *dst = &g_do_op1_mem.h(u * 7);
                            dst[0] = me.x0[0]; dst[1] = me.x0[1]; dst[2] = me.x0[2];
                            dst[3] = vel0[0];  dst[4] = vel0[1];  dst[5] = vel0[2];
                            dst[6] = P[me.pidx].Mass;
                        }
                        g_do_op1_mem.copy_to_device(op1_exec, n_k * 7);
                        submitted_dev = true;

                        auto d_mem    = g_do_op1_mem.d;
                        auto d_in     = g_do_op1_in.d;
                        auto d_out    = g_do_op1_out.d;
                        auto d_ood    = g_do_op1_ood.d;
                        auto d_cand   = g_do_op1_cand.d;
                        auto d_stat   = g_do_op1_stat.d;
                        auto d_peaks  = g_do_peaks.d;
                        auto d_nn     = g_do_nn.d;
                        auto d_use_nn = g_do_use_nn.d;
                        const double pk_cx = pk.ctr[0], pk_cy = pk.ctr[1], pk_cz = pk.ctr[2];
                        const double pk_vx = pk.v_ctr[0], pk_vy = pk.v_ctr[1], pk_vz = pk.v_ctr[2];

                        GIZMO_GPU_ENSURE_ALL_FRESH();
                        Kokkos::parallel_for("ml_do_op1_build_features",
                            DORangePolicy(op1_exec, 0, n_k),
                            KOKKOS_LAMBDA(const int u) {
                                const double *src = &d_mem(u * 7);
                                double dx0 = src[0] - pk_cx;
                                double dy0 = src[1] - pk_cy;
                                double dz0 = src[2] - pk_cz;
                                gravity_box_nearest_image(dx0, dy0, dz0, -1);
                                double *dst = &d_in(u * 7);
                                dst[0] = dx0 * inv_r;
                                dst[1] = dy0 * inv_r;
                                dst[2] = dz0 * inv_r;
                                dst[3] = (src[3] - pk_vx) * inv_v;
                                dst[4] = (src[4] - pk_vy) * inv_v;
                                dst[5] = (src[5] - pk_vz) * inv_v;
                                dst[6] = dt_n;
                            });

                        if(!ml_engine_eval_batch_device_raw(lease1, g_do_op1_in.d.data(),
                                                            g_do_op1_out.d.data(), g_do_op1_ood.d.data(),
                                                            n_k, &op1_exec)) {
                            op1_exec.fence();
                            status_loc = 0;
                        } else {
                            const double dx_sc = pk.r_max * dt_n * dt_n;
                            const double dv_sc = pk.v_scale * dt_n;
                            const double inv_dt_op1 = 1.0 / dt_drift_op1;
                            const double vc_end_x = pk.v_ctr[0] + pk.a0[0] * dk_tot;
                            const double vc_end_y = pk.v_ctr[1] + pk.a0[1] * dk_tot;
                            const double vc_end_z = pk.v_ctr[2] + pk.a0[2] * dk_tot;
#if defined(KOKKOS_ENABLE_HIP)
                            constexpr int op1_team_threads = 64;
#elif defined(KOKKOS_ENABLE_CUDA)
                            constexpr int op1_team_threads = 32;
#else
                            constexpr int op1_team_threads = 1;
#endif
                            const int n_teams = std::max(1, std::min(DO_OP1_MAX_TEAMS, (n_k + op1_team_threads - 1) / op1_team_threads));
                            const size_t team_smem_bytes = (size_t)op1_team_threads * 10u * sizeof(double);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
                            using Op1TeamPolicy = Kokkos::TeamPolicy<DOExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
                            using Op1TeamPolicy = Kokkos::TeamPolicy<DOExecSpace>;
#endif
                            using Op1TeamMember = typename Op1TeamPolicy::member_type;
                            Op1TeamPolicy tp(op1_exec, n_teams, op1_team_threads);
                            tp.set_scratch_size(0, Kokkos::PerTeam(team_smem_bytes));
                            Kokkos::parallel_for("ml_do_op1_dkd_and_moments", tp, KOKKOS_LAMBDA(const Op1TeamMember &tm) {
                                const int tid = tm.league_rank();
                                const int lt  = tm.team_rank();
                                double *sh = static_cast<double *>(tm.team_shmem().get_shmem(team_smem_bytes));
                                double *lm = sh + lt * 10;
                                for(int c = 0; c < 10; c++) {lm[c] = 0.0;}
                                const LearnedPeak &dpk = d_peaks(k);
                                const volatile int use_nn_v = d_use_nn(k);
                                const MLNeuralPotential *nn_ptr = (use_nn_v != 0) ? &d_nn(k) : nullptr;
                                for(int u = tid * op1_team_threads + lt; u < n_k; u += n_teams * op1_team_threads) {
                                    if(d_ood(u) == 0u) {lm[9] += 1.0; continue;}
                                    const double *out = &d_out(u * 6);
                                    bool out_ok = true;
                                    for(int c = 0; c < 6; c++) {
                                        if(!Kokkos::isfinite(out[c]) || fabs(out[c]) > 2.5) {out_ok = false; break;}
                                    }
                                    if(!out_ok) {lm[9] += 1.0; continue;}
                                    const double *src = &d_mem(u * 7);
                                    double xbx = 0.0, xby = 0.0, xbz = 0.0, vbx = 0.0, vby = 0.0, vbz = 0.0;
                                    do_eval_op1_dkd_base_dev(dpk, nn_ptr,
                                                             src[0], src[1], src[2], src[3], src[4], src[5],
                                                             dt_drift_op1, dk_tot, n_base_op1, wx, wy, wz, bx, by, bz,
                                                             xbx, xby, xbz, vbx, vby, vbz);
                                    const double *out2 = &d_out(u * 6);
                                    const double xex = xbx + out2[0] * dx_sc;
                                    const double xey = xby + out2[1] * dx_sc;
                                    const double xez = xbz + out2[2] * dx_sc;
                                    const double vex = vbx + out2[3] * dv_sc;
                                    const double vey = vby + out2[4] * dv_sc;
                                    const double vez = vbz + out2[5] * dv_sc;
                                    const double *src2 = &d_mem(u * 7);
                                    double dcx = xex - src2[0], dcy = xey - src2[1], dcz = xez - src2[2];
                                    gravity_box_nearest_image(dcx, dcy, dcz, -1);
                                    const double vcx = dcx * inv_dt_op1, vcy = dcy * inv_dt_op1, vcz = dcz * inv_dt_op1;
                                    if(!Kokkos::isfinite(xex) || !Kokkos::isfinite(xey) || !Kokkos::isfinite(xez) ||
                                       !Kokkos::isfinite(vex) || !Kokkos::isfinite(vey) || !Kokkos::isfinite(vez) ||
                                       !Kokkos::isfinite(vcx) || !Kokkos::isfinite(vcy) || !Kokkos::isfinite(vcz)) {
                                        lm[9] += 1.0;
                                        continue;
                                    }
                                    double *cdst = &d_cand(u * 6);
                                    cdst[0] = xex; cdst[1] = xey; cdst[2] = xez;
                                    cdst[3] = vex; cdst[4] = vey; cdst[5] = vez;
                                    const double mp = src2[6];
                                    const double vbrx = vbx - vc_end_x, vbry = vby - vc_end_y, vbrz = vbz - vc_end_z;
                                    const double verx = vex - vc_end_x, very = vey - vc_end_y, verz = vez - vc_end_z;
                                    lm[0] += mp;
                                    lm[1] += mp * vbrx; lm[2] += mp * vbry; lm[3] += mp * vbrz;
                                    lm[4] += mp * (vbrx*vbrx + vbry*vbry + vbrz*vbrz);
                                    lm[5] += mp * verx; lm[6] += mp * very; lm[7] += mp * verz;
                                    lm[8] += mp * (verx*verx + very*very + verz*verz);
                                }
                                tm.team_barrier();
                                Kokkos::single(Kokkos::PerTeam(tm), [&]() {
                                    for(int c = 0; c < 10; c++) {
                                        double s = 0.0;
                                        for(int j = 0; j < op1_team_threads; j++) {s += sh[j * 10 + c];}
                                        d_stat(tid * 10 + c) = s;
                                    }
                                });
                            });
                            g_do_op1_stat.copy_to_host(op1_exec, n_teams * 10);
                            op1_exec.fence();
                            if(gizmo_gpu_check_last_error("ml_do_op1_dkd_and_moments", n_k) != 0) {
                                status_loc = -1;
                            }
                            double bad_cnt = 0.0;
                            for(int t = 0; t < n_teams; t++) {
                                for(int c = 0; c < 9; c++) {loc_mom[c] += g_do_op1_stat.h(t * 10 + c);}
                                bad_cnt += g_do_op1_stat.h(t * 10 + 9);
                            }
                            if(status_loc >= 0 && (bad_cnt > 0.0 || !std::isfinite(bad_cnt))) {status_loc = 0;}
                        }
                    } catch(const std::exception &e) {
                        status_loc = -1;
                        try { Kokkos::fence("ml_do_op1_recover"); }
                        catch(const std::exception &re) {
                            char fmsg[256];
                            snprintf(fmsg, sizeof(fmsg), "ml_deep_orbit op1_flow recovery fence failed: %s", re.what());
                            gizmo_fatal_hard_exit_reviewed(7889, fmsg, __FILE__, __LINE__, __FUNCTION__);
                        }
                        char msg[256];
                        snprintf(msg, sizeof(msg), "ml_deep_orbit op1_flow GPU evaluation failed: %s", e.what());
                        gizmo_request_controlled_stop(7889, msg, __FILE__, __LINE__, __FUNCTION__);
                    } catch(...) {
                        status_loc = -1;
                        try { Kokkos::fence("ml_do_op1_recover"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(7889, "ml_deep_orbit op1_flow recovery fence failed",
                                                           __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(7889, "ml_deep_orbit op1_flow GPU evaluation failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                int status_all = 0;
                MPI_Allreduce(&status_loc, &status_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                if(status_all < 0) {
                    (void)ml_engine_release_lease_raw(lease1, (submitted_dev && status_loc >= 0) ? &op1_exec : nullptr);
                    g_window_open = false;
                    clear_idx_to_slot_sparse();
                    g_members.clear();
                    gizmo_exit_bad_stop_if_requested("ml_deep_orbit_open_windows:op1_gpu_fail");
                    return;
                }
                int ok_all = (status_all == 1) ? 1 : 0;
                if(ok_all == 1) {
                    double glob_mom[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    MPI_Allreduce(loc_mom, glob_mom, 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    bool fin_ok = (glob_mom[0] > 0.0);
                    for(int i = 0; i < 9 && fin_ok; i++) {
                        if(!std::isfinite(glob_mom[i])) {fin_ok = false;}
                    }
                    /* Compare COM-centered internal KE (invariant to post-admission COM shift) within 0.05%. */
                    if(!fin_ok) {
                        ok_all = 0;
                    } else {
                        const double inv_m = 1.0 / glob_mom[0];
                        const double p2_base = glob_mom[1]*glob_mom[1] + glob_mom[2]*glob_mom[2] + glob_mom[3]*glob_mom[3];
                        const double p2_pred = glob_mom[5]*glob_mom[5] + glob_mom[6]*glob_mom[6] + glob_mom[7]*glob_mom[7];
                        const double ke_int_base = glob_mom[4] - inv_m * p2_base;
                        const double ke_int_pred = glob_mom[8] - inv_m * p2_pred;
                        if(!std::isfinite(ke_int_base) || !std::isfinite(ke_int_pred) ||
                           !(ke_int_base > 0.0) || !(ke_int_pred > 0.0) ||
                           fabs(ke_int_pred - ke_int_base) > 5.0e-4 * ke_int_base) {
                            ok_all = 0;
                        }
                    }
                }
                int cb_fail_loc = 0;
                if(ok_all == 1 && n_k > 0) {
                    try {
                        g_do_op1_cand.copy_to_host(op1_exec, n_k * 6);
                        op1_exec.fence();
                    } catch(...) {
                        cb_fail_loc = 1;
                        try { Kokkos::fence("ml_do_op1_cb_recover"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(7889, "ml_deep_orbit op1_flow copyback recovery fence failed",
                                                           __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(7889, "ml_deep_orbit op1_flow candidate copyback failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                int cb_fail_all = 0;
                if(ok_all == 1) {
                    MPI_Allreduce(&cb_fail_loc, &cb_fail_all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                }
                (void)ml_engine_release_lease_raw(lease1, (submitted_dev && !cb_fail_loc) ? &op1_exec : nullptr);
                if(cb_fail_all != 0) {
                    g_window_open = false;
                    clear_idx_to_slot_sparse();
                    g_members.clear();
                    gizmo_exit_bad_stop_if_requested("ml_deep_orbit_open_windows:op1_cb_fail");
                    return;
                }
                if(ok_all == 1) {
                    g_peak_used_op1_flow[k] = 1;
                    g_peak_op1_streak[k]++;
                    g_stat_op1_windows++;
                    if(n_base_op1 >= 2) {g_stat_op1_dkd2_wins++;}
                    g_stat_op1_particles += (long long)n_k;
                    for(int u = 0; u < n_k; u++) {
                        MemberEntry &me = g_members[g_do_op1_mems[u]];
                        const double *csrc = &g_do_op1_cand.h(u * 6);
                        me.x_end = Vec3<double>{csrc[0], csrc[1], csrc[2]};
                        me.v_end = Vec3<double>{csrc[3], csrc[4], csrc[5]};
                        me.used_op1 = 1;
                    }
                } else {
                    g_peak_op1_streak[k] = 0;
                    g_stat_op1_refusals++;
                }
            }
        }
    }
#endif

    std::vector<int> sub_idx;
    sub_idx.reserve(n_mem);
    for(int m = 0; m < n_mem; m++) {
#ifdef ML_NEURAL_POTENTIAL
        if(g_members[m].used_op1 != 0) {continue;}
#endif
        sub_idx.push_back(m);
    }
    const int n_sub_mem = (int)sub_idx.size();

    if(n_sub_mem > 0) {
        const double t_sk0 = my_second();

#ifdef ML_NEURAL_POTENTIAL
        bool any_neural_active = false;
        for(int k = 0; k < std::min(n_peaks, DO_MAX_PEAKS); k++) {
            if(g_use_neural_pk[k]) {any_neural_active = true; break;}
        }
#endif

#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
        constexpr bool use_host_small_path = false;
#else
        const bool use_host_small_path = (n_sub_mem < 512);
#endif
        if(use_host_small_path) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int u = 0; u < n_sub_mem; u++) {
                MemberEntry &me = g_members[sub_idx[u]];
                double x = me.x0[0], y = me.x0[1], z = me.x0[2];
                const auto vel0 = me.v0 + me.opening_residual * g_opening_dk_half;
                double vx = vel0[0], vy = vel0[1], vz = vel0[2];
                const int pk_id = me.peak_id;
                const int ti = do_nsub_class(me.n_sub);
                const int ns = do_substeps[ti];
                if(pk_id >= 0 && pk_id < n_peaks) {
                    const LearnedPeak &pk = g_peaks[pk_id];
                    double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                    double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                    double ax = 0.0, ay = 0.0, az = 0.0;
#ifdef ML_NEURAL_POTENTIAL
                    const MLNeuralPotential *nn_ptr = (pk_id < DO_MAX_PEAKS && g_use_neural_pk[pk_id] != 0)
                        ? &g_active_neural[pk_id] : nullptr;
#endif
                    double dt_elap = 0.0;
                    do_eval_peak_corot_dev(pk,
#ifdef ML_NEURAL_POTENTIAL
                                           nn_ptr,
#endif
                                           x, y, z, cx, cy, cz, dt_elap, wx, wy, wz, bx, by, bz, ax, ay, az);
                    const int soff = do_sched_off[ti];
                    for(int s = 0; s < ns; s++) {
                        const double dk0 = sched_loc[soff + s][0];
                        const double dd  = sched_loc[soff + s][1];
                        const double dk1 = sched_loc[soff + s][2];
                        vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                        x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                        vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                        cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                        vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
                        dt_elap += dd;
                        do_eval_peak_corot_dev(pk,
#ifdef ML_NEURAL_POTENTIAL
                                               nn_ptr,
#endif
                                               x, y, z, cx, cy, cz, dt_elap, wx, wy, wz, bx, by, bz, ax, ay, az);
                        vx += ax * dk1; vy += ay * dk1; vz += az * dk1;
                    }
                } else {
                    const double ax = me.a0_exact[0], ay = me.a0_exact[1], az = me.a0_exact[2];
                    vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                    x  += vx * dd_tot;         y  += vy * dd_tot;         z  += vz * dd_tot;
                    vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                }
                me.x_end = Vec3<double>{x, y, z};
                me.v_end = Vec3<double>{vx, vy, vz};
            }
        } else {
            do_ensure_device_pools(n_peaks, n_sub_mem);
            /* Instance-scoped async H2D/D2H on pinned host mirrors + single do_exec.fence() at end:
             * eliminates ALL 7 global cudaDeviceSynchronize() stalls on g_train_space (Claude v10 A0-2)! */
            DOExecSpace do_exec;
            for(int k = 0; k < n_peaks; k++) {g_do_peaks.h(k) = g_peaks[k];}
            g_do_peaks.copy_to_device(do_exec, n_peaks);
            int n_sched_entries = 0;
            for(int ti = 0; ti < n_sched_classes; ti++) {
                const int off = do_sched_off[ti];
                const int ns_ti = do_substeps[ti];
                for(int s = 0; s < ns_ti; s++) {
                    g_do_h_sched(off + s, 0) = sched_loc[off + s][0];
                    g_do_h_sched(off + s, 1) = sched_loc[off + s][1];
                    g_do_h_sched(off + s, 2) = sched_loc[off + s][2];
                }
                n_sched_entries = off + ns_ti;
            }
            Kokkos::deep_copy(do_exec,
                              Kokkos::subview(g_do_dev_sched, std::make_pair(0, n_sched_entries), Kokkos::ALL),
                              Kokkos::subview(g_do_h_sched,   std::make_pair(0, n_sched_entries), Kokkos::ALL));

            for(int u = 0; u < n_sub_mem; u++) {
                const MemberEntry &me = g_members[sub_idx[u]];
                g_do_in.h(u, 0) = me.x0[0]; g_do_in.h(u, 1) = me.x0[1]; g_do_in.h(u, 2) = me.x0[2];
                const auto vel0 = me.v0 + me.opening_residual * g_opening_dk_half;
                g_do_in.h(u, 3) = vel0[0]; g_do_in.h(u, 4) = vel0[1]; g_do_in.h(u, 5) = vel0[2];
                g_do_in.h(u, 6) = me.a0_exact[0]; g_do_in.h(u, 7) = me.a0_exact[1]; g_do_in.h(u, 8) = me.a0_exact[2];
                const int sched_ti = do_nsub_class(me.n_sub);
                g_do_meta.h(u, 0) = me.peak_id;
                g_do_meta.h(u, 1) = do_sched_off[sched_ti];
                g_do_meta.h(u, 2) = do_substeps[sched_ti];
            }
            g_do_in.copy_to_device(do_exec, n_sub_mem);
            g_do_meta.copy_to_device(do_exec, n_sub_mem);

            auto d_peaks = g_do_peaks.d;
            auto d_sched = g_do_dev_sched;
            auto d_in    = g_do_in.d;
            auto d_meta  = g_do_meta.d;
            auto d_out   = g_do_out.d;
            /* Sub-integration kernels capture all geometry/wrap scalars by value (never read AllDeviceMirror). */
#ifdef ML_NEURAL_POTENTIAL
            if(any_neural_active) {
                const int n_pk_copy = std::min(n_peaks, DO_MAX_PEAKS);
                for(int k = 0; k < n_pk_copy; k++) {
                    g_do_nn.h(k)     = g_active_neural[k];
                    g_do_use_nn.h(k) = g_use_neural_pk[k];
                }
                g_do_nn.copy_to_device(do_exec, n_pk_copy);
                g_do_use_nn.copy_to_device(do_exec, n_pk_copy);
                auto d_nn     = g_do_nn.d;
                auto d_use_nn = g_do_use_nn.d;
                Kokkos::parallel_for("ml_deep_orbit_sub_integrate_hybrid",
                    DORangePolicy(do_exec, 0, n_sub_mem),
                    KOKKOS_LAMBDA(const int m) {
                        double x = d_in(m, 0), y = d_in(m, 1), z = d_in(m, 2);
                        double vx = d_in(m, 3), vy = d_in(m, 4), vz = d_in(m, 5);
                        const int pk_id = d_meta(m, 0);
                        const int soff  = d_meta(m, 1);
                        const int ns    = d_meta(m, 2);
                        if(pk_id >= 0 && pk_id < n_peaks) {
                            const LearnedPeak &pk = d_peaks(pk_id);
                            double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                            double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                            const bool use_nn = (pk_id < n_pk_copy && d_use_nn(pk_id) != 0);
                            const MLNeuralPotential *nn_ptr = use_nn ? &d_nn(pk_id) : nullptr;
                            double ax = 0.0, ay = 0.0, az = 0.0;
                            double dt_elap = 0.0;
                            /* Single-eval KDK loop + out-of-line neural call eliminates 2,832 B hoisted stack spill */
                            for(int s = 0; s <= ns; s++) {
                                do_eval_peak_corot_dev(pk, nn_ptr, x, y, z, cx, cy, cz, dt_elap,
                                                       wx, wy, wz, bx, by, bz, ax, ay, az);
                                if(s > 0) {
                                    const double dk1 = d_sched(soff + s - 1, 2);
                                    vx += ax * dk1; vy += ay * dk1; vz += az * dk1;
                                }
                                if(s < ns) {
                                    const double dk0 = d_sched(soff + s, 0);
                                    const double dd  = d_sched(soff + s, 1);
                                    const double dk1 = d_sched(soff + s, 2);
                                    vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                                    x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                                    vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                                    cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                                    vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
                                    dt_elap += dd;
                                }
                            }
                        } else {
                            const double ax = d_in(m, 6), ay = d_in(m, 7), az = d_in(m, 8);
                            vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                            x  += vx * dd_tot;         y  += vy * dd_tot;         z  += vz * dd_tot;
                            vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                        }
                        d_out(m, 0) = x;  d_out(m, 1) = y;  d_out(m, 2) = z;
                        d_out(m, 3) = vx; d_out(m, 4) = vy; d_out(m, 5) = vz;
                    });
            } else
#endif
            Kokkos::parallel_for("ml_deep_orbit_sub_integrate",
                DORangePolicy(do_exec, 0, n_sub_mem),
                KOKKOS_LAMBDA(const int m) {
                    double x = d_in(m, 0), y = d_in(m, 1), z = d_in(m, 2);
                    double vx = d_in(m, 3), vy = d_in(m, 4), vz = d_in(m, 5);
                    const int pk_id = d_meta(m, 0);
                    const int soff  = d_meta(m, 1);
                    const int ns    = d_meta(m, 2);
                    if(pk_id >= 0 && pk_id < n_peaks) {
                        const LearnedPeak &pk = d_peaks(pk_id);
                        double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                        double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                        double ax = 0.0, ay = 0.0, az = 0.0;
                        double dt_elap = 0.0;
                        for(int s = 0; s <= ns; s++) {
                            do_eval_peak_corot_dev(pk,
#ifdef ML_NEURAL_POTENTIAL
                                                   nullptr,
#endif
                                                   x, y, z, cx, cy, cz, dt_elap,
                                                   wx, wy, wz, bx, by, bz, ax, ay, az);
                            if(s > 0) {
                                const double dk1 = d_sched(soff + s - 1, 2);
                                vx += ax * dk1; vy += ay * dk1; vz += az * dk1;
                            }
                            if(s < ns) {
                                const double dk0 = d_sched(soff + s, 0);
                                const double dd  = d_sched(soff + s, 1);
                                const double dk1 = d_sched(soff + s, 2);
                                vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                                x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                                vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                                cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                                vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
                                dt_elap += dd;
                            }
                        }
                    } else {
                        const double ax = d_in(m, 6), ay = d_in(m, 7), az = d_in(m, 8);
                        vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                        x  += vx * dd_tot;         y  += vy * dd_tot;         z  += vz * dd_tot;
                        vx += ax * (0.5 * dk_tot); vy += ay * (0.5 * dk_tot); vz += az * (0.5 * dk_tot);
                    }
                    d_out(m, 0) = x;  d_out(m, 1) = y;  d_out(m, 2) = z;
                    d_out(m, 3) = vx; d_out(m, 4) = vy; d_out(m, 5) = vz;
                });
            g_do_out.copy_to_host(do_exec, n_sub_mem);
            do_exec.fence();
            for(int u = 0; u < n_sub_mem; u++) {
                const int m = sub_idx[u];
                g_members[m].x_end = Vec3<double>{g_do_out.h(u, 0), g_do_out.h(u, 1), g_do_out.h(u, 2)};
                g_members[m].v_end = Vec3<double>{g_do_out.h(u, 3), g_do_out.h(u, 4), g_do_out.h(u, 5)};
            }
        }
        g_time_sub_kern += timediff(t_sk0, my_second());
    }

    project_window_com(sched_loc, dk_tot, dt_drift, n_sched_classes);

    if(n_mem > 0) {
        for(int m = 0; m < n_mem; m++) {
            MemberEntry &me = g_members[m];
            const int i = me.pidx;
            const Vec3<double> dx_tot = do_min_image(me.x_end, me.x0);
            const Vec3<double> v_chord = dx_tot * (1.0 / dt_drift);
            P[i].dp += (v_chord - P[i].Vel) * P[i].Mass;
            P[i].Vel = v_chord;
            g_carried_dp_idx[m] = i;
        }
    }

    ghost_exchange_topology_stamp(&g_carried_dp_decomps, &g_carried_dp_rearranges);
    g_stat_stragglers += loc_strag;
    g_opening_this_step = false;
    gpu_particles_arena_invalidate();
    g_time_sub += timediff(t0, my_second());
}

void ml_deep_orbit_close_due_windows(void)
{
    if(!g_window_open) {return;}
    if(All.Ti_Current < g_ti_close) {return;}

    const int n_mem = (int)g_members.size();
    clear_closing_sparse();
    if((int)g_closing_mask.size() < NumPart) {g_closing_mask.resize(NumPart, 0);}
    if((int)g_closing_native_bin.size() < NumPart) {g_closing_native_bin.resize(NumPart, 0);}
    g_closing_pidx.resize(n_mem);
    g_closing_kb_loc.resize(n_mem);
    g_carried_dp_idx.resize(n_mem);

    for(int m = 0; m < n_mem; m++) {
        const MemberEntry &me = g_members[m];
        const int i = me.pidx;
        /* Publish closing velocity restore into P[i].dp for reused-tree coherence */
        P[i].dp += (me.v_end - P[i].Vel) * P[i].Mass;
        P[i].Vel = me.v_end;
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        P[i].time_since_last_treeforce = 1.0e30;
#endif
        g_closing_mask[i] = 1;
        g_closing_native_bin[i] = me.native_bin;
        g_closing_pidx[m] = i;
        g_closing_kb_loc[m] = ClosingKeyBin{me.key, me.native_bin, me.peak_id, do_nsub_class(me.n_sub)};
        g_carried_dp_idx[m] = i;
    }

    ghost_exchange_topology_stamp(&g_carried_dp_decomps, &g_carried_dp_rearranges);
    ghost_exchange_topology_stamp(&g_closing_decomps, &g_closing_rearranges);
    /* The endpoint tree build can also rearrange or migrate particles during recovery. */
    gather_closing_keys();
    g_closing_this_step = true;
    g_closing_com_kick_applied = false;
    g_window_open = false;

#ifdef ML_NEURAL_POTENTIAL
    /* Second live N-body operator (orbit_flow_residual, 7->12->12->6, 330 params):
     * All ranks (including empty ranks) contribute bounded local closing-window higher-order residuals
     * relative to the 1-eval symplectic midpoint DKD baseline (with active hybrid force & post-kick vel0),
     * normalized by (r_max*dt_n^2, v_scale*dt_n) and k-way-merged by stable (ParticleKey, Ti_open) identity
     * on owner (k % NTask). Skip on the final-output stop path where no further steps consume the model. */
    if(!(All.Ti_Current >= TIMEBASE || All.Time > All.TimeMax)) {
        const int op1 = ml_engine_builtin_op_orbit_flow();
        MlOperatorSpec sp1_tr{};
        const int op1_tr_slots = (op1 >= 0 && ml_engine_get_operator_spec(op1, sp1_tr)) ? sp1_tr.n_slots : 0;
        const int n_pk = std::min((int)g_peaks.size(), std::min(DO_MAX_PEAKS, op1_tr_slots));
        if(op1 >= 0 && n_pk > 0) {
            MlOperatorSpec sp1{};
            ml_engine_get_operator_spec(op1, sp1);
            const int min_train_op1 = (int)ceil(2.0 * (double)sp1.arch.n_params);
            const int min_total_op1 = (int)ceil((double)min_train_op1 / 0.80);
            const double dt_drift = get_drift_factor_undilated(g_ti_open, g_ti_close);
            const double dk_close_tot = get_gravkick_factor(g_ti_open, g_ti_close, -1, 0);
            const double kd_ratio = (dt_drift > 1.0e-30) ? (dk_close_tot / dt_drift) : 0.0;
            const uint64_t topo_ep = ml_engine_pack_topology_epoch(g_closing_decomps, g_closing_rearranges);
            for(int k = 0; k < n_pk; k++) {
                const LearnedPeak &pk = g_peaks[k];
                if(g_peak_used_op1_flow[k] != 0) {continue;} /* anti-self-distillation: train only on sub-integrated windows */
                if(k >= g_opening_com_count || !(g_opening_com[k].count > 0.0) ||
                   pk.has_rotation() || pk.is_bar != 0 || !(pk.r_max > 1.0e-30) || !(pk.v_scale > 1.0e-30) || !(dt_drift > 1.0e-30)) {
                    continue; /* training requires the same opening COM/frame eligibility as foreground inference */
                }
                const double inv_r = 1.0 / pk.r_max;
                const double inv_v = 1.0 / pk.v_scale;
                const double t_orb = pk.r_max / pk.v_scale;
                const double dt_n  = (t_orb > 1.0e-30) ? (dt_drift / t_orb) : 0.0;
                if(dt_n < DO_OP1_MIN_DT_N || dt_n > DO_OP1_MAX_DT_N) {continue;} /* smooth sub-orbital regime */
                const int n_base_tr = do_op1_base_steps(dt_n);

                /* Rank-symmetric backoff check from slot owner (avoids repeated doomed MPI_Gatherv + GPU cycles). */
                int skip_op1 = 0;
                const int owner_op1 = k % NTask;
                if(ThisTask == owner_op1) {
                    MlDagSlotStatus st1{};
                    if(ml_engine_dag_get_slot_status(op1, k, st1)) {
                        if(st1.chain_running != 0) {
                            skip_op1 = 1;
                        } else if(st1.active_token != 0ULL && st1.active_token != g_op1_last_seen_tok[k]) {
                            g_op1_last_seen_tok[k] = st1.active_token;
                            if(st1.stage_state[ML_DAG_VALIDATE] == ML_TASK_FAILED) {
                                g_op1_consec_fail[k] = std::min(g_op1_consec_fail[k] + 1, 6);
                                const long long delay = std::min(64LL, 4LL << std::max(0, g_op1_consec_fail[k] - 1));
                                g_op1_next_try_win[k] = g_stat_windows + delay;
                            } else if(st1.stage_state[ML_DAG_PUBLISH] == ML_TASK_DONE) {
                                g_op1_consec_fail[k] = 0;
                                g_op1_next_try_win[k] = g_stat_windows + 8;
                            }
                        }
                    }
                    if(g_stat_windows < g_op1_next_try_win[k]) {skip_op1 = 1;}
                }
                MPI_Bcast(&skip_op1, 1, MPI_INT, owner_op1, MPI_COMM_WORLD);
                if(skip_op1) {continue;}

                std::vector<int> loc_idx;
                for(int m = 0; m < n_mem; m++) {
                    if(g_members[m].peak_id == k &&
                       do_op1_member_smooth(pk, g_members[m].x0, g_members[m].v0, dt_drift)) {
                        loc_idx.push_back(m);
                    }
                }
                const int n_loc_raw = (int)loc_idx.size();
                const int n_loc = std::min(n_loc_raw, 1024);
                int loc_cnt = n_loc, tot_cnt = 0;
                MPI_Allreduce(&loc_cnt, &tot_cnt, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                if(tot_cnt < min_total_op1) {continue;} /* never overwrite collect buffer without replacement submit (Codex P0-2) */

                std::vector<double> rec;
                std::vector<uint64_t> keys;
                rec.reserve((size_t)n_loc * 14u);
                keys.reserve((size_t)n_loc);
                const double inv_dx_sc = 1.0 / (pk.r_max * dt_n * dt_n);
                const double inv_dv_sc = 1.0 / (pk.v_scale * dt_n);
                for(int u = 0; u < n_loc; u++) {
                    const int pick = (int)(((long long)u * n_loc_raw) / n_loc);
                    const MemberEntry &me = g_members[loc_idx[pick]];
                    const Vec3<double> dx0 = do_min_image(me.x0, pk.ctr);
                    const Vec3<double> vel0 = me.v0 + me.opening_residual * g_opening_dk_half;
                    const Vec3<double> dv0 = vel0 - pk.v_ctr;
                    Vec3<double> x_base{}, v_base{};
                    do_eval_op1_dkd_base_host(k, pk, me.x0, vel0, dt_drift, dk_close_tot, n_base_tr, x_base, v_base);
                    const Vec3<double> dx_res = do_min_image(P[me.pidx].Pos, x_base);
                    const Vec3<double> dv_res = me.v_end - v_base;
                    double row[14];
                    row[0] = dx0[0] * inv_r; row[1] = dx0[1] * inv_r; row[2] = dx0[2] * inv_r;
                    row[3] = dv0[0] * inv_v; row[4] = dv0[1] * inv_v; row[5] = dv0[2] * inv_v;
                    row[6] = dt_n;
                    row[7]  = dx_res[0] * inv_dx_sc; row[8]  = dx_res[1] * inv_dx_sc; row[9]  = dx_res[2] * inv_dx_sc;
                    row[10] = dv_res[0] * inv_dv_sc; row[11] = dv_res[1] * inv_dv_sc; row[12] = dv_res[2] * inv_dv_sc;
                    row[13] = 1.0;
                    rec.insert(rec.end(), row, row + 14);
                    uint64_t sk = hash_pkey(me.key, (uint64_t)g_ti_open);
                    keys.push_back(sk);
                }
                (void)ml_engine_stage_samples_host(op1, k,
                                                   n_loc > 0 ? rec.data() : nullptr,
                                                   n_loc > 0 ? keys.data() : nullptr,
                                                   nullptr, n_loc, false);
                MlSampleSliceMeta fmeta{};
                if(ml_engine_gather_and_freeze_samples_raw(MPI_COMM_WORLD, op1, k, nullptr,
                                                           topo_ep, 0x517CC1B727220A95ULL ^ (uint64_t)k, &fmeta) &&
                   ThisTask == (k % NTask)) {
                    /* Release pre-frozen slice so DAG FREEZE owns it cleanly on dispatch */
                    (void)ml_engine_release_frozen_samples_raw(op1, k, nullptr);
                    if(fmeta.n_train >= min_train_op1) {
                        MlDagRequest dreq{};
                        dreq.topology_epoch = topo_ep;
                        dreq.split_seed     = 0x517CC1B727220A95ULL ^ (uint64_t)k;
                        dreq.total_steps    = 200;
                        dreq.quantum_steps  = 25;
                        dreq.priority       = 1.0;
                        dreq.warm_start     = 1;
                        dreq.meta.phi_scale = pk.soft_med; /* bind softening regime (Codex P1-1) */
                        dreq.meta.ood_max_norm = 4.0;
                        dreq.meta.ti_ref    = (int64_t)g_ti_open;
                        dreq.meta.valid     = 1;
                        for(int d = 0; d < 3; d++) {
                            dreq.meta.ctr[d]   = pk.ctr[d];
                            dreq.meta.v_ctr[d] = pk.v_ctr[d];
                            dreq.meta.A_coord[d][d] = inv_r;
                        }
                        dreq.meta.a0[0] = pk.r_max;
                        dreq.meta.a0[1] = pk.v_scale;
                        dreq.meta.a0[2] = kd_ratio; /* bind kick/drift regime (Codex P0-1) */
                        dreq.meta.omega[0] = do_op1_mode_code(g_opening_com[k].opening_residual_valid, n_base_tr); /* 2/3=DKD1, 4/5=DKD2 */
                        dreq.meta.omega[1] = do_op1_baseline_slot_code(g_use_neural_kind[k], pk.neural_slot);
                        dreq.meta.omega[2] = (g_use_neural_pk[k] != 0) ? (double)g_active_neural[k].generation : 0.0;
                        for(int d = 0; d < 6; d++) {dreq.meta.in_min[d] = -4.0; dreq.meta.in_max[d] = 4.0;}
                        /* Bind validated duration envelope tightly to +/-10% of training dt_n (Codex P0-1) */
                        dreq.meta.in_min[6] = dt_n * 0.90;
                        dreq.meta.in_max[6] = dt_n * 1.10;
                        if(ml_engine_dag_submit(op1, k, dreq) == 0ULL) {
                            (void)ml_engine_dag_cancel(op1, k, 0ULL);
                        }
                    } else {
                        (void)ml_engine_dag_cancel(op1, k, 0ULL);
                    }
                }
            }
        }
    }
#endif

    clear_idx_to_slot_sparse();
    g_members.clear();
    gpu_particles_arena_invalidate();
}

void ml_deep_orbit_on_tree_step(int tree_rebuilt)
{
    if(g_carried_dp_idx.empty()) {return;}
    long long d_now = -1, r_now = -1;
    ghost_exchange_topology_stamp(&d_now, &r_now);
    if(tree_rebuilt && d_now == g_carried_dp_decomps && r_now == g_carried_dp_rearranges) {
        for(int i : g_carried_dp_idx) {
            if(i >= 0 && i < NumPart) {P[i].dp = Vec3<double>{0.0, 0.0, 0.0};}
        }
    }
    g_carried_dp_idx.clear();
}

void ml_deep_orbit_before_domain_decomp(void)
{
    if(!g_window_open) {return;}
    /* Full drift has already brought the particles to this sync tick. Recompute
     * the shortened window, then let the post-decomposition force solve close
     * it. The rebuilt timebin lists must include these particles in that solve. */
    const bool final_stop = (All.Ti_Current >= TIMEBASE || All.Time > All.TimeMax);
    const integertime ti_end = All.Ti_Current;
    const integertime elapsed = ti_end - g_ti_open;
    const double dk = get_gravkick_factor(g_ti_open, ti_end, -1, 0);
    const double dd = get_drift_factor_undilated(g_ti_open, ti_end);
    const integertime ti_mid = g_ti_open + elapsed / 2;
    const double dk_open_half = get_gravkick_factor(g_ti_open, ti_mid, -1, 0);
    const double dk_close_half = get_gravkick_factor(ti_mid, ti_end, -1, 0);
    /* On the final-output path (no post-decomposition force solve follows to supply a closing
     * residual half-kick), omit the opening residual half-kick so the cut remains time-symmetric. */
    const double dk_open_eff = final_stop ? 0.0 : dk_open_half;
    const int n_mem = (int)g_members.size();
    int loc_max_cls_e = 0, glob_max_cls_e = 0;
    for(int m = 0; m < n_mem; m++) {
        const int c = do_nsub_class(g_members[m].n_sub);
        if(c > loc_max_cls_e) {loc_max_cls_e = c;}
    }
    MPI_Allreduce(&loc_max_cls_e, &glob_max_cls_e, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    const int n_sched_classes_e = std::max(1, std::min(glob_max_cls_e + 1, DO_N_SUB_CLASSES));
    DeepOrbitSchedule schedule;
    build_substep_schedule(elapsed, dk, dd, schedule, n_sched_classes_e);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int m = 0; m < n_mem; m++) {
        auto &me = g_members[m];
        sub_integrate_member_ticks(me, g_ti_open, ti_end, dk_open_eff, me.x_end, me.v_end);
    }
    project_window_com(schedule, dk, dd, n_sched_classes_e);
    g_ti_close = ti_end;
    g_closing_drift = dd;
    g_opening_dk_half = dk_open_eff;
    g_closing_dk_half = dk_close_half;
    for(const auto &me : g_members) {
        auto &p = P[me.pidx];
        p.Pos = me.x_end;
        p.Ti_begstep = g_ti_open;
        p.dt_step = elapsed;
        p.TimeBin = std::min(me.native_bin, All.HighestActiveTimeBin);
    }
    g_stat_early_closes++;
    ml_deep_orbit_close_due_windows();
    if(final_stop) {
        g_closing_this_step = false;
        g_closing_com_kick_applied = true;
    }
    /* The new tree uses the restored velocities as its initial state. */
    for(int i : g_carried_dp_idx) {
        if(i >= 0 && i < NumPart) {P[i].dp = Vec3<double>{};}
    }
    g_carried_dp_idx.clear();
}

void ml_deep_orbit_after_domain_decomp(void)
{
    if(g_closing_this_step) {gather_closing_keys();}
}

void ml_deep_orbit_snapshot_begin(void)
{
    g_snap_saved.clear();
    if(!g_window_open || g_members.empty()) {return;}

    /* Match by full 3-tuple ParticleKey (immune to io.cc:113 rearrange_particle_sequence!)
     * and refresh me.pidx in case P[] was reordered. */
    std::vector<std::pair<ParticleKey, int>> key_to_slot(g_members.size());
    for(size_t m = 0; m < g_members.size(); m++) {
        key_to_slot[m] = {g_members[m].key, (int)m};
    }
    std::sort(key_to_slot.begin(), key_to_slot.end(),
              [](const auto &a, const auto &b){ return a.first < b.first; });

    g_snap_saved.reserve(g_members.size());
    clear_idx_to_slot_sparse();
    if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}

    for(int i = 0; i < NumPart; i++) {
        if(!do_is_eligible(i)) {continue;}
        const ParticleKey pk = make_pkey(i);
        auto it = std::lower_bound(key_to_slot.begin(), key_to_slot.end(), pk,
                                   [](const auto &a, const ParticleKey &k){ return a.first < k; });
        if(it == key_to_slot.end() || !(it->first == pk)) {continue;}
        const int slot = it->second;
        MemberEntry &me = g_members[slot];
        me.pidx = i;
        g_idx_to_slot[i] = slot;

        g_snap_saved.push_back(SnapSavedEntry{i, P[i].Pos, P[i].Vel});
        if(All.Ti_Current >= g_ti_close) {
            P[i].Pos = me.x_end;
            P[i].Vel = me.v_end;
        } else {
            Vec3<double> x_now, v_now;
            sub_integrate_member_ticks(me, g_ti_open, All.Ti_Current, g_opening_dk_half, x_now, v_now);
            P[i].Pos = x_now;
            P[i].Vel = v_now;
        }
    }
}

void ml_deep_orbit_snapshot_end(void)
{
    for(const auto &sv : g_snap_saved) {
        if(sv.pidx >= 0 && sv.pidx < NumPart) {
            P[sv.pidx].Pos = sv.pos;
            P[sv.pidx].Vel = sv.vel;
        }
    }
    g_snap_saved.clear();
}

void ml_deep_orbit_preflight_bytes(long long *device_bytes, long long *pinned_host_bytes)
{
    long long dev = 0, pin = 0;
#ifdef ML_NEURAL_POTENTIAL
    const long long pk_bytes = (long long)DO_MAX_PEAKS *
        ((long long)sizeof(LearnedPeak) + (long long)sizeof(MLNeuralPotential) + (long long)sizeof(int));
    const long long b = (long long)DO_OP1_MAX_LOCAL_BATCH;
    const long long stat_bytes = (long long)(DO_OP1_MAX_TEAMS * 10) * (long long)sizeof(double);
    dev = pk_bytes + b * (7 + 7 + 6 + 6) * (long long)sizeof(double) + b * (long long)sizeof(uint8_t) + stat_bytes;
    pin = pk_bytes + b * (7 + 6) * (long long)sizeof(double) + stat_bytes;
#endif
    if(device_bytes)      {*device_bytes      = dev;}
    if(pinned_host_bytes) {*pinned_host_bytes = pin;}
}

bool ml_deep_orbit_alloc_op1_pools(void)
{
#ifdef ML_NEURAL_POTENTIAL
    if(g_do_op1_pools_alloc) {return true;}
    try {
        g_do_peaks.ensure_exact(DO_MAX_PEAKS, "ml_do_peaks", "ml_do_h_peaks");
        g_do_nn.ensure_exact(DO_MAX_PEAKS, "ml_do_nn", "ml_do_h_nn");
        g_do_use_nn.ensure_exact(DO_MAX_PEAKS, "ml_do_use_nn", "ml_do_h_use_nn");
        g_do_op1_mem.ensure_exact(DO_OP1_MAX_LOCAL_BATCH * 7, "ml_do_op1_mem", "ml_do_h_op1_mem");
        g_do_op1_in.ensure_exact(DO_OP1_MAX_LOCAL_BATCH * 7, "ml_do_op1_in");
        g_do_op1_out.ensure_exact(DO_OP1_MAX_LOCAL_BATCH * 6, "ml_do_op1_out");
        g_do_op1_ood.ensure_exact(DO_OP1_MAX_LOCAL_BATCH, "ml_do_op1_ood");
        g_do_op1_cand.ensure_exact(DO_OP1_MAX_LOCAL_BATCH * 6, "ml_do_op1_cand", "ml_do_h_op1_cand");
        g_do_op1_stat.ensure_exact(DO_OP1_MAX_TEAMS * 10, "ml_do_op1_stat", "ml_do_h_op1_stat");
        g_do_op1_mems.assign(DO_OP1_MAX_LOCAL_BATCH, 0);
        g_do_op1_pools_alloc = true;
        return true;
    } catch(...) {
        g_do_peaks.release();
        g_do_nn.release();
        g_do_use_nn.release();
        g_do_op1_mem.release();
        g_do_op1_in.release();
        g_do_op1_out.release();
        g_do_op1_ood.release();
        g_do_op1_cand.release();
        g_do_op1_stat.release();
        g_do_op1_mems.clear();
        g_do_op1_mems.shrink_to_fit();
        g_do_op1_pools_alloc = false;
        return false;
    }
#else
    return true;
#endif
}

void ml_deep_orbit_release_device_pools(void)
{
    g_do_peaks.release();
    g_do_dev_sched = Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, DOExecSpace>();
    g_do_h_sched   = Kokkos::View<double[DO_SCHED_TOT][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_in.release();
    g_do_meta.release();
    g_do_out.release();
#ifdef ML_NEURAL_POTENTIAL
    g_do_nn.release();
    g_do_use_nn.release();
    g_do_op1_mem.release();
    g_do_op1_in.release();
    g_do_op1_out.release();
    g_do_op1_ood.release();
    g_do_op1_cand.release();
    g_do_op1_stat.release();
    g_do_op1_mems.clear();
    g_do_op1_mems.shrink_to_fit();
    g_do_op1_pools_alloc = false;
#endif
    g_do_sched_inited = false;
}

void ml_deep_orbit_finalize(void)
{
    ml_deep_orbit_release_device_pools();
#ifdef ML_NEURAL_POTENTIAL
    g_op0_ring.clear();
    g_op0_ring.shrink_to_fit();
    g_op0_spec_ring.clear();
    g_op0_spec_ring.shrink_to_fit();
    for(int b = 0; b < TIMEBINS; b++) {
        g_has_failed_expand_sig[b] = false;
        g_failed_expand_sig[b] = 0ULL;
        g_failed_expand_win[b] = -1000000LL;
    }
#endif

    long long loc[10] = {g_stat_windows, g_stat_promoted_parts, g_stat_peaks_fit, g_stat_stragglers, g_stat_early_closes, g_stat_rej_r, g_stat_rej_rel, g_stat_fit_attempts, g_stat_fit_ok, g_stat_fit_rej_med};
    long long glob[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 10, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
#ifdef ML_NEURAL_POTENTIAL
    long long op1_parts_glob = 0;
    MPI_Reduce(&g_stat_op1_particles, &op1_parts_glob, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
#endif
    double tloc[3] = {g_time_fit, g_time_sub, g_time_sub_kern}, tmax[3] = {0.0, 0.0, 0.0};
    MPI_Reduce(tloc, tmax, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        printf("GRAVITY_DEEP_ORBIT summary: windows=%lld avg_peaks=%.2f promoted_parts=%lld stragglers=%lld early_close=%lld rej_r=%lld rej_rel=%lld maxrank_s(fit=%.2f sub=%.2f sub_kern=%.2f) rot_wins=%lld fit(att=%lld ok=%lld rej_med=%lld) qcap(4=%lld 5=%lld 6=%lld 7=%lld 8=%lld op0_boost=%lld op0_rescue=%lld exp_ok=%lld exp_rej=%lld)"
#ifdef ML_NEURAL_POTENTIAL
               " op1_flow(wins=%lld dkd2=%lld parts=%lld rej=%lld)"
#endif
               "\n",
               g_stat_windows, (double)g_stat_peaks_fit / std::max(g_stat_windows, 1LL),
               glob[1], glob[3], glob[4], glob[5], glob[6], tmax[0], tmax[1], tmax[2], g_stat_rot_windows, glob[7], glob[8], glob[9],
               g_stat_qcap[0], g_stat_qcap[1], g_stat_qcap[2], g_stat_qcap[3], g_stat_qcap[4],
               g_stat_op0_boost, g_stat_op0_rescue, g_stat_op0_expand_ok, g_stat_op0_expand_rej
#ifdef ML_NEURAL_POTENTIAL
               , g_stat_op1_windows, g_stat_op1_dkd2_wins, op1_parts_glob, g_stat_op1_refusals
#endif
               );
        fflush(stdout);
    }
}

#else

void ml_deep_orbit_prepare_step(double) {}
int  ml_deep_orbit_maybe_promote_bin(int, int) { return 0; }
bool ml_deep_orbit_is_opening_member(int) { return false; }
bool ml_deep_orbit_is_closing_member(int) { return false; }
bool ml_deep_orbit_has_kick_suppression(int) { return false; }
bool ml_deep_orbit_is_window_open(void) { return false; }
bool ml_deep_orbit_is_inflight_member(int) { return false; }
void ml_deep_orbit_open_windows(void) {}
void ml_deep_orbit_close_due_windows(void) {}
void ml_deep_orbit_on_tree_step(int) {}
void ml_deep_orbit_before_domain_decomp(void) {}
void ml_deep_orbit_after_domain_decomp(void) {}
void ml_deep_orbit_snapshot_begin(void) {}
void ml_deep_orbit_snapshot_end(void) {}
void ml_deep_orbit_preflight_bytes(long long *d, long long *p) { if(d) {*d = 0;} if(p) {*p = 0;} }
bool ml_deep_orbit_alloc_op1_pools(void) { return true; }
void ml_deep_orbit_release_device_pools(void) {}
void ml_deep_orbit_finalize(void) {}

#endif /* GRAVITY_DEEP_ORBIT */
