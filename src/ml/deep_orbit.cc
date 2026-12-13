/* Multi-Center On-the-Fly Learned Potential Deep-Rung Orbit Accelerator (ML_DEEP_ORBIT).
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

#ifdef ML_DEEP_ORBIT

#include "deep_orbit.h"
#include "ml_engine.h"

namespace {

constexpr int    DO_MAX_PEAKS       = 16;
constexpr int    DO_N_KNOTS         = 16;
constexpr int    DO_N_PARAMS        = DO_N_KNOTS + 5; /* 16 radial knots + traceless sym T0[5] (a0 anchored to outer shell) */
constexpr int    DO_N_IRLS          = 6;
constexpr int    DO_MAX_SAMPLES     = 8192;
constexpr int    DO_MIN_PEAK_SAMPS  = 16;
constexpr int    DO_MIN_JUMP_BINS   = 2;     /* >= 4x step jump */
constexpr int    DO_MAX_JUMP_BINS   = 4;     /* <= 16x step jump */
constexpr int    DO_MIN_DEEP_PARTS  = 4;     /* minimum deep-rung particles to open a window */
constexpr int    DO_SHELL_SUPP_TGT  = 256;   /* supplement fit samples from bin==best_b when n_deep < this */
constexpr double DO_PEAK_REL_MAX    = 0.35;  /* unified relative acceleration residual threshold */
constexpr double DO_MAX_DEEP_FRAC   = 0.18;  /* promote up to 18% deepest collisionless particles */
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
    ParticleKey k;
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
    int    is_deep; /* 1 = effective_bin < best_b (eligible seed); 0 = active bin==best_b shell sample */
};

struct LearnedPeak
{
    Vec3<double> ctr;
    Vec3<double> v_ctr;
    Vec3<double> a0;
    double T0[3][3];
    double log_r[DO_N_KNOTS];
    double r_knots[DO_N_KNOTS];
    double g_knots[DO_N_KNOTS];
    double r_min, r_max, a_scale;
    double inner_gamma; /* fitted inner radial force slope in [0, 1]: 0=r^-1 cusp, 1=harmonic core */
    double med_rel_res;
    int    valid;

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

static bool fit_peak_potential(const std::vector<SampleRec> &samps,
                               const std::vector<int> &idx_list,
                               const Vec3<double> &ctr,
                               const Vec3<double> &v_ctr,
                               const Vec3<double> &a_com,
                               double r_min, double r_max,
                               LearnedPeak &pk)
{
    const int N = (int)idx_list.size();
    if(N < DO_MIN_PEAK_SAMPS || !(r_max > r_min * 1.5)) {pk.valid = 0; return false;}
    pk.ctr   = ctr;
    pk.v_ctr = v_ctr;
    pk.a0    = a_com;
    pk.r_min = r_min;
    pk.r_max = r_max;
    pk.inner_gamma = 1.0;
    const double lr0 = log(r_min), lr1 = log(r_max);
    for(int k = 0; k < DO_N_KNOTS; k++) {
        pk.log_r[k] = lr0 + (lr1 - lr0) * ((double)k / (DO_N_KNOTS - 1));
        pk.r_knots[k] = exp(pk.log_r[k]);
    }

    std::vector<double> w(N, 1.0);
    std::vector<double> an_arr(N);
    double sum_r2 = 0.0;
    for(int n = 0; n < N; n++) {
        const SampleRec &sr = samps[idx_list[n]];
        an_arr[n] = sr.anorm;
        const Vec3<double> d0 = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, ctr);
        sum_r2 += d0[0]*d0[0] + d0[1]*d0[1] + d0[2]*d0[2];
    }
    std::sort(an_arr.begin(), an_arr.end());
    const double a_scale = an_arr[N / 2] + 1.0e-30;
    pk.a_scale = a_scale;

    double R[DO_N_PARAMS * DO_N_PARAMS] = {0.0};
    for(int k = 1; k < DO_N_KNOTS - 1; k++) {
        int ids[3] = {k - 1, k, k + 1};
        double vals[3] = {1.0, -2.0, 1.0};
        for(int a = 0; a < 3; a++)
            for(int b = 0; b < 3; b++)
                R[ids[a] * DO_N_PARAMS + ids[b]] += DO_SMOOTH_REG * vals[a] * vals[b];
    }
    for(int m = 0; m < DO_N_KNOTS; m++) {R[m * DO_N_PARAMS + m] += 1.0e-6;}
    /* Modest noise-scaled ridge on traceless T0 (5% of data trace) so real tides are preserved */
    const double t_reg = std::max(0.05 * sum_r2, 1.0e-6 * r_max * r_max);
    for(int m = DO_N_KNOTS; m < DO_N_PARAMS; m++) {R[m * DO_N_PARAMS + m] += t_reg;}

    double c[DO_N_PARAMS] = {0.0};
    double ATA[DO_N_PARAMS * DO_N_PARAMS];
    double ATy[DO_N_PARAMS];

    for(int iter = 0; iter <= DO_N_IRLS; iter++) {
        memcpy(ATA, R, sizeof(ATA));
        memset(ATy, 0, sizeof(ATy));

        for(int n = 0; n < N; n++) {
            const SampleRec &sr = samps[idx_list[n]];
            const Vec3<double> dx = do_min_image(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
            const double r = dx.norm();
            const double r_safe = std::max(r, 1.0e-12);
            const double inv_r = 1.0 / r_safe;
            const double rh[3] = {dx[0] * inv_r, dx[1] * inv_r, dx[2] * inv_r};

            /* Match eval_accel_at_ctr() basis identically for r <= r_knots[0] (harmonic continuation)
             * and r >= r_knots[last] (1/r^2 Keplerian continuation) — eliminates inner fit/rollout bias! */
            int k0 = 0, k1 = 1;
            double b0 = 0.0, b1 = 0.0;
            if(r <= pk.r_knots[0]) {
                k0 = 0; k1 = 1;
                b0 = r / std::max(pk.r_knots[0], 1.0e-12);
                b1 = 0.0;
            } else if(r >= pk.r_knots[DO_N_KNOTS - 1]) {
                k0 = DO_N_KNOTS - 2; k1 = DO_N_KNOTS - 1;
                const double rr = pk.r_knots[DO_N_KNOTS - 1] / r_safe;
                b0 = 0.0;
                b1 = rr * rr;
            } else {
                const double lr = log(r_safe);
                const double frac = (lr - lr0) / (lr1 - lr0) * (DO_N_KNOTS - 1);
                k0 = (int)floor(frac);
                if(k0 < 0) k0 = 0;
                if(k0 >= DO_N_KNOTS - 1) k0 = DO_N_KNOTS - 2;
                k1 = k0 + 1;
                const double t = (lr - pk.log_r[k0]) / (pk.log_r[k1] - pk.log_r[k0]);
                b0 = 1.0 - t;
                b1 = t;
            }
            const double wk = w[n];

            /* Fit (acc - pk.a0) with 16 radial knots + traceless symmetric T0[5]: (Txx, Tyy, Txy, Txz, Tyz) */
            int cols[3][6] = {
                {k0, k1, DO_N_KNOTS + 0, DO_N_KNOTS + 2, DO_N_KNOTS + 3, -1},
                {k0, k1, DO_N_KNOTS + 1, DO_N_KNOTS + 2, DO_N_KNOTS + 4, -1},
                {k0, k1, DO_N_KNOTS + 0, DO_N_KNOTS + 1, DO_N_KNOTS + 3, DO_N_KNOTS + 4}
            };
            double vals[3][6] = {
                {-b0 * rh[0], -b1 * rh[0],  dx[0],  dx[1], dx[2], 0.0},
                {-b0 * rh[1], -b1 * rh[1],  dx[1],  dx[0], dx[2], 0.0},
                {-b0 * rh[2], -b1 * rh[2], -dx[2], -dx[2], dx[0], dx[1]}
            };
            const int nlen[3] = {5, 5, 6};
            for(int d = 0; d < 3; d++) {
                const double yd = sr.acc[d] - pk.a0[d];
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
        if(!solve_spd_cholesky_do(ATA, ATy, c, DO_N_PARAMS)) {pk.valid = 0; return false;}
        if(iter == DO_N_IRLS) {break;}

        for(int k = 0; k < DO_N_KNOTS; k++) {pk.g_knots[k] = std::max(0.0, c[k]);}
        pk.T0[0][0] = c[DO_N_KNOTS + 0];
        pk.T0[1][1] = c[DO_N_KNOTS + 1];
        pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
        pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
        pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
        pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

        /* On iter 1 & 3, refine peak center pk.ctr using inner-half dipole residual:
         * a_true - a_pred = -k * (ctr - ctr_true)  =>  ctr_new = ctr + 0.5 * median(a_true - a_pred) / median(g/r). */
        if(iter == 1 || iter == 3) {
            std::vector<double> rx_v, ry_v, rz_v, k_v;
            rx_v.reserve(N); ry_v.reserve(N); rz_v.reserve(N); k_v.reserve(N);
            const double r_inner = sqrt(r_min * r_max);
            for(int n = 0; n < N; n++) {
                const SampleRec &sr = samps[idx_list[n]];
                const Vec3<double> p{sr.pos[0], sr.pos[1], sr.pos[2]};
                const double r = do_min_image(p, pk.ctr).norm();
                if(r > r_inner) {continue;}
                const Vec3<double> ap = pk.eval_accel_at_ctr(p, pk.ctr);
                rx_v.push_back(sr.acc[0] - ap[0]);
                ry_v.push_back(sr.acc[1] - ap[1]);
                rz_v.push_back(sr.acc[2] - ap[2]);
                k_v.push_back(sr.anorm / std::max(r, r_min));
            }
            const int ni = (int)rx_v.size();
            if(ni >= 8) {
                std::sort(rx_v.begin(), rx_v.end());
                std::sort(ry_v.begin(), ry_v.end());
                std::sort(rz_v.begin(), rz_v.end());
                std::sort(k_v.begin(),  k_v.end());
                const double k_med = std::max(k_v[ni / 2], 1.0e-12);
                Vec3<double> dctr{0.5 * rx_v[ni / 2] / k_med,
                                  0.5 * ry_v[ni / 2] / k_med,
                                  0.5 * rz_v[ni / 2] / k_med};
                const double dnorm = dctr.norm();
                const double dmax = 2.0 * r_min;
                if(dnorm > dmax) {dctr *= (dmax / dnorm);}
                pk.ctr += dctr;
            }
        }

        std::vector<double> rn(N), rn_s(N);
        for(int n = 0; n < N; n++) {
            const SampleRec &sr = samps[idx_list[n]];
            const Vec3<double> ap = pk.eval_accel_at_ctr(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
            const double rx = ap[0] - sr.acc[0], ry = ap[1] - sr.acc[1], rz = ap[2] - sr.acc[2];
            rn[n] = sqrt(rx*rx + ry*ry + rz*rz);
            rn_s[n] = rn[n];
        }
        std::sort(rn_s.begin(), rn_s.end());
        const double delta = std::max(1.345 * rn_s[N / 2], 1.0e-12 * a_scale);
        for(int n = 0; n < N; n++) {
            w[n] = (rn[n] <= delta) ? 1.0 : (delta / std::max(rn[n], 1.0e-30));
        }
    }

    for(int k = 0; k < DO_N_KNOTS; k++) {pk.g_knots[k] = std::max(0.0, c[k]);}
    /* Fit inner radial force slope gamma in [0, 1] from inner two knots (0=Hernquist r^-1 cusp, 1=Plummer core; P0-1) */
    double ig = 1.0;
    if(pk.g_knots[0] > 0.0 && pk.g_knots[1] > 0.0 && pk.log_r[1] > pk.log_r[0]) {
        ig = (log(pk.g_knots[1]) - log(pk.g_knots[0])) / (pk.log_r[1] - pk.log_r[0]);
        ig = std::max(0.0, std::min(1.0, ig));
    }
    pk.inner_gamma = ig;
    pk.T0[0][0] = c[DO_N_KNOTS + 0];
    pk.T0[1][1] = c[DO_N_KNOTS + 1];
    pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
    pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
    pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
    pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

    std::vector<double> rels(N);
    for(int n = 0; n < N; n++) {
        const SampleRec &sr = samps[idx_list[n]];
        const Vec3<double> ap = pk.eval_accel_at_ctr(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
        const double rx = ap[0] - sr.acc[0], ry = ap[1] - sr.acc[1], rz = ap[2] - sr.acc[2];
        rels[n] = sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, 1.0e-30);
    }
    std::sort(rels.begin(), rels.end());
    pk.med_rel_res = rels[N / 2];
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
    Vec3<double> x0;
    Vec3<double> v0;
    Vec3<double> a0_exact;
    Vec3<double> x_end;
    Vec3<double> v_end;
};

struct ClosingKeyBin
{
    ParticleKey key;
    int         native_bin;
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
static bool                       g_closing_use_key_lookup = false;
static std::vector<unsigned char> g_closing_mask;
static std::vector<int>           g_closing_native_bin;
static std::vector<int>           g_closing_pidx;
static std::vector<ClosingKeyBin> g_closing_kb_loc;
static std::vector<ClosingKeyBin> g_closing_kb_glob;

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
static double    g_time_fit = 0.0;
static double    g_time_sub = 0.0;

/* Persistent bounded device pools with pinned host staging (zero per-window allocs, zero global cudaDeviceSynchronize!). */
using DOExecSpace = Kokkos::DefaultExecutionSpace;
static Kokkos::View<LearnedPeak*, DOExecSpace>                                       g_do_dev_peaks;
static Kokkos::View<LearnedPeak*, GIZMO_KOKKOS_PINNED_HOST_SPACE>                    g_do_h_peaks;
static Kokkos::View<double[2][32][3], Kokkos::LayoutRight, DOExecSpace>              g_do_dev_sched;
static Kokkos::View<double[2][32][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_do_h_sched;
static bool                                                                          g_do_sched_inited = false;
static Kokkos::View<double*[9], Kokkos::LayoutRight, DOExecSpace>                    g_do_dev_in;
static Kokkos::View<double*[9], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_do_h_in;
static Kokkos::View<int*[3], Kokkos::LayoutRight, DOExecSpace>                       g_do_dev_meta;
static Kokkos::View<int*[3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>    g_do_h_meta;
static Kokkos::View<double*[6], Kokkos::LayoutRight, DOExecSpace>                    g_do_dev_out;
static Kokkos::View<double*[6], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE> g_do_h_out;
static int                                                                           g_do_dev_cap = 0;

#ifdef ML_NEURAL_POTENTIAL
/* MPI-consistent multi-peak neural residual state (all ranks hold identical g_active_neural[k]
 * and collective g_use_neural_pk[k] broadcast from owner rank k % NTask BEFORE promotion). */
static MLNeuralPotential g_active_neural[DO_MAX_PEAKS];
static int               g_use_neural_pk[DO_MAX_PEAKS] = {0};
static long long         g_neural_win_count = 0;
static long long         g_neural_last_enq_win[DO_MAX_PEAKS] = {
    -1000,-1000,-1000,-1000,-1000,-1000,-1000,-1000,
    -1000,-1000,-1000,-1000,-1000,-1000,-1000,-1000
};
static int               g_neural_init_tries[DO_MAX_PEAKS] = {0};
static int               g_neural_oor_streak[DO_MAX_PEAKS] = {0};
static Kokkos::View<MLNeuralPotential*, DOExecSpace>                                 g_do_dev_nn;
static Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>              g_do_h_nn;
static Kokkos::View<int*, DOExecSpace>                                               g_do_dev_use_nn;
static Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>                            g_do_h_use_nn;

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
        g_do_dev_sched = Kokkos::View<double[2][32][3], Kokkos::LayoutRight, DOExecSpace>("ml_do_sched");
        g_do_h_sched   = Kokkos::View<double[2][32][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_sched");
        g_do_sched_inited = true;
    }
    const int need_pk = std::max(n_peaks, DO_MAX_PEAKS);
    if((int)g_do_dev_peaks.extent(0) < need_pk) {
        g_do_dev_peaks = Kokkos::View<LearnedPeak*, DOExecSpace>("ml_do_peaks", need_pk);
        g_do_h_peaks   = Kokkos::View<LearnedPeak*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_peaks", need_pk);
#ifdef ML_NEURAL_POTENTIAL
        g_do_dev_nn     = Kokkos::View<MLNeuralPotential*, DOExecSpace>("ml_do_nn", need_pk);
        g_do_h_nn       = Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_nn", need_pk);
        g_do_dev_use_nn = Kokkos::View<int*, DOExecSpace>("ml_do_use_nn", need_pk);
        g_do_h_use_nn   = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_use_nn", need_pk);
#endif
    }
    if(n_mem > g_do_dev_cap) {
        const int new_cap = std::max(n_mem, std::max(1024, 2 * g_do_dev_cap));
        g_do_dev_in   = Kokkos::View<double*[9], Kokkos::LayoutRight, DOExecSpace>("ml_do_in", new_cap);
        g_do_h_in     = Kokkos::View<double*[9], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_in", new_cap);
        g_do_dev_meta = Kokkos::View<int*[3], Kokkos::LayoutRight, DOExecSpace>("ml_do_meta", new_cap);
        g_do_h_meta   = Kokkos::View<int*[3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_meta", new_cap);
        g_do_dev_out  = Kokkos::View<double*[6], Kokkos::LayoutRight, DOExecSpace>("ml_do_out", new_cap);
        g_do_h_out    = Kokkos::View<double*[6], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>("ml_do_h_out", new_cap);
        g_do_dev_cap  = new_cap;
    }
}

static inline Vec3<double> eval_peak_accel_host(int pk_id, const Vec3<double> &x, const Vec3<double> &c_now)
{
    Vec3<double> a = g_peaks[pk_id].eval_accel_at_ctr(x, c_now);
#ifdef ML_NEURAL_POTENTIAL
    if(pk_id >= 0 && pk_id < DO_MAX_PEAKS && g_use_neural_pk[pk_id]) {
        double dax = 0.0, day = 0.0, daz = 0.0;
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
        g_active_neural[pk_id].eval_accel_dev(x[0], x[1], x[2], c_now[0], c_now[1], c_now[2],
                                              wx, wy, wz, bx, by, bz, dax, day, daz);
        a[0] += dax; a[1] += day; a[2] += daz;
    }
#endif
    return a;
}

/* Symplectic KDK sub-integration across [ti_a, ti_b] using undilated drift/kick factors.
 * Under ComovingIntegrationOn, evaluates native per-substep drift/kick integrals over actual
 * substep integer ticks so the a(t) factor between kick and drift is exact. */
static void sub_integrate_member_ticks(const MemberEntry &me, integertime ti_a, integertime ti_b,
                                       Vec3<double> &x_out, Vec3<double> &v_out)
{
    Vec3<double> x = me.x0;
    Vec3<double> v = me.v0;
    if(ti_b <= ti_a) {x_out = x; v_out = v; return;}

    if(me.peak_id >= 0 && me.peak_id < (int)g_peaks.size()) {
        const LearnedPeak &pk = g_peaks[me.peak_id];
        const int n_sub = me.n_sub;
        Vec3<double> c_now = pk.ctr;
        Vec3<double> vc_now = pk.v_ctr;
        Vec3<double> a = eval_peak_accel_host(me.peak_id, x, c_now);
        if(All.ComovingIntegrationOn) {
            const integertime dti_tot = ti_b - ti_a;
            for(int s = 0; s < n_sub; s++) {
                const integertime t0 = ti_a + (dti_tot * (integertime)s) / (integertime)n_sub;
                const integertime t1 = ti_a + (dti_tot * (integertime)(s + 1)) / (integertime)n_sub;
                const integertime tm = t0 + (t1 - t0) / 2;
                const double dk0 = get_gravkick_factor(t0, tm, -1, 0);
                const double dd  = get_drift_factor_undilated(t0, t1);
                const double dk1 = get_gravkick_factor(tm, t1, -1, 0);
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
            for(int s = 0; s < n_sub; s++) {
                v += a * (0.5 * dt_s_k);
                x += v * dt_s_d;
                vc_now += pk.a0 * (0.5 * dt_s_k);
                c_now  += vc_now * dt_s_d;
                vc_now += pk.a0 * (0.5 * dt_s_k);
                a = eval_peak_accel_host(me.peak_id, x, c_now);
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

static void discover_peaks_rank0(const std::vector<SampleRec> &all_samps, std::vector<LearnedPeak> &peaks_out)
{
    peaks_out.clear();
    const int n_tot_samps = (int)all_samps.size();
    if(n_tot_samps < DO_MIN_PEAK_SAMPS) {return;}

    std::vector<int> order(n_tot_samps);
    for(int i = 0; i < n_tot_samps; i++) {order[i] = i;}
    std::sort(order.begin(), order.end(), [&](int a, int b) {return all_samps[a].anorm > all_samps[b].anorm;});

    std::vector<unsigned char> claimed(n_tot_samps, 0);

    for(int pk_try = 0; pk_try < DO_MAX_PEAKS; pk_try++) {
        int seed = -1;
        for(int idx : order) {
            if(claimed[idx] || !all_samps[idx].is_deep) {continue;}
            const Vec3<double> sp{all_samps[idx].pos[0], all_samps[idx].pos[1], all_samps[idx].pos[2]};
            bool inside_prev_core = false;
            for(const auto &prev : peaks_out) {
                const double d_pk = do_min_image(sp, prev.ctr).norm();
                if(d_pk <= prev.r_max) {
                    const double r_iso = 0.15 * d_pk;
                    int n_nb = 0;
                    for(int j = 0; j < n_tot_samps; j++) {
                        if(claimed[j]) {continue;}
                        const Vec3<double> pj{all_samps[j].pos[0], all_samps[j].pos[1], all_samps[j].pos[2]};
                        if(do_min_image(pj, sp).norm() <= r_iso) {
                            n_nb++;
                            if(n_nb >= DO_MIN_PEAK_SAMPS) {break;}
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

        Vec3<double> ctr{all_samps[seed].pos[0], all_samps[seed].pos[1], all_samps[seed].pos[2]};
        std::vector<double> dists;
        dists.reserve(n_tot_samps);
        for(int i = 0; i < n_tot_samps; i++) {
            if(claimed[i]) {continue;}
            dists.push_back(do_min_image(Vec3<double>{all_samps[i].pos[0], all_samps[i].pos[1], all_samps[i].pos[2]}, ctr).norm());
        }
        if((int)dists.size() < DO_MIN_PEAK_SAMPS) {break;}
        std::sort(dists.begin(), dists.end());
        double r_core = std::max(dists[std::min((int)dists.size() - 1, 23)], 1.0e-6);

        double r_cap_pre = 1.0e300;
        for(const auto &prev : peaks_out) {
            const double d_pk = do_min_image(ctr, prev.ctr).norm();
            if(0.45 * d_pk < r_cap_pre) {r_cap_pre = 0.45 * d_pk;}
        }

        double r_sh = std::min(3.0 * r_core, r_cap_pre);
        for(int it = 0; it < 5; it++) {
            std::vector<double> sx, sy, sz;
            for(int i = 0; i < n_tot_samps; i++) {
                if(claimed[i]) {continue;}
                const Vec3<double> p{all_samps[i].pos[0], all_samps[i].pos[1], all_samps[i].pos[2]};
                const Vec3<double> d = do_min_image(p, ctr);
                if(d.norm() <= r_sh) {
                    sx.push_back(d[0]); sy.push_back(d[1]); sz.push_back(d[2]);
                }
            }
            if((int)sx.size() < DO_MIN_PEAK_SAMPS) {break;}
            std::sort(sx.begin(), sx.end());
            std::sort(sy.begin(), sy.end());
            std::sort(sz.begin(), sz.end());
            const int mid = (int)sx.size() / 2;
            ctr += Vec3<double>{sx[mid], sy[mid], sz[mid]};
            r_sh *= 0.65;
        }

        double r_cap = 1.0e300;
        for(const auto &prev : peaks_out) {
            const double d_pk = do_min_image(ctr, prev.ctr).norm();
            if(0.45 * d_pk < r_cap) {r_cap = 0.45 * d_pk;}
        }

        std::vector<std::pair<double, int>> cands;
        for(int i = 0; i < n_tot_samps; i++) {
            if(claimed[i]) {continue;}
            const double r = do_min_image(Vec3<double>{all_samps[i].pos[0], all_samps[i].pos[1], all_samps[i].pos[2]}, ctr).norm();
            if(r <= r_cap) {cands.push_back({r, i});}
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

        std::vector<int> pk_idx;
        pk_idx.reserve(n_take);
        std::vector<double> vx, vy, vz;
        vx.reserve(n_take); vy.reserve(n_take); vz.reserve(n_take);
        /* Compute bulk external acceleration a_com via symmetric 10%-trimmed component mean.
         * Parity (x -> -x) cancels internal central gravity regardless of species mass differences;
         * raw mass-weighting on active-rung samples was tested & ruled out on multi-mass zooms
         * (5x heavier outer DM shell particles skew a_com away from inner bulge stars). */
        std::vector<double> ax, ay, az;
        ax.reserve(n_take); ay.reserve(n_take); az.reserve(n_take);
        for(int k = 0; k < n_take; k++) {
            const int id = cands[k].second;
            pk_idx.push_back(id);
            vx.push_back(all_samps[id].vel[0]);
            vy.push_back(all_samps[id].vel[1]);
            vz.push_back(all_samps[id].vel[2]);
            ax.push_back(all_samps[id].acc[0]);
            ay.push_back(all_samps[id].acc[1]);
            az.push_back(all_samps[id].acc[2]);
        }
        std::sort(vx.begin(), vx.end()); std::sort(vy.begin(), vy.end()); std::sort(vz.begin(), vz.end());
        std::sort(ax.begin(), ax.end()); std::sort(ay.begin(), ay.end()); std::sort(az.begin(), az.end());
        const Vec3<double> v_ctr{vx[n_take / 2], vy[n_take / 2], vz[n_take / 2]};
        const int trim = n_take / 10;
        double sx_a = 0.0, sy_a = 0.0, sz_a = 0.0;
        const int n_keep = std::max(1, n_take - 2 * trim);
        for(int k = trim; k < n_take - trim; k++) {
            sx_a += ax[k]; sy_a += ay[k]; sz_a += az[k];
        }
        const Vec3<double> a_com{sx_a / (double)n_keep, sy_a / (double)n_keep, sz_a / (double)n_keep};

        const double r_min = std::max(cands[std::min(n_take - 1, 4)].first, 1.0e-5);
        const double r_max = std::max(cands[n_take - 1].first * 1.15, r_min * 2.0);

        LearnedPeak pk;
        if(fit_peak_potential(all_samps, pk_idx, ctr, v_ctr, a_com, r_min, r_max, pk)) {
            std::vector<int> claimed_now;
            claimed_now.reserve(pk_idx.size());
            int n_deep_in_pk = 0;
            int n_deep_claimed = 0;
            for(int id : pk_idx) {
                const SampleRec &sr = all_samps[id];
                if(sr.is_deep) {n_deep_in_pk++;}
                const Vec3<double> ap = pk.eval_accel_at_ctr(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, pk.ctr);
                const double rx = ap[0] - sr.acc[0], ry = ap[1] - sr.acc[1], rz = ap[2] - sr.acc[2];
                const double rel = sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, 1.0e-30);
                if(rel <= DO_PEAK_REL_MAX) {
                    claimed_now.push_back(id);
                    if(sr.is_deep) {n_deep_claimed++;}
                }
            }
            const int min_deep_req = std::max(DO_MIN_DEEP_PARTS, (n_deep_in_pk + 1) / 2);
            if((int)claimed_now.size() >= DO_MIN_PEAK_SAMPS && n_deep_in_pk >= DO_MIN_DEEP_PARTS && n_deep_claimed >= min_deep_req) {
                for(int id : claimed_now) {claimed[id] = 1;}
                peaks_out.push_back(pk);
            } else {
                claimed[seed] = 1;
            }
        } else {
            for(int k = 0; k < std::min(n_take, DO_MIN_PEAK_SAMPS); k++) {claimed[cands[k].second] = 1;}
        }
    }
}

} /* anonymous namespace */

void ml_deep_orbit_prepare_step(double dt_displacement)
{
    const bool had_close = g_closing_this_step;
    const bool close_used_keys = g_closing_use_key_lookup;
    g_closing_this_step = false;
    g_closing_use_key_lookup = false;
    g_opening_this_step = false;
    struct ClosingCleanupGuard {
        bool active;
        ~ClosingCleanupGuard() {
            if(active) {
                clear_closing_sparse();
                g_closing_kb_loc.clear();
                g_closing_kb_glob.clear();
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
            const int b_hi = std::min(max_act_b, std::min(min_gas, min_all + DO_MAX_JUMP_BINS));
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
            } else if(do_is_eligible(i)) {
                const ParticleKey pk = make_pkey(i);
                auto it = std::lower_bound(g_closing_kb_glob.begin(), g_closing_kb_glob.end(), pk,
                                           [](const ClosingKeyBin &a, const ParticleKey &k){ return a.key < k; });
                if(it != g_closing_kb_glob.end() && it->key == pk && it->native_bin > 0) {
                    return it->native_bin;
                }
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

    long long loc_census[2 * TIMEBINS] = {0};
    const int n_act = (int)ActiveParticleList.size();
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

    int best_b = 0;
    long long cum = 0;
    for(int b = min_coll; b <= max_act_b; b++) {
        if(b > min_other) {break;}
        const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(b);
        if(cand_step > ti_horizon) {break;}
        if(b - min_coll >= DO_MIN_JUMP_BINS && b - min_coll <= DO_MAX_JUMP_BINS &&
           TimeBinActive[b] && cum >= DO_MIN_DEEP_PARTS && (double)cum <= DO_MAX_DEEP_FRAC * (double)tot_coll) {
            best_b = b;
        }
        cum += glob_coll[b];
    }
    if(best_b <= 0) {g_time_fit += timediff(t0, my_second()); return;}

    /* 2. Collect local deep-rung eligible particles (effective_bin < best_b) and, when deep count
     * is modest (< DO_SHELL_SUPP_TGT), also active bin==best_b shell particles to stabilize the fit. */
    std::vector<int> deep_idx;
    std::vector<int> shell_idx;
    for(int ii = 0; ii < n_act; ii++) {
        const int i = ActiveParticleList[ii];
        if(!TimeBinActive[P[i].TimeBin]) {continue;}
        const int eb = effective_bin(i);
        if(eb > best_b) {continue;}
        if(!do_is_eligible(i)) {continue;}
        if(eb < best_b) {deep_idx.push_back(i);}
        else {shell_idx.push_back(i);}
    }

    /* 3. Rank-proportional sample quota -> Gatherv to rank 0 -> fit once on rank 0 -> Bcast <= 16 peaks! */
    long long n_loc_pair[2] = {(long long)deep_idx.size(), (long long)shell_idx.size()};
    long long n_glob_pair[2] = {0, 0};
    MPI_Allreduce(n_loc_pair, n_glob_pair, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const long long n_loc = n_loc_pair[0], n_glob = n_glob_pair[0];
    const long long n_shell_loc = n_loc_pair[1], n_shell_glob = n_glob_pair[1];
    if(n_glob < DO_MIN_DEEP_PARTS || (n_glob + n_shell_glob) < DO_MIN_PEAK_SAMPS) {
        g_time_fit += timediff(t0, my_second());
        return;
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
            sr.is_deep = 1;
            if(std::isfinite(sr.anorm) && sr.anorm > 0.0) {loc_samps.push_back(sr);}
        }
    }
    if(n_glob < DO_SHELL_SUPP_TGT && n_shell_loc > 0 && n_shell_glob > 0) {
        const long long need_glob = std::min((long long)DO_SHELL_SUPP_TGT - n_glob, n_shell_glob);
        int squota = (int)((need_glob * n_shell_loc + n_shell_glob - 1) / n_shell_glob);
        if(squota < 1) {squota = 1;}
        const int stake = (int)std::min(n_shell_loc, (long long)squota);
        /* Pick the highest-acceleration bin==best_b shell particles (closest to the deep cores) */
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

    g_peaks.clear();
    int n_peaks = 0;
    if(ThisTask == 0) {
        discover_peaks_rank0(all_samps, g_peaks);
        n_peaks = (int)g_peaks.size();
    }
    MPI_Bcast(&n_peaks, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(n_peaks <= 0) {g_time_fit += timediff(t0, my_second()); return;}
    if(ThisTask != 0) {g_peaks.resize(n_peaks);}
    MPI_Bcast(g_peaks.data(), n_peaks * (int)sizeof(LearnedPeak), MPI_BYTE, 0, MPI_COMM_WORLD);

#ifdef ML_NEURAL_POTENTIAL
    /* MPI-consistent multi-peak residual neural potential sync, global validation, and idle-GPU
     * task enqueueing (fixes Codex P0-1/P0-6 + Claude P0-2):
     *   - Peak k (0..n_peaks-1) is owned by rank (k % NTask).
     *   - Owner polls its published slot k and broadcasts the exact MLNeuralPotential to all ranks.
     *   - Rank 0 validates (a_spline + da_NN) vs a_spline on the globally gathered all_samps
     *     (full-peak RMS AND inner-cusp band r < 0.25*r_max) and broadcasts g_use_neural_pk[0..K-1].
     *   - When peak k needs retraining, rank 0 sends <= 256 normalized residual samples to owner
     *     rank (k % NTask), which calls ml_engine_enqueue_train_task() (dispatched strictly in
     *     verified host-bound idle-GPU phases in run.cc, ZERO GPU launch here!). */
    {
        g_neural_win_count++;
        const int n_slots = std::min(n_peaks, std::min(DO_MAX_PEAKS, ML_ENGINE_MAX_SLOTS));
        for(int k = 0; k < DO_MAX_PEAKS; k++) {g_use_neural_pk[k] = 0;}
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
        for(int k = 0; k < n_slots; k++) {
            const int owner = k % NTask;
            if(ThisTask == owner) {
                ml_engine_poll_and_publish();
                MLNeuralPotential tmp{};
                if(!ml_engine_get_active_model_host(k, tmp)) {tmp.valid = 0;}
                g_active_neural[k] = tmp;
            }
            MPI_Bcast(&g_active_neural[k], (int)sizeof(MLNeuralPotential), MPI_BYTE, owner, MPI_COMM_WORLD);
        }

        int need_train[DO_MAX_PEAKS] = {0};
        int train_warm[DO_MAX_PEAKS] = {0};
        double train_rscale[DO_MAX_PEAKS] = {0.0};
        double train_ascale[DO_MAX_PEAKS] = {0.0};
        std::vector<MLForceSample> train_samps[DO_MAX_PEAKS];

        if(ThisTask == 0) {
            for(int k = 0; k < n_slots; k++) {
                const LearnedPeak &pk = g_peaks[k];
                const MLNeuralPotential &nn = g_active_neural[k];
                const bool has_pub = (nn.valid != 0);
                const double ctr_drift = has_pub
                    ? do_min_image(Vec3<double>{nn.ctr[0], nn.ctr[1], nn.ctr[2]}, pk.ctr).norm()
                    : 1.0e30;
                const bool cand_ok = has_pub && (ctr_drift < 0.25 * pk.r_max);

                std::vector<int> pk_idx;
                const double r_cut = 1.2 * pk.r_max;
                for(int s = 0; s < (int)all_samps.size(); s++) {
                    const Vec3<double> sp{all_samps[s].pos[0], all_samps[s].pos[1], all_samps[s].pos[2]};
                    if(do_min_image(sp, pk.ctr).norm() <= r_cut) {pk_idx.push_back(s);}
                }

                if(cand_ok && (int)pk_idx.size() >= 32) {
                    const double r_in_cut2 = (0.25 * pk.r_max) * (0.25 * pk.r_max);
                    double err2_spl = 0.0, err2_hyb = 0.0;
                    double err2_spl_in = 0.0, err2_hyb_in = 0.0;
                    int n_chk = 0, n_chk_in = 0;
                    /* Uniform coverage across ALL ranks in all_samps (Codex v10 P1-3) */
                    const int n_pk = (int)pk_idx.size();
                    const int n_take = std::min(n_pk, 256);
                    for(int u = 0; u < n_take; u++) {
                        const int j = (int)(((long long)u * n_pk) / n_take);
                        const SampleRec &sr = all_samps[pk_idx[j]];
                        double asx = 0.0, asy = 0.0, asz = 0.0;
                        pk.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2],
                                          pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                          wx, wy, wz, bx, by, bz, asx, asy, asz);
                        double dax = 0.0, day = 0.0, daz = 0.0;
                        nn.eval_accel_dev(sr.pos[0], sr.pos[1], sr.pos[2],
                                          pk.ctr[0], pk.ctr[1], pk.ctr[2],
                                          wx, wy, wz, bx, by, bz, dax, day, daz);
                        const double ex_s = sr.acc[0] - asx, ey_s = sr.acc[1] - asy, ez_s = sr.acc[2] - asz;
                        const double ex_h = ex_s - dax, ey_h = ey_s - day, ez_h = ez_s - daz;
                        const double e2s = ex_s*ex_s + ey_s*ey_s + ez_s*ez_s;
                        const double e2h = ex_h*ex_h + ey_h*ey_h + ez_h*ez_h;
                        err2_spl += e2s; err2_hyb += e2h; n_chk++;
                        const Vec3<double> sp{sr.pos[0], sr.pos[1], sr.pos[2]};
                        if(do_min_image(sp, pk.ctr).norm_sq() < r_in_cut2) {
                            err2_spl_in += e2s; err2_hyb_in += e2h; n_chk_in++;
                        }
                    }
                    const bool inner_ok = (n_chk_in >= 4) && (err2_hyb_in <= 1.02 * err2_spl_in);
                    if(n_chk >= 16 && std::isfinite(err2_hyb) && err2_hyb < 0.98 * err2_spl && inner_ok) {
                        g_use_neural_pk[k] = 1;
                    }
                }

                const double r_ref = has_pub ? std::max(pk.r_max, nn.r_scale) : std::max(pk.r_max, 1.0e-30);
                const long long wins_since = g_neural_win_count - g_neural_last_enq_win[k];
                bool want = false;
                if(cand_ok) {
                    g_neural_oor_streak[k] = 0;
                    want = (wins_since >= 64) && ((ctr_drift > 0.15 * r_ref) || !g_use_neural_pk[k] || (wins_since >= 256));
                } else if(has_pub) {
                    g_neural_oor_streak[k]++;
                    want = (g_neural_oor_streak[k] >= 16) && (wins_since >= 64);
                } else {
                    g_neural_oor_streak[k] = 0;
                    want = (g_neural_init_tries[k] < 6) || (wins_since >= 32);
                }

                if(want && (int)pk_idx.size() >= 32) {
                    const int n_pk = (int)pk_idx.size();
                    const int n_take = std::min(n_pk, 256);
                    const double inv_r = 1.0 / std::max(pk.r_max, 1.0e-30);
                    double res_rms2 = 0.0;
                    auto &sbuf = train_samps[k];
                    /* Spatially stratified 1-in-5 holdout across ALL MPI ranks (Claude v10 A1-5:
                     * prevents the last-20% holdout from falling onto a single spatial rank domain!). */
                    std::vector<MLForceSample> s_tr, s_ho;
                    s_tr.reserve(n_take);
                    s_ho.reserve(n_take / 4 + 4);
                    for(int u = 0; u < n_take; u++) {
                        const int j = (int)(((long long)u * n_pk) / n_take);
                        const SampleRec &sr = all_samps[pk_idx[j]];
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
                        if((u % 5) == 2) {s_ho.push_back(fs);} else {s_tr.push_back(fs);}
                    }
                    sbuf.reserve(s_tr.size() + s_ho.size());
                    sbuf.insert(sbuf.end(), s_tr.begin(), s_tr.end());
                    sbuf.insert(sbuf.end(), s_ho.begin(), s_ho.end());
                    if((int)sbuf.size() >= 32) {
                        const double res_scale = std::max(std::sqrt(res_rms2 / (double)sbuf.size()),
                                                          0.02 * std::max(pk.a_scale, 1.0e-30));
                        const double inv_res = 1.0 / res_scale;
                        for(auto &fs : sbuf) {
                            fs.a_target[0] *= inv_res; fs.a_target[1] *= inv_res; fs.a_target[2] *= inv_res;
                        }
                        need_train[k] = (int)sbuf.size();
                        train_warm[k] = cand_ok ? 1 : 0;
                        train_rscale[k] = pk.r_max;
                        train_ascale[k] = res_scale;
                        g_neural_last_enq_win[k] = g_neural_win_count;
                        if(!has_pub) {g_neural_init_tries[k]++;}
                    }
                }
            }
        }
        MPI_Bcast(g_use_neural_pk, n_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(need_train,      n_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_warm,      n_slots, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_rscale,    n_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(train_ascale,    n_slots, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        /* Ship compact residual sample batch to owner rank (k % NTask) and enqueue for idle-GPU dispatch */
        for(int k = 0; k < n_slots; k++) {
            const int ns = need_train[k];
            if(ns <= 0) {continue;}
            const int owner = k % NTask;
            const double c0[3] = {g_peaks[k].ctr[0], g_peaks[k].ctr[1], g_peaks[k].ctr[2]};
            const double vc0[3] = {g_peaks[k].v_ctr[0], g_peaks[k].v_ctr[1], g_peaks[k].v_ctr[2]};
            const double zero_a0[3] = {0.0, 0.0, 0.0};
            const int n_steps_train = train_warm[k] ? 30 : 60;
            if(owner == 0) {
                if(ThisTask == 0) {
                    ml_engine_enqueue_train_task(k, train_samps[k].data(), ns,
                                                 c0, vc0, zero_a0, train_rscale[k], train_ascale[k],
                                                 n_steps_train, 0.012, 0.75, train_warm[k] != 0);
                }
            } else {
                if(ThisTask == 0) {
                    MPI_Send(train_samps[k].data(), ns * (int)sizeof(MLForceSample), MPI_BYTE, owner, 9100 + k, MPI_COMM_WORLD);
                } else if(ThisTask == owner) {
                    std::vector<MLForceSample> rbuf(ns);
                    MPI_Recv(rbuf.data(), ns * (int)sizeof(MLForceSample), MPI_BYTE, 0, 9100 + k, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    ml_engine_enqueue_train_task(k, rbuf.data(), ns,
                                                 c0, vc0, zero_a0, train_rscale[k], train_ascale[k],
                                                 n_steps_train, 0.012, 0.75, train_warm[k] != 0);
                }
            }
        }
    }
#endif

    /* Pairwise peak encounter-time OOD guard using rank-independent undilated clock */
    if(g_peaks.size() >= 2) {
        double min_tau_enc = 1.0e300;
        for(size_t j = 0; j < g_peaks.size(); j++) {
            for(size_t k = j + 1; k < g_peaks.size(); k++) {
                const Vec3<double> djk = do_min_image(g_peaks[j].ctr, g_peaks[k].ctr);
                const Vec3<double> vjk = g_peaks[j].v_ctr - g_peaks[k].v_ctr;
                const double dist = djk.norm();
                const double vrel = vjk.norm();
                if(vrel > 1.0e-12) {
                    const double tau = dist / vrel;
                    if(tau < min_tau_enc) {min_tau_enc = tau;}
                }
            }
        }
        while(best_b - min_coll >= DO_MIN_JUMP_BINS) {
            const integertime cand_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
            const double dt_win = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + cand_step);
            if(dt_win <= 0.25 * min_tau_enc) {break;}
            best_b--;
            while(best_b - min_coll >= DO_MIN_JUMP_BINS && !TimeBinActive[best_b]) {best_b--;}
        }
        if(best_b - min_coll < DO_MIN_JUMP_BINS || !TimeBinActive[best_b]) {
            g_time_fit += timediff(t0, my_second());
            return;
        }
        const integertime final_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
        if(final_step > ti_horizon) {g_time_fit += timediff(t0, my_second()); return;}
        const double dt_win_chk = get_drift_factor_undilated(All.Ti_Current, All.Ti_Current + final_step);
        if(dt_win_chk > 0.25 * min_tau_enc) {g_time_fit += timediff(t0, my_second()); return;}
    }

    const integertime final_ti_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
    if(final_ti_step > ti_horizon) {g_time_fit += timediff(t0, my_second()); return;}

    clear_idx_to_slot_sparse();
    g_members.clear();
    g_members.reserve(deep_idx.size() + 256);
    if((int)g_idx_to_slot.size() < NumPart) {g_idx_to_slot.resize(NumPart, -1);}

    g_b_cut = best_b;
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
    if(native_bin <= 0 || native_bin >= g_b_cut) {return 0;}
    if(g_b_cut - native_bin > DO_MAX_JUMP_BINS) {return 0;}
    if(!do_is_eligible(i)) {return 0;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return 0;}

    /* Pre-promotion per-member admission (closes Claude P0-2 / Codex P0-2 without the v2_strict
     * 1-star shot-noise bottleneck): assign best peak and verify scaled residual BEFORE promoting.
     * Scaling by max(|a0|, 0.35 * a_scale) prevents central near-zero-|a0| or Poisson shot-noise
     * stars inside a validated peak from pinning the global timestep, while unmodeled clumps or
     * out-of-range particles stay on native KDK (zero frozen-acceleration stragglers!). */
    const Vec3<double> x0 = P[i].Pos;
    const Vec3<double> a0 = P[i].GravAccel;
    const double anorm = std::max(a0.norm(), 1.0e-30);
    int best_pk = -1;
    double best_rel = 1.0e300;
    double best_tol = DO_PEAK_REL_MAX;
    for(int k = 0; k < (int)g_peaks.size(); k++) {
        const double r = do_min_image(x0, g_peaks[k].ctr).norm();
        if(r > 1.5 * g_peaks[k].r_max) {continue;}
        Vec3<double> ap = g_peaks[k].eval_accel_at_ctr(x0, g_peaks[k].ctr);
#ifdef ML_NEURAL_POTENTIAL
        if(k < DO_MAX_PEAKS && g_use_neural_pk[k]) {
            double dax = 0.0, day = 0.0, daz = 0.0;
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
            g_active_neural[k].eval_accel_dev(x0[0], x0[1], x0[2],
                                              g_peaks[k].ctr[0], g_peaks[k].ctr[1], g_peaks[k].ctr[2],
                                              wx, wy, wz, bx, by, bz, dax, day, daz);
            ap[0] += dax; ap[1] += day; ap[2] += daz;
        }
#endif
        const double denom = std::max(anorm, 0.35 * g_peaks[k].a_scale);
        double rel = (ap - a0).norm() / denom;
        const double tol = (r <= 1.2 * g_peaks[k].r_max) ? 0.75 : DO_PEAK_REL_MAX;
        /* Inside the innermost 2*r_knots[0] of a validated peak, verify whether a bounded
         * center-jitter displacement (|dc| <= 2*r_knots[0]) along a_hat produces a nonzero,
         * aligned modeled force within 3x of |a0| (Codex P0-2: strictly rejects |a_model|==0,
         * unexplainable force reversals, and hard binaries while absorbing central Poisson jitter). */
        bool core_jitter_ok = false;
        if(rel > tol && r <= 2.0 * g_peaks[k].r_knots[0] && anorm > 1.0e-30) {
            const Vec3<double> a_hat = a0 * (1.0 / anorm);
            const double r0 = g_peaks[k].r_knots[0];
            const Vec3<double> c_ray = x0 + a_hat * r0;
            if(do_min_image(c_ray, g_peaks[k].ctr).norm() <= 2.0 * r0) {
                /* Evaluate the exact same force operator the integrator will use (Codex v10 P0-2). */
                const Vec3<double> ap_try = eval_peak_accel_host(k, x0, c_ray);
                const double ap_n = ap_try.norm();
                const double rel_try = (ap_try - a0).norm() / denom;
                if(rel_try < rel) {rel = rel_try;}
                if(ap_n >= 0.25 * g_peaks[k].a_scale &&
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
    if(best_pk < 0 || best_rel > best_tol) {return 0;}

    if(g_idx_to_slot[i] < 0) {
        MemberEntry me;
        me.pidx = i;
        me.key = make_pkey(i);
        me.native_bin = native_bin;
        me.peak_id = best_pk;
        const int db = g_b_cut - native_bin;
        me.n_sub = std::max(16, 2 * (1 << db));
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

bool ml_deep_orbit_is_closing_member(int i)
{
    if(!g_closing_this_step) {return false;}
    if(!g_closing_use_key_lookup) {
        if(i < 0 || i >= (int)g_closing_mask.size()) {return false;}
        return (g_closing_mask[i] != 0);
    }
    if(!do_is_eligible(i)) {return false;}
    const ParticleKey pk = make_pkey(i);
    auto it = std::lower_bound(g_closing_kb_glob.begin(), g_closing_kb_glob.end(), pk,
                               [](const ClosingKeyBin &a, const ParticleKey &k){ return a.key < k; });
    return (it != g_closing_kb_glob.end() && it->key == pk);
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

    if(n_mem > 0) {
        /* Precompute per-substep (dk0, dd, dk1) tables for n_sub in {16, 32} on host once.
         * Use host OpenMP for tiny cohorts (n_mem < 512) to avoid GPU launch/copy latency;
         * dispatch larger cohorts to Kokkos::DefaultExecutionSpace using persistent bounded pools! */
        const int n_peaks = (int)g_peaks.size();
        const int nsub_vals[2] = {16, 32};
        const integertime dti_tot = g_ti_close - g_ti_open;
        const double dd_tot = dt_drift;
        const double dk_tot = get_gravkick_factor(g_ti_open, g_ti_close, -1, 0);
        double sched_loc[2][32][3];
        for(int ti = 0; ti < 2; ti++) {
            const int ns = nsub_vals[ti];
            for(int s = 0; s < ns; s++) {
                if(All.ComovingIntegrationOn) {
                    const integertime ts0 = g_ti_open + (dti_tot * (integertime)s) / (integertime)ns;
                    const integertime ts1 = g_ti_open + (dti_tot * (integertime)(s + 1)) / (integertime)ns;
                    const integertime tsm = ts0 + (ts1 - ts0) / 2;
                    sched_loc[ti][s][0] = get_gravkick_factor(ts0, tsm, -1, 0);
                    sched_loc[ti][s][1] = get_drift_factor_undilated(ts0, ts1);
                    sched_loc[ti][s][2] = get_gravkick_factor(tsm, ts1, -1, 0);
                } else {
                    sched_loc[ti][s][0] = 0.5 * dk_tot / (double)ns;
                    sched_loc[ti][s][1] = dd_tot / (double)ns;
                    sched_loc[ti][s][2] = 0.5 * dk_tot / (double)ns;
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
        bool any_neural_active = false;
        for(int k = 0; k < std::min(n_peaks, DO_MAX_PEAKS); k++) {
            if(g_use_neural_pk[k]) {any_neural_active = true; break;}
        }
#endif

#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
        constexpr bool use_host_small_path = false;
#else
        const bool use_host_small_path = (n_mem < 512);
#endif
        if(use_host_small_path) {
            for(int m = 0; m < n_mem; m++) {
                MemberEntry &me = g_members[m];
                const int i = me.pidx;
                me.x0 = P[i].Pos;
                me.v0 = P[i].Vel;
                me.a0_exact = P[i].GravAccel;
                if(me.peak_id < 0 || me.peak_id >= n_peaks) {loc_strag++;}
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int m = 0; m < n_mem; m++) {
                MemberEntry &me = g_members[m];
                double x = me.x0[0], y = me.x0[1], z = me.x0[2];
                double vx = me.v0[0], vy = me.v0[1], vz = me.v0[2];
                const int pk_id = me.peak_id;
                const int ti = (me.n_sub > 16) ? 1 : 0;
                const int ns = nsub_vals[ti];
                if(pk_id >= 0 && pk_id < n_peaks) {
                    const LearnedPeak &pk = g_peaks[pk_id];
                    double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                    double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                    double ax = 0.0, ay = 0.0, az = 0.0;
                    pk.eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, ax, ay, az);
#ifdef ML_NEURAL_POTENTIAL
                    const bool use_nn = (pk_id < DO_MAX_PEAKS && g_use_neural_pk[pk_id] != 0);
                    if(use_nn) {
                        double dax = 0.0, day = 0.0, daz = 0.0;
                        g_active_neural[pk_id].eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, dax, day, daz);
                        ax += dax; ay += day; az += daz;
                    }
#endif
                    for(int s = 0; s < ns; s++) {
                        const double dk0 = sched_loc[ti][s][0];
                        const double dd  = sched_loc[ti][s][1];
                        const double dk1 = sched_loc[ti][s][2];
                        vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                        x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                        vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                        cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                        vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
                        pk.eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, ax, ay, az);
#ifdef ML_NEURAL_POTENTIAL
                        if(use_nn) {
                            double dax = 0.0, day = 0.0, daz = 0.0;
                            g_active_neural[pk_id].eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, dax, day, daz);
                            ax += dax; ay += day; az += daz;
                        }
#endif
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
            do_ensure_device_pools(n_peaks, n_mem);
            /* Instance-scoped async H2D/D2H on pinned host mirrors + single do_exec.fence() at end:
             * eliminates ALL 7 global cudaDeviceSynchronize() stalls on g_train_space (Claude v10 A0-2)! */
            DOExecSpace do_exec;
            for(int k = 0; k < n_peaks; k++) {g_do_h_peaks(k) = g_peaks[k];}
            Kokkos::deep_copy(do_exec,
                              Kokkos::subview(g_do_dev_peaks, Kokkos::make_pair(0, n_peaks)),
                              Kokkos::subview(g_do_h_peaks,   Kokkos::make_pair(0, n_peaks)));
            for(int ti = 0; ti < 2; ti++)
                for(int s = 0; s < nsub_vals[ti]; s++)
                    for(int q = 0; q < 3; q++)
                        g_do_h_sched(ti, s, q) = sched_loc[ti][s][q];
            Kokkos::deep_copy(do_exec, g_do_dev_sched, g_do_h_sched);

            for(int m = 0; m < n_mem; m++) {
                MemberEntry &me = g_members[m];
                const int i = me.pidx;
                me.x0 = P[i].Pos;
                me.v0 = P[i].Vel;
                me.a0_exact = P[i].GravAccel;
                if(me.peak_id < 0 || me.peak_id >= n_peaks) {loc_strag++;}
                g_do_h_in(m, 0) = me.x0[0]; g_do_h_in(m, 1) = me.x0[1]; g_do_h_in(m, 2) = me.x0[2];
                g_do_h_in(m, 3) = me.v0[0]; g_do_h_in(m, 4) = me.v0[1]; g_do_h_in(m, 5) = me.v0[2];
                g_do_h_in(m, 6) = me.a0_exact[0]; g_do_h_in(m, 7) = me.a0_exact[1]; g_do_h_in(m, 8) = me.a0_exact[2];
                const int sched_ti = (me.n_sub > 16) ? 1 : 0;
                g_do_h_meta(m, 0) = me.peak_id;
                g_do_h_meta(m, 1) = sched_ti;
                g_do_h_meta(m, 2) = nsub_vals[sched_ti];
            }
            auto rng = Kokkos::make_pair(0, n_mem);
            Kokkos::deep_copy(do_exec, Kokkos::subview(g_do_dev_in,   rng, Kokkos::ALL()), Kokkos::subview(g_do_h_in,   rng, Kokkos::ALL()));
            Kokkos::deep_copy(do_exec, Kokkos::subview(g_do_dev_meta, rng, Kokkos::ALL()), Kokkos::subview(g_do_h_meta, rng, Kokkos::ALL()));

            auto d_peaks = g_do_dev_peaks;
            auto d_sched = g_do_dev_sched;
            auto d_in    = g_do_dev_in;
            auto d_meta  = g_do_dev_meta;
            auto d_out   = g_do_dev_out;
#ifdef ML_NEURAL_POTENTIAL
            if(any_neural_active) {
                const int n_pk_copy = std::min(n_peaks, DO_MAX_PEAKS);
                for(int k = 0; k < n_pk_copy; k++) {
                    g_do_h_nn(k)     = g_active_neural[k];
                    g_do_h_use_nn(k) = g_use_neural_pk[k];
                }
                Kokkos::deep_copy(do_exec,
                                  Kokkos::subview(g_do_dev_nn,     Kokkos::make_pair(0, n_pk_copy)),
                                  Kokkos::subview(g_do_h_nn,       Kokkos::make_pair(0, n_pk_copy)));
                Kokkos::deep_copy(do_exec,
                                  Kokkos::subview(g_do_dev_use_nn, Kokkos::make_pair(0, n_pk_copy)),
                                  Kokkos::subview(g_do_h_use_nn,   Kokkos::make_pair(0, n_pk_copy)));
                auto d_nn     = g_do_dev_nn;
                auto d_use_nn = g_do_dev_use_nn;
                Kokkos::parallel_for("ml_deep_orbit_sub_integrate_hybrid",
                    Kokkos::RangePolicy<DOExecSpace>(do_exec, 0, n_mem),
                    KOKKOS_LAMBDA(const int m) {
                        double x = d_in(m, 0), y = d_in(m, 1), z = d_in(m, 2);
                        double vx = d_in(m, 3), vy = d_in(m, 4), vz = d_in(m, 5);
                        const int pk_id = d_meta(m, 0);
                        const int ti    = d_meta(m, 1);
                        const int ns    = d_meta(m, 2);
                        if(pk_id >= 0 && pk_id < n_peaks) {
                            const LearnedPeak &pk = d_peaks(pk_id);
                            double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                            double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                            const bool use_nn = (pk_id < n_pk_copy && d_use_nn(pk_id) != 0);
                            const MLNeuralPotential *nn_ptr = use_nn ? &d_nn(pk_id) : nullptr;
                            double ax = 0.0, ay = 0.0, az = 0.0;
                            /* Single-eval KDK loop + out-of-line neural call eliminates 2,832 B hoisted stack spill */
                            for(int s = 0; s <= ns; s++) {
                                pk.eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, ax, ay, az);
                                if(nn_ptr != nullptr) {
                                    double dax = 0.0, day = 0.0, daz = 0.0;
                                    do_eval_nn_accel_noinline(nn_ptr, x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, dax, day, daz);
                                    ax += dax; ay += day; az += daz;
                                }
                                if(s > 0) {
                                    const double dk1 = d_sched(ti, s - 1, 2);
                                    vx += ax * dk1; vy += ay * dk1; vz += az * dk1;
                                }
                                if(s < ns) {
                                    const double dk0 = d_sched(ti, s, 0);
                                    const double dd  = d_sched(ti, s, 1);
                                    const double dk1 = d_sched(ti, s, 2);
                                    vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                                    x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                                    vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                                    cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                                    vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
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
                Kokkos::RangePolicy<DOExecSpace>(do_exec, 0, n_mem),
                KOKKOS_LAMBDA(const int m) {
                    double x = d_in(m, 0), y = d_in(m, 1), z = d_in(m, 2);
                    double vx = d_in(m, 3), vy = d_in(m, 4), vz = d_in(m, 5);
                    const int pk_id = d_meta(m, 0);
                    const int ti    = d_meta(m, 1);
                    const int ns    = d_meta(m, 2);
                    if(pk_id >= 0 && pk_id < n_peaks) {
                        const LearnedPeak &pk = d_peaks(pk_id);
                        double cx = pk.ctr[0], cy = pk.ctr[1], cz = pk.ctr[2];
                        double vcx = pk.v_ctr[0], vcy = pk.v_ctr[1], vcz = pk.v_ctr[2];
                        double ax = 0.0, ay = 0.0, az = 0.0;
                        for(int s = 0; s <= ns; s++) {
                            pk.eval_accel_dev(x, y, z, cx, cy, cz, wx, wy, wz, bx, by, bz, ax, ay, az);
                            if(s > 0) {
                                const double dk1 = d_sched(ti, s - 1, 2);
                                vx += ax * dk1; vy += ay * dk1; vz += az * dk1;
                            }
                            if(s < ns) {
                                const double dk0 = d_sched(ti, s, 0);
                                const double dd  = d_sched(ti, s, 1);
                                const double dk1 = d_sched(ti, s, 2);
                                vx += ax * dk0; vy += ay * dk0; vz += az * dk0;
                                x  += vx * dd;  y  += vy * dd;  z  += vz * dd;
                                vcx += pk.a0[0] * dk0; vcy += pk.a0[1] * dk0; vcz += pk.a0[2] * dk0;
                                cx  += vcx * dd;       cy  += vcy * dd;       cz  += vcz * dd;
                                vcx += pk.a0[0] * dk1; vcy += pk.a0[1] * dk1; vcz += pk.a0[2] * dk1;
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
            Kokkos::deep_copy(do_exec, Kokkos::subview(g_do_h_out, rng, Kokkos::ALL()), Kokkos::subview(g_do_dev_out, rng, Kokkos::ALL()));
            do_exec.fence();
            for(int m = 0; m < n_mem; m++) {
                g_members[m].x_end = Vec3<double>{g_do_h_out(m, 0), g_do_h_out(m, 1), g_do_h_out(m, 2)};
                g_members[m].v_end = Vec3<double>{g_do_h_out(m, 3), g_do_h_out(m, 4), g_do_h_out(m, 5)};
            }
        }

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
        g_closing_kb_loc[m] = ClosingKeyBin{me.key, me.native_bin};
        g_carried_dp_idx[m] = i;
    }

    ghost_exchange_topology_stamp(&g_carried_dp_decomps, &g_carried_dp_rearranges);
    g_closing_this_step = true;
    g_closing_use_key_lookup = false;
    g_window_open = false;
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
    /* Called AFTER gizmo_full_drift_to(All.Ti_Current) and BEFORE domain_Decomposition():
     * P[i].Ti_current is already All.Ti_Current (zero double-drift!). Evaluate exact (x, v)
     * at All.Ti_Current and zero dt_step so the remaining step never applies a wrong kick. */
    const int n_mem = (int)g_members.size();
    if(All.Ti_Current > g_ti_open) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int m = 0; m < n_mem; m++) {
            const MemberEntry &me = g_members[m];
            const int i = me.pidx;
            Vec3<double> x_now, v_now;
            sub_integrate_member_ticks(me, g_ti_open, All.Ti_Current, x_now, v_now);
            P[i].Pos = x_now;
            P[i].Vel = v_now;
            P[i].Ti_current = All.Ti_Current;
            P[i].Ti_begstep = All.Ti_Current;
            P[i].dt_step = 0;
            P[i].dp = Vec3<double>{0.0, 0.0, 0.0};
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            P[i].time_since_last_treeforce = 1.0e30;
#endif
        }
    }
    g_stat_early_closes++;
    g_window_open = false;
    clear_idx_to_slot_sparse();
    g_members.clear();
    g_carried_dp_idx.clear();
    gpu_particles_arena_invalidate();
}

void ml_deep_orbit_after_domain_decomp(void)
{
    if(!g_closing_this_step) {return;}
    int loc_n = (int)g_closing_kb_loc.size();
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

    std::sort(g_closing_kb_glob.begin(), g_closing_kb_glob.end(),
              [](const ClosingKeyBin &a, const ClosingKeyBin &b){ return a.key < b.key; });
    g_closing_use_key_lookup = true;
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
            sub_integrate_member_ticks(me, g_ti_open, All.Ti_Current, x_now, v_now);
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

void ml_deep_orbit_release_device_pools(void)
{
    g_do_dev_peaks = Kokkos::View<LearnedPeak*, DOExecSpace>();
    g_do_h_peaks   = Kokkos::View<LearnedPeak*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_dev_sched = Kokkos::View<double[2][32][3], Kokkos::LayoutRight, DOExecSpace>();
    g_do_h_sched   = Kokkos::View<double[2][32][3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_dev_in    = Kokkos::View<double*[9], Kokkos::LayoutRight, DOExecSpace>();
    g_do_h_in      = Kokkos::View<double*[9], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_dev_meta  = Kokkos::View<int*[3], Kokkos::LayoutRight, DOExecSpace>();
    g_do_h_meta    = Kokkos::View<int*[3], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_dev_out   = Kokkos::View<double*[6], Kokkos::LayoutRight, DOExecSpace>();
    g_do_h_out     = Kokkos::View<double*[6], Kokkos::LayoutRight, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
#ifdef ML_NEURAL_POTENTIAL
    g_do_dev_nn     = Kokkos::View<MLNeuralPotential*, DOExecSpace>();
    g_do_h_nn       = Kokkos::View<MLNeuralPotential*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
    g_do_dev_use_nn = Kokkos::View<int*, DOExecSpace>();
    g_do_h_use_nn   = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE>();
#endif
    g_do_sched_inited = false;
    g_do_dev_cap = 0;
}

void ml_deep_orbit_finalize(void)
{
    ml_deep_orbit_release_device_pools();

    long long loc[5] = {g_stat_windows, g_stat_promoted_parts, g_stat_peaks_fit, g_stat_stragglers, g_stat_early_closes};
    long long glob[5] = {0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[2] = {g_time_fit, g_time_sub}, tmax[2] = {0.0, 0.0};
    MPI_Reduce(tloc, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        printf("ML_DEEP_ORBIT summary: windows=%lld avg_peaks=%.2f promoted_parts=%lld stragglers=%lld early_close=%lld maxrank_s(fit=%.2f sub=%.2f)\n",
               g_stat_windows, (double)g_stat_peaks_fit / std::max(g_stat_windows, 1LL),
               glob[1], glob[3], g_stat_early_closes, tmax[0], tmax[1]);
        fflush(stdout);
    }
}

#else

void ml_deep_orbit_prepare_step(double) {}
int  ml_deep_orbit_maybe_promote_bin(int, int) { return 0; }
bool ml_deep_orbit_is_opening_member(int) { return false; }
bool ml_deep_orbit_is_closing_member(int) { return false; }
bool ml_deep_orbit_is_window_open(void) { return false; }
bool ml_deep_orbit_is_inflight_member(int) { return false; }
void ml_deep_orbit_open_windows(void) {}
void ml_deep_orbit_close_due_windows(void) {}
void ml_deep_orbit_on_tree_step(int) {}
void ml_deep_orbit_before_domain_decomp(void) {}
void ml_deep_orbit_after_domain_decomp(void) {}
void ml_deep_orbit_snapshot_begin(void) {}
void ml_deep_orbit_snapshot_end(void) {}
void ml_deep_orbit_release_device_pools(void) {}
void ml_deep_orbit_finalize(void) {}

#endif /* ML_DEEP_ORBIT */
