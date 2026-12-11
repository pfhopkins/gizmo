/* Multi-Center On-the-Fly Learned Potential Deep-Rung Orbit Accelerator (ML_DEEP_ORBIT).
 *
 * Zero bytes added to particle_data. Eliminates deep-rung tiny-step global sync-points
 * by promoting deep-rung collisionless particles (Type 1..4, native_bin < B_cut) to B_cut,
 * sub-integrating them privately via symplectic KDK in on-the-fly multi-center learned
 * radial-spline + tide potentials Phi_{theta,c}(r - x_c), and drifting continuously via
 * GIZMO's native chord-velocity drift. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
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

namespace {

constexpr int    DO_MAX_PEAKS       = 16;
constexpr int    DO_N_KNOTS         = 16;
constexpr int    DO_N_PARAMS        = DO_N_KNOTS + 5; /* 16 radial knots + traceless sym T0[5] (a0 fixed to peak bulk median!) */
constexpr int    DO_N_IRLS          = 6;
constexpr int    DO_MAX_SAMPLES     = 8192;
constexpr int    DO_MIN_PEAK_SAMPS  = 12;
constexpr int    DO_MIN_JUMP_BINS   = 2;     /* >= 4x step jump */
constexpr int    DO_MAX_JUMP_BINS   = 4;     /* <= 16x step jump (safe K=2..4 per Claude+Codex) */
constexpr double DO_MAX_DEEP_FRAC   = 0.18;  /* promote up to 18% deepest collisionless particles */
constexpr double DO_SMOOTH_REG      = 1.0e-2;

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
#ifdef GRAIN_FLUID
    if(t == 3) {return false;}
#endif
#ifdef HERMITE_INTEGRATION
    if(eligible_for_hermite(i, P)) {return false;}
#endif
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(is_particle_a_special_zoom_target(i)) {return false;}
#endif
#if defined(STELLAR_DILATION_LOCAL_FRAME) || defined(USE_TIMESTEP_DILATION_FOR_ZOOMS)
    if(t == 4) {return false;}
#endif
#ifdef GALSF
    /* Exclude young (<50 Myr) feedback-clock stars */
    if(t == 4) {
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
    double r_min, r_max;
    double med_rel_res;
    bool   valid;

    Vec3<double> eval_accel_at_ctr(const Vec3<double> &pos, const Vec3<double> &c_now) const
    {
        const Vec3<double> dx = do_min_image(pos, c_now);
        const double r = dx.norm();
        const double r_safe = std::max(r, 1.0e-12);
        double g = 0.0;
        if(r <= r_knots[0]) {
            g = g_knots[0] * (r / std::max(r_knots[0], 1.0e-12));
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

    Vec3<double> eval_accel(const Vec3<double> &pos, double t_rel) const
    {
        const Vec3<double> c_now = ctr + v_ctr * t_rel + a0 * (0.5 * t_rel * t_rel);
        return eval_accel_at_ctr(pos, c_now);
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
    if(N < DO_MIN_PEAK_SAMPS || !(r_max > r_min * 1.5)) {pk.valid = false; return false;}
    pk.ctr   = ctr;
    pk.v_ctr = v_ctr;
    pk.a0    = a_com;
    pk.r_min = r_min;
    pk.r_max = r_max;
    const double lr0 = log(r_min), lr1 = log(r_max);
    for(int k = 0; k < DO_N_KNOTS; k++) {
        pk.log_r[k] = lr0 + (lr1 - lr0) * ((double)k / (DO_N_KNOTS - 1));
        pk.r_knots[k] = exp(pk.log_r[k]);
    }

    std::vector<double> w(N, 1.0);
    std::vector<double> an_arr(N);
    for(int n = 0; n < N; n++) {an_arr[n] = samps[idx_list[n]].anorm;}
    std::sort(an_arr.begin(), an_arr.end());
    const double a_scale = an_arr[N / 2] + 1.0e-30;

    double R[DO_N_PARAMS * DO_N_PARAMS] = {0.0};
    for(int k = 1; k < DO_N_KNOTS - 1; k++) {
        int ids[3] = {k - 1, k, k + 1};
        double vals[3] = {1.0, -2.0, 1.0};
        for(int a = 0; a < 3; a++)
            for(int b = 0; b < 3; b++)
                R[ids[a] * DO_N_PARAMS + ids[b]] += DO_SMOOTH_REG * vals[a] * vals[b];
    }
    for(int m = 0; m < DO_N_KNOTS; m++) {R[m * DO_N_PARAMS + m] += 1.0e-6;}
    /* Strong scale-aware ridge on traceless T0 so shot noise never creates fake tidal shear */
    const double t_reg = 0.5 * (double)N * r_max * r_max;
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

            double lr = log(r_safe);
            if(lr < lr0) lr = lr0;
            if(lr > lr1) lr = lr1;
            const double frac = (lr - lr0) / (lr1 - lr0) * (DO_N_KNOTS - 1);
            int k0 = (int)floor(frac);
            if(k0 < 0) k0 = 0;
            if(k0 >= DO_N_KNOTS - 1) k0 = DO_N_KNOTS - 2;
            const double t = (lr - pk.log_r[k0]) / (pk.log_r[k0 + 1] - pk.log_r[k0]);
            const double wk = w[n];

            /* Fit (acc - a_com) with 16 radial knots + traceless symmetric T0[5]: (Txx, Tyy, Txy, Txz, Tyz) */
            int cols[3][6] = {
                {k0, k0 + 1, DO_N_KNOTS + 0, DO_N_KNOTS + 2, DO_N_KNOTS + 3, -1},
                {k0, k0 + 1, DO_N_KNOTS + 1, DO_N_KNOTS + 2, DO_N_KNOTS + 4, -1},
                {k0, k0 + 1, DO_N_KNOTS + 0, DO_N_KNOTS + 1, DO_N_KNOTS + 3, DO_N_KNOTS + 4}
            };
            double vals[3][6] = {
                {-(1.0 - t) * rh[0], -t * rh[0],  dx[0],  dx[1], dx[2], 0.0},
                {-(1.0 - t) * rh[1], -t * rh[1],  dx[1],  dx[0], dx[2], 0.0},
                {-(1.0 - t) * rh[2], -t * rh[2], -dx[2], -dx[2], dx[0], dx[1]}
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
        if(!solve_spd_cholesky_do(ATA, ATy, c, DO_N_PARAMS)) {pk.valid = false; return false;}
        if(iter == DO_N_IRLS) {break;}

        for(int k = 0; k < DO_N_KNOTS; k++) {pk.g_knots[k] = std::max(0.0, c[k]);}
        pk.T0[0][0] = c[DO_N_KNOTS + 0];
        pk.T0[1][1] = c[DO_N_KNOTS + 1];
        pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
        pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
        pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
        pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

        /* On iter 1 & 3, refine peak center pk.ctr using inner-half dipole residual:
         * a_true - a_pred = -k * (ctr - ctr_true)  =>  ctr_new = ctr + 0.5 * median(a_true - a_pred) / median(g/r).
         * Keeps pk.a0 anchored to the outer shell (zero center-jitter -> fake-a0 feedback)! */
        if(iter == 1 || iter == 3) {
            std::vector<double> rx_v, ry_v, rz_v, k_v;
            rx_v.reserve(N); ry_v.reserve(N); rz_v.reserve(N); k_v.reserve(N);
            const double r_inner = sqrt(r_min * r_max);
            for(int n = 0; n < N; n++) {
                const SampleRec &sr = samps[idx_list[n]];
                const Vec3<double> p{sr.pos[0], sr.pos[1], sr.pos[2]};
                const double r = do_min_image(p, pk.ctr).norm();
                if(r > r_inner) {continue;}
                const Vec3<double> ap = pk.eval_accel(p, 0.0);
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
            const Vec3<double> ap = pk.eval_accel(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, 0.0);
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
    pk.T0[0][0] = c[DO_N_KNOTS + 0];
    pk.T0[1][1] = c[DO_N_KNOTS + 1];
    pk.T0[2][2] = -(c[DO_N_KNOTS + 0] + c[DO_N_KNOTS + 1]);
    pk.T0[0][1] = pk.T0[1][0] = c[DO_N_KNOTS + 2];
    pk.T0[0][2] = pk.T0[2][0] = c[DO_N_KNOTS + 3];
    pk.T0[1][2] = pk.T0[2][1] = c[DO_N_KNOTS + 4];

    std::vector<double> rels(N);
    for(int n = 0; n < N; n++) {
        const SampleRec &sr = samps[idx_list[n]];
        const Vec3<double> ap = pk.eval_accel(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, 0.0);
        const double rx = ap[0] - sr.acc[0], ry = ap[1] - sr.acc[1], rz = ap[2] - sr.acc[2];
        rels[n] = sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, 1.0e-30);
    }
    std::sort(rels.begin(), rels.end());
    pk.med_rel_res = rels[N / 2];
    pk.valid = (pk.med_rel_res <= 0.35);
    return pk.valid;
}

struct MemberEntry
{
    int          pidx;
    MyIDType     id;
    int          native_bin;
    int          peak_id;   /* -1 = smooth straggler */
    int          n_sub;
    Vec3<double> x0;
    Vec3<double> v0;
    Vec3<double> a0_exact;
    Vec3<double> v_end;
};

static bool                      g_window_open = false;
static bool                      g_opening_this_step = false;
static int                       g_b_cut = 0;
static integertime               g_ti_open = 0;
static integertime               g_ti_close = 0;
static std::vector<LearnedPeak>  g_peaks;
static std::vector<MemberEntry>  g_members;
static std::vector<int>          g_idx_to_slot; /* size NumPart during open/flight, -1 if not promoted */

/* Closing-step mode-1 kick suppression state */
static bool                      g_closing_this_step = false;
static bool                      g_closing_use_id_lookup = false;
static std::vector<unsigned char> g_closing_mask;
static std::vector<int>          g_closing_native_bin;
static std::vector<MyIDType>     g_closing_ids_loc;
static std::vector<MyIDType>     g_closing_ids_glob;
static std::vector<std::pair<MyIDType, int>> g_closing_id_bin_loc;
static std::vector<std::pair<MyIDType, int>> g_closing_id_bin_glob;

static long long g_stat_windows = 0;
static long long g_stat_early_closes = 0;
static long long g_stat_promoted_parts = 0;
static long long g_stat_peaks_fit = 0;
static long long g_stat_stragglers = 0;
static double    g_time_fit = 0.0;
static double    g_time_sub = 0.0;

static void sub_integrate_member(const MemberEntry &me, double dt_drift, double dt_kick,
                                 Vec3<double> &x_out, Vec3<double> &v_out)
{
    Vec3<double> x = me.x0;
    Vec3<double> v = me.v0;
    if(me.peak_id >= 0 && me.peak_id < (int)g_peaks.size()) {
        const LearnedPeak &pk = g_peaks[me.peak_id];
        const int n_sub = me.n_sub;
        const double dt_s_d = dt_drift / (double)n_sub;
        const double dt_s_k = dt_kick  / (double)n_sub;
        /* Evolve peak center (c_now, vc_now) with the exact same comoving-safe KDK
         * (dt_s_k for velocity, dt_s_d for position) so ComovingIntegrationOn==1 is 100% exact! */
        Vec3<double> c_now = pk.ctr;
        Vec3<double> vc_now = pk.v_ctr;
        Vec3<double> a = pk.eval_accel_at_ctr(x, c_now);
        for(int s = 0; s < n_sub; s++) {
            v += a * (0.5 * dt_s_k);
            x += v * dt_s_d;
            vc_now += pk.a0 * (0.5 * dt_s_k);
            c_now  += vc_now * dt_s_d;
            vc_now += pk.a0 * (0.5 * dt_s_k);
            a = pk.eval_accel_at_ctr(x, c_now);
            v += a * (0.5 * dt_s_k);
        }
    } else {
        v += me.a0_exact * (0.5 * dt_kick);
        x += v * dt_drift;
        v += me.a0_exact * (0.5 * dt_kick);
    }
    x_out = x;
    v_out = v;
}

} /* anonymous namespace */

void ml_deep_orbit_prepare_step(void)
{
    /* Snapshot closing state from the just-finished close_due_windows() so we count
     * closing members at their true native_bin (enabling back-to-back windows with 0 gap steps!),
     * then clear the closing-kick flags for the upcoming step. */
    const bool had_close = g_closing_this_step;
    const bool close_used_ids = g_closing_use_id_lookup;
    g_closing_this_step = false;
    g_closing_use_id_lookup = false;
    g_opening_this_step = false;
    if(g_window_open) {return;}
    if(All.NumCurrentTiStep < 2) {return;}

    auto effective_bin = [&](int i) -> int {
        if(had_close) {
            if(!close_used_ids) {
                if(i >= 0 && i < (int)g_closing_native_bin.size() && g_closing_native_bin[i] > 0) {
                    return g_closing_native_bin[i];
                }
            } else {
                auto it = std::lower_bound(g_closing_id_bin_glob.begin(), g_closing_id_bin_glob.end(),
                                           std::make_pair(P[i].ID, 0),
                                           [](const auto &a, const auto &b){ return a.first < b.first; });
                if(it != g_closing_id_bin_glob.end() && it->first == P[i].ID && it->second > 0) {
                    return it->second;
                }
            }
        }
        return P[i].TimeBin;
    };

    const double t0 = my_second();
    /* 0. O(TIMEBINS) fast-path skip for gas-dominated runs (isodisk, fire2ics, FIF):
     * if no window just closed and gas already occupies the deepest bin (or within DO_MIN_JUMP_BINS),
     * return immediately without scanning NumPart! */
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
        if(min_all >= TIMEBINS || (min_gas < TIMEBINS && min_gas - min_all < DO_MIN_JUMP_BINS)) {
            return;
        }
    }

    /* 1. Global rung census (collisionless vs gas/sinks) */
    long long loc_coll[TIMEBINS] = {0}, loc_other[TIMEBINS] = {0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Mass <= 0.0) {continue;}
        const int b = effective_bin(i);
        if(b <= 0 || b >= TIMEBINS) {continue;}
        if(do_is_eligible(i)) {loc_coll[b]++;}
        else {loc_other[b]++;}
    }
    long long glob_coll[TIMEBINS] = {0}, glob_other[TIMEBINS] = {0};
    MPI_Allreduce(loc_coll,  glob_coll,  TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(loc_other, glob_other, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    int min_coll = TIMEBINS, min_other = TIMEBINS;
    long long tot_coll = 0;
    for(int b = 1; b < TIMEBINS; b++) {
        tot_coll += glob_coll[b];
        if(glob_coll[b] > 0 && b < min_coll) {min_coll = b;}
        if(glob_other[b] > 0 && b < min_other) {min_other = b;}
    }
    if(min_coll >= TIMEBINS || tot_coll < 256) {return;}

    /* Pick highest active cut bin B_cut <= min_other with 2..4 bins of jump and <=18% deep particles */
    int best_b = 0;
    long long cum = 0;
    for(int b = min_coll; b < TIMEBINS; b++) {
        if(b > min_other) {break;}
        if(b - min_coll >= DO_MIN_JUMP_BINS && b - min_coll <= DO_MAX_JUMP_BINS &&
           TimeBinActive[b] && cum >= 32 && (double)cum <= DO_MAX_DEEP_FRAC * (double)tot_coll) {
            best_b = b;
        }
        cum += glob_coll[b];
    }
    if(best_b <= 0) {return;}

    const integertime ti_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
    if(All.Ti_Current + ti_step > TIMEBASE) {return;}

    /* 2. Collect local deep-rung eligible particles (effective_bin < best_b) for sampling */
    std::vector<int> deep_idx;
    const int n_act = (int)ActiveParticleList.size();
    for(int ii = 0; ii < n_act; ii++) {
        const int i = ActiveParticleList[ii];
        if(!TimeBinActive[P[i].TimeBin]) {continue;}
        if(effective_bin(i) >= best_b) {continue;}
        if(!do_is_eligible(i)) {continue;}
        deep_idx.push_back(i);
    }

    /* 3. Gather stratified samples of deep-rung particles across all ranks for peak discovery & fitting */
    const int n_loc = (int)deep_idx.size();
    int max_loc_samps = std::max(1, DO_MAX_SAMPLES / std::max(NTask, 1));
    std::vector<SampleRec> loc_samps;
    if(n_loc > 0) {
        const int take = std::min(n_loc, max_loc_samps);
        loc_samps.reserve(take);
        for(int k = 0; k < take; k++) {
            const int m = (int)(((long long)k * n_loc) / take);
            const int i = deep_idx[m];
            SampleRec sr;
            for(int d = 0; d < 3; d++) {
                sr.pos[d] = P[i].Pos[d];
                sr.vel[d] = P[i].Vel[d];
                sr.acc[d] = P[i].GravAccel[d];
            }
            sr.anorm = P[i].GravAccel.norm();
            if(std::isfinite(sr.anorm) && sr.anorm > 0.0) {loc_samps.push_back(sr);}
        }
    }

    int loc_bytes = (int)(loc_samps.size() * sizeof(SampleRec));
    std::vector<int> recv_bytes(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&loc_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_bytes = 0;
    for(int r = 0; r < NTask; r++) {displs[r] = tot_bytes; tot_bytes += recv_bytes[r];}
    const int n_tot_samps = tot_bytes / (int)sizeof(SampleRec);
    if(n_tot_samps < DO_MIN_PEAK_SAMPS) {return;}

    std::vector<SampleRec> all_samps(n_tot_samps);
    MPI_Allgatherv(loc_samps.data(), loc_bytes, MPI_BYTE,
                   all_samps.data(), recv_bytes.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);

    /* 4. Iterative residual-driven multi-peak discovery (no vir <= 2.2 check!).
     * Only samples explained within rel_res <= 0.30 are claimed by a peak, so compact
     * satellites, star clusters, and secondary merging galaxies remain unclaimed and are
     * automatically discovered and fitted on subsequent iterations! */
    std::vector<int> order(n_tot_samps);
    for(int i = 0; i < n_tot_samps; i++) {order[i] = i;}
    std::sort(order.begin(), order.end(), [&](int a, int b) {return all_samps[a].anorm > all_samps[b].anorm;});

    std::vector<unsigned char> claimed(n_tot_samps, 0);
    g_peaks.clear();

    for(int pk_try = 0; pk_try < DO_MAX_PEAKS; pk_try++) {
        int seed = -1;
        for(int idx : order) {
            if(claimed[idx]) {continue;}
            const Vec3<double> sp{all_samps[idx].pos[0], all_samps[idx].pos[1], all_samps[idx].pos[2]};
            bool inside_prev_core = false;
            for(const auto &prev : g_peaks) {
                const double d_pk = do_min_image(sp, prev.ctr).norm();
                if(d_pk <= prev.r_max) {
                    /* Only allow a nested secondary peak (e.g. satellite inside halo) if it has
                     * >= DO_MIN_PEAK_SAMPS unclaimed neighbors within 0.15 * d_pk! */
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
        for(const auto &prev : g_peaks) {
            const double d_pk = do_min_image(ctr, prev.ctr).norm();
            if(0.45 * d_pk < r_cap_pre) {r_cap_pre = 0.45 * d_pk;}
        }

        /* Refine peak center via 5 iterations of shrinking-sphere coordinate-wise median
         * bounded by r_cap_pre so secondary peaks never get pulled into primary peaks */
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
            if((int)sx.size() < 16) {break;}
            std::sort(sx.begin(), sx.end());
            std::sort(sy.begin(), sy.end());
            std::sort(sz.begin(), sz.end());
            const int mid = (int)sx.size() / 2;
            ctr += Vec3<double>{sx[mid], sy[mid], sz[mid]};
            r_sh *= 0.65;
        }

        double r_cap = 1.0e300;
        for(const auto &prev : g_peaks) {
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
        /* Detect true outer boundary of this peak so we NEVER swallow a distant satellite/galaxy:
         * (a) 8-particle radial void (immune to 1-2 stray halo particles bridging a gap), OR
         * (b) acceleration uptick (median |a| rises > 2x above running minimum -> hit another dense peak!). */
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
        std::vector<double> vx, vy, vz, ax, ay, az;
        vx.reserve(n_take); vy.reserve(n_take); vz.reserve(n_take);
        ax.reserve(n_take); ay.reserve(n_take); az.reserve(n_take);
        for(int k = 0; k < n_take; k++) {
            const int id = cands[k].second;
            pk_idx.push_back(id);
            vx.push_back(all_samps[id].vel[0]);
            vy.push_back(all_samps[id].vel[1]);
            vz.push_back(all_samps[id].vel[2]);
            /* Outer half of peak has minimal dipole sensitivity to center jitter */
            if(k >= n_take / 2) {
                ax.push_back(all_samps[id].acc[0]);
                ay.push_back(all_samps[id].acc[1]);
                az.push_back(all_samps[id].acc[2]);
            }
        }
        std::sort(vx.begin(), vx.end()); std::sort(vy.begin(), vy.end()); std::sort(vz.begin(), vz.end());
        std::sort(ax.begin(), ax.end()); std::sort(ay.begin(), ay.end()); std::sort(az.begin(), az.end());
        const Vec3<double> v_ctr{vx[n_take / 2], vy[n_take / 2], vz[n_take / 2]};
        const int na = (int)ax.size();
        const Vec3<double> a_com{ax[na / 2], ay[na / 2], az[na / 2]};

        const double r_min = std::max(cands[std::min(n_take - 1, 4)].first, 1.0e-5);
        const double r_max = std::max(cands[n_take - 1].first * 1.15, r_min * 2.0);

        LearnedPeak pk;
        if(fit_peak_potential(all_samps, pk_idx, ctr, v_ctr, a_com, r_min, r_max, pk)) {
            int n_claimed_now = 0;
            for(int id : pk_idx) {
                const SampleRec &sr = all_samps[id];
                const Vec3<double> ap = pk.eval_accel(Vec3<double>{sr.pos[0], sr.pos[1], sr.pos[2]}, 0.0);
                const double rx = ap[0] - sr.acc[0], ry = ap[1] - sr.acc[1], rz = ap[2] - sr.acc[2];
                const double rel = sqrt(rx*rx + ry*ry + rz*rz) / std::max(sr.anorm, 1.0e-30);
                if(rel <= 0.30) {
                    claimed[id] = 1;
                    n_claimed_now++;
                }
            }
            if(n_claimed_now >= DO_MIN_PEAK_SAMPS) {
                g_peaks.push_back(pk);
            } else {
                claimed[seed] = 1;
            }
        } else {
            for(int k = 0; k < std::min(n_take, DO_MIN_PEAK_SAMPS); k++) {claimed[cands[k].second] = 1;}
        }
    }

    if(g_peaks.empty()) {return;}

    /* Pairwise peak encounter-time OOD guard: if two dense peaks are approaching/colliding
     * on a timescale tau_enc = d_jk / (v_rel + eps) comparable to the window duration dt_win,
     * shrink best_b so dt_win <= 0.25 * min_tau_enc (or refuse the window during violent pericenter!). */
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
            const double dt_win = get_drift_factor(All.Ti_Current, All.Ti_Current + cand_step, 0, 0);
            if(dt_win <= 0.25 * min_tau_enc) {break;}
            best_b--;
            while(best_b - min_coll >= DO_MIN_JUMP_BINS && !TimeBinActive[best_b]) {best_b--;}
        }
        if(best_b - min_coll < DO_MIN_JUMP_BINS || !TimeBinActive[best_b]) {return;}
        const integertime final_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
        if(All.Ti_Current + final_step > TIMEBASE) {return;}
        const double dt_win_chk = get_drift_factor(All.Ti_Current, All.Ti_Current + final_step, 0, 0);
        if(dt_win_chk > 0.25 * min_tau_enc) {return;}
    }

    const integertime final_ti_step = GET_INTEGERTIME_FROM_TIMEBIN(best_b);
    g_members.clear();
    g_members.reserve(deep_idx.size() + 256);
    g_idx_to_slot.assign(NumPart, -1);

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
    if(!do_is_eligible(i)) {return 0;}
    if(i < 0 || i >= (int)g_idx_to_slot.size()) {return 0;}

    if(g_idx_to_slot[i] < 0) {
        MemberEntry me;
        me.pidx = i;
        me.id = P[i].ID;
        me.native_bin = native_bin;
        me.peak_id = -1;
        const int db = std::max(1, g_b_cut - native_bin);
        me.n_sub = std::max(16, 2 * (1 << db));
        me.x0 = P[i].Pos;
        me.v0 = P[i].Vel;
        me.a0_exact = P[i].GravAccel;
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
    if(!g_closing_use_id_lookup) {
        if(i < 0 || i >= (int)g_closing_mask.size()) {return false;}
        return (g_closing_mask[i] != 0);
    }
    return std::binary_search(g_closing_ids_glob.begin(), g_closing_ids_glob.end(), P[i].ID);
}

void ml_deep_orbit_open_windows(void)
{
    if(!g_opening_this_step) {return;}
    const double t0 = my_second();
    const int n_mem = (int)g_members.size();
    const double dt_drift = get_drift_factor(g_ti_open, g_ti_close, 0, 0);
    const double dt_kick  = get_gravkick_factor(g_ti_open, g_ti_close, 0, 0);
    if(!(dt_drift > 0.0) || !(dt_kick > 0.0)) {
        g_opening_this_step = false;
        g_window_open = false;
        g_members.clear();
        g_idx_to_slot.clear();
        return;
    }

    g_stat_promoted_parts += (long long)n_mem;
    long long loc_strag = 0;

    /* Assign each promoted particle to the peak minimizing |a_exact - a_peak(x,0)|,
     * then run private symplectic KDK sub-integration across [ti_open, ti_close]. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:loc_strag)
#endif
    for(int m = 0; m < n_mem; m++) {
        MemberEntry &me = g_members[m];
        const int i = me.pidx;
        me.x0 = P[i].Pos;
        me.v0 = P[i].Vel;
        me.a0_exact = P[i].GravAccel;
        const double anorm = std::max(me.a0_exact.norm(), 1.0e-30);

        int best_pk = -1;
        double best_rel = 1.0e300;
        int nearest_pk = -1;
        double nearest_r = 1.0e300;
        for(int k = 0; k < (int)g_peaks.size(); k++) {
            const double r = do_min_image(me.x0, g_peaks[k].ctr).norm();
            if(r > 1.5 * g_peaks[k].r_max) {continue;}
            if(r < nearest_r) {nearest_r = r; nearest_pk = k;}
            const Vec3<double> ap = g_peaks[k].eval_accel(me.x0, 0.0);
            const double rel = (ap - me.a0_exact).norm() / anorm;
            if(rel < best_rel) {
                best_rel = rel;
                best_pk = k;
            }
        }
        /* Never eject cusp-core particles into straight-line constant-a ballistic flight:
         * if inside a valid peak's domain, always use the conservative symplectic potential! */
        if(best_pk >= 0) {
            me.peak_id = best_pk;
        } else if(nearest_pk >= 0) {
            me.peak_id = nearest_pk;
        } else {
            me.peak_id = -1;
            loc_strag++;
        }

        Vec3<double> x_end, v_end;
        sub_integrate_member(me, dt_drift, dt_kick, x_end, v_end);
        me.v_end = v_end;

        /* Chord velocity so GIZMO's native drift + force_update_tree moves Pos & tree CoMs smoothly to x_end */
        const Vec3<double> dx_tot = do_min_image(x_end, me.x0);
        P[i].Vel = dx_tot * (1.0 / dt_drift);
    }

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
    g_closing_mask.assign(NumPart, 0);
    g_closing_native_bin.assign(NumPart, 0);
    g_closing_ids_loc.resize(n_mem);
    g_closing_id_bin_loc.resize(n_mem);

    for(int m = 0; m < n_mem; m++) {
        const MemberEntry &me = g_members[m];
        const int i = me.pidx;
        /* Restore exact symplectic KDK final velocity; mode-1 half-kick is suppressed via g_closing_this_step */
        P[i].Vel = me.v_end;
        g_closing_mask[i] = 1;
        g_closing_native_bin[i] = me.native_bin;
        g_closing_ids_loc[m] = me.id;
        g_closing_id_bin_loc[m] = {me.id, me.native_bin};
    }

    g_closing_this_step = true;
    g_closing_use_id_lookup = false;
    g_window_open = false;
    g_members.clear();
    g_idx_to_slot.clear();
    gpu_particles_arena_invalidate();
}

void ml_deep_orbit_before_domain_decomp(void)
{
    if(!g_window_open) {return;}
    /* Mid-flight domain decomposition (All.Ti_Current < g_ti_close): cleanly sub-integrate
     * members to All.Ti_Current and close the window before P[] is migrated/reordered! */
    const double dt_drift = get_drift_factor(g_ti_open, All.Ti_Current, 0, 0);
    const double dt_kick  = get_gravkick_factor(g_ti_open, All.Ti_Current, 0, 0);
    const int n_mem = (int)g_members.size();
    if(dt_drift > 0.0 && dt_kick > 0.0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int m = 0; m < n_mem; m++) {
            const MemberEntry &me = g_members[m];
            const int i = me.pidx;
            Vec3<double> x_now, v_now;
            sub_integrate_member(me, dt_drift, dt_kick, x_now, v_now);
            P[i].Pos = x_now;
            P[i].Vel = v_now;
        }
    }
    g_stat_early_closes++;
    g_window_open = false;
    g_members.clear();
    g_idx_to_slot.clear();
    gpu_particles_arena_invalidate();
}

void ml_deep_orbit_after_domain_decomp(void)
{
    if(!g_closing_this_step) {return;}
    /* P[] was just migrated/reordered across MPI ranks; gather closing IDs so
     * ml_deep_orbit_is_closing_member(i) remains 100% accurate during mode-1 kick! */
    int loc_n = (int)g_closing_ids_loc.size();
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_n = 0;
    for(int r = 0; r < NTask; r++) {displs[r] = tot_n; tot_n += counts[r];}
    g_closing_ids_glob.resize(tot_n);
    std::vector<int> bcounts(NTask), bdispls(NTask);
    for(int r = 0; r < NTask; r++) {
        bcounts[r] = counts[r] * (int)sizeof(MyIDType);
        bdispls[r] = displs[r] * (int)sizeof(MyIDType);
    }
    MPI_Allgatherv(g_closing_ids_loc.data(), loc_n * (int)sizeof(MyIDType), MPI_BYTE,
                   g_closing_ids_glob.data(), bcounts.data(), bdispls.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::sort(g_closing_ids_glob.begin(), g_closing_ids_glob.end());

    g_closing_id_bin_glob.resize(tot_n);
    for(int r = 0; r < NTask; r++) {
        bcounts[r] = counts[r] * (int)sizeof(std::pair<MyIDType, int>);
        bdispls[r] = displs[r] * (int)sizeof(std::pair<MyIDType, int>);
    }
    MPI_Allgatherv(g_closing_id_bin_loc.data(), loc_n * (int)sizeof(std::pair<MyIDType, int>), MPI_BYTE,
                   g_closing_id_bin_glob.data(), bcounts.data(), bdispls.data(), MPI_BYTE, MPI_COMM_WORLD);
    std::sort(g_closing_id_bin_glob.begin(), g_closing_id_bin_glob.end(),
              [](const auto &a, const auto &b){ return a.first < b.first; });
    g_closing_use_id_lookup = true;
}

void ml_deep_orbit_finalize(void)
{
    long long loc[5] = {g_stat_windows, g_stat_promoted_parts, g_stat_peaks_fit, g_stat_stragglers, g_stat_early_closes};
    long long glob[5] = {0, 0, 0, 0, 0};
    MPI_Reduce(loc, glob, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[2] = {g_time_fit, g_time_sub}, tmax[2] = {0.0, 0.0};
    MPI_Reduce(tloc, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && glob[0] > 0) {
        printf("ML_DEEP_ORBIT summary: windows=%lld avg_peaks=%.2f promoted_parts=%lld stragglers=%lld early_close=%lld maxrank_s(fit=%.2f sub=%.2f)\n",
               g_stat_windows, (double)g_stat_peaks_fit / std::max(g_stat_windows, 1LL),
               glob[1], glob[3], g_stat_early_closes, tmax[0], tmax[1]);
        fflush(stdout);
    }
}

#else

void ml_deep_orbit_prepare_step(void) {}
int  ml_deep_orbit_maybe_promote_bin(int, int) { return 0; }
bool ml_deep_orbit_is_opening_member(int) { return false; }
bool ml_deep_orbit_is_closing_member(int) { return false; }
void ml_deep_orbit_open_windows(void) {}
void ml_deep_orbit_close_due_windows(void) {}
void ml_deep_orbit_before_domain_decomp(void) {}
void ml_deep_orbit_after_domain_decomp(void) {}
void ml_deep_orbit_finalize(void) {}

#endif /* ML_DEEP_ORBIT */
