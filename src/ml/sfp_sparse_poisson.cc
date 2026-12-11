/* Sparse Poisson-Aware Smooth Field Patches (ML_SFP_SPARSE_POISSON).
 *
 * Opt-in companion to L0 (ML_SHARED_FIELD_PATCHES, 0.20*h_soft) targeting
 * sparse d_nn >> h_soft collisionless galaxies. Zero bytes added to particle_data. */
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
#include "../core/proto.h"
#include "../mesh/kernel.h"
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
#include "../gravity/pm_highres_region.h"
#endif

#if defined(ML_SHARED_FIELD_PATCHES) && defined(ML_SFP_SPARSE_POISSON)

#include "sfp_sparse_poisson.h"

namespace {

constexpr int    SPP_N_FIT        = 24;
constexpr int    SPP_N_HOLD       = 8;
constexpr int    SPP_N_ANCH       = SPP_N_FIT + SPP_N_HOLD;
constexpr int    SPP_N_PARAMS     = 19;    /* curl-free degree 1..3 potential psi(u) */
constexpr int    SPP_MIN_POP      = 64;    /* minimum active targets per sparse cube */
constexpr int    SPP_N_LEVELS     = 9;     /* dx = {2, 4, 8, 16, 32, 64, 128, 256, 512} * h_soft */
constexpr double SPP_BASE_MULT    = 2.0;   /* L0_sparse = 2.0 * h_soft */
constexpr double SPP_RIDGE_LO     = 1.0e-6;
constexpr double SPP_RIDGE_HI     = 1.0;
constexpr int    SPP_N_IRLS       = 8;
constexpr double SPP_MAX_REL_MED  = 0.12;
constexpr double SPP_MAX_GEN_R    = 2.5;
constexpr double SPP_GEN_BYPASS   = 0.025;
constexpr double SPP_MAX_REL_BIAS = 0.045;
constexpr double SPP_MAX_REL_COH  = 0.050;
constexpr double SPP_MAX_A_VAR    = 0.70;
constexpr double SPP_MAX_UNTRIM   = 0.35;  /* untrimmed per-anchor holdout outlier ceiling */
constexpr double SPP_MIN_EIG_3D   = 0.05;  /* 3D directional support floor (rejects planar disks) */
constexpr double SPP_MAX_PHI_REL  = 0.05;  /* holdout Potential consistency tolerance */

struct Mono3D { int i, j, k, deg; };
static Mono3D g_monos[SPP_N_PARAMS];
static bool   g_monos_ready = false;

static void init_monos(void)
{
    if(g_monos_ready) {return;}
    int m = 0;
    for(int d = 1; d <= 3; d++) {
        for(int ix = d; ix >= 0; ix--) {
            for(int iy = d - ix; iy >= 0; iy--) {
                g_monos[m++] = {ix, iy, d - ix - iy, d};
            }
        }
    }
    g_monos_ready = true;
}

static inline Vec3<double> spp_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

static inline double spp_particle_h(int i)
{
    double h = ForceSoftening_KernelRadius(i);
    if(!(h > 0.0)) {h = All.ForceSoftening[P[i].Type];}
    return h;
}

struct SppKeyIdx
{
    int64_t ix, iy, iz;
    int     tag;
    int     pm_reg;
    int     pidx;
    double  dx;
};

static inline bool spp_key_less(const SppKeyIdx &a, const SppKeyIdx &b)
{
    if(a.tag != b.tag) {return a.tag < b.tag;}
    if(a.ix  != b.ix)  {return a.ix  < b.ix;}
    if(a.iy  != b.iy)  {return a.iy  < b.iy;}
    return a.iz < b.iz;
}

static inline bool spp_key_same(const SppKeyIdx &a, const SppKeyIdx &b)
{
    return (a.tag == b.tag) && (a.ix == b.ix) && (a.iy == b.iy) && (a.iz == b.iz);
}

struct SppPatchEntry
{
    int fit_anch[SPP_N_FIT];
    int hold_anch[SPP_N_HOLD];
    std::vector<int> skipped;
    Vec3<double> ctr;
    double dx;
    int level;
};

/* Evaluate psi(u), +grad_u(psi) [3], and +Hess_u(psi) [6: xx,yy,zz,xy,xz,yz].
 * Sign convention matches L0 in shared_field_patches.cc:
 *   GravAccel = +grad_u(psi)  (raw tree units, before *All.G)
 *   tidal_tensorps = +Hess_u(psi) / half_dx  (smooth background tidal tensor, self-excluded)
 *   Potential = phi0 - half_dx * psi(u)  (raw tree units, before *All.G) */
static inline void eval_basis_point_sp(const Vec3<double> &u,
                                       double Pval[SPP_N_PARAMS],
                                       double G[3][SPP_N_PARAMS],
                                       double H[6][SPP_N_PARAMS])
{
    double px[4] = {1.0, u[0], u[0] * u[0], u[0] * u[0] * u[0]};
    double py[4] = {1.0, u[1], u[1] * u[1], u[1] * u[1] * u[1]};
    double pz[4] = {1.0, u[2], u[2] * u[2], u[2] * u[2] * u[2]};
    for(int m = 0; m < SPP_N_PARAMS; m++) {
        const int i = g_monos[m].i, j = g_monos[m].j, k = g_monos[m].k;
        Pval[m] = px[i] * py[j] * pz[k];
        G[0][m] = (i >= 1) ? ((double)i * px[i - 1] * py[j] * pz[k]) : 0.0;
        G[1][m] = (j >= 1) ? ((double)j * px[i] * py[j - 1] * pz[k]) : 0.0;
        G[2][m] = (k >= 1) ? ((double)k * px[i] * py[j] * pz[k - 1]) : 0.0;
        H[0][m] = (i >= 2) ? ((double)(i * (i - 1)) * px[i - 2] * py[j] * pz[k]) : 0.0;
        H[1][m] = (j >= 2) ? ((double)(j * (j - 1)) * px[i] * py[j - 2] * pz[k]) : 0.0;
        H[2][m] = (k >= 2) ? ((double)(k * (k - 1)) * px[i] * py[j] * pz[k - 2]) : 0.0;
        H[3][m] = (i >= 1 && j >= 1) ? ((double)(i * j) * px[i - 1] * py[j - 1] * pz[k]) : 0.0;
        H[4][m] = (i >= 1 && k >= 1) ? ((double)(i * k) * px[i - 1] * py[j] * pz[k - 1]) : 0.0;
        H[5][m] = (j >= 1 && k >= 1) ? ((double)(j * k) * px[i] * py[j - 1] * pz[k - 1]) : 0.0;
    }
}

static inline void eval_grad_only_sp(const Vec3<double> &u, double G[3][SPP_N_PARAMS])
{
    double px[4] = {1.0, u[0], u[0] * u[0], u[0] * u[0] * u[0]};
    double py[4] = {1.0, u[1], u[1] * u[1], u[1] * u[1] * u[1]};
    double pz[4] = {1.0, u[2], u[2] * u[2], u[2] * u[2] * u[2]};
    for(int m = 0; m < SPP_N_PARAMS; m++) {
        const int i = g_monos[m].i, j = g_monos[m].j, k = g_monos[m].k;
        G[0][m] = (i >= 1) ? ((double)i * px[i - 1] * py[j] * pz[k]) : 0.0;
        G[1][m] = (j >= 1) ? ((double)j * px[i] * py[j - 1] * pz[k]) : 0.0;
        G[2][m] = (k >= 1) ? ((double)k * px[i] * py[j] * pz[k - 1]) : 0.0;
    }
}

static bool solve_spd_cholesky(const double *A_in, const double *b, double *x, int n)
{
    double L[SPP_N_PARAMS * SPP_N_PARAMS];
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
    double y[SPP_N_PARAMS];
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

static double min_over_max_eig_3x3(const double C_in[3][3])
{
    double A[3][3];
    for(int i = 0; i < 3; i++)
        for(int j = 0; j < 3; j++)
            A[i][j] = C_in[i][j];
    for(int iter = 0; iter < 15; iter++) {
        int p = 0, q = 1;
        double mx = fabs(A[0][1]);
        if(fabs(A[0][2]) > mx) {p = 0; q = 2; mx = fabs(A[0][2]);}
        if(fabs(A[1][2]) > mx) {p = 1; q = 2; mx = fabs(A[1][2]);}
        if(mx < 1.0e-14) {break;}
        double tau = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        double app = A[p][p] - t * A[p][q];
        double aqq = A[q][q] + t * A[p][q];
        A[p][p] = app; A[q][q] = aqq; A[p][q] = A[q][p] = 0.0;
        int r = 3 - p - q;
        double arp = c * A[r][p] - s * A[r][q];
        double arq = s * A[r][p] + c * A[r][q];
        A[r][p] = A[p][r] = arp;
        A[r][q] = A[q][r] = arq;
    }
    double emn = std::min(A[0][0], std::min(A[1][1], A[2][2]));
    double emx = std::max(A[0][0], std::max(A[1][1], A[2][2]));
    if(!(emx > 1.0e-30)) {return 0.0;}
    return std::max(0.0, emn) / emx;
}

static bool fit_phi3_huber_sp(const Vec3<double> u_fit[SPP_N_FIT],
                              const Vec3<double> a_fit[SPP_N_FIT],
                              double c_out[SPP_N_PARAMS])
{
    double G_all[SPP_N_FIT][3][SPP_N_PARAMS];
    double an_arr[SPP_N_FIT];
    for(int k = 0; k < SPP_N_FIT; k++) {
        eval_grad_only_sp(u_fit[k], G_all[k]);
        an_arr[k] = a_fit[k].norm();
    }
    std::sort(an_arr, an_arr + SPP_N_FIT);
    const double a_scale = an_arr[SPP_N_FIT / 2] + 1.0e-30;

    double w[SPP_N_FIT];
    for(int k = 0; k < SPP_N_FIT; k++) {w[k] = 1.0;}
    double ATA[SPP_N_PARAMS * SPP_N_PARAMS];
    double ATy[SPP_N_PARAMS];

    for(int iter = 0; iter <= SPP_N_IRLS; iter++) {
        memset(ATA, 0, sizeof(ATA));
        memset(ATy, 0, sizeof(ATy));
        for(int k = 0; k < SPP_N_FIT; k++) {
            const double wk = w[k];
            for(int d = 0; d < 3; d++) {
                const double yd = a_fit[k][d];
                for(int m = 0; m < SPP_N_PARAMS; m++) {
                    const double gm = G_all[k][d][m];
                    if(gm == 0.0) {continue;}
                    const double wgm = wk * gm;
                    ATy[m] += wgm * yd;
                    for(int n = 0; n <= m; n++) {
                        ATA[m * SPP_N_PARAMS + n] += wgm * G_all[k][d][n];
                    }
                }
            }
        }
        for(int m = 0; m < SPP_N_PARAMS; m++) {
            ATA[m * SPP_N_PARAMS + m] += (g_monos[m].deg >= 3) ? SPP_RIDGE_HI : SPP_RIDGE_LO;
            for(int n = m + 1; n < SPP_N_PARAMS; n++) {
                ATA[m * SPP_N_PARAMS + n] = ATA[n * SPP_N_PARAMS + m];
            }
        }
        if(!solve_spd_cholesky(ATA, ATy, c_out, SPP_N_PARAMS)) {return false;}
        if(iter == SPP_N_IRLS) {break;}
        double rn[SPP_N_FIT], rn_s[SPP_N_FIT];
        for(int k = 0; k < SPP_N_FIT; k++) {
            double p0 = 0.0, p1 = 0.0, p2 = 0.0;
            for(int m = 0; m < SPP_N_PARAMS; m++) {
                const double cm = c_out[m];
                p0 += G_all[k][0][m] * cm;
                p1 += G_all[k][1][m] * cm;
                p2 += G_all[k][2][m] * cm;
            }
            const double rx = p0 - a_fit[k][0], ry = p1 - a_fit[k][1], rz = p2 - a_fit[k][2];
            rn[k] = sqrt(rx*rx + ry*ry + rz*rz);
            rn_s[k] = rn[k];
        }
        std::sort(rn_s, rn_s + SPP_N_FIT);
        const double delta = std::max(1.345 * rn_s[SPP_N_FIT / 2], 1.0e-12 * a_scale);
        for(int k = 0; k < SPP_N_FIT; k++) {
            w[k] = (rn[k] <= delta) ? 1.0 : (delta / std::max(rn[k], 1.0e-30));
        }
    }
    return true;
}

static std::vector<SppKeyIdx>     g_keys, g_left;
static std::vector<SppPatchEntry> g_patches;
static std::vector<int>           g_synth_indices;

struct SppPending
{
    bool active = false;
    long long cand = 0, tot = 0, acc = 0, rej = 0;
    long long pre_vox = 0, pre_3d = 0;
    long long saved = 0, anch = 0, fallb = 0;
    long long r_nan = 0, r_fit = 0, r_med = 0, r_gen = 0, r_bias = 0, r_coh = 0, r_var = 0, r_untrim = 0, r_phi = 0;
    long long lvl_acc[SPP_N_LEVELS] = {0};
    long long lvl_rej[SPP_N_LEVELS] = {0};
    double t_sel = 0.0, t_fit = 0.0;
};

static SppPending g_pend;
static long long g_calls = 0;
static long long g_stat_cand = 0, g_stat_tot = 0, g_stat_acc = 0, g_stat_rej = 0;
static long long g_stat_pre_vox = 0, g_stat_pre_3d = 0;
static long long g_stat_saved = 0, g_stat_anch = 0, g_stat_fallb = 0;
static long long g_stat_r_nan = 0, g_stat_r_fit = 0, g_stat_r_med = 0, g_stat_r_gen = 0;
static long long g_stat_r_bias = 0, g_stat_r_coh = 0, g_stat_r_var = 0, g_stat_r_untrim = 0, g_stat_r_phi = 0;
static long long g_stat_lvl_acc[SPP_N_LEVELS] = {0};
static long long g_stat_lvl_rej[SPP_N_LEVELS] = {0};
static double    g_time_sel = 0.0, g_time_fit = 0.0;

static void print_spp_summary(void)
{
    long long loc[18 + 2 * SPP_N_LEVELS] = {
        g_stat_cand, g_stat_tot, g_stat_acc, g_stat_rej,
        g_stat_pre_vox, g_stat_pre_3d,
        g_stat_saved, g_stat_anch, g_stat_fallb,
        g_stat_r_nan, g_stat_r_fit, g_stat_r_med, g_stat_r_gen,
        g_stat_r_bias, g_stat_r_coh, g_stat_r_var, g_stat_r_untrim, g_stat_r_phi
    };
    for(int l = 0; l < SPP_N_LEVELS; l++) {
        loc[18 + l] = g_stat_lvl_acc[l];
        loc[18 + SPP_N_LEVELS + l] = g_stat_lvl_rej[l];
    }
    long long glob[18 + 2 * SPP_N_LEVELS] = {0};
    MPI_Reduce(loc, glob, 18 + 2 * SPP_N_LEVELS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[2] = {g_time_sel, g_time_fit}, tmax[2] = {0.0, 0.0};
    MPI_Reduce(tloc, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[1] > 0)) {
        printf("ML_SFP_SPARSE_POISSON summary: patches=%lld (acc=%lld rej=%lld | pre_rej: vox=%lld 3d=%lld | "
               "gate_ovlp: nan=%lld fit=%lld med=%lld gen=%lld bias=%lld coh=%lld var=%lld untrim=%lld phi=%lld) "
               "walks(cand=%lld anch=%lld saved=%lld fallb=%lld) maxrank_s(sel=%.2f fit=%.2f)\n",
               glob[1], glob[2], glob[3], glob[4], glob[5],
               glob[9], glob[10], glob[11], glob[12], glob[13], glob[14], glob[15], glob[16], glob[17],
               glob[0], glob[7], glob[6], glob[8], tmax[0], tmax[1]);
        if(glob[1] > 0) {
            printf("ML_SFP_SPARSE_POISSON levels(acc/rej):");
            for(int l = 0; l < SPP_N_LEVELS; l++) {
                printf(" L%d(%.0fh)=%lld/%lld", l, SPP_BASE_MULT * (double)(1 << l),
                       glob[18 + l], glob[18 + SPP_N_LEVELS + l]);
            }
            printf("\n");
        }
        fflush(stdout);
    }
}

} /* anonymous namespace */

void ml_sfp_sparse_select(const std::vector<int> &candidates, unsigned char *processed_flag)
{
    init_monos();
    g_patches.clear();
    g_synth_indices.clear();
    g_pend = SppPending{};

    if(All.NumCurrentTiStep == 0) {return;}
#ifdef SINK_CALC_DISTANCES
    /* P0-5: Do not synthesize sparse patches when Min_xyz_to_Sink is required until
     * full-cube sink proximity exclusion is proven; L0 continues handling dense clusters. */
    return;
#endif
    if((int)candidates.size() < SPP_MIN_POP) {return;}

    g_pend.active = true;
    const double t0 = my_second();
    static constexpr double kPow2Quarter[4] = {
        1.0, 1.1892071150027210667, 1.4142135623730950488, 1.6817928305074290861
    };

    g_keys.clear();
    g_keys.reserve(candidates.size());
    for(int pidx : candidates) {
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        /* P0-4: Never re-synthesize a particle flagged for forced ATFU refresh so it gets a real walk. */
        if(P[pidx].time_since_last_treeforce > 1.0e20) {continue;}
#endif
        const double h = spp_particle_h(pidx);
        if(!(h > 0.0)) {continue;}
        int pm_reg = 0;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(P[pidx].Type, P[pidx].Pos)) {pm_reg = 1;}
#endif
        const int qh = (int)floor(4.0 * log2(h) + 0.5);
        const int q_shift = (qh >= 0) ? (qh >> 2) : -(((-qh) + 3) >> 2);
        const double h_q = ldexp(kPow2Quarter[qh & 3], q_shift);
        const double dx0 = SPP_BASE_MULT * h_q;
#ifdef PMGRID
        if(dx0 > 0.25 * All.Asmth[pm_reg]) {continue;}
#endif
        if(All.BoxSize > 0.0 && dx0 > 0.25 * All.BoxSize) {continue;}

        SppKeyIdx k;
        k.pidx   = pidx;
        k.pm_reg = pm_reg;
        k.tag    = (((P[pidx].Type << 1) | pm_reg) << 16) | (qh & 0xFFFF);
        k.dx     = dx0;
        k.ix     = (int64_t)floor(P[pidx].Pos[0] / dx0);
        k.iy     = (int64_t)floor(P[pidx].Pos[1] / dx0);
        k.iz     = (int64_t)floor(P[pidx].Pos[2] / dx0);
        g_keys.push_back(k);
    }

    g_pend.cand = (long long)g_keys.size();
    if((int)g_keys.size() < SPP_MIN_POP) {
        g_pend.t_sel = timediff(t0, my_second());
        return;
    }

    std::vector<unsigned char> is_anch;
    for(int lvl = 0; lvl < SPP_N_LEVELS && (int)g_keys.size() >= SPP_MIN_POP; lvl++) {
        if(lvl > 0) {
            size_t write = 0;
            for(size_t j = 0; j < g_keys.size(); j++) {
                SppKeyIdx k = g_keys[j];
                k.dx *= 2.0;
#ifdef PMGRID
                if(k.dx > 0.25 * All.Asmth[k.pm_reg]) {continue;}
#endif
                if(All.BoxSize > 0.0 && k.dx > 0.25 * All.BoxSize) {continue;}
                k.ix = (int64_t)floor(P[k.pidx].Pos[0] / k.dx);
                k.iy = (int64_t)floor(P[k.pidx].Pos[1] / k.dx);
                k.iz = (int64_t)floor(P[k.pidx].Pos[2] / k.dx);
                g_keys[write++] = k;
            }
            g_keys.resize(write);
            if((int)g_keys.size() < SPP_MIN_POP) {break;}
        }

        std::sort(g_keys.begin(), g_keys.end(), spp_key_less);
        g_left.clear();
        const size_t nk = g_keys.size();
        size_t s = 0;
        while(s < nk) {
            size_t e = s + 1;
            while(e < nk && spp_key_same(g_keys[s], g_keys[e])) {e++;}
            const int n_pop = (int)(e - s);
            if(n_pop < SPP_MIN_POP) {
                for(size_t j = s; j < e; j++) {g_left.push_back(g_keys[j]);}
                s = e;
                continue;
            }

            const double dx = g_keys[s].dx;
            const double inv_half = 2.0 / dx;
            const Vec3<double> ctr{
                ((double)g_keys[s].ix + 0.5) * dx,
                ((double)g_keys[s].iy + 0.5) * dx,
                ((double)g_keys[s].iz + 0.5) * dx
            };

            /* Pre-gate: dual-shifted 8x8x8 sub-voxel spike (catches compact 15-30p clusters with <0.1% smooth false-rej)
             * + 3D directional support (rejects planar thin disks). */
            int c8[512] = {0};
            int c9[729] = {0};
            double u_mean[3] = {0.0, 0.0, 0.0};
            double u_cov[3][3] = {{0.0}};
            for(size_t j = s; j < e; j++) {
                const Vec3<double> u = spp_min_image(P[g_keys[j].pidx].Pos, ctr) * inv_half;
                u_mean[0] += u[0]; u_mean[1] += u[1]; u_mean[2] += u[2];
                int gx = std::max(0, std::min(7, (int)((u[0] + 1.0) * 4.0)));
                int gy = std::max(0, std::min(7, (int)((u[1] + 1.0) * 4.0)));
                int gz = std::max(0, std::min(7, (int)((u[2] + 1.0) * 4.0)));
                c8[(gx << 6) | (gy << 3) | gz]++;
                int sx = std::max(0, std::min(8, (int)((u[0] + 1.0) * 4.0 + 0.5)));
                int sy = std::max(0, std::min(8, (int)((u[1] + 1.0) * 4.0 + 0.5)));
                int sz = std::max(0, std::min(8, (int)((u[2] + 1.0) * 4.0 + 0.5)));
                c9[sx * 81 + sy * 9 + sz]++;
            }
            u_mean[0] /= n_pop; u_mean[1] /= n_pop; u_mean[2] /= n_pop;
            for(size_t j = s; j < e; j++) {
                const Vec3<double> u = spp_min_image(P[g_keys[j].pidx].Pos, ctr) * inv_half;
                double du[3] = {u[0] - u_mean[0], u[1] - u_mean[1], u[2] - u_mean[2]};
                for(int a = 0; a < 3; a++)
                    for(int b = 0; b < 3; b++)
                        u_cov[a][b] += du[a] * du[b];
            }
            for(int a = 0; a < 3; a++)
                for(int b = 0; b < 3; b++)
                    u_cov[a][b] /= n_pop;

            int max_sub = 0;
            for(int q = 0; q < 512; q++) {if(c8[q] > max_sub) max_sub = c8[q];}
            for(int q = 0; q < 729; q++) {if(c9[q] > max_sub) max_sub = c9[q];}
            const double mean_c = (double)n_pop / 512.0;
            const double thresh_sub = std::max(5.0, mean_c + 4.5 * sqrt(std::max(mean_c, 0.25)) + 0.5 * mean_c);
            const double eig_ratio = min_over_max_eig_3x3(u_cov);

            if(max_sub > thresh_sub || eig_ratio < SPP_MIN_EIG_3D) {
                if(max_sub > thresh_sub)    {g_pend.pre_vox++;}
                if(eig_ratio < SPP_MIN_EIG_3D) {g_pend.pre_3d++;}
                /* Do NOT promote rejected clumps/planar sheets to coarser cubes. */
                s = e;
                continue;
            }

            /* Deterministic strided selection of 24 fit + 8 holdout anchors */
            SppPatchEntry pe;
            pe.ctr   = ctr;
            pe.dx    = dx;
            pe.level = lvl;
            is_anch.assign(n_pop, 0);
            int nf = 0, nh = 0;
            for(int k = 0; k < SPP_N_ANCH; k++) {
                int loc = (int)(((long long)k * n_pop + n_pop / 2) / SPP_N_ANCH);
                if(loc >= n_pop) {loc = n_pop - 1;}
                while(is_anch[loc]) {loc = (loc + 1) % n_pop;}
                is_anch[loc] = 1;
                const int pidx = g_keys[s + loc].pidx;
                if((k % 4) == 3 && nh < SPP_N_HOLD) {
                    pe.hold_anch[nh++] = pidx;
                } else if(nf < SPP_N_FIT) {
                    pe.fit_anch[nf++] = pidx;
                }
            }
            if(nf != SPP_N_FIT || nh != SPP_N_HOLD) {
                s = e;
                continue;
            }

            pe.skipped.reserve(n_pop - SPP_N_ANCH);
            for(int loc = 0; loc < n_pop; loc++) {
                if(!is_anch[loc]) {
                    const int pidx = g_keys[s + loc].pidx;
                    pe.skipped.push_back(pidx);
                    processed_flag[pidx] = 1; /* suppress during primary walk */
                }
            }
            g_patches.push_back(std::move(pe));
            s = e;
        }
        g_keys.swap(g_left);
    }
    g_pend.t_sel = timediff(t0, my_second());
}

int ml_sfp_sparse_fit_and_fill(unsigned char *processed_flag)
{
    const int n_patches = (int)g_patches.size();
    if(n_patches == 0) {return 0;}
    const double t0 = my_second();

    int n_fallback = 0;
    long long s_tot = n_patches, s_acc = 0, s_rej = 0;
    long long s_saved = 0, s_anch = 0, s_fallb = 0;
    long long r_nan = 0, r_fit = 0, r_med = 0, r_gen = 0, r_bias = 0, r_coh = 0, r_var = 0, r_untrim = 0, r_phi = 0;
    std::vector<unsigned char> patch_acc(n_patches, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) \
    reduction(+:n_fallback,s_acc,s_rej,s_saved,s_anch,s_fallb,r_nan,r_fit,r_med,r_gen,r_bias,r_coh,r_var,r_untrim,r_phi)
#endif
    for(int p = 0; p < n_patches; p++) {
        const SppPatchEntry &pe = g_patches[p];
        s_anch += SPP_N_ANCH;
        const double half_dx = 0.5 * pe.dx;
        const double inv_half = 1.0 / half_dx;

        /* P0-3: Verify every fit & holdout anchor completed primary walk with finite GravAccel */
        bool anchors_ok = true;
        Vec3<double> u_fit[SPP_N_FIT], a_fit[SPP_N_FIT];
        Vec3<double> u_hold[SPP_N_HOLD], a_hold[SPP_N_HOLD];
        for(int k = 0; k < SPP_N_FIT; k++) {
            const int idx = pe.fit_anch[k];
            if(!processed_flag[idx] || !std::isfinite(P[idx].GravAccel[0]) ||
               !std::isfinite(P[idx].GravAccel[1]) || !std::isfinite(P[idx].GravAccel[2])) {
                anchors_ok = false; break;
            }
#ifdef EVALPOTENTIAL
            if(!std::isfinite(P[idx].Potential)) {anchors_ok = false; break;}
#endif
            u_fit[k] = spp_min_image(P[idx].Pos, pe.ctr) * inv_half;
            a_fit[k] = P[idx].GravAccel;
        }
        if(anchors_ok) {
            for(int k = 0; k < SPP_N_HOLD; k++) {
                const int idx = pe.hold_anch[k];
                if(!processed_flag[idx] || !std::isfinite(P[idx].GravAccel[0]) ||
                   !std::isfinite(P[idx].GravAccel[1]) || !std::isfinite(P[idx].GravAccel[2])) {
                    anchors_ok = false; break;
                }
#ifdef EVALPOTENTIAL
                if(!std::isfinite(P[idx].Potential)) {anchors_ok = false; break;}
#endif
                u_hold[k] = spp_min_image(P[idx].Pos, pe.ctr) * inv_half;
                a_hold[k] = P[idx].GravAccel;
            }
        }

        double coef[SPP_N_PARAMS];
        bool accepted = false;
        double phi0 = 0.0;

        if(!anchors_ok) {
            r_nan++;
        } else if(!fit_phi3_huber_sp(u_fit, a_fit, coef)) {
            r_fit++;
        } else {
            double rn_f[SPP_N_FIT], rn_h[SPP_N_HOLD], pn_h[SPP_N_HOLD];
            double pred_h[SPP_N_HOLD][3], res_h[SPP_N_HOLD][3];
            double a_bar[3] = {0.0, 0.0, 0.0};
            double G[3][SPP_N_PARAMS];
            for(int k = 0; k < SPP_N_FIT; k++) {
                eval_grad_only_sp(u_fit[k], G);
                double p0 = 0.0, p1 = 0.0, p2 = 0.0;
                for(int m = 0; m < SPP_N_PARAMS; m++) {
                    p0 += G[0][m] * coef[m]; p1 += G[1][m] * coef[m]; p2 += G[2][m] * coef[m];
                }
                double rx = p0 - a_fit[k][0], ry = p1 - a_fit[k][1], rz = p2 - a_fit[k][2];
                rn_f[k] = sqrt(rx*rx + ry*ry + rz*rz);
            }
            for(int k = 0; k < SPP_N_HOLD; k++) {
                eval_grad_only_sp(u_hold[k], G);
                for(int d = 0; d < 3; d++) {
                    double s = 0.0;
                    for(int m = 0; m < SPP_N_PARAMS; m++) {s += G[d][m] * coef[m];}
                    pred_h[k][d] = s;
                    a_bar[d] += s / SPP_N_HOLD;
                    res_h[k][d] = s - a_hold[k][d];
                }
                pn_h[k] = sqrt(pred_h[k][0]*pred_h[k][0] + pred_h[k][1]*pred_h[k][1] + pred_h[k][2]*pred_h[k][2]);
                rn_h[k] = sqrt(res_h[k][0]*res_h[k][0] + res_h[k][1]*res_h[k][1] + res_h[k][2]*res_h[k][2]);
            }
            std::sort(rn_f, rn_f + SPP_N_FIT);
            double rn_h_s[SPP_N_HOLD];
            memcpy(rn_h_s, rn_h, sizeof(rn_h));
            std::sort(rn_h_s, rn_h_s + SPP_N_HOLD);
            std::sort(pn_h, pn_h + SPP_N_HOLD);
            const double a_scale = std::max(pn_h[SPP_N_HOLD / 2], 1.0e-30);
            const double rel_fit = rn_f[SPP_N_FIT / 2] / a_scale;
            const double rel_med = rn_h_s[SPP_N_HOLD / 2] / a_scale;
            const double rel_max = rn_h_s[SPP_N_HOLD - 1] / a_scale;
            const double gen_ratio = rel_med / std::max(rel_fit, 1.0e-4);

            int worst = 0;
            for(int k = 1; k < SPP_N_HOLD; k++) {if(rn_h[k] > rn_h[worst]) worst = k;}
            const int Kt = SPP_N_HOLD - 1;
            double bias[3] = {0.0, 0.0, 0.0};
            double XTX[16] = {0.0}, XTr[4][3] = {{0.0}};
            double ss_tot = 1.0e-30;
            for(int k = 0; k < SPP_N_HOLD; k++) {
                if(k == worst) {continue;}
                double xrow[4] = {1.0, u_hold[k][0], u_hold[k][1], u_hold[k][2]};
                for(int d = 0; d < 3; d++) {
                    bias[d] += res_h[k][d] / Kt;
                    ss_tot += res_h[k][d] * res_h[k][d];
                }
                for(int a = 0; a < 4; a++) {
                    for(int b = 0; b < 4; b++) {XTX[a * 4 + b] += xrow[a] * xrow[b];}
                    for(int d = 0; d < 3; d++) {XTr[a][d] += xrow[a] * res_h[k][d];}
                }
            }
            for(int a = 0; a < 4; a++) {XTX[a * 4 + a] += 1.0e-2;}
            const double rel_bias = sqrt(bias[0]*bias[0] + bias[1]*bias[1] + bias[2]*bias[2]) / a_scale;

            double coh_c[4][3] = {{0.0}};
            bool ok_coh = true;
            for(int d = 0; d < 3; d++) {
                double rhs[4] = {XTr[0][d], XTr[1][d], XTr[2][d], XTr[3][d]};
                double sol[4] = {0.0};
                if(!solve_spd_cholesky(XTX, rhs, sol, 4)) {ok_coh = false; break;}
                for(int a = 0; a < 4; a++) {coh_c[a][d] = sol[a];}
            }
            double ss_lin = 0.0;
            if(ok_coh) {
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    if(k == worst) {continue;}
                    double xrow[4] = {1.0, u_hold[k][0], u_hold[k][1], u_hold[k][2]};
                    for(int d = 0; d < 3; d++) {
                        double v = 0.0;
                        for(int a = 0; a < 4; a++) {v += xrow[a] * coh_c[a][d];}
                        ss_lin += v * v;
                    }
                }
            }
            const double rel_coh = ok_coh ? (sqrt(std::max(ss_lin - (4.0 / Kt) * ss_tot, 0.0) / Kt) / a_scale) : 1.0;

            double a_var = 0.0;
            for(int k = 0; k < SPP_N_HOLD; k++) {
                double dx0 = pred_h[k][0] - a_bar[0], dx1 = pred_h[k][1] - a_bar[1], dx2 = pred_h[k][2] - a_bar[2];
                double v = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2) / a_scale;
                if(v > a_var) {a_var = v;}
            }

            bool p_phi = true;
#ifdef EVALPOTENTIAL
            /* Fit constant gauge offset phi0 via median over 24 fit anchors, then verify on 8 holdouts */
            double phi0_arr[SPP_N_FIT], phi_abs[SPP_N_HOLD], phi_err[SPP_N_HOLD];
            double Pv[SPP_N_PARAMS], Gtmp[3][SPP_N_PARAMS], Htmp[6][SPP_N_PARAMS];
            for(int k = 0; k < SPP_N_FIT; k++) {
                eval_basis_point_sp(u_fit[k], Pv, Gtmp, Htmp);
                double psi = 0.0;
                for(int m = 0; m < SPP_N_PARAMS; m++) {psi += Pv[m] * coef[m];}
                phi0_arr[k] = P[pe.fit_anch[k]].Potential + half_dx * psi;
            }
            std::sort(phi0_arr, phi0_arr + SPP_N_FIT);
            phi0 = 0.5 * (phi0_arr[SPP_N_FIT / 2 - 1] + phi0_arr[SPP_N_FIT / 2]);
            for(int k = 0; k < SPP_N_HOLD; k++) {
                eval_basis_point_sp(u_hold[k], Pv, Gtmp, Htmp);
                double psi = 0.0;
                for(int m = 0; m < SPP_N_PARAMS; m++) {psi += Pv[m] * coef[m];}
                double pred_phi = phi0 - half_dx * psi;
                double true_phi = P[pe.hold_anch[k]].Potential;
                phi_err[k] = fabs(pred_phi - true_phi);
                phi_abs[k] = fabs(true_phi);
            }
            std::sort(phi_err, phi_err + SPP_N_HOLD);
            std::sort(phi_abs, phi_abs + SPP_N_HOLD);
            const double phi_scale = std::max(phi_abs[SPP_N_HOLD / 2], half_dx * a_scale + 1.0e-30);
            p_phi = (phi_err[SPP_N_HOLD / 2] / phi_scale <= SPP_MAX_PHI_REL);
#endif

            const bool p_med    = (rel_med <= SPP_MAX_REL_MED);
            const bool p_gen    = (gen_ratio <= SPP_MAX_GEN_R) || (rel_med <= SPP_GEN_BYPASS);
            const bool p_bias   = (rel_bias <= std::max(0.020, 2.2 * rel_med / sqrt((double)Kt))) && (rel_bias <= SPP_MAX_REL_BIAS);
            const bool p_coh    = (rel_coh <= SPP_MAX_REL_COH);
            const bool p_var    = (a_var <= SPP_MAX_A_VAR);
            const bool p_untrim = (rel_max <= SPP_MAX_UNTRIM);
            accepted = (p_med && p_gen && p_bias && p_coh && p_var && p_untrim && p_phi);
            if(!accepted) {
                if(!p_med)    r_med++;
                if(!p_gen)    r_gen++;
                if(!p_bias)   r_bias++;
                if(!p_coh)    r_coh++;
                if(!p_var)    r_var++;
                if(!p_untrim) r_untrim++;
                if(!p_phi)    r_phi++;
            }
        }

        if(!accepted) {
            s_rej++;
            for(int idx : pe.skipped) {
                processed_flag[idx] = 0; /* unmask for exact fallback walk */
                n_fallback++;
                s_fallb++;
            }
            continue;
        }

        /* Accepted: synthesize smooth GravAccel, TidalTensor, Potential for all skipped targets */
        patch_acc[p] = 1;
        s_acc++;
        s_saved += (long long)pe.skipped.size();
        for(int idx : pe.skipped) {
            const Vec3<double> u = spp_min_image(P[idx].Pos, pe.ctr) * inv_half;
            double Pv[SPP_N_PARAMS], G[3][SPP_N_PARAMS], H[6][SPP_N_PARAMS];
            eval_basis_point_sp(u, Pv, G, H);
            double psi = 0.0;
            double ap[3] = {0.0, 0.0, 0.0};
            double hp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for(int m = 0; m < SPP_N_PARAMS; m++) {
                const double cm = coef[m];
                psi += Pv[m] * cm;
                ap[0] += G[0][m] * cm; ap[1] += G[1][m] * cm; ap[2] += G[2][m] * cm;
                for(int r = 0; r < 6; r++) {hp[r] += H[r][m] * cm;}
            }
            P[idx].GravAccel = Vec3<double>{ap[0], ap[1], ap[2]};
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            P[idx].tidal_tensorps[0][0] = hp[0] * inv_half;
            P[idx].tidal_tensorps[1][1] = hp[1] * inv_half;
            P[idx].tidal_tensorps[2][2] = hp[2] * inv_half;
            P[idx].tidal_tensorps[0][1] = P[idx].tidal_tensorps[1][0] = hp[3] * inv_half;
            P[idx].tidal_tensorps[0][2] = P[idx].tidal_tensorps[2][0] = hp[4] * inv_half;
            P[idx].tidal_tensorps[1][2] = P[idx].tidal_tensorps[2][1] = hp[5] * inv_half;
#endif
#ifdef EVALPOTENTIAL
            P[idx].Potential = phi0 - half_dx * psi;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
            P[idx].GravJerk = Vec3<double>{0.0, 0.0, 0.0};
#endif
        }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
#ifdef _OPENMP
#pragma omp critical(ml_spp_synth_guard)
#endif
        {
            g_synth_indices.insert(g_synth_indices.end(), pe.skipped.begin(), pe.skipped.end());
        }
#endif
    }

    for(int p = 0; p < n_patches; p++) {
        const int l = g_patches[p].level;
        if(l >= 0 && l < SPP_N_LEVELS) {
            if(patch_acc[p]) {g_pend.lvl_acc[l]++;} else {g_pend.lvl_rej[l]++;}
        }
    }
    g_pend.tot      = s_tot;
    g_pend.acc      = s_acc;
    g_pend.rej      = s_rej;
    g_pend.saved    = s_saved;
    g_pend.anch     = s_anch;
    g_pend.fallb    = s_fallb;
    g_pend.r_nan    = r_nan;
    g_pend.r_fit    = r_fit;
    g_pend.r_med    = r_med;
    g_pend.r_gen    = r_gen;
    g_pend.r_bias   = r_bias;
    g_pend.r_coh    = r_coh;
    g_pend.r_var    = r_var;
    g_pend.r_untrim = r_untrim;
    g_pend.r_phi    = r_phi;
    g_patches.clear();
    g_pend.t_fit = timediff(t0, my_second());
    return n_fallback;
}

void ml_sfp_sparse_post_finalize(void)
{
    g_calls++;
    if(g_pend.active) {
        g_stat_cand     += g_pend.cand;
        g_stat_tot      += g_pend.tot;
        g_stat_acc      += g_pend.acc;
        g_stat_rej      += g_pend.rej;
        g_stat_pre_vox  += g_pend.pre_vox;
        g_stat_pre_3d   += g_pend.pre_3d;
        g_stat_saved    += g_pend.saved;
        g_stat_anch     += g_pend.anch;
        g_stat_fallb    += g_pend.fallb;
        g_stat_r_nan    += g_pend.r_nan;
        g_stat_r_fit    += g_pend.r_fit;
        g_stat_r_med    += g_pend.r_med;
        g_stat_r_gen    += g_pend.r_gen;
        g_stat_r_bias   += g_pend.r_bias;
        g_stat_r_coh    += g_pend.r_coh;
        g_stat_r_var    += g_pend.r_var;
        g_stat_r_untrim += g_pend.r_untrim;
        g_stat_r_phi    += g_pend.r_phi;
        for(int l = 0; l < SPP_N_LEVELS; l++) {
            g_stat_lvl_acc[l] += g_pend.lvl_acc[l];
            g_stat_lvl_rej[l] += g_pend.lvl_rej[l];
        }
        g_time_sel += g_pend.t_sel;
        g_time_fit += g_pend.t_fit;
        g_pend = SppPending{};
    }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    for(int idx : g_synth_indices) {
        P[idx].time_since_last_treeforce = 1.0e30; /* force fresh walk on next eligible call */
    }
    g_synth_indices.clear();
#endif
    if(g_calls > 0 && (g_calls % 200) == 0) {print_spp_summary();}
}

void ml_sfp_sparse_finalize(void)
{
    print_spp_summary();
}

#else

void ml_sfp_sparse_select(const std::vector<int> &, unsigned char *) {}
int  ml_sfp_sparse_fit_and_fill(unsigned char *) { return 0; }
void ml_sfp_sparse_post_finalize(void) {}
void ml_sfp_sparse_finalize(void) {}

#endif /* ML_SHARED_FIELD_PATCHES && ML_SFP_SPARSE_POISSON */
