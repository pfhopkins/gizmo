/* Read-only shadow occupancy & accuracy probe for Sparse Poisson-Aware
 * Smooth Field Patches (ML_SFP_SPARSE_SHADOW).
 * Zero particle/force modifications; bit-exact baseline preservation. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <unordered_map>
#include <algorithm>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../gravity/gravity_box_distance.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
#include "../gravity/pm_highres_region.h"
#endif

#ifdef ML_SFP_SPARSE_SHADOW

#include "sfp_sparse_shadow.h"

namespace {

constexpr int    SP_N_FIT     = 24;
constexpr int    SP_N_HOLD    = 8;
constexpr int    SP_N_ANCH    = SP_N_FIT + SP_N_HOLD;
constexpr int    SP_N_PARAMS  = 19;    /* curl-free Phi_3 (degree 1..3 in 3D) */
constexpr int    SP_MIN_POP   = 64;    /* minimum active targets per sparse cube */
constexpr int    SP_N_LEVELS  = 10;    /* dx = {2, 4, 8, ..., 1024} * h_soft */
constexpr double SP_BASE_MULT = 2.0;   /* L0_sparse = 2.0 * h_soft */
constexpr double SP_RIDGE_LO  = 1.0e-6;
constexpr double SP_RIDGE_HI  = 1.0;
constexpr int    SP_N_IRLS    = 8;
constexpr double SP_CACHE_MAX_TDYN_FRAC = 0.10; /* S2 temporal reuse window <= 0.10 * tdyn */
constexpr size_t SP_CACHE_MAX_ENTRIES   = 8192;

struct Mono3D { int i, j, k, deg; };
static Mono3D g_monos[SP_N_PARAMS];
static bool g_monos_ready = false;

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

static inline double sp_particle_h(int i)
{
    double h = ForceSoftening_KernelRadius(i);
    if(!(h > 0.0)) {h = All.ForceSoftening[P[i].Type];}
    return h;
}

static inline bool sp_is_eligible(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t < 1 || t > 4) {return false;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    if(P[i].time_since_last_treeforce > 1.0001 * get_particle_timestep_in_physical(i, P)) {return false;}
#endif
#ifdef HERMITE_INTEGRATION
    if(eligible_for_hermite(i, P)) {return false;}
#endif
#ifdef SPECIAL_POINT_WEIGHTED_MOTION
    if(t == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {return false;}
#endif
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
    if(t == 3) {return false;}
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(t == 4) {return false;}
#endif
    return true;
}

struct SpKeyIdx
{
    int64_t ix, iy, iz;
    int     tag;
    int     pidx;
    double  dx;
};

static inline bool sp_key_less(const SpKeyIdx &a, const SpKeyIdx &b)
{
    if(a.tag != b.tag) {return a.tag < b.tag;}
    if(a.ix  != b.ix)  {return a.ix  < b.ix;}
    if(a.iy  != b.iy)  {return a.iy  < b.iy;}
    return a.iz < b.iz;
}

static inline bool sp_key_same(const SpKeyIdx &a, const SpKeyIdx &b)
{
    return (a.tag == b.tag) && (a.ix == b.ix) && (a.iy == b.iy) && (a.iz == b.iz);
}

struct CacheKey
{
    int64_t ix, iy, iz;
    int     tag;
    int     lvl;
    bool operator==(const CacheKey &o) const
    {
        return tag == o.tag && lvl == o.lvl && ix == o.ix && iy == o.iy && iz == o.iz;
    }
};

struct CacheKeyHash
{
    size_t operator()(const CacheKey &k) const noexcept
    {
        uint64_t h = (uint64_t)k.ix * 0x9e3779b97f4a7c15ULL;
        h ^= (uint64_t)k.iy * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)k.iz * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        h ^= ((uint64_t)(uint32_t)k.tag << 8) ^ (uint64_t)k.lvl;
        return (size_t)h;
    }
};

struct CachedPatch
{
    double ctr[3];
    double dx;
    double coef[SP_N_PARAMS];
    double a_scale;
    double t_fit;
    double tdyn_est;
};

/* Small dense SPD solve (N x N) via Cholesky (N <= 19). */
static bool solve_spd_cholesky(const double *A_in, const double *b, double *x, int n)
{
    double L[SP_N_PARAMS * SP_N_PARAMS];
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
    double y[SP_N_PARAMS];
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

static inline void eval_grad_row(const double u[3], double G[3][SP_N_PARAMS])
{
    double px[4] = {1.0, u[0], u[0] * u[0], u[0] * u[0] * u[0]};
    double py[4] = {1.0, u[1], u[1] * u[1], u[1] * u[1] * u[1]};
    double pz[4] = {1.0, u[2], u[2] * u[2], u[2] * u[2] * u[2]};
    for(int m = 0; m < SP_N_PARAMS; m++) {
        const int ix = g_monos[m].i, iy = g_monos[m].j, iz = g_monos[m].k;
        G[0][m] = (ix > 0) ? (-(double)ix * px[ix - 1] * py[iy] * pz[iz]) : 0.0;
        G[1][m] = (iy > 0) ? (-(double)iy * px[ix] * py[iy - 1] * pz[iz]) : 0.0;
        G[2][m] = (iz > 0) ? (-(double)iz * px[ix] * py[iy] * pz[iz - 1]) : 0.0;
    }
}

static inline void eval_phi3_accel(const double u[3], const double c[SP_N_PARAMS], double a_out[3])
{
    double G[3][SP_N_PARAMS];
    eval_grad_row(u, G);
    for(int d = 0; d < 3; d++) {
        double s = 0.0;
        for(int m = 0; m < SP_N_PARAMS; m++) {s += G[d][m] * c[m];}
        a_out[d] = s;
    }
}

/* 3x3 symmetric eigenvalues via Cardano / Jacobi (small helper for 3D support check). */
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
    double e0 = A[0][0], e1 = A[1][1], e2 = A[2][2];
    double emn = std::min(e0, std::min(e1, e2));
    double emx = std::max(e0, std::max(e1, e2));
    if(!(emx > 1.0e-30)) {return 0.0;}
    return std::max(0.0, emn) / emx;
}

static bool fit_phi3_huber(const double u_fit[SP_N_FIT][3],
                           const double a_fit[SP_N_FIT][3],
                           double c_out[SP_N_PARAMS])
{
    double G_all[SP_N_FIT][3][SP_N_PARAMS];
    double an_arr[SP_N_FIT];
    for(int k = 0; k < SP_N_FIT; k++) {
        eval_grad_row(u_fit[k], G_all[k]);
        an_arr[k] = sqrt(a_fit[k][0]*a_fit[k][0] + a_fit[k][1]*a_fit[k][1] + a_fit[k][2]*a_fit[k][2]);
    }
    std::sort(an_arr, an_arr + SP_N_FIT);
    double a_scale = an_arr[SP_N_FIT / 2] + 1.0e-30;

    double w[SP_N_FIT];
    for(int k = 0; k < SP_N_FIT; k++) {w[k] = 1.0;}
    double ATA[SP_N_PARAMS * SP_N_PARAMS];
    double ATy[SP_N_PARAMS];

    for(int iter = 0; iter <= SP_N_IRLS; iter++) {
        memset(ATA, 0, sizeof(ATA));
        memset(ATy, 0, sizeof(ATy));
        for(int k = 0; k < SP_N_FIT; k++) {
            const double wk = w[k];
            for(int d = 0; d < 3; d++) {
                const double yd = a_fit[k][d];
                for(int m = 0; m < SP_N_PARAMS; m++) {
                    const double gm = G_all[k][d][m];
                    if(gm == 0.0) {continue;}
                    const double wgm = wk * gm;
                    ATy[m] += wgm * yd;
                    for(int n = 0; n <= m; n++) {
                        ATA[m * SP_N_PARAMS + n] += wgm * G_all[k][d][n];
                    }
                }
            }
        }
        for(int m = 0; m < SP_N_PARAMS; m++) {
            ATA[m * SP_N_PARAMS + m] += (g_monos[m].deg >= 3) ? SP_RIDGE_HI : SP_RIDGE_LO;
            for(int n = m + 1; n < SP_N_PARAMS; n++) {
                ATA[m * SP_N_PARAMS + n] = ATA[n * SP_N_PARAMS + m];
            }
        }
        if(!solve_spd_cholesky(ATA, ATy, c_out, SP_N_PARAMS)) {return false;}
        if(iter == SP_N_IRLS) {break;}
        double rn[SP_N_FIT], rn_s[SP_N_FIT];
        for(int k = 0; k < SP_N_FIT; k++) {
            double pred[3] = {0.0, 0.0, 0.0};
            for(int d = 0; d < 3; d++)
                for(int m = 0; m < SP_N_PARAMS; m++)
                    pred[d] += G_all[k][d][m] * c_out[m];
            double rx = pred[0] - a_fit[k][0], ry = pred[1] - a_fit[k][1], rz = pred[2] - a_fit[k][2];
            rn[k] = sqrt(rx*rx + ry*ry + rz*rz);
            rn_s[k] = rn[k];
        }
        std::sort(rn_s, rn_s + SP_N_FIT);
        double delta = std::max(1.345 * rn_s[SP_N_FIT / 2], 1.0e-12 * a_scale);
        for(int k = 0; k < SP_N_FIT; k++) {
            w[k] = (rn[k] <= delta) ? 1.0 : (delta / std::max(rn[k], 1.0e-30));
        }
    }
    return true;
}

/* Error histogram bins: <0.01, <0.02, <0.05, <0.10, <0.15, <0.25, <0.50, >=0.50 */
constexpr int N_ERR_BINS = 8;
static const double ERR_EDGES[N_ERR_BINS - 1] = {0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50};

struct ErrStats
{
    long long count = 0;
    long long bins[N_ERR_BINS] = {0};
    double    max_err = 0.0;
    void add(double e)
    {
        count++;
        if(e > max_err) {max_err = e;}
        int b = N_ERR_BINS - 1;
        for(int i = 0; i < N_ERR_BINS - 1; i++) {
            if(e < ERR_EDGES[i]) {b = i; break;}
        }
        bins[b]++;
    }
};

static std::unordered_map<CacheKey, CachedPatch, CacheKeyHash> g_cache;
static std::vector<SpKeyIdx> g_keys, g_left;
static long long g_calls = 0;
static long long g_elig_tot = 0;
static long long g_elig_by_rung[3] = {0, 0, 0};     /* <256, 256..4095, >=4096 */
static long long g_s1_saved_by_rung[3] = {0, 0, 0};
static long long g_s2_saved_by_rung[3] = {0, 0, 0};
static long long g_crit_elig_sum = 0;
static long long g_crit_after_s1_sum = 0;
static long long g_crit_after_s12_sum = 0;
static long long g_s1_patches = 0, g_s1_pre_rej_vox = 0, g_s1_pre_rej_3d = 0;
static long long g_s1_acc = 0, g_s1_rej = 0;
static long long g_s1_rej_med = 0, g_s1_rej_gen = 0, g_s1_rej_bias = 0, g_s1_rej_coh = 0, g_s1_rej_var = 0;
static long long g_s1_lvl_acc[SP_N_LEVELS] = {0}, g_s1_lvl_rej[SP_N_LEVELS] = {0};
static long long g_s2_hits = 0, g_s2_stale = 0;
static ErrStats  g_err_s1, g_err_s2;

static void print_err_hist(const char *tag, const long long glob_bins[N_ERR_BINS], long long glob_cnt, double glob_max)
{
    if(glob_cnt <= 0) {return;}
    printf("  %s err(|da|/|a|, N=%lld, max=%.3f): <1%%=%.1f%% <2%%=%.1f%% <5%%=%.1f%% <10%%=%.1f%% <15%%=%.1f%% <25%%=%.1f%% <50%%=%.1f%% >=50%%=%.1f%%\n",
           tag, glob_cnt, glob_max,
           100.0 * glob_bins[0] / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1]) / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1] + glob_bins[2]) / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1] + glob_bins[2] + glob_bins[3]) / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1] + glob_bins[2] + glob_bins[3] + glob_bins[4]) / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1] + glob_bins[2] + glob_bins[3] + glob_bins[4] + glob_bins[5]) / glob_cnt,
           100.0 * (glob_bins[0] + glob_bins[1] + glob_bins[2] + glob_bins[3] + glob_bins[4] + glob_bins[5] + glob_bins[6]) / glob_cnt,
           100.0 * glob_bins[7] / glob_cnt);
}

static void print_shadow_summary(void)
{
    long long loc[26 + 2 * SP_N_LEVELS + 2 * N_ERR_BINS] = {
        g_elig_tot,
        g_elig_by_rung[0], g_elig_by_rung[1], g_elig_by_rung[2],
        g_s1_saved_by_rung[0], g_s1_saved_by_rung[1], g_s1_saved_by_rung[2],
        g_s2_saved_by_rung[0], g_s2_saved_by_rung[1], g_s2_saved_by_rung[2],
        g_s1_patches, g_s1_pre_rej_vox, g_s1_pre_rej_3d,
        g_s1_acc, g_s1_rej,
        g_s1_rej_med, g_s1_rej_gen, g_s1_rej_bias, g_s1_rej_coh, g_s1_rej_var,
        g_s2_hits, g_s2_stale,
        g_err_s1.count, g_err_s2.count,
        0, 0
    };
    int off = 26;
    for(int l = 0; l < SP_N_LEVELS; l++) {loc[off++] = g_s1_lvl_acc[l];}
    for(int l = 0; l < SP_N_LEVELS; l++) {loc[off++] = g_s1_lvl_rej[l];}
    for(int b = 0; b < N_ERR_BINS; b++)  {loc[off++] = g_err_s1.bins[b];}
    for(int b = 0; b < N_ERR_BINS; b++)  {loc[off++] = g_err_s2.bins[b];}

    const int ntot = off;
    std::vector<long long> glob(ntot, 0);
    MPI_Reduce(loc, glob.data(), ntot, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double lmax[2] = {g_err_s1.max_err, g_err_s2.max_err};
    double gmax[2] = {0.0, 0.0};
    MPI_Reduce(lmax, gmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if(ThisTask == 0 && glob[0] > 0) {
        long long elig = glob[0];
        long long s1_sav = glob[4] + glob[5] + glob[6];
        long long s2_sav = glob[7] + glob[8] + glob[9];
        printf("ML_SFP_SPARSE_SHADOW summary (calls=%lld): elig=%lld | S1_saved=%lld (%.1f%%, %.2fx) | S1+S2_saved=%lld (%.1f%%, %.2fx)\n",
               g_calls, elig,
               s1_sav, 100.0 * s1_sav / elig, (double)elig / std::max(elig - s1_sav, 1LL),
               s1_sav + s2_sav, 100.0 * (s1_sav + s2_sav) / elig, (double)elig / std::max(elig - s1_sav - s2_sav, 1LL));
        printf("  Critical-rank (max over ranks/call): elig=%lld -> after_S1=%lld (%.2fx) -> after_S1+S2=%lld (%.2fx)\n",
               g_crit_elig_sum, g_crit_after_s1_sum,
               (double)g_crit_elig_sum / std::max(g_crit_after_s1_sum, 1LL),
               g_crit_after_s12_sum,
               (double)g_crit_elig_sum / std::max(g_crit_after_s12_sum, 1LL));
        printf("  By rung occupancy [deep<256 / mid 256..4k / coarse>=4k]:\n");
        for(int r = 0; r < 3; r++) {
            const char *rn = (r == 0) ? "deep  " : ((r == 1) ? "mid   " : "coarse");
            long long er = glob[1 + r], s1r = glob[4 + r], s2r = glob[7 + r];
            if(er > 0) {
                printf("    %s: elig=%lld (%.1f%%) | S1=%.1f%% | S2=%.1f%% | S1+S2=%.1f%%\n",
                       rn, er, 100.0 * er / elig,
                       100.0 * s1r / er, 100.0 * s2r / er, 100.0 * (s1r + s2r) / er);
            }
        }
        printf("  S1 patches=%lld (pre_rej: vox=%lld 3d=%lld | acc=%lld rej=%lld [med=%lld gen=%lld bias=%lld coh=%lld var=%lld]) | S2 cache(hits=%lld stale=%lld)\n",
               glob[10], glob[11], glob[12], glob[13], glob[14],
               glob[15], glob[16], glob[17], glob[18], glob[19],
               glob[20], glob[21]);
        printf("  S1 levels(acc/rej):");
        for(int l = 0; l < SP_N_LEVELS; l++) {
            printf(" L%d(%.0fh)=%lld/%lld", l, SP_BASE_MULT * (double)(1 << l), glob[26 + l], glob[26 + SP_N_LEVELS + l]);
        }
        printf("\n");
        print_err_hist("S1_same_step", &glob[26 + 2 * SP_N_LEVELS], glob[22], gmax[0]);
        print_err_hist("S2_temp_cache", &glob[26 + 2 * SP_N_LEVELS + N_ERR_BINS], glob[23], gmax[1]);
        fflush(stdout);
    }
}

} /* anonymous namespace */

void ml_sfp_sparse_shadow_probe(void)
{
    if(All.NumCurrentTiStep == 0) {return;}
    init_monos();
    g_calls++;

    /* Collect all active eligible fresh-walk collisionless particles on this rank */
    g_keys.clear();
    const int n_act = (int)ActiveParticleList.size();
    for(int a = 0; a < n_act; a++) {
        const int i = ActiveParticleList[a];
        if(!TimeBinActive[P[i].TimeBin]) {continue;}
        if(!sp_is_eligible(i)) {continue;}
        double h = sp_particle_h(i);
        if(!(h > 0.0)) {continue;}
        int pm_reg = 0;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(P[i].Type, P[i].Pos)) {pm_reg = 1;}
#endif
        int qh = (int)floor(16.0 * log2(h) + 0.5);
        int tag = (((P[i].Type << 1) | pm_reg) << 16) | (qh & 0xFFFF);
        double dx0 = SP_BASE_MULT * h;
        SpKeyIdx k;
        k.pidx = i;
        k.tag  = tag;
        k.dx   = dx0;
        k.ix   = (int64_t)floor(P[i].Pos[0] / dx0);
        k.iy   = (int64_t)floor(P[i].Pos[1] / dx0);
        k.iz   = (int64_t)floor(P[i].Pos[2] / dx0);
        g_keys.push_back(k);
    }

    const long long n_elig = (long long)g_keys.size();
    g_elig_tot += n_elig;
    const int rung_bin = (n_elig < 256) ? 0 : ((n_elig < 4096) ? 1 : 2);
    g_elig_by_rung[rung_bin] += n_elig;

    long long s1_saved_this = 0;
    long long s2_saved_this = 0;

    /* Bottom-up greedy sparse bucketization across SP_N_LEVELS */
    for(int lvl = 0; lvl < SP_N_LEVELS && (int)g_keys.size() >= SP_MIN_POP; lvl++) {
        if(lvl > 0) {
            size_t write = 0;
            for(size_t j = 0; j < g_keys.size(); j++) {
                SpKeyIdx k = g_keys[j];
                k.dx *= 2.0;
                if(All.BoxSize > 0.0 && k.dx > 0.25 * All.BoxSize) {continue;}
                k.ix = (int64_t)floor(P[k.pidx].Pos[0] / k.dx);
                k.iy = (int64_t)floor(P[k.pidx].Pos[1] / k.dx);
                k.iz = (int64_t)floor(P[k.pidx].Pos[2] / k.dx);
                g_keys[write++] = k;
            }
            g_keys.resize(write);
            if((int)g_keys.size() < SP_MIN_POP) {break;}
        }
        std::sort(g_keys.begin(), g_keys.end(), sp_key_less);
        g_left.clear();
        const size_t nk = g_keys.size();
        size_t s = 0;
        while(s < nk) {
            size_t e = s + 1;
            while(e < nk && sp_key_same(g_keys[s], g_keys[e])) {e++;}
            const int n_pop = (int)(e - s);
            if(n_pop < SP_MIN_POP) {
                for(size_t j = s; j < e; j++) {g_left.push_back(g_keys[j]);}
                s = e;
                continue;
            }
            g_s1_patches++;
            const double dx = g_keys[s].dx;
            const double half_dx = 0.5 * dx;
            const double inv_half = 1.0 / half_dx;
            const double ctr[3] = {
                ((double)g_keys[s].ix + 0.5) * dx,
                ((double)g_keys[s].iy + 0.5) * dx,
                ((double)g_keys[s].iz + 0.5) * dx
            };

            /* Pre-gate 1: dual-shifted 6x6x6 sub-voxel overdensity spike + 3D support */
            int c6[216] = {0};
            int c7[343] = {0};
            double u_mean[3] = {0.0, 0.0, 0.0};
            double u_cov[3][3] = {{0.0}};
            for(size_t j = s; j < e; j++) {
                int pi = g_keys[j].pidx;
                double ux = (P[pi].Pos[0] - ctr[0]) * inv_half;
                double uy = (P[pi].Pos[1] - ctr[1]) * inv_half;
                double uz = (P[pi].Pos[2] - ctr[2]) * inv_half;
                u_mean[0] += ux; u_mean[1] += uy; u_mean[2] += uz;
                int gx = std::max(0, std::min(5, (int)((ux + 1.0) * 3.0)));
                int gy = std::max(0, std::min(5, (int)((uy + 1.0) * 3.0)));
                int gz = std::max(0, std::min(5, (int)((uz + 1.0) * 3.0)));
                c6[gx * 36 + gy * 6 + gz]++;
                int sx = std::max(0, std::min(6, (int)((ux + 1.0) * 3.0 + 0.5)));
                int sy = std::max(0, std::min(6, (int)((uy + 1.0) * 3.0 + 0.5)));
                int sz = std::max(0, std::min(6, (int)((uz + 1.0) * 3.0 + 0.5)));
                c7[sx * 49 + sy * 7 + sz]++;
            }
            u_mean[0] /= n_pop; u_mean[1] /= n_pop; u_mean[2] /= n_pop;
            for(size_t j = s; j < e; j++) {
                int pi = g_keys[j].pidx;
                double du[3] = {
                    (P[pi].Pos[0] - ctr[0]) * inv_half - u_mean[0],
                    (P[pi].Pos[1] - ctr[1]) * inv_half - u_mean[1],
                    (P[pi].Pos[2] - ctr[2]) * inv_half - u_mean[2]
                };
                for(int a = 0; a < 3; a++)
                    for(int b = 0; b < 3; b++)
                        u_cov[a][b] += du[a] * du[b];
            }
            for(int a = 0; a < 3; a++)
                for(int b = 0; b < 3; b++)
                    u_cov[a][b] /= n_pop;

            int max_sub = 0;
            for(int q = 0; q < 216; q++) {if(c6[q] > max_sub) max_sub = c6[q];}
            for(int q = 0; q < 343; q++) {if(c7[q] > max_sub) max_sub = c7[q];}
            double mean_c = (double)n_pop / 216.0;
            double thresh_sub = std::max(10.0, mean_c + 4.5 * sqrt(std::max(mean_c, 1.0)) + 0.5 * mean_c);
            double eig_ratio = min_over_max_eig_3x3(u_cov);

            if(max_sub > thresh_sub || eig_ratio < 0.05) {
                if(max_sub > thresh_sub) {g_s1_pre_rej_vox++;}
                if(eig_ratio < 0.05)     {g_s1_pre_rej_3d++;}
                g_s1_rej++;
                g_s1_lvl_rej[lvl]++;
                /* Leave particles in g_left so S2 or coarser level doesn't miscount? No: do NOT promote rejected clumps to coarser! */
                s = e;
                continue;
            }

            /* Deterministic strided selection of 24 fit + 8 holdout anchors */
            double u_fit[SP_N_FIT][3], a_fit[SP_N_FIT][3];
            double u_hold[SP_N_HOLD][3], a_hold[SP_N_HOLD][3];
            std::vector<unsigned char> is_anch(n_pop, 0);
            int nf = 0, nh = 0;
            for(int k = 0; k < SP_N_ANCH; k++) {
                int loc = (int)(((long long)k * n_pop + n_pop / 2) / SP_N_ANCH);
                if(loc >= n_pop) {loc = n_pop - 1;}
                while(is_anch[loc]) {loc = (loc + 1) % n_pop;}
                is_anch[loc] = 1;
                int pi = g_keys[s + loc].pidx;
                double u[3] = {
                    (P[pi].Pos[0] - ctr[0]) * inv_half,
                    (P[pi].Pos[1] - ctr[1]) * inv_half,
                    (P[pi].Pos[2] - ctr[2]) * inv_half
                };
                if((k % 4) == 3 && nh < SP_N_HOLD) {
                    for(int d = 0; d < 3; d++) {u_hold[nh][d] = u[d]; a_hold[nh][d] = P[pi].GravAccel[d];}
                    nh++;
                } else if(nf < SP_N_FIT) {
                    for(int d = 0; d < 3; d++) {u_fit[nf][d] = u[d]; a_fit[nf][d] = P[pi].GravAccel[d];}
                    nf++;
                }
            }

            double coef[SP_N_PARAMS];
            bool ok_fit = (nf == SP_N_FIT && nh == SP_N_HOLD) && fit_phi3_huber(u_fit, a_fit, coef);
            bool accepted = false;
            double a_scale = 1.0e-30;

            if(ok_fit) {
                double rn_f[SP_N_FIT], rn_h[SP_N_HOLD], pn_h[SP_N_HOLD];
                double pred_h[SP_N_HOLD][3], res_h[SP_N_HOLD][3];
                double a_bar[3] = {0.0, 0.0, 0.0};
                for(int k = 0; k < SP_N_FIT; k++) {
                    double p[3]; eval_phi3_accel(u_fit[k], coef, p);
                    double rx = p[0] - a_fit[k][0], ry = p[1] - a_fit[k][1], rz = p[2] - a_fit[k][2];
                    rn_f[k] = sqrt(rx*rx + ry*ry + rz*rz);
                }
                for(int k = 0; k < SP_N_HOLD; k++) {
                    eval_phi3_accel(u_hold[k], coef, pred_h[k]);
                    pn_h[k] = sqrt(pred_h[k][0]*pred_h[k][0] + pred_h[k][1]*pred_h[k][1] + pred_h[k][2]*pred_h[k][2]);
                    for(int d = 0; d < 3; d++) {
                        a_bar[d] += pred_h[k][d] / SP_N_HOLD;
                        res_h[k][d] = pred_h[k][d] - a_hold[k][d];
                    }
                    rn_h[k] = sqrt(res_h[k][0]*res_h[k][0] + res_h[k][1]*res_h[k][1] + res_h[k][2]*res_h[k][2]);
                }
                std::sort(rn_f, rn_f + SP_N_FIT);
                double rn_h_s[SP_N_HOLD];
                memcpy(rn_h_s, rn_h, sizeof(rn_h));
                std::sort(rn_h_s, rn_h_s + SP_N_HOLD);
                std::sort(pn_h, pn_h + SP_N_HOLD);
                a_scale = std::max(pn_h[SP_N_HOLD / 2], 1.0e-30);
                double rel_fit = rn_f[SP_N_FIT / 2] / a_scale;
                double rel_med = rn_h_s[SP_N_HOLD / 2] / a_scale;
                double gen_ratio = rel_med / std::max(rel_fit, 1.0e-4);

                /* Trim single largest holdout residual norm */
                int worst = 0;
                for(int k = 1; k < SP_N_HOLD; k++) {if(rn_h[k] > rn_h[worst]) worst = k;}
                double bias[3] = {0.0, 0.0, 0.0};
                const int Kt = SP_N_HOLD - 1;
                double XTX[16] = {0.0}, XTr[4][3] = {{0.0}};
                double ss_tot = 1.0e-30;
                for(int k = 0; k < SP_N_HOLD; k++) {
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
                double rel_bias = sqrt(bias[0]*bias[0] + bias[1]*bias[1] + bias[2]*bias[2]) / a_scale;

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
                    for(int k = 0; k < SP_N_HOLD; k++) {
                        if(k == worst) {continue;}
                        double xrow[4] = {1.0, u_hold[k][0], u_hold[k][1], u_hold[k][2]};
                        for(int d = 0; d < 3; d++) {
                            double v = 0.0;
                            for(int a = 0; a < 4; a++) {v += xrow[a] * coh_c[a][d];}
                            ss_lin += v * v;
                        }
                    }
                }
                double rel_coh = ok_coh ? (sqrt(std::max(ss_lin - (4.0 / Kt) * ss_tot, 0.0) / Kt) / a_scale) : 1.0;

                double a_var = 0.0;
                for(int k = 0; k < SP_N_HOLD; k++) {
                    double dx0 = pred_h[k][0] - a_bar[0], dx1 = pred_h[k][1] - a_bar[1], dx2 = pred_h[k][2] - a_bar[2];
                    double v = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2) / a_scale;
                    if(v > a_var) {a_var = v;}
                }

                bool p_med  = (rel_med <= 0.12);
                bool p_gen  = (gen_ratio <= 2.5) || (rel_med <= 0.025);
                bool p_bias = (rel_bias <= std::max(0.020, 2.2 * rel_med / sqrt((double)Kt))) && (rel_bias <= 0.045);
                bool p_coh  = (rel_coh <= 0.050);
                bool p_var  = (a_var <= 0.70);
                accepted = (p_med && p_gen && p_bias && p_coh && p_var);
                if(!accepted) {
                    if(!p_med)  g_s1_rej_med++;
                    if(!p_gen)  g_s1_rej_gen++;
                    if(!p_bias) g_s1_rej_bias++;
                    if(!p_coh)  g_s1_rej_coh++;
                    if(!p_var)  g_s1_rej_var++;
                }
            }

            if(accepted) {
                g_s1_acc++;
                g_s1_lvl_acc[lvl]++;
                s1_saved_this += (n_pop - SP_N_ANCH);
                /* Exhaustively score ALL skipped targets against exact GIZMO GravAccel */
                for(int loc = 0; loc < n_pop; loc++) {
                    if(is_anch[loc]) {continue;}
                    int pi = g_keys[s + loc].pidx;
                    double u[3] = {
                        (P[pi].Pos[0] - ctr[0]) * inv_half,
                        (P[pi].Pos[1] - ctr[1]) * inv_half,
                        (P[pi].Pos[2] - ctr[2]) * inv_half
                    };
                    double ap[3]; eval_phi3_accel(u, coef, ap);
                    double ax = P[pi].GravAccel[0], ay = P[pi].GravAccel[1], az = P[pi].GravAccel[2];
                    double an = std::max(sqrt(ax*ax + ay*ay + az*az), 1.0e-30);
                    double de = sqrt((ap[0]-ax)*(ap[0]-ax) + (ap[1]-ay)*(ap[1]-ay) + (ap[2]-az)*(ap[2]-az)) / an;
                    g_err_s1.add(de);
                }
                /* Insert/refresh in rank-local temporal cache */
                if(g_cache.size() >= SP_CACHE_MAX_ENTRIES) {g_cache.clear();}
                CacheKey ck{g_keys[s].ix, g_keys[s].iy, g_keys[s].iz, g_keys[s].tag, lvl};
                CachedPatch cp;
                for(int d = 0; d < 3; d++) {cp.ctr[d] = ctr[d];}
                cp.dx = dx;
                memcpy(cp.coef, coef, sizeof(coef));
                cp.a_scale = a_scale;
                cp.t_fit = All.Time;
                cp.tdyn_est = sqrt(dx / std::max(a_scale, 1.0e-30));
                g_cache[ck] = cp;
            } else {
                g_s1_rej++;
                g_s1_lvl_rej[lvl]++;
            }
            s = e;
        }
        g_keys.swap(g_left);
    }

    /* Mode S2: For remaining unpatched active targets (e.g. deep low-occupancy rungs!),
     * check whether a fresh temporally-cached sparse patch exists from a recent busy rung. */
    if(!g_cache.empty() && !g_keys.empty()) {
        for(const auto &k : g_keys) {
            int pi = k.pidx;
            double h = sp_particle_h(pi);
            double dx = SP_BASE_MULT * h;
            for(int lvl = 0; lvl < SP_N_LEVELS; lvl++, dx *= 2.0) {
                CacheKey ck{
                    (int64_t)floor(P[pi].Pos[0] / dx),
                    (int64_t)floor(P[pi].Pos[1] / dx),
                    (int64_t)floor(P[pi].Pos[2] / dx),
                    k.tag, lvl
                };
                auto it = g_cache.find(ck);
                if(it == g_cache.end()) {continue;}
                const CachedPatch &cp = it->second;
                double age = All.Time - cp.t_fit;
                if(age > 0.0 && age <= SP_CACHE_MAX_TDYN_FRAC * cp.tdyn_est) {
                    double inv_h = 2.0 / cp.dx;
                    double u[3] = {
                        (P[pi].Pos[0] - cp.ctr[0]) * inv_h,
                        (P[pi].Pos[1] - cp.ctr[1]) * inv_h,
                        (P[pi].Pos[2] - cp.ctr[2]) * inv_h
                    };
                    if(fabs(u[0]) <= 1.0 && fabs(u[1]) <= 1.0 && fabs(u[2]) <= 1.0) {
                        double ap[3]; eval_phi3_accel(u, cp.coef, ap);
                        double ax = P[pi].GravAccel[0], ay = P[pi].GravAccel[1], az = P[pi].GravAccel[2];
                        double an = std::max(sqrt(ax*ax + ay*ay + az*az), 1.0e-30);
                        double de = sqrt((ap[0]-ax)*(ap[0]-ax) + (ap[1]-ay)*(ap[1]-ay) + (ap[2]-az)*(ap[2]-az)) / an;
                        g_err_s2.add(de);
                        g_s2_hits++;
                        s2_saved_this++;
                        break;
                    }
                } else if(age > SP_CACHE_MAX_TDYN_FRAC * cp.tdyn_est) {
                    g_s2_stale++;
                }
            }
        }
    }

    g_s1_saved_by_rung[rung_bin] += s1_saved_this;
    g_s2_saved_by_rung[rung_bin] += s2_saved_this;

    /* Critical-rank tracking across MPI ranks for this call */
    long long loc_c[3] = {n_elig, n_elig - s1_saved_this, n_elig - s1_saved_this - s2_saved_this};
    long long max_c[3] = {0, 0, 0};
    MPI_Reduce(loc_c, max_c, 3, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        g_crit_elig_sum      += max_c[0];
        g_crit_after_s1_sum  += max_c[1];
        g_crit_after_s12_sum += max_c[2];
    }

    if((g_calls % 200) == 0) {print_shadow_summary();}
}

void ml_sfp_sparse_shadow_finalize(void)
{
    print_shadow_summary();
}

#else

void ml_sfp_sparse_shadow_probe(void) {}
void ml_sfp_sparse_shadow_finalize(void) {}

#endif /* ML_SFP_SPARSE_SHADOW */
