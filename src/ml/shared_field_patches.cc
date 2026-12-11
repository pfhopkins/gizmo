/* Shared Softened-Field Spatial Patches (ML_SHARED_FIELD_PATCHES).
 *
 * Rank-local, zero-particle_data-overhead gravity tree-walk accelerator.
 * Requires COMPUTE_TIDAL_TENSOR_IN_GRAVTREE for the 8+2 anchor quartic
 * scalar-potential fit (compiles as a clean no-op when unavailable). */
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

#ifdef ML_SHARED_FIELD_PATCHES

#include "shared_field_patches.h"
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
#include "sfp_sparse_poisson.h"
#endif

#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)

namespace {

constexpr int    ML_SFP_MIN_POP      = 24;      /* minimum active targets in a cube to patch */
constexpr int    ML_SFP_N_FIT        = 8;       /* walked fit anchors per patch (8 * 9 = 72 eqs for 34 params) */
constexpr int    ML_SFP_N_HOLD       = 2;       /* walked holdout anchors per patch for OOD verification */
constexpr int    ML_SFP_N_ANCH       = ML_SFP_N_FIT + ML_SFP_N_HOLD;
constexpr int    ML_SFP_N_PARAMS     = 34;      /* degree 1..4 scalar-potential monomials in 3D */
constexpr int    ML_SFP_MAX_LEVELS   = 1;       /* L=0 (0.20*h_soft) only; L>=1 (0.40*h..25.6*h) empirically rejected (32% at L1, 0% at L2..L7) */
constexpr double ML_SFP_PATCH_FRAC   = 0.20;    /* base L=0 cube width = 0.20 * h_soft (deep inside softening core) */
constexpr double ML_SFP_ACC_TOL      = 0.005;   /* holdout max |da| / a_rms */
constexpr double ML_SFP_TID_TOL      = 0.020;   /* holdout max ||dT||_F / T_rms */
constexpr double ML_SFP_COND_MAX     = 1.0e5;   /* max SVD condition number of 72x34 design matrix */
constexpr double ML_SFP_THROTTLE_EMA = 0.40;    /* throttle L>=1 on a rank if EMA acceptance falls below 40% */

struct PatchEntry
{
    int anchors[ML_SFP_N_ANCH];   /* [0..7] = fit anchors, [8..9] = holdout anchors */
    std::vector<int> skipped;     /* N_pop - 10 interior targets masked during primary walk */
    double dx_scale;              /* cube width (0.20 * 2^level * h_soft) */
    int level;                    /* coarsening level 0..ML_SFP_MAX_LEVELS-1 */
    int ptype;                    /* particle type 1..4 */
};

struct Monomial3D { int i, j, k; };
static Monomial3D g_monos[ML_SFP_N_PARAMS];
static bool g_monos_init = false;

static void init_monomials(void)
{
    if(g_monos_init) {return;}
    int col = 0;
    for(int d = 1; d <= 4; d++) {
        for(int i = d; i >= 0; i--) {
            for(int j = d - i; j >= 0; j--) {
                g_monos[col++] = {i, j, d - i - j};
            }
        }
    }
    g_monos_init = true;
}

struct SfpKeyIdx
{
    int64_t ix, iy, iz;
    int     tag;  /* ((ptype << 1) | pm_reg) << 16 | (qh & 0xFFFF) */
    int     pidx;
    double  dx;
};

static inline bool sfp_key_less(const SfpKeyIdx &a, const SfpKeyIdx &b)
{
    if(a.tag != b.tag) {return a.tag < b.tag;}
    if(a.ix  != b.ix)  {return a.ix  < b.ix;}
    if(a.iy  != b.iy)  {return a.iy  < b.iy;}
    return a.iz < b.iz;
}

static inline bool sfp_key_same(const SfpKeyIdx &a, const SfpKeyIdx &b)
{
    return (a.tag == b.tag) && (a.ix == b.ix) && (a.iy == b.iy) && (a.iz == b.iz);
}

static std::vector<SfpKeyIdx>  g_keys;
static std::vector<SfpKeyIdx>  g_leftover;
static std::vector<PatchEntry> g_patches;
static std::vector<int>        g_synthesized_indices;
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
static std::vector<int>        g_sp_candidates;
#endif
static long long g_stat_elig_walks    = 0;
static long long g_stat_unpatched     = 0;
static long long g_stat_patches_tot   = 0;
static long long g_stat_patches_acc   = 0;
static long long g_stat_patches_rej   = 0;
static long long g_stat_walks_saved   = 0;
static long long g_stat_walks_anchors = 0;
static long long g_stat_walks_fallb   = 0;
static long long g_stat_rej_nan       = 0;
static long long g_stat_rej_sink      = 0;
static long long g_stat_rej_svd       = 0;
static long long g_stat_rej_phi       = 0;
static long long g_stat_rej_jerk      = 0;
static long long g_stat_rej_acc       = 0;
static long long g_stat_rej_tid       = 0;
static long long g_stat_jerk_guard    = 0;
static long long g_stat_lvl_acc[ML_SFP_MAX_LEVELS] = {0};
static long long g_stat_lvl_rej[ML_SFP_MAX_LEVELS] = {0};
static double    g_ema_acc[6][ML_SFP_MAX_LEVELS];
static long long g_ema_seen[6][ML_SFP_MAX_LEVELS] = {{0}};
static bool      g_ema_init = false;
static long long g_sel_calls = 0;
static double    g_time_sel           = 0.0;
static double    g_time_fit           = 0.0;
static double    g_time_fb            = 0.0;

struct SfpPendingAttempt
{
    bool      active = false;
    long long elig = 0, unpatched = 0;
    long long tot = 0, acc = 0, rej = 0, saved = 0, anch = 0, fallb = 0;
    long long r_nan = 0, r_sink = 0, r_svd = 0, r_phi = 0, r_jerk = 0, r_acc = 0, r_tid = 0, r_jguard = 0;
    long long lvl_acc[ML_SFP_MAX_LEVELS] = {0};
    long long lvl_rej[ML_SFP_MAX_LEVELS] = {0};
    double    ema_acc_next[6][ML_SFP_MAX_LEVELS] = {{0}};
    long long ema_seen_next[6][ML_SFP_MAX_LEVELS] = {{0}};
    bool      has_ema_next = false;
    double    t_sel = 0.0, t_fit = 0.0, t_fb = 0.0;
};

static SfpPendingAttempt g_pending;

static inline int64_t sfp_floor_div2(int64_t v)
{
    return (v >= 0) ? (v >> 1) : ((v - 1) / 2);
}

static void init_ema(void)
{
    if(g_ema_init) {return;}
    for(int t = 0; t < 6; t++) {
        for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
            g_ema_acc[t][l] = 1.0;
            g_ema_seen[t][l] = 0;
        }
    }
    g_ema_init = true;
}

static inline Vec3<double> sfp_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

static inline Vec3<double> sfp_wrap_vec(const Vec3<double> &v)
{
    double dx = v[0], dy = v[1], dz = v[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

static inline bool is_sfp_eligible(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t < 1 || t > 4) {return false;} /* collisionless non-sink particles only */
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
    /* Type-4 walks also publish acc_of_nearest_special, StellarDilationCharAccel, and
     * StellarDilationBoundWeight consumed later in gravtree.cc; do not bypass Type 4 here. */
    if(t == 4) {return false;}
#endif
#ifdef COUNT_MASS_IN_GRAVTREE
    return false;
#endif
#if defined(RT_USE_TREECOL_FOR_NH) || \
    defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) || defined(SPECIAL_POINT_MOTION) || \
    (defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0))
    return false;
#endif
    return true;
}

static inline double particle_h_soft(int i)
{
    double h = ForceSoftening_KernelRadius(i);
    if(!(h > 0.0)) {h = All.ForceSoftening[P[i].Type];}
    return h;
}

/* Evaluate psi(u), grad_u(psi) [3], and Hess_u(psi) [6: xx,yy,zz,xy,xz,yz] basis vectors for a single u. */
static inline void eval_basis_point(const Vec3<double> &u,
                                    double Pval[ML_SFP_N_PARAMS],
                                    double G[3][ML_SFP_N_PARAMS],
                                    double H[6][ML_SFP_N_PARAMS])
{
    double px[5] = {1.0, u[0], u[0]*u[0], u[0]*u[0]*u[0], u[0]*u[0]*u[0]*u[0]};
    double py[5] = {1.0, u[1], u[1]*u[1], u[1]*u[1]*u[1], u[1]*u[1]*u[1]*u[1]};
    double pz[5] = {1.0, u[2], u[2]*u[2], u[2]*u[2]*u[2], u[2]*u[2]*u[2]*u[2]};
    for(int c = 0; c < ML_SFP_N_PARAMS; c++) {
        const int i = g_monos[c].i, j = g_monos[c].j, k = g_monos[c].k;
        Pval[c] = px[i] * py[j] * pz[k];
        G[0][c] = (i >= 1) ? ((double)i * px[i-1] * py[j] * pz[k]) : 0.0;
        G[1][c] = (j >= 1) ? ((double)j * px[i] * py[j-1] * pz[k]) : 0.0;
        G[2][c] = (k >= 1) ? ((double)k * px[i] * py[j] * pz[k-1]) : 0.0;
        H[0][c] = (i >= 2) ? ((double)(i*(i-1)) * px[i-2] * py[j] * pz[k]) : 0.0;
        H[1][c] = (j >= 2) ? ((double)(j*(j-1)) * px[i] * py[j-2] * pz[k]) : 0.0;
        H[2][c] = (k >= 2) ? ((double)(k*(k-1)) * px[i] * py[j] * pz[k-2]) : 0.0;
        H[3][c] = (i >= 1 && j >= 1) ? ((double)(i*j) * px[i-1] * py[j-1] * pz[k]) : 0.0;
        H[4][c] = (i >= 1 && k >= 1) ? ((double)(i*k) * px[i-1] * py[j] * pz[k-1]) : 0.0;
        H[5][c] = (j >= 1 && k >= 1) ? ((double)(j*k) * px[i] * py[j-1] * pz[k-1]) : 0.0;
    }
}

/* Symmetric 34x34 Jacobi eigensolver for rank-revealing normal-equations solve.
 * Computes exact condition number sqrt(lam_max / lam_min) and pseudoinverse solution. */
static bool solve_spd_jacobi(const double ATA_in[ML_SFP_N_PARAMS][ML_SFP_N_PARAMS],
                             const double ATb[ML_SFP_N_PARAMS],
                             double coef[ML_SFP_N_PARAMS],
                             double &cond_out)
{
    constexpr int N = ML_SFP_N_PARAMS;
    double A[N][N], V[N][N];
    for(int i = 0; i < N; i++) {
        for(int j = 0; j < N; j++) {
            A[i][j] = ATA_in[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    /* Cyclic Jacobi sweeps (converges to machine precision in <= 12 sweeps for 34x34). */
    for(int sweep = 0; sweep < 16; sweep++) {
        double off_max = 0.0;
        for(int p = 0; p < N - 1; p++) {
            for(int q = p + 1; q < N; q++) {
                const double apq = A[p][q];
                const double aabs = fabs(apq);
                if(aabs > off_max) {off_max = aabs;}
                if(aabs <= 1.0e-15 * (fabs(A[p][p]) + fabs(A[q][q]))) {continue;}
                const double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau*tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau*tau)));
                const double c = 1.0 / sqrt(1.0 + t*t);
                const double s = t * c;
                A[p][p] -= t * apq;
                A[q][q] += t * apq;
                A[p][q] = A[q][p] = 0.0;
                for(int r = 0; r < N; r++) {
                    if(r != p && r != q) {
                        const double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                    const double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if(off_max <= 1.0e-14) {break;}
    }

    double lam_max = 0.0, lam_min = 1.0e300;
    for(int i = 0; i < N; i++) {
        if(!std::isfinite(A[i][i])) {return false;}
        if(A[i][i] > lam_max) {lam_max = A[i][i];}
        if(A[i][i] < lam_min) {lam_min = A[i][i];}
    }
    if(!(lam_max > 1.0e-30) || !(lam_min > 0.0)) {cond_out = 1.0e30; return false;}
    cond_out = sqrt(lam_max / lam_min);
    if(!std::isfinite(cond_out) || cond_out >= ML_SFP_COND_MAX) {return false;}

    /* coef = V * diag(1 / lam) * V^T * ATb */
    double y[N];
    for(int k = 0; k < N; k++) {
        double dot = 0.0;
        for(int i = 0; i < N; i++) {dot += V[i][k] * ATb[i];}
        y[k] = dot / A[k][k];
    }
    for(int i = 0; i < N; i++) {
        double s = 0.0;
        for(int k = 0; k < N; k++) {s += V[i][k] * y[k];}
        if(!std::isfinite(s)) {return false;}
        coef[i] = s;
    }
    return true;
}

} // anonymous namespace

/* Called at the start of Ewald_iter == 0 in gravity_tree(), right after ProcessedFlag is zeroed.
 * Groups eligible active collisionless targets on this rank into 0.20*h cubes, leaves 8+2 anchors
 * unmasked for GIZMO's exact unchanged GPU/CPU walk, and masks interior targets with ProcessedFlag=1. */
void ml_sfp_select_and_mask(unsigned char *processed_flag)
{
    init_monomials();
    init_ema();
    g_patches.clear();
    g_synthesized_indices.clear();
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    g_sp_candidates.clear();
#endif
    g_pending = SfpPendingAttempt{};

    /* Skip Step 0 (initial geometric-opening force pass before GravAccel is populated):
     * avoids sorting full-box Step-0 active sets and prevents Step-0 rejections from poisoning L1 EMA. */
    if(All.NumCurrentTiStep == 0) {
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
        return;
    }

    const int n_act = (int)ActiveParticleList.size();
    if(n_act < ML_SFP_MIN_POP) {
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
        return;
    }

    g_pending.active = true;
    const double t0 = my_second();
    static constexpr double kPow2Quarter[4] = {
        1.0, 1.1892071150027210667, 1.4142135623730950488, 1.6817928305074290861
    };

    /* Flat zero-allocation key extraction (avoids unordered_map & per-bucket vector heap thrashing). */
    g_keys.clear();
    for(int ii = 0; ii < n_act; ii++) {
        const int i = ActiveParticleList[ii];
        if(processed_flag[i]) {continue;}
        if(!is_sfp_eligible(i)) {continue;}
        if(!gravity_treewalk_candidate_prewalk(i, ii)) {continue;}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && (defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW))
        /* Forced-refresh guard before BOTH L0 and S1 so jerk-zeroed targets always get a fresh walk. */
        if(P[i].time_since_last_treeforce > 1.0e20) {continue;}
#endif
        const double h = particle_h_soft(i);
        if(!(h > 0.0) || !std::isfinite(h)) {continue;}
        const int qh = (int)floor(4.0 * log2(h));
        const double dx = ML_SFP_PATCH_FRAC * ldexp(kPow2Quarter[qh & 3], qh >> 2);
        const double inv_dx = 1.0 / dx;
        const int64_t ix = (int64_t)floor(P[i].Pos[0] * inv_dx);
        const int64_t iy = (int64_t)floor(P[i].Pos[1] * inv_dx);
        const int64_t iz = (int64_t)floor(P[i].Pos[2] * inv_dx);
#ifdef PM_PLACEHIGHRESREGION
        const int pm_reg = pmforce_is_particle_high_res(P[i].Type, P[i].Pos) ? 1 : 0;
#else
        const int pm_reg = 0;
#endif
        const int tag = (((P[i].Type << 1) | pm_reg) << 16) | ((qh + 32768) & 0xFFFF);
        g_keys.push_back(SfpKeyIdx{ix, iy, iz, tag, i, dx});
    }

    const int n_elig = (int)g_keys.size();
    g_pending.elig = (long long)n_elig;
    if(n_elig < ML_SFP_MIN_POP) {
        g_pending.unpatched = (long long)n_elig;
        g_pending.t_sel = timediff(t0, my_second());
        return;
    }

    /* Hierarchical multi-scale coarsening cascade: L=0 (0.20*h) -> L=1 (0.40*h), strictly inside
     * the softening core, with rank-local per-(ptype, L) EMA throttling on L>=1. */
    std::vector<unsigned char> is_anch;
    std::vector<double> min_d2;
    bool probe_used[6][ML_SFP_MAX_LEVELS] = {{false}};
    const bool probe_step = (((g_sel_calls + 1) & 63) == 0);

    for(int lvl = 0; lvl < ML_SFP_MAX_LEVELS && (int)g_keys.size() >= ML_SFP_MIN_POP; lvl++) {
        std::sort(g_keys.begin(), g_keys.end(), sfp_key_less);
        g_leftover.clear();
        const int n_cur = (int)g_keys.size();

        int run_start = 0;
        while(run_start < n_cur) {
            int run_end = run_start + 1;
            while(run_end < n_cur && sfp_key_same(g_keys[run_start], g_keys[run_end])) {run_end++;}
            const int np = run_end - run_start;
            if(np < ML_SFP_MIN_POP) {
                if(lvl + 1 < ML_SFP_MAX_LEVELS) {
                    for(int k = run_start; k < run_end; k++) {
                        SfpKeyIdx e = g_keys[k];
                        e.ix = sfp_floor_div2(e.ix);
                        e.iy = sfp_floor_div2(e.iy);
                        e.iz = sfp_floor_div2(e.iz);
                        e.dx *= 2.0;
                        g_leftover.push_back(e);
                    }
                } else {
                    g_pending.unpatched += (long long)np;
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
                    for(int k = run_start; k < run_end; k++) {g_sp_candidates.push_back(g_keys[k].pidx);}
#endif
                }
                run_start = run_end;
                continue;
            }

            const int ptype = (g_keys[run_start].tag >> 17) & 0x7;
            if(lvl >= 1 && ptype >= 0 && ptype < 6 &&
               g_ema_seen[ptype][lvl] >= 12 && g_ema_acc[ptype][lvl] < ML_SFP_THROTTLE_EMA) {
                if(!probe_step || probe_used[ptype][lvl]) {
                    /* Throttled coarse level on this rank: skip patching and do not promote coarser. */
                    g_pending.unpatched += (long long)np;
                    run_start = run_end;
                    continue;
                }
                probe_used[ptype][lvl] = true;
            }

            /* Choose anchor 0 closest to patch centroid, then 9 farthest-spaced anchors (8 fit + 2 holdout). */
            const Vec3<double> ref = P[g_keys[run_start].pidx].Pos;
            Vec3<double> dsum{0.0, 0.0, 0.0};
            for(int k = 0; k < np; k++) {dsum += sfp_min_image(P[g_keys[run_start + k].pidx].Pos, ref);}
            const Vec3<double> cen = ref + dsum * (1.0 / (double)np);

            int best0 = 0;
            double d0_min = 1.0e300;
            for(int k = 0; k < np; k++) {
                const double d2 = sfp_min_image(P[g_keys[run_start + k].pidx].Pos, cen).norm_sq();
                if(d2 < d0_min) {d0_min = d2; best0 = k;}
            }

            PatchEntry pe;
            pe.dx_scale = g_keys[run_start].dx;
            pe.level = lvl;
            pe.ptype = ptype;
            is_anch.assign(np, 0);
            min_d2.assign(np, 1.0e300);
            is_anch[best0] = 1;
            pe.anchors[0] = g_keys[run_start + best0].pidx;

            for(int a = 1; a < ML_SFP_N_ANCH; a++) {
                const Vec3<double> &pa = P[pe.anchors[a - 1]].Pos;
                int best_k = -1;
                double best_d2 = -1.0;
                for(int k = 0; k < np; k++) {
                    if(is_anch[k]) {continue;}
                    const double d2 = sfp_min_image(P[g_keys[run_start + k].pidx].Pos, pa).norm_sq();
                    if(d2 < min_d2[k]) {min_d2[k] = d2;}
                    if(min_d2[k] > best_d2) {best_d2 = min_d2[k]; best_k = k;}
                }
                if(best_k < 0) {break;}
                is_anch[best_k] = 1;
                pe.anchors[a] = g_keys[run_start + best_k].pidx;
            }

            pe.skipped.reserve(np - ML_SFP_N_ANCH);
            for(int k = 0; k < np; k++) {
                if(!is_anch[k]) {
                    const int pidx = g_keys[run_start + k].pidx;
                    pe.skipped.push_back(pidx);
                    processed_flag[pidx] = 1; /* skip in primary GPU/CPU walk */
                }
            }
            g_patches.push_back(std::move(pe));
            run_start = run_end;
        }
        g_keys.swap(g_leftover);
    }
    if(!g_keys.empty()) {
        g_pending.unpatched += (long long)g_keys.size();
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        for(const auto &k : g_keys) {g_sp_candidates.push_back(k.pidx);}
#endif
    }
    g_pending.t_sel = timediff(t0, my_second());
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
}

/* Called right after the primary Ewald_iter == 0 walk finishes, BEFORE All.G / PM / analytic finalization.
 * Fits Phi_4(x) to the 8 walked fit anchors, checks the 2 holdout anchors, fills accepted interior targets,
 * and unmasks rejected interior targets (returning n_fallback so gravity_tree() walks only the rejected ones). */
int ml_sfp_fit_and_fill(unsigned char *processed_flag)
{
    const int n_patches = (int)g_patches.size();
    if(n_patches == 0) {
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        return ml_sfp_sparse_fit_and_fill(processed_flag);
#else
        return 0;
#endif
    }

    const double t0 = my_second();
    int n_fallback = 0;
    long long s_tot = 0, s_acc = 0, s_rej = 0, s_saved = 0, s_anch = 0, s_fallb = 0;
    long long r_nan = 0, r_sink = 0, r_svd = 0, r_phi = 0, r_jerk = 0, r_acc = 0, r_tid = 0, r_jguard = 0;
    std::vector<unsigned char> patch_accepted(n_patches, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_patches >= 4) \
    reduction(+:n_fallback,s_tot,s_acc,s_rej,s_saved,s_anch,s_fallb,r_nan,r_sink,r_svd,r_phi,r_jerk,r_acc,r_tid,r_jguard)
#endif
    for(int p = 0; p < n_patches; p++) {
        const PatchEntry &pe = g_patches[p];
        s_tot++;
        s_anch += ML_SFP_N_ANCH;

        const int i0 = pe.anchors[0];
        const Vec3<double> x0 = P[i0].Pos;
        const double scale = pe.dx_scale;
        const double inv_scale = 1.0 / scale;

        double ATA[ML_SFP_N_PARAMS][ML_SFP_N_PARAMS];
        double ATb[ML_SFP_N_PARAMS];
        memset(ATA, 0, sizeof(ATA));
        memset(ATb, 0, sizeof(ATb));

        double a_rms2 = 0.0, T_rms2 = 0.0;
        int rej_reason = 0; /* 0=ok, 1=nan, 2=sink, 3=svd, 4=phi, 5=jerk, 6=acc, 7=tid */
        for(int a = 0; a < ML_SFP_N_ANCH; a++) {
            const int idx = pe.anchors[a];
            const double an2 = P[idx].GravAccel.norm_sq();
            const double t00 = P[idx].tidal_tensorps[0][0], t11 = P[idx].tidal_tensorps[1][1], t22 = P[idx].tidal_tensorps[2][2];
            const double t01 = P[idx].tidal_tensorps[0][1], t02 = P[idx].tidal_tensorps[0][2], t12 = P[idx].tidal_tensorps[1][2];
            const double tn2 = t00*t00 + t11*t11 + t22*t22 + 2.0*(t01*t01 + t02*t02 + t12*t12);
            if(!std::isfinite(an2) || !std::isfinite(tn2)) {rej_reason = 1; break;}
            a_rms2 += an2;
            T_rms2 += tn2;
        }
        const double a_rms = sqrt(std::max(a_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));
        const double T_rms = sqrt(std::max(T_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));

#ifdef SINK_CALC_DISTANCES
        /* Min_xyz_to_Sink = x_SINK - x_i (see forcetree.cc:3540, gravtree_force_kernel.h:1415),
         * so for x_i = x_0 + dx_rel, Min_xyz_to_Sink(i) = gravity_wrap(xyz_sink0 - dx_rel). */
        const double d_sink0 = P[i0].Min_Distance_to_Sink;
        const Vec3<double> xyz_sink0 = P[i0].Min_xyz_to_Sink;
        const bool has_any_sink = (d_sink0 < 0.5 * MAX_REAL_NUMBER && std::isfinite(d_sink0));
        if(rej_reason == 0 && has_any_sink) {
            bool sink_ok = (d_sink0 > 5.0 * scale);
            for(int a = 1; sink_ok && a < ML_SFP_N_ANCH; a++) {
                const int idx = pe.anchors[a];
                if(!(P[idx].Min_Distance_to_Sink > 5.0 * scale)) {sink_ok = false; break;}
                const Vec3<double> pred_xyz = sfp_wrap_vec(xyz_sink0 - sfp_min_image(P[idx].Pos, x0));
                if(sfp_wrap_vec(P[idx].Min_xyz_to_Sink - pred_xyz).norm() > 0.01 * d_sink0) {sink_ok = false; break;}
            }
            if(!sink_ok) {rej_reason = 2;}
        }
#endif

        double coef[ML_SFP_N_PARAMS], cond = 1.0e30;
        if(rej_reason == 0) {
            for(int a = 0; a < ML_SFP_N_FIT; a++) {
                const int idx = pe.anchors[a];
                const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                double Pval[ML_SFP_N_PARAMS], G[3][ML_SFP_N_PARAMS], H[6][ML_SFP_N_PARAMS];
                eval_basis_point(u, Pval, G, H);

                const double h_a = particle_h_soft(idx);
                const double hinv = 1.0 / h_a;
                const double T_self = -P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, 1);

                const double acc_rhs[3] = {P[idx].GravAccel[0], P[idx].GravAccel[1], P[idx].GravAccel[2]};
                const double tid_rhs[6] = {
                    0.5 * scale * (P[idx].tidal_tensorps[0][0] + T_self),
                    0.5 * scale * (P[idx].tidal_tensorps[1][1] + T_self),
                    0.5 * scale * (P[idx].tidal_tensorps[2][2] + T_self),
                    0.5 * scale *  P[idx].tidal_tensorps[0][1],
                    0.5 * scale *  P[idx].tidal_tensorps[0][2],
                    0.5 * scale *  P[idx].tidal_tensorps[1][2]
                };

                for(int r = 0; r < 3; r++) {
                    for(int c1 = 0; c1 < ML_SFP_N_PARAMS; c1++) {
                        const double g1 = G[r][c1];
                        if(g1 == 0.0) {continue;}
                        ATb[c1] += g1 * acc_rhs[r];
                        for(int c2 = c1; c2 < ML_SFP_N_PARAMS; c2++) {ATA[c1][c2] += g1 * G[r][c2];}
                    }
                }
                for(int r = 0; r < 6; r++) {
                    for(int c1 = 0; c1 < ML_SFP_N_PARAMS; c1++) {
                        const double h1 = 0.5 * H[r][c1];
                        if(h1 == 0.0) {continue;}
                        ATb[c1] += h1 * tid_rhs[r];
                        for(int c2 = c1; c2 < ML_SFP_N_PARAMS; c2++) {ATA[c1][c2] += h1 * (0.5 * H[r][c2]);}
                    }
                }
            }
            for(int c1 = 0; c1 < ML_SFP_N_PARAMS; c1++) {
                for(int c2 = 0; c2 < c1; c2++) {ATA[c1][c2] = ATA[c2][c1];}
            }
            if(!solve_spd_jacobi(ATA, ATb, coef, cond)) {rej_reason = 3;}
        }

        /* Verify against the 2 independent holdout anchors (evaluate phi/acc/tid independently
         * so overlapping failure counters never mask concurrent failures). */
        unsigned int holdout_fail_mask = 0u; /* bit0=phi, bit1=jerk, bit2=acc, bit3=tid */
#ifdef EVALPOTENTIAL
        double phi0 = 0.0;
        if(rej_reason == 0) {
            double phi0_sum = 0.0, phi_rms2 = 0.0;
            for(int a = 0; a < ML_SFP_N_FIT; a++) {
                const int idx = pe.anchors[a];
                const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                double Pval[ML_SFP_N_PARAMS], G[3][ML_SFP_N_PARAMS], H[6][ML_SFP_N_PARAMS];
                eval_basis_point(u, Pval, G, H);
                double psi = 0.0;
                for(int c = 0; c < ML_SFP_N_PARAMS; c++) {psi += Pval[c] * coef[c];}
                const double h_a = particle_h_soft(idx);
                const double hinv = 1.0 / h_a;
                const double phi_self = P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, -1);
                phi0_sum += (P[idx].Potential + phi_self) + scale * psi;
                phi_rms2 += P[idx].Potential * P[idx].Potential;
            }
            phi0 = phi0_sum / (double)ML_SFP_N_FIT;
            const double phi_rms = sqrt(std::max(phi_rms2 / (double)ML_SFP_N_FIT, 1.0e-30));
            for(int h_k = ML_SFP_N_FIT; h_k < ML_SFP_N_ANCH; h_k++) {
                const int idx = pe.anchors[h_k];
                const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                double Pval[ML_SFP_N_PARAMS], G[3][ML_SFP_N_PARAMS], H[6][ML_SFP_N_PARAMS];
                eval_basis_point(u, Pval, G, H);
                double psi = 0.0;
                for(int c = 0; c < ML_SFP_N_PARAMS; c++) {psi += Pval[c] * coef[c];}
                const double h_a = particle_h_soft(idx);
                const double hinv = 1.0 / h_a;
                const double phi_self = P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, -1);
                const double phi_pred = (phi0 - scale * psi) - phi_self;
                const double ep = fabs(phi_pred - P[idx].Potential) / phi_rms;
                if(!std::isfinite(ep) || ep > ML_SFP_ACC_TOL) {holdout_fail_mask |= 1u; break;}
            }
        }
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
        /* Galilean-invariant comoving jerk fit: subtract patch mean velocity v_bar so large bulk
         * cosmological/galactic velocities cancel identically before fitting linear j_eul_comov(u).
         * If only the jerk holdout fails while (GravAccel, TidalTensor, Potential) pass, we still
         * accept the patch and flag synthesized targets via time_since_last_treeforce=1e30 so ATFU
         * never extrapolates from a noisy jerk on the next step. */
        double j_coef[3][4] = {{0}};
        Vec3<double> v_bar{0.0, 0.0, 0.0};
        bool jerk_ok = false;
        if(rej_reason == 0) {
            for(int a = 0; a < ML_SFP_N_FIT; a++) {v_bar += P[pe.anchors[a]].Vel;}
            v_bar *= (1.0 / (double)ML_SFP_N_FIT);

            double AJ[4][4] = {{0}}, rhsJ[3][4] = {{0}};
            double j_rms2 = 0.0;
            for(int a = 0; a < ML_SFP_N_ANCH; a++) {j_rms2 += P[pe.anchors[a]].GravJerk.norm_sq();}
            const double j_rms = sqrt(std::max(j_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));
            for(int a = 0; a < ML_SFP_N_FIT; a++) {
                const int idx = pe.anchors[a];
                const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                const double b4[4] = {1.0, u[0], u[1], u[2]};
                const Vec3<double> dv = P[idx].Vel - v_bar;
                const double Tv[3] = {
                    P[idx].tidal_tensorps[0][0]*dv[0] + P[idx].tidal_tensorps[0][1]*dv[1] + P[idx].tidal_tensorps[0][2]*dv[2],
                    P[idx].tidal_tensorps[0][1]*dv[0] + P[idx].tidal_tensorps[1][1]*dv[1] + P[idx].tidal_tensorps[1][2]*dv[2],
                    P[idx].tidal_tensorps[0][2]*dv[0] + P[idx].tidal_tensorps[1][2]*dv[1] + P[idx].tidal_tensorps[2][2]*dv[2]
                };
                for(int r = 0; r < 4; r++) {
                    for(int c = 0; c < 4; c++) {AJ[r][c] += b4[r] * b4[c];}
                    for(int q = 0; q < 3; q++) {rhsJ[q][r] += b4[r] * (P[idx].GravJerk[q] - Tv[q]);}
                }
            }
            for(int r = 0; r < 4; r++) {AJ[r][r] += 1.0e-10;}
            double M4[4][7];
            for(int r = 0; r < 4; r++) {
                for(int c = 0; c < 4; c++) {M4[r][c] = AJ[r][c];}
                for(int q = 0; q < 3; q++) {M4[r][4 + q] = rhsJ[q][r];}
            }
            bool jok = true;
            for(int col = 0; col < 4 && jok; col++) {
                int piv = col;
                for(int r = col + 1; r < 4; r++) {if(fabs(M4[r][col]) > fabs(M4[piv][col])) {piv = r;}}
                if(!(fabs(M4[piv][col]) > 1.0e-30)) {jok = false; break;}
                if(piv != col) {for(int c = col; c < 7; c++) {std::swap(M4[col][c], M4[piv][c]);}}
                const double invp = 1.0 / M4[col][col];
                for(int r = col + 1; r < 4; r++) {
                    const double f = M4[r][col] * invp;
                    for(int c = col + 1; c < 7; c++) {M4[r][c] -= f * M4[col][c];}
                }
            }
            if(jok) {
                for(int r = 3; r >= 0; r--) {
                    for(int q = 0; q < 3; q++) {
                        double s = M4[r][4 + q];
                        for(int c = r + 1; c < 4; c++) {s -= M4[r][c] * j_coef[q][c];}
                        j_coef[q][r] = s / M4[r][r];
                        if(!std::isfinite(j_coef[q][r])) {jok = false;}
                    }
                }
            }
            if(jok && j_rms > 1.0e-20) {
                for(int h_k = ML_SFP_N_FIT; jok && h_k < ML_SFP_N_ANCH; h_k++) {
                    const int idx = pe.anchors[h_k];
                    const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                    const Vec3<double> dv = P[idx].Vel - v_bar;
                    const double Tv[3] = {
                        P[idx].tidal_tensorps[0][0]*dv[0] + P[idx].tidal_tensorps[0][1]*dv[1] + P[idx].tidal_tensorps[0][2]*dv[2],
                        P[idx].tidal_tensorps[0][1]*dv[0] + P[idx].tidal_tensorps[1][1]*dv[1] + P[idx].tidal_tensorps[1][2]*dv[2],
                        P[idx].tidal_tensorps[0][2]*dv[0] + P[idx].tidal_tensorps[1][2]*dv[1] + P[idx].tidal_tensorps[2][2]*dv[2]
                    };
                    double dj2 = 0.0;
                    for(int q = 0; q < 3; q++) {
                        const double jp = j_coef[q][0] + j_coef[q][1]*u[0] + j_coef[q][2]*u[1] + j_coef[q][3]*u[2] + Tv[q];
                        const double d = jp - P[idx].GravJerk[q];
                        dj2 += d * d;
                    }
                    const double ej = sqrt(dj2) / j_rms;
                    if(!std::isfinite(ej) || ej > 0.05) {jok = false;}
                }
            }
            jerk_ok = jok;
#if !defined(ADAPTIVE_TREEFORCE_UPDATE)
            if(!jerk_ok) {holdout_fail_mask |= 2u;}
#endif
        }
#endif
        if(rej_reason == 0) {
            double max_ea = 0.0, max_eT = 0.0;
            bool bad_a = false, bad_T = false;
            for(int h_k = ML_SFP_N_FIT; h_k < ML_SFP_N_ANCH; h_k++) {
                const int idx = pe.anchors[h_k];
                const Vec3<double> u = sfp_min_image(P[idx].Pos, x0) * inv_scale;
                double Pval[ML_SFP_N_PARAMS], G[3][ML_SFP_N_PARAMS], H[6][ML_SFP_N_PARAMS];
                eval_basis_point(u, Pval, G, H);

                double ap[3] = {0.0, 0.0, 0.0}, hp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                for(int c = 0; c < ML_SFP_N_PARAMS; c++) {
                    const double w = coef[c];
                    ap[0] += G[0][c] * w; ap[1] += G[1][c] * w; ap[2] += G[2][c] * w;
                    for(int r = 0; r < 6; r++) {hp[r] += H[r][c] * w;}
                }
                const double h_a = particle_h_soft(idx);
                const double hinv = 1.0 / h_a;
                const double T_self = -P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, 1);

                const double dax = ap[0] - P[idx].GravAccel[0];
                const double day = ap[1] - P[idx].GravAccel[1];
                const double daz = ap[2] - P[idx].GravAccel[2];
                const double ea = sqrt(dax*dax + day*day + daz*daz) / a_rms;
                if(!std::isfinite(ea)) {bad_a = true;} else if(ea > max_ea) {max_ea = ea;}

                const double dt00 = hp[0]*inv_scale - T_self - P[idx].tidal_tensorps[0][0];
                const double dt11 = hp[1]*inv_scale - T_self - P[idx].tidal_tensorps[1][1];
                const double dt22 = hp[2]*inv_scale - T_self - P[idx].tidal_tensorps[2][2];
                const double dt01 = hp[3]*inv_scale - P[idx].tidal_tensorps[0][1];
                const double dt02 = hp[4]*inv_scale - P[idx].tidal_tensorps[0][2];
                const double dt12 = hp[5]*inv_scale - P[idx].tidal_tensorps[1][2];
                const double eT = sqrt(dt00*dt00 + dt11*dt11 + dt22*dt22 + 2.0*(dt01*dt01 + dt02*dt02 + dt12*dt12)) / T_rms;
                if(!std::isfinite(eT)) {bad_T = true;} else if(eT > max_eT) {max_eT = eT;}
            }
            if(bad_a || !(max_ea <= ML_SFP_ACC_TOL)) {holdout_fail_mask |= 4u;}
            if(bad_T || !(max_eT <= ML_SFP_TID_TOL)) {holdout_fail_mask |= 8u;}
            if(holdout_fail_mask != 0u) {rej_reason = 4;}
        }

        if(rej_reason != 0) {
            s_rej++;
            if(rej_reason == 1)      {r_nan++;}
            else if(rej_reason == 2) {r_sink++;}
            else if(rej_reason == 3) {r_svd++;}
            else {
                if(holdout_fail_mask & 1u) {r_phi++;}
                if(holdout_fail_mask & 2u) {r_jerk++;}
                if(holdout_fail_mask & 4u) {r_acc++;}
                if(holdout_fail_mask & 8u) {r_tid++;}
            }
            for(int idx : pe.skipped) {processed_flag[idx] = 0;}
            n_fallback += (int)pe.skipped.size();
            s_fallb += (long long)pe.skipped.size();
            continue;
        }

        /* ACCEPTED! Synthesize (GravAccel, tidal_tensorps, Potential, GravJerk, SinkDist) for all interior targets. */
        patch_accepted[p] = 1;
        s_acc++;
        s_saved += (long long)pe.skipped.size();
        for(int idx : pe.skipped) {
            const Vec3<double> dx_rel = sfp_min_image(P[idx].Pos, x0);
            const Vec3<double> u = dx_rel * inv_scale;
            double Pval[ML_SFP_N_PARAMS], G[3][ML_SFP_N_PARAMS], H[6][ML_SFP_N_PARAMS];
            eval_basis_point(u, Pval, G, H);

            double ap[3] = {0.0, 0.0, 0.0}, hp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double psi = 0.0;
            for(int c = 0; c < ML_SFP_N_PARAMS; c++) {
                const double w = coef[c];
                psi += Pval[c] * w;
                ap[0] += G[0][c] * w; ap[1] += G[1][c] * w; ap[2] += G[2][c] * w;
                for(int r = 0; r < 6; r++) {hp[r] += H[r][c] * w;}
            }
            const double h_t = particle_h_soft(idx);
            const double hinv = 1.0 / h_t;
            const double T_self = -P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, 1);

            const double t00 = hp[0] * inv_scale - T_self;
            const double t11 = hp[1] * inv_scale - T_self;
            const double t22 = hp[2] * inv_scale - T_self;
            const double t01 = hp[3] * inv_scale;
            const double t02 = hp[4] * inv_scale;
            const double t12 = hp[5] * inv_scale;

            P[idx].GravAccel = Vec3<double>{ap[0], ap[1], ap[2]};
            P[idx].tidal_tensorps[0][0] = t00;
            P[idx].tidal_tensorps[1][1] = t11;
            P[idx].tidal_tensorps[2][2] = t22;
            P[idx].tidal_tensorps[0][1] = P[idx].tidal_tensorps[1][0] = t01;
            P[idx].tidal_tensorps[0][2] = P[idx].tidal_tensorps[2][0] = t02;
            P[idx].tidal_tensorps[1][2] = P[idx].tidal_tensorps[2][1] = t12;
#ifdef EVALPOTENTIAL
            const double phi_self = P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, -1);
            P[idx].Potential = (phi0 - scale * psi) - phi_self;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
            if(jerk_ok) {
                const Vec3<double> dv = P[idx].Vel - v_bar;
                const double Tv[3] = {
                    t00*dv[0] + t01*dv[1] + t02*dv[2],
                    t01*dv[0] + t11*dv[1] + t12*dv[2],
                    t02*dv[0] + t12*dv[1] + t22*dv[2]
                };
                P[idx].GravJerk = Vec3<double>{
                    j_coef[0][0] + j_coef[0][1]*u[0] + j_coef[0][2]*u[1] + j_coef[0][3]*u[2] + Tv[0],
                    j_coef[1][0] + j_coef[1][1]*u[0] + j_coef[1][2]*u[1] + j_coef[1][3]*u[2] + Tv[1],
                    j_coef[2][0] + j_coef[2][1]*u[0] + j_coef[2][2]*u[1] + j_coef[2][3]*u[2] + Tv[2]
                };
            } else {
                P[idx].GravJerk = Vec3<double>{0.0, 0.0, 0.0};
            }
#endif
#ifdef SINK_CALC_DISTANCES
            if(has_any_sink) {
                const Vec3<double> dxyz = sfp_wrap_vec(xyz_sink0 - dx_rel);
                P[idx].Min_xyz_to_Sink = dxyz;
                P[idx].Min_Distance_to_Sink = dxyz.norm();
            } else {
                P[idx].Min_xyz_to_Sink = xyz_sink0;
                P[idx].Min_Distance_to_Sink = d_sink0;
            }
#endif
        }
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
        if(!jerk_ok) {
            r_jguard++;
#ifdef _OPENMP
#pragma omp critical(ml_sfp_synth_guard)
#endif
            {
                g_synthesized_indices.insert(g_synthesized_indices.end(), pe.skipped.begin(), pe.skipped.end());
            }
        }
#endif
    }
    /* Stage attempt-local EMA & telemetry updates in g_pending; committed only in ml_sfp_post_finalize()
     * once the import-completeness block accepts the pass (LET retries cleanly discard abandoned attempts). */
    for(int t = 0; t < 6; t++) {
        for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
            g_pending.ema_acc_next[t][l] = g_ema_acc[t][l];
            g_pending.ema_seen_next[t][l] = g_ema_seen[t][l];
        }
    }
    for(int p = 0; p < n_patches; p++) {
        const int lvl = g_patches[p].level;
        const int pt  = g_patches[p].ptype;
        const bool acc = (patch_accepted[p] != 0);
        if(lvl >= 0 && lvl < ML_SFP_MAX_LEVELS) {
            if(acc) {g_pending.lvl_acc[lvl]++;} else {g_pending.lvl_rej[lvl]++;}
            if(pt >= 0 && pt < 6) {
                g_pending.ema_seen_next[pt][lvl]++;
                g_pending.ema_acc_next[pt][lvl] = 0.90 * g_pending.ema_acc_next[pt][lvl] + 0.10 * (acc ? 1.0 : 0.0);
            }
        }
    }
    g_pending.has_ema_next = true;
    g_pending.tot      = s_tot;
    g_pending.acc      = s_acc;
    g_pending.rej      = s_rej;
    g_pending.saved    = s_saved;
    g_pending.anch     = s_anch;
    g_pending.fallb    = s_fallb;
    g_pending.r_nan    = r_nan;
    g_pending.r_sink   = r_sink;
    g_pending.r_svd    = r_svd;
    g_pending.r_phi    = r_phi;
    g_pending.r_jerk   = r_jerk;
    g_pending.r_acc    = r_acc;
    g_pending.r_tid    = r_tid;
    g_pending.r_jguard = r_jguard;
    g_patches.clear();
    g_pending.t_fit = timediff(t0, my_second());
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    n_fallback += ml_sfp_sparse_fit_and_fill(processed_flag);
#endif
    return n_fallback;
}

void ml_sfp_record_fallback_time(double dt_sec)
{
    g_pending.t_fb += dt_sec;
}

static void ml_sfp_print_summary(void)
{
    long long loc[16 + 2 * ML_SFP_MAX_LEVELS] = {
        g_stat_patches_tot, g_stat_patches_acc, g_stat_patches_rej,
        g_stat_walks_saved, g_stat_walks_anchors, g_stat_walks_fallb,
        g_stat_elig_walks, g_stat_unpatched,
        g_stat_rej_nan, g_stat_rej_sink, g_stat_rej_svd, g_stat_rej_phi,
        g_stat_rej_jerk, g_stat_rej_acc, g_stat_rej_tid, g_stat_jerk_guard
    };
    for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
        loc[16 + l] = g_stat_lvl_acc[l];
        loc[16 + ML_SFP_MAX_LEVELS + l] = g_stat_lvl_rej[l];
    }
    long long glob[16 + 2 * ML_SFP_MAX_LEVELS] = {0};
    MPI_Reduce(loc, glob, 16 + 2 * ML_SFP_MAX_LEVELS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[3] = {g_time_sel, g_time_fit, g_time_fb};
    double tmax[3] = {0.0, 0.0, 0.0};
    MPI_Reduce(tloc, tmax, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[6] > 0)) {
        printf("ML_SHARED_FIELD_PATCHES summary: patches=%lld (acc=%lld [jguard=%lld] rej=%lld [nan=%lld sink=%lld svd=%lld phi=%lld jerk=%lld acc=%lld tid=%lld]) "
               "walks(elig=%lld unpatch=%lld anch=%lld saved=%lld fallb=%lld) maxrank_s(sel=%.2f fit=%.2f fb=%.2f)\n",
               glob[0], glob[1], glob[15], glob[2],
               glob[8], glob[9], glob[10], glob[11], glob[12], glob[13], glob[14],
               glob[6], glob[7], glob[4], glob[3], glob[5],
               tmax[0], tmax[1], tmax[2]);
        if(glob[0] > 0) {
            printf("ML_SHARED_FIELD_PATCHES levels(acc/rej):");
            for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
                printf(" L%d=%lld/%lld", l, glob[16 + l], glob[16 + ML_SFP_MAX_LEVELS + l]);
            }
            printf("\n");
        }
        fflush(stdout);
    }
}

/* Called after gravtree.cc's post-walk finalization loop: ensures synthesized targets never
 * extrapolate with a zero GravJerk on a later ADAPTIVE_TREEFORCE_UPDATE step, and emits
 * periodic cumulative telemetry so wall-killed HPC runs always report patch statistics. */
void ml_sfp_post_finalize(void)
{
    if(g_pending.active) {
        g_sel_calls++;
        g_stat_elig_walks    += g_pending.elig;
        g_stat_unpatched     += g_pending.unpatched;
        g_stat_patches_tot   += g_pending.tot;
        g_stat_patches_acc   += g_pending.acc;
        g_stat_patches_rej   += g_pending.rej;
        g_stat_walks_saved   += g_pending.saved;
        g_stat_walks_anchors += g_pending.anch;
        g_stat_walks_fallb   += g_pending.fallb;
        g_stat_rej_nan       += g_pending.r_nan;
        g_stat_rej_sink      += g_pending.r_sink;
        g_stat_rej_svd       += g_pending.r_svd;
        g_stat_rej_phi       += g_pending.r_phi;
        g_stat_rej_jerk      += g_pending.r_jerk;
        g_stat_rej_acc       += g_pending.r_acc;
        g_stat_rej_tid       += g_pending.r_tid;
        g_stat_jerk_guard    += g_pending.r_jguard;
        for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
            g_stat_lvl_acc[l] += g_pending.lvl_acc[l];
            g_stat_lvl_rej[l] += g_pending.lvl_rej[l];
        }
        if(g_pending.has_ema_next) {
            for(int t = 0; t < 6; t++) {
                for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
                    g_ema_acc[t][l] = g_pending.ema_acc_next[t][l];
                    g_ema_seen[t][l] = g_pending.ema_seen_next[t][l];
                }
            }
        }
        g_time_sel += g_pending.t_sel;
        g_time_fit += g_pending.t_fit;
        g_time_fb  += g_pending.t_fb;
        g_pending = SfpPendingAttempt{};
    }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    for(int idx : g_synthesized_indices) {
        P[idx].time_since_last_treeforce = 1.0e30;
    }
    g_synthesized_indices.clear();
#endif
    static long long g_sfp_post_calls = 0;
    g_sfp_post_calls++;
    if(g_sfp_post_calls == 1 || (g_sfp_post_calls % 250) == 0) {
        ml_sfp_print_summary();
    }
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    ml_sfp_sparse_post_finalize();
#endif
}

void ml_sfp_finalize(void)
{
    ml_sfp_print_summary();
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    ml_sfp_sparse_finalize();
#endif
}

#else /* !COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */

void ml_sfp_select_and_mask(unsigned char *processed_flag) { (void)processed_flag; }
int  ml_sfp_fit_and_fill(unsigned char *processed_flag)    { (void)processed_flag; return 0; }
void ml_sfp_record_fallback_time(double dt_sec)            { (void)dt_sec; }
void ml_sfp_post_finalize(void) {}
void ml_sfp_finalize(void)
{
    if(ThisTask == 0) {
        printf("ML_SHARED_FIELD_PATCHES: inactive (requires COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)\n");
        fflush(stdout);
    }
}

#endif /* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */
#endif /* ML_SHARED_FIELD_PATCHES */
