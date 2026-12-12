/* Shared Softened-Field Spatial Patches (ML_SHARED_FIELD_PATCHES).
 *
 * Rank-local, zero-particle_data-overhead gravity tree-walk accelerator.
 * Runs the 34-parameter curl-free quartic potential solve, holdout validation,
 * Galilean-invariant jerk fit, and interior target synthesis on Kokkos::DefaultExecutionSpace
 * using persistent bounded device pools and Kokkos::TeamPolicy with team scratch memory.
 * Requires COMPUTE_TIDAL_TENSOR_IN_GRAVTREE (compiles as a clean no-op when unavailable). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../gravity/gravity_box_distance.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "../system/gpu_particles_arena.h"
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

using SfpExecSpace = Kokkos::DefaultExecutionSpace;
using SfpMemSpace  = SfpExecSpace::memory_space;

constexpr int    ML_SFP_MIN_POP      = 24;      /* minimum active targets in a cube to patch */
constexpr int    ML_SFP_N_FIT        = 8;       /* walked fit anchors per patch (8 * 9 = 72 eqs for 34 params) */
constexpr int    ML_SFP_N_HOLD       = 2;       /* walked holdout anchors per patch for OOD verification */
constexpr int    ML_SFP_N_ANCH       = ML_SFP_N_FIT + ML_SFP_N_HOLD;
constexpr int    ML_SFP_N_PARAMS     = 34;      /* degree 1..4 scalar-potential monomials in 3D */
constexpr int    ML_SFP_MAX_LEVELS   = 1;       /* L=0 (0.20*h_soft) only; L>=1 empirically rejected */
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
    int ptype;                    /* particle type 0..4 */
};

struct SfpMonosPOD
{
    int i[ML_SFP_N_PARAMS];
    int j[ML_SFP_N_PARAMS];
    int k[ML_SFP_N_PARAMS];
};

static SfpMonosPOD g_monos;
static bool g_monos_init = false;

static void init_monomials(void)
{
    if(g_monos_init) {return;}
    int col = 0;
    for(int d = 1; d <= 4; d++) {
        for(int i = d; i >= 0; i--) {
            for(int j = d - i; j >= 0; j--) {
                g_monos.i[col] = i;
                g_monos.j[col] = j;
                g_monos.k[col] = d - i - j;
                col++;
            }
        }
    }
    g_monos_init = true;
}

/* POD records for persistent Kokkos device pools (zero per-step allocations) */
struct SfpPatchMeta
{
    double x0[3];
    double scale;
    double inv_scale;
    double t_lnh_min;
    double t_lnh_max;
    int    ptype;
    int    skip_off;
    int    skip_cnt;
};

struct SfpAnchorRec
{
    double pos[3];
    double vel[3];
    double acc[3];
    double tid[6];       /* xx, yy, zz, xy, xz, yz */
    double h_soft;
    double T_self;
    double phi;
    double phi_self;
    double jerk[3];
    double d_sink;
    double xyz_sink[3];
};

struct SfpTargetIn
{
    double pos[3];
    double vel[3];
    double h_soft;
    double T_self;
    double phi_self;
};

struct SfpTargetOut
{
    double acc[3];
    double tid[6];
    double phi;
    double jerk[3];
    double d_sink;
    double xyz_sink[3];
};

struct SfpPatchRes
{
    int          accepted;
    int          rej_reason;        /* 0=ok, 1=nan, 2=sink, 3=svd, 4=holdout */
    unsigned int holdout_fail_mask; /* bit0=phi, bit1=jerk, bit2=acc, bit3=tid */
    int          jerk_ok;
};

/* Persistent bounded device pools freed in ml_sfp_finalize() before gizmo_kokkos_finalize() */
struct SfpDevicePools
{
    int cap_patches = 0;
    int cap_targets = 0;
    Kokkos::View<SfpPatchMeta*, SfpMemSpace> d_meta;
    Kokkos::View<SfpAnchorRec*, SfpMemSpace> d_anch;
    Kokkos::View<SfpPatchRes*,  SfpMemSpace> d_res;
    Kokkos::View<SfpTargetIn*,  SfpMemSpace> d_tin;
    Kokkos::View<SfpTargetOut*, SfpMemSpace> d_tout;

    Kokkos::View<SfpPatchMeta*, SfpMemSpace>::host_mirror_type h_meta;
    Kokkos::View<SfpAnchorRec*, SfpMemSpace>::host_mirror_type h_anch;
    Kokkos::View<SfpPatchRes*,  SfpMemSpace>::host_mirror_type h_res;
    Kokkos::View<SfpTargetIn*,  SfpMemSpace>::host_mirror_type h_tin;
    Kokkos::View<SfpTargetOut*, SfpMemSpace>::host_mirror_type h_tout;

    void ensure(int np, int nt)
    {
        if(np > cap_patches) {
            cap_patches = std::max(np, std::max(64, cap_patches + cap_patches / 2));
            d_meta = Kokkos::View<SfpPatchMeta*, SfpMemSpace>("ml_sfp_meta", cap_patches);
            d_anch = Kokkos::View<SfpAnchorRec*, SfpMemSpace>("ml_sfp_anch", cap_patches * ML_SFP_N_ANCH);
            d_res  = Kokkos::View<SfpPatchRes*,  SfpMemSpace>("ml_sfp_res",  cap_patches);
            h_meta = Kokkos::create_mirror_view(d_meta);
            h_anch = Kokkos::create_mirror_view(d_anch);
            h_res  = Kokkos::create_mirror_view(d_res);
        }
        if(nt > cap_targets) {
            cap_targets = std::max(nt, std::max(1024, cap_targets + cap_targets / 2));
            d_tin  = Kokkos::View<SfpTargetIn*,  SfpMemSpace>("ml_sfp_tin",  cap_targets);
            d_tout = Kokkos::View<SfpTargetOut*, SfpMemSpace>("ml_sfp_tout", cap_targets);
            h_tin  = Kokkos::create_mirror_view(d_tin);
            h_tout = Kokkos::create_mirror_view(d_tout);
        }
    }

    void release(void)
    {
        d_meta = {}; d_anch = {}; d_res = {}; d_tin = {}; d_tout = {};
        h_meta = {}; h_anch = {}; h_res = {}; h_tin = {}; h_tout = {};
        cap_patches = 0;
        cap_targets = 0;
    }
};

static SfpDevicePools g_pools;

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
    if(a.iz  != b.iz)  {return a.iz  < b.iz;}
    return a.pidx < b.pidx;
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
static long long g_stat_gas_acc       = 0;
static long long g_stat_gas_saved     = 0;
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
static long long g_consec_zero_patch_steps = 0;
static int       g_max_zero_elig = 0;

template <typename T, typename Cmp>
static void sfp_parallel_sort(std::vector<T> &vec, Cmp cmp)
{
    const size_t n = vec.size();
#ifdef _OPENMP
    const int nthr = std::min(omp_get_max_threads(), 16);
    if(n >= 32768 && nthr >= 2) {
        std::vector<size_t> bounds(nthr + 1);
        for(int t = 0; t <= nthr; t++) {bounds[t] = (n * (size_t)t) / (size_t)nthr;}
#pragma omp parallel num_threads(nthr)
        {
            const int tid = omp_get_thread_num();
            std::sort(vec.begin() + bounds[tid], vec.begin() + bounds[tid + 1], cmp);
        }
        std::vector<T> tmp(n);
        std::vector<T> *src = &vec, *dst = &tmp;
        int runs = nthr;
        while(runs > 1) {
            const int pairs = runs / 2;
#pragma omp parallel for num_threads(std::min(pairs, nthr)) schedule(static)
            for(int p = 0; p < pairs; p++) {
                const size_t a = bounds[2 * p];
                const size_t m = bounds[2 * p + 1];
                const size_t b = bounds[2 * p + 2];
                std::merge(src->begin() + a, src->begin() + m,
                           src->begin() + m, src->begin() + b,
                           dst->begin() + a, cmp);
            }
            if(runs & 1) {
                const size_t a = bounds[runs - 1];
                const size_t b = bounds[runs];
                std::copy(src->begin() + a, src->begin() + b, dst->begin() + a);
            }
            std::vector<size_t> nb;
            nb.reserve(pairs + (runs & 1) + 1);
            for(int p = 0; p < pairs; p++) {nb.push_back(bounds[2 * p]);}
            if(runs & 1) {nb.push_back(bounds[runs - 1]);}
            nb.push_back(n);
            bounds.swap(nb);
            std::swap(src, dst);
            runs = pairs + (runs & 1);
        }
        if(src != &vec) {vec.swap(tmp);}
        return;
    }
#endif
    std::sort(vec.begin(), vec.end(), cmp);
}
static double    g_time_sel           = 0.0;
static double    g_time_fit           = 0.0;
static double    g_time_fb            = 0.0;

struct SfpPendingAttempt
{
    bool      active = false;
    long long elig = 0, unpatched = 0;
    long long tot = 0, acc = 0, rej = 0, saved = 0, anch = 0, fallb = 0;
    long long gas_acc = 0, gas_saved = 0;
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

KOKKOS_INLINE_FUNCTION
static void sfp_wrap_3d_dev(double &dx, double &dy, double &dz,
                            double box_x, double box_y, double box_z, int is_periodic)
{
    if(is_periodic) {
        if(box_x > 0.0) {const double hx = 0.5 * box_x; if(dx > hx) {dx -= box_x;} else if(dx < -hx) {dx += box_x;}}
        if(box_y > 0.0) {const double hy = 0.5 * box_y; if(dy > hy) {dy -= box_y;} else if(dy < -hy) {dy += box_y;}}
        if(box_z > 0.0) {const double hz = 0.5 * box_z; if(dz > hz) {dz -= box_z;} else if(dz < -hz) {dz += box_z;}}
    }
}

KOKKOS_INLINE_FUNCTION
static void sfp_min_image_dev(const double a[3], const double b[3],
                              double box_x, double box_y, double box_z, int is_periodic, double out[3])
{
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
    sfp_wrap_3d_dev(out[0], out[1], out[2], box_x, box_y, box_z, is_periodic);
}

static inline bool is_sfp_gas_eligible(int i)
{
    /* Per-output contract audited against gpu_grav_member_optional_sums_t (gpu_gravtree.cc:549-583)
     * and gravtree_force_kernel.h:1221 (on-the-spot RT_LEBRON):
     * Gas (Type == 0) is eligible ONLY when no gas-only non-gravitational tree-walk payload flags
     * (including RT_USE_GRAVTREE / RT_LEBRON) and no AGS_zeta adaptive gas softening are active.
     * Sources remain 100% type-blind (gas anchors walk all stars, DM, gas, and sinks). */
#if defined(SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA) || \
    defined(RT_USE_TREECOL_FOR_NH) || \
    defined(SINK_COMPTON_HEATING) || \
    defined(COSMIC_RAY_SUBGRID_LEBRON) || \
    defined(CHIMES_STELLAR_FLUXES) || \
    defined(RT_USE_GRAVTREE) || \
    defined(RT_LEBRON) || \
    defined(RT_OTVET) || \
    defined(GALSF_FB_FIRE_RT_LONGRANGE) || \
    defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY) || \
    defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX) || \
    defined(GALSF_FB_RPWIND_FROMSTARS) || \
    defined(SINGLE_STAR_SINK_DYNAMICS) || \
    defined(ADAPTIVE_GRAVSOFT_FORGAS)
    (void)i;
    return false;
#else
    return (P[i].Type == 0 && P[i].Mass > 0.0);
#endif
}

static inline bool is_sfp_eligible(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(t == 0) {
        if(!is_sfp_gas_eligible(i)) {return false;}
    } else if(t < 1 || t > 4) {
        return false; /* exclude Type-5 sinks */
    }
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
#ifdef COUNT_MASS_IN_GRAVTREE
    return false;
#endif
#if defined(RT_USE_TREECOL_FOR_NH) || \
    defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) || defined(SPECIAL_POINT_MOTION) || \
    defined(SINGLE_STAR_TIMESTEPPING) || defined(BOX_SHEARING)
    return false;
#endif
    return true;
}

static inline double particle_h_soft(int i)
{
    double h = ForceSoftening_KernelRadius(i);
    if(!(h > 0.0)) {h = All.ForceSoftening[P[i].Type];}
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(P[i].Type == 0 && h < All.ForceSoftening[0]) {h = All.ForceSoftening[0];}
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    if(h < All.ForceSoftening[P[i].Type]) {h = All.ForceSoftening[P[i].Type];}
#endif
    return h;
}

/* On-the-fly monomial evaluation at a single point u: evaluates psi(u), grad_u(psi)[3],
 * and Hess_u(psi)[6] directly against coef[34] using only 15 stack doubles (120 B) —
 * eliminates the 2,720 B Pval/G/H thread-local stack arrays that caused 6.1 KB CUDA frames! */
KOKKOS_INLINE_FUNCTION
static void eval_poly_and_derivs_dev(const double u[3],
                                     const SfpMonosPOD &monos,
                                     const double *coef,
                                     double &psi_out,
                                     double ap_out[3],
                                     double hp_out[6])
{
    const double px[5] = {1.0, u[0], u[0]*u[0], u[0]*u[0]*u[0], u[0]*u[0]*u[0]*u[0]};
    const double py[5] = {1.0, u[1], u[1]*u[1], u[1]*u[1]*u[1], u[1]*u[1]*u[1]*u[1]};
    const double pz[5] = {1.0, u[2], u[2]*u[2], u[2]*u[2]*u[2], u[2]*u[2]*u[2]*u[2]};
    double psi = 0.0;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    double h0 = 0.0, h1 = 0.0, h2 = 0.0, h3 = 0.0, h4 = 0.0, h5 = 0.0;
    for(int c = 0; c < ML_SFP_N_PARAMS; c++) {
        const double w = coef[c];
        const int i = monos.i[c], j = monos.j[c], k = monos.k[c];
        psi += w * (px[i] * py[j] * pz[k]);
        if(i >= 1) {a0 += w * ((double)i * px[i-1] * py[j] * pz[k]);}
        if(j >= 1) {a1 += w * ((double)j * px[i] * py[j-1] * pz[k]);}
        if(k >= 1) {a2 += w * ((double)k * px[i] * py[j] * pz[k-1]);}
        if(i >= 2) {h0 += w * ((double)(i*(i-1)) * px[i-2] * py[j] * pz[k]);}
        if(j >= 2) {h1 += w * ((double)(j*(j-1)) * px[i] * py[j-2] * pz[k]);}
        if(k >= 2) {h2 += w * ((double)(k*(k-1)) * px[i] * py[j] * pz[k-2]);}
        if(i >= 1 && j >= 1) {h3 += w * ((double)(i*j) * px[i-1] * py[j-1] * pz[k]);}
        if(i >= 1 && k >= 1) {h4 += w * ((double)(i*k) * px[i-1] * py[j] * pz[k-1]);}
        if(j >= 1 && k >= 1) {h5 += w * ((double)(j*k) * px[i] * py[j-1] * pz[k-1]);}
    }
    psi_out = psi;
    ap_out[0] = a0; ap_out[1] = a1; ap_out[2] = a2;
    hp_out[0] = h0; hp_out[1] = h1; hp_out[2] = h2;
    hp_out[3] = h3; hp_out[4] = h4; hp_out[5] = h5;
}

KOKKOS_INLINE_FUNCTION
static void fill_basis_gh_scratch(const double u[3], const SfpMonosPOD &monos,
                                  double *G_scr, double *H_scr)
{
    const double px[5] = {1.0, u[0], u[0]*u[0], u[0]*u[0]*u[0], u[0]*u[0]*u[0]*u[0]};
    const double py[5] = {1.0, u[1], u[1]*u[1], u[1]*u[1]*u[1], u[1]*u[1]*u[1]*u[1]};
    const double pz[5] = {1.0, u[2], u[2]*u[2], u[2]*u[2]*u[2], u[2]*u[2]*u[2]*u[2]};
    for(int c = 0; c < ML_SFP_N_PARAMS; c++) {
        const int i = monos.i[c], j = monos.j[c], k = monos.k[c];
        G_scr[0 * ML_SFP_N_PARAMS + c] = (i >= 1) ? ((double)i * px[i-1] * py[j] * pz[k]) : 0.0;
        G_scr[1 * ML_SFP_N_PARAMS + c] = (j >= 1) ? ((double)j * px[i] * py[j-1] * pz[k]) : 0.0;
        G_scr[2 * ML_SFP_N_PARAMS + c] = (k >= 1) ? ((double)k * px[i] * py[j] * pz[k-1]) : 0.0;
        H_scr[0 * ML_SFP_N_PARAMS + c] = (i >= 2) ? ((double)(i*(i-1)) * px[i-2] * py[j] * pz[k]) : 0.0;
        H_scr[1 * ML_SFP_N_PARAMS + c] = (j >= 2) ? ((double)(j*(j-1)) * px[i] * py[j-2] * pz[k]) : 0.0;
        H_scr[2 * ML_SFP_N_PARAMS + c] = (k >= 2) ? ((double)(k*(k-1)) * px[i] * py[j] * pz[k-2]) : 0.0;
        H_scr[3 * ML_SFP_N_PARAMS + c] = (i >= 1 && j >= 1) ? ((double)(i*j) * px[i-1] * py[j-1] * pz[k]) : 0.0;
        H_scr[4 * ML_SFP_N_PARAMS + c] = (i >= 1 && k >= 1) ? ((double)(i*k) * px[i-1] * py[j] * pz[k-1]) : 0.0;
        H_scr[5 * ML_SFP_N_PARAMS + c] = (j >= 1 && k >= 1) ? ((double)(j*k) * px[i] * py[j-1] * pz[k-1]) : 0.0;
    }
}

/* Team-parallel in-place 34x34 Cholesky (A = L L^T) solver in team scratch memory.
 * Uses only 2*N = 68 team barriers (vs 17,952 for cyclic Jacobi) and zero V[34][34] matrix. */
template <class TeamMemberT, class ScratchMat>
KOKKOS_INLINE_FUNCTION
static bool solve_spd_cholesky_team(const TeamMemberT &team,
                                    ScratchMat &A,
                                    const double *ATb,
                                    double *rot_scr,
                                    double *y_scr,
                                    double *coef_out)
{
    constexpr int N = ML_SFP_N_PARAMS;
    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        rot_scr[0] = 0.0;      /* d_max */
        rot_scr[1] = 1.0e300;  /* d_min */
        rot_scr[2] = 1.0;      /* ok */
    });
    team.team_barrier();

    for(int k = 0; k < N; k++) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            double s = A(k, k);
            for(int j = 0; j < k; j++) {s -= A(k, j) * A(k, j);}
            if(!(s > 1.0e-30) || !isfinite(s)) {
                rot_scr[2] = 0.0;
            } else {
                const double lkk = sqrt(s);
                A(k, k) = lkk;
                if(lkk > rot_scr[0]) {rot_scr[0] = lkk;}
                if(lkk < rot_scr[1]) {rot_scr[1] = lkk;}
            }
        });
        team.team_barrier();
        if(rot_scr[2] < 0.5) {return false;}

        const double inv_lkk = 1.0 / A(k, k);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, k + 1, N), [&](const int i) {
            double s = A(i, k);
            for(int j = 0; j < k; j++) {s -= A(i, j) * A(k, j);}
            A(i, k) = s * inv_lkk;
        });
        team.team_barrier();
    }

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        /* Conservative Frobenius-norm condition bound (Codex P0-2):
         * cond_2(L) = sqrt(cond_2(A)) <= ||L||_F * ||L^{-1}||_F.
         * Compute ||L||_F^2 and ||L^{-1}||_F^2 directly without extra matrix storage
         * (solving L x = e_j one column at a time in y_scr). */
        bool ok = (rot_scr[0] > 1.0e-15) && (rot_scr[1] > 0.0);
        if(ok) {
            double norm_L2 = 0.0, norm_Linv2 = 0.0;
            for(int i = 0; i < N; i++) {
                for(int j = 0; j <= i; j++) {norm_L2 += A(i, j) * A(i, j);}
            }
            for(int col = 0; col < N; col++) {
                y_scr[col] = 1.0 / A(col, col);
                norm_Linv2 += y_scr[col] * y_scr[col];
                for(int i = col + 1; i < N; i++) {
                    double s = 0.0;
                    for(int j = col; j < i; j++) {s -= A(i, j) * y_scr[j];}
                    y_scr[i] = s / A(i, i);
                    norm_Linv2 += y_scr[i] * y_scr[i];
                }
            }
            const double cond_upper = sqrt(norm_L2 * norm_Linv2);
            if(!isfinite(cond_upper) || cond_upper >= ML_SFP_COND_MAX) {ok = false;}
        }
        if(ok) {
            for(int i = 0; i < N; i++) {
                double s = ATb[i];
                for(int j = 0; j < i; j++) {s -= A(i, j) * y_scr[j];}
                y_scr[i] = s / A(i, i);
            }
            for(int i = N - 1; i >= 0; i--) {
                double s = y_scr[i];
                for(int j = i + 1; j < N; j++) {s -= A(j, i) * coef_out[j];}
                coef_out[i] = s / A(i, i);
                if(!isfinite(coef_out[i])) {ok = false; break;}
            }
        }
        rot_scr[2] = ok ? 1.0 : 0.0;
    });
    team.team_barrier();
    return (rot_scr[2] > 0.5);
}

} // anonymous namespace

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

    const int skip_probe_mask = (g_consec_zero_patch_steps >= 16) ? 63 : 15;

    /* Early O(1) sparse-regime skip BEFORE the O(n_act) key-build loop when Type-0 gas is
     * compile-time ineligible (e.g. ADAPTIVE_GRAVSOFT_FORGAS / FIRE_BHS) and L0 has produced
     * 0 patches across >= 8 consecutive large steps without a population surge. */
#if defined(SINK_SEED_FROM_LOCALGAS_TOTALMENCCRITERIA) || \
    defined(RT_USE_TREECOL_FOR_NH) || \
    defined(SINK_COMPTON_HEATING) || \
    defined(COSMIC_RAY_SUBGRID_LEBRON) || \
    defined(CHIMES_STELLAR_FLUXES) || \
    defined(RT_USE_GRAVTREE) || \
    defined(RT_LEBRON) || \
    defined(RT_OTVET) || \
    defined(GALSF_FB_FIRE_RT_LONGRANGE) || \
    defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY) || \
    defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX) || \
    defined(GALSF_FB_RPWIND_FROMSTARS) || \
    defined(SINGLE_STAR_SINK_DYNAMICS) || \
    defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(g_consec_zero_patch_steps >= 8 && ((g_sel_calls + 1) & skip_probe_mask) != 0 &&
       (g_max_zero_elig <= 0 || n_act <= 2 * g_max_zero_elig)) {
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        const bool skip_s1 = ml_sfp_sparse_should_skip_step(n_act);
        if(!skip_s1) {
            for(int ii = 0; ii < n_act; ii++) {
                const int i = ActiveParticleList[ii];
                if(processed_flag[i] || P[i].Type == 0) {continue;}
                if(!is_sfp_eligible(i)) {continue;}
                if(!gravity_treewalk_candidate_prewalk(i, ii)) {continue;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                if(P[i].time_since_last_treeforce > 1.0e20) {continue;}
#endif
                const double h = particle_h_soft(i);
                if(!(h > 0.0) || !std::isfinite(h)) {continue;}
                g_sp_candidates.push_back(i);
            }
        }
#endif
        g_pending.t_sel = timediff(t0, my_second());
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        if(!skip_s1) {ml_sfp_sparse_select(g_sp_candidates, processed_flag, /*throttle_checked=*/true);}
#endif
        return;
    }
#endif

    static constexpr double kPow2Quarter[4] = {
        1.0, 1.1892071150027210667, 1.4142135623730950488, 1.6817928305074290861
    };

    g_keys.clear();
    bool has_gas = false;
#ifdef _OPENMP
    const int key_nthr = std::min(omp_get_max_threads(), 16);
    if(n_act >= 65536 && key_nthr >= 2) {
        std::vector<std::vector<SfpKeyIdx>> loc_keys(key_nthr);
        std::vector<int> loc_gas(key_nthr, 0);
#pragma omp parallel num_threads(key_nthr)
        {
            const int tid = omp_get_thread_num();
            const int beg = (int)(((long long)n_act * tid) / key_nthr);
            const int end = (int)(((long long)n_act * (tid + 1)) / key_nthr);
            auto &lk = loc_keys[tid];
            lk.reserve((size_t)(end - beg) / 2 + 64);
            int lg = 0;
            for(int ii = beg; ii < end; ii++) {
                const int i = ActiveParticleList[ii];
                if(processed_flag[i]) {continue;}
                if(!is_sfp_eligible(i)) {continue;}
                if(!gravity_treewalk_candidate_prewalk(i, ii)) {continue;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                if(P[i].time_since_last_treeforce > 1.0e20) {continue;}
#endif
                const double h = particle_h_soft(i);
                if(!(h > 0.0) || !std::isfinite(h)) {continue;}
                if(P[i].Type == 0) {lg = 1;}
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
                lk.push_back(SfpKeyIdx{ix, iy, iz, tag, i, dx});
            }
            loc_gas[tid] = lg;
        }
        size_t tot_k = 0;
        for(int t = 0; t < key_nthr; t++) {
            tot_k += loc_keys[t].size();
            if(loc_gas[t]) {has_gas = true;}
        }
        g_keys.reserve(tot_k);
        for(int t = 0; t < key_nthr; t++) {
            g_keys.insert(g_keys.end(), loc_keys[t].begin(), loc_keys[t].end());
        }
    } else
#endif
    {
        for(int ii = 0; ii < n_act; ii++) {
            const int i = ActiveParticleList[ii];
            if(processed_flag[i]) {continue;}
            if(!is_sfp_eligible(i)) {continue;}
            if(!gravity_treewalk_candidate_prewalk(i, ii)) {continue;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            if(P[i].time_since_last_treeforce > 1.0e20) {continue;}
#endif
            const double h = particle_h_soft(i);
            if(!(h > 0.0) || !std::isfinite(h)) {continue;}
            if(P[i].Type == 0) {has_gas = true;}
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
    }

    const int n_elig = (int)g_keys.size();
    g_pending.elig = (long long)n_elig;
    if(n_elig < ML_SFP_MIN_POP) {
        g_pending.unpatched = (long long)n_elig;
        g_pending.t_sel = timediff(t0, my_second());
        return;
    }

    /* Adaptive sparse-regime skip: if L0 produced 0 patches across >=8 consecutive qualifying
     * large collisionless steps, skip L0's O(N log N) sort (15/16 then 63/64 after >=16 steps)
     * whenever n_elig does not exceed 2*g_max_zero_elig. On a genuine population surge, probe
     * that larger rung ONCE without wiping g_consec_zero_patch_steps so g_max_zero_elig ratchets
     * upward cleanly if the larger rung is also sparse. Never skip when Type-0 gas is eligible. */
    if(has_gas) {
        g_consec_zero_patch_steps = 0;
        g_max_zero_elig = 0;
    }
    const bool elig_surge = (g_max_zero_elig > 0 && n_elig > 2 * g_max_zero_elig);
    if(!has_gas && !elig_surge && g_consec_zero_patch_steps >= 8 &&
       ((g_sel_calls + 1) & skip_probe_mask) != 0) {
        g_pending.unpatched = (long long)n_elig;
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        const bool skip_s1 = ml_sfp_sparse_should_skip_step(n_elig);
        if(!skip_s1) {
            for(const auto &k : g_keys) {
                if(P[k.pidx].Type != 0) {g_sp_candidates.push_back(k.pidx);}
            }
        }
#endif
        g_pending.t_sel = timediff(t0, my_second());
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
        if(!skip_s1) {ml_sfp_sparse_select(g_sp_candidates, processed_flag, /*throttle_checked=*/true);}
#endif
        return;
    }

    std::vector<unsigned char> is_anch;
    std::vector<double> min_d2;
    bool probe_used[6][ML_SFP_MAX_LEVELS] = {{false}};
    const bool probe_step = (((g_sel_calls + 1) & 63) == 0);

    for(int lvl = 0; lvl < ML_SFP_MAX_LEVELS && (int)g_keys.size() >= ML_SFP_MIN_POP; lvl++) {
        sfp_parallel_sort(g_keys, sfp_key_less);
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
                    for(int k = run_start; k < run_end; k++) {
                        if(P[g_keys[k].pidx].Type != 0) {g_sp_candidates.push_back(g_keys[k].pidx);}
                    }
#endif
                }
                run_start = run_end;
                continue;
            }

            const int ptype = (g_keys[run_start].tag >> 17) & 0x7;
            if(lvl >= 1 && ptype >= 0 && ptype < 6 &&
               g_ema_seen[ptype][lvl] >= 12 && g_ema_acc[ptype][lvl] < ML_SFP_THROTTLE_EMA) {
                if(!probe_step || probe_used[ptype][lvl]) {
                    g_pending.unpatched += (long long)np;
                    run_start = run_end;
                    continue;
                }
                probe_used[ptype][lvl] = true;
            }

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
                    processed_flag[pidx] = 1;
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
        for(const auto &k : g_keys) {
            if(P[k.pidx].Type != 0) {g_sp_candidates.push_back(k.pidx);}
        }
#endif
    }
    if(g_patches.empty()) {
        if(has_gas) {
            g_consec_zero_patch_steps = 0;
            g_max_zero_elig = 0;
        } else if(n_elig >= 2048) {
            g_consec_zero_patch_steps++;
            if(n_elig > g_max_zero_elig) {g_max_zero_elig = n_elig;}
        }
        /* Small zero-patch steps (n_elig < 2048) leave g_consec_zero_patch_steps intact
         * so alternating small/large rungs do not constantly wipe the sparse-regime streak. */
    } else {
        g_consec_zero_patch_steps = 0;
        g_max_zero_elig = 0;
    }
    g_pending.t_sel = timediff(t0, my_second());
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
}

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
    int total_targets = 0;
    for(int p = 0; p < n_patches; p++) {total_targets += (int)g_patches[p].skipped.size();}
    g_pools.ensure(n_patches, std::max(total_targets, 1));

    /* Pack patch metadata, walked anchors, and interior targets into persistent mirror views */
    int t_cursor = 0;
    for(int p = 0; p < n_patches; p++) {
        const PatchEntry &pe = g_patches[p];
        const int i0 = pe.anchors[0];
        SfpPatchMeta &pm = g_pools.h_meta(p);
        pm.x0[0] = P[i0].Pos[0]; pm.x0[1] = P[i0].Pos[1]; pm.x0[2] = P[i0].Pos[2];
        pm.scale = pe.dx_scale;
        pm.inv_scale = 1.0 / pe.dx_scale;
        pm.ptype = pe.ptype;
        pm.skip_off = t_cursor;
        pm.skip_cnt = (int)pe.skipped.size();

        for(int a = 0; a < ML_SFP_N_ANCH; a++) {
            const int idx = pe.anchors[a];
            SfpAnchorRec &ar = g_pools.h_anch(p * ML_SFP_N_ANCH + a);
            ar.pos[0] = P[idx].Pos[0]; ar.pos[1] = P[idx].Pos[1]; ar.pos[2] = P[idx].Pos[2];
            ar.vel[0] = P[idx].Vel[0]; ar.vel[1] = P[idx].Vel[1]; ar.vel[2] = P[idx].Vel[2];
            ar.acc[0] = P[idx].GravAccel[0]; ar.acc[1] = P[idx].GravAccel[1]; ar.acc[2] = P[idx].GravAccel[2];
            ar.tid[0] = P[idx].tidal_tensorps[0][0]; ar.tid[1] = P[idx].tidal_tensorps[1][1]; ar.tid[2] = P[idx].tidal_tensorps[2][2];
            ar.tid[3] = P[idx].tidal_tensorps[0][1]; ar.tid[4] = P[idx].tidal_tensorps[0][2]; ar.tid[5] = P[idx].tidal_tensorps[1][2];
            const double h_a = particle_h_soft(idx);
            const double hinv = 1.0 / h_a;
            ar.h_soft   = h_a;
            ar.T_self   = -P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, 1);
#ifdef EVALPOTENTIAL
            ar.phi      = P[idx].Potential;
            ar.phi_self = P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, -1);
#else
            ar.phi = 0.0; ar.phi_self = 0.0;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
            ar.jerk[0] = P[idx].GravJerk[0]; ar.jerk[1] = P[idx].GravJerk[1]; ar.jerk[2] = P[idx].GravJerk[2];
#else
            ar.jerk[0] = ar.jerk[1] = ar.jerk[2] = 0.0;
#endif
#ifdef SINK_CALC_DISTANCES
            ar.d_sink = P[idx].Min_Distance_to_Sink;
            ar.xyz_sink[0] = P[idx].Min_xyz_to_Sink[0]; ar.xyz_sink[1] = P[idx].Min_xyz_to_Sink[1]; ar.xyz_sink[2] = P[idx].Min_xyz_to_Sink[2];
#else
            ar.d_sink = MAX_REAL_NUMBER;
            ar.xyz_sink[0] = ar.xyz_sink[1] = ar.xyz_sink[2] = 0.0;
#endif
        }

        double t_lnh_min = 1.0e300, t_lnh_max = -1.0e300;
        for(int k = 0; k < pm.skip_cnt; k++) {
            const int idx = pe.skipped[k];
            SfpTargetIn &ti = g_pools.h_tin(t_cursor + k);
            ti.pos[0] = P[idx].Pos[0]; ti.pos[1] = P[idx].Pos[1]; ti.pos[2] = P[idx].Pos[2];
            ti.vel[0] = P[idx].Vel[0]; ti.vel[1] = P[idx].Vel[1]; ti.vel[2] = P[idx].Vel[2];
            const double h_t = particle_h_soft(idx);
            const double hinv = 1.0 / h_t;
            ti.h_soft   = h_t;
            const double lnh = log(std::max(h_t, 1.0e-30));
            if(lnh < t_lnh_min) {t_lnh_min = lnh;}
            if(lnh > t_lnh_max) {t_lnh_max = lnh;}
            ti.T_self   = -P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, 1);
#ifdef EVALPOTENTIAL
            ti.phi_self = P[idx].Mass * kernel_gravity(0.0, hinv, hinv*hinv*hinv, -1);
#else
            ti.phi_self = 0.0;
#endif
        }
        pm.t_lnh_min = t_lnh_min;
        pm.t_lnh_max = t_lnh_max;
        t_cursor += pm.skip_cnt;
    }

    auto sub_d_meta = Kokkos::subview(g_pools.d_meta, std::make_pair(0, n_patches));
    auto sub_h_meta = Kokkos::subview(g_pools.h_meta, std::make_pair(0, n_patches));
    auto sub_d_anch = Kokkos::subview(g_pools.d_anch, std::make_pair(0, n_patches * ML_SFP_N_ANCH));
    auto sub_h_anch = Kokkos::subview(g_pools.h_anch, std::make_pair(0, n_patches * ML_SFP_N_ANCH));
    auto sub_d_res  = Kokkos::subview(g_pools.d_res,  std::make_pair(0, n_patches));
    auto sub_h_res  = Kokkos::subview(g_pools.h_res,  std::make_pair(0, n_patches));
    auto sub_d_tin  = Kokkos::subview(g_pools.d_tin,  std::make_pair(0, std::max(total_targets, 1)));
    auto sub_h_tin  = Kokkos::subview(g_pools.h_tin,  std::make_pair(0, std::max(total_targets, 1)));
    auto sub_d_tout = Kokkos::subview(g_pools.d_tout, std::make_pair(0, std::max(total_targets, 1)));
    auto sub_h_tout = Kokkos::subview(g_pools.h_tout, std::make_pair(0, std::max(total_targets, 1)));

    SfpExecSpace exec;
    Kokkos::deep_copy(exec, sub_d_meta, sub_h_meta);
    Kokkos::deep_copy(exec, sub_d_anch, sub_h_anch);
    if(total_targets > 0) {Kokkos::deep_copy(exec, sub_d_tin, sub_h_tin);}

    const SfpMonosPOD monos = g_monos;
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
    const double box_x =
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
        0.0;
#else
        boxSize_X;
#endif
    const double box_y =
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
        0.0;
#else
        boxSize_Y;
#endif
    const double box_z =
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
        0.0;
#else
        boxSize_Z;
#endif
    const int is_periodic = (box_x > 0.0 || box_y > 0.0 || box_z > 0.0) ? 1 : 0;
#else
    const double box_x = 0.0, box_y = 0.0, box_z = 0.0;
    const int is_periodic = 0;
#endif

    using TeamPolicy = Kokkos::TeamPolicy<SfpExecSpace>;
    using TeamMember = TeamPolicy::member_type;
    using ScratchMat = Kokkos::View<double[ML_SFP_N_PARAMS][ML_SFP_N_PARAMS],
                                    SfpExecSpace::scratch_memory_space,
                                    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using ScratchBuf = Kokkos::View<double*,
                                    SfpExecSpace::scratch_memory_space,
                                    Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    constexpr int VEC_SCR_N = 64 + 2 * ML_SFP_N_PARAMS + 4 + 9 * ML_SFP_N_PARAMS;
    const size_t shmem_bytes = ScratchMat::shmem_size() + ScratchBuf::shmem_size(VEC_SCR_N);
    TeamPolicy policy(exec, n_patches, Kokkos::AUTO);
    policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

    Kokkos::parallel_for("ml_sfp_team_fit_and_synth", policy, KOKKOS_LAMBDA(const TeamMember &team) {
        const int p = team.league_rank();
        ScratchMat ATA(team.team_scratch(0));
        ScratchBuf vec(team.team_scratch(0), VEC_SCR_N);
        double *shared  = vec.data();
        double *ATb_scr = shared + 64;
        double *y_scr   = ATb_scr + ML_SFP_N_PARAMS;
        double *rot_scr = y_scr + ML_SFP_N_PARAMS;
        double *G_scr   = rot_scr + 4;
        double *H_scr   = G_scr + 3 * ML_SFP_N_PARAMS;

        const SfpPatchMeta pm = sub_d_meta(p);
        const int a_off = p * ML_SFP_N_ANCH;

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_SFP_N_PARAMS), [&](const int i) {
            ATb_scr[i] = 0.0;
            shared[i] = 0.0;
            for(int j = 0; j < ML_SFP_N_PARAMS; j++) {ATA(i, j) = 0.0;}
        });
        team.team_barrier();

        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            double a_rms2 = 0.0, T_rms2 = 0.0;
            int rej_reason = 0;
            for(int a = 0; a < ML_SFP_N_ANCH; a++) {
                const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                const double an2 = ar.acc[0]*ar.acc[0] + ar.acc[1]*ar.acc[1] + ar.acc[2]*ar.acc[2];
                const double tn2 = ar.tid[0]*ar.tid[0] + ar.tid[1]*ar.tid[1] + ar.tid[2]*ar.tid[2]
                                 + 2.0*(ar.tid[3]*ar.tid[3] + ar.tid[4]*ar.tid[4] + ar.tid[5]*ar.tid[5]);
                if(!isfinite(an2) || !isfinite(tn2)) {rej_reason = 1; break;}
                a_rms2 += an2;
                T_rms2 += tn2;
            }
            shared[61] = sqrt(fmax(a_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));
            shared[62] = sqrt(fmax(T_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));

            const double d_sink0 = sub_d_anch(a_off).d_sink;
            const double xyz_sink0[3] = {sub_d_anch(a_off).xyz_sink[0], sub_d_anch(a_off).xyz_sink[1], sub_d_anch(a_off).xyz_sink[2]};
            int has_any_sink = 0;
#ifdef SINK_CALC_DISTANCES
            has_any_sink = (d_sink0 < 0.5 * MAX_REAL_NUMBER && isfinite(d_sink0)) ? 1 : 0;
            if(rej_reason == 0 && has_any_sink) {
                bool sink_ok = (d_sink0 > 5.0 * pm.scale);
                for(int a = 1; sink_ok && a < ML_SFP_N_ANCH; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    if(!(ar.d_sink > 5.0 * pm.scale)) {sink_ok = false; break;}
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    double px = xyz_sink0[0] - drel[0], py = xyz_sink0[1] - drel[1], pz = xyz_sink0[2] - drel[2];
                    sfp_wrap_3d_dev(px, py, pz, box_x, box_y, box_z, is_periodic);
                    double ex = ar.xyz_sink[0] - px, ey = ar.xyz_sink[1] - py, ez = ar.xyz_sink[2] - pz;
                    sfp_wrap_3d_dev(ex, ey, ez, box_x, box_y, box_z, is_periodic);
                    if(sqrt(ex*ex + ey*ey + ez*ez) > 0.01 * d_sink0) {sink_ok = false; break;}
                }
                if(!sink_ok) {rej_reason = 2;}
            }
#endif
            shared[54] = d_sink0;
            shared[55] = xyz_sink0[0]; shared[56] = xyz_sink0[1]; shared[57] = xyz_sink0[2];
            shared[58] = (double)has_any_sink;
            shared[63] = (double)rej_reason;
        });
        team.team_barrier();

        if(shared[63] < 0.5) {
            for(int a = 0; a < ML_SFP_N_FIT; a++) {
                const SfpAnchorRec ar = sub_d_anch(a_off + a);
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                    fill_basis_gh_scratch(u, monos, G_scr, H_scr);
                });
                team.team_barrier();
                const double tid_rhs[6] = {
                    0.5 * pm.scale * (ar.tid[0] + ar.T_self),
                    0.5 * pm.scale * (ar.tid[1] + ar.T_self),
                    0.5 * pm.scale * (ar.tid[2] + ar.T_self),
                    0.5 * pm.scale *  ar.tid[3],
                    0.5 * pm.scale *  ar.tid[4],
                    0.5 * pm.scale *  ar.tid[5]
                };
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_SFP_N_PARAMS), [&](const int c1) {
                    for(int r = 0; r < 3; r++) {
                        const double g1 = G_scr[r * ML_SFP_N_PARAMS + c1];
                        if(g1 == 0.0) {continue;}
                        ATb_scr[c1] += g1 * ar.acc[r];
                        for(int c2 = c1; c2 < ML_SFP_N_PARAMS; c2++) {
                            ATA(c1, c2) += g1 * G_scr[r * ML_SFP_N_PARAMS + c2];
                        }
                    }
                    for(int r = 0; r < 6; r++) {
                        const double h1 = 0.5 * H_scr[r * ML_SFP_N_PARAMS + c1];
                        if(h1 == 0.0) {continue;}
                        ATb_scr[c1] += h1 * tid_rhs[r];
                        for(int c2 = c1; c2 < ML_SFP_N_PARAMS; c2++) {
                            ATA(c1, c2) += h1 * (0.5 * H_scr[r * ML_SFP_N_PARAMS + c2]);
                        }
                    }
                });
                team.team_barrier();
            }
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ML_SFP_N_PARAMS), [&](const int c1) {
                for(int c2 = 0; c2 < c1; c2++) {ATA(c1, c2) = ATA(c2, c1);}
            });
            team.team_barrier();

            const bool chol_ok = solve_spd_cholesky_team(team, ATA, ATb_scr, rot_scr, y_scr, shared);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                if(!chol_ok) {shared[63] = 3.0;}
            });
            team.team_barrier();
        }

        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            int rej_reason = (int)(shared[63] + 0.5);
            const double a_rms = shared[61];
            const double T_rms = shared[62];

            /* Row (g): Type-0 gas linear da/d(ln h) across quarter-octave softening bin */
            double lnh_bar = 0.0;
            double da_dlnh[3] = {0.0, 0.0, 0.0};
            if(rej_reason == 0 && pm.ptype == 0) {
                double lnh_a[ML_SFP_N_FIT];
                double lnh_min = 1.0e300, lnh_max = -1.0e300;
                for(int a = 0; a < ML_SFP_N_FIT; a++) {
                    lnh_a[a] = log(fmax(sub_d_anch(a_off + a).h_soft, 1.0e-30));
                    if(lnh_a[a] < lnh_min) {lnh_min = lnh_a[a];}
                    if(lnh_a[a] > lnh_max) {lnh_max = lnh_a[a];}
                    lnh_bar += lnh_a[a];
                }
                lnh_bar *= (1.0 / (double)ML_SFP_N_FIT);
                double var_lnh = 0.0;
                for(int a = 0; a < ML_SFP_N_FIT; a++) {
                    const double dl = lnh_a[a] - lnh_bar;
                    var_lnh += dl * dl;
                }
                if(var_lnh > 1.0e-6) {
                    /* Require all interior targets to lie within the fitted anchor softening range (no extrapolation). */
                    if(pm.skip_cnt > 0 && (pm.t_lnh_min < lnh_min - 1.0e-9 || pm.t_lnh_max > lnh_max + 1.0e-9)) {
                        rej_reason = 4;
                    }
                    for(int a = 0; rej_reason == 0 && a < ML_SFP_N_FIT; a++) {
                        const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                        double drel[3];
                        sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                        const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                        double psi_t = 0.0, ap[3], hp_t[6];
                        eval_poly_and_derivs_dev(u, monos, shared, psi_t, ap, hp_t);
                        const double dl = lnh_a[a] - lnh_bar;
                        for(int q = 0; q < 3; q++) {da_dlnh[q] += dl * (ar.acc[q] - ap[q]);}
                    }
                    const double inv_v = 1.0 / (var_lnh + 1.0e-4);
                    for(int q = 0; q < 3; q++) {da_dlnh[q] *= inv_v;}
                }
            }

            unsigned int holdout_fail_mask = 0u;
            double phi0 = 0.0;
#ifdef EVALPOTENTIAL
            if(rej_reason == 0) {
                double phi0_sum = 0.0, phi_rms2 = 0.0;
                for(int a = 0; a < ML_SFP_N_FIT; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                    double psi = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_dev(u, monos, shared, psi, ap_t, hp_t);
                    phi0_sum += (ar.phi + ar.phi_self) + pm.scale * psi;
                    phi_rms2 += ar.phi * ar.phi;
                }
                phi0 = phi0_sum / (double)ML_SFP_N_FIT;
                const double phi_rms = sqrt(fmax(phi_rms2 / (double)ML_SFP_N_FIT, 1.0e-30));
                for(int h_k = ML_SFP_N_FIT; h_k < ML_SFP_N_ANCH; h_k++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + h_k);
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                    double psi = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_dev(u, monos, shared, psi, ap_t, hp_t);
                    const double phi_pred = (phi0 - pm.scale * psi) - ar.phi_self;
                    const double ep = fabs(phi_pred - ar.phi) / phi_rms;
                    if(!isfinite(ep) || ep > ML_SFP_ACC_TOL) {holdout_fail_mask |= 1u; break;}
                }
            }
#endif

            double j_coef[3][4] = {{0}};
            double v_bar[3] = {0.0, 0.0, 0.0};
            int jerk_ok = 0;
#ifdef COMPUTE_JERK_IN_GRAVTREE
            if(rej_reason == 0) {
                for(int a = 0; a < ML_SFP_N_FIT; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    v_bar[0] += ar.vel[0]; v_bar[1] += ar.vel[1]; v_bar[2] += ar.vel[2];
                }
                v_bar[0] *= (1.0 / (double)ML_SFP_N_FIT);
                v_bar[1] *= (1.0 / (double)ML_SFP_N_FIT);
                v_bar[2] *= (1.0 / (double)ML_SFP_N_FIT);

                double AJ[4][4] = {{0}}, rhsJ[3][4] = {{0}};
                double j_rms2 = 0.0;
                for(int a = 0; a < ML_SFP_N_ANCH; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    j_rms2 += ar.jerk[0]*ar.jerk[0] + ar.jerk[1]*ar.jerk[1] + ar.jerk[2]*ar.jerk[2];
                }
                const double j_rms = sqrt(fmax(j_rms2 / (double)ML_SFP_N_ANCH, 1.0e-30));
                for(int a = 0; a < ML_SFP_N_FIT; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    const double b4[4] = {1.0, drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                    const double dv[3] = {ar.vel[0] - v_bar[0], ar.vel[1] - v_bar[1], ar.vel[2] - v_bar[2]};
                    const double Tv[3] = {
                        ar.tid[0]*dv[0] + ar.tid[3]*dv[1] + ar.tid[4]*dv[2],
                        ar.tid[3]*dv[0] + ar.tid[1]*dv[1] + ar.tid[5]*dv[2],
                        ar.tid[4]*dv[0] + ar.tid[5]*dv[1] + ar.tid[2]*dv[2]
                    };
                    for(int r = 0; r < 4; r++) {
                        for(int c = 0; c < 4; c++) {AJ[r][c] += b4[r] * b4[c];}
                        for(int q = 0; q < 3; q++) {rhsJ[q][r] += b4[r] * (ar.jerk[q] - Tv[q]);}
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
                    if(piv != col) {
                        for(int c = col; c < 7; c++) {double tmp = M4[col][c]; M4[col][c] = M4[piv][c]; M4[piv][c] = tmp;}
                    }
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
                            if(!isfinite(j_coef[q][r])) {jok = false;}
                        }
                    }
                }
                if(jok && j_rms > 1.0e-20) {
                    for(int h_k = ML_SFP_N_FIT; jok && h_k < ML_SFP_N_ANCH; h_k++) {
                        const SfpAnchorRec &ar = sub_d_anch(a_off + h_k);
                        double drel[3];
                        sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                        const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                        const double dv[3] = {ar.vel[0] - v_bar[0], ar.vel[1] - v_bar[1], ar.vel[2] - v_bar[2]};
                        const double Tv[3] = {
                            ar.tid[0]*dv[0] + ar.tid[3]*dv[1] + ar.tid[4]*dv[2],
                            ar.tid[3]*dv[0] + ar.tid[1]*dv[1] + ar.tid[5]*dv[2],
                            ar.tid[4]*dv[0] + ar.tid[5]*dv[1] + ar.tid[2]*dv[2]
                        };
                        double dj2 = 0.0;
                        for(int q = 0; q < 3; q++) {
                            const double jp = j_coef[q][0] + j_coef[q][1]*u[0] + j_coef[q][2]*u[1] + j_coef[q][3]*u[2] + Tv[q];
                            const double d = jp - ar.jerk[q];
                            dj2 += d * d;
                        }
                        const double ej = sqrt(dj2) / j_rms;
                        if(!isfinite(ej) || ej > 0.05) {jok = false;}
                    }
                }
                jerk_ok = jok ? 1 : 0;
#if !defined(ADAPTIVE_TREEFORCE_UPDATE)
                if(!jerk_ok) {holdout_fail_mask |= 2u;}
#endif
            }
#endif

            if(rej_reason == 0) {
                double max_ea = 0.0, max_eT = 0.0;
                bool bad_a = false, bad_T = false;
                for(int h_k = ML_SFP_N_FIT; h_k < ML_SFP_N_ANCH; h_k++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + h_k);
                    double drel[3];
                    sfp_min_image_dev(ar.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                    const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                    double psi_t = 0.0, ap[3], hp[6];
                    eval_poly_and_derivs_dev(u, monos, shared, psi_t, ap, hp);
                    if(pm.ptype == 0) {
                        const double dl = log(fmax(ar.h_soft, 1.0e-30)) - lnh_bar;
                        ap[0] += da_dlnh[0] * dl; ap[1] += da_dlnh[1] * dl; ap[2] += da_dlnh[2] * dl;
                    }
                    const double dax = ap[0] - ar.acc[0], day = ap[1] - ar.acc[1], daz = ap[2] - ar.acc[2];
                    const double ea = sqrt(dax*dax + day*day + daz*daz) / a_rms;
                    if(!isfinite(ea)) {bad_a = true;} else if(ea > max_ea) {max_ea = ea;}

                    const double dt00 = hp[0]*pm.inv_scale - ar.T_self - ar.tid[0];
                    const double dt11 = hp[1]*pm.inv_scale - ar.T_self - ar.tid[1];
                    const double dt22 = hp[2]*pm.inv_scale - ar.T_self - ar.tid[2];
                    const double dt01 = hp[3]*pm.inv_scale - ar.tid[3];
                    const double dt02 = hp[4]*pm.inv_scale - ar.tid[4];
                    const double dt12 = hp[5]*pm.inv_scale - ar.tid[5];
                    const double eT = sqrt(dt00*dt00 + dt11*dt11 + dt22*dt22 + 2.0*(dt01*dt01 + dt02*dt02 + dt12*dt12)) / T_rms;
                    if(!isfinite(eT)) {bad_T = true;} else if(eT > max_eT) {max_eT = eT;}
                }
                if(bad_a || !(max_ea <= ML_SFP_ACC_TOL)) {holdout_fail_mask |= 4u;}
                if(bad_T || !(max_eT <= ML_SFP_TID_TOL)) {holdout_fail_mask |= 8u;}
                if(holdout_fail_mask != 0u) {rej_reason = 4;}
            }

            SfpPatchRes pr;
            pr.accepted = (rej_reason == 0) ? 1 : 0;
            pr.rej_reason = rej_reason;
            pr.holdout_fail_mask = holdout_fail_mask;
            pr.jerk_ok = jerk_ok;
            sub_d_res(p) = pr;

            shared[34] = da_dlnh[0]; shared[35] = da_dlnh[1]; shared[36] = da_dlnh[2];
            shared[37] = lnh_bar;
            shared[38] = phi0;
            for(int q = 0; q < 3; q++) {
                for(int r = 0; r < 4; r++) {shared[39 + q * 4 + r] = j_coef[q][r];}
            }
            shared[51] = v_bar[0]; shared[52] = v_bar[1]; shared[53] = v_bar[2];
            shared[59] = (double)pr.accepted;
            shared[60] = (double)jerk_ok;
        });

        team.team_barrier();
        volatile int accepted_gate = (shared[59] > 0.5) ? 1 : 0;
        if(accepted_gate) {
            volatile int jerk_ok_i = (shared[60] > 0.5) ? 1 : 0;
            volatile int has_sink_i = (shared[58] > 0.5) ? 1 : 0;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, pm.skip_cnt), [&](const int k) {
                const SfpTargetIn &ti = sub_d_tin(pm.skip_off + k);
                double drel[3];
                sfp_min_image_dev(ti.pos, pm.x0, box_x, box_y, box_z, is_periodic, drel);
                const double u[3] = {drel[0]*pm.inv_scale, drel[1]*pm.inv_scale, drel[2]*pm.inv_scale};
                double psi = 0.0, ap[3], hp[6];
                eval_poly_and_derivs_dev(u, monos, shared, psi, ap, hp);
                if(pm.ptype == 0) {
                    const double dl = log(fmax(ti.h_soft, 1.0e-30)) - shared[37];
                    ap[0] += shared[34] * dl; ap[1] += shared[35] * dl; ap[2] += shared[36] * dl;
                }
                SfpTargetOut to;
                to.acc[0] = ap[0]; to.acc[1] = ap[1]; to.acc[2] = ap[2];
                to.tid[0] = hp[0] * pm.inv_scale - ti.T_self;
                to.tid[1] = hp[1] * pm.inv_scale - ti.T_self;
                to.tid[2] = hp[2] * pm.inv_scale - ti.T_self;
                to.tid[3] = hp[3] * pm.inv_scale;
                to.tid[4] = hp[4] * pm.inv_scale;
                to.tid[5] = hp[5] * pm.inv_scale;
                to.phi    = (shared[38] - pm.scale * psi) - ti.phi_self;
                if(jerk_ok_i) {
                    const double dv[3] = {ti.vel[0] - shared[51], ti.vel[1] - shared[52], ti.vel[2] - shared[53]};
                    const double Tv[3] = {
                        to.tid[0]*dv[0] + to.tid[3]*dv[1] + to.tid[4]*dv[2],
                        to.tid[3]*dv[0] + to.tid[1]*dv[1] + to.tid[5]*dv[2],
                        to.tid[4]*dv[0] + to.tid[5]*dv[1] + to.tid[2]*dv[2]
                    };
                    for(int q = 0; q < 3; q++) {
                        to.jerk[q] = shared[39 + q*4 + 0] + shared[39 + q*4 + 1]*u[0]
                                   + shared[39 + q*4 + 2]*u[1] + shared[39 + q*4 + 3]*u[2] + Tv[q];
                    }
                } else {
                    to.jerk[0] = to.jerk[1] = to.jerk[2] = 0.0;
                }
                if(has_sink_i) {
                    double dx = shared[55] - drel[0], dy = shared[56] - drel[1], dz = shared[57] - drel[2];
                    sfp_wrap_3d_dev(dx, dy, dz, box_x, box_y, box_z, is_periodic);
                    to.xyz_sink[0] = dx; to.xyz_sink[1] = dy; to.xyz_sink[2] = dz;
                    to.d_sink = sqrt(dx*dx + dy*dy + dz*dz);
                } else {
                    to.xyz_sink[0] = shared[55]; to.xyz_sink[1] = shared[56]; to.xyz_sink[2] = shared[57];
                    to.d_sink = shared[54];
                }
                sub_d_tout(pm.skip_off + k) = to;
            });
        }
    });

    Kokkos::deep_copy(exec, sub_h_res, sub_d_res);
    if(total_targets > 0) {Kokkos::deep_copy(exec, sub_h_tout, sub_d_tout);}
    exec.fence();

    int n_fallback = 0;
    long long s_tot = n_patches, s_acc = 0, s_rej = 0, s_saved = 0, s_anch = (long long)n_patches * ML_SFP_N_ANCH, s_fallb = 0;
    long long s_gas_acc = 0, s_gas_saved = 0;
    long long r_nan = 0, r_sink = 0, r_svd = 0, r_phi = 0, r_jerk = 0, r_acc = 0, r_tid = 0, r_jguard = 0;

    for(int t = 0; t < 6; t++) {
        for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
            g_pending.ema_acc_next[t][l] = g_ema_acc[t][l];
            g_pending.ema_seen_next[t][l] = g_ema_seen[t][l];
        }
    }

    for(int p = 0; p < n_patches; p++) {
        const PatchEntry &pe = g_patches[p];
        const SfpPatchRes &pr = g_pools.h_res(p);
        const SfpPatchMeta &pm = g_pools.h_meta(p);
        const bool acc = (pr.accepted != 0);

        if(pe.level >= 0 && pe.level < ML_SFP_MAX_LEVELS) {
            if(acc) {g_pending.lvl_acc[pe.level]++;} else {g_pending.lvl_rej[pe.level]++;}
            if(pe.ptype >= 0 && pe.ptype < 6) {
                g_pending.ema_seen_next[pe.ptype][pe.level]++;
                g_pending.ema_acc_next[pe.ptype][pe.level] =
                    0.90 * g_pending.ema_acc_next[pe.ptype][pe.level] + 0.10 * (acc ? 1.0 : 0.0);
            }
        }

        if(!acc) {
            s_rej++;
            if(pr.rej_reason == 1)      {r_nan++;}
            else if(pr.rej_reason == 2) {r_sink++;}
            else if(pr.rej_reason == 3) {r_svd++;}
            else {
                if(pr.holdout_fail_mask & 1u) {r_phi++;}
                if(pr.holdout_fail_mask & 2u) {r_jerk++;}
                if(pr.holdout_fail_mask & 4u) {r_acc++;}
                if(pr.holdout_fail_mask & 8u) {r_tid++;}
            }
            for(int idx : pe.skipped) {processed_flag[idx] = 0;}
            n_fallback += pm.skip_cnt;
            s_fallb += (long long)pm.skip_cnt;
            continue;
        }

        s_acc++;
        s_saved += (long long)pm.skip_cnt;
        if(pe.ptype == 0) {s_gas_acc++; s_gas_saved += (long long)pm.skip_cnt;}

        for(int k = 0; k < pm.skip_cnt; k++) {
            const int idx = pe.skipped[k];
            const SfpTargetOut &to = g_pools.h_tout(pm.skip_off + k);
            P[idx].GravAccel = Vec3<double>{to.acc[0], to.acc[1], to.acc[2]};
            P[idx].tidal_tensorps[0][0] = to.tid[0];
            P[idx].tidal_tensorps[1][1] = to.tid[1];
            P[idx].tidal_tensorps[2][2] = to.tid[2];
            P[idx].tidal_tensorps[0][1] = P[idx].tidal_tensorps[1][0] = to.tid[3];
            P[idx].tidal_tensorps[0][2] = P[idx].tidal_tensorps[2][0] = to.tid[4];
            P[idx].tidal_tensorps[1][2] = P[idx].tidal_tensorps[2][1] = to.tid[5];
#ifdef EVALPOTENTIAL
            P[idx].Potential = to.phi;
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
            P[idx].GravJerk = Vec3<double>{to.jerk[0], to.jerk[1], to.jerk[2]};
#endif
#ifdef SINK_CALC_DISTANCES
            P[idx].Min_xyz_to_Sink = Vec3<double>{to.xyz_sink[0], to.xyz_sink[1], to.xyz_sink[2]};
            P[idx].Min_Distance_to_Sink = to.d_sink;
#endif
        }
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
        if(!pr.jerk_ok) {
            r_jguard++;
            g_synthesized_indices.insert(g_synthesized_indices.end(), pe.skipped.begin(), pe.skipped.end());
        }
#endif
    }

    g_pending.has_ema_next = true;
    g_pending.tot      = s_tot;
    g_pending.acc      = s_acc;
    g_pending.rej      = s_rej;
    g_pending.saved    = s_saved;
    g_pending.anch     = s_anch;
    g_pending.fallb    = s_fallb;
    g_pending.gas_acc  = s_gas_acc;
    g_pending.gas_saved= s_gas_saved;
    g_pending.r_nan    = r_nan;
    g_pending.r_sink   = r_sink;
    g_pending.r_svd    = r_svd;
    g_pending.r_phi    = r_phi;
    g_pending.r_jerk   = r_jerk;
    g_pending.r_acc    = r_acc;
    g_pending.r_tid    = r_tid;
    g_pending.r_jguard = r_jguard;
    g_patches.clear();
    if(s_saved > 0) {gpu_particles_arena_invalidate();}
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
    long long loc[18 + 2 * ML_SFP_MAX_LEVELS] = {
        g_stat_patches_tot, g_stat_patches_acc, g_stat_patches_rej,
        g_stat_walks_saved, g_stat_walks_anchors, g_stat_walks_fallb,
        g_stat_elig_walks, g_stat_unpatched,
        g_stat_rej_nan, g_stat_rej_sink, g_stat_rej_svd, g_stat_rej_phi,
        g_stat_rej_jerk, g_stat_rej_acc, g_stat_rej_tid, g_stat_jerk_guard,
        g_stat_gas_acc, g_stat_gas_saved
    };
    for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
        loc[18 + l] = g_stat_lvl_acc[l];
        loc[18 + ML_SFP_MAX_LEVELS + l] = g_stat_lvl_rej[l];
    }
    long long glob[18 + 2 * ML_SFP_MAX_LEVELS] = {0};
    MPI_Reduce(loc, glob, 18 + 2 * ML_SFP_MAX_LEVELS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[3] = {g_time_sel, g_time_fit, g_time_fb};
    double tmax[3] = {0.0, 0.0, 0.0};
    MPI_Reduce(tloc, tmax, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[6] > 0)) {
        printf("ML_SHARED_FIELD_PATCHES summary: patches=%lld (acc=%lld [gas=%lld jguard=%lld] rej=%lld [nan=%lld sink=%lld svd=%lld phi=%lld jerk=%lld acc=%lld tid=%lld]) "
               "walks(elig=%lld unpatch=%lld anch=%lld saved=%lld [gas=%lld] fallb=%lld) maxrank_s(sel=%.2f fit=%.2f fb=%.2f)\n",
               glob[0], glob[1], glob[16], glob[15], glob[2],
               glob[8], glob[9], glob[10], glob[11], glob[12], glob[13], glob[14],
               glob[6], glob[7], glob[4], glob[3], glob[17], glob[5],
               tmax[0], tmax[1], tmax[2]);
        if(glob[0] > 0) {
            printf("ML_SHARED_FIELD_PATCHES levels(acc/rej):");
            for(int l = 0; l < ML_SFP_MAX_LEVELS; l++) {
                printf(" L%d=%lld/%lld", l, glob[18 + l], glob[18 + ML_SFP_MAX_LEVELS + l]);
            }
            printf("\n");
        }
        fflush(stdout);
    }
}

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
        g_stat_gas_acc       += g_pending.gas_acc;
        g_stat_gas_saved     += g_pending.gas_saved;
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

void ml_sfp_release_device_pools(void)
{
    g_pools.release();
}

void ml_sfp_finalize(void)
{
    ml_sfp_print_summary();
    ml_sfp_release_device_pools();
#if defined(ML_SFP_SPARSE_POISSON) || defined(ML_SFP_SPARSE_SHADOW)
    ml_sfp_sparse_finalize();
#endif
}

#else /* !COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */

void ml_sfp_select_and_mask(unsigned char *processed_flag) { (void)processed_flag; }
int  ml_sfp_fit_and_fill(unsigned char *processed_flag)    { (void)processed_flag; return 0; }
void ml_sfp_record_fallback_time(double dt_sec)            { (void)dt_sec; }
void ml_sfp_post_finalize(void) {}
void ml_sfp_release_device_pools(void) {}
void ml_sfp_finalize(void)
{
    if(ThisTask == 0) {
        printf("ML_SHARED_FIELD_PATCHES: inactive (requires COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)\n");
        fflush(stdout);
    }
}

#endif /* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */
#endif /* ML_SHARED_FIELD_PATCHES */
