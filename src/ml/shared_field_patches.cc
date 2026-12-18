/* Shared Softened-Field Spatial Patches (GRAVITY_SHARED_FIELD_PATCHES).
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
#include "../gravity/forcetree.h"
#include "../gravity/gpu_gravity_tree.h"
#include "../gravity/let_data.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../gravity/gravtree_force_kernel.h"
#include "../system/gpu_particles_arena.h"
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
#include "../gravity/pm_highres_region.h"
#endif

#ifdef GRAVITY_SHARED_FIELD_PATCHES

#include "ml_solvers.h"
#include "ml_device_arena.h"
#include "shared_field_patches.h"
#if defined(GRAVITY_SFP_SPARSE_POISSON)
#include "sfp_sparse_poisson.h"
#endif

#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL) && defined(PMGRID)
extern float shortrange_table[GRAVTREE_SHORTRANGE_NTAB];
#endif

namespace {

using SfpExecSpace = Kokkos::DefaultExecutionSpace;
using SfpMemSpace  = SfpExecSpace::memory_space;

constexpr int    ML_SFP_MIN_POP      = 24;      /* minimum active targets in a cube to patch */
constexpr int    ML_SFP_N_FIT        = 8;       /* walked fit anchors per patch (8 * 9 = 72 eqs for 34 params) */
constexpr int    ML_SFP_N_HOLD       = 2;       /* walked holdout anchors per patch for OOD verification */
constexpr int    ML_SFP_N_ANCH       = ML_SFP_N_FIT + ML_SFP_N_HOLD;
constexpr int    ML_SFP_N_PARAMS     = 34;      /* degree 1..4 scalar-potential monomials in 3D */
constexpr int    ML_SFP_MAX_LEVELS   = 1;       /* L0 = 0.20*h_soft (+ staggered half-cell pass); L1=0.40*h_soft tested & ruled out (33% acc on FIRE-big) */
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
    int ptype;                    /* species class: 0 = gas, 1 = merged collisionless (Types 1..4) */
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
    int    ags_incomplete;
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

/* Persistent bounded device pools backed by SSOT ml_arena::DeviceBuf1D (pinned host + LayoutRight) */
struct SfpDevicePools
{
    ml_arena::DeviceBuf1D<SfpPatchMeta> b_meta;
    ml_arena::DeviceBuf1D<SfpAnchorRec> b_anch;
    ml_arena::DeviceBuf1D<SfpPatchRes>  b_res;
    ml_arena::DeviceBuf1D<SfpTargetIn>  b_tin;
    ml_arena::DeviceBuf1D<SfpTargetOut> b_tout;

    ml_arena::DeviceBuf1D<SfpPatchMeta>::DevView  d_meta;
    ml_arena::DeviceBuf1D<SfpAnchorRec>::DevView  d_anch;
    ml_arena::DeviceBuf1D<SfpPatchRes>::DevView   d_res;
    ml_arena::DeviceBuf1D<SfpTargetIn>::DevView   d_tin;
    ml_arena::DeviceBuf1D<SfpTargetOut>::DevView  d_tout;

    ml_arena::DeviceBuf1D<SfpPatchMeta>::HostView h_meta;
    ml_arena::DeviceBuf1D<SfpAnchorRec>::HostView h_anch;
    ml_arena::DeviceBuf1D<SfpPatchRes>::HostView  h_res;
    ml_arena::DeviceBuf1D<SfpTargetIn>::HostView  h_tin;
    ml_arena::DeviceBuf1D<SfpTargetOut>::HostView h_tout;

    void ensure(int np, int nt)
    {
        b_meta.ensure(np, "ml_sfp_meta", "ml_sfp_h_meta", 64);
        b_anch.ensure(np * ML_SFP_N_ANCH, "ml_sfp_anch", "ml_sfp_h_anch", 64 * ML_SFP_N_ANCH);
        b_res.ensure(np, "ml_sfp_res", "ml_sfp_h_res", 64);
        b_tin.ensure(nt, "ml_sfp_tin", "ml_sfp_h_tin", 1024);
        b_tout.ensure(nt, "ml_sfp_tout", "ml_sfp_h_tout", 1024);
        d_meta = b_meta.d; h_meta = b_meta.h;
        d_anch = b_anch.d; h_anch = b_anch.h;
        d_res  = b_res.d;  h_res  = b_res.h;
        d_tin  = b_tin.d;  h_tin  = b_tin.h;
        d_tout = b_tout.d; h_tout = b_tout.h;
    }

    void release(void)
    {
        d_meta = {}; d_anch = {}; d_res = {}; d_tin = {}; d_tout = {};
        h_meta = {}; h_anch = {}; h_res = {}; h_tin = {}; h_tout = {};
        b_meta.release(); b_anch.release(); b_res.release(); b_tin.release(); b_tout.release();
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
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

static inline bool is_sfp_eligible(int i)
{
    if(P[i].Mass <= 0.0) {return false;}
    const int t = P[i].Type;
    if(!grav_patch_type_compile_eligible(t)) {return false;}
#ifdef HERMITE_INTEGRATION
    if(eligible_for_hermite(i, P)) {return false;}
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

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
/* Exact near-field gas-gas AGS_zeta pair correction walker (read-only, OpenMP-safe).
 * Uses the SSOT grav_ags_zeta_pair_corr() and grav_apply_foreign_leaf_identity() from
 * gravtree_force_kernel.h. Fails closed (returns false) if any potentially overlapping
 * foreign subtree is truncated/unshippable or if a pseudo-particle is encountered so
 * the caller falls back 100% cleanly to the native tree walk. */
static bool sfp_eval_ags_gas_near_zeta_impl(int target_idx, double da_zeta[3], double dj_zeta[3])
{
    da_zeta[0] = da_zeta[1] = da_zeta[2] = 0.0;
    dj_zeta[0] = dj_zeta[1] = dj_zeta[2] = 0.0;
    if(!force_tree_is_allocated() || !Nodes || !Nextnode || !Extnodes || All.TreeNodeIndexBase <= 0) {return false;}
#if !defined(NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE) && !defined(GRAVITY_HYBRID_OPENING_CRIT)
    /* Under pure Barnes-Hut (ErrTolTheta > 0) without explicit overlap opening, native gravity
     * can accept a multipole overlapping h_i/h_p with no pair zeta; fail closed to native walk. */
    if(All.ErrTolTheta > 0.0) {return false;}
#endif

    const double pmass_i = P[target_idx].Mass;
    if(!(pmass_i > 0.0)) {return true;}

    double h_i = ForceSoftening_KernelRadius(target_idx);
    double zeta_i = 0.0;
    grav_target_select_soft_and_zeta(0, P[target_idx].AGS_zeta, h_i, zeta_i);
    const Vec3<double> pos_i = P[target_idx].Pos;
    const Vec3<double> vel_i = P[target_idx].Vel;

#ifdef PMGRID
#ifdef PM_PLACEHIGHRESREGION
    Vec3<double> pos_pm = pos_i;
    const int pm_hr = pmforce_is_particle_high_res(0, pos_pm) ? 1 : 0;
    const double asmth = pm_hr ? All.Asmth[1] : All.Asmth[0];
#else
    const double asmth = All.Asmth[0];
#endif
    const double asmthfac = grav_pm_asmthfac(asmth);
#endif

    const int treeBase = All.TreeNodeIndexBase;
    const int treeSlots = All.TreeParticleSlots;
    const int localEnd = treeBase + Numnodestree;
    const int foreignBeg = treeBase + MaxNodes;
    const int foreignEnd = foreignBeg + AllocatedForeignNodes;
    const integertime ti_cur = All.Ti_Current;

    int no = treeBase;
    while(no >= 0) {
        if(no < treeBase) {
            if(no >= treeSlots) {return false;}
            if(no != target_idx && P[no].Type == 0 && P[no].Mass > 0.0) {
                Vec3<double> pos_j = P[no].Pos;
                if(P[no].Ti_current != ti_cur) {
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(BOX_REFLECT_X) || defined(BOX_REFLECT_Y) || defined(BOX_REFLECT_Z)
                    return false; /* fail closed so MFV/reflecting-wall drift never diverges from native walk */
#else
                    const double dt_drift = get_drift_factor(P[no].Ti_current, ti_cur, no, 0);
                    if(!std::isfinite(dt_drift)) {return false;}
                    pos_j += P[no].Vel * dt_drift;
#endif
                }
                double dx = pos_j[0] - pos_i[0];
                double dy = pos_j[1] - pos_i[1];
                double dz = pos_j[2] - pos_i[2];
                gravity_box_nearest_image(dx, dy, dz, -1);
                const double r2 = dx*dx + dy*dy + dz*dz;
                if(r2 > 0.0) {
                    /* Match native forcetree.cc:3069: consume source softening & AGS_zeta directly. */
                    const double h_p = ForceSoftening_KernelRadius(no);
                    const double zeta_sec = (double)P[no].AGS_zeta;
                    const double h_max = (h_i > h_p) ? h_i : h_p;
                    if(r2 < h_max * h_max) {
                        const double r = sqrt(r2);
                        double fac_corr = grav_ags_zeta_pair_corr(r, pmass_i, P[no].Mass, 0, 0, h_i, h_p, zeta_i, zeta_sec);
                        if(fac_corr != 0.0) {
#ifdef PMGRID
                            const int tabindex = grav_pm_shortrange_tabindex(asmthfac, r);
                            if(!grav_pm_shortrange_in_range(tabindex)) {fac_corr = 0.0;}
                            else {fac_corr *= (double)shortrange_table[tabindex];}
#endif
                            da_zeta[0] += fac_corr * dx;
                            da_zeta[1] += fac_corr * dy;
                            da_zeta[2] += fac_corr * dz;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                            dj_zeta[0] += fac_corr * (P[no].Vel[0] - vel_i[0]);
                            dj_zeta[1] += fac_corr * (P[no].Vel[1] - vel_i[1]);
                            dj_zeta[2] += fac_corr * (P[no].Vel[2] - vel_i[2]);
#endif
                        }
                    }
                }
            }
            no = Nextnode[no];
            continue;
        }

        const bool in_local = (no < localEnd);
        const bool in_foreign = (no >= foreignBeg && no < foreignEnd);
        if(!in_local && !in_foreign) {
            return false; /* pseudo-particle or out-of-range node: fail closed to native tree walk */
        }

        const struct NODE *nop = &Nodes[no];
        if(nop->u.d.mass <= 0.0) {
            no = nop->u.d.sibling;
            continue;
        }
#if defined(GRAVTREE_CALCULATE_GAS_MASS_IN_NODE)
        if(nop->gasmass <= 0.0) {
            no = nop->u.d.sibling;
            continue;
        }
#endif
        if(TypePresenceMaskTrusted != 0 && in_local && !(nop->u.d.bitflags & (1u << BITFLAG_TOPLEVEL)) &&
           (NODE_TYPE_PRESENCE(nop->u.d.bitflags) & 1u) == 0u) {
            no = nop->u.d.sibling;
            continue;
        }

        int fl_tag = 0;
        int fs = -1;
        if(in_foreign) {
            fs = no - foreignBeg;
            if(!ForeignLeafTag || fs < 0 || fs >= AllocatedForeignNodes) {return false;}
            fl_tag = ForeignLeafTag[fs];
        }
        const grav_node_kind_t node_kind = grav_classify_node(in_foreign ? 1 : 0, fl_tag, nop->u.d.nextnode, nop->u.d.bitflags);

        if(node_kind == GRAV_NODE_FOREIGN_LEAF) {
            int ptype_sec = -1;
            double zeta_sec = 0.0, h_p = 0.0;
            if(!ForeignLeafType || !ForeignLeafZeta || !ForeignLeafSoft) {return false;}
            if(grav_apply_foreign_leaf_identity(fl_tag, ForeignLeafType[fs], (double)ForeignLeafZeta[fs], (double)ForeignLeafSoft[fs],
                                                &ptype_sec, &zeta_sec, &h_p) && ptype_sec == 0) {
                Vec3<double> pos_j = nop->u.d.s;
                if(nop->Ti_current != ti_cur) {
                    const double dt_drift = get_drift_factor(nop->Ti_current, ti_cur, no, 1);
                    if(!std::isfinite(dt_drift)) {return false;}
                    pos_j += Extnodes[no].vs * dt_drift;
                }
                double dx = pos_j[0] - pos_i[0];
                double dy = pos_j[1] - pos_i[1];
                double dz = pos_j[2] - pos_i[2];
                gravity_box_nearest_image(dx, dy, dz, -1);
                const double r2 = dx*dx + dy*dy + dz*dz;
                const double h_max = (h_i > h_p) ? h_i : h_p;
                if(r2 > 0.0 && r2 < h_max * h_max) {
                    const double r = sqrt(r2);
                    double fac_corr = grav_ags_zeta_pair_corr(r, pmass_i, nop->u.d.mass, 0, 0, h_i, h_p, zeta_i, zeta_sec);
                    if(fac_corr != 0.0) {
#ifdef PMGRID
                        const int tabindex = grav_pm_shortrange_tabindex(asmthfac, r);
                        if(!grav_pm_shortrange_in_range(tabindex)) {fac_corr = 0.0;}
                        else {fac_corr *= (double)shortrange_table[tabindex];}
#endif
                        da_zeta[0] += fac_corr * dx;
                        da_zeta[1] += fac_corr * dy;
                        da_zeta[2] += fac_corr * dz;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                        dj_zeta[0] += fac_corr * (Extnodes[no].vs[0] - vel_i[0]);
                        dj_zeta[1] += fac_corr * (Extnodes[no].vs[1] - vel_i[1]);
                        dj_zeta[2] += fac_corr * (Extnodes[no].vs[2] - vel_i[2]);
#endif
                    }
                }
            }
            no = nop->u.d.sibling;
            continue;
        }

        double h_node_max = (double)nop->maxsoft;
        if((double)Extnodes[no].hmax > h_node_max) {h_node_max = (double)Extnodes[no].hmax;}
        if((double)Extnodes[no].hmax_per_type[0] > h_node_max) {h_node_max = (double)Extnodes[no].hmax_per_type[0];}
        if((double)All.ForceSoftening[0] > h_node_max) {h_node_max = (double)All.ForceSoftening[0];}
        double pad_drift = 0.0;
        if(nop->Ti_current != ti_cur) {
            const double dt_drift = (All.ComovingIntegrationOn)
                ? get_drift_factor(nop->Ti_current, ti_cur, 0, 0)
                : ((double)(ti_cur - nop->Ti_current) * All.Timebase_interval);
            if(!(dt_drift >= 0.0) || !std::isfinite(dt_drift)) {return false;}
            pad_drift = (double)Extnodes[no].vmax * dt_drift;
        }
        const double r_search = ((h_i > h_node_max) ? h_i : h_node_max) + 0.5 * (double)nop->len + pad_drift;

        double dx = (double)nop->center[0] - pos_i[0];
        double dy = (double)nop->center[1] - pos_i[1];
        double dz = (double)nop->center[2] - pos_i[2];
        gravity_box_nearest_image(dx, dy, dz, -1);
        if(fabs(dx) > r_search || fabs(dy) > r_search || fabs(dz) > r_search) {
            no = nop->u.d.sibling;
            continue;
        }

        if(node_kind == GRAV_NODE_FOREIGN_TRUNCATED || node_kind == GRAV_NODE_FOREIGN_UNSHIPPABLE) {
            return false; /* overlapping truncated foreign subtree: fail closed */
        }

        no = nop->u.d.nextnode;
    }

    (void)vel_i;
    return true;
}
#endif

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

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
struct SfpAgsNearOut
{
    double  da[3];
    double  dj[3];
    uint8_t ok;
};

struct SfpAgsGasLeaf
{
    double pos[3];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
    double vel[3];
#endif
    double mass;
    double soft; /* < 0 sentinel => undriftable MFV/reflecting gas cell (out.ok = 0) */
    double zeta;
};

static ml_arena::DeviceBuf1D<int>           g_ags_idx;
static ml_arena::DeviceBuf1D<SfpAgsNearOut> g_ags_out;
static ml_arena::DeviceBuf1D<SfpAgsGasLeaf> g_ags_gas_leaf;
static long long                            g_ags_leaf_step       = -1;
static integertime                          g_ags_leaf_ti         = -1;
static int                                  g_ags_leaf_ngas       = -1;
static long long                            g_ags_leaf_decomps    = -1;
static long long                            g_ags_leaf_rearranges = -1;
static const struct particle_data          *g_ags_leaf_pptr       = nullptr;
static double                              *g_ags_drift_table_dev = nullptr;
#ifdef PMGRID
static ml_arena::DeviceBuf1D<float>         g_ags_pm_tab;
static bool                                 g_ags_pm_tab_ready = false;
#endif

static void sfp_ags_release_device_pools(void)
{
    g_ags_idx.release();
    g_ags_out.release();
    g_ags_gas_leaf.release();
    g_ags_leaf_step = -1;
    g_ags_leaf_ti = -1;
    g_ags_leaf_ngas = -1;
    g_ags_leaf_decomps = -1;
    g_ags_leaf_rearranges = -1;
    g_ags_leaf_pptr = nullptr;
    if(g_ags_drift_table_dev) {
        gizmo_gpu_free_shared(g_ags_drift_table_dev);
        g_ags_drift_table_dev = nullptr;
    }
#ifdef PMGRID
    g_ags_pm_tab.release();
    g_ags_pm_tab_ready = false;
#endif
}

static bool sfp_ags_gpu_tree_ready(const struct gpu_gravity_tree_soa_t *&soa_out,
                                   struct DriftKickTableView &dtab_out)
{
    soa_out = nullptr;
    if(gizmo_gpu_default_space_is_host()) {return false;}
    if(!Kokkos::SpaceAccessibility<SfpExecSpace, GIZMO_KOKKOS_SHARED_SPACE>::accessible) {return false;}
    if(!force_tree_is_allocated() || All.TreeNodeIndexBase <= 0) {return false;}
    if(!gpu_gravity_tree_valid()) {return false;}

#ifdef GRAIN_FLUID_PROMOTION
    /* The staged gas table covers only the gas prefix. Promoted grains can lie outside it. */
    for(int i = N_gas; i < NumPart; i++) {
        if(P[i].Type == 0) {return false;}
    }
#endif

    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->mass || !soa->s || !soa->sibling ||
       !soa->nextnode || !soa->bitflags || !soa->maxsoft || !soa->hmax || !soa->vmax ||
       !soa->node_ti || !soa->node_vs || !soa->nextnode_aux) {return false;}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    if(!soa->gasmass) {return false;}
#endif
    if(AllocatedForeignNodes > 0 &&
       (!soa->foreign_leaf_tag || !soa->foreign_leaf_type ||
        !soa->foreign_leaf_zeta || !soa->foreign_leaf_soft)) {return false;}

    if(!gpu_gravity_tree_nodes_current_at(All.Ti_Current)) {
        if(!gpu_gravity_tree_oneway_safe_at(All.Ti_Current)) {
            if(!(gpu_node_dirty_count() > 0 &&
                 gpu_node_dirty_bring_gravity_current(All.Ti_Current) == 0 &&
                 gpu_gravity_tree_oneway_safe_at(All.Ti_Current))) {
                return false;
            }
        }
    }
    if(drift_kick_table_mirror_refresh(&g_ags_drift_table_dev, &dtab_out) != 0) {return false;}
    soa_out = soa;
    return true;
}
#endif

} // anonymous namespace

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
bool ml_sfp_eval_ags_gas_near_zeta_host(int target_idx, double da_zeta[3], double dj_zeta[3])
{
    return sfp_eval_ags_gas_near_zeta_impl(target_idx, da_zeta, dj_zeta);
}

void ml_sfp_eval_ags_gas_near_zeta_batch(const int *target_indices, int n_targets,
                                         double *da_zeta_out, double *dj_zeta_out,
                                         uint8_t *ok_out)
{
    if(n_targets <= 0 || !target_indices || !da_zeta_out || !ok_out) {return;}

    bool hard_ineligible = (!force_tree_is_allocated() || All.TreeNodeIndexBase <= 0);
#if !defined(NEIGHBORS_MUST_BE_COMPUTED_EXPLICITLY_IN_FORCETREE) && !defined(GRAVITY_HYBRID_OPENING_CRIT)
    if(All.ErrTolTheta > 0.0) {hard_ineligible = true;}
#endif
    if(hard_ineligible) {
        for(int m = 0; m < n_targets; m++) {
            da_zeta_out[3 * m + 0] = da_zeta_out[3 * m + 1] = da_zeta_out[3 * m + 2] = 0.0;
            if(dj_zeta_out) {dj_zeta_out[3 * m + 0] = dj_zeta_out[3 * m + 1] = dj_zeta_out[3 * m + 2] = 0.0;}
            ok_out[m] = 0;
        }
        return;
    }

    const struct gpu_gravity_tree_soa_t *soa = nullptr;
    struct DriftKickTableView dtab_snap{};
    if(n_targets >= 32 && sfp_ags_gpu_tree_ready(soa, dtab_snap)) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        SfpExecSpace exec;
        g_ags_idx.ensure(n_targets, "ml_sfp_ags_idx_d", "ml_sfp_ags_idx_h", 1024);
        g_ags_out.ensure(n_targets, "ml_sfp_ags_out_d", "ml_sfp_ags_out_h", 1024);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_targets >= 4096)
#endif
        for(int m = 0; m < n_targets; m++) {g_ags_idx.h(m) = target_indices[m];}
        g_ags_idx.copy_to_device(exec, n_targets);

        const int treeBase   = All.TreeNodeIndexBase;
        const int treeSlots  = All.TreeParticleSlots;
        const int n_gas      = std::max(0, std::min(N_gas, treeSlots));
        const integertime ti_cur = All.Ti_Current;
        const double soft0_floor = (double)All.ForceSoftening[0];
        const bool type_presence_mask_trusted = (TypePresenceMaskTrusted != 0);

        /* Stage compact HBM3e gas-leaf table ONCE per gravity_tree() call (reused across both
         * anchor and target batches). Eliminates all Grace-C2C P[] reads during the device walk
         * and lets non-gas leaves (no >= n_gas) skip with zero memory reads. */
        long long d_now = -1, r_now = -1;
        ghost_exchange_topology_stamp(&d_now, &r_now);
        const bool need_leaf_refresh =
            (g_ags_leaf_step != All.NumCurrentTiStep) ||
            (g_ags_leaf_ti != ti_cur) ||
            (g_ags_leaf_ngas != n_gas) ||
            (g_ags_leaf_decomps != d_now) ||
            (g_ags_leaf_rearranges != r_now) ||
            (g_ags_leaf_pptr != P) ||
            (g_ags_gas_leaf.cap < std::max(n_gas, 1));
        if(need_leaf_refresh) {
            g_ags_gas_leaf.ensure(std::max(n_gas, 1), "ml_sfp_ags_leaf_d", "ml_sfp_ags_leaf_h", 1024);
            if(n_gas > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_gas >= 4096)
#endif
                for(int no = 0; no < n_gas; no++) {
                    SfpAgsGasLeaf gl{};
                    if(P[no].Type == 0 && P[no].Mass > 0.0) {
                        gl.mass = (double)P[no].Mass;
                        gl.zeta = (double)P[no].AGS_zeta;
                        gl.soft = (double)ForceSoftening_KernelRadius(no);
                        double jx = (double)P[no].Pos[0];
                        double jy = (double)P[no].Pos[1];
                        double jz = (double)P[no].Pos[2];
                        if(P[no].Ti_current != ti_cur) {
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(BOX_REFLECT_X) || defined(BOX_REFLECT_Y) || defined(BOX_REFLECT_Z)
                            gl.soft = -1.0;
#else
                            const double dt_drift = get_drift_factor(P[no].Ti_current, ti_cur, no, 0);
                            if(!std::isfinite(dt_drift)) {
                                gl.soft = -1.0;
                            } else {
                                jx += (double)P[no].Vel[0] * dt_drift;
                                jy += (double)P[no].Vel[1] * dt_drift;
                                jz += (double)P[no].Vel[2] * dt_drift;
                            }
#endif
                        }
                        gl.pos[0] = jx; gl.pos[1] = jy; gl.pos[2] = jz;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                        gl.vel[0] = (double)P[no].Vel[0];
                        gl.vel[1] = (double)P[no].Vel[1];
                        gl.vel[2] = (double)P[no].Vel[2];
#endif
                    }
                    g_ags_gas_leaf.h(no) = gl;
                }
                g_ags_gas_leaf.copy_to_device(exec, n_gas);
            }
            g_ags_leaf_step       = All.NumCurrentTiStep;
            g_ags_leaf_ti         = ti_cur;
            g_ags_leaf_ngas       = n_gas;
            g_ags_leaf_decomps    = d_now;
            g_ags_leaf_rearranges = r_now;
            g_ags_leaf_pptr       = P;
        }

#ifdef PMGRID
        if(!g_ags_pm_tab_ready) {
            g_ags_pm_tab.ensure(GRAVTREE_SHORTRANGE_NTAB, "ml_sfp_ags_pm_d", "ml_sfp_ags_pm_h", GRAVTREE_SHORTRANGE_NTAB);
            for(int t = 0; t < GRAVTREE_SHORTRANGE_NTAB; t++) {g_ags_pm_tab.h(t) = shortrange_table[t];}
            g_ags_pm_tab.copy_to_device(exec, GRAVTREE_SHORTRANGE_NTAB);
            g_ags_pm_tab_ready = true;
        }
        auto d_pm_tab = g_ags_pm_tab.d;
#endif

        auto d_idx      = g_ags_idx.d;
        auto d_out      = g_ags_out.d;
        auto d_gas_leaf = g_ags_gas_leaf.d;
        const int localEnd   = treeBase + Numnodestree;
        const int foreignBeg = treeBase + MaxNodes;
        const int foreignEnd = foreignBeg + AllocatedForeignNodes;
        const int maxNodes   = MaxNodes;
        const int flCap      = soa->foreign_leaf_cap;
        const int nnAuxSize  = soa->nextnode_aux_size;

        const Vec3<MyFloat>     *t_center  = soa->center;
        const MyFloat           *t_len     = soa->len;
        const Vec3<MyGravFloat> *t_s       = soa->s;
        const MyGravFloat       *t_mass    = soa->mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        const MyGravFloat       *t_gasmass = soa->gasmass;
#endif
        const int               *t_sib     = soa->sibling;
        const int               *t_next    = soa->nextnode;
        const unsigned int      *t_flags   = soa->bitflags;
        const MyGravFloat       *t_maxsoft = soa->maxsoft;
        const MyGravFloat       *t_hmax    = soa->hmax;
        const MyGravFloat       *t_vmax    = soa->vmax;
        const Vec3<MyGravFloat> *t_vs      = soa->node_vs;
        const integertime       *t_ti      = soa->node_ti;
        const int               *t_nn_aux  = soa->nextnode_aux;
        const int               *t_fl_tag  = soa->foreign_leaf_tag;
        const int               *t_fl_type = soa->foreign_leaf_type;
        const MyFloat           *t_fl_zeta = soa->foreign_leaf_zeta;
        const MyFloat           *t_fl_soft = soa->foreign_leaf_soft;

        Kokkos::parallel_for("ml_sfp_ags_gas_near_zeta_dev",
            Kokkos::RangePolicy<SfpExecSpace>(exec, 0, n_targets),
            KOKKOS_LAMBDA(const int m) {
                SfpAgsNearOut out{};
                out.da[0] = out.da[1] = out.da[2] = 0.0;
                out.dj[0] = out.dj[1] = out.dj[2] = 0.0;
                out.ok = 1;

                const int target_idx = d_idx(m);
                if(target_idx < 0 || target_idx >= n_gas) {out.ok = 0; d_out(m) = out; return;}
                const SfpAgsGasLeaf tg = d_gas_leaf(target_idx);
                const double pmass_i = tg.mass;
                if(!(pmass_i > 0.0)) {d_out(m) = out; return;}
                if(tg.soft < 0.0) {out.ok = 0; d_out(m) = out; return;}

                double h_i = tg.soft;
                double zeta_i = 0.0;
                grav_target_select_soft_and_zeta(0, tg.zeta, h_i, zeta_i);
                const double px_i = tg.pos[0];
                const double py_i = tg.pos[1];
                const double pz_i = tg.pos[2];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                const double vx_i = tg.vel[0];
                const double vy_i = tg.vel[1];
                const double vz_i = tg.vel[2];
#endif

#ifdef PMGRID
#ifdef PM_PLACEHIGHRESREGION
                Vec3<double> pos_pm{px_i, py_i, pz_i};
                const int pm_hr = pmforce_is_particle_high_res(0, pos_pm) ? 1 : 0;
                const double asmth = pm_hr ? (double)All.Asmth[1] : (double)All.Asmth[0];
#else
                const double asmth = (double)All.Asmth[0];
#endif
                const double asmthfac = grav_pm_asmthfac(asmth);
#endif

                double da0 = 0.0, da1 = 0.0, da2 = 0.0;
                double dj0 = 0.0, dj1 = 0.0, dj2 = 0.0;
                int no = treeBase;
                while(no >= 0) {
                    if(no < treeBase) {
                        if(no >= treeSlots || no >= nnAuxSize) {out.ok = 0; break;}
                        if(no < n_gas && no != target_idx) {
                            const SfpAgsGasLeaf gl = d_gas_leaf(no);
                            if(gl.mass > 0.0) {
                                if(gl.soft < 0.0) {out.ok = 0; break;}
                                double dx = gl.pos[0] - px_i;
                                double dy = gl.pos[1] - py_i;
                                double dz = gl.pos[2] - pz_i;
                                gravity_box_nearest_image(dx, dy, dz, -1);
                                const double r2 = dx*dx + dy*dy + dz*dz;
                                if(r2 > 0.0) {
                                    const double h_p = gl.soft;
                                    const double h_max = (h_i > h_p) ? h_i : h_p;
                                    if(r2 < h_max * h_max) {
                                        const double r = sqrt(r2);
                                        double fac_corr = grav_ags_zeta_pair_corr(r, pmass_i, gl.mass, 0, 0,
                                                                                  h_i, h_p, zeta_i, gl.zeta);
                                        if(fac_corr != 0.0) {
#ifdef PMGRID
                                            const int tabindex = grav_pm_shortrange_tabindex(asmthfac, r);
                                            if(!grav_pm_shortrange_in_range(tabindex)) {fac_corr = 0.0;}
                                            else {fac_corr *= (double)d_pm_tab(tabindex);}
#endif
                                            da0 += fac_corr * dx;
                                            da1 += fac_corr * dy;
                                            da2 += fac_corr * dz;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                                            dj0 += fac_corr * (gl.vel[0] - vx_i);
                                            dj1 += fac_corr * (gl.vel[1] - vy_i);
                                            dj2 += fac_corr * (gl.vel[2] - vz_i);
#endif
                                        }
                                    }
                                }
                            }
                        }
                        no = t_nn_aux[no];
                        continue;
                    }

                    const bool in_local   = (no < localEnd);
                    const bool in_foreign = (no >= foreignBeg && no < foreignEnd);
                    if(!in_local && !in_foreign) {out.ok = 0; break;}

                    const int slot = no - treeBase;
                    const double nmass = (double)t_mass[slot];
                    if(nmass <= 0.0) {no = t_sib[slot]; continue;}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
                    if((double)t_gasmass[slot] <= 0.0) {no = t_sib[slot]; continue;}
#endif
                    const unsigned int nflags = t_flags[slot];
                    if(type_presence_mask_trusted && in_local && !(nflags & (1u << BITFLAG_TOPLEVEL)) &&
                       (NODE_TYPE_PRESENCE(nflags) & 1u) == 0u) {
                        no = t_sib[slot];
                        continue;
                    }
                    int fl_tag = 0;
                    int fs = -1;
                    if(in_foreign) {
                        fs = slot - maxNodes;
                        if(fs < 0 || fs >= flCap) {out.ok = 0; break;}
                        fl_tag = t_fl_tag[fs];
                    }
                    const grav_node_kind_t node_kind = grav_classify_node(in_foreign ? 1 : 0, fl_tag, t_next[slot], nflags);

                    if(node_kind == GRAV_NODE_FOREIGN_LEAF) {
                        int ptype_sec = -1;
                        double zeta_sec = 0.0, h_p = 0.0;
                        if(grav_apply_foreign_leaf_identity(fl_tag, t_fl_type[fs], (double)t_fl_zeta[fs], (double)t_fl_soft[fs],
                                                            &ptype_sec, &zeta_sec, &h_p) && ptype_sec == 0) {
                            double jx = (double)t_s[slot][0];
                            double jy = (double)t_s[slot][1];
                            double jz = (double)t_s[slot][2];
                            const integertime nti = t_ti[slot];
                            if(nti != ti_cur) {
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                                out.ok = 0; break;
#else
                                const double dt_drift = get_drift_factor_impl(nti, ti_cur, 1.0, &dtab_snap);
                                if(!isfinite(dt_drift)) {out.ok = 0; break;}
                                jx += (double)t_vs[slot][0] * dt_drift;
                                jy += (double)t_vs[slot][1] * dt_drift;
                                jz += (double)t_vs[slot][2] * dt_drift;
#endif
                            }
                            double dx = jx - px_i;
                            double dy = jy - py_i;
                            double dz = jz - pz_i;
                            gravity_box_nearest_image(dx, dy, dz, -1);
                            const double r2 = dx*dx + dy*dy + dz*dz;
                            const double h_max = (h_i > h_p) ? h_i : h_p;
                            if(r2 > 0.0 && r2 < h_max * h_max) {
                                const double r = sqrt(r2);
                                double fac_corr = grav_ags_zeta_pair_corr(r, pmass_i, nmass, 0, 0, h_i, h_p, zeta_i, zeta_sec);
                                if(fac_corr != 0.0) {
#ifdef PMGRID
                                    const int tabindex = grav_pm_shortrange_tabindex(asmthfac, r);
                                    if(!grav_pm_shortrange_in_range(tabindex)) {fac_corr = 0.0;}
                                    else {fac_corr *= (double)d_pm_tab(tabindex);}
#endif
                                    da0 += fac_corr * dx;
                                    da1 += fac_corr * dy;
                                    da2 += fac_corr * dz;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                                    dj0 += fac_corr * ((double)t_vs[slot][0] - vx_i);
                                    dj1 += fac_corr * ((double)t_vs[slot][1] - vy_i);
                                    dj2 += fac_corr * ((double)t_vs[slot][2] - vz_i);
#endif
                                }
                            }
                        }
                        no = t_sib[slot];
                        continue;
                    }

                    double h_node_max = (double)t_maxsoft[slot];
                    if((double)t_hmax[slot] > h_node_max) {h_node_max = (double)t_hmax[slot];}
                    if(soft0_floor > h_node_max) {h_node_max = soft0_floor;}
                    double pad_drift = 0.0;
                    const integertime nti = t_ti[slot];
                    if(nti != ti_cur) {
                        if(nti > ti_cur) {out.ok = 0; break;}
                        pad_drift = motion_bound_widening((double)t_vmax[slot], nti, ti_cur, &dtab_snap);
                        if(!(pad_drift >= 0.0) || !isfinite(pad_drift)) {out.ok = 0; break;}
                    }
                    const double r_search = ((h_i > h_node_max) ? h_i : h_node_max) + 0.5 * (double)t_len[slot] + pad_drift;

                    double dx = (double)t_center[slot][0] - px_i;
                    double dy = (double)t_center[slot][1] - py_i;
                    double dz = (double)t_center[slot][2] - pz_i;
                    gravity_box_nearest_image(dx, dy, dz, -1);
                    if(fabs(dx) > r_search || fabs(dy) > r_search || fabs(dz) > r_search) {
                        no = t_sib[slot];
                        continue;
                    }
                    if(node_kind == GRAV_NODE_FOREIGN_TRUNCATED || node_kind == GRAV_NODE_FOREIGN_UNSHIPPABLE) {
                        out.ok = 0; break;
                    }
                    no = t_next[slot];
                }

                out.da[0] = da0; out.da[1] = da1; out.da[2] = da2;
                out.dj[0] = dj0; out.dj[1] = dj1; out.dj[2] = dj2;
                d_out(m) = out;
            });

        g_ags_out.copy_to_host(exec, n_targets);
        exec.fence();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_targets >= 4096)
#endif
        for(int m = 0; m < n_targets; m++) {
            const SfpAgsNearOut &o = g_ags_out.h(m);
            ok_out[m] = o.ok;
            da_zeta_out[3 * m + 0] = o.da[0];
            da_zeta_out[3 * m + 1] = o.da[1];
            da_zeta_out[3 * m + 2] = o.da[2];
            if(dj_zeta_out) {
                dj_zeta_out[3 * m + 0] = o.dj[0];
                dj_zeta_out[3 * m + 1] = o.dj[1];
                dj_zeta_out[3 * m + 2] = o.dj[2];
            }
        }
        return;
    }

    /* Exact host OpenMP fallback when the GPU batch is unavailable or ineligible. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) if(n_targets >= 64)
#endif
    for(int m = 0; m < n_targets; m++) {
        double da[3], dj[3];
        const bool ok = sfp_eval_ags_gas_near_zeta_impl(target_indices[m], da, dj);
        ok_out[m] = ok ? 1 : 0;
        da_zeta_out[3 * m + 0] = da[0];
        da_zeta_out[3 * m + 1] = da[1];
        da_zeta_out[3 * m + 2] = da[2];
        if(dj_zeta_out) {
            dj_zeta_out[3 * m + 0] = dj[0];
            dj_zeta_out[3 * m + 1] = dj[1];
            dj_zeta_out[3 * m + 2] = dj[2];
        }
    }
}
#endif

void ml_sfp_select_and_mask(unsigned char *processed_flag)
{
    init_monomials();
    init_ema();
    g_patches.clear();
    g_synthesized_indices.clear();
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    g_ags_leaf_step = -1;
#endif
#if defined(GRAVITY_SFP_SPARSE_POISSON)
    g_sp_candidates.clear();
#endif
    g_pending = SfpPendingAttempt{};

    if(All.NumCurrentTiStep == 0) {
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
        return;
    }

    const int n_act = (int)ActiveParticleList.size();
    if(n_act < ML_SFP_MIN_POP) {
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        ml_sfp_sparse_select(g_sp_candidates, processed_flag);
#endif
        return;
    }

    g_pending.active = true;
    const double t0 = my_second();

    const int skip_probe_mask = (g_consec_zero_patch_steps >= 16) ? 63 : 15;

    /* Early O(1) sparse-regime skip BEFORE the O(n_act) key-build loop when dense 0.20*h_soft
     * Type-0 gas patching is inactive (gas compile-ineligible or ADAPTIVE_GRAVSOFT_FORGAS where
     * h_soft = h_sml ~ d_nn routes to S1 instead of L0) and L0 produced 0 patches across >= 8
     * consecutive large steps without a population surge. */
    if((!grav_patch_gas_compile_eligible || grav_patch_gas_uses_ags_near_split) &&
       g_consec_zero_patch_steps >= 8 && ((g_sel_calls + 1) & skip_probe_mask) != 0 &&
       (g_max_zero_elig <= 0 || n_act <= 2 * g_max_zero_elig)) {
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        const bool skip_s1 = ml_sfp_sparse_should_skip_step(n_act);
        if(!skip_s1) {
            for(int ii = 0; ii < n_act; ii++) {
                const int i = ActiveParticleList[ii];
                if(processed_flag[i] || (P[i].Type == 0 && !grav_patch_gas_uses_ags_near_split)) {continue;}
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        if(!skip_s1) {ml_sfp_sparse_select(g_sp_candidates, processed_flag, /*throttle_checked=*/true);}
#endif
        return;
    }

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
#pragma omp parallel for num_threads(key_nthr) schedule(static)
        for(int tid = 0; tid < key_nthr; tid++) {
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
                if(P[i].Type == 0 && !grav_patch_gas_uses_ags_near_split) {lg = 1;}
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
                /* Merge compatible collisionless species (Type 1..4) sharing pm_reg & softening bin qh
             * into one spatial class (type_class=1), keeping Type-0 gas isolated (type_class=0) (Codex P2-2). */
            const int type_class = (P[i].Type == 0) ? 0 : 1;
            const int tag = (((type_class << 1) | pm_reg) << 16) | ((qh + 32768) & 0xFFFF);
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
            if(P[i].Type == 0 && !grav_patch_gas_uses_ags_near_split) {has_gas = true;}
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
            /* Merge compatible collisionless species (Type 1..4) sharing pm_reg & softening bin qh
             * into one spatial class (type_class=1), keeping Type-0 gas isolated (type_class=0) (Codex P2-2). */
            const int type_class = (P[i].Type == 0) ? 0 : 1;
            const int tag = (((type_class << 1) | pm_reg) << 16) | ((qh + 32768) & 0xFFFF);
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        const bool skip_s1 = ml_sfp_sparse_should_skip_step(n_elig);
        if(!skip_s1) {
            for(const auto &k : g_keys) {
                if(P[k.pidx].Type != 0 || grav_patch_gas_uses_ags_near_split) {g_sp_candidates.push_back(k.pidx);}
            }
        }
#endif
        g_pending.t_sel = timediff(t0, my_second());
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        if(!skip_s1) {ml_sfp_sparse_select(g_sp_candidates, processed_flag, /*throttle_checked=*/true);}
#endif
        return;
    }

    std::vector<unsigned char> is_anch;
    std::vector<double> min_d2;
    bool probe_used[6][ML_SFP_MAX_LEVELS] = {{false}};
    const bool probe_step = (((g_sel_calls + 1) & 63) == 0);

    /* Dense softening-core selection:
     *   pass 0: L0 (0.20*h_soft) aligned grid
     *   pass 1: L0 (0.20*h_soft) half-cell staggered (+0.5*dx) pass on leftovers (rescues face-split clusters;
     *           skipped on giant sparse steps where pass 0 found 0 patches so m13z0 sel stays <0.5s) */
    for(int pass = 0; pass < 2 && (int)g_keys.size() >= ML_SFP_MIN_POP; pass++) {
        const int lvl = 0;
        if(pass == 1) {
            if(g_patches.empty() && n_elig >= 16384 && !has_gas) {
                break; /* line 694 handles remaining g_keys into unpatched + g_sp_candidates once */
            }
            /* Staggered half-cell shift on L0 leftovers */
            const size_t nk = g_keys.size();
            for(size_t k = 0; k < nk; k++) {
                SfpKeyIdx &e = g_keys[k];
                const double inv_dx = 1.0 / e.dx;
                e.ix = (int64_t)floor(P[e.pidx].Pos[0] * inv_dx + 0.5);
                e.iy = (int64_t)floor(P[e.pidx].Pos[1] * inv_dx + 0.5);
                e.iz = (int64_t)floor(P[e.pidx].Pos[2] * inv_dx + 0.5);
            }
        }
        ml_parallel_sort(g_keys, sfp_key_less);
        g_leftover.clear();
        const int n_cur = (int)g_keys.size();

        int run_start = 0;
        while(run_start < n_cur) {
            int run_end = run_start + 1;
            while(run_end < n_cur && sfp_key_same(g_keys[run_start], g_keys[run_end])) {run_end++;}
            const int np = run_end - run_start;
            const int ptype = (g_keys[run_start].tag >> 17) & 0x7;
            if(np < ML_SFP_MIN_POP) {
                if(pass == 0) {
                    for(int k = run_start; k < run_end; k++) {g_leftover.push_back(g_keys[k]);}
                } else {
                    g_pending.unpatched += (long long)np;
#if defined(GRAVITY_SFP_SPARSE_POISSON)
                    for(int k = run_start; k < run_end; k++) {
                        if(P[g_keys[k].pidx].Type != 0 || grav_patch_gas_uses_ags_near_split) {g_sp_candidates.push_back(g_keys[k].pidx);}
                    }
#endif
                }
                run_start = run_end;
                continue;
            }

            if(lvl >= 1 && ptype >= 0 && ptype < 6 &&
               g_ema_seen[ptype][lvl] >= 12 && g_ema_acc[ptype][lvl] < ML_SFP_THROTTLE_EMA) {
                if(!probe_step || probe_used[ptype][lvl]) {
                    g_pending.unpatched += (long long)np;
#if defined(GRAVITY_SFP_SPARSE_POISSON)
                    for(int k = run_start; k < run_end; k++) {
                        if(P[g_keys[k].pidx].Type != 0 || grav_patch_gas_uses_ags_near_split) {g_sp_candidates.push_back(g_keys[k].pidx);}
                    }
#endif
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
        for(const auto &k : g_keys) {
            if(P[k.pidx].Type != 0 || grav_patch_gas_uses_ags_near_split) {g_sp_candidates.push_back(k.pidx);}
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
    ml_sfp_sparse_select(g_sp_candidates, processed_flag, /*throttle_checked=*/false, /*l0_active=*/!g_patches.empty());
#endif
}

int ml_sfp_fit_and_fill(unsigned char *processed_flag)
{
    const int n_patches = (int)g_patches.size();
    if(n_patches == 0) {
#if defined(GRAVITY_SFP_SPARSE_POISSON)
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
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    std::vector<int> ags_anch_idx;
    if(grav_patch_gas_uses_ags_near_split) {
        for(int p = 0; p < n_patches; p++) {
            const PatchEntry &pe = g_patches[p];
            if(pe.ptype != 0) {continue;}
            for(int a = 0; a < ML_SFP_N_ANCH; a++) {ags_anch_idx.push_back(pe.anchors[a]);}
        }
    }
    std::vector<double>  ags_anch_da(ags_anch_idx.size() * 3, 0.0);
    std::vector<double>  ags_anch_dj(ags_anch_idx.size() * 3, 0.0);
    std::vector<uint8_t> ags_anch_ok(ags_anch_idx.size(), 0);
    if(!ags_anch_idx.empty()) {
        ml_sfp_eval_ags_gas_near_zeta_batch(ags_anch_idx.data(), (int)ags_anch_idx.size(),
                                            ags_anch_da.data(), ags_anch_dj.data(), ags_anch_ok.data());
    }
    int ags_anch_cursor = 0;
#endif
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
        pm.ags_incomplete = 0;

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
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
            if(grav_patch_gas_uses_ags_near_split && pe.ptype == 0) {
                const int m = ags_anch_cursor++;
                if(!ags_anch_ok[m]) {
                    pm.ags_incomplete = 1;
                } else if(!pm.ags_incomplete) {
                    ar.acc[0] -= ags_anch_da[3 * m + 0];
                    ar.acc[1] -= ags_anch_da[3 * m + 1];
                    ar.acc[2] -= ags_anch_da[3 * m + 2];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                    ar.jerk[0] -= ags_anch_dj[3 * m + 0];
                    ar.jerk[1] -= ags_anch_dj[3 * m + 1];
                    ar.jerk[2] -= ags_anch_dj[3 * m + 2];
#endif
                }
            }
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
    const MlBoxGeomPOD bgeom = ml_current_box_geom(boxSize_X, boxSize_Y, boxSize_Z);

#if defined(KOKKOS_ENABLE_HIP)
    using TeamPolicy = Kokkos::TeamPolicy<SfpExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
    using TeamPolicy = Kokkos::TeamPolicy<SfpExecSpace>;
#endif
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
    GIZMO_GPU_ENSURE_ALL_FRESH();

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
            int rej_reason = pm.ags_incomplete ? 1 : 0;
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
            const double no_sink_thresh = 0.5 * sqrt((double)MAX_REAL_NUMBER);
            has_any_sink = (isfinite(d_sink0) && d_sink0 < no_sink_thresh) ? 1 : 0;
            if(rej_reason == 0) {
                bool sink_ok = !has_any_sink || (d_sink0 > 5.0 * pm.scale);
                for(int a = 1; sink_ok && a < ML_SFP_N_ANCH; a++) {
                    const SfpAnchorRec &ar = sub_d_anch(a_off + a);
                    const int h_s = (isfinite(ar.d_sink) && ar.d_sink < no_sink_thresh) ? 1 : 0;
                    if(h_s != has_any_sink) {sink_ok = false; break;}
                    if(!has_any_sink) {continue;}
                    if(!(ar.d_sink > 5.0 * pm.scale)) {sink_ok = false; break;}
                    double drel[3];
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
                    double px = xyz_sink0[0] - drel[0], py = xyz_sink0[1] - drel[1], pz = xyz_sink0[2] - drel[2];
                    ml_wrap_3d_dev(px, py, pz, bgeom);
                    double ex = ar.xyz_sink[0] - px, ey = ar.xyz_sink[1] - py, ez = ar.xyz_sink[2] - pz;
                    ml_wrap_3d_dev(ex, ey, ez, bgeom);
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
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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

            const bool chol_ok = ml_solve_spd_cholesky_team<ML_SFP_N_PARAMS>(team, ATA.data(), ATb_scr, rot_scr, y_scr, shared, ML_SFP_COND_MAX);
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
                        ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
            const bool jerk_active_species =
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                true;
#else
                (pm.ptype > 0);
#endif
            if(rej_reason == 0 && jerk_active_species) {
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
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
                        ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
                    ml_min_image_dev(ar.pos, pm.x0, bgeom, drel);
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
                ml_min_image_dev(ti.pos, pm.x0, bgeom, drel);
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
                    ml_wrap_3d_dev(dx, dy, dz, bgeom);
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

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    std::vector<int> ags_tgt_idx;
    if(grav_patch_gas_uses_ags_near_split) {
        for(int p = 0; p < n_patches; p++) {
            if(g_pools.h_res(p).accepted != 0 && g_patches[p].ptype == 0) {
                for(int idx : g_patches[p].skipped) {ags_tgt_idx.push_back(idx);}
            }
        }
    }
    std::vector<double>  ags_tgt_da(ags_tgt_idx.size() * 3, 0.0);
    std::vector<double>  ags_tgt_dj(ags_tgt_idx.size() * 3, 0.0);
    std::vector<uint8_t> ags_tgt_ok(ags_tgt_idx.size(), 0);
    if(!ags_tgt_idx.empty()) {
        ml_sfp_eval_ags_gas_near_zeta_batch(ags_tgt_idx.data(), (int)ags_tgt_idx.size(),
                                            ags_tgt_da.data(), ags_tgt_dj.data(), ags_tgt_ok.data());
    }
    int ags_tgt_cursor = 0;
#endif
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
        int patch_saved = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
        const bool do_ags_restore = (grav_patch_gas_uses_ags_near_split && pe.ptype == 0);
#else
        const bool do_ags_restore = false;
#endif
        for(int k = 0; k < pm.skip_cnt; k++) {
            const int idx = pe.skipped[k];
            const SfpTargetOut &to = g_pools.h_tout(pm.skip_off + k);
            double da_z[3] = {0.0, 0.0, 0.0};
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
            double dj_z[3] = {0.0, 0.0, 0.0};
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
            if(do_ags_restore) {
                const int m = ags_tgt_cursor++;
                if(!ags_tgt_ok[m]) {
                    processed_flag[idx] = 0;
                    n_fallback++;
                    s_fallb++;
                    continue;
                }
                da_z[0] = ags_tgt_da[3 * m + 0]; da_z[1] = ags_tgt_da[3 * m + 1]; da_z[2] = ags_tgt_da[3 * m + 2];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                dj_z[0] = ags_tgt_dj[3 * m + 0]; dj_z[1] = ags_tgt_dj[3 * m + 1]; dj_z[2] = ags_tgt_dj[3 * m + 2];
#endif
            }
#endif
            (void)do_ags_restore;
            P[idx].GravAccel = Vec3<double>{to.acc[0] + da_z[0], to.acc[1] + da_z[1], to.acc[2] + da_z[2]};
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
#if defined(ADAPTIVE_TREEFORCE_UPDATE)
            P[idx].GravJerk = Vec3<double>{to.jerk[0] + dj_z[0], to.jerk[1] + dj_z[1], to.jerk[2] + dj_z[2]};
#else
            P[idx].GravJerk = Vec3<double>{to.jerk[0], to.jerk[1], to.jerk[2]};
#endif
#endif
#ifdef SINK_CALC_DISTANCES
            P[idx].Min_xyz_to_Sink = Vec3<double>{to.xyz_sink[0], to.xyz_sink[1], to.xyz_sink[2]};
            P[idx].Min_Distance_to_Sink = to.d_sink;
#endif
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
            if(!pr.jerk_ok) {g_synthesized_indices.push_back(idx);}
#endif
            patch_saved++;
        }
        s_saved += (long long)patch_saved;
        if(pe.ptype == 0) {s_gas_acc++; s_gas_saved += (long long)patch_saved;}
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
        if(!pr.jerk_ok && patch_saved > 0) {r_jguard++;}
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
    n_fallback += ml_sfp_sparse_fit_and_fill(processed_flag, g_pending.t_fit);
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
        printf("GRAVITY_SHARED_FIELD_PATCHES summary: patches=%lld (acc=%lld [gas=%lld jguard=%lld] rej=%lld [nan=%lld sink=%lld svd=%lld phi=%lld jerk=%lld acc=%lld tid=%lld]) "
               "walks(elig=%lld unpatch=%lld anch=%lld saved=%lld [gas=%lld] fallb=%lld) maxrank_s(sel=%.2f fit=%.2f fb=%.2f)\n",
               glob[0], glob[1], glob[16], glob[15], glob[2],
               glob[8], glob[9], glob[10], glob[11], glob[12], glob[13], glob[14],
               glob[6], glob[7], glob[4], glob[3], glob[17], glob[5],
               tmax[0], tmax[1], tmax[2]);
        if(glob[0] > 0) {
            printf("GRAVITY_SHARED_FIELD_PATCHES levels(acc/rej):");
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
#if defined(GRAVITY_SFP_SPARSE_POISSON)
    ml_sfp_sparse_post_finalize();
#endif
}

void ml_sfp_release_device_pools(void)
{
    g_pools.release();
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    sfp_ags_release_device_pools();
#endif
}

void ml_sfp_finalize(void)
{
    ml_sfp_print_summary();
    ml_sfp_release_device_pools();
#if defined(GRAVITY_SFP_SPARSE_POISSON)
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
        printf("GRAVITY_SHARED_FIELD_PATCHES: inactive (requires COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)\n");
        fflush(stdout);
    }
}

#endif /* COMPUTE_TIDAL_TENSOR_IN_GRAVTREE */
#endif /* GRAVITY_SHARED_FIELD_PATCHES */
