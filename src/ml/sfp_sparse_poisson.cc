/* Sparse Poisson-Aware Smooth Field Patches (GRAVITY_SFP_SPARSE_POISSON).
 *
 * Unified SSOT companion to GRAVITY_SHARED_FIELD_PATCHES targeting sparse d_nn >> h_soft
 * collisionless galaxies. Zero bytes added to particle_data.
 *
 * Device execution (Kokkos::DefaultExecutionSpace):
 *   - All-source octree clump veto reads directly from gpu_gravity_tree_soa() on device
 *     whenever the GPU tree mirror is valid and current at All.Ti_Current (eliminating
 *     host UVM octree stalls on GPU builds), with exact host fallback otherwise.
 *   - 19-parameter Huber-IRLS Ridge-Phi_3 fit, all 9 holdout gates, Galilean-invariant
 *     GravJerk fit, and interior target synthesis execute in Kokkos::TeamPolicy with
 *     persistent bounded device pools (freed in ml_sfp_sparse_finalize()). */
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

#if defined(GRAVITY_SHARED_FIELD_PATCHES) && defined(GRAVITY_SFP_SPARSE_POISSON) && defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)

#include "ml_solvers.h"
#include "ml_device_arena.h"
#include "ml_halo_surrogate.h"
#include "shared_field_patches.h"
#include "sfp_sparse_poisson.h"

#define SPP_SHADOW_ONLY 0

namespace {

using SppExecSpace = Kokkos::DefaultExecutionSpace;
using SppMemSpace  = SppExecSpace::memory_space;

constexpr int    SPP_N_FIT         = 24;
constexpr int    SPP_N_HOLD        = 8;
constexpr int    SPP_N_ANCH        = SPP_N_FIT + SPP_N_HOLD;
constexpr int    SPP_HALO_N_FIT    = 96;
constexpr int    SPP_HALO_N_HOLD   = 32;
#if !SPP_SHADOW_ONLY
constexpr int    SPP_HALO_N_ANCH   = SPP_HALO_N_FIT + SPP_HALO_N_HOLD;
constexpr int    SPP_HALO_MIN_POP  = 256;
constexpr int    SPP_HALO_MAX_CLUST = 4;
#endif
constexpr int    SPP_N_PARAMS      = 19;    /* curl-free degree 1..3 potential psi(u) */
constexpr int    SPP_MIN_POP       = 64;    /* minimum active targets per sparse cube */
constexpr int    SPP_GAS_AGS_MIN_POP = 48;  /* minimum active adaptive-gas cells per L0(2h) cube (32 anch + >=16 saved) */
constexpr int    SPP_N_LEVELS      = 9;     /* dx = {2, 4, 8, 16, 32, 64, 128, 256, 512} * h_soft */
constexpr double SPP_BASE_MULT     = 2.0;   /* L0_sparse = 2.0 * h_soft */
constexpr double SPP_RIDGE_LO      = 1.0e-6;
constexpr double SPP_RIDGE_HI      = 1.0;
constexpr int    SPP_N_IRLS        = 8;
constexpr double SPP_MAX_REL_MED   = 0.12;
constexpr double SPP_MAX_GEN_R     = 2.5;
constexpr double SPP_GEN_BYPASS    = 0.025;
constexpr double SPP_MAX_REL_BIAS  = 0.045;
constexpr double SPP_MAX_REL_COH   = 0.050;
constexpr double SPP_MAX_A_VAR     = 0.70;
constexpr double SPP_MAX_UNTRIM    = 0.35;  /* untrimmed per-anchor holdout outlier ceiling */
constexpr double SPP_MIN_EIG_3D    = 0.05;  /* 3D directional support floor (rejects planar disks) */
constexpr double SPP_MAX_PHI_REL   = 0.05;  /* holdout Potential consistency tolerance */
constexpr double SPP_OCT_CLUMP_FAC = 10.0;  /* all-source octree sub-node overdensity veto */
constexpr double SPP_THROTTLE_EMA  = 0.45;  /* promote low-acceptance sparse levels upward on rank */
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
constexpr int    SPP_MIN_RANK_CAND_DEV  = 4096;  /* default device octree veto threshold on sparse ranks */
constexpr int    SPP_MIN_RANK_CAND_HOT  = 256;   /* hot-rank threshold when L0 patched this rank or S1 EMA yield >= 20% */
constexpr int    SPP_MIN_RANK_CAND_HOST = 16384; /* host octree fallback threshold on reused-tree steps */
#else
constexpr int    SPP_MIN_RANK_CAND_DEV  = SPP_MIN_POP;
constexpr int    SPP_MIN_RANK_CAND_HOT  = SPP_MIN_POP;
constexpr int    SPP_MIN_RANK_CAND_HOST = SPP_MIN_POP;
#endif

struct SppMonosPOD
{
    int i[SPP_N_PARAMS];
    int j[SPP_N_PARAMS];
    int k[SPP_N_PARAMS];
    int deg[SPP_N_PARAMS];
};

static SppMonosPOD g_monos;
static bool   g_monos_ready = false;
static bool   g_banner_printed = false;

static void init_monos(void)
{
    if(g_monos_ready) {return;}
    int m = 0;
    for(int d = 1; d <= 3; d++) {
        for(int ix = d; ix >= 0; ix--) {
            for(int iy = d - ix; iy >= 0; iy--) {
                g_monos.i[m] = ix;
                g_monos.j[m] = iy;
                g_monos.k[m] = d - ix - iy;
                g_monos.deg[m] = d;
                m++;
            }
        }
    }
    g_monos_ready = true;
}

static void print_startup_banner_once(const char *status_msg)
{
    if(g_banner_printed) {return;}
    g_banner_printed = true;
    if(ThisTask == 0) {
        printf("GRAVITY_SFP_SPARSE (%s): %s\n", SPP_SHADOW_ONLY ? "SHADOW-ONLY" : "LIVE", status_msg);
        fflush(stdout);
    }
}

static inline Vec3<double> spp_min_image(const Vec3<double> &a, const Vec3<double> &b)
{
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    gravity_box_nearest_image(dx, dy, dz, -1);
    return Vec3<double>{dx, dy, dz};
}

#if !SPP_SHADOW_ONLY
static bool spp_finite_vec(const Vec3<double> &v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}
#endif

KOKKOS_INLINE_FUNCTION
static void spp_sort_small(double *arr, int n)
{
    for(int i = 1; i < n; i++) {
        const double v = arr[i];
        int j = i - 1;
        while(j >= 0 && arr[j] > v) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = v;
    }
}

static inline double spp_particle_h(int i)
{
    double h = ForceSoftening_KernelRadius(i);
    if(!(h > 0.0)) {h = All.ForceSoftening[P[i].Type];}
    return h;
}

/* Host fallback octree clump veto (used when GPU tree SoA is not current at All.Ti_Current). */
static bool octree_has_compact_clump_host(const Vec3<double> &ctr, double dx,
                                          double m_active_cube, double m_med, double h_target)
{
    if(!Nodes || !Nextnode || !Extnodes || All.TreeNodeIndexBase <= 0) {return true;}
    const int treeBase   = All.TreeNodeIndexBase;
    const int treeSlots  = All.TreeParticleSlots;
    const int localEnd   = treeBase + Numnodestree;
    const int foreignBeg = treeBase + MaxNodes;
    const int foreignEnd = foreignBeg + AllocatedForeignNodes;
    const double half_q = 0.55 * dx;
    const double m_min_clump = 8.0 * m_med;
    const double len_min = std::max(0.04 * dx, 0.75 * h_target);
    const double len_max = 0.35 * dx;

    double rho_parent = m_active_cube / (dx * dx * dx);
    double best_parent_len = 1.0e300;
    double rho_max_sub = 0.0;

    int no = treeBase;
    int visits = 0;
    while(no >= 0 && visits < 2048) {
        visits++;
        if(no < treeBase) {
            if(no >= treeSlots) {return true;}
            no = Nextnode[no];
            continue;
        }
        const bool in_local   = (no < localEnd);
        const bool in_foreign = (no >= foreignBeg && no < foreignEnd);
        if(!in_local && !in_foreign) {return true;}
        const struct NODE *nd = &Nodes[no];
        const double nlen = (double)nd->len;
        double pad_len = 0.0;
        if(nd->Ti_current != All.Ti_Current) {
            const double dt_drift = (All.ComovingIntegrationOn)
                ? get_drift_factor(nd->Ti_current, All.Ti_Current, 0, 0)
                : ((double)(All.Ti_Current - nd->Ti_current) * All.Timebase_interval);
            if(!(dt_drift >= 0.0) || !std::isfinite(dt_drift)) {return true;}
            pad_len = 2.0 * (double)Extnodes[no].vmax * dt_drift;
        }
        const double eff_hlen = 0.5 * (nlen + pad_len);
        const Vec3<double> d = spp_min_image(Vec3<double>{(double)nd->center[0],
                                                          (double)nd->center[1],
                                                          (double)nd->center[2]}, ctr);
        if(fabs(d[0]) > half_q + eff_hlen || fabs(d[1]) > half_q + eff_hlen || fabs(d[2]) > half_q + eff_hlen) {
            no = nd->u.d.sibling;
            continue;
        }
        const double nmass = (double)nd->u.d.mass;
        const int fslot = no - foreignBeg;
        const int leaf_tag = (in_foreign && ForeignLeafTag != nullptr && fslot >= 0 && fslot < AllocatedForeignNodes)
            ? (int)ForeignLeafTag[fslot] : (in_foreign ? LET_LEAF_TAG_TRUNCATED_AGGREGATE : 0);
        const grav_node_kind_t nkind = grav_classify_node(in_foreign ? 1 : 0, leaf_tag, nd->u.d.nextnode, nd->u.d.bitflags);
        if((nkind == GRAV_NODE_FOREIGN_TRUNCATED || nkind == GRAV_NODE_FOREIGN_UNSHIPPABLE) &&
           nlen > len_min && nd->N_part >= 8 && nmass >= m_min_clump) {
            return true;
        }
        if(nlen >= 0.5 * dx && nlen < best_parent_len &&
           fabs(d[0]) <= eff_hlen && fabs(d[1]) <= eff_hlen && fabs(d[2]) <= eff_hlen && nmass > 0.0) {
            best_parent_len = nlen;
            const double rp = nmass / (nlen * nlen * nlen);
            if(rp > rho_parent) {rho_parent = rp;}
        }
        if(nlen >= len_min && nlen <= len_max && nd->N_part >= 8 && nmass >= m_min_clump) {
            const double rs = nmass / (nlen * nlen * nlen);
            if(rs > rho_max_sub) {rho_max_sub = rs;}
        }
        no = (nlen <= len_min || grav_node_is_terminal(nkind)) ? nd->u.d.sibling : nd->u.d.nextnode;
    }
    if(no >= 0) {return true;}
    return (rho_max_sub > SPP_OCT_CLUMP_FAC * rho_parent);
}

/* POD structs for persistent Kokkos device pools */
struct SppOctQuery
{
    double ctr[3];
    double dx;
    double m_active_cube;
    double m_mean;
    double h_target;
    int    active; /* 1 if passed vox & 3d pre-checks, 0 otherwise */
};

struct SppPatchMeta
{
    double ctr[3];
    double dx;
    double half_dx;
    double inv_half;
    double atfu_dt0_min_fac;
    double atfu_tlim_prev_max_fac;
    int    skip_off;
    int    skip_cnt;
    int    ptype;
};

struct SppAnchorRec
{
    double pos[3];
    double vel[3];
    double acc[3];
    double tid[6];
    double phi;
    double jerk[3];
    double d_sink;
    double xyz_sink[3];
    double atfu_tlim_fac;
    double atfu_dt0_fac;
#if defined(PMGRID) && defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
    double tid_pm[6];
#endif
    int    ok;
};

struct SppTargetIn
{
    double pos[3];
    double vel[3];
    double acc_true[3]; /* shadow-only */
    int    processed;
};

struct SppTargetOut
{
    double acc[3];
    double tid[6];
    double phi;
    double jerk[3];
    double d_sink;
    double xyz_sink[3];
    double sh_err; /* shadow-only */
};

struct SppPatchRes
{
    int accepted;
    int r_nan, r_fit, r_med, r_gen, r_bias, r_coh, r_var, r_untrim, r_phi, r_tid, r_sink, r_jerk;
    int jerk_ok;
};

struct SppDevicePools
{
    ml_arena::DeviceBuf1D<SppOctQuery>  b_oct_q;
    ml_arena::DeviceBuf1D<uint8_t>      b_oct_v;
    ml_arena::DeviceBuf1D<SppPatchMeta> b_meta;
    ml_arena::DeviceBuf1D<SppAnchorRec> b_anch;
    ml_arena::DeviceBuf1D<SppPatchRes>  b_res;
    ml_arena::DeviceBuf1D<SppTargetIn>  b_tin;
    ml_arena::DeviceBuf1D<SppTargetOut> b_tout;

    ml_arena::DeviceBuf1D<SppOctQuery>::DevView   d_oct_q;
    ml_arena::DeviceBuf1D<uint8_t>::DevView       d_oct_v;
    ml_arena::DeviceBuf1D<SppOctQuery>::HostView  h_oct_q;
    ml_arena::DeviceBuf1D<uint8_t>::HostView      h_oct_v;

    ml_arena::DeviceBuf1D<SppPatchMeta>::DevView  d_meta;
    ml_arena::DeviceBuf1D<SppAnchorRec>::DevView  d_anch;
    ml_arena::DeviceBuf1D<SppPatchRes>::DevView   d_res;
    ml_arena::DeviceBuf1D<SppTargetIn>::DevView   d_tin;
    ml_arena::DeviceBuf1D<SppTargetOut>::DevView  d_tout;

    ml_arena::DeviceBuf1D<SppPatchMeta>::HostView h_meta;
    ml_arena::DeviceBuf1D<SppAnchorRec>::HostView h_anch;
    ml_arena::DeviceBuf1D<SppPatchRes>::HostView  h_res;
    ml_arena::DeviceBuf1D<SppTargetIn>::HostView  h_tin;
    ml_arena::DeviceBuf1D<SppTargetOut>::HostView h_tout;

    void ensure_oct(int n)
    {
        b_oct_q.ensure(n, "ml_spp_oct_q", "ml_spp_h_oct_q", 256);
        b_oct_v.ensure(n, "ml_spp_oct_v", "ml_spp_h_oct_v", 256);
        d_oct_q = b_oct_q.d; h_oct_q = b_oct_q.h;
        d_oct_v = b_oct_v.d; h_oct_v = b_oct_v.h;
    }

    void ensure_fit(int np, int nt)
    {
        b_meta.ensure(np, "ml_spp_meta", "ml_spp_h_meta", 64);
        b_anch.ensure(np * SPP_N_ANCH, "ml_spp_anch", "ml_spp_h_anch", 64 * SPP_N_ANCH);
        b_res.ensure(np, "ml_spp_res", "ml_spp_h_res", 64);
        b_tin.ensure(nt, "ml_spp_tin", "ml_spp_h_tin", 1024);
        b_tout.ensure(nt, "ml_spp_tout", "ml_spp_h_tout", 1024);
        d_meta = b_meta.d; h_meta = b_meta.h;
        d_anch = b_anch.d; h_anch = b_anch.h;
        d_res  = b_res.d;  h_res  = b_res.h;
        d_tin  = b_tin.d;  h_tin  = b_tin.h;
        d_tout = b_tout.d; h_tout = b_tout.h;
    }

    void release(void)
    {
        d_oct_q = {}; d_oct_v = {}; h_oct_q = {}; h_oct_v = {};
        d_meta = {}; d_anch = {}; d_res = {}; d_tin = {}; d_tout = {};
        h_meta = {}; h_anch = {}; h_res = {}; h_tin = {}; h_tout = {};
        b_oct_q.release(); b_oct_v.release();
        b_meta.release(); b_anch.release(); b_res.release(); b_tin.release(); b_tout.release();
    }
};

static SppDevicePools g_pools;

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
    if(a.iz  != b.iz)  {return a.iz  < b.iz;}
    return a.pidx < b.pidx;
}

/* S0-12: Exact zero-collision O(N) 6-pass 11-bit LSD radix sort over packed (tag, ix, iy, iz)
 * when all 3 coordinate spans fit in 14 bits (< 16384); falls back to ml_parallel_sort otherwise. */
static void spp_sort_keys(std::vector<SppKeyIdx> &keys)
{
    const size_t n = keys.size();
    if(n < 256 || n > (size_t)UINT32_MAX) {
        ml_parallel_sort(keys, spp_key_less);
        return;
    }
    int64_t ix_min = keys[0].ix, ix_max = keys[0].ix;
    int64_t iy_min = keys[0].iy, iy_max = keys[0].iy;
    int64_t iz_min = keys[0].iz, iz_max = keys[0].iz;
    bool tag_ok = (keys[0].tag >= 0 && keys[0].tag < (1 << 20));
    for(size_t i = 1; i < n; i++) {
        const SppKeyIdx &k = keys[i];
        if(k.ix < ix_min) {ix_min = k.ix;} else if(k.ix > ix_max) {ix_max = k.ix;}
        if(k.iy < iy_min) {iy_min = k.iy;} else if(k.iy > iy_max) {iy_max = k.iy;}
        if(k.iz < iz_min) {iz_min = k.iz;} else if(k.iz > iz_max) {iz_max = k.iz;}
        if(k.tag < 0 || k.tag >= (1 << 20)) {tag_ok = false;}
    }
    if(!tag_ok ||
       (uint64_t)(ix_max - ix_min) >= 16384ULL ||
       (uint64_t)(iy_max - iy_min) >= 16384ULL ||
       (uint64_t)(iz_max - iz_min) >= 16384ULL) {
        ml_parallel_sort(keys, spp_key_less);
        return;
    }
    struct KeyIdx64 { uint64_t key; uint32_t idx; };
    static std::vector<KeyIdx64> buf_a, buf_b;
    static std::vector<SppKeyIdx> tmp_keys;
    buf_a.resize(n);
    buf_b.resize(n);
    for(size_t i = 0; i < n; i++) {
        const SppKeyIdx &k = keys[i];
        const uint64_t pk = ((uint64_t)(uint32_t)k.tag << 42)
                          | ((uint64_t)(k.ix - ix_min) << 28)
                          | ((uint64_t)(k.iy - iy_min) << 14)
                          |  (uint64_t)(k.iz - iz_min);
        buf_a[i] = KeyIdx64{pk, (uint32_t)i};
    }
    constexpr int RADIX_BITS = 11;
    constexpr int RADIX_SIZE = 1 << RADIX_BITS;
    constexpr uint64_t RADIX_MASK = (uint64_t)(RADIX_SIZE - 1);
    uint32_t counts[RADIX_SIZE];
    KeyIdx64 *src = buf_a.data();
    KeyIdx64 *dst = buf_b.data();
    for(int shift = 0; shift < 62; shift += RADIX_BITS) {
        memset(counts, 0, sizeof(counts));
        const uint32_t first_d = (uint32_t)((src[0].key >> shift) & RADIX_MASK);
        bool all_same = true;
        for(size_t i = 0; i < n; i++) {
            const uint32_t d = (uint32_t)((src[i].key >> shift) & RADIX_MASK);
            counts[d]++;
            if(d != first_d) {all_same = false;}
        }
        if(all_same) {continue;}
        uint32_t off = 0;
        for(int b = 0; b < RADIX_SIZE; b++) {
            const uint32_t c = counts[b];
            counts[b] = off;
            off += c;
        }
        for(size_t i = 0; i < n; i++) {
            const uint32_t d = (uint32_t)((src[i].key >> shift) & RADIX_MASK);
            dst[counts[d]++] = src[i];
        }
        std::swap(src, dst);
    }
    tmp_keys.resize(n);
    for(size_t i = 0; i < n; i++) {tmp_keys[i] = keys[src[i].idx];}
    keys.swap(tmp_keys);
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
    int ptype;
};

/* On-the-fly degree 1..3 potential evaluation: uses only 12 stack doubles (96 B),
 * eliminating the Pv[19]/G[3][19]/H[6][19] thread-local stack arrays (1.5 KB each) that
 * caused 6.2 KB CUDA stack frames and local-memory spills. */
KOKKOS_INLINE_FUNCTION
static void eval_poly_and_derivs_sp_dev(const double u[3], const SppMonosPOD &monos,
                                        const double *coef,
                                        double &psi_out,
                                        double ap_out[3],
                                        double hp_out[6])
{
    const double px[4] = {1.0, u[0], u[0] * u[0], u[0] * u[0] * u[0]};
    const double py[4] = {1.0, u[1], u[1] * u[1], u[1] * u[1] * u[1]};
    const double pz[4] = {1.0, u[2], u[2] * u[2], u[2] * u[2] * u[2]};
    double psi = 0.0;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    double h0 = 0.0, h1 = 0.0, h2 = 0.0, h3 = 0.0, h4 = 0.0, h5 = 0.0;
    for(int m = 0; m < SPP_N_PARAMS; m++) {
        const double cm = coef[m];
        const int i = monos.i[m], j = monos.j[m], k = monos.k[m];
        psi += cm * (px[i] * py[j] * pz[k]);
        if(i >= 1) {a0 += cm * ((double)i * px[i - 1] * py[j] * pz[k]);}
        if(j >= 1) {a1 += cm * ((double)j * px[i] * py[j - 1] * pz[k]);}
        if(k >= 1) {a2 += cm * ((double)k * px[i] * py[j] * pz[k - 1]);}
        if(i >= 2) {h0 += cm * ((double)(i * (i - 1)) * px[i - 2] * py[j] * pz[k]);}
        if(j >= 2) {h1 += cm * ((double)(j * (j - 1)) * px[i] * py[j - 2] * pz[k]);}
        if(k >= 2) {h2 += cm * ((double)(k * (k - 1)) * px[i] * py[j] * pz[k - 2]);}
        if(i >= 1 && j >= 1) {h3 += cm * ((double)(i * j) * px[i - 1] * py[j - 1] * pz[k]);}
        if(i >= 1 && k >= 1) {h4 += cm * ((double)(i * k) * px[i - 1] * py[j] * pz[k - 1]);}
        if(j >= 1 && k >= 1) {h5 += cm * ((double)(j * k) * px[i] * py[j - 1] * pz[k - 1]);}
    }
    psi_out = psi;
    ap_out[0] = a0; ap_out[1] = a1; ap_out[2] = a2;
    hp_out[0] = h0; hp_out[1] = h1; hp_out[2] = h2;
    hp_out[3] = h3; hp_out[4] = h4; hp_out[5] = h5;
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

struct SppHaloPatchEntry
{
    Vec3<double> ctr;
    double r_min = 0.0;
    double r_max = 0.0;
    double v_com[3] = {0.0, 0.0, 0.0};
    int    ptype = 0;
    int    fit_anch[SPP_HALO_N_FIT];
    int    hold_anch[SPP_HALO_N_HOLD];
    std::vector<int> skipped;
};

static std::vector<SppKeyIdx>         g_keys, g_left;
static std::vector<SppPatchEntry>     g_patches;
static std::vector<SppHaloPatchEntry> g_halo_patches;
static std::vector<int>               g_synth_indices;

constexpr int SPP_N_ERR_BINS = 8;
#if SPP_SHADOW_ONLY
static const double SPP_ERR_EDGES[SPP_N_ERR_BINS - 1] = {0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50};
#endif

struct SppPending
{
    bool active = false;
    bool ran_select = false;
    bool throttle_probe = false;
    int  min_cand_used = SPP_MIN_RANK_CAND_DEV;
    long long raw_cand = 0, cand = 0, tot = 0, acc = 0, rej = 0;
    long long pre_vox = 0, pre_3d = 0, pre_oct = 0;
    long long oct_dev = 0, oct_host = 0;
    long long saved = 0, anch = 0, fallb = 0;
    long long gas_acc = 0, gas_saved = 0;
    long long halo_acc = 0, halo_rej = 0, halo_saved = 0;
    long long halo_r[8] = {0}; /* pre, sink, chol, oob, force, phi, tidal, jerk */
    long long s1_tot = 0, s1_acc = 0;
    long long r_nan = 0, r_fit = 0, r_med = 0, r_gen = 0, r_bias = 0, r_coh = 0, r_var = 0, r_untrim = 0, r_phi = 0, r_tid = 0, r_sink = 0, r_jerk = 0;
    long long lvl_acc[SPP_N_LEVELS] = {0};
    long long lvl_rej[SPP_N_LEVELS] = {0};
    double    ema_acc_next[6][SPP_N_LEVELS] = {{0}};
    long long ema_seen_next[6][SPP_N_LEVELS] = {{0}};
    bool      has_ema_next = false;
    long long sh_cnt = 0;
    long long sh_bins[SPP_N_ERR_BINS] = {0};
    double    sh_max = 0.0;
    double    t_sel = 0.0, t_fit = 0.0;
    double    t_sel_end = 0.0, t_walk_primary = 0.0;
    long long n_walked_primary = 0;
};

static SppPending g_pend;
static double    g_ema_acc[6][SPP_N_LEVELS];
static long long g_ema_seen[6][SPP_N_LEVELS] = {{0}};
static bool      g_ema_ready = false;
static long long g_sel_calls = 0;

static void init_spp_ema(void)
{
    if(g_ema_ready) {return;}
    for(int t = 0; t < 6; t++) {
        for(int l = 0; l < SPP_N_LEVELS; l++) {
            g_ema_acc[t][l] = 1.0;
            g_ema_seen[t][l] = 0;
        }
    }
    g_ema_ready = true;
}

static long long g_calls = 0;
static double    g_yield_ema = 1.0;
static long long g_yield_calls = 0;
static double    g_s1_cost_ema_us = 0.0;
static long long g_s1_cost_calls = 0;
static double    g_native_walk_ema_us = 0.0;
static long long g_native_walk_calls = 0;
static long long g_low_yield_skip_calls = 0;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
static int       g_roi_probe_mask = 31;
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
static double    g_atfu_acc_ema = 1.0;
static long long g_atfu_seen = 0;
#endif
static double    g_halo_acc_ema = 1.0;
static long long g_halo_seen = 0;
#if !SPP_SHADOW_ONLY
static long long g_halo_skip_calls = 0;
#endif
static double   *g_spp_drift_table_dev = nullptr;

static bool spp_throttle_step(long long n_cand, int throttle_min_cand, bool l0_hot)
{
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    /* Self-calibrating ROI gate on GPU AGS-gas builds:
     * compare measured S1 overhead per saved walk against measured primary native walk cost
     * per walked particle. Fast-exit after 1 clear >1.5x measurement (or >=2 above 0.60x);
     * adaptive probe cadence (1-in-32 backing off to 1-in-256 on persistent bad ROI) refreshes both EMAs. */
    if(grav_patch_gas_uses_ags_near_split && g_s1_cost_calls >= 1 && g_native_walk_calls >= 1 &&
       ((g_s1_cost_ema_us > 1.50 * g_native_walk_ema_us) ||
        (g_s1_cost_calls >= 2 && g_native_walk_calls >= 2 && g_s1_cost_ema_us > 0.60 * g_native_walk_ema_us))) {
        return true;
    }
#endif
    if(!(g_yield_calls >= 3 && g_yield_ema < 0.14)) {return false;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    /* One large accepted patch can save most targets despite many small rejected patches. */
    if(g_atfu_seen >= 32 && g_atfu_acc_ema < 0.05) {return true;}
#endif
    return !l0_hot && n_cand >= throttle_min_cand;
}

static bool spp_gpu_octree_pointers_ok(const struct gpu_gravity_tree_soa_t *soa, bool need_widening)
{
    const int soa_cap = gpu_gravity_tree_capacity();
    const int foreign_end_slot = MaxNodes + AllocatedForeignNodes;
    if(!(soa != nullptr && soa->center != nullptr && soa->len != nullptr &&
         soa->mass != nullptr && soa->sibling != nullptr && soa->nextnode != nullptr &&
         soa->N_part != nullptr && soa->nextnode_aux != nullptr && soa->bitflags != nullptr &&
         soa_cap >= foreign_end_slot && Numnodestree > 0 && All.TreeNodeIndexBase > 0)) {
        return false;
    }
    if(need_widening && (soa->node_ti == nullptr || soa->vmax == nullptr)) {return false;}
    return true;
}

static bool spp_gpu_octree_ready(bool repair_dirty, bool *all_current_out = nullptr)
{
    if(all_current_out) {*all_current_out = false;}
    if(!gpu_gravity_tree_valid()) {return false;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(gpu_gravity_tree_nodes_current_at(All.Ti_Current)) {
        if(!spp_gpu_octree_pointers_ok(soa, /*need_widening=*/false)) {return false;}
        if(all_current_out) {*all_current_out = true;}
        return true;
    }
    /* Reused/dynamically-updated tree: use GIZMO's canonical ONEWAY widen-on-open contract
     * (gpu_gravity_tree_oneway_safe_at + motion_bound_widening on soa->node_ti & soa->vmax). */
    if(!spp_gpu_octree_pointers_ok(soa, /*need_widening=*/true)) {return false;}
    if(gpu_gravity_tree_oneway_safe_at(All.Ti_Current)) {return true;}
    if(repair_dirty) {
        if(gpu_node_dirty_count() > 0 && gpu_node_dirty_bring_gravity_current(All.Ti_Current) == 0) {
            return (gpu_gravity_tree_oneway_safe_at(All.Ti_Current) != 0);
        }
        return false;
    }
    /* Precheck-only: do not mutate dirty claims before admission gates pass. */
    return (gpu_node_dirty_count() > 0 && gpu_node_dirty_unsafe_events() == 0);
}
static long long g_stat_cand = 0, g_stat_tot = 0, g_stat_acc = 0, g_stat_rej = 0;
static long long g_stat_pre_vox = 0, g_stat_pre_3d = 0, g_stat_pre_oct = 0;
static long long g_stat_oct_dev = 0, g_stat_oct_host = 0;
static long long g_stat_saved = 0, g_stat_anch = 0, g_stat_fallb = 0;
static long long g_stat_gas_acc = 0, g_stat_gas_saved = 0;
static long long g_stat_halo_acc = 0, g_stat_halo_rej = 0, g_stat_halo_saved = 0;
static long long g_stat_halo_r[8] = {0};
static long long g_stat_r_nan = 0, g_stat_r_fit = 0, g_stat_r_med = 0, g_stat_r_gen = 0;
static long long g_stat_r_bias = 0, g_stat_r_coh = 0, g_stat_r_var = 0, g_stat_r_untrim = 0, g_stat_r_phi = 0, g_stat_r_tid = 0, g_stat_r_sink = 0, g_stat_r_jerk = 0;
static long long g_stat_lvl_acc[SPP_N_LEVELS] = {0};
static long long g_stat_lvl_rej[SPP_N_LEVELS] = {0};
static long long g_stat_sh_cnt = 0;
static long long g_stat_sh_bins[SPP_N_ERR_BINS] = {0};
static double    g_stat_sh_max = 0.0;
static long long g_stat_crit_cand = 0, g_stat_crit_after = 0;
static double    g_time_sel = 0.0, g_time_fit = 0.0;

static void print_spp_summary(void)
{
    constexpr int N_BASE = 38;
    constexpr int N_TOT  = N_BASE + 2 * SPP_N_LEVELS + SPP_N_ERR_BINS;
    long long loc[N_TOT] = {
        g_stat_cand, g_stat_tot, g_stat_acc, g_stat_rej,
        g_stat_pre_vox, g_stat_pre_3d, g_stat_pre_oct,
        g_stat_saved, g_stat_anch, g_stat_fallb,
        g_stat_r_nan, g_stat_r_fit, g_stat_r_med, g_stat_r_gen,
        g_stat_r_bias, g_stat_r_coh, g_stat_r_var, g_stat_r_untrim, g_stat_r_phi,
        g_stat_sh_cnt, g_stat_r_tid, g_stat_r_sink,
        g_stat_oct_dev, g_stat_oct_host,
        g_stat_gas_acc, g_stat_gas_saved, g_stat_r_jerk,
        g_stat_halo_acc, g_stat_halo_rej, g_stat_halo_saved,
        g_stat_halo_r[0], g_stat_halo_r[1], g_stat_halo_r[2], g_stat_halo_r[3],
        g_stat_halo_r[4], g_stat_halo_r[5], g_stat_halo_r[6], g_stat_halo_r[7]
    };
    int off = N_BASE;
    for(int l = 0; l < SPP_N_LEVELS; l++) {loc[off++] = g_stat_lvl_acc[l];}
    for(int l = 0; l < SPP_N_LEVELS; l++) {loc[off++] = g_stat_lvl_rej[l];}
    for(int b = 0; b < SPP_N_ERR_BINS; b++) {loc[off++] = g_stat_sh_bins[b];}

    long long glob[N_TOT] = {0};
    MPI_Reduce(loc, glob, N_TOT, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    double tloc[5] = {g_time_sel, g_time_fit, g_stat_sh_max, g_s1_cost_ema_us, g_native_walk_ema_us}, tmax[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    MPI_Reduce(tloc, tmax, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0 && (glob[0] > 0 || glob[1] > 0)) {
        printf("GRAVITY_SFP_SPARSE_%s summary: patches=%lld (acc=%lld [gas=%lld] rej=%lld | pre_rej: oct=%lld vox=%lld 3d=%lld | oct_path: dev=%lld host=%lld | "
               "gate_ovlp: nan=%lld fit=%lld med=%lld gen=%lld bias=%lld coh=%lld var=%lld untrim=%lld phi=%lld tid=%lld sink=%lld jerk=%lld) "
               "walks(cand=%lld anch=%lld saved=%lld [gas=%lld] fallb=%lld) halo(acc=%lld rej=%lld skip=%lld) rej(pre/sink/chol/oob/frc/phi/tid/jerk)=%lld/%lld/%lld/%lld/%lld/%lld/%lld/%lld crit_rank(%lld->%lld, %.2fx) maxrank_s(sel=%.2f fit=%.2f) roi_us(s1=%.3f nat=%.3f)\n",
               SPP_SHADOW_ONLY ? "SHADOW" : "POISSON",
               glob[1], glob[2], glob[24], glob[3], glob[6], glob[4], glob[5], glob[22], glob[23],
               glob[10], glob[11], glob[12], glob[13], glob[14], glob[15], glob[16], glob[17], glob[18], glob[20], glob[21], glob[26],
               glob[0], glob[8], glob[7], glob[25], glob[9],
               glob[27], glob[28], glob[29], glob[30], glob[31], glob[32], glob[33], glob[34], glob[35], glob[36], glob[37],
               g_stat_crit_cand, g_stat_crit_after,
               (double)g_stat_crit_cand / std::max(g_stat_crit_after, 1LL),
               tmax[0], tmax[1], tmax[3], tmax[4]);
        if(glob[1] > 0) {
            printf("GRAVITY_SFP_SPARSE_%s levels(acc/rej):", SPP_SHADOW_ONLY ? "SHADOW" : "POISSON");
            for(int l = 0; l < SPP_N_LEVELS; l++) {
                printf(" L%d(%.0fh)=%lld/%lld", l, SPP_BASE_MULT * (double)(1 << l),
                       glob[N_BASE + l], glob[N_BASE + SPP_N_LEVELS + l]);
            }
            printf("\n");
        }
        if(SPP_SHADOW_ONLY && glob[19] > 0) {
            const long long *sb = &glob[N_BASE + 2 * SPP_N_LEVELS];
            const long long sc = glob[19];
            printf("  SHADOW raw_err(|da|/|a|, N=%lld, max=%.3f): <1%%=%.1f%% <2%%=%.1f%% <5%%=%.1f%% <10%%=%.1f%% "
                   "<15%%=%.1f%% <25%%=%.1f%% <50%%=%.1f%% >=50%%=%lld(%.2f%%)\n",
                   sc, tmax[2],
                   100.0 * sb[0] / sc,
                   100.0 * (sb[0] + sb[1]) / sc,
                   100.0 * (sb[0] + sb[1] + sb[2]) / sc,
                   100.0 * (sb[0] + sb[1] + sb[2] + sb[3]) / sc,
                   100.0 * (sb[0] + sb[1] + sb[2] + sb[3] + sb[4]) / sc,
                   100.0 * (sb[0] + sb[1] + sb[2] + sb[3] + sb[4] + sb[5]) / sc,
                   100.0 * (sb[0] + sb[1] + sb[2] + sb[3] + sb[4] + sb[5] + sb[6]) / sc,
                   sb[7], 100.0 * sb[7] / sc);
        }
        fflush(stdout);
    }
}

} /* anonymous namespace */

bool ml_sfp_sparse_should_skip_step(int n_act_hint, bool l0_active)
{
    g_patches.clear();
    g_halo_patches.clear();
    g_synth_indices.clear();
    g_pend = SppPending{};
#if defined(BOX_PERIODIC) && !defined(PMGRID) && defined(EVALPOTENTIAL)
    return true;
#endif
#ifdef BOX_SHEARING
    return true;
#endif
    if(All.NumCurrentTiStep == 0) {return true;}
    const bool use_dev_octree = spp_gpu_octree_ready(/*repair_dirty=*/false);
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    if(!use_dev_octree) {return true;}
#endif
    const bool l0_hot = l0_active && (g_yield_calls < 8 || g_yield_ema >= 0.05);
    const int dev_cand_floor = l0_hot ? SPP_MIN_RANK_CAND_HOT : SPP_MIN_RANK_CAND_DEV;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    const int kThrottleMinCand = dev_cand_floor;
#else
    constexpr int kThrottleMinCand = 65536;
#endif
    const int min_rank_cand = use_dev_octree ? dev_cand_floor : SPP_MIN_RANK_CAND_HOST;
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !SPP_SHADOW_ONLY
    /* Defer to selection when the candidate list may support halo discovery. */
    if(l0_active && n_act_hint >= SPP_HALO_MIN_POP) {return false;}
#endif
    if(n_act_hint < min_rank_cand) {return true;}
    if(spp_throttle_step(n_act_hint, kThrottleMinCand, l0_hot)) {
        g_low_yield_skip_calls++;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
        const int probe_mask = grav_patch_gas_uses_ags_near_split ? g_roi_probe_mask : 31;
#else
        constexpr int probe_mask = 31;
#endif
        if((g_low_yield_skip_calls & probe_mask) != 0) {return true;}
        g_pend.throttle_probe = true;
    }
    return false;
}

/* Floor division for signed keys using only a nonnegative right shift. */
static inline int64_t spp_floor_div_pow2(int64_t v, int shift)
{
    if(v >= 0) {return v >> shift;}
    return -1 - (-(v + 1) >> shift);
}

void ml_sfp_sparse_select(const std::vector<int> &candidates, unsigned char *processed_flag,
                          bool throttle_checked, bool l0_active)
{
    bool consumed_probe = throttle_checked && g_pend.throttle_probe;
    init_monos();
    init_spp_ema();
    g_patches.clear();
    g_halo_patches.clear();
    g_synth_indices.clear();
    g_pend = SppPending{};

#if defined(BOX_PERIODIC) && !defined(PMGRID) && defined(EVALPOTENTIAL)
    print_startup_banner_once("INACTIVE (BOX_PERIODIC + EVALPOTENTIAL without PMGRID)");
    return;
#endif
#ifdef BOX_SHEARING
    print_startup_banner_once("INACTIVE (BOX_SHEARING)");
    return;
#endif
    print_startup_banner_once("ACTIVE (Kokkos device Ridge-Phi_3, K=24+8, octree+8x8x8 pre-gate, levels 2h..512h)");

    if(All.NumCurrentTiStep == 0) {return;}
    const int local_end_slot   = Numnodestree;
    const int foreign_beg_slot = MaxNodes;
    const int foreign_end_slot = MaxNodes + AllocatedForeignNodes;
    bool tree_all_current      = false;
    bool use_dev_octree        = spp_gpu_octree_ready(/*repair_dirty=*/false, &tree_all_current);
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    /* Device-only policy on GPU builds: require GPU tree mirror (current or oneway-safe). */
    if(!use_dev_octree) {return;}
#endif
    /* On hot cluster ranks where L0 already found dense patches (unless S1 repeatedly yielded <5%)
     * or S1 EMA yield >= 20%, unlock GPU-vetoed S1 down to 256 unpatched halo stars (captures
     * FIRE-big's 201s slow-rank treeimbal without touching sparse m13z0 ranks where L0=0). */
    const bool l0_hot = l0_active && (g_yield_calls < 8 || g_yield_ema >= 0.05);
    const int dev_cand_floor = l0_hot ? SPP_MIN_RANK_CAND_HOT : SPP_MIN_RANK_CAND_DEV;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    const int kThrottleMinCand = dev_cand_floor;
#else
    constexpr int kThrottleMinCand = 65536;
#endif
    const int min_rank_cand = use_dev_octree ? dev_cand_floor : SPP_MIN_RANK_CAND_HOST;
    const long long raw_cand = (long long)candidates.size();
    /* Amdahl rank-fraction guard (GPU): if S1 candidates are < 20% of this rank's active
     * particles and L0 found no dense clusters here (e.g. gas-dominated fire2ics rungs),
     * skipping avoids paying a second GPU fallback walk pass for < 3-5% max walk savings. */
    const bool low_amdahl_frac =
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
        (!l0_hot && (long long)ActiveParticleList.size() >= 16384 && raw_cand * 5 < (long long)ActiveParticleList.size());
#else
        false;
#endif
    const bool s1_admitted = (raw_cand >= min_rank_cand && !low_amdahl_frac);
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !SPP_SHADOW_ONLY
    const bool halo_eligible = l0_active && raw_cand >= SPP_HALO_MIN_POP;
#else
    constexpr bool halo_eligible = false;
#endif
    bool skip_s1 = false;
    /* The caller may already have admitted this step as a periodic throttle probe (adaptive on GPU AGS, 1-in-32 elsewhere). */
    if((s1_admitted || halo_eligible) && (!throttle_checked || (halo_eligible && !consumed_probe))
       && spp_throttle_step(raw_cand, kThrottleMinCand, l0_hot)) {
        if(s1_admitted) {
            g_low_yield_skip_calls++;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
            const int probe_mask = grav_patch_gas_uses_ags_near_split ? g_roi_probe_mask : 31;
#else
            constexpr int probe_mask = 31;
#endif
            consumed_probe = (g_low_yield_skip_calls & probe_mask) == 0;
        }
        skip_s1 = !consumed_probe;
        if(skip_s1 && !halo_eligible) {return;}
    }
    if(!s1_admitted && !skip_s1) {
        /* Do not let a non-qualifying (e.g. gas-dominated) step consume a periodic probe slot. */
        if(consumed_probe && g_low_yield_skip_calls > 0) {
            g_low_yield_skip_calls--;
        }
        return;
    }

    const double t0 = my_second();
    if(skip_s1) {
        g_pend.active = true;
        g_pend.raw_cand = g_pend.cand = raw_cand;
    } else {
    /* Now that admission & throttle gates passed, repair any pending host-lazy-drifted node
     * claims (O(claims), zero cost when clean) and refresh device drift tables if widening. */
    struct DriftKickTableView drift_tables{};
    const struct gpu_gravity_tree_soa_t *soa = nullptr;
    if(use_dev_octree) {
        use_dev_octree = spp_gpu_octree_ready(/*repair_dirty=*/true, &tree_all_current);
        if(use_dev_octree && !tree_all_current) {
            if(drift_kick_table_mirror_refresh(&g_spp_drift_table_dev, &drift_tables) != 0) {
                use_dev_octree = false;
            }
        }
        if(use_dev_octree) {soa = gpu_gravity_tree_soa();}
    }
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    if(!use_dev_octree || !soa) {
        if(consumed_probe && g_low_yield_skip_calls > 0) {g_low_yield_skip_calls--;}
        return;
    }
#endif

    g_pend.active = true;
    g_pend.min_cand_used = min_rank_cand;
    g_pend.raw_cand = raw_cand;
    g_pend.n_walked_primary = 0;
    static constexpr double kPow2Quarter[4] = {
        1.0, 1.1892071150027210667, 1.4142135623730950488, 1.6817928305074290861
    };

    g_keys.clear();
    unsigned int present_types = 0;
    const size_t nc = candidates.size();
    g_keys.resize(nc);
    int any_dropped = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:present_types) reduction(+:any_dropped) if(nc >= 4096)
#endif
    for(size_t ci = 0; ci < nc; ci++) {
        const int pidx = candidates[ci];
        const double h = spp_particle_h(pidx);
        if(!(h > 0.0)) {g_keys[ci].pidx = -1; any_dropped++; continue;}
        int pm_reg = 0;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
        if(pmforce_is_particle_high_res(P[pidx].Type, P[pidx].Pos)) {pm_reg = 1;}
#endif
        const int pt = P[pidx].Type;
        const int qh = (grav_patch_gas_uses_ags_near_split && pt == 0)
                     ? (2 * (int)floor(2.0 * log2(h) + 0.5))
                     : (int)floor(4.0 * log2(h) + 0.5);
        const int q_shift = (qh >= 0) ? (qh >> 2) : -(((-qh) + 3) >> 2);
        const double h_q = ldexp(kPow2Quarter[qh & 3], q_shift);
        const double dx0 = SPP_BASE_MULT * h_q;
#ifdef PMGRID
        if(dx0 > 0.25 * All.Asmth[pm_reg]) {g_keys[ci].pidx = -1; any_dropped++; continue;}
#endif
        if(All.BoxSize > 0.0 && dx0 > 0.25 * All.BoxSize) {g_keys[ci].pidx = -1; any_dropped++; continue;}
        if(pt >= 0 && pt < 6) {present_types |= (1u << pt);}
        SppKeyIdx k;
        k.pidx   = pidx;
        k.pm_reg = pm_reg;
        k.tag    = (((pt << 1) | pm_reg) << 16) | (qh & 0xFFFF);
        k.dx     = dx0;
        k.ix     = (int64_t)floor(P[pidx].Pos[0] / dx0);
        k.iy     = (int64_t)floor(P[pidx].Pos[1] / dx0);
        k.iz     = (int64_t)floor(P[pidx].Pos[2] / dx0);
        g_keys[ci] = k;
    }
    if(any_dropped) {
        size_t w = 0;
        for(size_t ci = 0; ci < nc; ci++) {
            if(g_keys[ci].pidx >= 0) {g_keys[w++] = g_keys[ci];}
        }
        g_keys.resize(w);
    }

    g_pend.cand = (long long)g_keys.size();
    if((int)g_keys.size() < min_rank_cand) {
        /* Codex V12.4 P2-2: do not burn a 1-in-32 probe slot when key filtering drops below floor. */
        if(consumed_probe && g_low_yield_skip_calls > 0) {
            g_low_yield_skip_calls--;
        }
        g_pend.t_sel = timediff(t0, my_second());
        return;
    }
    g_pend.ran_select = true;

    const MlBoxGeomPOD bgeom = ml_current_box_geom(boxSize_X, boxSize_Y, boxSize_Z);

    struct CubeRun { size_t s, e; int ptype; };
    struct CubeOut {
        bool accepted = false;
        bool rej_vox = false, rej_3d = false, rej_oct = false;
        SppPatchEntry pe;
    };
    std::vector<CubeRun> runs;
    std::vector<CubeOut> outs;
    std::vector<CubeRun> throttled[6];
    const bool probe_step = (((g_sel_calls + 1) & 63) == 0);
    const long long probe_epoch = (g_sel_calls + 1) >> 6;

    const int min_global_pop = grav_patch_gas_uses_ags_near_split ? SPP_GAS_AGS_MIN_POP : SPP_MIN_POP;
    int key_lvl = 0;
    for(int lvl = 0; lvl < SPP_N_LEVELS && (int)g_keys.size() >= min_global_pop; lvl++) {
        /* Exact zero-approximation skip: on non-probe steps, if every particle type present
         * in g_keys is already EMA-throttled at this level, every run would be pushed straight
         * back into g_left — skip both coordinate re-binning and O(N log N) sorting. */
        if(!probe_step && present_types != 0) {
            bool all_throttled = true;
            for(int pt = 0; pt < 6; pt++) {
                if((present_types & (1u << pt)) &&
                   !(g_ema_seen[pt][lvl] >= 16 && g_ema_acc[pt][lvl] < SPP_THROTTLE_EMA)) {
                    all_throttled = false;
                    break;
                }
            }
            if(all_throttled) {continue;}
        }

        if(lvl > key_lvl) {
            const int shift = lvl - key_lvl;
            const double dx_scale = (double)(1 << shift);
            const size_t nk_rebin = g_keys.size();
            int drop_rebin = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:drop_rebin) if(nk_rebin >= 4096)
#endif
            for(size_t j = 0; j < nk_rebin; j++) {
                SppKeyIdx &k = g_keys[j];
                k.dx *= dx_scale;
#ifdef PMGRID
                if(k.dx > 0.25 * All.Asmth[k.pm_reg]) {k.pidx = -1; drop_rebin++; continue;}
#endif
                if(All.BoxSize > 0.0 && k.dx > 0.25 * All.BoxSize) {k.pidx = -1; drop_rebin++; continue;}
                /* floor(x / (2^s * dx)) = floor(floor(x / dx) / 2^s). */
                k.ix = spp_floor_div_pow2(k.ix, shift);
                k.iy = spp_floor_div_pow2(k.iy, shift);
                k.iz = spp_floor_div_pow2(k.iz, shift);
            }
            if(drop_rebin) {
                size_t write = 0;
                for(size_t j = 0; j < nk_rebin; j++) {
                    if(g_keys[j].pidx >= 0) {g_keys[write++] = g_keys[j];}
                }
                g_keys.resize(write);
            }
            key_lvl = lvl;
            if((int)g_keys.size() < min_global_pop) {break;}
        }

        spp_sort_keys(g_keys);
        g_left.clear();
        runs.clear();
        for(int pt = 0; pt < 6; pt++) {throttled[pt].clear();}
        const size_t nk = g_keys.size();
        size_t s = 0;
        while(s < nk) {
            size_t e = s + 1;
            while(e < nk && spp_key_same(g_keys[s], g_keys[e])) {e++;}
            const int n_pop = (int)(e - s);
            const int ptype = (g_keys[s].tag >> 17) & 0x7;
            const int min_pop = (grav_patch_gas_uses_ags_near_split && ptype == 0) ? SPP_GAS_AGS_MIN_POP : SPP_MIN_POP;
            if(n_pop < min_pop) {
                for(size_t j = s; j < e; j++) {g_left.push_back(g_keys[j]);}
                s = e;
                continue;
            }
            if(ptype >= 0 && ptype < 6 &&
               g_ema_seen[ptype][lvl] >= 16 && g_ema_acc[ptype][lvl] < SPP_THROTTLE_EMA) {
                throttled[ptype].push_back(CubeRun{s, e, ptype});
                s = e;
                continue;
            }
            runs.push_back(CubeRun{s, e, ptype});
            s = e;
        }
        for(int pt = 0; pt < 6; pt++) {
            const size_t nt = throttled[pt].size();
            if(nt == 0) {continue;}
            const size_t probe_idx = probe_step ? (size_t)(probe_epoch % (long long)nt) : nt;
            for(size_t ti = 0; ti < nt; ti++) {
                const CubeRun &tr = throttled[pt][ti];
                if(ti == probe_idx) {
                    runs.push_back(tr);
                } else {
                    for(size_t j = tr.s; j < tr.e; j++) {g_left.push_back(g_keys[j]);}
                }
            }
        }

        const int n_runs = (int)runs.size();
        if(n_runs > 0) {
            outs.clear();
            outs.resize(n_runs);
            if(use_dev_octree) {g_pools.ensure_oct(n_runs);}

            int any_oct_active = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(|:any_oct_active) if(n_runs >= 8)
#endif
            for(int ri = 0; ri < n_runs; ri++) {
                const size_t rs = runs[ri].s;
                const size_t re = runs[ri].e;
                const int n_pop = (int)(re - rs);
                const double dx = g_keys[rs].dx;
                const double inv_half = 2.0 / dx;
                const Vec3<double> ctr{
                    ((double)g_keys[rs].ix + 0.5) * dx,
                    ((double)g_keys[rs].iy + 0.5) * dx,
                    ((double)g_keys[rs].iz + 0.5) * dx
                };

                int c8[512] = {0};
                int c9[729] = {0};
                double u_mean[3] = {0.0, 0.0, 0.0};
                double u_cov[3][3] = {{0.0}};
                double m_active_cube = 0.0;
                for(size_t j = rs; j < re; j++) {
                    const int pi = g_keys[j].pidx;
                    m_active_cube += (double)P[pi].Mass;
                    const Vec3<double> u = spp_min_image(P[pi].Pos, ctr) * inv_half;
                    const double ux = u[0], uy = u[1], uz = u[2];
                    u_mean[0] += ux; u_mean[1] += uy; u_mean[2] += uz;
                    u_cov[0][0] += ux * ux; u_cov[0][1] += ux * uy; u_cov[0][2] += ux * uz;
                    u_cov[1][1] += uy * uy; u_cov[1][2] += uy * uz; u_cov[2][2] += uz * uz;
                    int gx = std::max(0, std::min(7, (int)((ux + 1.0) * 4.0)));
                    int gy = std::max(0, std::min(7, (int)((uy + 1.0) * 4.0)));
                    int gz = std::max(0, std::min(7, (int)((uz + 1.0) * 4.0)));
                    c8[(gx << 6) | (gy << 3) | gz]++;
                    int sx = std::max(0, std::min(8, (int)((ux + 1.0) * 4.0 + 0.5)));
                    int sy = std::max(0, std::min(8, (int)((uy + 1.0) * 4.0 + 0.5)));
                    int sz = std::max(0, std::min(8, (int)((uz + 1.0) * 4.0 + 0.5)));
                    c9[sx * 81 + sy * 9 + sz]++;
                }
                const double inv_n = 1.0 / (double)n_pop;
                u_mean[0] *= inv_n; u_mean[1] *= inv_n; u_mean[2] *= inv_n;
                u_cov[1][0] = u_cov[0][1]; u_cov[2][0] = u_cov[0][2]; u_cov[2][1] = u_cov[1][2];
                for(int a = 0; a < 3; a++)
                    for(int b = 0; b < 3; b++)
                        u_cov[a][b] = u_cov[a][b] * inv_n - u_mean[a] * u_mean[b];

                int max_sub = 0;
                for(int q = 0; q < 512; q++) {if(c8[q] > max_sub) max_sub = c8[q];}
                for(int q = 0; q < 729; q++) {if(c9[q] > max_sub) max_sub = c9[q];}
                const double mean_c = (double)n_pop / 512.0;
                const double thresh_sub = std::max(6.0, mean_c + 4.5 * sqrt(std::max(mean_c, 0.25)) + 0.5 * mean_c);
                const double eig_ratio = min_over_max_eig_3x3(u_cov);
                const double m_mean = m_active_cube / n_pop;

                CubeOut &co = outs[ri];
                co.rej_vox = (max_sub > thresh_sub);
                co.rej_3d  = (eig_ratio < SPP_MIN_EIG_3D);
                const double h_target = dx / (SPP_BASE_MULT * (double)(1 << lvl));
                if(use_dev_octree) {
                    SppOctQuery q;
                    q.ctr[0] = ctr[0]; q.ctr[1] = ctr[1]; q.ctr[2] = ctr[2];
                    q.dx = dx; q.m_active_cube = m_active_cube; q.m_mean = m_mean; q.h_target = h_target;
                    q.active = (!co.rej_vox && !co.rej_3d) ? 1 : 0;
                    g_pools.h_oct_q(ri) = q;
                    any_oct_active |= q.active;
                } else {
                    co.rej_oct = (!co.rej_vox && !co.rej_3d)
                        ? octree_has_compact_clump_host(ctr, dx, m_active_cube, m_mean, h_target) : false;
                }
            }

            if(any_oct_active) {
                g_pend.oct_dev++;
                /* Device-resident all-source octree clump veto over gpu_gravity_tree_soa() */
                auto sub_dq = Kokkos::subview(g_pools.d_oct_q, std::make_pair(0, n_runs));
                auto sub_hq = Kokkos::subview(g_pools.h_oct_q, std::make_pair(0, n_runs));
                auto sub_dv = Kokkos::subview(g_pools.d_oct_v, std::make_pair(0, n_runs));
                auto sub_hv = Kokkos::subview(g_pools.h_oct_v, std::make_pair(0, n_runs));
                SppExecSpace exec;
                Kokkos::deep_copy(exec, sub_dq, sub_hq);

                const int treeBase   = All.TreeNodeIndexBase;
                const int treeSlots  = All.TreeParticleSlots;
                const int auxSize    = soa->nextnode_aux_size;
                const int fcap       = soa->foreign_leaf_cap;
                const Vec3<MyFloat>     *t_center   = soa->center;
                const MyFloat           *t_len      = soa->len;
                const MyGravFloat       *t_mass     = soa->mass;
                const int               *t_sibling  = soa->sibling;
                const int               *t_nextnode = soa->nextnode;
                const unsigned int      *t_bitflags = soa->bitflags;
                const long              *t_npart    = soa->N_part;
                const int               *t_aux      = soa->nextnode_aux;
                const int               *t_ftag     = soa->foreign_leaf_tag;
                const integertime       *t_node_ti  = soa->node_ti;
                const MyFloat           *t_vmax     = soa->vmax;
                const integertime        ti_now     = All.Ti_Current;
                const bool               all_curr   = tree_all_current;
                const DriftKickTableView dtab_snap  = drift_tables;
                GIZMO_GPU_ENSURE_ALL_FRESH();

                Kokkos::parallel_for("ml_spp_dev_octree_clump", Kokkos::RangePolicy<SppExecSpace>(exec, 0, n_runs),
                KOKKOS_LAMBDA(const int ri) {
                    const SppOctQuery q = sub_dq(ri);
                    if(!q.active) {sub_dv(ri) = 0; return;}
                    const double dx = q.dx;
                    const double half_q = 0.55 * dx;
                    const double m_min_clump = 8.0 * q.m_mean;
                    const double len_min = fmax(0.04 * dx, 0.75 * q.h_target);
                    const double len_max = 0.35 * dx;

                    double rho_parent = q.m_active_cube / (dx * dx * dx);
                    double best_parent_len = 1.0e300;
                    double rho_max_sub = 0.0;

                    int no = treeBase;
                    int visits = 0;
                    uint8_t veto = 0;
                    while(no >= 0 && visits < 2048) {
                        visits++;
                        if(no < treeBase) {
                            if(no >= treeSlots || no >= auxSize) {veto = 1; break;}
                            no = t_aux[no];
                            continue;
                        }
                        const int slot = no - treeBase;
                        const bool in_local   = (slot >= 0 && slot < local_end_slot);
                        const bool in_foreign = (slot >= foreign_beg_slot && slot < foreign_end_slot);
                        if(!in_local && !in_foreign) {veto = 1; break;}
                        const double nlen = (double)t_len[slot];
                        double pad_len = 0.0;
                        if(!all_curr) {
                            const integertime nti = t_node_ti[slot];
                            if(nti > ti_now) {veto = 1; break;}
                            if(nti < ti_now) {
                                pad_len = motion_bound_widening((double)t_vmax[slot], nti, ti_now, &dtab_snap);
                                if(!motion_bound_widening_is_valid(pad_len)) {veto = 1; break;}
                            }
                        }
                        const double eff_hlen = 0.5 * (nlen + pad_len);
                        const double nc[3] = {(double)t_center[slot][0], (double)t_center[slot][1], (double)t_center[slot][2]};
                        double d[3];
                        ml_min_image_dev(nc, q.ctr, bgeom, d);
                        if(fabs(d[0]) > half_q + eff_hlen || fabs(d[1]) > half_q + eff_hlen || fabs(d[2]) > half_q + eff_hlen) {
                            no = t_sibling[slot];
                            continue;
                        }
                        const double nmass = (double)t_mass[slot];
                        const long np_node = t_npart[slot];
                        const int nn_next  = t_nextnode[slot];
                        const int nn_sib   = t_sibling[slot];
                        const int fslot    = slot - foreign_beg_slot;
                        const int leaf_tag = (in_foreign && t_ftag != nullptr && fslot >= 0 && fslot < fcap)
                            ? t_ftag[fslot] : (in_foreign ? LET_LEAF_TAG_TRUNCATED_AGGREGATE : 0);
                        const grav_node_kind_t nkind = grav_classify_node(in_foreign ? 1 : 0, leaf_tag, nn_next, t_bitflags[slot]);
                        if((nkind == GRAV_NODE_FOREIGN_TRUNCATED || nkind == GRAV_NODE_FOREIGN_UNSHIPPABLE) &&
                           nlen > len_min && np_node >= 8 && nmass >= m_min_clump) {
                            veto = 1;
                            break;
                        }
                        if(nlen >= 0.5 * dx && nlen < best_parent_len &&
                           fabs(d[0]) <= eff_hlen && fabs(d[1]) <= eff_hlen && fabs(d[2]) <= eff_hlen && nmass > 0.0) {
                            best_parent_len = nlen;
                            const double rp = nmass / (nlen * nlen * nlen);
                            if(rp > rho_parent) {rho_parent = rp;}
                        }
                        if(nlen >= len_min && nlen <= len_max && np_node >= 8 && nmass >= m_min_clump) {
                            const double rs = nmass / (nlen * nlen * nlen);
                            if(rs > rho_max_sub) {rho_max_sub = rs;}
                        }
                        no = (nlen <= len_min || grav_node_is_terminal(nkind)) ? nn_sib : nn_next;
                    }
                    if(!veto && (no >= 0 || rho_max_sub > SPP_OCT_CLUMP_FAC * rho_parent)) {veto = 1;}
                    sub_dv(ri) = veto;
                });
                Kokkos::deep_copy(exec, sub_hv, sub_dv);
                exec.fence();
                for(int ri = 0; ri < n_runs; ri++) {
                    if(!outs[ri].rej_vox && !outs[ri].rej_3d) {outs[ri].rej_oct = (g_pools.h_oct_v(ri) != 0);}
                }
            } else if(!use_dev_octree) {
                g_pend.oct_host++;
            }

            /* Build anchors/skipped lists for cubes passing all pre-gates */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(n_runs >= 8)
#endif
            for(int ri = 0; ri < n_runs; ri++) {
                CubeOut &co = outs[ri];
                if(co.rej_vox || co.rej_3d || co.rej_oct) {continue;}
                const size_t rs = runs[ri].s;
                const size_t re = runs[ri].e;
                const int n_pop = (int)(re - rs);
                const double dx = g_keys[rs].dx;
                SppPatchEntry pe;
                pe.ctr = Vec3<double>{
                    ((double)g_keys[rs].ix + 0.5) * dx,
                    ((double)g_keys[rs].iy + 0.5) * dx,
                    ((double)g_keys[rs].iz + 0.5) * dx
                };
                pe.dx    = dx;
                pe.level = lvl;
                pe.ptype = runs[ri].ptype;
                /* Spatially stratified anchor selection across 8 octants with parity-interleaved
                 * 2-bit Morton code (Codex v10 P1-4 + Claude v11.1 P1-2): every octant receives
                 * 3 fit + 1 holdout anchor, and all 4 slices {0,1,2,3} of gx, gy, gz are sampled
                 * symmetrically by both fit and holdout anchors on a uniform distribution. */
                /* O(n_pop) 64-bucket stable counting sort over parity-interleaved 6-bit Morton code */
                std::vector<uint8_t> m6_buf(n_pop);
                int bcnt[64] = {0};
                const double inv_h_ord = 2.0 / dx;
                for(int loc = 0; loc < n_pop; loc++) {
                    const int pidx = g_keys[rs + loc].pidx;
                    const Vec3<double> u = spp_min_image(P[pidx].Pos, pe.ctr) * inv_h_ord;
                    const int gx = std::max(0, std::min(3, (int)((u[0] + 1.0) * 2.0)));
                    const int gy = std::max(0, std::min(3, (int)((u[1] + 1.0) * 2.0)));
                    const int gz = std::max(0, std::min(3, (int)((u[2] + 1.0) * 2.0)));
                    const int oct = ((gx & 2) << 1) | (gy & 2) | (gz >> 1);
                    const int b2 = (gx & 1) ^ (oct & 1);
                    const int b1 = (gy & 1) ^ ((oct >> 2) & 1);
                    const int b0 = (gz & 1) ^ b2 ^ b1 ^ ((oct >> 1) & 1);
                    const uint8_t morton6 = (uint8_t)((oct << 3) | (b2 << 2) | (b1 << 1) | b0);
                    m6_buf[loc] = morton6;
                    bcnt[morton6]++;
                }
                int boff[64];
                int run_off = 0;
                for(int b = 0; b < 64; b++) {boff[b] = run_off; run_off += bcnt[b];}
                std::vector<int> ord_loc(n_pop);
                for(int loc = 0; loc < n_pop; loc++) {ord_loc[boff[m6_buf[loc]]++] = loc;}
                std::vector<unsigned char> is_anch(n_pop, 0);
                int nf = 0, nh = 0;
                for(int k = 0; k < SPP_N_ANCH; k++) {
                    int oi = (int)(((long long)k * n_pop + n_pop / 2) / SPP_N_ANCH);
                    if(oi >= n_pop) {oi = n_pop - 1;}
                    while(is_anch[ord_loc[oi]]) {oi = (oi + 1) % n_pop;}
                    const int loc = ord_loc[oi];
                    is_anch[loc] = 1;
                    const int pidx = g_keys[rs + loc].pidx;
                    if((k % 4) == 3 && nh < SPP_N_HOLD) {
                        pe.hold_anch[nh++] = pidx;
                    } else if(nf < SPP_N_FIT) {
                        pe.fit_anch[nf++] = pidx;
                    }
                }
                if(nf != SPP_N_FIT || nh != SPP_N_HOLD) {continue;}
                pe.skipped.reserve(n_pop - SPP_N_ANCH);
                for(int loc = 0; loc < n_pop; loc++) {
                    if(!is_anch[loc]) {pe.skipped.push_back(g_keys[rs + loc].pidx);}
                }
                co.accepted = true;
                co.pe = std::move(pe);
            }

            /* Serial deterministic commit into g_patches and processed_flag */
            for(int ri = 0; ri < n_runs; ri++) {
                CubeOut &co = outs[ri];
                if(!co.accepted) {
                    if(co.rej_vox) {g_pend.pre_vox++;}
                    if(co.rej_3d)  {g_pend.pre_3d++;}
                    if(co.rej_oct) {g_pend.pre_oct++;}
                    continue;
                }
#if !SPP_SHADOW_ONLY
                for(int pidx : co.pe.skipped) {processed_flag[pidx] = 1;}
#endif
                g_patches.push_back(std::move(co.pe));
            }
        }
        g_keys.swap(g_left);
    }
    } /* S1 cube selection */

#if !SPP_SHADOW_ONLY
    /* Softening-halo fallback (MLHaloSurrogate): catches dense cluster-halo collisionless stars
     * sitting in [0.25*h_soft, 4.5*h_soft] that S1's octree legitimately clump-vetoed.
     * Scans unpatched non-gas candidates directly (since octree-vetoed runs are dropped from g_keys)
     * and only triggers on ranks with dense clusters (g_pend.pre_oct > 0 || l0_active). */
    bool halo_try = ((g_pend.pre_oct > 0 || l0_active) && (int)candidates.size() >= SPP_HALO_MIN_POP);
    if(halo_try && g_halo_seen >= 6 && g_halo_acc_ema < 0.30) {
        g_halo_skip_calls++;
        if((g_halo_skip_calls & 15) != 0) {halo_try = false;}
    }
    if(halo_try) {
        std::vector<int> s1_anch_ids;
        s1_anch_ids.reserve(g_patches.size() * SPP_N_ANCH);
        for(const auto &pe : g_patches) {
            for(int k = 0; k < SPP_N_FIT; k++)  {s1_anch_ids.push_back(pe.fit_anch[k]);}
            for(int k = 0; k < SPP_N_HOLD; k++) {s1_anch_ids.push_back(pe.hold_anch[k]);}
        }
        std::sort(s1_anch_ids.begin(), s1_anch_ids.end());

        struct HaloCand { int pidx; int tag; double h_soft; };
        std::vector<HaloCand> hcands;
        hcands.reserve(candidates.size());
        for(int pidx : candidates) {
            if(P[pidx].Type == 0 || processed_flag[pidx]) {continue;}
            if(!s1_anch_ids.empty() && std::binary_search(s1_anch_ids.begin(), s1_anch_ids.end(), pidx)) {continue;}
            const double h = spp_particle_h(pidx);
            if(!(h > 1.0e-30)) {continue;}
            int pm_reg = 0;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION)
            if(pmforce_is_particle_high_res(P[pidx].Type, P[pidx].Pos)) {pm_reg = 1;}
#endif
            const int qh = (int)floor(4.0 * log2(h) + 0.5);
            const int tag = (((P[pidx].Type << 1) | pm_reg) << 16) | (qh & 0xFFFF);
            hcands.push_back(HaloCand{pidx, tag, h});
        }
        if((int)hcands.size() >= SPP_HALO_MIN_POP) {
            std::vector<unsigned char> h_claimed(hcands.size(), 0);
            for(int cl = 0; cl < SPP_HALO_MAX_CLUST; cl++) {
                /* Find most populated unclaimed tag group */
                std::vector<int> tags;
                tags.reserve(hcands.size());
                for(size_t i = 0; i < hcands.size(); i++) {
                    if(!h_claimed[i]) {tags.push_back(hcands[i].tag);}
                }
                if((int)tags.size() < SPP_HALO_MIN_POP) {break;}
                std::sort(tags.begin(), tags.end());
                int best_tag = tags[0], best_cnt = 0;
                for(size_t a = 0; a < tags.size(); ) {
                    size_t b = a + 1;
                    while(b < tags.size() && tags[b] == tags[a]) {b++;}
                    if((int)(b - a) > best_cnt) {best_cnt = (int)(b - a); best_tag = tags[a];}
                    a = b;
                }
                if(best_cnt < SPP_HALO_MIN_POP) {break;}

                std::vector<int> grp;
                grp.reserve(best_cnt);
                for(size_t i = 0; i < hcands.size(); i++) {
                    if(!h_claimed[i] && hcands[i].tag == best_tag) {
                        grp.push_back((int)i);
                    }
                }
                if((int)grp.size() < SPP_HALO_MIN_POP) {break;}
                std::sort(grp.begin(), grp.end(), [&](int lhs, int rhs) {
                    return P[hcands[lhs].pidx].OldAcc > P[hcands[rhs].pidx].OldAcc;
                });
                const int seed_pidx = hcands[grp[0]].pidx;
                const Vec3<double> seed_pos = P[seed_pidx].Pos;
                const int n_core = std::max(1, ((int)grp.size() + 3) / 4);
                std::vector<double> cx, cy, cz;
                cx.reserve(n_core); cy.reserve(n_core); cz.reserve(n_core);
                for(int gi = 0; gi < n_core; gi++) {
                    const int pidx = hcands[grp[gi]].pidx;
                    const Vec3<double> d = spp_min_image(P[pidx].Pos, seed_pos);
                    cx.push_back(d[0]); cy.push_back(d[1]); cz.push_back(d[2]);
                }
                const size_t core_mid = (size_t)n_core / 2;
                std::nth_element(cx.begin(), cx.begin() + core_mid, cx.end());
                std::nth_element(cy.begin(), cy.begin() + core_mid, cy.end());
                std::nth_element(cz.begin(), cz.begin() + core_mid, cz.end());
                Vec3<double> ctr = seed_pos + Vec3<double>{cx[core_mid], cy[core_mid], cz[core_mid]};
                const double h_soft = hcands[grp[0]].h_soft;

                /* Top-OldAcc core median avoids a binary/shell seed; use the specified
                 * 6h -> 3h -> 1.5h shrinking-sphere median passes. */
                double r_sh = 6.0 * h_soft;
                for(int it = 0; it < 3; it++) {
                    std::vector<double> sx, sy, sz;
                    sx.reserve(grp.size()); sy.reserve(grp.size()); sz.reserve(grp.size());
                    for(int ci : grp) {
                        const Vec3<double> d = spp_min_image(P[hcands[ci].pidx].Pos, ctr);
                        if(d.norm() <= r_sh) {sx.push_back(d[0]); sy.push_back(d[1]); sz.push_back(d[2]);}
                    }
                    if((int)sx.size() < 32) {break;}
                    const size_t mid = sx.size() / 2;
                    std::nth_element(sx.begin(), sx.begin() + mid, sx.end());
                    std::nth_element(sy.begin(), sy.begin() + mid, sy.end());
                    std::nth_element(sz.begin(), sz.begin() + mid, sz.end());
                    ctr[0] += sx[mid]; ctr[1] += sy[mid]; ctr[2] += sz[mid];
                    r_sh *= 0.5;
                }

                /* Collect halo shell [0.25*h_soft, 4.5*h_soft] */
                const double r_lo_cut = 0.25 * h_soft;
                const double r_hi_cut = 4.50 * h_soft;
                std::vector<std::pair<double, int>> shell;
                shell.reserve(grp.size());
                double r_min_obs = 1.0e300, r_max_obs = 0.0;
                for(int ci : grp) {
                    const double r = spp_min_image(P[hcands[ci].pidx].Pos, ctr).norm();
                    if(r >= r_lo_cut && r <= r_hi_cut) {
                        shell.push_back({r, ci});
                        if(r < r_min_obs) {r_min_obs = r;}
                        if(r > r_max_obs) {r_max_obs = r;}
                    }
                }
                if((int)shell.size() < SPP_HALO_MIN_POP || !(r_max_obs > 1.5 * r_min_obs)) {
                    for(int ci : grp) {h_claimed[ci] = 1;}
                    continue;
                }

                const double r_min = 0.99 * r_min_obs;
                const double r_max = 1.01 * r_max_obs;
                const double inv_lr = 1.0 / log(r_max / r_min);
                const int n_sh = (int)shell.size();
                std::vector<std::vector<int>> strata(10 * 8);
                int populated_bins = 0;
                int bin_counts[10] = {0};
                for(int s = 0; s < n_sh; s++) {
                    const int ci = shell[s].second;
                    const Vec3<double> d = spp_min_image(P[hcands[ci].pidx].Pos, ctr);
                    const double r = shell[s].first;
                    const int rb = std::max(0, std::min(9, (int)(10.0 * log(r / r_min) * inv_lr)));
                    const int oct = ((d[0] >= 0.0) ? 4 : 0) | ((d[1] >= 0.0) ? 2 : 0) | ((d[2] >= 0.0) ? 1 : 0);
                    strata[rb * 8 + oct].push_back(s);
                    bin_counts[rb]++;
                }
                for(int rb = 0; rb < 10; rb++) {if(bin_counts[rb] >= 2) {populated_bins++;}}
                if(populated_bins < 6 || n_sh < SPP_HALO_N_ANCH) {
                    for(int ci : grp) {h_claimed[ci] = 1;}
                    continue;
                }

                SppHaloPatchEntry hp;
                hp.ctr   = ctr;
                hp.r_min = r_min;
                hp.r_max = r_max;
                hp.ptype = P[seed_pidx].Type;
                double m_v[3] = {0.0, 0.0, 0.0};
                double m_sum = 0.0;
                for(int ci : grp) {
                    const int pidx = hcands[ci].pidx;
                    const double m = std::max(0.0, (double)P[pidx].Mass);
                    m_sum += m;
                    for(int d = 0; d < 3; d++) {m_v[d] += m * (double)P[pidx].Vel[d];}
                }
                if(m_sum > 0.0) {
                    for(int d = 0; d < 3; d++) {hp.v_com[d] = m_v[d] / m_sum;}
                }
                std::vector<int> quota(strata.size(), 0), selected;
                selected.reserve(SPP_HALO_N_ANCH);
                int n_selected = 0;
                for(size_t st = 0; st < strata.size(); st++) {
                    const double want = (double)SPP_HALO_N_ANCH * (double)strata[st].size() / (double)n_sh;
                    quota[st] = std::min((int)strata[st].size(), (int)floor(want));
                    if(!strata[st].empty() && quota[st] == 0) {quota[st] = 1;}
                    n_selected += quota[st];
                }
                while(n_selected > SPP_HALO_N_ANCH) {
                    int best_st = -1;
                    int best_q = 1;
                    for(size_t st = 0; st < strata.size(); st++) {
                        if(quota[st] > best_q) {best_q = quota[st]; best_st = (int)st;}
                    }
                    if(best_st < 0) {
                        for(size_t st = strata.size(); st > 0; st--) {
                            if(quota[st - 1] > 0) {best_st = (int)(st - 1); break;}
                        }
                    }
                    if(best_st < 0) {break;}
                    quota[best_st]--;
                    n_selected--;
                }
                while(n_selected < SPP_HALO_N_ANCH) {
                    int best_st = -1;
                    double best_need = -1.0;
                    for(size_t st = 0; st < strata.size(); st++) {
                        if(quota[st] < (int)strata[st].size()) {
                            const double need = (double)SPP_HALO_N_ANCH * (double)strata[st].size() / (double)n_sh - (double)quota[st];
                            if(need > best_need) {best_need = need; best_st = (int)st;}
                        }
                    }
                    if(best_st < 0) {break;}
                    quota[best_st]++;
                    n_selected++;
                }
                std::vector<unsigned char> is_a(n_sh, 0);
                for(size_t st = 0; st < strata.size(); st++) {
                    const int nq = quota[st];
                    for(int q = 0; q < nq; q++) {
                        const int oi = strata[st][(int)(((long long)q * (int)strata[st].size() + (int)strata[st].size() / (2 * nq)) / nq)];
                        if(!is_a[oi] && (int)selected.size() < SPP_HALO_N_ANCH) {is_a[oi] = 1; selected.push_back(oi);}
                    }
                }
                /* Interleave 3:1 fit vs holdout across all log-radius x octant strata so every
                 * radial B-spline interval gets both fit AND holdout anchors (no outer-bin extrapolation!). */
                int nf = 0, nh = 0;
                for(size_t k = 0; k < selected.size(); k++) {
                    const int oi = selected[k];
                    const int pidx = hcands[shell[oi].second].pidx;
                    if(((k & 3u) == 3u && nh < SPP_HALO_N_HOLD) || nf >= SPP_HALO_N_FIT) {
                        if(nh < SPP_HALO_N_HOLD) {hp.hold_anch[nh++] = pidx;}
                    } else {
                        hp.fit_anch[nf++] = pidx;
                    }
                }
                if(nf == SPP_HALO_N_FIT && nh == SPP_HALO_N_HOLD) {
                    hp.skipped.reserve(n_sh - SPP_HALO_N_ANCH);
                    for(int s = 0; s < n_sh; s++) {
                        const int ci = shell[s].second;
                        h_claimed[ci] = 1;
                        if(!is_a[s]) {
                            const int pidx = hcands[ci].pidx;
                            hp.skipped.push_back(pidx);
                            processed_flag[pidx] = 1;
                        }
                    }
                    g_halo_patches.push_back(std::move(hp));
                } else {
                    for(int ci : grp) {h_claimed[ci] = 1;}
                }
            }
        }
    }
#endif
    /* Count exact remaining unmasked active targets (excludes BOTH L0 and S1 masked particles). */
    long long n_unmasked = 0;
    const size_t n_act_tot = ActiveParticleList.size();
    for(size_t ii = 0; ii < n_act_tot; ii++) {
        if(processed_flag[ActiveParticleList[ii]] == 0) {n_unmasked++;}
    }
    g_pend.n_walked_primary = n_unmasked;
    const double t_end_sel = my_second();
    g_pend.t_sel = timediff(t0, t_end_sel);
    g_pend.t_sel_end = t_end_sel;
}

int ml_sfp_sparse_fit_and_fill(unsigned char *processed_flag, double l0_fit_sec)
{
    const int n_patches = (int)g_patches.size();
    const int n_halos   = (int)g_halo_patches.size();
    if(n_patches == 0 && n_halos == 0) {return 0;}
    const double t0 = my_second();
    if(g_pend.t_sel_end > 0.0) {
        const double raw_dt = timediff(g_pend.t_sel_end, t0);
        g_pend.t_walk_primary = std::max(0.0, raw_dt - std::max(0.0, l0_fit_sec));
    }

    int n_fallback = 0;
    long long s_tot = n_patches, s_acc = 0, s_rej = 0;
    long long s_saved = 0, s_anch = (long long)n_patches * SPP_N_ANCH, s_fallb = 0;
    long long s_gas_acc = 0, s_gas_saved = 0;
    long long s_halo_acc = 0, s_halo_rej = 0, s_halo_saved = 0;
    long long halo_r[8] = {0};
    long long r_nan = 0, r_fit = 0, r_med = 0, r_gen = 0, r_bias = 0, r_coh = 0, r_var = 0, r_untrim = 0, r_phi = 0, r_tid = 0, r_sink = 0, r_jerk = 0;
#if SPP_SHADOW_ONLY
    long long sh_cnt = 0;
    long long sh_bins[SPP_N_ERR_BINS] = {0};
    double sh_max = 0.0;
#endif

    for(int t = 0; t < 6; t++) {
        for(int l = 0; l < SPP_N_LEVELS; l++) {
            g_pend.ema_acc_next[t][l] = g_ema_acc[t][l];
            g_pend.ema_seen_next[t][l] = g_ema_seen[t][l];
        }
    }

    if(n_patches > 0) {
    std::vector<int> patch_skip_off(n_patches);
    int total_targets = 0;
    for(int p = 0; p < n_patches; p++) {
        patch_skip_off[p] = total_targets;
        total_targets += (int)g_patches[p].skipped.size();
    }
    g_pools.ensure_fit(n_patches, std::max(total_targets, 1));

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    std::vector<int> patch_ags_anch_off(n_patches, -1);
    std::vector<int> spp_ags_anch_idx;
    if(grav_patch_gas_uses_ags_near_split) {
        for(int p = 0; p < n_patches; p++) {
            const SppPatchEntry &pe = g_patches[p];
            if(pe.ptype != 0) {continue;}
            patch_ags_anch_off[p] = (int)spp_ags_anch_idx.size();
            for(int k = 0; k < SPP_N_FIT; k++)  {spp_ags_anch_idx.push_back(pe.fit_anch[k]);}
            for(int k = 0; k < SPP_N_HOLD; k++) {spp_ags_anch_idx.push_back(pe.hold_anch[k]);}
        }
    }
    std::vector<double>  spp_ags_anch_da(spp_ags_anch_idx.size() * 3, 0.0);
    std::vector<double>  spp_ags_anch_dj(spp_ags_anch_idx.size() * 3, 0.0);
    std::vector<uint8_t> spp_ags_anch_ok(spp_ags_anch_idx.size(), 0);
    if(!spp_ags_anch_idx.empty()) {
        ml_sfp_eval_ags_gas_near_zeta_batch(spp_ags_anch_idx.data(), (int)spp_ags_anch_idx.size(),
                                            spp_ags_anch_da.data(), spp_ags_anch_dj.data(), spp_ags_anch_ok.data());
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) if(n_patches >= 32)
#endif
    for(int p = 0; p < n_patches; p++) {
        const SppPatchEntry &pe = g_patches[p];
        const int t_off = patch_skip_off[p];
        SppPatchMeta &pm = g_pools.h_meta(p);
        pm.ctr[0] = pe.ctr[0]; pm.ctr[1] = pe.ctr[1]; pm.ctr[2] = pe.ctr[2];
        pm.dx = pe.dx;
        pm.half_dx = 0.5 * pe.dx;
        pm.inv_half = 1.0 / pm.half_dx;
        pm.skip_off = t_off;
        pm.skip_cnt = (int)pe.skipped.size();
        pm.ptype = pe.ptype;
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
        {
            /* Bound ATFU exposure over ALL synthesized targets + holdout anchors in the patch:
             * use the minimum dt0 and maximum stored tdyn_prev across every particle in the patch
             * so a long-step holdout anchor can never certify a shorter-step target particle. */
            double dt0_min = 1.0e300;
            double tlim_prev_max = 0.0;
            auto accum_target_atfu = [&](int idx) {
                const double d0 = std::max(0.0, get_particle_timestep_in_physical(idx, P));
                if(std::isfinite(d0) && d0 < dt0_min) {dt0_min = d0;}
                if(P[idx].tdyn_step_for_treeforce > 0.0) {
                    const double tl = P[idx].tdyn_step_for_treeforce * (double)ADAPTIVE_TREEFORCE_UPDATE;
                    if(std::isfinite(tl) && tl > tlim_prev_max) {tlim_prev_max = tl;}
                }
            };
            for(int k = 0; k < SPP_N_HOLD; k++) {accum_target_atfu(pe.hold_anch[k]);}
            for(int idx : pe.skipped) {accum_target_atfu(idx);}
            pm.atfu_dt0_min_fac = (dt0_min < 1.0e299 && dt0_min > 0.0) ? (dt0_min * All.cf_a2inv) : 0.0;
            pm.atfu_tlim_prev_max_fac = (tlim_prev_max > 0.0) ? (tlim_prev_max * All.cf_a2inv) : 0.0;
        }
#else
        pm.atfu_dt0_min_fac = 0.0;
        pm.atfu_tlim_prev_max_fac = 0.0;
#endif

        auto pack_anchor = [&](int slot, int idx) {
            SppAnchorRec &ar = g_pools.h_anch(p * SPP_N_ANCH + slot);
            ar.pos[0] = P[idx].Pos[0]; ar.pos[1] = P[idx].Pos[1]; ar.pos[2] = P[idx].Pos[2];
            ar.vel[0] = P[idx].Vel[0]; ar.vel[1] = P[idx].Vel[1]; ar.vel[2] = P[idx].Vel[2];
            ar.acc[0] = P[idx].GravAccel[0]; ar.acc[1] = P[idx].GravAccel[1]; ar.acc[2] = P[idx].GravAccel[2];
            int ok = (processed_flag[idx] && std::isfinite(ar.acc[0]) && std::isfinite(ar.acc[1]) && std::isfinite(ar.acc[2])) ? 1 : 0;
#ifdef EVALPOTENTIAL
            ar.phi = P[idx].Potential;
            if(!std::isfinite(ar.phi)) {ok = 0;}
#else
            ar.phi = 0.0;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            ar.tid[0] = P[idx].tidal_tensorps[0][0]; ar.tid[1] = P[idx].tidal_tensorps[1][1]; ar.tid[2] = P[idx].tidal_tensorps[2][2];
            ar.tid[3] = P[idx].tidal_tensorps[0][1]; ar.tid[4] = P[idx].tidal_tensorps[0][2]; ar.tid[5] = P[idx].tidal_tensorps[1][2];
#else
            for(int r = 0; r < 6; r++) {ar.tid[r] = 0.0;}
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
            ar.jerk[0] = P[idx].GravJerk[0]; ar.jerk[1] = P[idx].GravJerk[1]; ar.jerk[2] = P[idx].GravJerk[2];
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
            {
                /* Exact upper bound on the upcoming ATFU reuse limit T_lim = tdyn * ATFU (taking
                 * max of previous stored tdyn and current-step total tidal tdyn with cosmological
                 * Hubble floor; for gas, dt_selfgravity <= dt_tidal only shrinks T_lim further).
                 * By gravtree.cc:897-911 & 1406, this fresh-force step sets time_since_last_treeforce
                 * = dt_0: if dt_0 >= T_lim_max then the very next active step takes a fresh tree force
                 * (zero GravJerk extrapolation); if dt_0 < T_lim_max, even with arbitrary power-of-2
                 * step doubling up to the crossing step, total extrapolated time <= 3 * T_lim_max - dt_0. */
                double tlim = (P[idx].tdyn_step_for_treeforce > 0.0)
                    ? (P[idx].tdyn_step_for_treeforce * (double)ADAPTIVE_TREEFORCE_UPDATE) : 0.0;
                bool bound_ok = false;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                double t00 = All.G * ar.tid[0], t11 = All.G * ar.tid[1], t22 = All.G * ar.tid[2];
                double t01 = All.G * ar.tid[3], t02 = All.G * ar.tid[4], t12 = All.G * ar.tid[5];
#if defined(PMGRID) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
                ar.tid_pm[0] = P[idx].tidal_tensorpsPM[0][0]; ar.tid_pm[1] = P[idx].tidal_tensorpsPM[1][1]; ar.tid_pm[2] = P[idx].tidal_tensorpsPM[2][2];
                ar.tid_pm[3] = P[idx].tidal_tensorpsPM[0][1]; ar.tid_pm[4] = P[idx].tidal_tensorpsPM[0][2]; ar.tid_pm[5] = P[idx].tidal_tensorpsPM[1][2];
                t00 += ar.tid_pm[0]; t11 += ar.tid_pm[1]; t22 += ar.tid_pm[2];
                t01 += ar.tid_pm[3]; t02 += ar.tid_pm[4]; t12 += ar.tid_pm[5];
#endif
                const double tf2 = t00*t00 + t11*t11 + t22*t22 + 2.0*(t01*t01 + t02*t02 + t12*t12);
                if(tf2 > 1.0e-60) {
                    double dt_dyn = sqrt(All.ErrTolIntAccuracy / (All.cf_a3inv * sqrt(tf2 / 6.0)));
                    if(All.ComovingIntegrationOn) {
                        const double rho0 = (H0_CGS*H0_CGS*(3.0/(8.0*M_PI*GRAVITY_G_CGS))*All.cf_a3inv / UNIT_DENSITY_IN_CGS);
                        const double dt_h = sqrt(All.ErrTolIntAccuracy / (All.G * rho0));
                        if(dt_h < dt_dyn) {dt_dyn = dt_h;}
                    }
                    const double tlim_cur = dt_dyn * (double)ADAPTIVE_TREEFORCE_UPDATE;
                    if(std::isfinite(tlim_cur) && tlim_cur > 0.0) {
                        if(tlim_cur > tlim) {tlim = tlim_cur;}
                        bound_ok = true;
                    }
                }
#endif
                const double dt0 = std::max(0.0, get_particle_timestep_in_physical(idx, P));
                /* Fail-closed (atfu_tlim_fac = 0 -> stay on strict 15% raw jerk) if anchor tide is near-zero or nonfinite. */
                ar.atfu_tlim_fac = (bound_ok && std::isfinite(tlim) && tlim > 0.0) ? (tlim * All.cf_a2inv) : 0.0;
                ar.atfu_dt0_fac  = (std::isfinite(dt0) && dt0 > 0.0) ? (dt0 * All.cf_a2inv) : 0.0;
            }
#else
            ar.atfu_tlim_fac = 0.0;
            ar.atfu_dt0_fac  = 0.0;
#endif
#else
            ar.jerk[0] = ar.jerk[1] = ar.jerk[2] = 0.0;
            ar.atfu_tlim_fac = 0.0;
            ar.atfu_dt0_fac  = 0.0;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
            if(grav_patch_gas_uses_ags_near_split && pe.ptype == 0) {
                const int m = patch_ags_anch_off[p] + slot;
                if(ok) {
                    if(!spp_ags_anch_ok[m]) {
                        ok = 0;
                    } else {
                        ar.acc[0] -= spp_ags_anch_da[3 * m + 0];
                        ar.acc[1] -= spp_ags_anch_da[3 * m + 1];
                        ar.acc[2] -= spp_ags_anch_da[3 * m + 2];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                        ar.jerk[0] -= spp_ags_anch_dj[3 * m + 0];
                        ar.jerk[1] -= spp_ags_anch_dj[3 * m + 1];
                        ar.jerk[2] -= spp_ags_anch_dj[3 * m + 2];
#endif
                    }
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
            ar.ok = ok;
        };
        for(int k = 0; k < SPP_N_FIT; k++)  {pack_anchor(k, pe.fit_anch[k]);}
        for(int k = 0; k < SPP_N_HOLD; k++) {pack_anchor(SPP_N_FIT + k, pe.hold_anch[k]);}

        for(int k = 0; k < pm.skip_cnt; k++) {
            const int idx = pe.skipped[k];
            SppTargetIn &ti = g_pools.h_tin(t_off + k);
            ti.pos[0] = P[idx].Pos[0]; ti.pos[1] = P[idx].Pos[1]; ti.pos[2] = P[idx].Pos[2];
            ti.vel[0] = P[idx].Vel[0]; ti.vel[1] = P[idx].Vel[1]; ti.vel[2] = P[idx].Vel[2];
            ti.acc_true[0] = P[idx].GravAccel[0]; ti.acc_true[1] = P[idx].GravAccel[1]; ti.acc_true[2] = P[idx].GravAccel[2];
            ti.processed = processed_flag[idx] ? 1 : 0;
        }
    }

    auto sub_d_meta = Kokkos::subview(g_pools.d_meta, std::make_pair(0, n_patches));
    auto sub_h_meta = Kokkos::subview(g_pools.h_meta, std::make_pair(0, n_patches));
    auto sub_d_anch = Kokkos::subview(g_pools.d_anch, std::make_pair(0, n_patches * SPP_N_ANCH));
    auto sub_h_anch = Kokkos::subview(g_pools.h_anch, std::make_pair(0, n_patches * SPP_N_ANCH));
    auto sub_d_res  = Kokkos::subview(g_pools.d_res,  std::make_pair(0, n_patches));
    auto sub_h_res  = Kokkos::subview(g_pools.h_res,  std::make_pair(0, n_patches));
    auto sub_d_tin  = Kokkos::subview(g_pools.d_tin,  std::make_pair(0, std::max(total_targets, 1)));
    auto sub_h_tin  = Kokkos::subview(g_pools.h_tin,  std::make_pair(0, std::max(total_targets, 1)));
    auto sub_d_tout = Kokkos::subview(g_pools.d_tout, std::make_pair(0, std::max(total_targets, 1)));
    auto sub_h_tout = Kokkos::subview(g_pools.h_tout, std::make_pair(0, std::max(total_targets, 1)));

    SppExecSpace exec;
    Kokkos::deep_copy(exec, sub_d_meta, sub_h_meta);
    Kokkos::deep_copy(exec, sub_d_anch, sub_h_anch);
    if(total_targets > 0) {Kokkos::deep_copy(exec, sub_d_tin, sub_h_tin);}

    const SppMonosPOD monos = g_monos;
    const MlBoxGeomPOD bgeom = ml_current_box_geom(boxSize_X, boxSize_Y, boxSize_Z);
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
    const double atfu_G_val = All.G;
    const double atfu_k_fac = (double)ADAPTIVE_TREEFORCE_UPDATE * All.cf_a2inv
        * sqrt(All.ErrTolIntAccuracy / std::max(All.cf_a3inv, 1.0e-60));
    double atfu_hubble_fac = 1.0e300;
    if(All.ComovingIntegrationOn) {
        const double rho0 = (H0_CGS*H0_CGS*(3.0/(8.0*M_PI*GRAVITY_G_CGS))*All.cf_a3inv / UNIT_DENSITY_IN_CGS);
        atfu_hubble_fac = (double)ADAPTIVE_TREEFORCE_UPDATE * All.cf_a2inv
            * sqrt(All.ErrTolIntAccuracy / std::max(All.G * rho0, 1.0e-60));
    }
#else
    const double atfu_G_val = 1.0;
    const double atfu_k_fac = 0.0;
    const double atfu_hubble_fac = 1.0e300;
#endif

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    using TeamPolicy = Kokkos::TeamPolicy<SppExecSpace, Kokkos::LaunchBounds<64, 1>>;
#else
    using TeamPolicy = Kokkos::TeamPolicy<SppExecSpace>;
#endif
    using TeamMember = TeamPolicy::member_type;
    using ScratchBuf = Kokkos::View<double*, SppExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    /* Team scratch layout (2099 doubles = 16.8 KB, zero large thread-local stack arrays!):
     *   G_all    [SPP_N_FIT * 3 * SPP_N_PARAMS = 1368]
     *   ATA      [SPP_N_PARAMS * SPP_N_PARAMS  = 361]
     *   sh       [64]  (0..18 coef, 19 phi0, 20..31 j_coef, 32..34 v_bar, 35..37 x0_s, 38 d_s0, 39..41 xyz_s0, 42 acc, 43 jok, 50 anch_ok, 51 a_scale, 52 fit_ok)
     *   u_fit_s  [SPP_N_FIT * 3 = 72], a_fit_s  [SPP_N_FIT * 3 = 72]
     *   u_hold_s [SPP_N_HOLD * 3 = 24], a_hold_s [SPP_N_HOLD * 3 = 24]
     *   w_scr    [SPP_N_FIT = 24], ATy_scr [SPP_N_PARAMS = 19], y_scr [SPP_N_PARAMS = 19], rot_scr [4]
     *   rn_scr   [SPP_N_FIT = 24], rn_s_scr [SPP_N_FIT = 24] */
    constexpr int SCRATCH_N = SPP_N_FIT * 3 * SPP_N_PARAMS + SPP_N_PARAMS * SPP_N_PARAMS + 64
                            + 2 * SPP_N_FIT * 3 + 2 * SPP_N_HOLD * 3
                            + SPP_N_FIT + 2 * SPP_N_PARAMS + 4 + 2 * SPP_N_FIT;
    const size_t shmem_bytes = ScratchBuf::shmem_size(SCRATCH_N);
    TeamPolicy policy(exec, n_patches, Kokkos::AUTO);
    policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));

    Kokkos::parallel_for("ml_spp_team_fit_and_synth", policy, KOKKOS_LAMBDA(const TeamMember &team) {
        const int p = team.league_rank();
        ScratchBuf scr(team.team_scratch(0), SCRATCH_N);
        double *G_all    = scr.data();
        double *ATA      = G_all    + SPP_N_FIT * 3 * SPP_N_PARAMS;
        double *sh       = ATA      + SPP_N_PARAMS * SPP_N_PARAMS;
        double *u_fit_s  = sh       + 64;
        double *a_fit_s  = u_fit_s  + SPP_N_FIT * 3;
        double *u_hold_s = a_fit_s  + SPP_N_FIT * 3;
        double *a_hold_s = u_hold_s + SPP_N_HOLD * 3;
        double *w_scr    = a_hold_s + SPP_N_HOLD * 3;
        double *ATy_scr  = w_scr    + SPP_N_FIT;
        double *y_scr    = ATy_scr  + SPP_N_PARAMS;
        double *rot_scr  = y_scr    + SPP_N_PARAMS;
        double *rn_scr   = rot_scr  + 4;
        double *rn_s_scr = rn_scr   + SPP_N_FIT;

        const SppPatchMeta pm = sub_d_meta(p);
        const int a_off = p * SPP_N_ANCH;

        /* Stage 1: Load anchors into team scratch & compute initial median acceleration scale */
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            bool anchors_ok = true;
            for(int k = 0; k < SPP_N_FIT; k++) {
                const SppAnchorRec &ar = sub_d_anch(a_off + k);
                if(!ar.ok) {anchors_ok = false; break;}
                double d[3];
                ml_min_image_dev(ar.pos, pm.ctr, bgeom, d);
                u_fit_s[3*k + 0] = d[0]*pm.inv_half; u_fit_s[3*k + 1] = d[1]*pm.inv_half; u_fit_s[3*k + 2] = d[2]*pm.inv_half;
                a_fit_s[3*k + 0] = ar.acc[0]; a_fit_s[3*k + 1] = ar.acc[1]; a_fit_s[3*k + 2] = ar.acc[2];
                rn_s_scr[k] = sqrt(ar.acc[0]*ar.acc[0] + ar.acc[1]*ar.acc[1] + ar.acc[2]*ar.acc[2]);
                w_scr[k] = 1.0;
            }
            if(anchors_ok) {
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    const SppAnchorRec &ar = sub_d_anch(a_off + SPP_N_FIT + k);
                    if(!ar.ok) {anchors_ok = false; break;}
                    double d[3];
                    ml_min_image_dev(ar.pos, pm.ctr, bgeom, d);
                    u_hold_s[3*k + 0] = d[0]*pm.inv_half; u_hold_s[3*k + 1] = d[1]*pm.inv_half; u_hold_s[3*k + 2] = d[2]*pm.inv_half;
                    a_hold_s[3*k + 0] = ar.acc[0]; a_hold_s[3*k + 1] = ar.acc[1]; a_hold_s[3*k + 2] = ar.acc[2];
                }
            }
            if(anchors_ok) {
                spp_sort_small(rn_s_scr, SPP_N_FIT);
                sh[51] = rn_s_scr[SPP_N_FIT / 2] + 1.0e-30;
            } else {
                sh[51] = 1.0;
            }
            for(int m = 0; m < SPP_N_PARAMS; m++) {sh[m] = 0.0;}
            sh[50] = anchors_ok ? 1.0 : 0.0;
            sh[52] = anchors_ok ? 1.0 : 0.0;
        });
        team.team_barrier();

        /* Stage 2: Team-parallel Huber-IRLS Ridge-Phi_3 solve using shared SSOT Cholesky */
        if(sh[50] > 0.5) {
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SPP_N_FIT), [&](const int k) {
                const double ux = u_fit_s[3*k + 0], uy = u_fit_s[3*k + 1], uz = u_fit_s[3*k + 2];
                const double px[4] = {1.0, ux, ux*ux, ux*ux*ux};
                const double py[4] = {1.0, uy, uy*uy, uy*uy*uy};
                const double pz[4] = {1.0, uz, uz*uz, uz*uz*uz};
                for(int m = 0; m < SPP_N_PARAMS; m++) {
                    const int i = monos.i[m], j = monos.j[m], l = monos.k[m];
                    G_all[(k * 3 + 0) * SPP_N_PARAMS + m] = (i >= 1) ? ((double)i * px[i - 1] * py[j] * pz[l]) : 0.0;
                    G_all[(k * 3 + 1) * SPP_N_PARAMS + m] = (j >= 1) ? ((double)j * px[i] * py[j - 1] * pz[l]) : 0.0;
                    G_all[(k * 3 + 2) * SPP_N_PARAMS + m] = (l >= 1) ? ((double)l * px[i] * py[j] * pz[l - 1]) : 0.0;
                }
            });
            team.team_barrier();

            for(int iter = 0; iter <= SPP_N_IRLS; iter++) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SPP_N_PARAMS), [&](const int m) {
                    double rhs = 0.0;
                    for(int n = 0; n < SPP_N_PARAMS; n++) {ATA[m * SPP_N_PARAMS + n] = 0.0;}
                    for(int k = 0; k < SPP_N_FIT; k++) {
                        const double wk = w_scr[k];
                        for(int d = 0; d < 3; d++) {
                            const double *grow = G_all + (k * 3 + d) * SPP_N_PARAMS;
                            const double gm = grow[m];
                            if(gm == 0.0) {continue;}
                            const double wgm = wk * gm;
                            rhs += wgm * a_fit_s[3*k + d];
                            for(int n = 0; n <= m; n++) {ATA[m * SPP_N_PARAMS + n] += wgm * grow[n];}
                        }
                    }
                    ATA[m * SPP_N_PARAMS + m] += (monos.deg[m] >= 3) ? SPP_RIDGE_HI : SPP_RIDGE_LO;
                    ATy_scr[m] = rhs;
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SPP_N_PARAMS), [&](const int m) {
                    for(int n = m + 1; n < SPP_N_PARAMS; n++) {ATA[m * SPP_N_PARAMS + n] = ATA[n * SPP_N_PARAMS + m];}
                });
                team.team_barrier();

                const bool chol_ok = ml_solve_spd_cholesky_team<SPP_N_PARAMS>(
                    team, ATA, ATy_scr, rot_scr, y_scr, sh, /*cond_max=*/0.0);
                if(!chol_ok) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {sh[52] = 0.0;});
                    team.team_barrier();
                    break;
                }
                if(iter == SPP_N_IRLS) {break;}

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SPP_N_FIT), [&](const int k) {
                    double p0 = 0.0, p1 = 0.0, p2 = 0.0;
                    const double *g0 = G_all + (k * 3 + 0) * SPP_N_PARAMS;
                    const double *g1 = G_all + (k * 3 + 1) * SPP_N_PARAMS;
                    const double *g2 = G_all + (k * 3 + 2) * SPP_N_PARAMS;
                    for(int m = 0; m < SPP_N_PARAMS; m++) {
                        const double cm = sh[m];
                        p0 += g0[m] * cm; p1 += g1[m] * cm; p2 += g2[m] * cm;
                    }
                    const double rx = p0 - a_fit_s[3*k + 0], ry = p1 - a_fit_s[3*k + 1], rz = p2 - a_fit_s[3*k + 2];
                    const double rn = sqrt(rx*rx + ry*ry + rz*rz);
                    rn_scr[k] = rn;
                    rn_s_scr[k] = rn;
                });
                team.team_barrier();
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    spp_sort_small(rn_s_scr, SPP_N_FIT);
                    const double delta = fmax(1.345 * rn_s_scr[SPP_N_FIT / 2], 1.0e-12 * sh[51]);
                    for(int k = 0; k < SPP_N_FIT; k++) {
                        w_scr[k] = (rn_scr[k] <= delta) ? 1.0 : (delta / fmax(rn_scr[k], 1.0e-30));
                    }
                });
                team.team_barrier();
            }
        }

        /* Stage 3: Holdout gates & jerk fit (reading directly from scratch memory) */
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            SppPatchRes pr{};
            const bool anchors_ok = (sh[50] > 0.5);
            const bool fit_ok     = (sh[52] > 0.5);
            const double *coef = sh;
            double phi0 = 0.0;
            double a_scale_patch = 1.0e-30;
            bool accepted = false;

            if(!anchors_ok) {
                pr.r_nan = 1;
            } else if(!fit_ok) {
                pr.r_fit = 1;
            } else {
                /* Reuse dead Stage-2 G_all team shared memory (1,368 doubles >> ~280 used here)
                 * so Stage-3 holdout & jerk staging keep zero per-thread register spills. */
                double *s3 = G_all;
                double *rn_h    = s3; s3 += SPP_N_HOLD;
                double *pn_h    = s3; s3 += SPP_N_HOLD;
                double *pred_h  = s3; s3 += SPP_N_HOLD * 3;
                double *res_h   = s3; s3 += SPP_N_HOLD * 3;
                double *rn_h_s  = s3; s3 += SPP_N_HOLD;
                double *XTX     = s3; s3 += 16;
                double *XTr     = s3; s3 += 12;
                double *coh_c   = s3; s3 += 12;
                double *L4      = s3; s3 += 16;
                double a_bar[3] = {0.0, 0.0, 0.0};

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
                for(int k = 0; k < SPP_N_FIT; k++) {
                    double psi_t = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_sp_dev(&u_fit_s[3*k], monos, coef, psi_t, ap_t, hp_t);
                    const double rx = ap_t[0] - a_fit_s[3*k + 0], ry = ap_t[1] - a_fit_s[3*k + 1], rz = ap_t[2] - a_fit_s[3*k + 2];
                    rn_s_scr[k] = sqrt(rx*rx + ry*ry + rz*rz);
                }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    double psi_t = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_sp_dev(&u_hold_s[3*k], monos, coef, psi_t, ap_t, hp_t);
                    for(int d = 0; d < 3; d++) {
                        pred_h[3*k + d] = ap_t[d];
                        a_bar[d] += ap_t[d] / SPP_N_HOLD;
                        res_h[3*k + d] = ap_t[d] - a_hold_s[3*k + d];
                    }
                    pn_h[k] = sqrt(pred_h[3*k + 0]*pred_h[3*k + 0] + pred_h[3*k + 1]*pred_h[3*k + 1] + pred_h[3*k + 2]*pred_h[3*k + 2]);
                    rn_h[k] = sqrt(res_h[3*k + 0]*res_h[3*k + 0] + res_h[3*k + 1]*res_h[3*k + 1] + res_h[3*k + 2]*res_h[3*k + 2]);
                }
                spp_sort_small(rn_s_scr, SPP_N_FIT);
                for(int k = 0; k < SPP_N_HOLD; k++) {rn_h_s[k] = rn_h[k];}
                spp_sort_small(rn_h_s, SPP_N_HOLD);
                spp_sort_small(pn_h, SPP_N_HOLD);

                const double a_scale = fmax(pn_h[SPP_N_HOLD / 2], 1.0e-30);
                a_scale_patch = a_scale;
                const double rel_fit = rn_s_scr[SPP_N_FIT / 2] / a_scale;
                const double rel_med = rn_h_s[SPP_N_HOLD / 2] / a_scale;
                const double rel_max = rn_h_s[SPP_N_HOLD - 1] / a_scale;
                const double gen_ratio = rel_med / fmax(rel_fit, 1.0e-4);

                int worst = 0;
                for(int k = 1; k < SPP_N_HOLD; k++) {if(rn_h[k] > rn_h[worst]) worst = k;}
                const int Kt = SPP_N_HOLD - 1;
                double bias[3] = {0.0, 0.0, 0.0};
                for(int q = 0; q < 16; q++) {XTX[q] = 0.0;}
                for(int q = 0; q < 12; q++) {XTr[q] = 0.0; coh_c[q] = 0.0;}
                double ss_tot = 1.0e-30;
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    if(k == worst) {continue;}
                    const double xrow[4] = {1.0, u_hold_s[3*k + 0], u_hold_s[3*k + 1], u_hold_s[3*k + 2]};
                    for(int d = 0; d < 3; d++) {
                        bias[d] += res_h[3*k + d] / Kt;
                        ss_tot += res_h[3*k + d] * res_h[3*k + d];
                    }
                    for(int a = 0; a < 4; a++) {
                        for(int b = 0; b < 4; b++) {XTX[a * 4 + b] += xrow[a] * xrow[b];}
                        for(int d = 0; d < 3; d++) {XTr[a * 3 + d] += xrow[a] * res_h[3*k + d];}
                    }
                }
                for(int a = 0; a < 4; a++) {XTX[a * 4 + a] += 1.0e-2;}
                const double rel_bias = sqrt(bias[0]*bias[0] + bias[1]*bias[1] + bias[2]*bias[2]) / a_scale;

                double *rhs4    = s3; s3 += 4;
                double *sol4    = s3; s3 += 4;
                bool ok_coh = true;
                for(int d = 0; d < 3; d++) {
                    rhs4[0] = XTr[0*3 + d]; rhs4[1] = XTr[1*3 + d]; rhs4[2] = XTr[2*3 + d]; rhs4[3] = XTr[3*3 + d];
                    sol4[0] = sol4[1] = sol4[2] = sol4[3] = 0.0;
                    if(!ml_solve_spd_cholesky_serial<4>(XTX, rhs4, sol4, L4)) {ok_coh = false; break;}
                    for(int a = 0; a < 4; a++) {coh_c[a * 3 + d] = sol4[a];}
                }
                double ss_lin = 0.0;
                if(ok_coh) {
                    for(int k = 0; k < SPP_N_HOLD; k++) {
                        if(k == worst) {continue;}
                        const double xrow[4] = {1.0, u_hold_s[3*k + 0], u_hold_s[3*k + 1], u_hold_s[3*k + 2]};
                        for(int d = 0; d < 3; d++) {
                            double v = 0.0;
                            for(int a = 0; a < 4; a++) {v += xrow[a] * coh_c[a * 3 + d];}
                            ss_lin += v * v;
                        }
                    }
                }
                const double rel_coh = ok_coh ? (sqrt(fmax(ss_lin - (4.0 / Kt) * ss_tot, 0.0) / Kt) / a_scale) : 1.0;

                double a_var = 0.0;
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    const double dx0 = pred_h[3*k + 0] - a_bar[0], dx1 = pred_h[3*k + 1] - a_bar[1], dx2 = pred_h[3*k + 2] - a_bar[2];
                    const double v = sqrt(dx0*dx0 + dx1*dx1 + dx2*dx2) / a_scale;
                    if(v > a_var) {a_var = v;}
                }

                bool p_phi = true;
#ifdef EVALPOTENTIAL
                double *phi0_arr = s3; s3 += SPP_N_FIT;
                double *phi_abs  = s3; s3 += SPP_N_HOLD;
                double *phi_err  = s3; s3 += SPP_N_HOLD;
                for(int k = 0; k < SPP_N_FIT; k++) {
                    double psi = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_sp_dev(&u_fit_s[3*k], monos, coef, psi, ap_t, hp_t);
                    phi0_arr[k] = sub_d_anch(a_off + k).phi + pm.half_dx * psi;
                }
                spp_sort_small(phi0_arr, SPP_N_FIT);
                phi0 = 0.5 * (phi0_arr[SPP_N_FIT / 2 - 1] + phi0_arr[SPP_N_FIT / 2]);
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    double psi = 0.0, ap_t[3], hp_t[6];
                    eval_poly_and_derivs_sp_dev(&u_hold_s[3*k], monos, coef, psi, ap_t, hp_t);
                    const double pred_phi = phi0 - pm.half_dx * psi;
                    const double true_phi = sub_d_anch(a_off + SPP_N_FIT + k).phi;
                    phi_err[k] = fabs(pred_phi - true_phi);
                    phi_abs[k] = fabs(true_phi);
                }
                spp_sort_small(phi_err, SPP_N_HOLD);
                spp_sort_small(phi_abs, SPP_N_HOLD);
                const double phi_scale = fmax(phi_abs[SPP_N_HOLD / 2], pm.half_dx * a_scale + 1.0e-30);
                p_phi = (phi_err[SPP_N_HOLD / 2] / phi_scale <= SPP_MAX_PHI_REL);
#endif

                bool p_tid = true;
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                double *t_anch_n = s3; s3 += SPP_N_HOLD;
                double *t_pred_n = s3; s3 += SPP_N_HOLD;
                double *t_err_n  = s3; s3 += SPP_N_HOLD;
                for(int k = 0; k < SPP_N_HOLD; k++) {
                    const SppAnchorRec &ar = sub_d_anch(a_off + SPP_N_FIT + k);
                    double psi_t = 0.0, ap_t[3], hp[6];
                    eval_poly_and_derivs_sp_dev(&u_hold_s[3*k], monos, coef, psi_t, ap_t, hp);
                    double tp[6];
                    for(int q = 0; q < 6; q++) {tp[q] = hp[q] * pm.inv_half;}
                    t_pred_n[k] = sqrt(tp[0]*tp[0] + tp[1]*tp[1] + tp[2]*tp[2] +
                                       2.0*(tp[3]*tp[3] + tp[4]*tp[4] + tp[5]*tp[5]));
                    t_anch_n[k] = sqrt(ar.tid[0]*ar.tid[0] + ar.tid[1]*ar.tid[1] + ar.tid[2]*ar.tid[2] +
                                       2.0*(ar.tid[3]*ar.tid[3] + ar.tid[4]*ar.tid[4] + ar.tid[5]*ar.tid[5]));
                    const double d0 = tp[0] - ar.tid[0], d1 = tp[1] - ar.tid[1], d2 = tp[2] - ar.tid[2];
                    const double d3 = tp[3] - ar.tid[3], d4 = tp[4] - ar.tid[4], d5 = tp[5] - ar.tid[5];
                    t_err_n[k] = sqrt(d0*d0 + d1*d1 + d2*d2 + 2.0*(d3*d3 + d4*d4 + d5*d5));
                    if(!isfinite(t_pred_n[k]) || !isfinite(t_anch_n[k]) || !isfinite(t_err_n[k])) {p_tid = false;}
                }
                if(p_tid) {
                    spp_sort_small(t_pred_n, SPP_N_HOLD);
                    spp_sort_small(t_anch_n, SPP_N_HOLD);
                    spp_sort_small(t_err_n,  SPP_N_HOLD);
                    const double t_med = t_anch_n[SPP_N_HOLD / 2];
                    /* Two-sided Frobenius norm bound always (bounds TIDAL_TIMESTEP_CRITERION dt_tidal
                     * directly to 0.79x..1.30x since dt_tidal ~ ||T||_F^(-1/4)); strict componentwise
                     * Frobenius holdout gate scoped to component/sign-sensitive consumers (V12.3:
                     * sparse macroscopic Phi_3 never contains T_self, so do NOT subtract T_self here;
                     * under ADAPTIVE_TREEFORCE_UPDATE, jguard gates GravJerk directly via 15% holdout). */
                    if(t_med > 1.0e-30) {
                        bool strict_tid_gate = false;
#if defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) || (defined(COMPUTE_JERK_IN_GRAVTREE) && !defined(ADAPTIVE_TREEFORCE_UPDATE))
                        strict_tid_gate = true;
#endif
#if defined(GALSF_SFR_TIDAL_HILL_CRITERION)
                        if(pm.ptype == 0) {strict_tid_gate = true;}
#endif
#if defined(GALSF_MERGER_STARCLUSTER_PARTICLES)
                        if(pm.ptype == 4) {strict_tid_gate = true;}
#endif
                        if(t_pred_n[SPP_N_HOLD / 2] < 0.35 * t_med ||
                           t_pred_n[SPP_N_HOLD / 2] > 2.50 * t_med ||
                           (strict_tid_gate && t_err_n[SPP_N_HOLD / 2] > 0.75 * t_med)) {
                            p_tid = false;
                        }
                    } else if(t_pred_n[SPP_N_HOLD / 2] > 1.0e-12) {
                        p_tid = false;
                    }
                }
                (void)t_err_n;
#endif

                bool p_sink = true;
#ifdef SINK_CALC_DISTANCES
                const SppAnchorRec &a0 = sub_d_anch(a_off);
                const bool has_any_sink = (a0.d_sink < 1.0e29);
                if(has_any_sink && a0.d_sink <= 4.0 * pm.dx) {
                    p_sink = false;
                } else {
                    for(int k = 0; k < SPP_N_ANCH && p_sink; k++) {
                        const SppAnchorRec &ar = sub_d_anch(a_off + k);
                        const bool h_s = (ar.d_sink < 1.0e29);
                        if(h_s != has_any_sink) {p_sink = false; break;}
                        if(has_any_sink) {
                            double drel[3];
                            ml_min_image_dev(ar.pos, a0.pos, bgeom, drel);
                            double px = a0.xyz_sink[0] - drel[0], py = a0.xyz_sink[1] - drel[1], pz = a0.xyz_sink[2] - drel[2];
                            ml_wrap_3d_dev(px, py, pz, bgeom);
                            double ex = px - ar.xyz_sink[0], ey = py - ar.xyz_sink[1], ez = pz - ar.xyz_sink[2];
                            ml_wrap_3d_dev(ex, ey, ez, bgeom);
                            if(sqrt(ex*ex + ey*ey + ez*ez) > 0.01 * a0.d_sink) {p_sink = false; break;}
                        }
                    }
                }
#endif

                const bool is_gas_patch = (pm.ptype == 0);
                const double max_rel_med  = is_gas_patch ? 0.085 : SPP_MAX_REL_MED;
                const double max_rel_bias = is_gas_patch ? 0.035 : SPP_MAX_REL_BIAS;
                const double max_rel_coh  = is_gas_patch ? 0.045 : SPP_MAX_REL_COH;
                const double max_untrim   = is_gas_patch ? 0.250 : SPP_MAX_UNTRIM;
                const bool p_med    = (rel_med <= max_rel_med);
                const bool p_gen    = (gen_ratio <= SPP_MAX_GEN_R) || (rel_med <= SPP_GEN_BYPASS);
                const bool p_bias   = (rel_bias <= fmax(0.020, 2.2 * rel_med / sqrt((double)Kt))) && (rel_bias <= max_rel_bias);
                const bool p_coh    = (rel_coh <= max_rel_coh);
                const bool p_var    = (a_var <= SPP_MAX_A_VAR);
                const bool p_untrim = (rel_max <= max_untrim);
                accepted = (p_med && p_gen && p_bias && p_coh && p_var && p_untrim && p_phi && p_tid && p_sink);
                if(!accepted) {
                    if(!p_med)    pr.r_med = 1;
                    if(!p_gen)    pr.r_gen = 1;
                    if(!p_bias)   pr.r_bias = 1;
                    if(!p_coh)    pr.r_coh = 1;
                    if(!p_var)    pr.r_var = 1;
                    if(!p_untrim) pr.r_untrim = 1;
                    if(!p_phi)    pr.r_phi = 1;
                    if(!p_tid)    pr.r_tid = 1;
                    if(!p_sink)   pr.r_sink = 1;
                }
            }

            double *j_coef_s = G_all + 64; /* 12 doubles in dead G_all scratch, zero private stack array */
            for(int q = 0; q < 12; q++) {j_coef_s[q] = 0.0;}
            double v_bar[3] = {0.0, 0.0, 0.0};
            int jerk_ok = 0;
#if !SPP_SHADOW_ONLY && defined(COMPUTE_JERK_IN_GRAVTREE)
            const bool jerk_active_species =
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                true;
#else
                (pm.ptype > 0);
#endif
            if(accepted && jerk_active_species) {
                for(int a = 0; a < SPP_N_FIT; a++) {
                    const SppAnchorRec &ar = sub_d_anch(a_off + a);
                    v_bar[0] += ar.vel[0]; v_bar[1] += ar.vel[1]; v_bar[2] += ar.vel[2];
                }
                v_bar[0] *= (1.0 / (double)SPP_N_FIT);
                v_bar[1] *= (1.0 / (double)SPP_N_FIT);
                v_bar[2] *= (1.0 / (double)SPP_N_FIT);

                double *j_s3 = G_all;
                double *AJ   = j_s3; j_s3 += 16;
                double *rhsJ = j_s3; j_s3 += 12;
                double *M4   = j_s3; j_s3 += 28;
                for(int q = 0; q < 16; q++) {AJ[q] = 0.0;}
                for(int q = 0; q < 12; q++) {rhsJ[q] = 0.0;}
                double j_rms2 = 0.0;
                for(int a = 0; a < SPP_N_FIT; a++) {
                    const SppAnchorRec &ar = sub_d_anch(a_off + a);
                    j_rms2 += ar.jerk[0]*ar.jerk[0] + ar.jerk[1]*ar.jerk[1] + ar.jerk[2]*ar.jerk[2];
                }
                const double j_rms = sqrt(fmax(j_rms2 / (double)SPP_N_FIT, 1.0e-30));
                for(int a = 0; a < SPP_N_FIT; a++) {
                    const SppAnchorRec &ar = sub_d_anch(a_off + a);
                    const double b4[4] = {1.0, u_fit_s[3*a + 0], u_fit_s[3*a + 1], u_fit_s[3*a + 2]};
                    const double dv[3] = {ar.vel[0] - v_bar[0], ar.vel[1] - v_bar[1], ar.vel[2] - v_bar[2]};
                    /* Fit Eulerian jerk using the EXACT SAME smooth polynomial Hessian H_pred
                     * that holdout & target synthesis evaluate (eliminates noisy discrete ar.tid*dv
                     * mismatch on virialized sparse stars). */
                    double psi_f = 0.0, ap_f[3], hp_f[6];
                    eval_poly_and_derivs_sp_dev(&u_fit_s[3*a], monos, coef, psi_f, ap_f, hp_f);
                    const double tf[6] = {
                        hp_f[0]*pm.inv_half, hp_f[1]*pm.inv_half, hp_f[2]*pm.inv_half,
                        hp_f[3]*pm.inv_half, hp_f[4]*pm.inv_half, hp_f[5]*pm.inv_half
                    };
                    const double Tv[3] = {
                        tf[0]*dv[0] + tf[3]*dv[1] + tf[4]*dv[2],
                        tf[3]*dv[0] + tf[1]*dv[1] + tf[5]*dv[2],
                        tf[4]*dv[0] + tf[5]*dv[1] + tf[2]*dv[2]
                    };
                    for(int r = 0; r < 4; r++) {
                        for(int c = 0; c < 4; c++) {AJ[r * 4 + c] += b4[r] * b4[c];}
                        for(int q = 0; q < 3; q++) {rhsJ[q * 4 + r] += b4[r] * (ar.jerk[q] - Tv[q]);}
                    }
                }
                for(int r = 0; r < 4; r++) {AJ[r * 4 + r] += 1.0e-10;}
                for(int r = 0; r < 4; r++) {
                    for(int c = 0; c < 4; c++) {M4[r * 7 + c] = AJ[r * 4 + c];}
                    for(int q = 0; q < 3; q++) {M4[r * 7 + 4 + q] = rhsJ[q * 4 + r];}
                }
                bool jok = true;
                for(int col = 0; col < 4 && jok; col++) {
                    int piv = col;
                    for(int r = col + 1; r < 4; r++) {if(fabs(M4[r * 7 + col]) > fabs(M4[piv * 7 + col])) {piv = r;}}
                    if(!(fabs(M4[piv * 7 + col]) > 1.0e-30)) {jok = false; break;}
                    if(piv != col) {
                        for(int c = col; c < 7; c++) {double tmp = M4[col * 7 + c]; M4[col * 7 + c] = M4[piv * 7 + c]; M4[piv * 7 + c] = tmp;}
                    }
                    const double invp = 1.0 / M4[col * 7 + col];
                    for(int r = col + 1; r < 4; r++) {
                        const double f = M4[r * 7 + col] * invp;
                        for(int c = col + 1; c < 7; c++) {M4[r * 7 + c] -= f * M4[col * 7 + c];}
                    }
                }
                if(jok) {
                    for(int r = 3; r >= 0; r--) {
                        for(int q = 0; q < 3; q++) {
                            double s = M4[r * 7 + 4 + q];
                            for(int c = r + 1; c < 4; c++) {s -= M4[r * 7 + c] * j_coef_s[q * 4 + c];}
                            j_coef_s[q * 4 + r] = s / M4[r * 7 + r];
                            if(!isfinite(j_coef_s[q * 4 + r])) {jok = false;}
                        }
                    }
                }
                if(jok && j_rms > 1.0e-20) {
                    int n_bad_j = 0;
                    for(int h = 0; h < SPP_N_HOLD && jok; h++) {
                        const SppAnchorRec &ar = sub_d_anch(a_off + SPP_N_FIT + h);
                        const double dv[3] = {ar.vel[0] - v_bar[0], ar.vel[1] - v_bar[1], ar.vel[2] - v_bar[2]};
                        /* Score holdout using the EXACT SAME fitted tidal tensor H_pred that target synthesis uses. */
                        double psi_j = 0.0, ap_j[3], hp_j[6];
                        eval_poly_and_derivs_sp_dev(&u_hold_s[3*h], monos, coef, psi_j, ap_j, hp_j);
                        const double th[6] = {
                            hp_j[0]*pm.inv_half, hp_j[1]*pm.inv_half, hp_j[2]*pm.inv_half,
                            hp_j[3]*pm.inv_half, hp_j[4]*pm.inv_half, hp_j[5]*pm.inv_half
                        };
                        const double Tv[3] = {
                            th[0]*dv[0] + th[3]*dv[1] + th[4]*dv[2],
                            th[3]*dv[0] + th[1]*dv[1] + th[5]*dv[2],
                            th[4]*dv[0] + th[5]*dv[1] + th[2]*dv[2]
                        };
                        double dj2 = 0.0;
                        for(int q = 0; q < 3; q++) {
                            const double jp = j_coef_s[q * 4 + 0] + j_coef_s[q * 4 + 1]*u_hold_s[3*h + 0]
                                            + j_coef_s[q * 4 + 2]*u_hold_s[3*h + 1] + j_coef_s[q * 4 + 3]*u_hold_s[3*h + 2] + Tv[q];
                            const double d = jp - ar.jerk[q];
                            dj2 += d * d;
                        }
                        if(!isfinite(dj2)) {jok = false; break;}
                        const double dj_norm = sqrt(dj2);
                        bool j_anch_ok = (dj_norm / j_rms <= 0.15);
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
                        /* Under ATFU (non-Hermite), GravJerk only enters P.GravAccel += GravJerk * dt * cf_a2inv
                         * on skipped steps while time_since_last_treeforce < T_lim = tdyn * ATFU (gravtree.cc:897-911,1406).
                         * Bound T_lim over BOTH anchor-tide and surrogate-tide: if dt_0 >= T_lim_max, the very next
                         * active step takes a fresh tree force (zero extrapolation); otherwise total extrapolated
                         * time across all skipped steps (even with power-of-2 doubling) <= 3 * T_lim_max - dt_0. */
                        if(!j_anch_ok && ar.atfu_tlim_fac > 0.0 && atfu_k_fac > 0.0) {
                            double ts00 = atfu_G_val * th[0], ts11 = atfu_G_val * th[1], ts22 = atfu_G_val * th[2];
                            double ts01 = atfu_G_val * th[3], ts02 = atfu_G_val * th[4], ts12 = atfu_G_val * th[5];
#if defined(PMGRID) && defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
                            ts00 += ar.tid_pm[0]; ts11 += ar.tid_pm[1]; ts22 += ar.tid_pm[2];
                            ts01 += ar.tid_pm[3]; ts02 += ar.tid_pm[4]; ts12 += ar.tid_pm[5];
#endif
                            const double tf2_surr = ts00*ts00 + ts11*ts11 + ts22*ts22 + 2.0*(ts01*ts01 + ts02*ts02 + ts12*ts12);
                            /* Fail-closed if finalized surrogate tide is near-zero (would allow unbounded tdyn). */
                            if(tf2_surr > 1.0e-60) {
                                double tlim_surr = atfu_k_fac / sqrt(sqrt(tf2_surr / 6.0));
                                if(tlim_surr > atfu_hubble_fac) {tlim_surr = atfu_hubble_fac;}
                                if(isfinite(tlim_surr) && tlim_surr > 0.0) {
                                    double tlim_max = (tlim_surr > ar.atfu_tlim_fac) ? tlim_surr : ar.atfu_tlim_fac;
                                    if(pm.atfu_tlim_prev_max_fac > tlim_max) {tlim_max = pm.atfu_tlim_prev_max_fac;}
                                    const double dt0_eff = (pm.atfu_dt0_min_fac < ar.atfu_dt0_fac) ? pm.atfu_dt0_min_fac : ar.atfu_dt0_fac;
                                    const double eff_dt_fac = (dt0_eff >= tlim_max) ? 0.0 : (3.0 * tlim_max - dt0_eff);
                                    const double a_mag_h = sqrt(ar.acc[0]*ar.acc[0] + ar.acc[1]*ar.acc[1] + ar.acc[2]*ar.acc[2]);
                                    const double da_atfu_rel = (dj_norm * eff_dt_fac) / fmax(a_mag_h, 0.05 * a_scale_patch);
                                    if(isfinite(da_atfu_rel) && da_atfu_rel <= 0.02) {j_anch_ok = true;}
                                }
                            }
                        }
#endif
                        if(!j_anch_ok) {n_bad_j++;}
                    }
                    if(n_bad_j > 1) {jok = false;}
                }
                jerk_ok = jok ? 1 : 0;
                /* Require holdout-verified GravJerk to accept (also under ADAPTIVE_TREEFORCE_UPDATE:
                 * accepting with !jerk_ok + time_since_last_treeforce=1e30 destroys ATFU multi-step
                 * force reuse on the next step, doubling total walk count!). */
                if(!jerk_ok) {accepted = false; pr.r_jerk = 1;}
            }
#endif

            pr.accepted = accepted ? 1 : 0;
            pr.jerk_ok = jerk_ok;
            sub_d_res(p) = pr;

            /* sh[0..SPP_N_PARAMS-1] already holds coef from ml_solve_spd_cholesky_team */
            sh[19] = phi0;
            for(int q = 0; q < 3; q++)
                for(int r = 0; r < 4; r++)
                    sh[20 + q * 4 + r] = j_coef_s[q * 4 + r];
            sh[32] = v_bar[0]; sh[33] = v_bar[1]; sh[34] = v_bar[2];
            const SppAnchorRec &a0 = sub_d_anch(a_off);
            sh[35] = a0.pos[0]; sh[36] = a0.pos[1]; sh[37] = a0.pos[2];
            sh[38] = a0.d_sink;
            sh[39] = a0.xyz_sink[0]; sh[40] = a0.xyz_sink[1]; sh[41] = a0.xyz_sink[2];
            sh[42] = accepted ? 1.0 : 0.0;
            sh[43] = (double)jerk_ok;
        });

        team.team_barrier();
        volatile int accepted_gate = (sh[42] > 0.5) ? 1 : 0;
        if(accepted_gate) {
            volatile int jerk_ok_i = (sh[43] > 0.5) ? 1 : 0;
            const double x0_s[3] = {sh[35], sh[36], sh[37]};
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, pm.skip_cnt), [&](const int k) {
                const SppTargetIn &ti = sub_d_tin(pm.skip_off + k);
                double d[3];
                ml_min_image_dev(ti.pos, pm.ctr, bgeom, d);
                const double u[3] = {d[0]*pm.inv_half, d[1]*pm.inv_half, d[2]*pm.inv_half};
                SppTargetOut to{};
#if SPP_SHADOW_ONLY
                if(ti.processed) {
                    double psi_t = 0.0, ap[3], hp_t[6];
                    eval_poly_and_derivs_sp_dev(u, monos, sh, psi_t, ap, hp_t);
                    const double ax = ti.acc_true[0], ay = ti.acc_true[1], az = ti.acc_true[2];
                    const double an = fmax(sqrt(ax*ax + ay*ay + az*az), 1.0e-30);
                    to.sh_err = sqrt((ap[0]-ax)*(ap[0]-ax) + (ap[1]-ay)*(ap[1]-ay) + (ap[2]-az)*(ap[2]-az)) / an;
                } else {
                    to.sh_err = -1.0;
                }
#else
                double psi = 0.0, ap[3], hp[6];
                eval_poly_and_derivs_sp_dev(u, monos, sh, psi, ap, hp);
                to.acc[0] = ap[0]; to.acc[1] = ap[1]; to.acc[2] = ap[2];
                for(int r = 0; r < 6; r++) {to.tid[r] = hp[r] * pm.inv_half;}
                to.phi = sh[19] - pm.half_dx * psi;
                if(jerk_ok_i) {
                    const double dv[3] = {ti.vel[0] - sh[32], ti.vel[1] - sh[33], ti.vel[2] - sh[34]};
                    const double Tv[3] = {
                        to.tid[0]*dv[0] + to.tid[3]*dv[1] + to.tid[4]*dv[2],
                        to.tid[3]*dv[0] + to.tid[1]*dv[1] + to.tid[5]*dv[2],
                        to.tid[4]*dv[0] + to.tid[5]*dv[1] + to.tid[2]*dv[2]
                    };
                    for(int q = 0; q < 3; q++) {
                        to.jerk[q] = sh[20 + q*4 + 0] + sh[20 + q*4 + 1]*u[0]
                                   + sh[20 + q*4 + 2]*u[1] + sh[20 + q*4 + 3]*u[2] + Tv[q];
                    }
                } else {
                    to.jerk[0] = to.jerk[1] = to.jerk[2] = 0.0;
                }
                if(sh[38] < 1.0e29) {
                    double drel[3];
                    ml_min_image_dev(ti.pos, x0_s, bgeom, drel);
                    double dx = sh[39] - drel[0], dy = sh[40] - drel[1], dz = sh[41] - drel[2];
                    ml_wrap_3d_dev(dx, dy, dz, bgeom);
                    to.xyz_sink[0] = dx; to.xyz_sink[1] = dy; to.xyz_sink[2] = dz;
                    to.d_sink = sqrt(dx*dx + dy*dy + dz*dz);
                } else {
                    to.xyz_sink[0] = sh[39]; to.xyz_sink[1] = sh[40]; to.xyz_sink[2] = sh[41];
                    to.d_sink = sh[38];
                }
#endif
                sub_d_tout(pm.skip_off + k) = to;
            });
        }
    });

    Kokkos::deep_copy(exec, sub_h_res, sub_d_res);
    if(total_targets > 0) {Kokkos::deep_copy(exec, sub_h_tout, sub_d_tout);}
    exec.fence();

#if !SPP_SHADOW_ONLY && defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
    std::vector<int> patch_ags_tgt_off(n_patches, -1);
    std::vector<int> spp_ags_tgt_idx;
    if(grav_patch_gas_uses_ags_near_split) {
        for(int p = 0; p < n_patches; p++) {
            if(g_pools.h_res(p).accepted != 0 && g_patches[p].ptype == 0) {
                patch_ags_tgt_off[p] = (int)spp_ags_tgt_idx.size();
                for(int idx : g_patches[p].skipped) {spp_ags_tgt_idx.push_back(idx);}
            }
        }
    }
    std::vector<double>  spp_ags_tgt_da(spp_ags_tgt_idx.size() * 3, 0.0);
    std::vector<double>  spp_ags_tgt_dj(spp_ags_tgt_idx.size() * 3, 0.0);
    std::vector<uint8_t> spp_ags_tgt_ok(spp_ags_tgt_idx.size(), 0);
    if(!spp_ags_tgt_idx.empty()) {
        ml_sfp_eval_ags_gas_near_zeta_batch(spp_ags_tgt_idx.data(), (int)spp_ags_tgt_idx.size(),
                                            spp_ags_tgt_da.data(), spp_ags_tgt_dj.data(), spp_ags_tgt_ok.data());
    }
#endif
#if !SPP_SHADOW_ONLY
    /* Accepted cubes leave the key pool before the next level, so each target belongs
     * to one patch. Finish these writes before serial accounting and the halo pass. */
    std::vector<int> patch_fallbacks(n_patches);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) if(n_patches >= 32)
#endif
    for(int p = 0; p < n_patches; p++) {
        const SppPatchEntry &pe = g_patches[p];
        const SppPatchMeta  &pm = g_pools.h_meta(p);
        const SppPatchRes   &pr = g_pools.h_res(p);
        if(pr.accepted == 0) {
            for(int idx : pe.skipped) {processed_flag[idx] = 0;}
            patch_fallbacks[p] = pm.skip_cnt;
            continue;
        }
        int patch_fallb = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
        const int ags_off = patch_ags_tgt_off[p];
#endif
        for(int k = 0; k < pm.skip_cnt; k++) {
            const int idx = pe.skipped[k];
            const SppTargetOut &to = g_pools.h_tout(pm.skip_off + k);
            double da_z[3] = {0.0, 0.0, 0.0};
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
            double dj_z[3] = {0.0, 0.0, 0.0};
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
            if(ags_off >= 0) {
                const int m = ags_off + k;
                if(!spp_ags_tgt_ok[m]) {
                    processed_flag[idx] = 0;
                    patch_fallb++;
                    continue;
                }
                da_z[0] = spp_ags_tgt_da[3 * m + 0]; da_z[1] = spp_ags_tgt_da[3 * m + 1]; da_z[2] = spp_ags_tgt_da[3 * m + 2];
#if defined(COMPUTE_JERK_IN_GRAVTREE) && defined(ADAPTIVE_TREEFORCE_UPDATE)
                dj_z[0] = spp_ags_tgt_dj[3 * m + 0]; dj_z[1] = spp_ags_tgt_dj[3 * m + 1]; dj_z[2] = spp_ags_tgt_dj[3 * m + 2];
#endif
            }
#endif
            P[idx].GravAccel = Vec3<double>{to.acc[0] + da_z[0], to.acc[1] + da_z[1], to.acc[2] + da_z[2]};
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            P[idx].tidal_tensorps[0][0] = to.tid[0];
            P[idx].tidal_tensorps[1][1] = to.tid[1];
            P[idx].tidal_tensorps[2][2] = to.tid[2];
            P[idx].tidal_tensorps[0][1] = P[idx].tidal_tensorps[1][0] = to.tid[3];
            P[idx].tidal_tensorps[0][2] = P[idx].tidal_tensorps[2][0] = to.tid[4];
            P[idx].tidal_tensorps[1][2] = P[idx].tidal_tensorps[2][1] = to.tid[5];
#endif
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
        }
        patch_fallbacks[p] = patch_fallb;
    }
#endif
    for(int p = 0; p < n_patches; p++) {
        const SppPatchEntry &pe = g_patches[p];
        const SppPatchRes   &pr = g_pools.h_res(p);
        const bool acc = (pr.accepted != 0);
#if !SPP_SHADOW_ONLY
        n_fallback += patch_fallbacks[p];
        s_fallb += patch_fallbacks[p];
#endif

        if(pe.level >= 0 && pe.level < SPP_N_LEVELS) {
            if(acc) {g_pend.lvl_acc[pe.level]++;} else {g_pend.lvl_rej[pe.level]++;}
            if(pe.ptype >= 0 && pe.ptype < 6) {
                g_pend.ema_seen_next[pe.ptype][pe.level]++;
                g_pend.ema_acc_next[pe.ptype][pe.level] =
                    0.90 * g_pend.ema_acc_next[pe.ptype][pe.level] + 0.10 * (acc ? 1.0 : 0.0);
            }
        }

        if(!acc) {
            s_rej++;
            r_nan += pr.r_nan; r_fit += pr.r_fit; r_med += pr.r_med; r_gen += pr.r_gen;
            r_bias += pr.r_bias; r_coh += pr.r_coh; r_var += pr.r_var; r_untrim += pr.r_untrim;
            r_phi += pr.r_phi; r_tid += pr.r_tid; r_sink += pr.r_sink; r_jerk += pr.r_jerk;
#if SPP_SHADOW_ONLY
            s_fallb    += (long long)pe.skipped.size();
#endif
            continue;
        }

        s_acc++;
#if SPP_SHADOW_ONLY
        const SppPatchMeta &pm = g_pools.h_meta(p);
        s_saved += (long long)pm.skip_cnt;
        if(pe.ptype == 0) {s_gas_acc++; s_gas_saved += (long long)pm.skip_cnt;}
        for(int k = 0; k < pm.skip_cnt; k++) {
            const double de = g_pools.h_tout(pm.skip_off + k).sh_err;
            if(de < 0.0) {continue;}
            sh_cnt++;
            if(de > sh_max) {sh_max = de;}
            int b = SPP_N_ERR_BINS - 1;
            for(int bi = 0; bi < SPP_N_ERR_BINS - 1; bi++) {
                if(de < SPP_ERR_EDGES[bi]) {b = bi; break;}
            }
            sh_bins[b]++;
        }
#else
        const long long patch_saved = (long long)pe.skipped.size() - patch_fallbacks[p];
        s_saved += patch_saved;
        if(pe.ptype == 0) {s_gas_acc++; s_gas_saved += patch_saved;}
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && defined(COMPUTE_JERK_IN_GRAVTREE)
        if(!pr.jerk_ok) {
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
            const int ags_off = patch_ags_tgt_off[p];
#endif
            for(int k = 0; k < (int)pe.skipped.size(); k++) {
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
                if(ags_off >= 0 && !spp_ags_tgt_ok[ags_off + k]) {continue;}
#endif
                g_synth_indices.push_back(pe.skipped[k]);
            }
        }
#endif
#endif /* SPP_SHADOW_ONLY */
    }
    } /* if(n_patches > 0) */

#if !SPP_SHADOW_ONLY
    /* Fit, validate, and synthesize curl-free MLHaloSurrogate softening-halo patches on device */
    for(int h = 0; h < n_halos; h++) {
        const SppHaloPatchEntry &hp = g_halo_patches[h];
        s_tot++;
        s_anch += SPP_HALO_N_ANCH;
        auto reject_halo = [&](int reason) {
            for(int idx : hp.skipped) {
                processed_flag[idx] = 0;
                n_fallback++;
                s_fallb++;
            }
            s_rej++;
            s_halo_rej++;
            if(reason >= 0 && reason < 8) {halo_r[reason]++;}
        };
        auto anchor_idx = [&](int k) {
            return (k < SPP_HALO_N_FIT) ? hp.fit_anch[k] : hp.hold_anch[k - SPP_HALO_N_FIT];
        };
        MLHaloSample samps[SPP_HALO_N_ANCH];
        std::pair<double, int> fit_rad[SPP_HALO_N_FIT];
        bool pre_ok = true;
        for(int k = 0; k < SPP_HALO_N_ANCH; k++) {
            const int idx = anchor_idx(k);
            if(!processed_flag[idx] || !spp_finite_vec(P[idx].Pos) ||
               !spp_finite_vec(P[idx].Vel) || !spp_finite_vec(P[idx].GravAccel)) {
                pre_ok = false;
                break;
            }
            const Vec3<double> d = spp_min_image(P[idx].Pos, hp.ctr);
            const double r2 = d.norm_sq();
            if(!std::isfinite(r2)) {pre_ok = false; break;}
#ifdef COMPUTE_JERK_IN_GRAVTREE
            if(!spp_finite_vec(P[idx].GravJerk)) {pre_ok = false; break;}
#endif
            for(int r = 0; r < 3 && pre_ok; r++) {
                for(int c = r; c < 3; c++) {
                    if(!std::isfinite(P[idx].tidal_tensorps[r][c])) {pre_ok = false; break;}
                }
            }
            if(!pre_ok) {break;}
#ifdef EVALPOTENTIAL
            if(!std::isfinite(P[idx].Potential)) {pre_ok = false; break;}
            samps[k].phi = P[idx].Potential;
#else
            samps[k].phi = 0.0;
#endif
            for(int d1 = 0; d1 < 3; d1++) {
                samps[k].dx[d1] = d[d1];
                samps[k].a[d1] = P[idx].GravAccel[d1];
            }
            samps[k].weight = 1.0;
            if(k < SPP_HALO_N_FIT) {fit_rad[k] = {r2, k};}
        }
        if(!pre_ok) {reject_halo(0); continue;}

#ifdef SINK_CALC_DISTANCES
        const int a0_idx = hp.fit_anch[0];
        const double no_sink_thresh = 0.5 * sqrt((double)MAX_REAL_NUMBER);
        const bool has_any_sink = (P[a0_idx].Min_Distance_to_Sink < no_sink_thresh);
        bool sink_ok = true;
        for(int k = 0; k < SPP_HALO_N_ANCH; k++) {
            const int idx = anchor_idx(k);
            const double d_sink = P[idx].Min_Distance_to_Sink;
            const Vec3<double> xyz_sink = P[idx].Min_xyz_to_Sink;
            if(!std::isfinite(d_sink) || !spp_finite_vec(xyz_sink) ||
               (d_sink < no_sink_thresh) != has_any_sink) {
                sink_ok = false;
                break;
            }
            if(!has_any_sink) {continue;}
            if(!(d_sink > 8.0 * hp.r_max)) {sink_ok = false; break;}
            const Vec3<double> drel = spp_min_image(P[idx].Pos, P[a0_idx].Pos);
            Vec3<double> pred = P[a0_idx].Min_xyz_to_Sink - drel;
            gravity_box_nearest_image(pred[0], pred[1], pred[2], -1);
            const Vec3<double> residual = spp_min_image(pred, xyz_sink);
            const double err = residual.norm();
            if(!spp_finite_vec(residual) || !std::isfinite(err) || err > 1.0e-3 * d_sink) {
                sink_ok = false;
                break;
            }
        }
        if(!sink_ok) {reject_halo(1); continue;}
#endif

#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
        double hold_T_flat[SPP_HALO_N_HOLD * 9];
        for(int k = 0; k < SPP_HALO_N_HOLD; k++) {
            const int idx = hp.hold_anch[k];
            for(int r1 = 0; r1 < 3; r1++)
                for(int r2 = 0; r2 < 3; r2++)
                    hold_T_flat[9 * k + 3 * r1 + r2] = P[idx].tidal_tensorps[r1][r2];
        }
        const double *hold_T_ptr = hold_T_flat;
#else
        const double *hold_T_ptr = nullptr;
#endif
#ifdef EVALPOTENTIAL
        constexpr bool halo_fit_phi = true;
#else
        constexpr bool halo_fit_phi = false;
#endif
        MLHaloSurrogate model{};
        const double ctr_arr[3] = {hp.ctr[0], hp.ctr[1], hp.ctr[2]};
        std::sort(fit_rad, fit_rad + SPP_HALO_N_FIT);
        std::vector<double> a0_comp[3];
        const int outer_begin = SPP_HALO_N_FIT / 2, outer_n = SPP_HALO_N_FIT - outer_begin;
        for(int d = 0; d < 3; d++) {
            a0_comp[d].reserve(outer_n);
            for(int q = outer_begin; q < SPP_HALO_N_FIT; q++) {a0_comp[d].push_back(samps[fit_rad[q].second].a[d]);}
            std::sort(a0_comp[d].begin(), a0_comp[d].end());
        }
        double a0_est[3] = {0.0, 0.0, 0.0};
        const int trim = outer_n / 10;
        for(int d = 0; d < 3; d++) {
            double sum = 0.0;
            for(int q = trim; q < outer_n - trim; q++) {sum += a0_comp[d][q];}
            a0_est[d] = sum / (double)(outer_n - 2 * trim);
            if(!std::isfinite(a0_est[d])) {pre_ok = false; break;}
        }
        if(!pre_ok) {reject_halo(0); continue;}
        int halo_fail_reason = -1; /* 0=pre, 1=sink, 2=chol, 3=oob, 4=force, 5=phi, 6=tid, 7=jerk */
        int fit_fail_code = 0;
        if(!ml_halo_surrogate_fit_and_validate(samps, SPP_HALO_N_FIT, SPP_HALO_N_HOLD,
                                               ctr_arr, a0_est, hp.r_min, hp.r_max,
                                               0.025, 0.08, model,
                                               halo_fit_phi, SPP_MAX_PHI_REL,
                                               hold_T_ptr, 0.15, &fit_fail_code)) {
            halo_fail_reason = (fit_fail_code == 1) ? 0 : ((fit_fail_code >= 2 && fit_fail_code <= 6) ? fit_fail_code : 3);
        } else if(model.valid) {
            for(int d = 0; d < 3; d++) {model.v_com[d] = hp.v_com[d];}
#ifdef COMPUTE_JERK_IN_GRAVTREE
            bool jerk_ok = true;
            double AJ[4][4] = {{0.0}}, rhsJ[3][4] = {{0.0}};
            double j_rms2 = 0.0;
            for(int a = 0; a < SPP_HALO_N_FIT && jerk_ok; a++) {
                const int idx = hp.fit_anch[a];
                double phi_h = 0.0, aa[3] = {0.0, 0.0, 0.0}, TT[3][3] = {{0.0}};
                if(!model.eval_phi_a_T_dev(samps[a].dx, phi_h, aa, TT)) {jerk_ok = false; break;}
                const double dv[3] = {P[idx].Vel[0] - hp.v_com[0], P[idx].Vel[1] - hp.v_com[1], P[idx].Vel[2] - hp.v_com[2]};
                const double Tv[3] = {TT[0][0]*dv[0] + TT[0][1]*dv[1] + TT[0][2]*dv[2],
                                       TT[1][0]*dv[0] + TT[1][1]*dv[1] + TT[1][2]*dv[2],
                                       TT[2][0]*dv[0] + TT[2][1]*dv[1] + TT[2][2]*dv[2]};
                const double rj[3] = {P[idx].GravJerk[0] - Tv[0], P[idx].GravJerk[1] - Tv[1], P[idx].GravJerk[2] - Tv[2]};
                j_rms2 += P[idx].GravJerk.norm_sq();
                if(!std::isfinite(j_rms2) || !std::isfinite(rj[0]) || !std::isfinite(rj[1]) || !std::isfinite(rj[2])) {
                    jerk_ok = false;
                    break;
                }
                const double x[4] = {1.0, samps[a].dx[0], samps[a].dx[1], samps[a].dx[2]};
                for(int r = 0; r < 4; r++) {
                    for(int c = 0; c < 4; c++) {AJ[r][c] += x[r] * x[c];}
                    for(int q = 0; q < 3; q++) {rhsJ[q][r] += x[r] * rj[q];}
                }
            }
            if(jerk_ok) {
                double Aflat[16];
                double tr = 0.0;
                for(int r = 0; r < 4; r++) {tr += AJ[r][r];}
                for(int r = 0; r < 4; r++) for(int c = 0; c < 4; c++) {Aflat[r*4+c] = AJ[r][c] + ((r == c) ? 1.0e-10 * std::max(tr, 1.0) : 0.0);}
                double L4[16];
                for(int q = 0; q < 3 && jerk_ok; q++) {
                    double sol[4] = {0.0, 0.0, 0.0, 0.0};
                    if(!ml_solve_spd_cholesky_serial<4>(Aflat, rhsJ[q], sol, L4)) {jerk_ok = false; break;}
                    for(int r = 0; r < 4; r++) {
                        if(!std::isfinite(sol[r])) {jerk_ok = false; break;}
                        model.j0[q][r] = sol[r];
                    }
                }
                const double j_rms = sqrt(std::max(j_rms2 / (double)SPP_HALO_N_FIT, 1.0e-30));
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
                double a_halo_rms2 = 0.0;
                for(int a = 0; a < SPP_HALO_N_FIT; a++) {
                    a_halo_rms2 += samps[a].a[0]*samps[a].a[0] + samps[a].a[1]*samps[a].a[1] + samps[a].a[2]*samps[a].a[2];
                }
                const double a_halo_scale = sqrt(std::max(a_halo_rms2 / (double)SPP_HALO_N_FIT, 1.0e-60));
                double halo_dt0_min = 1.0e300;
                double halo_tlim_prev_max = 0.0;
                auto accum_halo_atfu = [&](int pidx) {
                    const double d0 = std::max(0.0, get_particle_timestep_in_physical(pidx, P));
                    if(std::isfinite(d0) && d0 < halo_dt0_min) {halo_dt0_min = d0;}
                    if(P[pidx].tdyn_step_for_treeforce > 0.0) {
                        const double tl = P[pidx].tdyn_step_for_treeforce * (double)ADAPTIVE_TREEFORCE_UPDATE;
                        if(std::isfinite(tl) && tl > halo_tlim_prev_max) {halo_tlim_prev_max = tl;}
                    }
                };
                for(int hh = 0; hh < SPP_HALO_N_HOLD; hh++) {accum_halo_atfu(hp.hold_anch[hh]);}
                for(int pidx : hp.skipped) {accum_halo_atfu(pidx);}
                if(!(halo_dt0_min < 1.0e299)) {halo_dt0_min = 0.0;}
#endif
                int n_bad_j = 0;
                for(int h = 0; h < SPP_HALO_N_HOLD && jerk_ok; h++) {
                    const int a = SPP_HALO_N_FIT + h, idx = hp.hold_anch[h];
                    double phi_h = 0.0, aa[3] = {0.0, 0.0, 0.0}, TT[3][3] = {{0.0}};
                    if(!model.eval_phi_a_T_dev(samps[a].dx, phi_h, aa, TT)) {jerk_ok = false; break;}
                    const double dv[3] = {P[idx].Vel[0] - hp.v_com[0], P[idx].Vel[1] - hp.v_com[1], P[idx].Vel[2] - hp.v_com[2]};
                    const double Tv[3] = {TT[0][0]*dv[0] + TT[0][1]*dv[1] + TT[0][2]*dv[2],
                                           TT[1][0]*dv[0] + TT[1][1]*dv[1] + TT[1][2]*dv[2],
                                           TT[2][0]*dv[0] + TT[2][1]*dv[1] + TT[2][2]*dv[2]};
                    double e2 = 0.0;
                    for(int q = 0; q < 3; q++) {
                        const double jp = model.j0[q][0] + model.j0[q][1]*samps[a].dx[0] + model.j0[q][2]*samps[a].dx[1] + model.j0[q][3]*samps[a].dx[2] + Tv[q];
                        const double de = jp - P[idx].GravJerk[q];
                        e2 += de * de;
                    }
                    const double dj_norm = sqrt(e2);
                    const double rel_err = dj_norm / j_rms;
                    if(!std::isfinite(rel_err)) {jerk_ok = false; break;}
                    bool h_j_ok = (rel_err <= 0.15);
#if defined(ADAPTIVE_TREEFORCE_UPDATE) && !defined(HERMITE_INTEGRATION)
                    if(!h_j_ok) {
                        double dt_atfu = (P[idx].tdyn_step_for_treeforce > 0.0)
                            ? (P[idx].tdyn_step_for_treeforce * (double)ADAPTIVE_TREEFORCE_UPDATE) : 0.0;
                        double tf2_anch = 0.0, tf2_surr = 0.0;
                        for(int r1 = 0; r1 < 3; r1++) {
                            for(int r2 = 0; r2 < 3; r2++) {
                                double ta = All.G * P[idx].tidal_tensorps[r1][r2];
                                double ts = All.G * TT[r1][r2];
#if defined(PMGRID) && !defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
                                ta += P[idx].tidal_tensorpsPM[r1][r2];
                                ts += P[idx].tidal_tensorpsPM[r1][r2];
#endif
                                tf2_anch += ta * ta;
                                tf2_surr += ts * ts;
                            }
                        }
                        const double tf2_min = (tf2_anch > 1.0e-60 && tf2_surr > 1.0e-60)
                            ? std::min(tf2_anch, tf2_surr) : 0.0;
                        /* Fail-closed if either finalized tide is near-zero (cannot certify finite tdyn bound). */
                        if(tf2_min > 1.0e-60) {
                            double dt_dyn = sqrt(All.ErrTolIntAccuracy / (All.cf_a3inv * sqrt(tf2_min / 6.0)));
                            if(All.ComovingIntegrationOn) {
                                const double rho0 = (H0_CGS*H0_CGS*(3.0/(8.0*M_PI*GRAVITY_G_CGS))*All.cf_a3inv / UNIT_DENSITY_IN_CGS);
                                const double dt_h = sqrt(All.ErrTolIntAccuracy / (All.G * rho0));
                                if(dt_h < dt_dyn) {dt_dyn = dt_h;}
                            }
                            const double dt_cur = dt_dyn * (double)ADAPTIVE_TREEFORCE_UPDATE;
                            if(dt_cur > dt_atfu) {dt_atfu = dt_cur;}
                            if(halo_tlim_prev_max > dt_atfu) {dt_atfu = halo_tlim_prev_max;}
                            const double dt0 = std::min(halo_dt0_min, std::max(0.0, get_particle_timestep_in_physical(idx, P)));
                            if(std::isfinite(dt_atfu) && dt_atfu > 0.0) {
                                const double dt_extrap = (dt0 >= dt_atfu) ? 0.0 : (3.0 * dt_atfu - dt0);
                                const double a_mag_h = sqrt(samps[a].a[0]*samps[a].a[0] + samps[a].a[1]*samps[a].a[1] + samps[a].a[2]*samps[a].a[2]);
                                const double da_atfu_rel = (dj_norm * dt_extrap * All.cf_a2inv) / std::max(a_mag_h, 0.05 * a_halo_scale);
                                if(std::isfinite(da_atfu_rel) && da_atfu_rel <= 0.02) {h_j_ok = true;}
                            }
                        }
                    }
#endif
                    if(!h_j_ok) {n_bad_j++;}
                }
                if(n_bad_j > 1) {jerk_ok = false;}
            }
            model.jerk_valid = jerk_ok ? 1 : 0;
            if(!jerk_ok) {halo_fail_reason = 7;}
#endif
        }
        if(halo_fail_reason < 0 && model.valid) {
            const int n_skip = (int)hp.skipped.size();
            std::vector<double> dx_flat((size_t)n_skip * 3);
            std::vector<double> a_out((size_t)n_skip * 3, 0.0);
            std::vector<int>    ok_out((size_t)n_skip, 0);
#ifdef EVALPOTENTIAL
            std::vector<double> phi_out((size_t)n_skip, 0.0);
            double *phi_ptr = phi_out.data();
#else
            double *phi_ptr = nullptr;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
            std::vector<double> T_out((size_t)n_skip * 9, 0.0);
            double *T_ptr = T_out.data();
#else
            double *T_ptr = nullptr;
#endif
            for(int k = 0; k < n_skip; k++) {
                const Vec3<double> d = spp_min_image(P[hp.skipped[k]].Pos, hp.ctr);
                dx_flat[3 * k + 0] = d[0];
                dx_flat[3 * k + 1] = d[1];
                dx_flat[3 * k + 2] = d[2];
            }
            ml_halo_surrogate_eval_batch_device(model, dx_flat.data(), n_skip,
                                                phi_ptr, a_out.data(), T_ptr, ok_out.data());
            int h_saved = 0;
            for(int k = 0; k < n_skip; k++) {
                const int idx = hp.skipped[k];
                bool fin = (ok_out[k] != 0)
                        && std::isfinite(a_out[3 * k + 0]) && std::isfinite(a_out[3 * k + 1]) && std::isfinite(a_out[3 * k + 2]);
#ifdef EVALPOTENTIAL
                if(fin && !std::isfinite(phi_out[k])) {fin = false;}
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int q = 0; q < 9 && fin; q++) {
                    if(!std::isfinite(T_out[9 * k + q])) {fin = false;}
                }
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
                Vec3<double> jerk{};
                if(fin) {
                    const Vec3<double> dv = P[idx].Vel - Vec3<double>{model.v_com[0], model.v_com[1], model.v_com[2]};
                    const double *dx = &dx_flat[3 * k];
                    for(int q = 0; q < 3; q++) {
                        const double *row = &T_out[9 * k + 3 * q];
                        jerk[q] = model.j0[q][0] + model.j0[q][1]*dx[0] + model.j0[q][2]*dx[1] + model.j0[q][3]*dx[2]
                                  + row[0]*dv[0] + row[1]*dv[1] + row[2]*dv[2];
                    }
                    fin = spp_finite_vec(jerk);
                }
#endif
#ifdef SINK_CALC_DISTANCES
                Vec3<double> xyz_sink = P[a0_idx].Min_xyz_to_Sink;
                double d_sink = P[a0_idx].Min_Distance_to_Sink;
                if(fin && has_any_sink) {
                    xyz_sink -= spp_min_image(P[idx].Pos, P[a0_idx].Pos);
                    gravity_box_nearest_image(xyz_sink[0], xyz_sink[1], xyz_sink[2], -1);
                    d_sink = xyz_sink.norm();
                    fin = spp_finite_vec(xyz_sink) && std::isfinite(d_sink);
                }
#endif
                if(!fin) {
                    processed_flag[idx] = 0;
                    n_fallback++;
                    s_fallb++;
                    continue;
                }
                P[idx].GravAccel = Vec3<double>{a_out[3 * k + 0], a_out[3 * k + 1], a_out[3 * k + 2]};
#ifdef EVALPOTENTIAL
                P[idx].Potential = phi_out[k];
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int r1 = 0; r1 < 3; r1++)
                    for(int r2 = 0; r2 < 3; r2++)
                        P[idx].tidal_tensorps[r1][r2] = T_out[9 * k + 3 * r1 + r2];
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
                P[idx].GravJerk = jerk;
#endif
#ifdef SINK_CALC_DISTANCES
                P[idx].Min_xyz_to_Sink = xyz_sink;
                P[idx].Min_Distance_to_Sink = d_sink;
#endif
                h_saved++;
            }
            s_acc++;
            s_halo_acc++;
            s_saved += (long long)h_saved;
            s_halo_saved += (long long)h_saved;
        } else {
            reject_halo(halo_fail_reason);
        }
    }
    g_halo_patches.clear();
#endif

    g_pend.has_ema_next = true;
    g_pend.tot      = s_tot;
    g_pend.acc      = s_acc;
    g_pend.rej      = s_rej;
    g_pend.saved    = s_saved;
    g_pend.anch     = s_anch;
    g_pend.fallb    = s_fallb;
    g_pend.gas_acc  = s_gas_acc;
    g_pend.gas_saved= s_gas_saved;
    g_pend.halo_acc = s_halo_acc;
    g_pend.halo_rej = s_halo_rej;
    g_pend.halo_saved = s_halo_saved;
    for(int q = 0; q < 8; q++) {g_pend.halo_r[q] = halo_r[q];}
    g_pend.s1_tot = n_patches;
    g_pend.s1_acc = s_acc - s_halo_acc;
    g_pend.r_nan    = r_nan;
    g_pend.r_fit    = r_fit;
    g_pend.r_med    = r_med;
    g_pend.r_gen    = r_gen;
    g_pend.r_bias   = r_bias;
    g_pend.r_coh    = r_coh;
    g_pend.r_var    = r_var;
    g_pend.r_untrim = r_untrim;
    g_pend.r_phi    = r_phi;
    g_pend.r_tid    = r_tid;
    g_pend.r_sink   = r_sink;
    g_pend.r_jerk   = r_jerk;
#if SPP_SHADOW_ONLY
    g_pend.sh_cnt = sh_cnt;
    g_pend.sh_max = sh_max;
    for(int bi = 0; bi < SPP_N_ERR_BINS; bi++) {g_pend.sh_bins[bi] = sh_bins[bi];}
#endif
    g_patches.clear();
#if !SPP_SHADOW_ONLY
    if(s_saved > 0) {gpu_particles_arena_invalidate();}
#endif
    g_pend.t_fit = timediff(t0, my_second());
    return n_fallback;
}

void ml_sfp_sparse_post_finalize(void)
{
    g_calls++;
    long long loc_c[2] = {0, 0};
    if(g_pend.active) {
        if(g_pend.ran_select) {
            g_sel_calls++;
            /* Codex V12.4 P2-1: update yield EMA against the actual floor used on this step
             * (including hot-rank 256..4095 steps) so zero-yield hot ranks decay cleanly. */
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
            const int kThrottleMinCand = g_pend.min_cand_used;
#else
            constexpr int kThrottleMinCand = 65536;
#endif
            if(g_pend.raw_cand >= kThrottleMinCand) {
                const double y = (g_pend.raw_cand > 0) ? ((double)g_pend.saved / (double)g_pend.raw_cand) : 0.0;
                if(g_yield_calls == 0) {g_yield_ema = y;}
                else if(y >= 0.25) {g_yield_ema = std::max(0.75 * g_yield_ema + 0.25 * y, y);}
                else {g_yield_ema = 0.75 * g_yield_ema + 0.25 * y;}
                g_yield_calls++;
                const double tot_us = (g_pend.t_sel + g_pend.t_fit) * 1.0e6;
                const double us_per_saved = (g_pend.saved > 0)
                                          ? (tot_us / (double)g_pend.saved)
                                          : (tot_us / std::max((double)g_pend.raw_cand, 1.0) * 10.0);
                g_s1_cost_ema_us = (g_s1_cost_calls == 0) ? us_per_saved : (0.75 * g_s1_cost_ema_us + 0.25 * us_per_saved);
                g_s1_cost_calls++;
                const long long n_walked_primary = g_pend.n_walked_primary;
                bool fresh_native = false;
                if(g_pend.t_walk_primary > 0.0 && n_walked_primary >= 256) {
                    const double nat_us = (g_pend.t_walk_primary * 1.0e6) / (double)n_walked_primary;
                    if(std::isfinite(nat_us) && nat_us > 0.0) {
                        g_native_walk_ema_us = (g_native_walk_calls == 0) ? nat_us : (0.75 * g_native_walk_ema_us + 0.25 * nat_us);
                        g_native_walk_calls++;
                        fresh_native = true;
                    }
                }
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
                if(fresh_native && grav_patch_gas_uses_ags_near_split && g_s1_cost_calls >= 1 && g_native_walk_calls >= 1) {
                    const bool bad_roi = (g_s1_cost_ema_us > 1.50 * g_native_walk_ema_us) ||
                                         (g_s1_cost_calls >= 2 && g_native_walk_calls >= 2 &&
                                          g_s1_cost_ema_us > 0.60 * g_native_walk_ema_us);
                    if(bad_roi) {
                        g_roi_probe_mask = std::min(255, (g_roi_probe_mask << 1) | 1);
                    } else {
                        g_roi_probe_mask = 31;
                    }
                }
#endif
            }
        }
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        if(g_pend.s1_tot > 0) {
            const double rate = (double)g_pend.s1_acc / (double)g_pend.s1_tot;
            g_atfu_acc_ema = (g_atfu_seen == 0) ? rate : 0.90 * g_atfu_acc_ema + 0.10 * rate;
            g_atfu_seen += g_pend.s1_tot;
        }
#endif
        loc_c[0] = g_pend.cand;
        loc_c[1] = g_pend.cand - g_pend.saved;
        g_stat_cand     += g_pend.cand;
        g_stat_tot      += g_pend.tot;
        g_stat_acc      += g_pend.acc;
        g_stat_rej      += g_pend.rej;
        g_stat_pre_vox  += g_pend.pre_vox;
        g_stat_pre_3d   += g_pend.pre_3d;
        g_stat_pre_oct  += g_pend.pre_oct;
        g_stat_oct_dev  += g_pend.oct_dev;
        g_stat_oct_host += g_pend.oct_host;
        g_stat_saved    += g_pend.saved;
        g_stat_anch     += g_pend.anch;
        g_stat_fallb    += g_pend.fallb;
        g_stat_gas_acc  += g_pend.gas_acc;
        g_stat_gas_saved+= g_pend.gas_saved;
        g_stat_halo_acc += g_pend.halo_acc;
        g_stat_halo_rej += g_pend.halo_rej;
        g_stat_halo_saved += g_pend.halo_saved;
        for(int q = 0; q < 8; q++) {g_stat_halo_r[q] += g_pend.halo_r[q];}
        if(g_pend.halo_acc + g_pend.halo_rej > 0) {
            const double rate = (double)g_pend.halo_acc / (double)(g_pend.halo_acc + g_pend.halo_rej);
            g_halo_acc_ema = (g_halo_seen == 0) ? rate : (0.75 * g_halo_acc_ema + 0.25 * rate);
            g_halo_seen += (g_pend.halo_acc + g_pend.halo_rej);
        }
        g_stat_r_nan    += g_pend.r_nan;
        g_stat_r_fit    += g_pend.r_fit;
        g_stat_r_med    += g_pend.r_med;
        g_stat_r_gen    += g_pend.r_gen;
        g_stat_r_bias   += g_pend.r_bias;
        g_stat_r_coh    += g_pend.r_coh;
        g_stat_r_var    += g_pend.r_var;
        g_stat_r_untrim += g_pend.r_untrim;
        g_stat_r_phi    += g_pend.r_phi;
        g_stat_r_tid    += g_pend.r_tid;
        g_stat_r_sink   += g_pend.r_sink;
        g_stat_r_jerk   += g_pend.r_jerk;
        for(int l = 0; l < SPP_N_LEVELS; l++) {
            g_stat_lvl_acc[l] += g_pend.lvl_acc[l];
            g_stat_lvl_rej[l] += g_pend.lvl_rej[l];
        }
        if(g_pend.has_ema_next) {
            for(int t = 0; t < 6; t++) {
                for(int l = 0; l < SPP_N_LEVELS; l++) {
                    g_ema_acc[t][l] = g_pend.ema_acc_next[t][l];
                    g_ema_seen[t][l] = g_pend.ema_seen_next[t][l];
                }
            }
        }
#if SPP_SHADOW_ONLY
        g_stat_sh_cnt += g_pend.sh_cnt;
        if(g_pend.sh_max > g_stat_sh_max) {g_stat_sh_max = g_pend.sh_max;}
        for(int bi = 0; bi < SPP_N_ERR_BINS; bi++) {g_stat_sh_bins[bi] += g_pend.sh_bins[bi];}
#endif
        g_time_sel += g_pend.t_sel;
        g_time_fit += g_pend.t_fit;
        g_pend = SppPending{};
    }
    long long max_c[2] = {0, 0};
    MPI_Reduce(loc_c, max_c, 2, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        g_stat_crit_cand  += max_c[0];
        g_stat_crit_after += max_c[1];
    }
#if !SPP_SHADOW_ONLY && defined(ADAPTIVE_TREEFORCE_UPDATE)
    for(int idx : g_synth_indices) {
        P[idx].time_since_last_treeforce = 1.0e30;
    }
    g_synth_indices.clear();
#endif
    if((g_calls % 200) == 0) {print_spp_summary();}
}

void ml_sfp_sparse_release_device_pools(void)
{
    g_pools.release();
    if(g_spp_drift_table_dev) {
        gizmo_gpu_free_shared(g_spp_drift_table_dev);
        g_spp_drift_table_dev = nullptr;
    }
    ml_halo_surrogate_release_device_pools();
}

void ml_sfp_sparse_finalize(void)
{
    print_spp_summary();
    ml_sfp_sparse_release_device_pools();
}

#else

bool ml_sfp_sparse_should_skip_step(int, bool) { return true; }
void ml_sfp_sparse_select(const std::vector<int> &, unsigned char *, bool, bool) {}
int  ml_sfp_sparse_fit_and_fill(unsigned char *, double) { return 0; }
void ml_sfp_sparse_post_finalize(void) {}
void ml_sfp_sparse_release_device_pools(void) {}
void ml_sfp_sparse_finalize(void) {}

#endif /* GRAVITY_SHARED_FIELD_PATCHES && GRAVITY_SFP_SPARSE_POISSON */
