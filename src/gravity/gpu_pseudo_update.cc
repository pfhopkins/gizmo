/* gpu_pseudo_update.cc
 *
 * GPU/SoA-native replacements for the three CPU end-game stages in
 * force_treebuild and force_refresh_node_moments.  See
 * gpu_pseudo_update.h for the per-function contract.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "../core/gizmo_fatal.h"
#include "../system/gpu_particles_arena.h"
#include "gpu_gravity_tree.h"
#include "gpu_peano_walk.h"
#include "treebuild_reuse.h"
#include "let_data.h"   /* ForeignLeaf{Tag,Type,Zeta}[] host sidecar (copied into the SoA below) */
#include "let_wire_codec.h"   /* the record decoder the device install shares with the host install */
#include "gpu_pseudo_update.h"
#include "gpu_topology_build.h"
#include "gpu_let_pack.h"
#include "forcetree.h"
#include "gravtree_moment_kernel.h"
#include "gpu_tree_soa_moments.h"


/* ===================================================================== */
/* gpu_force_flag_localnodes                                             */
/* ===================================================================== */

extern "C" int gpu_force_flag_localnodes(void)
{
    if(NTopleaves <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags || !soa->father) {
        printf("gpu_force_flag_localnodes: SoA not ready\n");
        return 1;
    }

    const int *dni   = gpu_peano_walk_domain_node_index();
    const int *dtask = gpu_peano_walk_domain_task();
    if(!dni || !dtask) {
        if(gpu_peano_walk_acquire() != 0) {return 1;}
        dni   = gpu_peano_walk_domain_node_index();
        dtask = gpu_peano_walk_domain_task();
        if(!dni || !dtask) {
            printf("gpu_force_flag_localnodes: domain mirrors not ready\n");
            return 1;
        }
    }

    const int tree_base        = All.TreeNodeIndexBase;
    const int me               = ThisTask;
    const int n_leaves         = NTopleaves;
    const int n_topnodes       = NTopnodes;
    if(n_topnodes <= 0 || n_topnodes > Numnodestree || n_topnodes > gpu_gravity_tree_capacity()) {return 1;}
    unsigned int *bitflags_soa = soa->bitflags;
    const int    *father_soa   = soa->father;
    struct NODE  *nodes        = Nodes_base;

    using ExSp = Kokkos::DefaultExecutionSpace;
    ExSp ex;

    constexpr unsigned int TOPLEVEL_BIT  = (1u << BITFLAG_TOPLEVEL);
    constexpr unsigned int INTERNAL_BIT  = (1u << BITFLAG_INTERNAL_TOPLEVEL);
    constexpr unsigned int ANCESTOR_BITS = TOPLEVEL_BIT | INTERNAL_BIT;
    constexpr unsigned int DEPENDS_BIT   = (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT);

    /* Single fused pass over existing SharedSpace mirrors (DomainNodeIndex / DomainTask):
     * marks BITFLAG_TOPLEVEL on every topleaf, TOPLEVEL|INTERNAL_TOPLEVEL on every strict
     * ancestor, and BITFLAG_DEPENDS_ON_LOCAL_ELEMENT on local topleaves and their ancestors,
     * with zero temporary staging allocations or host-to-device index copies. */
    std::string fence_label, recover_label;
    try {
        fence_label = "gpu_force_flag_localnodes";
        recover_label = "gpu_force_flag_localnodes_recover";
    } catch(...) {
        printf("gpu_force_flag_localnodes: fence label alloc failed\n");
        return 1;
    }
    int launch_ok = 1, invalid = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_reduce("flag_localnodes",
                             Kokkos::RangePolicy<ExSp>(ex, 0, n_leaves),
                             KOKKOS_LAMBDA(int i, int &bad) {
            const int k_abs = dni[i];
            if(k_abs < tree_base || k_abs - tree_base >= n_topnodes) {bad = 1; return;}
            const int is_local = (dtask[i] == me);
            const unsigned int leaf_bits = TOPLEVEL_BIT  | (is_local ? DEPENDS_BIT : 0u);
            const unsigned int anc_bits  = ANCESTOR_BITS | (is_local ? DEPENDS_BIT : 0u);
            const int k0 = k_abs - tree_base;
            Kokkos::atomic_fetch_or(&bitflags_soa[k0], leaf_bits);
            int p_abs = father_soa[k0];
            while(p_abs >= tree_base) {
                const int k = p_abs - tree_base;
                if(k >= n_topnodes) {bad = 1; return;}
                const unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], anc_bits);
                if((old & anc_bits) == anc_bits) {break;}
                p_abs = father_soa[k];
            }
        }, Kokkos::Max<int>(invalid));
    } catch(const std::exception &e) {
        printf("gpu_force_flag_localnodes: launch failed: %s\n", e.what());
        launch_ok = 0;
    } catch(...) {
        printf("gpu_force_flag_localnodes: launch failed\n");
        launch_ok = 0;
    }
    /* Always drain before inspecting the error sentinel or reading bitflags_soa on the host;
     * on a recoverable first-fence exception, attempt the pre-allocated recovery fence and return 1
     * so forcetree.cc drains at the collective stop poll; hard-exit only if recovery itself fails. */
    int fence_ok = 1;
    try {
        ex.fence(fence_label);
    } catch(const std::exception &e) {
        printf("gpu_force_flag_localnodes: fence failed: %s\n", e.what());
        fence_ok = 0;
    } catch(...) {
        printf("gpu_force_flag_localnodes: fence failed\n");
        fence_ok = 0;
    }
    if(!fence_ok) {
        try {
            ex.fence(recover_label);
        } catch(const std::exception &re) {
            char msg[256];
            snprintf(msg, sizeof(msg), "gpu_force_flag_localnodes recovery fence failed: %s", re.what());
            gizmo_fatal_hard_exit_reviewed(90009005, msg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009005, "gpu_force_flag_localnodes recovery fence failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return 1;
    }
    if(invalid > 0 || !launch_ok) {
        (void) gizmo_gpu_check_last_error("gpu_force_flag_localnodes", n_leaves);
        return 1;
    }
    if(gizmo_gpu_check_last_error("gpu_force_flag_localnodes", n_leaves) != 0) {return 1;}

    /* AoS writeback on host OpenMP: keep Nodes_base host-resident under XNACK
     * (GPU writes to unplaced Nodes_base migrate top-tree pages into HBM and
     * force host LET/treebuild consumers to page-fault them back). */
    if(nodes && NTopnodes > 0 && !gpu_gravity_tree_host_aos_stale()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopnodes))
#endif
        for(int k = 0; k < NTopnodes; k++) {
            nodes[k].u.d.bitflags = bitflags_soa[k];
        }
    }

    return 0;
}

/* The moment fields a node's mirror slot takes from its node record: mass, count, softening, the
 * kernel-length and velocity bounds, the centre of mass and its velocity, and every optional payload.
 * The same for an exchanged pseudo node and an imported node; geometry, time, flags and links differ
 * between those two writers and stay with each. */
/* Single source of truth for copying moment fields into the SoA mirror.
 * Scalar callers pass a single-index wrapper; batched callers pass a field-major loop
 * `for(int q = 0; q < n; q++)` so host->HBM writes coalesce per array without duplicating
 * any configuration-dependent field list. */
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_WITH(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
    do { \
        LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->mass[_k]    = (MyGravFloat) _n.u.d.mass; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->N_part[_k]  = _n.N_part; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->maxsoft[_k] = (MyGravFloat) _n.maxsoft; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->hmax[_k]    = (MyGravFloat) _e.hmax; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->vmax[_k]    = (MyGravFloat) _e.vmax; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->divVmax[_k] = (MyGravFloat) _e.divVmax; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->s[_k]       = {(MyGravFloat) _n.u.d.s[0], (MyGravFloat) _n.u.d.s[1], (MyGravFloat) _n.u.d.s[2]}; } \
        LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->node_vs[_k] = {(MyGravFloat) _e.vs[0], (MyGravFloat) _e.vs[1], (MyGravFloat) _e.vs[2]}; } \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_GAS(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DUST(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_CR(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DM(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_TIDAL(LOOP_HDR, K_EXPR, N_EXPR) \
    } while(0)

#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_GAS(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->gasmass[_k] = (MyGravFloat) _n.gasmass; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_GAS(LOOP_HDR, K_EXPR, N_EXPR)
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DUST(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->dustmass[_k] = (MyGravFloat) _n.dustmass; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DUST(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#if defined(RT_USE_GRAVTREE) && defined(CHIMES_STELLAR_FLUXES)
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_CHIMES(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { \
        const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); \
        for(int _b = 0; _b < CHIMES_LOCAL_UV_NBINS; _b++) { \
            m->chimes_stellar_lum_G0 [_k * CHIMES_LOCAL_UV_NBINS + _b] = _n.chimes_stellar_lum_G0[_b]; \
            m->chimes_stellar_lum_ion[_k * CHIMES_LOCAL_UV_NBINS + _b] = _n.chimes_stellar_lum_ion[_b]; \
        } \
    }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_CHIMES(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#ifdef RT_USE_GRAVTREE
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_LUM(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { \
        const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); \
        for(int _b = 0; _b < N_RT_FREQ_BINS; _b++) {m->stellar_lum[_k * N_RT_FREQ_BINS + _b] = (MyGravFloat) _n.stellar_lum[_b];} \
    } \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_CHIMES(LOOP_HDR, K_EXPR, N_EXPR)
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_LUM(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#ifdef RT_SEPARATELY_TRACK_LUMPOS
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_POS(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->rt_source_lum_s[_k]  = {(MyGravFloat) _n.rt_source_lum_s[0], (MyGravFloat) _n.rt_source_lum_s[1], (MyGravFloat) _n.rt_source_lum_s[2]}; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->rt_source_lum_vs[_k] = {(MyGravFloat) _e.rt_source_lum_vs[0], (MyGravFloat) _e.rt_source_lum_vs[1], (MyGravFloat) _e.rt_source_lum_vs[2]}; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_POS(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR)
#endif

#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_LUM(LOOP_HDR, K_EXPR, N_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT_POS(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR)

#ifdef SINK_PHOTONMOMENTUM
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_PM(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_lum[_k]      = (MyGravFloat) _n.sink_lum; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_lum_grad[_k] = {(MyGravFloat) _n.sink_lum_grad[0], (MyGravFloat) _n.sink_lum_grad[1], (MyGravFloat) _n.sink_lum_grad[2]}; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_PM(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#if defined(SINK_CALC_DISTANCES) && defined(SINK_NODE_MOTION_TRACKED)
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_MOT(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->N_SINK[_k]   = _n.N_SINK; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_vel[_k] = {(MyGravFloat) _n.sink_vel[0], (MyGravFloat) _n.sink_vel[1], (MyGravFloat) _n.sink_vel[2]}; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_MOT(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#if defined(SINK_CALC_DISTANCES) && defined(SPECIAL_POINT_MOTION)
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_ACC(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_acc[_k] = {(MyGravFloat) _n.sink_acc[0], (MyGravFloat) _n.sink_acc[1], (MyGravFloat) _n.sink_acc[2]}; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_ACC(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#if defined(SINK_CALC_DISTANCES) && defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_FB(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->MaxFeedbackVel[_k] = (MyGravFloat) _n.MaxFeedbackVel; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_FB(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#ifdef SINK_CALC_DISTANCES
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_DIST(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_mass[_k] = (MyGravFloat) _n.sink_mass; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->sink_pos[_k]  = {(MyGravFloat) _n.sink_pos[0], (MyGravFloat) _n.sink_pos[1], (MyGravFloat) _n.sink_pos[2]}; } \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_MOT(LOOP_HDR, K_EXPR, N_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_ACC(LOOP_HDR, K_EXPR, N_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_FB(LOOP_HDR, K_EXPR, N_EXPR)
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_DIST(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK(LOOP_HDR, K_EXPR, N_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_PM(LOOP_HDR, K_EXPR, N_EXPR) \
    GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK_DIST(LOOP_HDR, K_EXPR, N_EXPR)

#ifdef COSMIC_RAY_SUBGRID_LEBRON
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_CR(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->cr_injection[_k] = (MyGravFloat) _n.cr_injection; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_CR(LOOP_HDR, K_EXPR, N_EXPR)
#endif

#ifdef DM_SCALARFIELD_SCREENING
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DM(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->mass_dm[_k] = (MyGravFloat) _n.mass_dm; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->s_dm[_k]    = {(MyGravFloat) _n.s_dm[0], (MyGravFloat) _n.s_dm[1], (MyGravFloat) _n.s_dm[2]}; } \
    LOOP_HDR { const long _k = (K_EXPR); const struct extNODE &_e = (E_EXPR); m->vs_dm[_k]   = {(MyGravFloat) _e.vs_dm[0], (MyGravFloat) _e.vs_dm[1], (MyGravFloat) _e.vs_dm[2]}; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DM(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR)
#endif

#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_TIDAL(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { \
        const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); \
        for(int _t = 0; _t < 6; _t++) {m->tidal_tensorps[_k * 6 + _t] = (MyGravFloat) _n.tidal_tensorps_prevstep.data[_t];} \
    }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_TIDAL(LOOP_HDR, K_EXPR, N_EXPR)
#endif

static KOKKOS_INLINE_FUNCTION void tree_mirror_put_moments(const struct gpu_gravity_tree_soa_t *m, long k,
                                           const struct NODE &n, const struct extNODE &e)
{
    GIZMO_TREE_MIRROR_PUT_MOMENTS_WITH(/* single */, k, n, e);
}

/* ===================================================================== */
/* gpu_scatter_pseudo_to_soa                                             */
/* ===================================================================== */

namespace {

/* A borrow spans the copies, kernels and readback. Busy also protects the
 * slab if the allocator re-enters the idle trim on OOM. */
struct LetDirectInstallPool {
    unsigned char *data = nullptr;
    size_t capacity = 0;
    bool busy = false;

    void release()
    {
        gizmo_gpu_free_device_unfenced(data);
        data = nullptr;
        capacity = 0;
    }

    bool reserve(size_t bytes, const char *label, bool let_budget = true)
    {
        if(bytes <= capacity) {return true;}
        release();
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        if(let_budget && !gizmo_gpu_let_hbm_fits(bytes)) {return false;}
        data = static_cast<unsigned char *>(gizmo_gpu_alloc_device(bytes, label));
        if(data) {capacity = bytes;}
        return data != nullptr;
    }
};

LetDirectInstallPool let_direct_install_pool, pseudo_top_pool, let_patch_pool;

struct LetScratchBorrow {
    LetDirectInstallPool &pool;
    bool deferred = false;
    explicit LetScratchBorrow(LetDirectInstallPool &p) : pool(p) {pool.busy = true;}
    ~LetScratchBorrow() {if(!deferred) {pool.busy = false;}}
};

struct LetScratchLayout {
    size_t bytes = 0;

    template<typename T>
    size_t add(size_t count)
    {
        const size_t offset = (bytes + alignof(T) - 1) & ~(size_t(alignof(T)) - 1);
        bytes = offset + count * sizeof(T);
        return offset;
    }
};

/* Bounded 4 MiB pinned host scratch for single-fence async D2H readbacks in pseudo-node
 * and LET-patch gathers; trimmed when idle and released at shutdown. */
static unsigned char *g_pseudo_pin_d2h = nullptr;
static size_t g_pseudo_pin_d2h_cap = 0;
static bool g_pseudo_pin_d2h_busy = false;
static constexpr size_t g_pseudo_pin_d2h_max = (size_t)4 * 1024 * 1024;

struct PseudoPinBorrow {
    bool active = false;
    unsigned char *ptr = nullptr;
    PseudoPinBorrow() = default;
    unsigned char *acquire(size_t bytes)
    {
        if(active || bytes == 0 || bytes > g_pseudo_pin_d2h_max || g_pseudo_pin_d2h_busy) {return nullptr;}
        g_pseudo_pin_d2h_busy = true;
        active = true;
        if(g_pseudo_pin_d2h && g_pseudo_pin_d2h_cap >= bytes) {ptr = g_pseudo_pin_d2h; return ptr;}
        if(g_pseudo_pin_d2h) {
            gizmo_gpu_free_pinned_host(g_pseudo_pin_d2h);
            g_pseudo_pin_d2h = nullptr;
            g_pseudo_pin_d2h_cap = 0;
        }
        const size_t cap = std::min(g_pseudo_pin_d2h_max, std::max(bytes, (size_t)4096));
        g_pseudo_pin_d2h = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(cap, "pseudo_small_d2h_pin"));
        g_pseudo_pin_d2h_cap = g_pseudo_pin_d2h ? cap : 0;
        if(!g_pseudo_pin_d2h) {release(); return nullptr;}
        ptr = g_pseudo_pin_d2h;
        return ptr;
    }
    void release() {if(active) {g_pseudo_pin_d2h_busy = false; active = false; ptr = nullptr;}}
    ~PseudoPinBorrow() {release();}
};

static void pseudo_pin_d2h_release(void)
{
    if(g_pseudo_pin_d2h) {
        gizmo_gpu_free_pinned_host(g_pseudo_pin_d2h);
        g_pseudo_pin_d2h = nullptr;
        g_pseudo_pin_d2h_cap = 0;
    }
}

static inline void pseudo_async_d2h_bytes(const Kokkos::DefaultExecutionSpace &ex,
                                          unsigned char *pin_dst, const void *dev_src, size_t bytes)
{
    Kokkos::deep_copy(ex,
        Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(pin_dst, bytes),
        Kokkos::View<const unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
            reinterpret_cast<const unsigned char *>(dev_src), bytes));
}

} // namespace

int gpu_gather_owned_pseudo_nodes(const int *slots, GpuPseudoTopNode *host, int count)
{
    if(!count) {return 0;}
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || NTopnodes > Numnodestree || NTopnodes > soa->hmax_per_type_cap) {return 1;}
    for(int i = 0; i < count; ++i) {
        if(slots[i] < 0 || slots[i] >= NTopnodes) {return 1;}
    }
    const auto m = *soa;
    const int particle_slots = All.TreeParticleSlots;
    auto &pool = pseudo_top_pool;
    LetScratchBorrow borrow(pool);
    PseudoPinBorrow pin_borrow;
    LetScratchLayout layout;
    const auto nodes_off = layout.add<GpuPseudoTopNode>(count);
    const auto slots_off = layout.add<int>(count);
    const size_t out_bytes = size_t(count) * sizeof(GpuPseudoTopNode);
    try {
        if(!pool.reserve(layout.bytes, "pseudo_top_scratch", false)) {return 1;}
        pin_borrow.acquire(out_bytes);
        auto *dev = reinterpret_cast<GpuPseudoTopNode *>(pool.data + nodes_off);
        auto *keys = reinterpret_cast<int *>(pool.data + slots_off);
        if(!gizmo_gpu_copy_to_device_staged(keys, slots, size_t(count) * sizeof(int))) {return 1;}
        const Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("pseudo_owned_gather", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, count),
            KOKKOS_LAMBDA(int i) {
            const int k = keys[i];
            auto &record = dev[i];
            record.node.center = m.center[k];
            record.node.len = m.len[k];
            record.node.u.d.sibling = m.sibling[k];
            const int child = record.node.u.d.nextnode = m.nextnode[k];
            record.particle_successor = child >= 0 && child < particle_slots && child < m.nextnode_aux_size
                ? m.nextnode_aux[child] : INT_MIN;
            gpu_tree_soa_moments_to_aos(m, record.node, record.ext, k);
            for(int t = 0; t < 6; ++t) {record.ext.hmax_per_type[t] = m.hmax_per_type[(size_t)k * 6 + t];}
        });
        if(pin_borrow.ptr) {
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr, dev, out_bytes);
            ex.fence("pseudo_owned_gather");
            if(gizmo_gpu_check_last_error("pseudo_owned_gather", count) != 0) {return 1;}
            memcpy(host, pin_borrow.ptr, out_bytes);
            return 0;
        }
        ex.fence("pseudo_owned_gather");
        return gizmo_gpu_check_last_error("pseudo_owned_gather", count) ||
            !gizmo_gpu_copy_from_device_staged(host, dev, out_bytes);
    } catch(...) {
        try {Kokkos::fence("pseudo_owned_gather_recover");} catch(...) {}
        return 1;
    }
}

int gpu_gather_pseudo_top_geometry(GpuPseudoTopGeometry *host)
{
    const auto *soa = gpu_gravity_tree_soa();
    const int n = NTopnodes;
    if(!soa || n <= 0 || n > Numnodestree || n > gpu_gravity_tree_capacity()) {return 1;}
    const auto m = *soa;
    auto &pool = pseudo_top_pool;
    LetScratchBorrow borrow(pool);
    PseudoPinBorrow pin_borrow;
    const size_t bytes = size_t(n) * sizeof(GpuPseudoTopGeometry);
    try {
        if(!pool.reserve(bytes, "pseudo_top_scratch", false)) {return 1;}
        pin_borrow.acquire(bytes);
        auto *dev = reinterpret_cast<GpuPseudoTopGeometry *>(pool.data);
        const Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("pseudo_top_geometry", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, n),
            KOKKOS_LAMBDA(int k) {
            dev[k] = {m.center[k], m.len[k]};
        });
        if(pin_borrow.ptr) {
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr, dev, bytes);
            ex.fence("pseudo_top_geometry");
            if(gizmo_gpu_check_last_error("pseudo_top_geometry", n) != 0) {return 1;}
            memcpy(host, pin_borrow.ptr, bytes);
            return 0;
        }
        ex.fence("pseudo_top_geometry");
        return gizmo_gpu_check_last_error("pseudo_top_geometry", n) ||
            !gizmo_gpu_copy_from_device_staged(host, dev, bytes);
    } catch(...) {
        try {Kokkos::fence("pseudo_top_geometry_recover");} catch(...) {}
        return 1;
    }
}

int gpu_scatter_foreign_pseudo_nodes(const GpuPseudoForeignSlot *slots, const DomainNODE *moments,
                                    int own_start, int own_count, int foreign_count, bool defer
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
                                    , const DomainSINK *sinks, size_t sink_count
#endif
                                    )
{
    if(!foreign_count) {return 0;}
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || NTopnodes > Numnodestree || NTopnodes > soa->hmax_per_type_cap) {return 1;}
    for(int i = 0; i < foreign_count; ++i) {
        if(slots[i].node_slot < 0 || slots[i].node_slot >= NTopnodes) {return 1;}
    }
    const auto m = *soa;
    auto &pool = pseudo_top_pool;
    LetScratchBorrow borrow(pool);
    LetScratchLayout layout;
    const auto moments_off = layout.add<DomainNODE>(foreign_count);
    const auto slots_off = layout.add<GpuPseudoForeignSlot>(foreign_count);
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
    const auto sinks_off = layout.add<DomainSINK>(sink_count);
#endif
    try {
        if(!pool.reserve(layout.bytes, "pseudo_top_scratch", false)) {return 1;}
        auto *dev = reinterpret_cast<DomainNODE *>(pool.data + moments_off);
        auto *keys = reinterpret_cast<GpuPseudoForeignSlot *>(pool.data + slots_off);
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
        auto *sink_dev = reinterpret_cast<DomainSINK *>(pool.data + sinks_off);
#endif
        const gizmo_gpu_copy_region uploads[] = {
            {keys, slots, size_t(foreign_count) * sizeof(*keys)},
            {dev, moments, size_t(own_start) * sizeof(*dev)},
            {dev + own_start, moments + own_start + own_count, size_t(foreign_count - own_start) * sizeof(*dev)},
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
            {sink_dev, sinks, sink_count * sizeof(*sink_dev)},
#endif
        };
        if(!gizmo_gpu_copy_to_device_staged_batch(uploads, sizeof(uploads) / sizeof(*uploads))) {return 1;}
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("pseudo_foreign_scatter", Kokkos::RangePolicy<>(ex, 0, foreign_count), KOKKOS_LAMBDA(int i) {
            const int k = keys[i].node_slot;
            NODE node;
            extNODE ext;
            node.len = m.len[k];
            node.u.d.bitflags = m.bitflags[k];
            pseudo_apply_domain_moment(node, ext, dev[i]);
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
            node.dustmass = dev[i].dustmass;
#endif
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
            const int sink = keys[i].sink_index;
            if(sink >= 0) {pseudo_apply_domain_sink(node, sink_dev[sink]);}
#endif
            m.len[k] = node.len;
            m.bitflags[k] = node.u.d.bitflags;
            for(int t = 0; t < 6; ++t) {m.hmax_per_type[(size_t)k * 6 + t] = ext.hmax_per_type[t];}
            tree_mirror_put_moments(&m, k, node, ext);
        });
        if(defer && !GizmoGpuEvent::error_pending()) {return 0;}
        ex.fence("pseudo_foreign_scatter");
        return gizmo_gpu_check_last_error("pseudo_foreign_scatter", foreign_count) != 0;
    } catch(...) {
        try {Kokkos::fence("pseudo_foreign_scatter_recover");} catch(...) {}
        return 1;
    }
}

extern "C" int gpu_scatter_pseudo_to_soa(void)
{
    if(NTopleaves <= 0 || NTask <= 1 || gpu_gravity_tree_host_aos_stale()) {return 0;}
    gpu_tree_note_local_static_mutation();

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !Nodes_base || !Extnodes_base) {printf("gpu_scatter_pseudo_to_soa: SoA null\n"); return 1;}

    const int tree_base = All.TreeNodeIndexBase;
    const int me        = ThisTask;
    const int n_leaves  = NTopleaves;
    struct gpu_gravity_tree_soa_t *m = soa;

    /* Parallel field-batched host->HBM streaming scatter over foreign topleaves:
     * keeps Nodes_base/Extnodes_base host-resident under XNACK (avoiding HBM page
     * migration ping-pong with let_pack/source_reach_map_build) while issuing pure
     * write-only field-major bursts with zero HBM reads (Nodes[].u.d.bitflags already
     * holds the exact merged topology + MULTIPLEPARTICLES flags). */
    constexpr int SCATTER_BATCH = 32;
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_leaves))
#endif
    {
        int bk[SCATTER_BATCH];
        int nb = 0;
        auto flush_batch = [&]() {
            if(nb <= 0) {return;}
            for(int q = 0; q < nb; q++) {m->len[bk[q]] = Nodes_base[bk[q]].len;}
            if(m->node_ti) {for(int q = 0; q < nb; q++) {m->node_ti[bk[q]] = Nodes_base[bk[q]].Ti_current;}}
            for(int q = 0; q < nb; q++) {m->bitflags[bk[q]] = Nodes_base[bk[q]].u.d.bitflags;}
            if(m->hmax_per_type) {
                for(int q = 0; q < nb; q++) {
                    if(bk[q] >= 0 && bk[q] < m->hmax_per_type_cap) {
                        for(int t = 0; t < 6; t++) {m->hmax_per_type[(size_t)bk[q] * 6ULL + (size_t)t] = Extnodes_base[bk[q]].hmax_per_type[t];}
                    }
                }
            }
            GIZMO_TREE_MIRROR_PUT_MOMENTS_WITH(for(int q = 0; q < nb; q++), bk[q], Nodes_base[bk[q]], Extnodes_base[bk[q]]);
            nb = 0;
        };
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(int i = 0; i < n_leaves; i++) {
            if(DomainTask[i] == me) {continue;}
            bk[nb++] = DomainNodeIndex[i] - tree_base;
            if(nb == SCATTER_BATCH) {flush_batch();}
        }
        flush_batch();
    }
    return 0;
}

/* ===================================================================== */
/* gpu_topnode_moment_resum                                              */
/* ===================================================================== */

/* Read one (already finalized, i.e. normalized) child topnode's moments from CPU-resident AoS
 * Nodes[]/Extnodes[] into the shared moment kernel's by-value accumulator.  Casting through
 * MyGravFloat matches the SoA precision bit-for-bit even under mixed precision while avoiding
 * single-threaded host reads of 25+ device-preferred HBM SoA arrays. */
static moment_node_accum<MyFloat> topnode_child_accum_aos_(int p)
{
    const struct NODE    &n = Nodes[p];
    const struct extNODE &e = Extnodes[p];
    moment_node_accum<MyFloat> c = {};
    c.mass    = (MyFloat)(MyGravFloat) n.u.d.mass;
    c.s       = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.u.d.s[0],
                              (MyFloat)(MyGravFloat) n.u.d.s[1],
                              (MyFloat)(MyGravFloat) n.u.d.s[2]};
    c.vs      = Vec3<MyFloat>{(MyFloat)(MyGravFloat) e.vs[0],
                              (MyFloat)(MyGravFloat) e.vs[1],
                              (MyFloat)(MyGravFloat) e.vs[2]};
    c.Npart   = n.N_part;
    c.hmax    = (MyFloat)(MyGravFloat) e.hmax;
    c.vmax    = (MyFloat)(MyGravFloat) e.vmax;
    c.divVmax = (MyFloat)(MyGravFloat) e.divVmax;
    c.maxsoft = (MyFloat)(MyGravFloat) n.maxsoft;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    c.gasmass = (MyFloat)(MyGravFloat) n.gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    c.dustmass = (MyFloat)(MyGravFloat) n.dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {c.stellar_lum[b] = (MyFloat)(MyGravFloat) n.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        c.chimes_G0 [b] = n.chimes_stellar_lum_G0 [b];
        c.chimes_ion[b] = n.chimes_stellar_lum_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    c.rt_s  = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.rt_source_lum_s[0],
                            (MyFloat)(MyGravFloat) n.rt_source_lum_s[1],
                            (MyFloat)(MyGravFloat) n.rt_source_lum_s[2]};
    c.rt_vs = Vec3<MyFloat>{(MyFloat)(MyGravFloat) e.rt_source_lum_vs[0],
                            (MyFloat)(MyGravFloat) e.rt_source_lum_vs[1],
                            (MyFloat)(MyGravFloat) e.rt_source_lum_vs[2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    c.sink_lum      = (MyFloat)(MyGravFloat) n.sink_lum;
    c.sink_lum_grad = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.sink_lum_grad[0],
                                    (MyFloat)(MyGravFloat) n.sink_lum_grad[1],
                                    (MyFloat)(MyGravFloat) n.sink_lum_grad[2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    c.cr_inject = (double)(MyGravFloat) n.cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    c.sink_mass = (MyFloat)(MyGravFloat) n.sink_mass;
    c.sink_pos  = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.sink_pos[0],
                                (MyFloat)(MyGravFloat) n.sink_pos[1],
                                (MyFloat)(MyGravFloat) n.sink_pos[2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    c.N_SINK   = n.N_SINK;
    c.sink_vel = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.sink_vel[0],
                               (MyFloat)(MyGravFloat) n.sink_vel[1],
                               (MyFloat)(MyGravFloat) n.sink_vel[2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    c.sink_acc = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.sink_acc[0],
                               (MyFloat)(MyGravFloat) n.sink_acc[1],
                               (MyFloat)(MyGravFloat) n.sink_acc[2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    c.max_fbvel = (MyFloat)(MyGravFloat) n.MaxFeedbackVel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {c.tidal[t] = (MyFloat)(MyGravFloat) n.tidal_tensorps_prevstep.data[t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    c.mass_dm = (MyFloat)(MyGravFloat) n.mass_dm;
    c.s_dm    = Vec3<MyFloat>{(MyFloat)(MyGravFloat) n.s_dm[0],
                              (MyFloat)(MyGravFloat) n.s_dm[1],
                              (MyFloat)(MyGravFloat) n.s_dm[2]};
    c.vs_dm   = Vec3<MyFloat>{(MyFloat)(MyGravFloat) e.vs_dm[0],
                              (MyFloat)(MyGravFloat) e.vs_dm[1],
                              (MyFloat)(MyGravFloat) e.vs_dm[2]};
#endif
    return c;
}

struct ResumSubtreeJob {
    int    no_abs;
    double nominal_len;
    double excess;
    int    bad_child;
};

static void collect_resum_frontier_(int no_abs, int tree_base, int MaxNodes_,
                                    double nominal_len, int depth, int frontier_depth,
                                    struct ResumSubtreeJob *jobs, int *n_jobs, int max_jobs,
                                    int *bad_child)
{
    if(depth == frontier_depth) {
        if(*n_jobs < max_jobs) {
            jobs[*n_jobs].no_abs      = no_abs;
            jobs[*n_jobs].nominal_len = nominal_len;
            jobs[*n_jobs].excess      = 0.0;
            jobs[*n_jobs].bad_child   = 0;
            (*n_jobs)++;
        } else {
            *bad_child = 1;
        }
        return;
    }
    const double child_nominal_len = 0.5 * nominal_len;
    int p = Nodes[no_abs].u.d.nextnode;
    for(int j = 0; j < 8; j++) {
        if(p < tree_base || p >= tree_base + MaxNodes_) {*bad_child = 1; return;}
        if(Nodes[p].u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) {
            collect_resum_frontier_(p, tree_base, MaxNodes_, child_nominal_len,
                                    depth + 1, frontier_depth, jobs, n_jobs, max_jobs, bad_child);
            if(*bad_child) {return;}
        }
        p = Nodes[p].u.d.sibling;
    }
}

/* Recursive AoS-resident topnode moment resum (parallelized across disjoint depth-2/3
 * subtrees with OpenMP).  Reads ONLY host-resident AoS Nodes[]/Extnodes[] (zero HBM reads)
 * and streams pure write-only updates to both AoS and SoA so Nodes_base/Extnodes_base stay
 * host-resident under XNACK.
 *
 * Called only for INTERNAL_TOPLEVEL nodes.  When frontier_depth > 0 and depth == frontier_depth,
 * the subtree was already resummed in the parallel phase and we return its precomputed excess.
 * Never calls endrun() directly so it is safe inside OpenMP regions; bad child indices set
 * *bad_child = 1 and the caller invokes endrun(6767) on the main thread. */
static double topnode_resum_node_aos_(int no_abs,
                                      struct gpu_gravity_tree_soa_t *soa,
                                      int tree_base, int MaxNodes_, double nominal_len,
                                      int *bad_child, int depth, int frontier_depth,
                                      const double *frontier_excess, int *frontier_cursor)
{
    if(frontier_depth > 0 && depth == frontier_depth) {
        return frontier_excess[(*frontier_cursor)++];
    }

    /* --- accumulate from 8 topnode children ------------------------- */
    MyFloat mass = 0;
    Vec3<MyFloat> s = {}, vs = {};
    MyFloat hmax = 0, vmax = 0, divVmax = 0, maxsoft = 0;
    MyFloat hmax_per_type[6] = {};   /* per-type band, max over children (not in the shared moment kernel) */
    long count_particles = 0;
    int multiple_flag = 0;
    unsigned int child_types = 0;   /* union of the types present below the children, rebuilt each pass */

#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyFloat gasmass = 0;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    MyFloat dustmass = 0;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    double cr_injection = 0;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS] = {};
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_G0[CHIMES_LOCAL_UV_NBINS] = {}, chimes_ion[CHIMES_LOCAL_UV_NBINS] = {};
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_s = {}, rt_vs = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum = 0;
    Vec3<MyFloat> sink_lum_grad = {};
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat sink_mass = 0;
    Vec3<MyFloat> sink_pos = {};
#if defined(SINK_NODE_MOTION_TRACKED)
    Vec3<MyFloat> sink_vel = {};
    int N_SINK = 0;
#ifdef SPECIAL_POINT_MOTION
    Vec3<MyFloat> sink_acc = {};
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    MyFloat max_fbvel = 0;
#endif
#endif
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyFloat mass_dm = 0;
    Vec3<MyFloat> s_dm = {}, vs_dm = {};
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal_tensorps_prevstep = {};
#endif

    moment_node_ref<MyFloat> acc_ref = {};
    acc_ref.mass     = &mass;
    acc_ref.s        = &s;
    acc_ref.vs       = &vs;
    acc_ref.Npart    = &count_particles;
    acc_ref.hmax     = &hmax;
    acc_ref.vmax     = &vmax;
    acc_ref.divVmax  = &divVmax;
    acc_ref.maxsoft  = &maxsoft;
    acc_ref.bitflags = NULL;   /* multiple-particles bit handled at store, not accumulate */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    acc_ref.gasmass  = &gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    acc_ref.dustmass  = &dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    acc_ref.stellar_lum = &stellar_lum[0];
#ifdef CHIMES_STELLAR_FLUXES
    acc_ref.chimes_G0  = &chimes_G0[0];
    acc_ref.chimes_ion = &chimes_ion[0];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    acc_ref.rt_s  = &rt_s;
    acc_ref.rt_vs = &rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    acc_ref.sink_lum      = &sink_lum;
    acc_ref.sink_lum_grad = &sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    acc_ref.cr_inject = &cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    acc_ref.sink_mass = &sink_mass;
    acc_ref.sink_pos  = &sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    acc_ref.N_SINK   = &N_SINK;
    acc_ref.sink_vel = &sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    acc_ref.sink_acc = &sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    acc_ref.max_fbvel = &max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    acc_ref.tidal = &tidal_tensorps_prevstep.data[0];
#endif
#ifdef DM_SCALARFIELD_SCREENING
    acc_ref.mass_dm = &mass_dm;
    acc_ref.s_dm    = &s_dm;
    acc_ref.vs_dm   = &vs_dm;
#endif

    const double child_nominal_len = 0.5 * nominal_len;
    double excess = 0;

    int p = Nodes[no_abs].u.d.nextnode;   /* first child (absolute index) */
    for(int j = 0; j < 8; j++) {
        if(p < tree_base || p >= tree_base + MaxNodes_) {*bad_child = 1; return excess;}

        /* Recurse if this child is also an internal topnode. */
        double child_excess;
        if(Nodes[p].u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) {
            child_excess = topnode_resum_node_aos_(p, soa, tree_base, MaxNodes_, child_nominal_len,
                                                   bad_child, depth + 1, frontier_depth,
                                                   frontier_excess, frontier_cursor);
            if(*bad_child) {return excess;}
        } else {
            child_excess = (double) Nodes[p].len - child_nominal_len;
        }
        if(child_excess > excess) {excess = child_excess;}

        /* Accumulate this (now-finalized) child's re-weighted moments. */
        moment_node_accum<MyFloat> child = topnode_child_accum_aos_(p);
        moment_accum_add_child_normalized<moment_plain_ops, MyFloat>(acc_ref, child);

        /* Types present below this child, rebuilt each pass. */
        child_types |= NODE_TYPE_PRESENCE(Nodes[p].u.d.bitflags);

        for(int t = 0; t < 6; t++) {
            if(Extnodes[p].hmax_per_type[t] > hmax_per_type[t]) {hmax_per_type[t] = Extnodes[p].hmax_per_type[t];}
        }

        p = Nodes[p].u.d.sibling;   /* advance to next sibling */
    }

    moment_finalize<MyFloat>(acc_ref, Vec3<MyFloat>{(MyFloat)Nodes[no_abs].center[0],
                                                    (MyFloat)Nodes[no_abs].center[1],
                                                    (MyFloat)Nodes[no_abs].center[2]});

    {   /* Carry this node's own length into what it reports upward: on a reused tree it may already
           exceed nominal, and a parent that did not hear about it would bound less than its contents. */
        const double own_excess = (double) Nodes[no_abs].len - nominal_len;
        if(own_excess > excess) {excess = own_excess;}
    }

    if(count_particles > 1) {multiple_flag = (1 << BITFLAG_MULTIPLEPARTICLES);}

    const unsigned int child_types_field =
        (child_types << BITFLAG_TYPEPRESENT_SHIFT) & BITFLAG_TYPEPRESENT_MASK;

    /* --- AoS write (write-only SoA publish follows immediately below) */
    const MyFloat wanted = (MyFloat)(nominal_len + excess);
    if(wanted > Nodes[no_abs].len) {Nodes[no_abs].len = wanted;}
    Nodes[no_abs].u.d.mass     = mass;
    Nodes[no_abs].u.d.s        = s;
    Nodes[no_abs].N_part       = count_particles;
    Nodes[no_abs].maxsoft      = maxsoft;
    Nodes[no_abs].u.d.bitflags = (Nodes[no_abs].u.d.bitflags
                                   & ~((1u << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK))
                                | (unsigned int) multiple_flag | child_types_field;
    Extnodes[no_abs].vs        = vs;
    Extnodes[no_abs].hmax      = hmax;
    for(int t = 0; t < 6; t++) Extnodes[no_abs].hmax_per_type[t] = hmax_per_type[t];
    Extnodes[no_abs].vmax      = vmax;
    Extnodes[no_abs].divVmax   = divVmax;
    Extnodes[no_abs].Flag      = GlobFlag;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    Nodes[no_abs].gasmass      = gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    Nodes[no_abs].dustmass      = dustmass;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    Nodes[no_abs].cr_injection = (MyFloat) cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {
        Nodes[no_abs].stellar_lum[b] = stellar_lum[b];
    }
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        Nodes[no_abs].chimes_stellar_lum_G0[b]  = chimes_G0[b];
        Nodes[no_abs].chimes_stellar_lum_ion[b] = chimes_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Nodes[no_abs].rt_source_lum_s       = rt_s;
    Extnodes[no_abs].rt_source_lum_vs   = rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    Nodes[no_abs].sink_lum      = sink_lum;
    Nodes[no_abs].sink_lum_grad = sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    Nodes[no_abs].sink_mass = sink_mass;
    if(sink_mass > 0) {
        Nodes[no_abs].sink_pos = sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
        Nodes[no_abs].N_SINK   = N_SINK;
        Nodes[no_abs].sink_vel = sink_vel;
#ifdef SPECIAL_POINT_MOTION
        Nodes[no_abs].sink_acc = sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        Nodes[no_abs].MaxFeedbackVel = max_fbvel;
#endif
#endif
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Nodes[no_abs].mass_dm     = mass_dm;
    Nodes[no_abs].s_dm        = s_dm;
    Extnodes[no_abs].vs_dm    = vs_dm;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    Nodes[no_abs].tidal_tensorps_prevstep = tidal_tensorps_prevstep;
#endif
    /* Write-only SoA publish from the just-written L1-hot AoS node (zero HBM reads,
     * zero GPU touches of Nodes_base/Extnodes_base). */
    const int no_k = no_abs - tree_base;
    soa->len[no_k]      = Nodes[no_abs].len;
    soa->bitflags[no_k] = Nodes[no_abs].u.d.bitflags;
    if(soa->hmax_per_type && no_k >= 0 && no_k < soa->hmax_per_type_cap) {
        for(int t = 0; t < 6; t++) {soa->hmax_per_type[(size_t)no_k * 6ULL + (size_t)t] = Extnodes[no_abs].hmax_per_type[t];}
    }
    tree_mirror_put_moments(soa, no_k, Nodes[no_abs], Extnodes[no_abs]);
    return excess;
}

static int gpu_topnode_moment_resum_aos_(void)
{
    if(NTopnodes <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags || !soa->nextnode || !soa->sibling || !Nodes_base || !Extnodes_base) {
        printf("gpu_topnode_moment_resum: SoA not ready\n");
        return 1;
    }

    int tree_base = All.TreeNodeIndexBase;
    int MaxNodes_ = MaxNodes;
    int root_abs  = All.TreeNodeIndexBase;

    /* Start the recursive resum from the tree root (absolute index tree_base,
     * SoA index 0).  The root is always INTERNAL_TOPLEVEL when NTask > 1.
     * With NTask == 1 the root is the single topleaf — no resum needed. */
    if(!(Nodes_base[0].u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL))) {
        return 0;
    }

    /* Parallelize disjoint depth-2 (up to 64) or depth-3 (up to 512) subtrees
     * across OpenMP threads over host-resident AoS Nodes[]/Extnodes[], streaming
     * write-only SoA updates in parallel with exact deterministic child order. */
    constexpr int MAX_RESUM_JOBS = 512;
    const int frontier_depth = (NTopnodes >= 4096) ? 3 : 2;
    struct ResumSubtreeJob jobs[MAX_RESUM_JOBS];
    int n_jobs = 0;
    int bad_child = 0;

    collect_resum_frontier_(root_abs, tree_base, MaxNodes_, DomainLen,
                            0, frontier_depth, jobs, &n_jobs, MAX_RESUM_JOBS, &bad_child);
    if(bad_child) {endrun(6767); return 1;}

    if(n_jobs > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_jobs > 1 && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopnodes))
#endif
        for(int j = 0; j < n_jobs; j++) {
            jobs[j].excess = topnode_resum_node_aos_(jobs[j].no_abs, soa, tree_base, MaxNodes_,
                                                     jobs[j].nominal_len, &jobs[j].bad_child,
                                                     frontier_depth, 0, NULL, NULL);
        }
        for(int j = 0; j < n_jobs; j++) {
            if(jobs[j].bad_child) {endrun(6767); return 1;}
        }
        double frontier_excess[MAX_RESUM_JOBS];
        for(int j = 0; j < n_jobs; j++) {frontier_excess[j] = jobs[j].excess;}
        int cursor = 0;
        topnode_resum_node_aos_(root_abs, soa, tree_base, MaxNodes_, DomainLen,
                                &bad_child, 0, frontier_depth, frontier_excess, &cursor);
        if(bad_child) {endrun(6767); return 1;}
    } else {
        topnode_resum_node_aos_(root_abs, soa, tree_base, MaxNodes_, DomainLen,
                                &bad_child, 0, 0, NULL, NULL);
        if(bad_child) {endrun(6767); return 1;}
    }

    return 0;
}

/* Device resum staging is deliberately a file-scope POD.  The GPU writes one
 * compact record per internal topnode; the host scatters those records into
 * Nodes[]/Extnodes[] after the single D2H transfer. */
struct TopnodeResumLevelEntry {
    int    soa_index;
    double nominal_len;
};

struct TopnodeResumStaged {
    MyFloat len;
    MyFloat mass;
    Vec3<MyFloat> s;
    Vec3<MyFloat> vs;
    long Npart;
    MyFloat hmax;
    MyFloat vmax;
    MyFloat divVmax;
    MyFloat maxsoft;
    unsigned int bitflags;
    MyFloat hmax_per_type[6];
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyFloat gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    MyFloat dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_G0[CHIMES_LOCAL_UV_NBINS];
    double chimes_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_s;
    Vec3<MyFloat> rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum;
    Vec3<MyFloat> sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat cr_inject;
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat sink_mass;
    Vec3<MyFloat> sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    int N_SINK;
    Vec3<MyFloat> sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    Vec3<MyFloat> sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    MyFloat max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    MyFloat tidal[6];
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyFloat mass_dm;
    Vec3<MyFloat> s_dm;
    Vec3<MyFloat> vs_dm;
#endif
    double excess;
    int status;
};

KOKKOS_INLINE_FUNCTION static moment_node_accum<MyFloat>
topnode_child_accum_soa_(const struct gpu_gravity_tree_soa_t &soa, int k)
{
    moment_node_accum<MyFloat> c = {};
    c.mass    = (MyFloat)(MyGravFloat) soa.mass[k];
    c.s       = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.s[k][0],
                              (MyFloat)(MyGravFloat) soa.s[k][1],
                              (MyFloat)(MyGravFloat) soa.s[k][2]};
    c.vs      = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.node_vs[k][0],
                              (MyFloat)(MyGravFloat) soa.node_vs[k][1],
                              (MyFloat)(MyGravFloat) soa.node_vs[k][2]};
    c.Npart   = soa.N_part[k];
    c.hmax    = (MyFloat)(MyGravFloat) soa.hmax[k];
    c.vmax    = (MyFloat)(MyGravFloat) soa.vmax[k];
    c.divVmax = (MyFloat)(MyGravFloat) soa.divVmax[k];
    c.maxsoft = (MyFloat)(MyGravFloat) soa.maxsoft[k];
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    c.gasmass = (MyFloat)(MyGravFloat) soa.gasmass[k];
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    c.dustmass = (MyFloat)soa.dustmass[k];
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {c.stellar_lum[b] = (MyFloat)(MyGravFloat) soa.stellar_lum[(size_t)k * N_RT_FREQ_BINS + b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        c.chimes_G0[b]  = soa.chimes_stellar_lum_G0[(size_t)k * CHIMES_LOCAL_UV_NBINS + b];
        c.chimes_ion[b] = soa.chimes_stellar_lum_ion[(size_t)k * CHIMES_LOCAL_UV_NBINS + b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    c.rt_s  = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.rt_source_lum_s[k][0],
                            (MyFloat)(MyGravFloat) soa.rt_source_lum_s[k][1],
                            (MyFloat)(MyGravFloat) soa.rt_source_lum_s[k][2]};
    c.rt_vs = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.rt_source_lum_vs[k][0],
                            (MyFloat)(MyGravFloat) soa.rt_source_lum_vs[k][1],
                            (MyFloat)(MyGravFloat) soa.rt_source_lum_vs[k][2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    c.sink_lum = (MyFloat)(MyGravFloat) soa.sink_lum[k];
    c.sink_lum_grad = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.sink_lum_grad[k][0],
                                    (MyFloat)(MyGravFloat) soa.sink_lum_grad[k][1],
                                    (MyFloat)(MyGravFloat) soa.sink_lum_grad[k][2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    c.cr_inject = (MyFloat)(MyGravFloat) soa.cr_injection[k];
#endif
#ifdef SINK_CALC_DISTANCES
    c.sink_mass = (MyFloat)(MyGravFloat) soa.sink_mass[k];
    c.sink_pos = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.sink_pos[k][0],
                               (MyFloat)(MyGravFloat) soa.sink_pos[k][1],
                               (MyFloat)(MyGravFloat) soa.sink_pos[k][2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    c.N_SINK = soa.N_SINK[k];
    c.sink_vel = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.sink_vel[k][0],
                               (MyFloat)(MyGravFloat) soa.sink_vel[k][1],
                               (MyFloat)(MyGravFloat) soa.sink_vel[k][2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    c.sink_acc = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.sink_acc[k][0],
                               (MyFloat)(MyGravFloat) soa.sink_acc[k][1],
                               (MyFloat)(MyGravFloat) soa.sink_acc[k][2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    c.max_fbvel = (MyFloat)(MyGravFloat) soa.MaxFeedbackVel[k];
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {c.tidal[t] = (MyFloat)(MyGravFloat) soa.tidal_tensorps[(size_t)k * 6ULL + t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    c.mass_dm = (MyFloat)(MyGravFloat) soa.mass_dm[k];
    c.s_dm = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.s_dm[k][0],
                           (MyFloat)(MyGravFloat) soa.s_dm[k][1],
                           (MyFloat)(MyGravFloat) soa.s_dm[k][2]};
    c.vs_dm = Vec3<MyFloat>{(MyFloat)(MyGravFloat) soa.vs_dm[k][0],
                            (MyFloat)(MyGravFloat) soa.vs_dm[k][1],
                            (MyFloat)(MyGravFloat) soa.vs_dm[k][2]};
#endif
    return c;
}

KOKKOS_INLINE_FUNCTION static void
topnode_store_soa_and_stage_(const struct gpu_gravity_tree_soa_t &soa, int k,
                              const double nominal_len, double excess,
                              const moment_node_ref<MyFloat> &r,
                              unsigned int child_types, MyFloat *hmax_per_type,
                              struct TopnodeResumStaged *staged)
{
    const MyFloat wanted = (MyFloat)(nominal_len + excess);
    if(wanted > soa.len[k]) {soa.len[k] = wanted;}
    soa.s[k]       = Vec3<MyGravFloat>{(MyGravFloat)(*r.s)[0], (MyGravFloat)(*r.s)[1], (MyGravFloat)(*r.s)[2]};
    soa.mass[k]    = (MyGravFloat)*r.mass;
    soa.node_vs[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.vs)[0], (MyGravFloat)(*r.vs)[1], (MyGravFloat)(*r.vs)[2]};
    soa.N_part[k]  = *r.Npart;
    soa.hmax[k]    = (MyGravFloat)*r.hmax;
    soa.vmax[k]    = (MyGravFloat)*r.vmax;
    soa.divVmax[k] = (MyGravFloat)*r.divVmax;
    soa.maxsoft[k] = (MyGravFloat)*r.maxsoft;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    soa.gasmass[k] = (MyGravFloat)*r.gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    soa.dustmass[k] = (MyGravFloat)*r.dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {soa.stellar_lum[(size_t)k * N_RT_FREQ_BINS + b] = (MyGravFloat)r.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        soa.chimes_stellar_lum_G0[(size_t)k * CHIMES_LOCAL_UV_NBINS + b] = r.chimes_G0[b];
        soa.chimes_stellar_lum_ion[(size_t)k * CHIMES_LOCAL_UV_NBINS + b] = r.chimes_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    soa.rt_source_lum_s[k]  = Vec3<MyGravFloat>{(MyGravFloat)(*r.rt_s)[0], (MyGravFloat)(*r.rt_s)[1], (MyGravFloat)(*r.rt_s)[2]};
    soa.rt_source_lum_vs[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.rt_vs)[0], (MyGravFloat)(*r.rt_vs)[1], (MyGravFloat)(*r.rt_vs)[2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    soa.sink_lum[k] = (MyGravFloat)*r.sink_lum;
    soa.sink_lum_grad[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.sink_lum_grad)[0], (MyGravFloat)(*r.sink_lum_grad)[1], (MyGravFloat)(*r.sink_lum_grad)[2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    soa.cr_injection[k] = (MyGravFloat)*r.cr_inject;
#endif
#ifdef SINK_CALC_DISTANCES
    soa.sink_mass[k] = (MyGravFloat)*r.sink_mass;
    soa.sink_pos[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.sink_pos)[0], (MyGravFloat)(*r.sink_pos)[1], (MyGravFloat)(*r.sink_pos)[2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    soa.N_SINK[k] = *r.N_SINK;
    soa.sink_vel[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.sink_vel)[0], (MyGravFloat)(*r.sink_vel)[1], (MyGravFloat)(*r.sink_vel)[2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    soa.sink_acc[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.sink_acc)[0], (MyGravFloat)(*r.sink_acc)[1], (MyGravFloat)(*r.sink_acc)[2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    soa.MaxFeedbackVel[k] = (MyGravFloat)*r.max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {soa.tidal_tensorps[(size_t)k * 6ULL + t] = (MyGravFloat)r.tidal[t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    soa.mass_dm[k] = (MyGravFloat)*r.mass_dm;
    soa.s_dm[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.s_dm)[0], (MyGravFloat)(*r.s_dm)[1], (MyGravFloat)(*r.s_dm)[2]};
    soa.vs_dm[k] = Vec3<MyGravFloat>{(MyGravFloat)(*r.vs_dm)[0], (MyGravFloat)(*r.vs_dm)[1], (MyGravFloat)(*r.vs_dm)[2]};
#endif
    const unsigned int multiple = (*r.Npart > 1) ? (1u << BITFLAG_MULTIPLEPARTICLES) : 0u;
    soa.bitflags[k] = (soa.bitflags[k] & ~((1u << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK))
                    | multiple | ((child_types << BITFLAG_TYPEPRESENT_SHIFT) & BITFLAG_TYPEPRESENT_MASK);
    for(int t = 0; t < 6; t++) {soa.hmax_per_type[(size_t)k * 6ULL + t] = hmax_per_type[t];}

    if(!staged) {return;}
    auto &out = *staged;
    out.len = soa.len[k]; out.mass = *r.mass; out.s = *r.s; out.vs = *r.vs; out.Npart = *r.Npart;
    out.hmax = *r.hmax; out.vmax = *r.vmax; out.divVmax = *r.divVmax; out.maxsoft = *r.maxsoft;
    out.bitflags = soa.bitflags[k];
    for(int t = 0; t < 6; t++) {out.hmax_per_type[t] = hmax_per_type[t];}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    out.gasmass = *r.gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    out.dustmass = *r.dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {out.stellar_lum[b] = r.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {out.chimes_G0[b] = r.chimes_G0[b]; out.chimes_ion[b] = r.chimes_ion[b];}
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    out.rt_s = *r.rt_s; out.rt_vs = *r.rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    out.sink_lum = *r.sink_lum; out.sink_lum_grad = *r.sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    out.cr_inject = (MyFloat)*r.cr_inject;
#endif
#ifdef SINK_CALC_DISTANCES
    out.sink_mass = *r.sink_mass; out.sink_pos = *r.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    out.N_SINK = *r.N_SINK; out.sink_vel = *r.sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    out.sink_acc = *r.sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    out.max_fbvel = *r.max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {out.tidal[t] = r.tidal[t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    out.mass_dm = *r.mass_dm; out.s_dm = *r.s_dm; out.vs_dm = *r.vs_dm;
#endif
    out.excess = excess;
}

KOKKOS_INLINE_FUNCTION static void topnode_resum_device_node_(const struct gpu_gravity_tree_soa_t &soa,
                                                               const struct TopnodeResumLevelEntry *entries,
                                                               int entry_idx, int tree_base, int max_nodes,
                                                               double *excess, struct TopnodeResumStaged *out, bool mirror_only)
{
    const int k = entries[entry_idx].soa_index;
    const double nominal_len = entries[entry_idx].nominal_len;
    const double child_nominal_len = 0.5 * nominal_len;
    MyFloat mass = 0, hmax = 0, vmax = 0, divVmax = 0, maxsoft = 0;
    Vec3<MyFloat> s = {}, vs = {};
    long count_particles = 0;
    MyFloat hmax_per_type[6] = {};
    unsigned int child_types = 0;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyFloat gasmass = 0;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    MyFloat dustmass = 0;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS] = {};
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_G0[CHIMES_LOCAL_UV_NBINS] = {}, chimes_ion[CHIMES_LOCAL_UV_NBINS] = {};
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat> rt_s = {}, rt_vs = {};
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat sink_lum = 0; Vec3<MyFloat> sink_lum_grad = {};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat cr_inject = 0;
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat sink_mass = 0; Vec3<MyFloat> sink_pos = {};
#if defined(SINK_NODE_MOTION_TRACKED)
    int N_SINK = 0; Vec3<MyFloat> sink_vel = {};
#endif
#if defined(SPECIAL_POINT_MOTION)
    Vec3<MyFloat> sink_acc = {};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    MyFloat max_fbvel = 0;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal = {};
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyFloat mass_dm = 0; Vec3<MyFloat> s_dm = {}, vs_dm = {};
#endif

    moment_node_ref<MyFloat> ref = {};
    ref.mass = &mass; ref.s = &s; ref.vs = &vs; ref.Npart = &count_particles;
    ref.hmax = &hmax; ref.vmax = &vmax; ref.divVmax = &divVmax; ref.maxsoft = &maxsoft;
    ref.bitflags = NULL;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    ref.gasmass = &gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    ref.dustmass = &dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    ref.stellar_lum = stellar_lum;
#ifdef CHIMES_STELLAR_FLUXES
    ref.chimes_G0 = chimes_G0; ref.chimes_ion = chimes_ion;
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    ref.rt_s = &rt_s; ref.rt_vs = &rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    ref.sink_lum = &sink_lum; ref.sink_lum_grad = &sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    ref.cr_inject = &cr_inject;
#endif
#ifdef SINK_CALC_DISTANCES
    ref.sink_mass = &sink_mass; ref.sink_pos = &sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    ref.N_SINK = &N_SINK; ref.sink_vel = &sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    ref.sink_acc = &sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    ref.max_fbvel = &max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    ref.tidal = tidal.data;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    ref.mass_dm = &mass_dm; ref.s_dm = &s_dm; ref.vs_dm = &vs_dm;
#endif

    double node_excess = 0;
    int child = soa.nextnode[k];
    for(int j = 0; j < 8; j++) {
        const int ck = child - tree_base;
        if(child < tree_base || ck < 0 || ck >= max_nodes) {
            Kokkos::atomic_max(&out[0].status, 1); return;
        }
        const bool internal = (soa.bitflags[ck] & (1u << BITFLAG_INTERNAL_TOPLEVEL)) != 0;
        const double child_excess = internal ? excess[ck] : (double)soa.len[ck] - child_nominal_len;
        if(child_excess > node_excess) {node_excess = child_excess;}
        const moment_node_accum<MyFloat> c = topnode_child_accum_soa_(soa, ck);
        moment_accum_add_child_normalized<moment_plain_ops, MyFloat>(ref, c);
        child_types |= NODE_TYPE_PRESENCE(soa.bitflags[ck]);
        for(int t = 0; t < 6; t++) {
            const MyFloat hv = soa.hmax_per_type[(size_t)ck * 6ULL + t];
            if(hv > hmax_per_type[t]) {hmax_per_type[t] = hv;}
        }
        child = soa.sibling[ck];
    }
    moment_finalize<MyFloat>(ref, Vec3<MyFloat>{(MyFloat)soa.center[k][0],
                                                (MyFloat)soa.center[k][1],
                                                (MyFloat)soa.center[k][2]});
    const double own_excess = (double)soa.len[k] - nominal_len;
    if(own_excess > node_excess) {node_excess = own_excess;}
    excess[k] = node_excess;
    topnode_store_soa_and_stage_(soa, k, nominal_len, node_excess, ref, child_types, hmax_per_type, mirror_only ? nullptr : &out[entry_idx]);
    if(mirror_only) {treebuild_capture_root_count(out[0], k, count_particles);}
}

static int topnode_depth_and_level_(int t, int cur_level, int *height, int *level_from_root, int n)
{
    if(t < 0 || t >= n) {return -1;}
    level_from_root[t] = cur_level;
    if(height[t] >= 0) {return height[t];}
    if(TopNodes[t].Daughter < 0) {height[t] = 0; return 0;}
    int max_child = 0;
    for(int j = 0; j < 8; j++) {
        const int h = topnode_depth_and_level_(TopNodes[t].Daughter + j, cur_level + 1, height, level_from_root, n);
        if(h < 0) {return -1;}
        if(h > max_child) {max_child = h;}
    }
    height[t] = max_child + 1;
    return height[t];
}

struct TopnodeResumPool {
    void  *d_entries;
    size_t entries_cap;
    void  *d_excess;
    size_t excess_cap;
    void  *d_out;
    size_t out_cap;
    struct TopnodeResumStaged *h_staged_pin;
    size_t staged_pin_cap;
};
static TopnodeResumPool g_topnode_resum_pool = {NULL, 0, NULL, 0, NULL, 0, NULL, 0};

/* The bottom-up level schedule (entries by height, their node slots and level offsets) depends only on the
 * top-tree topology (TopNodes[].Daughter), where each top node sits in the tree (TopNodeNodeIndex), DomainLen,
 * the index base and the mirror mode. The topology and skeleton epochs cover changes to the maps. */
struct TopnodeResumSchedule {
    bool valid = false;
    bool uploaded = false;           /* d_entries holds `entries` (cleared whenever d_entries is replaced or released) */
    int ntop = 0, tree_base = 0, top_capacity = 0, root_height = 0;
    bool mirror_only = false;
    double domain_len = 0.0;
    uint64_t topology_epoch = 0, skeleton_version = 0;
    std::vector<TopnodeResumLevelEntry> entries;
    std::vector<int> node_slots, level_offsets;
};
static TopnodeResumSchedule g_topnode_resum_schedule;

static bool topnode_resum_schedule_matches_(int tree_base, int top_capacity, bool mirror_only)
{
    const TopnodeResumSchedule &c = g_topnode_resum_schedule;
    return c.valid && c.ntop == NTopnodes && c.tree_base == tree_base && c.top_capacity == top_capacity &&
           c.mirror_only == mirror_only && c.topology_epoch == gpu_peano_walk_topnodes_epoch() &&
           c.skeleton_version == force_top_tree_skeleton_version() &&
           memcmp(&c.domain_len, &DomainLen, sizeof(double)) == 0;
}

static void topnode_resum_pool_release_(void)
{
    g_topnode_resum_schedule.uploaded = false;
    if(g_topnode_resum_pool.d_out) {gizmo_gpu_free_device(g_topnode_resum_pool.d_out); g_topnode_resum_pool.d_out = NULL; g_topnode_resum_pool.out_cap = 0;}
    if(g_topnode_resum_pool.d_excess) {gizmo_gpu_free_device(g_topnode_resum_pool.d_excess); g_topnode_resum_pool.d_excess = NULL; g_topnode_resum_pool.excess_cap = 0;}
    if(g_topnode_resum_pool.d_entries) {gizmo_gpu_free_device(g_topnode_resum_pool.d_entries); g_topnode_resum_pool.d_entries = NULL; g_topnode_resum_pool.entries_cap = 0;}
    if(g_topnode_resum_pool.h_staged_pin) {gizmo_gpu_free_pinned_host(g_topnode_resum_pool.h_staged_pin); g_topnode_resum_pool.h_staged_pin = NULL; g_topnode_resum_pool.staged_pin_cap = 0;}
}

static void topnode_apply_staged_(const std::vector<int> &node_slots,
                                  const struct TopnodeResumStaged *staged, int n)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n > 4096)
#endif
    for(int i = 0; i < n; i++) {
        const int no = node_slots[(size_t)i];
        const struct TopnodeResumStaged &v = staged[i];
        if(v.len > Nodes[no].len) {Nodes[no].len = v.len;}
        Nodes[no].u.d.mass = v.mass; Nodes[no].u.d.s = v.s; Nodes[no].N_part = v.Npart;
        Nodes[no].maxsoft = v.maxsoft; Nodes[no].u.d.bitflags = v.bitflags;
        Extnodes[no].vs = v.vs; Extnodes[no].hmax = v.hmax; Extnodes[no].vmax = v.vmax;
        Extnodes[no].divVmax = v.divVmax; Extnodes[no].Flag = GlobFlag;
        for(int t = 0; t < 6; t++) {Extnodes[no].hmax_per_type[t] = v.hmax_per_type[t];}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        Nodes[no].gasmass = v.gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        Nodes[no].dustmass = v.dustmass;
#endif
#ifdef RT_USE_GRAVTREE
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {Nodes[no].stellar_lum[b] = v.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
        for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {Nodes[no].chimes_stellar_lum_G0[b] = v.chimes_G0[b]; Nodes[no].chimes_stellar_lum_ion[b] = v.chimes_ion[b];}
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        Nodes[no].rt_source_lum_s = v.rt_s; Extnodes[no].rt_source_lum_vs = v.rt_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
        Nodes[no].sink_lum = v.sink_lum; Nodes[no].sink_lum_grad = v.sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        Nodes[no].cr_injection = v.cr_inject;
#endif
#ifdef SINK_CALC_DISTANCES
        Nodes[no].sink_mass = v.sink_mass; Nodes[no].sink_pos = v.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
        Nodes[no].N_SINK = v.N_SINK; Nodes[no].sink_vel = v.sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
        Nodes[no].sink_acc = v.sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        Nodes[no].MaxFeedbackVel = v.max_fbvel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        for(int t = 0; t < 6; t++) {Nodes[no].tidal_tensorps_prevstep.data[t] = v.tidal[t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
        Nodes[no].mass_dm = v.mass_dm; Nodes[no].s_dm = v.s_dm; Extnodes[no].vs_dm = v.vs_dm;
#endif
    }
}

KOKKOS_INLINE_FUNCTION
static bool finalize_foreign_leaf(const gpu_gravity_tree_soa_t &tree, const int *nodes, const int *owners,
                                  int base, int max_nodes, int rank, int count, long long pseudo, int t)
{
    if(owners[t] == rank) {return true;}
    const int k = nodes[t] - base;
    if(k < 0 || k >= max_nodes) {return false;}
    auto flags = tree.bitflags[k] & ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
    const long long next = tree.nextnode[k];
    bool valid = true;
    if(next >= pseudo && next < pseudo + count) {
        if(tree.mass[k] <= 0 && tree.N_part[k] == 0) {tree.nextnode[k] = tree.sibling[k];}
#ifndef SUBFIND
        else if(tree.mass[k] > 0 && tree.N_part[k] > 0 && (flags & (1u << BITFLAG_MULTIPLEPARTICLES))) {
            flags |= 1u << BITFLAG_SUBTREE_NOT_IMPORTED;
        }
#endif
        else {valid = false;}
    }
    tree.bitflags[k] = flags;
    return valid;
}

static void report_invalid_foreign_leaf(int leaf)
{
    printf("LET finalize: rank %d could not validate foreign topleaf %d (owner %d, node %d)\n",
           ThisTask, leaf, DomainTask[leaf], DomainNodeIndex[leaf]);
}

int gpu_let_finalize_device_topleaves();

/* 0: complete, 1: unsupported/OOM before launch, 2: LET finalization failure,
 * -1: launched-device failure. Only a live AoS can use the pre-launch fallback. */

static int gpu_topnode_moment_resum_device(long *root_count, bool finalize)
{
#if !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_CUDA)
    (void) root_count;
    (void) finalize;
    return 1;
#else
    if(NTopnodes <= 0 || NTask <= 1 || gizmo_gpu_is_host_backend()) {return 1;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->s || !soa->mass || !soa->node_vs || !soa->N_part
       || !soa->hmax || !soa->vmax || !soa->divVmax || !soa->maxsoft || !soa->bitflags
       || !soa->nextnode || !soa->sibling || !soa->hmax_per_type || !TopNodes || !TopNodeNodeIndex) {return 1;}
    if(soa->hmax_per_type_cap < MaxNodes || gpu_gravity_tree_capacity() < MaxNodes) {return 1;}
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    if(!soa->gasmass) {return 1;}
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    if(!soa->dustmass) {return 1;}
#endif
#ifdef RT_USE_GRAVTREE
    if(!soa->stellar_lum
#ifdef CHIMES_STELLAR_FLUXES
       || !soa->chimes_stellar_lum_G0 || !soa->chimes_stellar_lum_ion
#endif
    ) {return 1;}
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    if(!soa->rt_source_lum_s || !soa->rt_source_lum_vs) {return 1;}
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(!soa->sink_lum || !soa->sink_lum_grad) {return 1;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    if(!soa->cr_injection) {return 1;}
#endif
#ifdef SINK_CALC_DISTANCES
    if(!soa->sink_mass || !soa->sink_pos) {return 1;}
#if defined(SINK_NODE_MOTION_TRACKED)
    if(!soa->N_SINK || !soa->sink_vel) {return 1;}
#endif
#if defined(SPECIAL_POINT_MOTION)
    if(!soa->sink_acc) {return 1;}
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    if(!soa->MaxFeedbackVel) {return 1;}
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    if(!soa->tidal_tensorps) {return 1;}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(!soa->mass_dm || !soa->s_dm || !soa->vs_dm) {return 1;}
#endif
    const int tree_base = All.TreeNodeIndexBase;
    const int max_nodes = MaxNodes;
    const bool mirror_only = gpu_gravity_tree_host_aos_stale();
    const int top_capacity = mirror_only ? NTopnodes : max_nodes;
    TopnodeResumSchedule &sched = g_topnode_resum_schedule;
    if(!topnode_resum_schedule_matches_(tree_base, top_capacity, mirror_only)) try {
        sched.valid = false;
        sched.uploaded = false;
        std::vector<TopnodeResumLevelEntry> &entries = sched.entries;
        std::vector<int> &node_slots = sched.node_slots;
        std::vector<int> &level_offsets = sched.level_offsets;
        entries.clear(); node_slots.clear();
        int root_height = 0;
        std::vector<int> height((size_t)NTopnodes, -1);
        std::vector<int> level_from_root((size_t)NTopnodes, 0);
        root_height = topnode_depth_and_level_(0, 0, height.data(), level_from_root.data(), NTopnodes);
        if(root_height <= 0) {
            if(root_height < 0) {return 1;}
            return finalize && gpu_let_finalize_device_topleaves() ? 2 : 0;
        }
        entries.reserve((size_t)NTopnodes);
        node_slots.reserve((size_t)NTopnodes);
        level_offsets.assign((size_t)root_height + 2, 0);
        for(int h = 1; h <= root_height; h++) {
            for(int t = 0; t < NTopnodes; t++) if(height[(size_t)t] == h) {
                const int no = TopNodeNodeIndex[t];
                if(no < tree_base || no >= tree_base + top_capacity) {return 1;}
                TopnodeResumLevelEntry e = {no - tree_base, DomainLen};
                const int lvl = level_from_root[(size_t)t];
                for(int q = 0; q < lvl; q++) {e.nominal_len *= 0.5;}
                entries.push_back(e); node_slots.push_back(no);
            }
            level_offsets[(size_t)h + 1] = (int)entries.size();
        }
        sched.topology_epoch = gpu_peano_walk_topnodes_epoch();
        sched.skeleton_version = force_top_tree_skeleton_version();
        sched.ntop = NTopnodes; sched.tree_base = tree_base; sched.top_capacity = top_capacity;
        sched.mirror_only = mirror_only; sched.domain_len = DomainLen; sched.root_height = root_height;
        sched.valid = true;
    } catch(const std::bad_alloc &) {
        sched.valid = false;
        return 1;
    }
    const std::vector<TopnodeResumLevelEntry> &entries = sched.entries;
    const std::vector<int> &node_slots = sched.node_slots;
    const std::vector<int> &level_offsets = sched.level_offsets;
    const int root_height = sched.root_height;
    if(entries.empty()) {return 0;}
    const size_t nent = entries.size();
    const size_t need_entries = nent * sizeof(TopnodeResumLevelEntry);
    const size_t need_excess = (size_t)top_capacity * sizeof(double);
    const size_t need_out = (mirror_only ? 1 : nent) * sizeof(TopnodeResumStaged);
    bool launched = false;
    try {
        if(g_topnode_resum_pool.entries_cap < need_entries) {
            sched.uploaded = false;
            void *p = gizmo_gpu_alloc_device(need_entries, "topnode_resum_entries");
            if(!p) {return 1;}
            if(g_topnode_resum_pool.d_entries) {gizmo_gpu_free_device(g_topnode_resum_pool.d_entries);}
            g_topnode_resum_pool.d_entries = p; g_topnode_resum_pool.entries_cap = need_entries;
        }
        if(g_topnode_resum_pool.excess_cap < need_excess) {
            void *p = gizmo_gpu_alloc_device(need_excess, "topnode_resum_excess");
            if(!p) {return 1;}
            if(g_topnode_resum_pool.d_excess) {gizmo_gpu_free_device(g_topnode_resum_pool.d_excess);}
            g_topnode_resum_pool.d_excess = p; g_topnode_resum_pool.excess_cap = need_excess;
        }
        if(g_topnode_resum_pool.out_cap < need_out) {
            void *p = gizmo_gpu_alloc_device(need_out, "topnode_resum_staged");
            if(!p) {return 1;}
            if(g_topnode_resum_pool.d_out) {gizmo_gpu_free_device(g_topnode_resum_pool.d_out);}
            g_topnode_resum_pool.d_out = p; g_topnode_resum_pool.out_cap = need_out;
        }
        if(g_topnode_resum_pool.staged_pin_cap < need_out) {
            struct TopnodeResumStaged *p = (struct TopnodeResumStaged *)gizmo_gpu_alloc_pinned_host(need_out, "topnode_resum_staged_pin");
            if(!p) {return 1;}
            if(g_topnode_resum_pool.h_staged_pin) {gizmo_gpu_free_pinned_host(g_topnode_resum_pool.h_staged_pin);}
            g_topnode_resum_pool.h_staged_pin = p; g_topnode_resum_pool.staged_pin_cap = need_out;
        }
        void *d_entries = g_topnode_resum_pool.d_entries;
        void *d_excess  = g_topnode_resum_pool.d_excess;
        void *d_out     = g_topnode_resum_pool.d_out;
        if(!sched.uploaded) {
            if(!gizmo_gpu_copy_to_device_staged(d_entries, entries.data(), need_entries)) {return 1;}
            sched.uploaded = true;
        }
        const int *leaf_nodes = gpu_peano_walk_domain_node_index(), *owners = gpu_peano_walk_domain_task();
        if(finalize && (!leaf_nodes || !owners)) {return 2;}
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const struct gpu_gravity_tree_soa_t soa_v = *soa;
        using ExSp = Kokkos::DefaultExecutionSpace;
        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        ExSp ex;   // Default queue, shared with the deferred pseudo scatter.
        auto *out = static_cast<TopnodeResumStaged *>(d_out);
        auto *host = g_topnode_resum_pool.h_staged_pin;
        host[0] = {};
        Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> d_zero((unsigned char *)out, sizeof(*out));
        Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> h_zero((const unsigned char *)host, sizeof(*host));
        launched = true;
        Kokkos::deep_copy(ex, d_zero, h_zero);
        if(finalize) {
            const int rank = ThisTask, leaves = NTopleaves;
            const long long pseudo_base = (long long)tree_base + max_nodes + MaxForeignNodes;
            Kokkos::parallel_for("let_finalize_device_topleaves", Kokkos::RangePolicy<ExSp>(ex, 0, leaves),
                KOKKOS_LAMBDA(int t) {
                    if(!finalize_foreign_leaf(soa_v, leaf_nodes, owners, tree_base, max_nodes, rank, leaves, pseudo_base, t)) {
                        Kokkos::atomic_max(&out[0].status, INT_MAX - t);
                    }
                });
            if(GizmoGpuEvent::error_pending()) {
                ex.fence("let_finalize_device_topleaves");
                (void) gizmo_gpu_check_last_error("let_finalize_device_topleaves", leaves);
                return 2;
            }
        }
        /* Bottom-up by height from leaves: h=1 (parents of topleaves) up to h=root_height (root). */
        for(int h = 1; h <= root_height; h++) {
            const int first = level_offsets[(size_t)h], last = level_offsets[(size_t)h + 1];
            if(last <= first) {continue;}
            Kokkos::parallel_for("topnode_resum_level", Kokkos::RangePolicy<ExSp>(ex, first, last), KOKKOS_LAMBDA(int i) {
                if(finalize && Kokkos::atomic_load(&out[0].status) > 1) {return;}
                topnode_resum_device_node_(soa_v, (const TopnodeResumLevelEntry *)d_entries, i,
                                           tree_base, top_capacity, (double *)d_excess, out, mirror_only);
            });
        }
        Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> h_out((unsigned char *)g_topnode_resum_pool.h_staged_pin, need_out);
        Kokkos::View<const unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> d_out_v((const unsigned char *)d_out, need_out);
        Kokkos::deep_copy(ex, h_out, d_out_v);
        ex.fence("topnode_resum_levels");
        if(gizmo_gpu_check_last_error("topnode_resum_levels", (int)nent) != 0) {throw std::runtime_error("topnode resum kernel failed");}
        if(finalize && host[0].status > 1) {
            report_invalid_foreign_leaf(INT_MAX - host[0].status);
            return 2;
        }
        if(host[0].status) {throw std::runtime_error("topnode resum invalid device topology");}
        if(root_count && mirror_only) {*root_count = host[0].Npart;}
        if(!mirror_only) {topnode_apply_staged_(node_slots, g_topnode_resum_pool.h_staged_pin, (int)nent);}
        return 0;
    } catch(...) {
        try {Kokkos::fence("topnode_resum_recover");} catch(...) {}
        return launched ? -1 : 1;
    }
#endif
}

int gpu_pseudo_publication_drain()
{
    try {Kokkos::DefaultExecutionSpace().fence("pseudo_publication");}
    catch(...) {
        try {Kokkos::DefaultExecutionSpace().fence("pseudo_publication_recover");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7713, "Pseudo publication recovery fence failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return 1;
    }
    return gizmo_gpu_check_last_error("pseudo_foreign_scatter", NTopleaves) != 0;
}

extern "C" int gpu_topnode_moment_resum(long *root_count, bool finalize)
{
    if(NTask <= 1 || NTopnodes <= 0) {return 0;}
    gpu_tree_note_local_static_mutation();
    const int device_status = gpu_topnode_moment_resum_device(root_count, finalize);
    if(device_status == 2) {return 2;}
    if(device_status == 0) {return 0;}
    if(device_status < 0 || gpu_gravity_tree_host_aos_stale()) {return 1;}
    return gpu_topnode_moment_resum_aos_();
}

/* ===================================================================== */
/* gpu_mirror_publish_imported_batch                                     */
/*                                                                       */
/* Publish a contiguous L1-resident batch of `n` decoded imported        */
/* records starting at absolute node index `no_first`, streaming one SoA */
/* array at a time so host->HBM writes coalesce into full cache-line     */
/* write-combining bursts instead of interleaving 20+ disjoint streams   */
/* per node.                                                             */
/* ===================================================================== */
static KOKKOS_INLINE_FUNCTION void mirror_put_imported_node(const struct gpu_gravity_tree_soa_t *m, int no,
                                                            const struct LETNodeWire *rec,
                                                            int tree_base, int max_nodes);

extern "C" void gpu_mirror_publish_imported_batch(struct gpu_gravity_tree_soa_t *m, int no_first,
                                                  const struct LETNodeWire *recs, int n)
{
    if(!m || !recs || n <= 0) {return;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        const int tree_base = All.TreeNodeIndexBase;
        const int max_nodes = MaxNodes;
        struct LETNodeWire *d_recs = (struct LETNodeWire *) gizmo_gpu_alloc_device((size_t) n * sizeof(struct LETNodeWire), "let_pub_batch");
        if(d_recs && gizmo_gpu_copy_to_device_staged(d_recs, recs, (size_t) n * sizeof(struct LETNodeWire))) {
            const struct gpu_gravity_tree_soa_t mv = *m;
            try {
                Kokkos::parallel_for("gpu_mirror_publish_imported_batch", n, KOKKOS_LAMBDA(int q) {
                    struct gpu_gravity_tree_soa_t ml = mv;
                    mirror_put_imported_node(&ml, no_first + q, &d_recs[q], tree_base, max_nodes);
                });
                Kokkos::fence("gpu_mirror_publish_imported_batch");
            } catch(...) {}
        }
        if(d_recs) {gizmo_gpu_free_device(d_recs);}
        return;
    }
    gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN | GIZMO_TREE_S3_PF_NEXTNODE);
    gpu_tree_note_nextnode_mutation();
    const long k0 = (long)(no_first - All.TreeNodeIndexBase);
    const int fs0 = no_first - (All.TreeNodeIndexBase + MaxNodes);

    for(int q = 0; q < n; q++) {m->center[k0 + q] = recs[q].node.center;}
    for(int q = 0; q < n; q++) {m->len[k0 + q]    = recs[q].node.len;}
    GIZMO_TREE_MIRROR_PUT_MOMENTS_WITH(for(int q = 0; q < n; q++), k0 + q, recs[q].node, recs[q].extnode);
    if(m->node_ti) {for(int q = 0; q < n; q++) {m->node_ti[k0 + q] = recs[q].node.Ti_current;}}
    for(int q = 0; q < n; q++) {m->bitflags[k0 + q] = recs[q].node.u.d.bitflags;}
    for(int q = 0; q < n; q++) {m->sibling[k0 + q]  = recs[q].node.u.d.sibling;}
    for(int q = 0; q < n; q++) {m->nextnode[k0 + q] = recs[q].node.u.d.nextnode;}
    for(int q = 0; q < n; q++) {m->father[k0 + q]   = recs[q].node.u.d.father;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_tag[fs0 + q]  = recs[q].leaf_tag;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_type[fs0 + q] = recs[q].leaf_type;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_zeta[fs0 + q] = recs[q].leaf_ags_zeta;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_soft[fs0 + q] = recs[q].leaf_force_softening;}
}

/* One imported node into its mirror slot (k = no - tree_base) and identity slot (no - (tree_base + max_nodes)); the host install
   (gpu_mirror_publish_imported_node) and the device install (gpu_let_install_blocks) both write through this. */
static KOKKOS_INLINE_FUNCTION void mirror_put_imported_parts(const struct gpu_gravity_tree_soa_t *m, int no,
                                                            const struct NODE &n, const struct extNODE &e,
                                                            int leaf_tag, int leaf_type, MyFloat leaf_zeta, MyFloat leaf_soft,
                                                            int tree_base, int max_nodes)
{
    const long k = no - tree_base;   /* SoA index = MaxNodes + foreign slot */
    m->center[k] = n.center;
    m->len[k]    = n.len;
    tree_mirror_put_moments(m, k, n, e);
    if(m->node_ti) {m->node_ti[k] = n.Ti_current;}
    m->bitflags[k] = n.u.d.bitflags;
    m->sibling[k]  = n.u.d.sibling;
    m->nextnode[k] = n.u.d.nextnode;
    m->father[k]   = n.u.d.father;
    /* the identity mirror is indexed by the foreign slot, not by the SoA index */
    const int foreign_slot = no - (tree_base + max_nodes);
    m->foreign_leaf_tag[foreign_slot]  = leaf_tag;
    m->foreign_leaf_type[foreign_slot] = leaf_type;
    m->foreign_leaf_zeta[foreign_slot] = leaf_zeta;
    m->foreign_leaf_soft[foreign_slot] = leaf_soft;
}

static KOKKOS_INLINE_FUNCTION void mirror_put_imported_node(const struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec,
                                                           int tree_base, int max_nodes)
{
    mirror_put_imported_parts(m, no, rec->node, rec->extnode, rec->leaf_tag, rec->leaf_type,
                              rec->leaf_ags_zeta, rec->leaf_force_softening, tree_base, max_nodes);
}

/* Complete host image used only when a legacy host reader requests the lazy
 * foreign range.  The mirror is authoritative for every field consumed by
 * the gravity readers; fields absent from the wire/mirror are intentionally
 * zero, matching LETNodeWire's install image. */
static KOKKOS_INLINE_FUNCTION void mirror_get_imported_parts(const struct gpu_gravity_tree_soa_t *m, long k, int fs,
                                                             struct NODE &n, struct extNODE &e,
                                                             int &tag, int &type, MyFloat &zeta, MyFloat &soft)
{
    memset(&n, 0, sizeof(struct NODE));
    memset(&e, 0, sizeof(struct extNODE));
    n.center = m->center[k]; n.len = m->len[k];
    n.u.d.s = Vec3<MyFloat>{(MyFloat)m->s[k][0], (MyFloat)m->s[k][1], (MyFloat)m->s[k][2]};
    n.u.d.mass = (MyFloat)m->mass[k]; n.u.d.bitflags = m->bitflags[k];
    n.u.d.sibling = m->sibling[k]; n.u.d.nextnode = m->nextnode[k]; n.u.d.father = m->father[k];
    n.Ti_current = m->node_ti[k]; n.N_part = m->N_part[k]; n.maxsoft = (MyFloat)m->maxsoft[k];
    e.vs = Vec3<MyFloat>{(MyFloat)m->node_vs[k][0], (MyFloat)m->node_vs[k][1], (MyFloat)m->node_vs[k][2]};
    e.vmax = (MyFloat)m->vmax[k]; e.hmax = (MyFloat)m->hmax[k]; e.divVmax = (MyFloat)m->divVmax[k];
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    n.gasmass = (MyFloat)m->gasmass[k];
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    n.dustmass = (MyFloat)m->dustmass[k];
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {n.stellar_lum[b] = (MyFloat)m->stellar_lum[k * N_RT_FREQ_BINS + b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        n.chimes_stellar_lum_G0[b] = m->chimes_stellar_lum_G0[k * CHIMES_LOCAL_UV_NBINS + b];
        n.chimes_stellar_lum_ion[b] = m->chimes_stellar_lum_ion[k * CHIMES_LOCAL_UV_NBINS + b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    n.rt_source_lum_s = Vec3<MyFloat>{(MyFloat)m->rt_source_lum_s[k][0], (MyFloat)m->rt_source_lum_s[k][1], (MyFloat)m->rt_source_lum_s[k][2]};
    e.rt_source_lum_vs = Vec3<MyFloat>{(MyFloat)m->rt_source_lum_vs[k][0], (MyFloat)m->rt_source_lum_vs[k][1], (MyFloat)m->rt_source_lum_vs[k][2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    n.sink_lum = (MyFloat)m->sink_lum[k];
    n.sink_lum_grad = Vec3<MyFloat>{(MyFloat)m->sink_lum_grad[k][0], (MyFloat)m->sink_lum_grad[k][1], (MyFloat)m->sink_lum_grad[k][2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    n.cr_injection = (MyFloat)m->cr_injection[k];
#endif
#ifdef SINK_CALC_DISTANCES
    n.sink_mass = (MyFloat)m->sink_mass[k]; n.sink_pos = Vec3<MyFloat>{(MyFloat)m->sink_pos[k][0], (MyFloat)m->sink_pos[k][1], (MyFloat)m->sink_pos[k][2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    n.sink_vel = Vec3<MyFloat>{(MyFloat)m->sink_vel[k][0], (MyFloat)m->sink_vel[k][1], (MyFloat)m->sink_vel[k][2]};
    n.N_SINK = m->N_SINK[k];
#endif
#if defined(SPECIAL_POINT_MOTION)
    n.sink_acc = Vec3<MyFloat>{(MyFloat)m->sink_acc[k][0], (MyFloat)m->sink_acc[k][1], (MyFloat)m->sink_acc[k][2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    n.MaxFeedbackVel = (MyFloat)m->MaxFeedbackVel[k];
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {n.tidal_tensorps_prevstep.data[t] = (MyFloat)m->tidal_tensorps[k * 6 + t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    n.mass_dm = (MyFloat)m->mass_dm[k];
    n.s_dm = Vec3<MyFloat>{(MyFloat)m->s_dm[k][0], (MyFloat)m->s_dm[k][1], (MyFloat)m->s_dm[k][2]};
    e.vs_dm = Vec3<MyFloat>{(MyFloat)m->vs_dm[k][0], (MyFloat)m->vs_dm[k][1], (MyFloat)m->vs_dm[k][2]};
#endif
    tag = m->foreign_leaf_tag[fs]; type = m->foreign_leaf_type[fs];
    zeta = m->foreign_leaf_zeta[fs]; soft = m->foreign_leaf_soft[fs];
}

/* Adapt the shared wire codec to per-field destinations. Keep the inputs
 * used by compact-leaf reconstruction in wire precision until reconstruction
 * finishes, including when the mirror stores reduced-precision moments. */
template<class T, class U>
static KOKKOS_INLINE_FUNCTION void let_install_store(U &out, const T &value)
{
    out = static_cast<U>(value);
}
template<class T, class U>
static KOKKOS_INLINE_FUNCTION void let_install_store(Vec3<U> &out, const Vec3<T> &value)
{
    for(int d = 0; d < 3; ++d) {out[d] = static_cast<U>(value[d]);}
}
template<class T, class U>
struct LetInstallField {
    T *aos;
    U *soa;
    KOKKOS_INLINE_FUNCTION void set(const T &value) const
    {
        if(aos) {*aos = value;}
        if(soa) {let_install_store(*soa, value);}
    }
};

template<class T, class U, int N>
struct LetInstallArray {
    T *aos;
    U *soa;
    KOKKOS_INLINE_FUNCTION LetInstallField<T, U> operator[](int i) const
    {
        return {aos ? aos + i : nullptr, soa + i};
    }
};

#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
struct LetInstallTidal {
    SymmetricTensor2<MyFloat> *aos;
    MyGravFloat *soa;
    KOKKOS_INLINE_FUNCTION void set(const SymmetricTensor2<MyFloat> &value) const
    {
        if(aos) {*aos = value;}
        for(int i = 0; i < 6; ++i) {soa[i] = static_cast<MyGravFloat>(value.data[i]);}
    }
};
#endif

struct LetInstallAssign : let_leaf_assign {
    using let_leaf_assign::apply;
    template<class T, class U>
    KOKKOS_INLINE_FUNCTION void apply(const LetInstallField<T, U> &field, const T &value) {field.set(value);}
};

struct LetInstallReader : let_wire_reader {
    using let_wire_reader::field;
    template<class T, class U>
    KOKKOS_INLINE_FUNCTION void field(LetInstallField<T, U> out)
    {
        T value;
        let_wire_reader::field(value);
        if(!bad) {out.set(value);}
    }
    template<class T, class U, int N>
    KOKKOS_INLINE_FUNCTION void field(LetInstallArray<T, U, N> &out)
    {
        for(int i = 0; i < N; ++i) {field(out[i]);}
    }
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    KOKKOS_INLINE_FUNCTION void field(LetInstallTidal &out)
    {
        SymmetricTensor2<MyFloat> value;
        let_wire_reader::field(value);
        if(!bad) {out.set(value);}
    }
#endif
};

struct LetInstallIdentity {
    int remote_id, leaf_tag, leaf_type;
    MyFloat leaf_ags_zeta, leaf_force_softening;
#ifdef LET_FOREIGN_LEAF_IDS
    MyIDType leaf_id;
#endif
};

struct LetInstallRecord : LetInstallIdentity {
    struct {
        Vec3<MyFloat> center;
        LetInstallField<MyFloat, MyFloat> len;
        struct {
            struct {
                Vec3<MyFloat> s;
                MyFloat mass;
                LetInstallField<unsigned int, unsigned int> bitflags;
                int sibling, nextnode;
            } d;
        } u;
        LetInstallField<integertime, integertime> Ti_current;
        LetInstallField<long, long> N_part;
        LetInstallField<MyFloat, MyGravFloat> maxsoft;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        LetInstallField<MyFloat, MyGravFloat> gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        LetInstallField<MyFloat, MyGravFloat> dustmass;
#endif
#ifdef RT_USE_GRAVTREE
        MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
        LetInstallArray<double, double, CHIMES_LOCAL_UV_NBINS> chimes_stellar_lum_G0, chimes_stellar_lum_ion;
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> rt_source_lum_s;
#endif
#ifdef SINK_PHOTONMOMENTUM
        LetInstallField<MyFloat, MyGravFloat> sink_lum;
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        LetInstallField<MyFloat, MyGravFloat> cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
        LetInstallField<MyFloat, MyGravFloat> sink_mass;
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> sink_pos;
#ifdef SINK_NODE_MOTION_TRACKED
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> sink_vel;
#endif
#ifdef SPECIAL_POINT_MOTION
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> sink_acc;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        LetInstallField<int, int> N_SINK;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        LetInstallField<MyFloat, MyGravFloat> MaxFeedbackVel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        LetInstallTidal tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> s_dm;
        LetInstallField<MyFloat, MyGravFloat> mass_dm;
#endif
    } node;
    struct {
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> rt_source_lum_vs;
#endif
#ifdef DM_SCALARFIELD_SCREENING
        LetInstallField<Vec3<MyFloat>, Vec3<MyGravFloat>> vs_dm;
#endif
        Vec3<MyFloat> vs;
        LetInstallField<MyFloat, MyGravFloat> vmax;
    } extnode;
};

/* Decode through the shared wire field order and compact-leaf rules. Failed
 * records are fatal to the exchange and their slots are never published. */
static KOKKOS_INLINE_FUNCTION bool let_install_decode(int kind, LetInstallReader &rd, integertime ti,
    const gpu_gravity_tree_soa_t &m, int k, int fs, NODE *n, extNODE *e,
    int lo, int hi, int exit_to, int slot_base, LetInstallIdentity &identity)
{
    if(n) {memset(n, 0, sizeof(*n));}
    if(e) {memset(e, 0, sizeof(*e));}
#define LET_INSTALL_FIELD(a, field, mirror) {a ? &a->field : nullptr, m.mirror ? m.mirror + k : nullptr}
#define LET_INSTALL_ARRAY(field, width) {n ? n->field : nullptr, m.field + size_t(k) * (width)}
    LetInstallRecord w = {{}, {
        {}, LET_INSTALL_FIELD(n, len, len), {{ {}, 0, LET_INSTALL_FIELD(n, u.d.bitflags, bitflags), 0, 0 }},
        LET_INSTALL_FIELD(n, Ti_current, node_ti), LET_INSTALL_FIELD(n, N_part, N_part), LET_INSTALL_FIELD(n, maxsoft, maxsoft),
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        LET_INSTALL_FIELD(n, gasmass, gasmass),
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        LET_INSTALL_FIELD(n, dustmass, dustmass),
#endif
#ifdef RT_USE_GRAVTREE
        {},
#ifdef CHIMES_STELLAR_FLUXES
        LET_INSTALL_ARRAY(chimes_stellar_lum_G0, CHIMES_LOCAL_UV_NBINS),
        LET_INSTALL_ARRAY(chimes_stellar_lum_ion, CHIMES_LOCAL_UV_NBINS),
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        LET_INSTALL_FIELD(n, rt_source_lum_s, rt_source_lum_s),
#endif
#ifdef SINK_PHOTONMOMENTUM
        LET_INSTALL_FIELD(n, sink_lum, sink_lum), LET_INSTALL_FIELD(n, sink_lum_grad, sink_lum_grad),
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        LET_INSTALL_FIELD(n, cr_injection, cr_injection),
#endif
#ifdef SINK_CALC_DISTANCES
        LET_INSTALL_FIELD(n, sink_mass, sink_mass), LET_INSTALL_FIELD(n, sink_pos, sink_pos),
#ifdef SINK_NODE_MOTION_TRACKED
        LET_INSTALL_FIELD(n, sink_vel, sink_vel),
#endif
#ifdef SPECIAL_POINT_MOTION
        LET_INSTALL_FIELD(n, sink_acc, sink_acc),
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        LET_INSTALL_FIELD(n, N_SINK, N_SINK),
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        LET_INSTALL_FIELD(n, MaxFeedbackVel, MaxFeedbackVel),
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        {n ? &n->tidal_tensorps_prevstep : nullptr, m.tidal_tensorps + size_t(k) * 6},
#endif
#ifdef DM_SCALARFIELD_SCREENING
        LET_INSTALL_FIELD(n, s_dm, s_dm), LET_INSTALL_FIELD(n, mass_dm, mass_dm),
#endif
    }, {
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        LET_INSTALL_FIELD(e, rt_source_lum_vs, rt_source_lum_vs),
#endif
#ifdef DM_SCALARFIELD_SCREENING
        LET_INSTALL_FIELD(e, vs_dm, vs_dm),
#endif
        {}, LET_INSTALL_FIELD(e, vmax, vmax),
    }};
#undef LET_INSTALL_ARRAY
#undef LET_INSTALL_FIELD

    let_wire_fields(rd, w, kind);
    if(rd.bad) {return false;}
    if(let_wire_kind_is_leaf(kind)) {
        w.remote_id = -1;
        LetInstallAssign set;
        let_leaf_derived_fields(set, w, ti);
        if(kind == LET_WIRE_KIND_LEAF_PLAIN) {let_leaf_plain_extra_fields(set, w);}
        else if(kind == LET_WIRE_KIND_LEAF_RT) {
            const Vec3<MyFloat> raw_v = w.extnode.vs;
            let_leaf_rt_derived_fields(set, w, raw_v);
        }
    } else if(kind == LET_WIRE_KIND_NODE_COMPACT) {
        LetInstallAssign set;
        let_node_compact_zero_fields(set, w);
    }

    auto &links = w.node.u.d;
    const int sib = links.sibling, next = links.nextnode;
    if((sib != LET_WIRE_EXIT && (sib < lo || sib >= hi)) ||
       (next != LET_WIRE_EXIT && (next < lo || next >= hi))) {return false;}
    links.sibling = sib == LET_WIRE_EXIT ? exit_to : slot_base + sib;
    links.nextnode = next == LET_WIRE_EXIT ? exit_to : slot_base + next;
    m.center[k] = w.node.center;
    m.sibling[k] = links.sibling;
    m.nextnode[k] = links.nextnode;
    m.father[k] = -1;
    let_install_store(m.s[k], links.s);
    let_install_store(m.mass[k], links.mass);
    let_install_store(m.node_vs[k], w.extnode.vs);
    m.hmax[k] = 0;
    m.divVmax[k] = 0;
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; ++b) {
        let_install_store(m.stellar_lum[size_t(k) * N_RT_FREQ_BINS + b], w.node.stellar_lum[b]);
        if(n) {n->stellar_lum[b] = w.node.stellar_lum[b];}
    }
#endif
    if(n) {
        n->center = w.node.center;
        n->u.d.s = links.s;
        n->u.d.mass = links.mass;
        n->u.d.sibling = links.sibling;
        n->u.d.nextnode = links.nextnode;
        n->u.d.father = -1;
    }
    if(e) {e->vs = w.extnode.vs;}
    m.foreign_leaf_tag[fs] = w.leaf_tag;
    m.foreign_leaf_type[fs] = w.leaf_type;
    m.foreign_leaf_zeta[fs] = w.leaf_ags_zeta;
    m.foreign_leaf_soft[fs] = w.leaf_force_softening;
    identity = w;
    return true;
}

extern "C" void gpu_mirror_publish_imported_node(struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec)
{
    if(!m || !rec) {return;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        gpu_mirror_publish_imported_batch(m, no, rec, 1);
        return;
    }
    gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN | GIZMO_TREE_S3_PF_NEXTNODE);
    gpu_tree_note_nextnode_mutation();
    mirror_put_imported_node(m, no, rec, All.TreeNodeIndexBase, MaxNodes);
}

static KOKKOS_INLINE_FUNCTION int remap_walk_link(int v, const int *keys, const int *vals, int count)
{
    if(v < keys[0] || v > keys[count - 1]) {return v;}
    if(count <= 8) {
        for(int k = 0; k < count; k++) {if(keys[k] == v) {return vals[k];}}
        return v;
    }
    int lo = 0, hi = count - 1;
    while(lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if(keys[mid] == v) {return vals[mid];}
        if(keys[mid] < v) {lo = mid + 1;}
        else {hi = mid - 1;}
    }
    return v;
}

extern "C" int gpu_tree_remap_walk_pointers(const int *keys, const int *vals, int npairs,
                                          int part_scan_end, int pseudo_base, int n_pseudo,
                                          int n_local, int n_foreign, int max_nodes,
                                          const int *slot_indices, const int *slot_next_vals, int nslots)
{
    auto *soa = gpu_gravity_tree_soa();
    const int cap = gpu_gravity_tree_capacity();
    if(!gpu_domain_device_storage_active() || !force_tree_global_topology_valid() ||
       !soa || !Nextnode || soa->nextnode_aux != Nextnode || !soa->nextnode || !soa->sibling ||
       part_scan_end > pseudo_base || n_pseudo > soa->nextnode_aux_size - pseudo_base ||
       n_local > cap || (n_foreign > 0 && n_foreign > cap - max_nodes)) {return 0;}

    /* Locally owned pseudo slots need not have initialized links. Apply the
     * host repair's ownership test with the current device mirror. */
    const int *owners = nullptr;
    if(npairs > 0 && n_pseudo > 0) {
        if(!DomainTask || gpu_peano_walk_acquire() != 0) {return 0;}
        owners = gpu_peano_walk_domain_task();
        if(!owners) {return 0;}
    }

    int *lists = static_cast<int *>(gizmo_gpu_alloc_device(2 * (size_t)(npairs + nslots) * sizeof(int),
                                                         "tree_remap_slots"));
    if(!lists) {return 0;}
    int *d_vals = lists + npairs;
    int *d_slots = d_vals + npairs;
    int *d_next = d_slots + nslots;
    const gizmo_gpu_copy_region regions[] = {
        {d_slots, slot_indices, (size_t)nslots * sizeof(int)},
        {d_next, slot_next_vals, (size_t)nslots * sizeof(int)},
        {lists, keys, (size_t)npairs * sizeof(int)},
        {d_vals, vals, (size_t)npairs * sizeof(int)}
    };
    if(!gizmo_gpu_copy_to_device_staged_batch(regions, npairs > 0 ? 4 : 2)) {
        gizmo_gpu_free_device(lists);
        return 0;
    }

    int *const next = Nextnode;
    int *const node_next = soa->nextnode;
    int *const node_sibling = soa->sibling;
    int *const suns_backup = soa->suns_backup;
    const int suns_cap = soa->suns_backup_cap;
    NODE *const local_aos = gpu_gravity_tree_host_aos_stale() ? nullptr : Nodes_base;
    NODE *const foreign_aos = let_foreign_aos_is_lazy() ? nullptr : Nodes_base;
    const int me = ThisTask;
    using Exec = Kokkos::DefaultExecutionSpace;
    const Exec exec;
    /* Invalidate cache generations before mutating device launches so a faulted kernel
     * can never leave a stale warm stamp over partially rewritten tree links. */
    if(n_foreign > 0 && npairs > 0) {gpu_tree_note_foreign_mutation();}
    if(npairs > 0 || nslots > 0) {
        gpu_tree_note_local_static_mutation();
        gpu_tree_note_nextnode_mutation_device();
    }
    try {
        if(npairs > 0) {
            const int64_t node_begin = (int64_t)part_scan_end + n_pseudo;
            Kokkos::parallel_for("tree_remap_walk_links",
                Kokkos::RangePolicy<Exec, Kokkos::IndexType<int64_t>>(exec, 0, node_begin + n_local + n_foreign),
                KOKKOS_LAMBDA(int64_t i) {
                    if(i < node_begin) {
                        int k = (int)i;
                        if(k >= part_scan_end) {
                            const int leaf = k - part_scan_end;
                            if(owners[leaf] == me) {return;}
                            k = pseudo_base + leaf;
                        }
                        const int old = next[k];
                        const int mapped = remap_walk_link(old, lists, d_vals, npairs);
                        if(mapped != old) {next[k] = mapped;}
                    } else {
                        const int j = (int)(i - node_begin);
                        const bool local = j < n_local;
                        const int k = local ? j : max_nodes + (j - n_local);
                        auto *aos = local ? local_aos : foreign_aos;
                        const int old_next = node_next[k], old_sibling = node_sibling[k];
                        const int new_next = remap_walk_link(old_next, lists, d_vals, npairs);
                        const int new_sibling = remap_walk_link(old_sibling, lists, d_vals, npairs);
                        /* Touch only changed AoS records and leave the unwritten
                         * ranges for their lazy readers. */
                        if(new_next != old_next) {
                            node_next[k] = new_next;
                            if(aos) {aos[k].u.d.nextnode = new_next;}
                        }
                        if(new_sibling != old_sibling) {
                            node_sibling[k] = new_sibling;
                            if(aos) {aos[k].u.d.sibling = new_sibling;}
                        }
                        /* Keep local suns_backup[k*8 + 0..7] synchronized with Nextnode[] so
                         * multi-particle bucket materialization stays exact after rearrange.
                         * Walk right-to-left so any octant emptied by elimination (mapped ==
                         * next octant's head or new_sibling) cleanly resets to -1 without
                         * colliding with its right neighbor's bucket head. */
                        if(local && suns_backup && k < suns_cap) {
                            int *const sb = suns_backup + (size_t)k * 8ULL;
                            int cur_boundary = new_sibling;
                            for(int s = 7; s >= 0; --s) {
                                const int old_sun = sb[s];
                                if(old_sun < 0) {continue;}
                                int new_sun = remap_walk_link(old_sun, lists, d_vals, npairs);
                                if(new_sun == cur_boundary) {
                                    new_sun = -1;
                                } else {
                                    cur_boundary = new_sun;
                                }
                                if(new_sun != old_sun) {sb[s] = new_sun;}
                            }
                        }
                    }
                });
        }
        /* The batch's exact final slot links supersede their mapped original links. */
        Kokkos::parallel_for("tree_remap_walk_slots", Kokkos::RangePolicy<Exec>(exec, 0, nslots),
            KOKKOS_LAMBDA(int q) {
                const int slot = d_slots[q];
                if(slot >= 0 && slot < pseudo_base) {next[slot] = d_next[q];}
            });
        exec.fence("tree_remap_walk_pointers");
    } catch(...) {
        exec.fence("tree_remap_walk_pointers_err");
        gizmo_request_controlled_stop(7713, "tree link remap failed after mutating launch", __FILE__, __LINE__, __FUNCTION__);
        gizmo_gpu_free_device(lists);
        return -1;
    }
    const int error = gizmo_gpu_check_last_error("tree_remap_walk_pointers", nslots);
    gizmo_gpu_free_device_unfenced(lists);
    return error ? -1 : 1;
}

extern "C" int gpu_topology_reset_foreign_topleaves_for_fresh_let(void)
{
    if(NTask <= 1 || NTopleaves <= 0 || MaxForeignNodes <= 0) {return 0;}
    auto *soa = gpu_gravity_tree_soa();
    const int cap = gpu_gravity_tree_capacity();
    if(!soa || !soa->nextnode || !soa->bitflags || cap < Numnodestree || !DomainTask || !DomainNodeIndex) {return 1;}
    if(gpu_peano_walk_acquire() != 0) {return 1;}
    const int *owners = gpu_peano_walk_domain_task();
    const int *dni = gpu_peano_walk_domain_node_index();
    if(!owners || !dni) {return 1;}

    const int ntl = NTopleaves;
    const int me = ThisTask;
    const int tbase = All.TreeNodeIndexBase;
    const int max_nodes = MaxNodes;
    const int pseudo_base = All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes;
    int *const node_next = soa->nextnode;
    unsigned int *const node_bf = soa->bitflags;
    NODE *const local_aos = gpu_gravity_tree_host_aos_stale() ? nullptr : Nodes_base;

    gpu_tree_note_local_static_mutation();
    gpu_tree_note_nextnode_mutation_device();

    using Exec = Kokkos::DefaultExecutionSpace;
    const Exec exec;
    try {
        Kokkos::parallel_for("topo_reset_foreign_topleaves",
            Kokkos::RangePolicy<Exec>(exec, 0, ntl),
            KOKKOS_LAMBDA(int t) {
                if(owners[t] == me) {return;}
                const int k = dni[t] - tbase;
                if(k < 0 || k >= max_nodes) {return;}
                const int pnode = pseudo_base + t;
                node_next[k] = pnode;
                node_bf[k] &= ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
                if(local_aos) {
                    local_aos[k].u.d.nextnode = pnode;
                    local_aos[k].u.d.bitflags &= ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
                }
            });
        exec.fence("topo_reset_foreign_topleaves");
    } catch(...) {
        exec.fence("topo_reset_foreign_topleaves_err");
        return 1;
    }
    return gizmo_gpu_check_last_error("topo_reset_foreign_topleaves", ntl) ? 1 : 0;
}

extern "C" int gpu_tree_check_and_insert_splits(const int *split_parents, const int *split_daughters, int n_splits,
                                                const int *merge_survivors, int n_merges,
                                                int *split_parent_nodes_out, int *merge_parent_nodes_out,
                                                int do_insert)
{
    if(n_splits <= 0 && n_merges <= 0) {return 1;}
    if(!gpu_domain_device_storage_active() || !Father || !force_tree_is_allocated()) {return 0;}
    if(do_insert && n_splits > 0 && (!Nextnode || !split_daughters)) {return 0;}
    if((n_splits > 0 && !split_parents) || (n_merges > 0 && !merge_survivors)) {return 0;}

    const int part_slots = All.TreeParticleSlots;
    bool need_seq_insert = false;
    for(int i = 0; i < n_splits; ++i) {
        const int pi = split_parents[i];
        if(pi < 0 || pi >= part_slots) {return 0;}
        if(do_insert) {
            const int dj = split_daughters[i];
            if(dj < 0 || dj >= part_slots || dj == pi) {return 0;}
        }
    }
    for(int i = 0; i < n_merges; ++i) {
        const int jm = merge_survivors[i];
        if(jm < 0 || jm >= part_slots) {return 0;}
    }
    if(do_insert && n_splits > 1) {
        /* Detect duplicate split parent or parent/daughter overlap on tiny K_s (<= ~350)
         * so parallel splice is strictly race-free and any multi-split executes in exact host order. */
        try {
            std::vector<int> touched;
            touched.reserve((size_t)n_splits * 2ULL);
            for(int i = 0; i < n_splits; ++i) {
                touched.push_back(split_parents[i]);
                touched.push_back(split_daughters[i]);
            }
            std::sort(touched.begin(), touched.end());
            for(size_t i = 1; i < touched.size(); ++i) {
                if(touched[i] == touched[i - 1]) {need_seq_insert = true; break;}
            }
        } catch(const std::bad_alloc &) {
            need_seq_insert = true;
        }
    }

    const size_t ns = (n_splits > 0) ? (size_t)n_splits : 0ULL;
    const size_t nm = (n_merges > 0) ? (size_t)n_merges : 0ULL;
    const bool want_sp_out = (ns > 0 && split_parent_nodes_out != nullptr);
    const bool want_ms_out = (nm > 0 && merge_parent_nodes_out != nullptr);
    const size_t total_ints = ns + (do_insert ? ns : 0ULL) + nm
                            + (want_sp_out ? ns : 0ULL) + (want_ms_out ? nm : 0ULL);
    const size_t total_bytes = (total_ints > 0 ? total_ints : 1ULL) * sizeof(int);
    if(!gizmo_device_has_room(total_bytes, 0.5)) {return 0;}

    int *buf = static_cast<int *>(gizmo_gpu_alloc_device(total_bytes, "tree_split_check_insert"));
    if(!buf) {return 0;}
    size_t off = 0;
    int *d_sp = (ns > 0) ? (buf + off) : nullptr; off += ns;
    int *d_sd = (do_insert && ns > 0) ? (buf + off) : nullptr; off += (do_insert ? ns : 0ULL);
    int *d_ms = (nm > 0) ? (buf + off) : nullptr; off += nm;
    int *d_sp_out = want_sp_out ? (buf + off) : nullptr; off += (want_sp_out ? ns : 0ULL);
    int *d_ms_out = want_ms_out ? (buf + off) : nullptr;

    struct gizmo_gpu_copy_region regs[3];
    int n_regs = 0;
    if(ns > 0) {regs[n_regs++] = {d_sp, split_parents, ns * sizeof(int)};}
    if(do_insert && ns > 0) {regs[n_regs++] = {d_sd, split_daughters, ns * sizeof(int)};}
    if(nm > 0) {regs[n_regs++] = {d_ms, merge_survivors, nm * sizeof(int)};}
    if(n_regs > 0 && !gizmo_gpu_copy_to_device_staged_batch(regs, n_regs)) {
        gizmo_gpu_free_device(buf);
        return 0;
    }

    int *const father = Father;
    int *const next = Nextnode;
    const int tbase = All.TreeNodeIndexBase;
    const int tmax = tbase + MaxNodes;
    using Exec = Kokkos::DefaultExecutionSpace;
    const Exec exec;
    int bad = 0;
    try {
        const int total_chk = n_splits + n_merges;
        Kokkos::parallel_reduce("tree_split_check_fathers",
            Kokkos::RangePolicy<Exec>(exec, 0, total_chk),
            KOKKOS_LAMBDA(int idx, int &is_bad) {
                if(idx < n_splits) {
                    const int pf = father[d_sp[idx]];
                    if(pf < tbase || pf >= tmax) {is_bad = 1;}
                    if(d_sp_out) {d_sp_out[idx] = pf;}
                } else {
                    const int j = idx - n_splits;
                    const int jf = father[d_ms[j]];
                    if(jf < tbase || jf >= tmax) {is_bad = 1;}
                    if(d_ms_out) {d_ms_out[j] = jf;}
                }
            }, Kokkos::Max<int>(bad));
        exec.fence("tree_split_check_fathers");
    } catch(...) {
        exec.fence("tree_split_check_fathers_err");
        gizmo_gpu_free_device(buf);
        return 0;
    }
    if(bad > 0 || gizmo_gpu_check_last_error("tree_split_check_fathers", n_splits + n_merges) != 0) {
        gizmo_gpu_free_device_unfenced(buf);
        return 0;
    }

    if(do_insert && n_splits > 0) {
        gpu_tree_note_nextnode_mutation_device();
        try {
            if(!need_seq_insert) {
                Kokkos::parallel_for("tree_split_insert_par",
                    Kokkos::RangePolicy<Exec>(exec, 0, n_splits),
                    KOKKOS_LAMBDA(int i) {
                        const int pi = d_sp[i];
                        const int dj = d_sd[i];
                        const int pf = father[pi];
                        const int old_next = next[pi];
                        next[pi] = dj;
                        next[dj] = old_next;
                        father[dj] = pf;
                    });
            } else {
                Kokkos::parallel_for("tree_split_insert_seq",
                    Kokkos::RangePolicy<Exec>(exec, 0, 1),
                    KOKKOS_LAMBDA(int) {
                        for(int i = 0; i < n_splits; ++i) {
                            const int pi = d_sp[i];
                            const int dj = d_sd[i];
                            const int pf = father[pi];
                            const int old_next = next[pi];
                            next[pi] = dj;
                            next[dj] = old_next;
                            father[dj] = pf;
                        }
                    });
            }
            exec.fence("tree_split_insert");
        } catch(...) {
            exec.fence("tree_split_insert_err");
            gizmo_request_controlled_stop(7713, "tree split insertion failed after mutating launch", __FILE__, __LINE__, __FUNCTION__);
            gizmo_gpu_free_device(buf);
            return -1;
        }
        if(gizmo_gpu_check_last_error("tree_split_insert", n_splits) != 0) {
            gizmo_request_controlled_stop(7713, "tree split insertion kernel reported device error", __FILE__, __LINE__, __FUNCTION__);
            gizmo_gpu_free_device_unfenced(buf);
            return -1;
        }
    }

    bool d2h_ok = true;
    if(want_sp_out && !gizmo_gpu_copy_from_device_staged(split_parent_nodes_out, d_sp_out, ns * sizeof(int))) {d2h_ok = false;}
    if(want_ms_out && d2h_ok && !gizmo_gpu_copy_from_device_staged(merge_parent_nodes_out, d_ms_out, nm * sizeof(int))) {d2h_ok = false;}
    gizmo_gpu_free_device_unfenced(buf);
    if(!d2h_ok) {
        if(do_insert) {
            gizmo_request_controlled_stop(7713, "tree split insertion D2H failed after mutating tree", __FILE__, __LINE__, __FUNCTION__);
            return -1;
        }
        return 0;
    }
    return 1;
}

extern "C" int gpu_tree_remap_compaction(const int *sparse_o2n_idx, const int *sparse_o2n_val, int n_sparse_o2n,
                                         const int *sparse_n2o_idx, const int *sparse_n2o_val, int n_sparse_n2o,
                                         int orig_npart, int new_npart,
                                         int part_scan_end, int pseudo_base, int n_pseudo,
                                         int n_local, int n_foreign, int max_nodes,
                                         int *moved_old_father_out,
                                         int *elim_head_keys_out, int *elim_head_vals_out,
                                         int elim_head_cap, int *n_elim_heads_out)
{
    if(n_elim_heads_out) {*n_elim_heads_out = 0;}
    auto *soa = gpu_gravity_tree_soa();
    const int cap = gpu_gravity_tree_capacity();
    if(!gpu_domain_device_storage_active() || !force_tree_global_topology_valid()
       || !soa || !Nextnode || soa->nextnode_aux != Nextnode || !soa->nextnode || !soa->sibling
       || orig_npart < 0 || new_npart < 0 || new_npart > orig_npart
       || orig_npart > part_scan_end || part_scan_end > pseudo_base
       || n_pseudo < 0 || n_pseudo > soa->nextnode_aux_size - pseudo_base
       || n_local < 0 || n_local > cap
       || n_foreign < 0 || (n_foreign > 0 && n_foreign > cap - max_nodes)
       || n_sparse_o2n < 0 || n_sparse_n2o < 0
       || (n_sparse_o2n > 0 && (!sparse_o2n_idx || !sparse_o2n_val))
       || (n_sparse_n2o > 0 && (!sparse_n2o_idx || !sparse_n2o_val))) {return 0;}

    const int *owners = nullptr;
    if(n_pseudo > 0) {
        if(!DomainTask || gpu_peano_walk_acquire() != 0) {return 0;}
        owners = gpu_peano_walk_domain_task();
        if(!owners) {return 0;}
    }

    const bool has_father = (Father != nullptr && orig_npart > 0);
    const bool want_mof = (has_father && moved_old_father_out != nullptr && n_sparse_o2n > 0);
    const bool want_elim = (elim_head_keys_out && elim_head_vals_out && elim_head_cap > 0 && n_elim_heads_out);
    const size_t n_o2n = (orig_npart > 0) ? (size_t)orig_npart : 1ULL;
    const size_t n_n2o = (new_npart > 0) ? (size_t)new_npart : 1ULL;
    const size_t n_old = (part_scan_end > 0) ? (size_t)part_scan_end : 1ULL;
    const size_t n_fold = has_father ? (size_t)orig_npart : 0ULL;
    const size_t n_so2n = (n_sparse_o2n > 0) ? (size_t)n_sparse_o2n : 0ULL;
    const size_t n_sn2o = (n_sparse_n2o > 0) ? (size_t)n_sparse_n2o : 0ULL;
    const size_t n_mof  = want_mof ? n_so2n : 0ULL;
    const size_t n_eh   = want_elim ? (size_t)elim_head_cap : 0ULL;
    const size_t total_ints = n_o2n + n_n2o + n_old + n_fold
                            + 2ULL * n_so2n + 2ULL * n_sn2o + n_mof
                            + (want_elim ? (1ULL + 2ULL * n_eh) : 0ULL);
    const size_t total_bytes = total_ints * sizeof(int);
    if(!gizmo_device_has_room(total_bytes, 0.5)) {return 0;}

    int *buf = static_cast<int *>(gizmo_gpu_alloc_device(total_bytes, "tree_remap_compaction"));
    if(!buf) {return 0;}
    size_t off = 0;
    int *d_o2n = buf + off; off += n_o2n;
    int *d_n2o = buf + off; off += n_n2o;
    int *d_next_old = buf + off; off += n_old;
    int *d_father_old = has_father ? (buf + off) : nullptr; off += n_fold;
    int *d_so2n_idx = (n_so2n > 0) ? (buf + off) : nullptr; off += n_so2n;
    int *d_so2n_val = (n_so2n > 0) ? (buf + off) : nullptr; off += n_so2n;
    int *d_sn2o_idx = (n_sn2o > 0) ? (buf + off) : nullptr; off += n_sn2o;
    int *d_sn2o_val = (n_sn2o > 0) ? (buf + off) : nullptr; off += n_sn2o;
    int *d_moved_old_father = want_mof ? (buf + off) : nullptr; off += n_mof;
    int *d_elim_cnt  = want_elim ? (buf + off) : nullptr; off += (want_elim ? 1ULL : 0ULL);
    int *d_elim_keys = want_elim ? (buf + off) : nullptr; off += n_eh;
    int *d_elim_vals = want_elim ? (buf + off) : nullptr;

    struct gizmo_gpu_copy_region regs[5];
    int n_regs = 0;
    const int zero_cnt = 0;
    if(n_so2n > 0) {
        regs[n_regs++] = {d_so2n_idx, sparse_o2n_idx, n_so2n * sizeof(int)};
        regs[n_regs++] = {d_so2n_val, sparse_o2n_val, n_so2n * sizeof(int)};
    }
    if(n_sn2o > 0) {
        regs[n_regs++] = {d_sn2o_idx, sparse_n2o_idx, n_sn2o * sizeof(int)};
        regs[n_regs++] = {d_sn2o_val, sparse_n2o_val, n_sn2o * sizeof(int)};
    }
    if(want_elim) {regs[n_regs++] = {d_elim_cnt, &zero_cnt, sizeof(int)};}
    if(n_regs > 0 && !gizmo_gpu_copy_to_device_staged_batch(regs, n_regs)) {
        gizmo_gpu_free_device(buf);
        return 0;
    }

    int *const next = Nextnode;
    int *const father = Father;
    int *const node_next = soa->nextnode;
    int *const node_sibling = soa->sibling;
    int *const suns_backup = soa->suns_backup;
    const int suns_cap = soa->suns_backup_cap;
    NODE *const local_aos = gpu_gravity_tree_host_aos_stale() ? nullptr : Nodes_base;
    NODE *const foreign_aos = let_foreign_aos_is_lazy() ? nullptr : Nodes_base;
    const int me = ThisTask;
    using Exec = Kokkos::DefaultExecutionSpace;
    const Exec exec;

    /* Snapshot Nextnode[] and Father[] + materialize dense identity maps BEFORE any mutating launch. */
    try {
        const int n_init = (part_scan_end > orig_npart) ? part_scan_end : orig_npart;
        if(n_init > 0) {
            Kokkos::parallel_for("tree_remap_compact_snap",
                Kokkos::RangePolicy<Exec>(exec, 0, n_init),
                KOKKOS_LAMBDA(int i) {
                    if(i < part_scan_end) {d_next_old[i] = next[i];}
                    if(i < orig_npart) {
                        d_o2n[i] = i;
                        if(d_father_old) {d_father_old[i] = father[i];}
                    }
                    if(i < new_npart) {d_n2o[i] = i;}
                });
        }
        const int n_scatter = (n_sparse_o2n > n_sparse_n2o) ? n_sparse_o2n : n_sparse_n2o;
        if(n_scatter > 0) {
            Kokkos::parallel_for("tree_remap_compact_scatter_map",
                Kokkos::RangePolicy<Exec>(exec, 0, n_scatter),
                KOKKOS_LAMBDA(int k) {
                    if(k < n_sparse_o2n) {
                        const int orig = d_so2n_idx[k];
                        d_o2n[orig] = d_so2n_val[k];
                        if(d_moved_old_father) {d_moved_old_father[k] = d_father_old[orig];}
                    }
                    if(k < n_sparse_n2o) {
                        d_n2o[d_sn2o_idx[k]] = d_sn2o_val[k];
                    }
                });
        }
    } catch(...) {
        exec.fence("tree_remap_compact_snap_err");
        gizmo_gpu_free_device(buf);
        return 0;
    }

    /* Invalidate cache generations BEFORE mutating device launches (fail-closed). */
    if(n_foreign > 0) {gpu_tree_note_foreign_mutation();}
    gpu_tree_note_local_static_mutation();
    gpu_tree_note_nextnode_mutation_device();

    auto resolve = [=] KOKKOS_FUNCTION (int v) -> int {
        int guard = 0;
        while(v >= 0 && v < orig_npart) {
            const int nv = d_o2n[v];
            if(nv >= 0) {return nv;}
            v = d_next_old[v];
            if(++guard > orig_npart) {return -1;}
        }
        return v;
    };

    try {
        if(new_npart > 0) {
            Kokkos::parallel_for("tree_remap_compact_particles",
                Kokkos::RangePolicy<Exec>(exec, 0, new_npart),
                KOKKOS_LAMBDA(int q) {
                    const int orig = d_n2o[q];
                    next[q] = resolve(d_next_old[orig]);
                    if(d_father_old) {father[q] = d_father_old[orig];}
                });
        }
        const int64_t total_np = (int64_t)n_pseudo + (int64_t)n_local + (int64_t)n_foreign;
        if(total_np > 0) {
            Kokkos::parallel_for("tree_remap_compact_nodes",
                Kokkos::RangePolicy<Exec, Kokkos::IndexType<int64_t>>(exec, 0, total_np),
                KOKKOS_LAMBDA(int64_t i) {
                    if(i < n_pseudo) {
                        const int leaf = (int)i;
                        if(owners[leaf] == me) {return;}
                        const int k = pseudo_base + leaf;
                        const int old_v = next[k];
                        const int nv = resolve(old_v);
                        if(nv != old_v) {next[k] = nv;}
                    } else {
                        const int j = (int)(i - n_pseudo);
                        const bool local = (j < n_local);
                        const int k = local ? j : (max_nodes + (j - n_local));
                        auto *aos = local ? local_aos : foreign_aos;
                        const int old_next = node_next[k], old_sibling = node_sibling[k];
                        const int new_next = resolve(old_next);
                        const int new_sibling = resolve(old_sibling);
                        if(new_next != old_next) {
                            node_next[k] = new_next;
                            if(aos) {aos[k].u.d.nextnode = new_next;}
                        }
                        if(new_sibling != old_sibling) {
                            node_sibling[k] = new_sibling;
                            if(aos) {aos[k].u.d.sibling = new_sibling;}
                        }
                        if(local && suns_backup && k < suns_cap) {
                            int *const sb = suns_backup + (size_t)k * 8ULL;
                            int cur_boundary = new_sibling;
                            for(int s = 7; s >= 0; --s) {
                                const int old_sun = sb[s];
                                if(old_sun < 0) {continue;}
                                int new_sun = resolve(old_sun);
                                if(new_sun == cur_boundary) {
                                    new_sun = -1;
                                } else {
                                    cur_boundary = new_sun;
                                }
                                if(new_sun != old_sun) {sb[s] = new_sun;}
                                if(want_elim && old_sun < orig_npart && d_o2n[old_sun] < 0) {
                                    const int slot = Kokkos::atomic_fetch_add(d_elim_cnt, 1);
                                    if(slot < elim_head_cap) {
                                        d_elim_keys[slot] = old_sun;
                                        d_elim_vals[slot] = new_sun;
                                    }
                                }
                            }
                        }
                    }
                });
        }
        exec.fence("tree_remap_compaction");
    } catch(...) {
        exec.fence("tree_remap_compaction_err");
        gizmo_request_controlled_stop(7713, "tree compaction remap failed after mutating launch", __FILE__, __LINE__, __FUNCTION__);
        gizmo_gpu_free_device(buf);
        return -1;
    }

    const int error = gizmo_gpu_check_last_error("tree_remap_compaction", new_npart + n_local);
    if(error) {
        gizmo_gpu_free_device_unfenced(buf);
        return -1;
    }
    if(want_mof) {
        if(!gizmo_gpu_copy_from_device_staged(moved_old_father_out, d_moved_old_father, n_so2n * sizeof(int))) {
            gizmo_gpu_free_device_unfenced(buf);
            return -1;
        }
    }
    if(want_elim) {
        int n_elim = 0;
        if(!gizmo_gpu_copy_from_device_staged(&n_elim, d_elim_cnt, sizeof(int))) {
            *n_elim_heads_out = -1;
        } else if(n_elim > elim_head_cap) {
            *n_elim_heads_out = -1;
        } else if(n_elim > 0) {
            if(!gizmo_gpu_copy_from_device_staged(elim_head_keys_out, d_elim_keys, (size_t)n_elim * sizeof(int))
               || !gizmo_gpu_copy_from_device_staged(elim_head_vals_out, d_elim_vals, (size_t)n_elim * sizeof(int))) {
                *n_elim_heads_out = -1;
            } else {
                *n_elim_heads_out = n_elim;
            }
        } else {
            *n_elim_heads_out = 0;
        }
    }
    gizmo_gpu_free_device_unfenced(buf);
    return 1;
}

extern "C" int gpu_set_soa_nextnode(int abs_idx, int new_nextnode)
{
    grav_host_tree_set_nextnode(abs_idx, new_nextnode);
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->nextnode) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_NEXTNODE);
    soa->nextnode[k] = new_nextnode;
    if(k >= MaxNodes) {gpu_tree_note_foreign_mutation();}
    else {gpu_tree_note_local_static_mutation();}
    gpu_tree_note_nextnode_mutation();
    return 0;
}

/* Sibling twin of gpu_set_soa_nextnode: mirror a single AoS sibling write into
 * the SoA node slot.  The walk reads node sibling/nextnode from the SoA, so any
 * host-side node-pointer fixup between tree builds (MAINTAIN_TREE_IN_REARRANGE)
 * must update both. */
extern "C" int gpu_set_soa_sibling(int abs_idx, int new_sibling)
{
    grav_host_tree_set_sibling(abs_idx, new_sibling);
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->sibling) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        gpu_tree_soa_set_sibling_dev(k, new_sibling);
    } else {
        gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK);
        soa->sibling[k] = new_sibling;
    }
    if(k >= MaxNodes) {gpu_tree_note_foreign_mutation();}
    else {gpu_tree_note_local_static_mutation();}
    return 0;
}

/* Bitflags twin of gpu_set_soa_nextnode: the gravity walks classify a node from its SoA bitflags, so a host-side change to a
 * node's flags after the mirror was filled must reach both. */
extern "C" int gpu_set_soa_bitflags(int abs_idx, unsigned int new_bitflags)
{
    grav_host_tree_set_bitflags(abs_idx, new_bitflags);
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        gpu_tree_soa_set_bitflags_dev(k, new_bitflags);
    } else {
        gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK);
        soa->bitflags[k] = new_bitflags;
    }
    if(k >= MaxNodes) {gpu_tree_note_foreign_mutation();}
    return 0;
}

extern "C" int gpu_set_soa_foreign_leaf_tag(int abs_idx, int new_tag)
{
    grav_host_tree_set_foreign_leaf_tag(abs_idx, new_tag);
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->foreign_leaf_tag) {return 1;}
    const int fs = abs_idx - (All.TreeNodeIndexBase + MaxNodes);
    if(fs < 0 || fs >= soa->foreign_leaf_cap) {return 1;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        gpu_tree_soa_set_foreign_leaf_tag_dev(fs, new_tag);
    } else {
        gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_FOREIGN);
        soa->foreign_leaf_tag[fs] = new_tag;
    }
    gpu_tree_note_foreign_mutation();
    return 0;
}

/* =========================================================================
 * gpu_let_install_blocks -- the LET install's decode-and-store pass on the device.
 *
 * The host plans the received streams into blocks (let_wire_plan_stream: kinds checked, records fitted to their stream, a
 * block never across a subtree) and hands them here as offsets into the receive buffer.  The buffer is copied to device
 * memory once, sized from the received total and freed before this returns.  One team per block: a team prefix sum over the
 * record sizes (from the kind bytes) gives each record's offset, and each lane decodes its records with the shared decoder,
 * resolves their links with the shared rule and stores them -- node, extnode, foreign-leaf identity, mirror -- exactly as
 * the host install's sink does.  Every record has its own slot, so the result does not depend on the order.
 * Returns -1 when every block installed, else the lowest failing block (the host then re-decodes it to name the record),
 * -2 when the device copy could not be had (nothing has been written; the caller installs on the host), or
 * -3 on device failure (controlled stop requested; slots may be partially written, caller must not fall back to host install).
 * ========================================================================= */
static const std::string g_let_install_recover_lbl("let_install_err_recover");

/* =========================================================================
 * Persistent device staging slot for gpu_let_install_blocks() (GPU_TREE_PASSES_ON_DEVICE=1).
 *
 * Reuses a single persistent <= 64 MiB device slot across XOR windows to avoid
 * per-window device malloc/free churn. Released explicitly by
 * gpu_let_install_ring_release() BEFORE Kokkos::finalize(), and trimmable by
 * gpu_let_install_ring_trim_if_idle() under OOM pressure when idle.
 * ========================================================================= */
namespace {

static constexpr size_t GIZMO_LET_RING_SLOT_WIRE_CAP = 512ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_LET_RING_SLOT_WIRE_CAP_LARGE = 1536ULL * 1024ULL * 1024ULL;
static size_t let_ring_slot_wire_cap(void)
{
    size_t free_b = 0, total_b = 0;
    if(gizmo_gpu_device_memory(&free_b, &total_b) && total_b >= (64ULL << 30)) {
        return GIZMO_LET_RING_SLOT_WIRE_CAP_LARGE;
    }
    return GIZMO_LET_RING_SLOT_WIRE_CAP;
}
static const std::string g_let_ring_fence_lbl("let_install_slot_trim");

struct LetDevRingSlot {
    unsigned char            *dev_wire        = nullptr;
    size_t                    dev_wire_cap    = 0;
    struct let_install_block *dev_blk         = nullptr;
    size_t                    dev_blk_cap     = 0;
    long long                *dev_bad         = nullptr;
    int                      *dev_rid         = nullptr;
    size_t                    dev_rid_cap     = 0;
    size_t                   *dev_rid_off     = nullptr;
    size_t                    dev_rid_off_cap = 0;
    struct let_install_block *pin_blk       = nullptr;
    size_t                    pin_blk_cap   = 0;
    long long                *pin_bad       = nullptr;
    int                       sync_borrowed   = 0;
};

struct LetDevRingState {
    LetDevRingSlot slot[1];
    int            acquiring = 0;
    int            closed = 0;
};

struct LetSoaAsyncSlot {
    unsigned char            *buf_dev          = nullptr;
    unsigned char            *wire_pin         = nullptr;
    struct let_install_block *blk_dev          = nullptr;
    long long                *bad_dev          = nullptr;
    struct let_install_block *blk_pin          = nullptr;
    long long                *bad_pin          = nullptr;
    GizmoGpuEvent             done_event;
    int                       event_created    = 0;
    int                       active           = 0;
    int                       nblocks          = 0;
};

static constexpr int GIZMO_LET_SOA_ASYNC_SLOTS = 8;
static_assert(GIZMO_LET_SOA_ASYNC_SLOTS > 0
              && (GIZMO_LET_SOA_ASYNC_SLOTS & (GIZMO_LET_SOA_ASYNC_SLOTS - 1)) == 0,
              "GIZMO_LET_SOA_ASYNC_SLOTS must be a power of two");

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#define GIZMO_LET_INSTALL_TEAM_SIZE 128
#else
#define GIZMO_LET_INSTALL_TEAM_SIZE Kokkos::AUTO
#endif

struct LetSoaAsyncArena {
    unsigned char *base = nullptr;
    size_t wire_cap = 0;
    size_t block_cap = 0;
    size_t slot_stride = 0;
    int slot_count = 0;
};

struct LetSoaAsyncState {
    LetSoaAsyncSlot slots[GIZMO_LET_SOA_ASYNC_SLOTS];
    LetSoaAsyncArena arena_dev, arena_pin;
    int active_slots = GIZMO_LET_SOA_ASYNC_SLOTS;
    int next_slot = 0;
    int exchange_active = 0;
    bool prepared = false;
    int *d_foreign_remote_id = nullptr;
    int foreign_remote_id_cap = 0;
};

static LetDevRingState g_let_ring;
static LetSoaAsyncState g_let_soa_async;
static long long g_let_soa_async_declines = 0;
static long long g_let_soa_async_dev_allocs = 0;
static long long g_let_soa_async_slot_wait_drains = 0;
// Slots 2 and 3 measure device and pinned allocations/frees during prepare.
static double g_let_soa_async_subtimers[6] = {};

static bool let_soa_async_slots_idle()
{
    for(const LetSoaAsyncSlot &s : g_let_soa_async.slots) {
        if(s.active) {return false;}
    }
    return true;
}

static void let_soa_async_free_arena(LetSoaAsyncArena &arena, bool pinned)
{
    if(arena.base) {
        if(pinned) {gizmo_gpu_free_pinned_host(arena.base);}
        else {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(arena.base);}
    }
    arena = {};
}

#if LET_FOREIGN_NODES_DEVICE_RESIDENT && defined(KOKKOS_ENABLE_HIP)
/* Bypass device size classes so ring accounting matches live allocation sizes. */
static void *let_soa_async_alloc_device(size_t bytes, const char *label, bool exact = true)
{
    auto alloc = [=]() -> void * {
        try {return Kokkos::kokkos_malloc<GIZMO_KOKKOS_DEVICE_SPACE>(label, bytes);}
        catch(const std::exception &) {return nullptr;}
    };
    void *p = alloc();
    if(!p && exact) {
        int trimmed = particle_staging_pool_trim_if_idle();
        trimmed |= hydro_substep_dev_pool_trim_if_idle();
        trimmed |= nlr_mode_a_hbm_mirror_trim_if_idle();
        trimmed |= transport_substep_kick_pool_trim_if_idle();
        trimmed |= transport_substep_geom_pool_trim_if_idle();
        trimmed |= gpu_let_install_ring_trim_if_idle();
        trimmed |= gpu_pm_pool_trim_if_idle();
        if(gizmo_gpu_device_cache_bytes() > 0) {
            gizmo_gpu_device_cache_drain();
            trimmed = 1;
        }
        if(trimmed) {p = alloc();}
    }
    return p;
}

#endif

extern "C" int gpu_let_foreign_device_resident_supported(void)
{
#if LET_FOREIGN_NODES_DEVICE_RESIDENT && defined(KOKKOS_ENABLE_HIP)
    return (gpu_tree_uses_staged_aos_writeback() && !gizmo_gpu_default_space_is_host()) ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" int gpu_let_materialize_foreign_aos_range_from_soa(int first, int n_foreign, int *remote_id_host, int remote_id_cap)
{
    if(n_foreign <= 0) {return 0;}
    const long long end = (long long) first + n_foreign;
    const bool copy_remote_id = remote_id_host && remote_id_cap > first;
    struct gpu_gravity_tree_soa_t *m = gpu_gravity_tree_soa();
    if(!m || !m->center || !m->node_ti || !m->foreign_leaf_tag || !m->father || !m->hmax || !m->divVmax
       || !m->node_vs || !m->vmax || !m->N_part || first < 0 || end > m->foreign_leaf_cap
       || end + MaxNodes > gpu_gravity_tree_capacity() || !Nodes || !Extnodes
       || !ForeignLeafTag || !ForeignLeafType || !ForeignLeafZeta || !ForeignLeafSoft
       || (copy_remote_id && (!g_let_soa_async.d_foreign_remote_id || end > g_let_soa_async.foreign_remote_id_cap))) {return 1;}
    const int base = gizmo_host_all_ptr()->TreeNodeIndexBase + MaxNodes + first;
    const long max_nodes_l = (long)MaxNodes;
    const struct gpu_gravity_tree_soa_t m_val = *m;
    const size_t nf = (size_t)n_foreign;
    struct NODE *node_d = (struct NODE *)gizmo_gpu_alloc_device(nf * sizeof(struct NODE), "let_mat_node_d");
    struct extNODE *ext_d = (struct extNODE *)gizmo_gpu_alloc_device(nf * sizeof(struct extNODE), "let_mat_ext_d");
    int *tag_d = (int *)gizmo_gpu_alloc_device(nf * sizeof(int), "let_mat_tag_d");
    int *type_d = (int *)gizmo_gpu_alloc_device(nf * sizeof(int), "let_mat_type_d");
    MyFloat *zeta_d = (MyFloat *)gizmo_gpu_alloc_device(nf * sizeof(MyFloat), "let_mat_zeta_d");
    MyFloat *soft_d = (MyFloat *)gizmo_gpu_alloc_device(nf * sizeof(MyFloat), "let_mat_soft_d");
    auto free_all = [&]() {
        if(soft_d) gizmo_gpu_free_device_unfenced(soft_d);
        if(zeta_d) gizmo_gpu_free_device_unfenced(zeta_d);
        if(type_d) gizmo_gpu_free_device_unfenced(type_d);
        if(tag_d)  gizmo_gpu_free_device_unfenced(tag_d);
        if(ext_d)  gizmo_gpu_free_device_unfenced(ext_d);
        if(node_d) gizmo_gpu_free_device_unfenced(node_d);
    };
    if(!node_d || !ext_d || !tag_d || !type_d || !zeta_d || !soft_d) {
        free_all();
        gizmo_request_controlled_stop(7713, "LET foreign AoS materialization scratch alloc failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    try {
        Kokkos::parallel_for("let_materialize_foreign_aos", n_foreign, KOKKOS_LAMBDA(int s) {
            mirror_get_imported_parts(&m_val, max_nodes_l + first + s, first + s, node_d[s], ext_d[s],
                                      tag_d[s], type_d[s], zeta_d[s], soft_d[s]);
        });
        Kokkos::fence("let_materialize_foreign_aos");
    } catch(...) {
        try { Kokkos::fence("let_materialize_foreign_aos_err"); } catch(...) {}
        free_all();
        gizmo_request_controlled_stop(7713, "LET foreign AoS materialization kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    int copy_ok = gizmo_gpu_copy_from_device_staged(Nodes + base, node_d, nf * sizeof(struct NODE))
               && gizmo_gpu_copy_from_device_staged(Extnodes + base, ext_d, nf * sizeof(struct extNODE))
               && gizmo_gpu_copy_from_device_staged(ForeignLeafTag + first, tag_d, nf * sizeof(int))
               && gizmo_gpu_copy_from_device_staged(ForeignLeafType + first, type_d, nf * sizeof(int))
               && gizmo_gpu_copy_from_device_staged(ForeignLeafZeta + first, zeta_d, nf * sizeof(MyFloat))
               && gizmo_gpu_copy_from_device_staged(ForeignLeafSoft + first, soft_d, nf * sizeof(MyFloat));
    free_all();
    if(!copy_ok) {
        gizmo_request_controlled_stop(7713, "LET foreign AoS materialization D2H failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    if(copy_remote_id) {
        const int n = std::min(remote_id_cap - first, n_foreign);
        if(!gizmo_gpu_copy_from_device_staged(remote_id_host + first, g_let_soa_async.d_foreign_remote_id + first, (size_t)n * sizeof(int))) {
            gizmo_request_controlled_stop(7713, "LET foreign remote-id materialization failed", __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
    }
    return 0;
}

extern "C" int gpu_let_materialize_foreign_aos_from_soa(int n_foreign, int *remote_id_host, int remote_id_cap)
{
    return gpu_let_materialize_foreign_aos_range_from_soa(0, n_foreign, remote_id_host, remote_id_cap);
}

static void let_ring_free_slot_bufs_unfenced(LetDevRingSlot &s)
{
    if(s.dev_wire)    {gizmo_gpu_free_device_unfenced(s.dev_wire);    s.dev_wire    = nullptr; s.dev_wire_cap    = 0;}
    if(s.dev_blk)     {gizmo_gpu_free_device_unfenced(s.dev_blk);     s.dev_blk     = nullptr; s.dev_blk_cap     = 0;}
    if(s.dev_bad)     {gizmo_gpu_free_device_unfenced(s.dev_bad);     s.dev_bad     = nullptr;}
    if(s.dev_rid)     {gizmo_gpu_free_device_unfenced(s.dev_rid);     s.dev_rid     = nullptr; s.dev_rid_cap     = 0;}
    if(s.dev_rid_off) {gizmo_gpu_free_device_unfenced(s.dev_rid_off); s.dev_rid_off = nullptr; s.dev_rid_off_cap = 0;}
    if(s.pin_blk)   {gizmo_gpu_free_pinned_host(s.pin_blk);      s.pin_blk  = nullptr; s.pin_blk_cap  = 0;}
    if(s.pin_bad)   {gizmo_gpu_free_pinned_host(s.pin_bad);      s.pin_bad  = nullptr;}
    s.sync_borrowed = 0;
}

/* Ensure slot `idx` holds at least wire_bytes, nblocks, dev_bad, and optional rid staging.
 * Checks actual rounded peak growth bytes against gizmo_device_has_room(..., 0.45).
 * Returns 1 on success, 0 on decline (allocation unavailable), -3 if controlled stop requested. */
static int let_ring_ensure_slot(int idx, size_t wire_bytes, size_t nblocks, int stage_rid, size_t rid_nodes)
{
    if(g_let_ring.closed) {return 0;}
    LetDevRingSlot &s = g_let_ring.slot[idx];
    const size_t wire_cap  = let_ring_slot_wire_cap();
    const size_t want_wire = (wire_bytes > 0) ? wire_bytes : 1;
    const size_t want_blk  = (nblocks > 0) ? nblocks : 1;
    if(want_wire > wire_cap) {return 0;}

    struct AcqGuard {
        int &flag;
        AcqGuard(int &f) : flag(f) {flag = 1;}
        ~AcqGuard() {flag = 0;}
    } acq(g_let_ring.acquiring);

    size_t grow_w = want_wire;
    if(want_wire > s.dev_wire_cap && s.dev_wire_cap > 0 && grow_w < s.dev_wire_cap * 2) {
        grow_w = (s.dev_wire_cap * 2 <= wire_cap) ? (s.dev_wire_cap * 2) : wire_cap;
    }
    size_t grow_b = want_blk;
    if(want_blk > s.dev_blk_cap && s.dev_blk_cap > 0 && grow_b < s.dev_blk_cap * 2) {grow_b = s.dev_blk_cap * 2;}
    size_t grow_rid = rid_nodes;
    if(stage_rid && rid_nodes > s.dev_rid_cap && s.dev_rid_cap > 0 && grow_rid < s.dev_rid_cap * 2) {grow_rid = s.dev_rid_cap * 2;}
    size_t grow_roff = want_blk;
    if(stage_rid && want_blk > s.dev_rid_off_cap && s.dev_rid_off_cap > 0 && grow_roff < s.dev_rid_off_cap * 2) {grow_roff = s.dev_rid_off_cap * 2;}

    size_t peak_add = 0;
    if(want_wire > s.dev_wire_cap)             {peak_add += grow_w;}
    if(want_blk  > s.dev_blk_cap)              {peak_add += grow_b * sizeof(struct let_install_block);}
    if(!s.dev_bad)                             {peak_add += sizeof(long long);}
    if(stage_rid && rid_nodes > s.dev_rid_cap) {peak_add += grow_rid * sizeof(int);}
    if(stage_rid && want_blk > s.dev_rid_off_cap) {peak_add += grow_roff * sizeof(size_t);}
    if(peak_add > 0 && !gizmo_device_has_room(peak_add, 0.45)) {return 0;}

    if(want_wire > s.dev_wire_cap) {
        unsigned char *nd = (unsigned char *) gizmo_gpu_alloc_device(grow_w, "let_ring_dev_wire");
        if(gizmo_controlled_stop_local_reason() != NULL) {if(nd) {gizmo_gpu_free_device_unfenced(nd);} return -3;}
        if(!nd && grow_w > want_wire) {
            grow_w = want_wire;
            nd = (unsigned char *) gizmo_gpu_alloc_device(grow_w, "let_ring_dev_wire");
            if(gizmo_controlled_stop_local_reason() != NULL) {if(nd) {gizmo_gpu_free_device_unfenced(nd);} return -3;}
        }
        if(!nd) {return 0;}
        if(s.dev_wire) {gizmo_gpu_free_device_unfenced(s.dev_wire);}
        s.dev_wire = nd;
        s.dev_wire_cap = grow_w;
    }
    if(want_blk > s.dev_blk_cap) {
        struct let_install_block *nb = (struct let_install_block *) gizmo_gpu_alloc_device(grow_b * sizeof(struct let_install_block), "let_ring_dev_blk");
        if(gizmo_controlled_stop_local_reason() != NULL) {if(nb) {gizmo_gpu_free_device_unfenced(nb);} return -3;}
        if(!nb && grow_b > want_blk) {
            grow_b = want_blk;
            nb = (struct let_install_block *) gizmo_gpu_alloc_device(grow_b * sizeof(struct let_install_block), "let_ring_dev_blk");
            if(gizmo_controlled_stop_local_reason() != NULL) {if(nb) {gizmo_gpu_free_device_unfenced(nb);} return -3;}
        }
        if(!nb) {return 0;}
        if(s.dev_blk) {gizmo_gpu_free_device_unfenced(s.dev_blk);}
        s.dev_blk = nb;
        s.dev_blk_cap = grow_b;
    }
    if(!s.dev_bad) {
        s.dev_bad = (long long *) gizmo_gpu_alloc_device(sizeof(long long), "let_ring_dev_bad");
        if(gizmo_controlled_stop_local_reason() != NULL) {if(s.dev_bad) {gizmo_gpu_free_device_unfenced(s.dev_bad); s.dev_bad = nullptr;} return -3;}
        if(!s.dev_bad) {return 0;}
    }
    if(stage_rid && rid_nodes > s.dev_rid_cap) {
        int *nr = (int *) gizmo_gpu_alloc_device(grow_rid * sizeof(int), "let_ring_dev_rid");
        if(gizmo_controlled_stop_local_reason() != NULL) {if(nr) {gizmo_gpu_free_device_unfenced(nr);} return -3;}
        if(!nr && grow_rid > rid_nodes) {
            grow_rid = rid_nodes;
            nr = (int *) gizmo_gpu_alloc_device(grow_rid * sizeof(int), "let_ring_dev_rid");
            if(gizmo_controlled_stop_local_reason() != NULL) {if(nr) {gizmo_gpu_free_device_unfenced(nr);} return -3;}
        }
        if(!nr) {return 0;}
        if(s.dev_rid) {gizmo_gpu_free_device_unfenced(s.dev_rid);}
        s.dev_rid = nr;
        s.dev_rid_cap = grow_rid;
    }
    if(stage_rid && want_blk > s.dev_rid_off_cap) {
        size_t *no = (size_t *) gizmo_gpu_alloc_device(grow_roff * sizeof(size_t), "let_ring_dev_rid_off");
        if(gizmo_controlled_stop_local_reason() != NULL) {if(no) {gizmo_gpu_free_device_unfenced(no);} return -3;}
        if(!no && grow_roff > want_blk) {
            grow_roff = want_blk;
            no = (size_t *) gizmo_gpu_alloc_device(grow_roff * sizeof(size_t), "let_ring_dev_rid_off");
            if(gizmo_controlled_stop_local_reason() != NULL) {if(no) {gizmo_gpu_free_device_unfenced(no);} return -3;}
        }
        if(!no) {return 0;}
        if(s.dev_rid_off) {gizmo_gpu_free_device_unfenced(s.dev_rid_off);}
        s.dev_rid_off = no;
        s.dev_rid_off_cap = grow_roff;
    }
    /* Optional small pinned host buffers for zero-fence async metadata H2D and status D2H on exec.
     * Wire payload continues using gizmo_gpu_copy_to_device_staged (7-thread OpenMP + 4 MiB double-buffered
     * staging ring, avoiding single-threaded memcpy and 64 MiB/rank pinned host footprint). */
    if(want_blk > s.pin_blk_cap) {
        size_t grow_pb = (s.pin_blk_cap > 0 && want_blk < s.pin_blk_cap * 2) ? (s.pin_blk_cap * 2) : want_blk;
        struct let_install_block *npb = (struct let_install_block *) gizmo_gpu_alloc_pinned_host(grow_pb * sizeof(struct let_install_block), "let_ring_pin_blk");
        if(!npb && grow_pb > want_blk) {
            grow_pb = want_blk;
            npb = (struct let_install_block *) gizmo_gpu_alloc_pinned_host(grow_pb * sizeof(struct let_install_block), "let_ring_pin_blk");
        }
        if(npb) {
            if(s.pin_blk) {gizmo_gpu_free_pinned_host(s.pin_blk);}
            s.pin_blk = npb;
            s.pin_blk_cap = grow_pb;
        }
    }
    if(!s.pin_bad) {
        s.pin_bad = (long long *) gizmo_gpu_alloc_pinned_host(sizeof(long long), "let_ring_pin_bad");
    }
    return 1;
}

} /* anonymous namespace */

extern "C" int gpu_let_install_ring_trim_if_idle(void)
{
    int trimmed = gpu_gravity_tree_trim_top_seed();  // Optional topology storage yields to tree/LET growth.
    trimmed |= gpu_topology_build_trim_leaf_chain_if_idle();
    trimmed |= gpu_let_pack_trim_if_idle();
    trimmed |= gpu_let_pack_native_trim_if_idle();
    const bool ring_can_trim = !(g_let_ring.acquiring || g_let_ring.slot[0].sync_borrowed)
        && (g_let_ring.slot[0].dev_wire || g_let_ring.slot[0].dev_blk || g_let_ring.slot[0].dev_bad
            || g_let_ring.slot[0].dev_rid || g_let_ring.slot[0].dev_rid_off
            || g_let_ring.slot[0].pin_blk || g_let_ring.slot[0].pin_bad);
    // exchange_active covers acquisition as well as the event-owned lifetime of each slot.
    const bool async_can_trim = !g_let_soa_async.exchange_active && let_soa_async_slots_idle()
        && (g_let_soa_async.arena_dev.base || g_let_soa_async.arena_pin.base);
    const bool direct_can_trim = !let_direct_install_pool.busy && let_direct_install_pool.data;
    const bool pseudo_can_trim = !pseudo_top_pool.busy && pseudo_top_pool.data;
    const bool patch_can_trim  = !let_patch_pool.busy && let_patch_pool.data;
    const bool pin_can_trim    = !g_pseudo_pin_d2h_busy && g_pseudo_pin_d2h;
    if(!ring_can_trim && !async_can_trim && !direct_can_trim && !pseudo_can_trim && !patch_can_trim && !pin_can_trim) {return trimmed;}
    try {
        Kokkos::DefaultExecutionSpace().fence(g_let_ring_fence_lbl);
    } catch(...) {
        return trimmed;
    }
    if(ring_can_trim) {
        let_ring_free_slot_bufs_unfenced(g_let_ring.slot[0]);
        trimmed = 1;
    }
    if(async_can_trim) {
        let_soa_async_free_arena(g_let_soa_async.arena_dev, false);
        let_soa_async_free_arena(g_let_soa_async.arena_pin, true);
        trimmed = 1;
    }
    if(direct_can_trim) {let_direct_install_pool.release(); trimmed = 1;}
    if(pseudo_can_trim) {pseudo_top_pool.release(); trimmed = 1;}
    if(patch_can_trim)  {let_patch_pool.release(); trimmed = 1;}
    if(pin_can_trim)    {pseudo_pin_d2h_release(); trimmed = 1;}
    return trimmed;
}

extern "C" void gpu_let_install_ring_release(void)
{
    (void) gpu_let_install_soa_async_drain_all();
    gpu_let_pack_release();
    gpu_let_pack_native_shutdown();
    topnode_resum_pool_release_();
    let_direct_install_pool.release();
    pseudo_top_pool.release();
    let_patch_pool.release();
    pseudo_pin_d2h_release();
    g_let_ring.closed = 1;
    let_ring_free_slot_bufs_unfenced(g_let_ring.slot[0]);
    for(LetSoaAsyncSlot &s : g_let_soa_async.slots) {
        if(s.event_created) {s.done_event.destroy(); s.event_created = 0;}
    }
    if(g_let_soa_async.d_foreign_remote_id) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(g_let_soa_async.d_foreign_remote_id);
        g_let_soa_async.d_foreign_remote_id = nullptr;
        g_let_soa_async.foreign_remote_id_cap = 0;
    }
    gpu_let_install_soa_async_exchange_end();
    let_soa_async_free_arena(g_let_soa_async.arena_dev, false);
    let_soa_async_free_arena(g_let_soa_async.arena_pin, true);
}

extern "C" size_t gpu_let_install_pinned_bytes(void)
{
    const auto &arena = g_let_soa_async.arena_pin;
    const auto &slot = g_let_ring.slot[0];
    return arena.slot_stride * (size_t)arena.slot_count
        + slot.pin_blk_cap * sizeof(let_install_block) + (slot.pin_bad ? sizeof(long long) : 0)
        + g_pseudo_pin_d2h_cap;
}

extern "C" size_t gpu_let_install_device_bytes(void)
{
    const auto &arena = g_let_soa_async.arena_dev;
    const auto &slot = g_let_ring.slot[0];
    return arena.slot_stride * (size_t)arena.slot_count
        + (size_t)g_let_soa_async.foreign_remote_id_cap * sizeof(int)
        + slot.dev_wire_cap + slot.dev_blk_cap * sizeof(let_install_block)
        + slot.dev_rid_cap * sizeof(int) + slot.dev_rid_off_cap * sizeof(size_t)
        + (slot.dev_bad ? sizeof(long long) : 0);
}

#if LET_FOREIGN_NODES_DEVICE_RESIDENT && defined(KOKKOS_ENABLE_HIP)
static constexpr size_t LET_SOA_ASYNC_WIRE_GRANULARITY = 4ULL * 1024ULL * 1024ULL;
static constexpr size_t LET_SOA_ASYNC_BLOCK_GRANULARITY = 4096;
static constexpr size_t LET_SOA_ASYNC_SLICE_ALIGN = std::max(alignof(let_install_block), alignof(long long));

static constexpr size_t let_soa_async_round_up(size_t n, size_t alignment)
{
    return ((n + alignment - 1) / alignment) * alignment;
}

static constexpr size_t LET_SOA_ASYNC_BLOCK_OFFSET = let_soa_async_round_up(sizeof(long long), alignof(let_install_block));

static size_t let_soa_async_grow(size_t current, size_t needed, size_t limit, size_t granularity)
{
    if(needed <= current) {return std::min(current, limit);}
    return std::min(limit, let_soa_async_round_up(std::max(needed, current + current / 2), granularity));
}

// Check the exact layout before computing strides or multiplying by the slot count.
static size_t let_soa_async_slice_payload(size_t cap, int slots)
{
    if(slots <= 0) {return 0;}
    const size_t slot_cap = cap / (size_t) slots / LET_SOA_ASYNC_SLICE_ALIGN * LET_SOA_ASYNC_SLICE_ALIGN;
    return slot_cap > LET_SOA_ASYNC_BLOCK_OFFSET ? slot_cap - LET_SOA_ASYNC_BLOCK_OFFSET : 0;
}

static bool let_soa_async_layout_fits(size_t wire, size_t blocks, size_t payload)
{
    return wire <= payload && blocks <= (payload - wire) / sizeof(let_install_block);
}

static bool let_soa_async_prepare_arena(LetSoaAsyncArena &arena, size_t wire, size_t blocks,
                                        size_t cap, int slots, bool pinned)
{
    const size_t payload = let_soa_async_slice_payload(cap, slots);
    if(!let_soa_async_layout_fits(wire, blocks, payload)) {return false;}
    if(arena.base && arena.slot_count >= slots && arena.wire_cap >= wire && arena.block_cap >= blocks
       && arena.slot_stride * (size_t) arena.slot_count <= cap) {return true;}

    const size_t grow_blocks = let_soa_async_grow(arena.block_cap, blocks,
        (payload - wire) / sizeof(let_install_block), LET_SOA_ASYNC_BLOCK_GRANULARITY);
    const size_t grow_wire = let_soa_async_grow(arena.wire_cap, wire,
        payload - grow_blocks * sizeof(let_install_block), LET_SOA_ASYNC_WIRE_GRANULARITY);
    const double t_alloc = my_second();
    // The ring is idle. Release the old slab first so replacement stays within the cap.
    let_soa_async_free_arena(arena, pinned);
    auto allocate = [&](size_t wire_cap, size_t block_cap, bool speculative) {
        const size_t stride = let_soa_async_round_up(
            LET_SOA_ASYNC_BLOCK_OFFSET + block_cap * sizeof(let_install_block) + wire_cap,
            LET_SOA_ASYNC_SLICE_ALIGN);
        const size_t bytes = stride * (size_t) slots;
        void *p = nullptr;
        if(pinned) {
            if(!speculative || gizmo_tree_speculative_grow_fits(bytes, 0)) {
                p = gizmo_gpu_alloc_pinned_host(bytes, "let_soa_arena_pin");
            }
        } else {
            const size_t native_target = (cap > bytes) ? (cap - bytes) : 0;
            if(gpu_let_pack_native_device_bytes() > native_target) {
                gpu_let_pack_native_trim_to_fit_if_idle(native_target);
            }
            if(speculative ? gizmo_tree_speculative_grow_fits(0, bytes) : gizmo_device_has_room(bytes, 0.5)) {
                p = let_soa_async_alloc_device(bytes, "let_soa_arena_dev", !speculative);
            }
        }
        if(p) {
            arena = {static_cast<unsigned char *>(p), wire_cap, block_cap, stride, slots};
            if(!pinned) {g_let_soa_async_dev_allocs++;}
        }
    };
    if(grow_wire != wire || grow_blocks != blocks) {allocate(grow_wire, grow_blocks, true);}
    if(!arena.base) {allocate(wire, blocks, false);}
    g_let_soa_async_subtimers[pinned ? 3 : 2] += timediff(t_alloc, my_second());
    return arena.base != nullptr;
}

static bool let_soa_ensure_remote_ids(int n, size_t arena_needed)
{
    auto &state = g_let_soa_async;
    if(n <= state.foreign_remote_id_cap) {return true;}
    const size_t old_bytes = (size_t) state.foreign_remote_id_cap * sizeof(int);
    const size_t bytes = (size_t) n * sizeof(int);
    if(bytes > GIZMO_LET_TOTAL_DEV_CAP - old_bytes) {return false;}
    const double t_alloc = my_second();
    const size_t cur_arena_bytes = state.arena_dev.slot_stride * (size_t) state.arena_dev.slot_count;
    if(cur_arena_bytes > GIZMO_LET_TOTAL_DEV_CAP - old_bytes - bytes) {
        let_soa_async_free_arena(state.arena_dev, false);
    }
    // Account for both ID buffers during replacement and leave room for the next arena.
    const size_t arena_bytes = state.arena_dev.slot_stride * (size_t) state.arena_dev.slot_count;
    const size_t reserved = std::max(arena_needed, arena_bytes);
    const size_t remaining = GIZMO_LET_TOTAL_DEV_CAP - old_bytes;
    const size_t grow_limit = reserved < remaining ? (remaining - reserved) / sizeof(int) : 0;
    size_t want = std::max((size_t)n, std::min(grow_limit,
        let_soa_async_grow((size_t) state.foreign_remote_id_cap, (size_t)n, remaining / sizeof(int),
                           LET_SOA_ASYNC_BLOCK_GRANULARITY)));
    int *ids = nullptr;
    const size_t want_bytes = want * sizeof(int);
    const size_t used_other = (arena_bytes <= remaining && want_bytes <= remaining - arena_bytes)
        ? (arena_bytes + want_bytes) : remaining;
    const size_t native_target = remaining - used_other;
    if(gpu_let_pack_native_device_bytes() > native_target) {
        gpu_let_pack_native_trim_to_fit_if_idle(native_target);
    }
    if(want > (size_t)n && gizmo_tree_speculative_grow_fits(0, want * sizeof(int))) {
        ids = static_cast<int *>(let_soa_async_alloc_device(want * sizeof(int), "let_soa_foreign_remote_id", false));
    }
    if(!ids) {
        want = (size_t)n;
        if(gizmo_device_has_room(bytes, 0.5)) {
            ids = static_cast<int *>(let_soa_async_alloc_device(bytes, "let_soa_foreign_remote_id"));
        }
    }
    if(ids) {
        // Prepare precedes installation and the whole build reserves the same foreign capacity.
        if(state.d_foreign_remote_id) {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(state.d_foreign_remote_id);}
        state.d_foreign_remote_id = ids;
        state.foreign_remote_id_cap = (int) want;
    }
    g_let_soa_async_subtimers[2] += timediff(t_alloc, my_second());
    return ids != nullptr;
}

static bool let_soa_async_ensure_slot(LetSoaAsyncSlot &s, int slot, size_t wire, size_t blocks, int recv_buf_is_pinned)
{
    const auto &dev = g_let_soa_async.arena_dev;
    const auto &pin = g_let_soa_async.arena_pin;
    if(!g_let_soa_async.prepared || slot < 0 || slot >= dev.slot_count || slot >= pin.slot_count
       || wire > dev.wire_cap || blocks > dev.block_cap || blocks > pin.block_cap
       || (!recv_buf_is_pinned && wire > pin.wire_cap)) {return false;}

    unsigned char *d = dev.base + slot * dev.slot_stride;
    unsigned char *h = pin.base + slot * pin.slot_stride;
    s.bad_dev = reinterpret_cast<long long *>(d);
    s.bad_pin = reinterpret_cast<long long *>(h);
    s.blk_dev = reinterpret_cast<let_install_block *>(d + LET_SOA_ASYNC_BLOCK_OFFSET);
    s.blk_pin = reinterpret_cast<let_install_block *>(h + LET_SOA_ASYNC_BLOCK_OFFSET);
    s.buf_dev = d + LET_SOA_ASYNC_BLOCK_OFFSET + dev.block_cap * sizeof(let_install_block);
    s.wire_pin = recv_buf_is_pinned ? nullptr : h + LET_SOA_ASYNC_BLOCK_OFFSET + pin.block_cap * sizeof(let_install_block);
    return true;
}
#endif

extern "C" void gpu_let_install_soa_async_prepare(size_t max_win_wire_bytes, size_t max_win_blocks,
                                                  int foreign_slots_needed, int recv_buf_is_pinned)
{
    auto &state = g_let_soa_async;
    state.exchange_active = 1;
    state.prepared = false;
#if LET_FOREIGN_NODES_DEVICE_RESIDENT && defined(KOKKOS_ENABLE_HIP)
    if(g_let_ring.closed || !let_soa_async_slots_idle() || !gpu_let_foreign_device_resident_supported()
       || max_win_wire_bytes == 0 || max_win_blocks == 0 || foreign_slots_needed <= 0) {return;}

    const size_t pin_wire = recv_buf_is_pinned ? 0 : max_win_wire_bytes;
    gpu_let_pack_trim_if_idle();
    const size_t exchange_pin = gpu_let_pack_pinned_bytes() + let_mpi_recv_pinned_bytes();
    if(exchange_pin > GIZMO_LET_TOTAL_PIN_CAP) {return;}
    const size_t pin_cap = GIZMO_LET_TOTAL_PIN_CAP - exchange_pin;
    const size_t min_ids = (size_t) std::max(foreign_slots_needed, state.foreign_remote_id_cap) * sizeof(int);
    if(min_ids > GIZMO_LET_TOTAL_DEV_CAP) {return;}
    int slots = GIZMO_LET_SOA_ASYNC_SLOTS;
    while(slots > 0
          && (!let_soa_async_layout_fits(max_win_wire_bytes, max_win_blocks,
                  let_soa_async_slice_payload(GIZMO_LET_TOTAL_DEV_CAP - min_ids, slots))
              || !let_soa_async_layout_fits(pin_wire, max_win_blocks,
                  let_soa_async_slice_payload(pin_cap, slots)))) {
        slots--;
    }
    if(slots <= 0) {return;}
    const size_t exact_dev_bytes = (size_t) slots * let_soa_async_round_up(
        LET_SOA_ASYNC_BLOCK_OFFSET + max_win_blocks * sizeof(let_install_block) + max_win_wire_bytes,
        LET_SOA_ASYNC_SLICE_ALIGN);
    if(!let_soa_ensure_remote_ids(foreign_slots_needed, exact_dev_bytes)) {return;}
    const size_t dev_cap = GIZMO_LET_TOTAL_DEV_CAP - (size_t) state.foreign_remote_id_cap * sizeof(int);
    if(!let_soa_async_prepare_arena(state.arena_dev, max_win_wire_bytes, max_win_blocks, dev_cap, slots, false)
       || !let_soa_async_prepare_arena(state.arena_pin, pin_wire, max_win_blocks,
                                     pin_cap, slots, true)) {return;}
    state.active_slots = slots;
    state.next_slot = 0;
    for(LetSoaAsyncSlot &s : state.slots) {
        if(!s.event_created) {
            if(s.done_event.create() != 0) {
                (void) hipGetLastError();
                return;
            }
            s.event_created = 1;
        }
    }
    const double t_fresh = my_second();
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(...) {
        gizmo_request_controlled_stop(7712, "gpu_let_install_soa_async_prepare: All-mirror sync failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    g_let_soa_async_subtimers[0] += timediff(t_fresh, my_second());
    state.prepared = true;
#else
    (void)max_win_wire_bytes; (void)max_win_blocks; (void)foreign_slots_needed; (void)recv_buf_is_pinned;
#endif
}

extern "C" void gpu_let_install_soa_async_exchange_end(void)
{
    if(!let_soa_async_slots_idle()) {return;}
    g_let_soa_async.prepared = false;
    g_let_soa_async.exchange_active = 0;
    for(LetSoaAsyncSlot &s : g_let_soa_async.slots) {
        s.buf_dev = s.wire_pin = nullptr;
        s.blk_dev = s.blk_pin = nullptr;
        s.bad_dev = s.bad_pin = nullptr;
    }
}

extern "C" void gpu_let_install_soa_async_diag(long long *declines, long long *dev_allocs,
                                                long long *slot_waits)
{
    if(declines) {*declines = g_let_soa_async_declines;}
    if(dev_allocs) {*dev_allocs = g_let_soa_async_dev_allocs;}
    if(slot_waits) {*slot_waits = g_let_soa_async_slot_wait_drains;}
}

extern "C" void gpu_let_install_soa_async_subtimers(long long out[6])
{
    if(!out) {return;}
    for(int k = 0; k < 6; k++) {
        out[k] = (long long) (1.0e6 * g_let_soa_async_subtimers[k]);
        g_let_soa_async_subtimers[k] = 0.0;
    }
}

static long long let_soa_async_drain_slot(LetSoaAsyncSlot &s)
{
    if(!s.active) {return -1;}
    if(s.done_event.synchronize() != 0) {
        try {
            Kokkos::DefaultExecutionSpace().fence("let_soa_async_err_drain");
        } catch(...) {
            fprintf(stderr, "FATAL [task %d]: let_soa_async_drain_slot recovery fence failed after event sync error\n",
                    ThisTask);
            fflush(stderr);
            endrun(9245);
        }
        s.active = 0;
        g_let_soa_async.prepared = false;
        return -3;
    }
    s.active = 0;
    if(gizmo_gpu_check_last_error("let_install_soa_only", s.nblocks) != 0) {return -3;}
    return (*s.bad_pin < (long long) s.nblocks) ? *s.bad_pin : -1;
}

extern "C" long long gpu_let_install_soa_async_drain_all(void)
{
    long long first_bad = -1;
    for(int i = 0; i < GIZMO_LET_SOA_ASYNC_SLOTS; i++) {
        const long long bad = let_soa_async_drain_slot(g_let_soa_async.slots[i]);
        if(bad == -3) {first_bad = -3;}
        else if(bad >= 0 && first_bad < 0) {first_bad = bad;}
    }
    return first_bad;
}

extern "C" int gpu_let_install_soa_async_remote_ids_from_host(int slot0, const int *src, int n)
{
    if(n <= 0) {return 0;}
    if(slot0 < 0 || !src || !g_let_soa_async.d_foreign_remote_id
       || (long long)slot0 + n > g_let_soa_async.foreign_remote_id_cap) {return 1;}
    try {
        Kokkos::deep_copy(Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_let_soa_async.d_foreign_remote_id + slot0, (size_t)n),
                          Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(src, (size_t)n));
    } catch(...) {
        gizmo_request_controlled_stop(7713, "LET: host-installed remote-id upload failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 0;
}

extern "C" int gpu_let_soa_async_remote_id_cap(void)
{
    return (g_let_soa_async.d_foreign_remote_id && g_let_soa_async.foreign_remote_id_cap > 0)
        ? g_let_soa_async.foreign_remote_id_cap : 0;
}

extern "C" int gpu_let_patch_inspect_shortfalls(const int *local_nodes, int n_local, int remote_ids_on_host,
                                                struct GpuLetPatchShortfallInfo *out_info)
{
    if(n_local <= 0) {return 0;}
    if(!local_nodes || !out_info || let_patch_pool.busy) {return 1;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int soa_cap = gpu_gravity_tree_capacity();
    if(!soa || !soa->bitflags || !soa->sibling || !soa->nextnode || soa_cap <= 0) {return 1;}

    const auto m = *soa;
    const int tree_base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int max_nodes = MaxNodes;
    const int n_local_nodes = Numnodestree;
    const int n_foreign = Numforeignnodes;
    const int *d_rid = g_let_soa_async.d_foreign_remote_id;
    const int d_rid_cap = d_rid ? g_let_soa_async.foreign_remote_id_cap : 0;

    LetScratchBorrow borrow(let_patch_pool);
    PseudoPinBorrow pin_borrow;
    LetScratchLayout layout;
    const size_t nodes_off = layout.add<int>((size_t) n_local);
    const size_t info_off  = layout.add<GpuLetPatchShortfallInfo>((size_t) n_local);
    const size_t out_bytes = (size_t) n_local * sizeof(GpuLetPatchShortfallInfo);
    try {
        if(!let_patch_pool.reserve(layout.bytes, "let_patch_inspect", false)) {return 1;}
        pin_borrow.acquire(out_bytes);
        int *d_nodes = reinterpret_cast<int *>(let_patch_pool.data + nodes_off);
        GpuLetPatchShortfallInfo *d_info = reinterpret_cast<GpuLetPatchShortfallInfo *>(let_patch_pool.data + info_off);
        if(!gizmo_gpu_copy_to_device_staged(d_nodes, local_nodes, (size_t) n_local * sizeof(int))) {return 1;}
        const Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("let_patch_inspect_shortfalls", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, n_local),
            KOKKOS_LAMBDA(int i) {
            GpuLetPatchShortfallInfo info;
            info.bitflags = 0u;
            info.sibling = -1;
            info.nextnode = -1;
            info.foreign_leaf_tag = -1;
            info.remote_id = INT_MIN;
            info.valid = 0;
            const int no = d_nodes[i];
            if(no >= tree_base + max_nodes && no < tree_base + max_nodes + n_foreign) {
                const int foff = no - (tree_base + max_nodes);
                const int k = max_nodes + foff;
                if(k >= 0 && k < soa_cap && m.foreign_leaf_tag && foff >= 0 && foff < m.foreign_leaf_cap) {
                    info.bitflags = m.bitflags[k];
                    info.sibling = m.sibling[k];
                    info.nextnode = m.nextnode[k];
                    info.foreign_leaf_tag = m.foreign_leaf_tag[foff];
                    info.remote_id = (!remote_ids_on_host && d_rid && foff < d_rid_cap) ? d_rid[foff] : INT_MIN;
                    info.valid = 1;
                }
            } else if(no >= tree_base && no < tree_base + n_local_nodes) {
                const int k = no - tree_base;
                if(k >= 0 && k < soa_cap) {
                    info.bitflags = m.bitflags[k];
                    info.sibling = m.sibling[k];
                    info.nextnode = m.nextnode[k];
                    info.valid = 1;
                }
            }
            d_info[i] = info;
        });
        if(pin_borrow.ptr) {
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr, d_info, out_bytes);
            ex.fence("let_patch_inspect_shortfalls");
            if(gizmo_gpu_check_last_error("let_patch_inspect_shortfalls", n_local) != 0) {return 1;}
            memcpy(out_info, pin_borrow.ptr, out_bytes);
            return 0;
        }
        ex.fence("let_patch_inspect_shortfalls");
        return gizmo_gpu_check_last_error("let_patch_inspect_shortfalls", n_local) != 0
            || !gizmo_gpu_copy_from_device_staged(out_info, d_info, out_bytes);
    } catch(...) {
        try {Kokkos::fence("let_patch_inspect_recover");} catch(...) {}
        return 1;
    }
}

extern "C" int gpu_let_patch_gather_parents(const int *parent_nos, int n_parents,
                                            struct GpuLetPatchParentInfo *out_parents)
{
    if(n_parents <= 0) {return 0;}
    if(!parent_nos || !out_parents || let_patch_pool.busy) {return 1;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int soa_cap = gpu_gravity_tree_capacity();
    if(!soa || !soa->sibling || !soa->nextnode || !soa->suns_backup
       || Numnodestree <= 0 || Numnodestree > soa_cap || Numnodestree > soa->hmax_per_type_cap) {return 1;}

    const auto m = *soa;
    const int tree_base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int n_local_nodes = Numnodestree;

    LetScratchBorrow borrow(let_patch_pool);
    PseudoPinBorrow pin_borrow;
    LetScratchLayout layout;
    const size_t nos_off = layout.add<int>((size_t) n_parents);
    const size_t out_off = layout.add<GpuLetPatchParentInfo>((size_t) n_parents);
    const size_t out_bytes = (size_t) n_parents * sizeof(GpuLetPatchParentInfo);
    try {
        if(!let_patch_pool.reserve(layout.bytes, "let_patch_parents", false)) {return 1;}
        pin_borrow.acquire(out_bytes);
        int *d_nos = reinterpret_cast<int *>(let_patch_pool.data + nos_off);
        GpuLetPatchParentInfo *d_out = reinterpret_cast<GpuLetPatchParentInfo *>(let_patch_pool.data + out_off);
        if(!gizmo_gpu_copy_to_device_staged(d_nos, parent_nos, (size_t) n_parents * sizeof(int))) {return 1;}
        const Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("let_patch_gather_parents", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, n_parents),
            KOKKOS_LAMBDA(int i) {
            GpuLetPatchParentInfo p;
            p.sibling = -1;
            p.nextnode = -1;
            for(int s = 0; s < 8; ++s) {p.suns[s] = -1;}
            p.valid = 0;
            const int no = d_nos[i];
            const int k = no - tree_base;
            if(k >= 0 && k < n_local_nodes) {
                p.sibling = m.sibling[k];
                p.nextnode = m.nextnode[k];
                const int *suns = m.suns_backup + (size_t) k * 8ULL;
                for(int s = 0; s < 8; ++s) {p.suns[s] = suns[s];}
                p.valid = 1;
            }
            d_out[i] = p;
        });
        if(pin_borrow.ptr) {
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr, d_out, out_bytes);
            ex.fence("let_patch_gather_parents");
            if(gizmo_gpu_check_last_error("let_patch_gather_parents", n_parents) != 0) {return 1;}
            memcpy(out_parents, pin_borrow.ptr, out_bytes);
            return 0;
        }
        ex.fence("let_patch_gather_parents");
        return gizmo_gpu_check_last_error("let_patch_gather_parents", n_parents) != 0
            || !gizmo_gpu_copy_from_device_staged(out_parents, d_out, out_bytes);
    } catch(...) {
        try {Kokkos::fence("let_patch_parents_recover");} catch(...) {}
        return 1;
    }
}

extern "C" int gpu_let_patch_gather_nodes(const int *node_nos, int n_nodes,
                                          struct NODE *out_nodes, struct extNODE *out_ext, int *out_valid)
{
    if(n_nodes <= 0) {return 0;}
    if(!node_nos || !out_nodes || !out_ext || !out_valid || let_patch_pool.busy) {return 1;}
    if(!gpu_gravity_tree_mirror_canonical()) {return 1;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int soa_cap = gpu_gravity_tree_capacity();
    if(!soa || !soa->center || !soa->len || !soa->sibling || !soa->nextnode || !soa->father
       || Numnodestree <= 0 || Numnodestree > soa_cap || Numnodestree > soa->hmax_per_type_cap) {return 1;}

    const auto m = *soa;
    const int tree_base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int n_local_nodes = Numnodestree;
    const integertime ti_cur = gizmo_host_all_ptr()->Ti_Current;
    const int glob_flag = GlobFlag;

    LetScratchBorrow borrow(let_patch_pool);
    PseudoPinBorrow pin_borrow;
    LetScratchLayout layout;
    const size_t nos_off   = layout.add<int>((size_t) n_nodes);
    const size_t nodes_off = layout.add<NODE>((size_t) n_nodes);
    const size_t ext_off   = layout.add<extNODE>((size_t) n_nodes);
    const size_t valid_off = layout.add<int>((size_t) n_nodes);
    LetScratchLayout pin_layout;
    const size_t pin_nodes_off = pin_layout.add<NODE>((size_t) n_nodes);
    const size_t pin_ext_off   = pin_layout.add<extNODE>((size_t) n_nodes);
    const size_t pin_valid_off = pin_layout.add<int>((size_t) n_nodes);
    const size_t nodes_bytes   = (size_t) n_nodes * sizeof(NODE);
    const size_t ext_bytes     = (size_t) n_nodes * sizeof(extNODE);
    const size_t valid_bytes   = (size_t) n_nodes * sizeof(int);
    try {
        if(!let_patch_pool.reserve(layout.bytes, "let_patch_nodes", false)) {return 1;}
        pin_borrow.acquire(pin_layout.bytes);
        int *d_nos       = reinterpret_cast<int *>(let_patch_pool.data + nos_off);
        NODE *d_nodes    = reinterpret_cast<NODE *>(let_patch_pool.data + nodes_off);
        extNODE *d_ext   = reinterpret_cast<extNODE *>(let_patch_pool.data + ext_off);
        int *d_valid     = reinterpret_cast<int *>(let_patch_pool.data + valid_off);
        if(!gizmo_gpu_copy_to_device_staged(d_nos, node_nos, (size_t) n_nodes * sizeof(int))) {return 1;}
        const Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("let_patch_gather_nodes", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, n_nodes),
            KOKKOS_LAMBDA(int i) {
            const int no = d_nos[i];
            const int k = no - tree_base;
            if(k >= 0 && k < n_local_nodes) {
                memset(&d_nodes[i], 0, sizeof(NODE));
                memset(&d_ext[i], 0, sizeof(extNODE));
                gpu_tree_soa_pack_aos_node(m, d_nodes[i], d_ext[i], k, ti_cur, glob_flag, true);
                d_valid[i] = 1;
            } else {
                d_valid[i] = 0;
            }
        });
        if(pin_borrow.ptr) {
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr + pin_nodes_off, d_nodes, nodes_bytes);
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr + pin_ext_off, d_ext, ext_bytes);
            pseudo_async_d2h_bytes(ex, pin_borrow.ptr + pin_valid_off, d_valid, valid_bytes);
            ex.fence("let_patch_gather_nodes");
            if(gizmo_gpu_check_last_error("let_patch_gather_nodes", n_nodes) != 0) {return 1;}
            memcpy(out_nodes, pin_borrow.ptr + pin_nodes_off, nodes_bytes);
            memcpy(out_ext,   pin_borrow.ptr + pin_ext_off,   ext_bytes);
            memcpy(out_valid, pin_borrow.ptr + pin_valid_off, valid_bytes);
            return 0;
        }
        ex.fence("let_patch_gather_nodes");
        if(gizmo_gpu_check_last_error("let_patch_gather_nodes", n_nodes) != 0) {return 1;}
        return !(gizmo_gpu_copy_from_device_staged(out_nodes, d_nodes, nodes_bytes)
              && gizmo_gpu_copy_from_device_staged(out_ext, d_ext, ext_bytes)
              && gizmo_gpu_copy_from_device_staged(out_valid, d_valid, valid_bytes));
    } catch(...) {
        try {Kokkos::fence("let_patch_nodes_recover");} catch(...) {}
        return 1;
    }
}

static size_t let_patch_install_layout_(int n_wires, int n_parents,
                                        size_t *idx_off_out, size_t *wire_off_out, size_t *par_off_out)
{
    LetScratchLayout layout;
    const size_t idx_off  = layout.add<int>((size_t)(n_wires > 0 ? n_wires : 1));
    const size_t wire_off = layout.add<LETNodeWire>((size_t)(n_wires > 0 ? n_wires : 1));
    const size_t par_off  = layout.add<GpuLetPatchParentOp>((size_t)(n_parents > 0 ? n_parents : 1));
    if(idx_off_out)  {*idx_off_out = idx_off;}
    if(wire_off_out) {*wire_off_out = wire_off;}
    if(par_off_out)  {*par_off_out = par_off;}
    return layout.bytes;
}

extern "C" int gpu_let_patch_install_supported(void)
{
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    return (soa && soa->center && soa->nextnode && soa->bitflags && soa->foreign_leaf_tag
            && gpu_gravity_tree_capacity() > 0) ? 1 : 0;
}

extern "C" int gpu_let_patch_install_begin_reserve(int n_wires, int n_parents)
{
    if(n_wires <= 0 && n_parents <= 0) {return 1;}
    if(let_patch_pool.busy || !gpu_let_patch_install_supported()) {return 0;}
    const size_t bytes = let_patch_install_layout_(n_wires, n_parents, nullptr, nullptr, nullptr);
    try {
        if(!let_patch_pool.reserve(bytes, "let_patch_install", true)) {return 0;}
    } catch(...) {
        return 0;
    }
    let_patch_pool.busy = true;
    return 1;
}

extern "C" void gpu_let_patch_install_end_reserve(void)
{
    let_patch_pool.busy = false;
}

extern "C" int gpu_let_patch_install_soa(const int *wire_abs_idx, const struct LETNodeWire *wires, int n_wires,
                                         const struct GpuLetPatchParentOp *parents, int n_parents,
                                         int write_dev_remote_ids)
{
    if(n_wires <= 0 && n_parents <= 0) {return 0;}
    size_t idx_off = 0, wire_off = 0, par_off = 0;
    const size_t bytes = let_patch_install_layout_(n_wires, n_parents, &idx_off, &wire_off, &par_off);
    if(!let_patch_pool.busy || !let_patch_pool.data || let_patch_pool.capacity < bytes) {return 1;}
    if(!gpu_let_patch_install_supported()) {return 1;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int soa_cap = gpu_gravity_tree_capacity();
    if((n_wires > 0 && (!wire_abs_idx || !wires)) || (n_parents > 0 && !parents)) {return 1;}

    const int tree_base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int max_nodes = MaxNodes;
    int *d_rid = g_let_soa_async.d_foreign_remote_id;
    const int d_rid_cap = d_rid ? g_let_soa_async.foreign_remote_id_cap : 0;
    if(write_dev_remote_ids && n_wires > 0 && !d_rid) {return 1;}

    /* Validate all destination bounds before launching any mutating kernel. */
    for(int i = 0; i < n_wires; ++i) {
        const int abs_idx = wire_abs_idx[i];
        const int k = abs_idx - tree_base;
        const int foff = abs_idx - (tree_base + max_nodes);
        if(k < max_nodes || k >= soa_cap || foff < 0 || foff >= soa->foreign_leaf_cap) {return 1;}
        if(write_dev_remote_ids && foff >= d_rid_cap) {return 1;}
    }
    for(int j = 0; j < n_parents; ++j) {
        const int no = parents[j].foreign_no;
        const int k = no - tree_base;
        if(k < 0 || k >= soa_cap) {return 1;}
        if(!parents[j].is_topleaf) {
            const int foff = no - (tree_base + max_nodes);
            if(foff < 0 || foff >= soa->foreign_leaf_cap) {return 1;}
        }
    }

    const auto m = *soa;
    int *d_idx = reinterpret_cast<int *>(let_patch_pool.data + idx_off);
    LETNodeWire *d_wires = reinterpret_cast<LETNodeWire *>(let_patch_pool.data + wire_off);
    GpuLetPatchParentOp *d_parents = reinterpret_cast<GpuLetPatchParentOp *>(let_patch_pool.data + par_off);
    try {
        struct gizmo_gpu_copy_region uploads[3];
        int nu = 0;
        if(n_wires > 0) {
            uploads[nu++] = {d_idx, wire_abs_idx, (size_t) n_wires * sizeof(int)};
            uploads[nu++] = {d_wires, wires, (size_t) n_wires * sizeof(LETNodeWire)};
        }
        if(n_parents > 0) {
            uploads[nu++] = {d_parents, parents, (size_t) n_parents * sizeof(GpuLetPatchParentOp)};
        }
        if(nu > 0 && !gizmo_gpu_copy_to_device_staged_batch(uploads, nu)) {return 1;}

        /* Record patched topleaf range and foreign mutation BEFORE mutating kernels so any
         * launch/execution fault remains strictly fail-closed for S3 warm caches. */
        if(n_wires > 0 || n_parents > 0) {
            for(int j = 0; j < n_parents; ++j) {
                if(parents[j].is_topleaf) {
                    const int k = parents[j].foreign_no - tree_base;
                    if(k >= 0 && k < max_nodes) {gpu_tree_note_topleaf_patch(k);}
                }
            }
            gpu_tree_note_foreign_mutation();
            gpu_tree_note_nextnode_mutation_device();
        }
        Kokkos::DefaultExecutionSpace ex;
        if(n_wires > 0) {
            Kokkos::parallel_for("let_patch_install_wires", Kokkos::RangePolicy<>(ex, 0, n_wires),
                                 KOKKOS_LAMBDA(int i) {
                const int abs_idx = d_idx[i];
                const LETNodeWire &rec = d_wires[i];
                struct gpu_gravity_tree_soa_t mv = m;
                mirror_put_imported_node(&mv, abs_idx, &rec, tree_base, max_nodes);
                if(write_dev_remote_ids) {
                    d_rid[abs_idx - (tree_base + max_nodes)] = rec.remote_id;
                }
            });
        }
        if(n_parents > 0) {
            Kokkos::parallel_for("let_patch_install_parents", Kokkos::RangePolicy<>(ex, 0, n_parents),
                                 KOKKOS_LAMBDA(int j) {
                const GpuLetPatchParentOp op = d_parents[j];
                const int k = op.foreign_no - tree_base;
                m.nextnode[k] = op.new_nextnode;
                if(op.is_topleaf) {
                    m.bitflags[k] &= ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
                } else {
                    const int foff = op.foreign_no - (tree_base + max_nodes);
                    m.foreign_leaf_tag[foff] = LET_LEAF_TAG_NODE;
                }
            });
        }
        ex.fence("let_patch_install_soa");
        const int fail = gizmo_gpu_check_last_error("let_patch_install_soa", n_wires + n_parents) != 0;
        return fail;
    } catch(...) {
        try {Kokkos::fence("let_patch_install_soa_recover");} catch(...) {}
        return 1;
    }
}

extern "C" int gpu_let_patch_fold_kicks_soa(const struct GpuLetPatchDeferredKick *kicks, int n_kicks)
{
    if(n_kicks <= 0) {return 0;}
    if(!kicks || !gpu_let_patch_install_supported()) {return 1;}
    const struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int soa_cap = gpu_gravity_tree_capacity();
    const int tree_base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int max_nodes = MaxNodes;
    for(int i = 0; i < n_kicks; ++i) {
        const int k = kicks[i].abs_idx - tree_base;
        if(k < max_nodes || k >= soa_cap) {return 1;}
    }
    const size_t bytes = (size_t)n_kicks * sizeof(GpuLetPatchDeferredKick);
    GpuLetPatchDeferredKick *d_kicks = static_cast<GpuLetPatchDeferredKick *>(
        gizmo_gpu_alloc_device(bytes, "let_patch_fold_kicks"));
    if(!d_kicks) {return 1;}
    if(!gizmo_gpu_copy_to_device_staged(d_kicks, kicks, bytes)) {
        gizmo_gpu_free_device(d_kicks);
        return 1;
    }
    gpu_tree_note_foreign_mutation();
    const auto m = *soa;
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("let_patch_fold_kicks_soa", Kokkos::RangePolicy<>(ex, 0, n_kicks),
                             KOKKOS_LAMBDA(int i) {
            const GpuLetPatchDeferredKick &dk = d_kicks[i];
            const int k = dk.abs_idx - tree_base;
            const double mass = (double)m.mass[k];
            const double fac = (mass > 0) ? (1.0 / mass) : 0.0;
            for(int j = 0; j < 3; ++j) {
                m.node_vs[k][j] = (MyFloat)((double)m.node_vs[k][j] + fac * (double)dk.dp[j]);
            }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            double l_tot = 0.0;
            for(int b = 0; b < N_RT_FREQ_BINS; ++b) {l_tot += (double)m.stellar_lum[(long)k * N_RT_FREQ_BINS + b];}
            const double fac_lum = (l_tot > 0) ? (1.0 / l_tot) : 0.0;
            for(int j = 0; j < 3; ++j) {
                m.rt_source_lum_vs[k][j] = (MyFloat)((double)m.rt_source_lum_vs[k][j] + fac_lum * (double)dk.rt_dp[j]);
            }
#endif
#ifdef DM_SCALARFIELD_SCREENING
            const double mass_dm = (double)m.mass_dm[k];
            const double fac_dm = (mass_dm > 0) ? (1.0 / mass_dm) : 0.0;
            for(int j = 0; j < 3; ++j) {
                m.vs_dm[k][j] = (MyFloat)((double)m.vs_dm[k][j] + fac_dm * (double)dk.dp_dm[j]);
            }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            const double sink_mass = (double)m.sink_mass[k];
            const double fac_sink = (sink_mass > 0) ? (1.0 / sink_mass) : 0.0;
            for(int j = 0; j < 3; ++j) {
                m.sink_vel[k][j] = (MyFloat)((double)m.sink_vel[k][j] + fac_sink * (double)dk.sink_dp[j]);
            }
#endif
        });
        ex.fence("let_patch_fold_kicks_soa");
        const int fail = gizmo_gpu_check_last_error("let_patch_fold_kicks_soa", n_kicks) != 0;
        gizmo_gpu_free_device_unfenced(d_kicks);
        return fail;
    } catch(...) {
        try {Kokkos::fence("let_patch_fold_kicks_recover");} catch(...) {}
        gizmo_gpu_free_device(d_kicks);
        return 1;
    }
}

extern "C" int gpu_let_install_soa_async_begin(const unsigned char *recv_buf, size_t recv_bytes,
                                               const struct let_install_block *blocks_host, int nblocks,
                                               integertime ti_build, struct let_wire_kind_sizes kind_sizes,
                                               int recv_buf_is_pinned)
{
#if !LET_FOREIGN_NODES_DEVICE_RESIDENT || !defined(KOKKOS_ENABLE_HIP)
    (void)recv_buf; (void)recv_bytes; (void)blocks_host; (void)nblocks; (void)ti_build; (void)kind_sizes; (void)recv_buf_is_pinned;
    return 0;
#else
    if(nblocks <= 0 || !recv_buf || recv_bytes == 0 || !blocks_host) {return 0;}
    if(!g_let_soa_async.prepared || AllocatedForeignNodes > g_let_soa_async.foreign_remote_id_cap) {
        g_let_soa_async_declines++;
        return 0;
    }
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->foreign_leaf_tag) {return 0;}

    const int n_slots = (g_let_soa_async.active_slots > 0 && g_let_soa_async.active_slots <= GIZMO_LET_SOA_ASYNC_SLOTS)
                        ? g_let_soa_async.active_slots : GIZMO_LET_SOA_ASYNC_SLOTS;
    const int slot_index = g_let_soa_async.next_slot % n_slots;
    LetSoaAsyncSlot &s = g_let_soa_async.slots[slot_index];
    if(s.active) {
        g_let_soa_async_slot_wait_drains++;
        const double t_drain = my_second();
        const long long old_bad = let_soa_async_drain_slot(s);
        g_let_soa_async_subtimers[1] += timediff(t_drain, my_second());
        if(old_bad == -3 || old_bad >= 0) {
            gizmo_request_controlled_stop(7712, "gpu_let_install_soa_async_begin: prior LET decode failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return -3;
        }
    }
    try {
        if(!let_soa_async_ensure_slot(s, slot_index, recv_bytes, (size_t) nblocks, recv_buf_is_pinned)) {
            g_let_soa_async_declines++;
            return 0;
        }
        Kokkos::DefaultExecutionSpace exec;
        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

        const double t_h2d = my_second();
        if(recv_buf_is_pinned) {
            Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> wto(s.buf_dev, recv_bytes);
            Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> wfrom(recv_buf, recv_bytes);
            Kokkos::deep_copy(exec, wto, wfrom);
        } else {
            /* Zero-fence async H2D via per-slot pinned host wire buffer filled with 7-thread OpenMP
             * memcpy (64 KiB pieces). Slot event was already synced before reuse, so no global
             * exec.fence() is needed between LET windows. */
            const size_t piece_bytes = 65536;
            const long npieces = (long) ((recv_bytes + piece_bytes - 1) / piece_bytes);
            unsigned char *dst_w = s.wire_pin;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(npieces > 1)
#endif
            for(long q = 0; q < npieces; q++) {
                const size_t a = (size_t) q * piece_bytes;
                const size_t m = (recv_bytes - a < piece_bytes) ? (recv_bytes - a) : piece_bytes;
                memcpy(dst_w + a, recv_buf + a, m);
            }
            Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> wto(s.buf_dev, recv_bytes);
            Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> wfrom(s.wire_pin, recv_bytes);
            Kokkos::deep_copy(exec, wto, wfrom);
        }
        Kokkos::View<let_install_block *, GIZMO_KOKKOS_DEVICE_SPACE, Unm> bto(s.blk_dev, (size_t) nblocks);
        memcpy(s.blk_pin, blocks_host, (size_t) nblocks * sizeof(let_install_block));
        Kokkos::View<const let_install_block *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> bfrom(s.blk_pin, (size_t) nblocks);
        Kokkos::deep_copy(exec, bto, bfrom);

        // Initialize and read back the status through pinned memory on the same stream.
        *s.bad_pin = nblocks;
        Kokkos::View<long long, GIZMO_KOKKOS_DEVICE_SPACE, Unm> bad_v(s.bad_dev);
        Kokkos::View<long long, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm> h_pin(s.bad_pin);
        Kokkos::deep_copy(exec, bad_v, h_pin);
        g_let_soa_async_subtimers[4] += timediff(t_h2d, my_second());

        const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
        const int tree_base = host_all->TreeNodeIndexBase, max_nodes = MaxNodes;
        struct gpu_gravity_tree_soa_t mirror = *soa;
        int *d_foreign_remote_id = g_let_soa_async.d_foreign_remote_id;
        const unsigned char *buf = s.buf_dev;
        const struct let_install_block *blk = s.blk_dev;
        long long *bad = s.bad_dev;
        const double t_launch = my_second();
        Kokkos::parallel_for("let_install_soa_only", Kokkos::TeamPolicy<>(exec, nblocks, GIZMO_LET_INSTALL_TEAM_SIZE),
                             KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
            const struct let_install_block b = blk[team.league_rank()];
            const unsigned char *kinds = buf + b.kinds_off;
            const unsigned char *payload = buf + b.payload_off, *end = buf + b.end_off;
            int failed = 0;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, b.j1 - b.j0), [&](const int q, long long &off, const bool final) {
                const int j = b.j0 + q;
                const int kind = (int) kinds[j];
                if(final) {
                    struct LETNodeWire rec;
                    let_wire_reader rd = {payload + off, end, 0};
                    if(!let_wire_decode(kind, rd, &rec, ti_build)
                       || !let_wire_link_record(rec, b.lo, b.hi, b.exit_to, b.slot_base)) {
                        failed = 1;
                    } else {
                        const int abs_idx = b.slot_base + j;
                        struct gpu_gravity_tree_soa_t m = mirror;
                        mirror_put_imported_node(&m, abs_idx, &rec, tree_base, max_nodes);
                        d_foreign_remote_id[abs_idx - (tree_base + max_nodes)] = rec.remote_id;
                    }
                }
                off += (kind >= 0 && kind < LET_WIRE_KIND_COUNT) ? kind_sizes.bytes[kind] : 0;
            });
            if(failed) {Kokkos::atomic_min(bad, (long long) team.league_rank());}
        });
        Kokkos::deep_copy(exec, h_pin, bad_v);
        if(s.done_event.record(exec) != 0) {
            try { exec.fence(g_let_install_recover_lbl); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "gpu_let_install_soa_async_begin: event record recovery fence failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(7712, fmsg, __FILE__, __LINE__, __FUNCTION__);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(7712, "gpu_let_install_soa_async_begin: event record recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(7712, "gpu_let_install_soa_async_begin: event record failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return -3;
        }
        g_let_soa_async_subtimers[5] += timediff(t_launch, my_second());
    } catch(...) {
        try { Kokkos::fence(g_let_install_recover_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gpu_let_install_soa_async_begin: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7712, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(7712, "gpu_let_install_soa_async_begin: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7712, "gpu_let_install_soa_async_begin: device copy/launch failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -3;
    }

    s.active = 1;
    s.nblocks = nblocks;
    g_let_soa_async.next_slot = (slot_index + 1) % n_slots;
    return 1;
#endif
}

extern "C" long long gpu_let_install_soa_async_finish(void)
{
    return gpu_let_install_soa_async_drain_all();
}

extern "C" long long gpu_let_install_blocks(const unsigned char *recv_buf, size_t recv_bytes,
                                           const struct let_install_block *blocks_host, int nblocks, integertime ti_build,
                                           struct let_wire_kind_sizes kind_sizes, int foreign_id_cap,
                                           int *foreign_remote_id_host, int foreign_remote_id_cap)
{
    if(nblocks <= 0) {return -1;}
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(...) {
        gizmo_request_controlled_stop(7712, "gpu_let_install_blocks: All-mirror sync failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -3;
    }
    /* A build without a device installs on the host: the pass would only copy the receive buffer once more. */
    if(gizmo_gpu_default_space_is_host()) {return -2;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {return -2;}
    const int track_rid = (foreign_remote_id_host != NULL && foreign_remote_id_cap > 0);
    /* Stage only this round's installed nodes' remote_ids (O(round_nodes) D2H, zero H2D upload of
     * foreign_remote_id_host) and scatter into foreign_remote_id_host after a clean fence so earlier
     * rounds' entries stay untouched on the host. */
    std::vector<size_t> rid_off_host;
    std::vector<int> rid_stage_host;
    size_t rid_total_nodes = 0;
    if(track_rid)
    {
        try
        {
            rid_off_host.resize((size_t) nblocks);
            for(int b = 0; b < nblocks; b++)
            {
                rid_off_host[(size_t) b] = rid_total_nodes;
                const int cnt = blocks_host[b].j1 - blocks_host[b].j0;
                if(cnt > 0) {rid_total_nodes += (size_t) cnt;}
            }
            if(rid_total_nodes > 0) {rid_stage_host.resize(rid_total_nodes);}
        }
        catch(const std::bad_alloc &)
        {
            return -2;
        }
    }
    const int stage_rid = (track_rid && rid_total_nodes > 0) ? 1 : 0;
    unsigned char *buf_dev = NULL;
    struct let_install_block *blk_dev = NULL;
    long long *bad_dev = NULL;
    int    *f_rid_dev   = NULL;
    size_t *rid_off_dev = NULL;
    int using_ring_slot0 = 0;
    struct SyncBorrowGuard {
        int &flag;
        int active;
        explicit SyncBorrowGuard(int &f) : flag(f), active(0) {}
        void engage(void) {flag = 1; active = 1;}
        void release(void) {if(active) {flag = 0; active = 0;}}
        ~SyncBorrowGuard() {release();}
    } slot0_borrow_guard(g_let_ring.slot[0].sync_borrowed);
    auto free_dev_bufs_unfenced = [&]() {
        auto take_free = [](auto *&p) {
            if(p) { auto *q = p; p = NULL; gizmo_gpu_free_device_unfenced(q); }
        };
        if(!using_ring_slot0) {
            take_free(rid_off_dev);
            take_free(f_rid_dev);
            take_free(buf_dev);
            take_free(blk_dev);
            take_free(bad_dev);
        } else {
            rid_off_dev = NULL; f_rid_dev = NULL;
            buf_dev = NULL; blk_dev = NULL; bad_dev = NULL;
            slot0_borrow_guard.release();
            using_ring_slot0 = 0;
        }
    };
    long long bad_host = 0;
    const long long none = (long long) nblocks;
    try
    {
        /* Reuse persistent ring slot 0 for synchronous device installs up to the HBM-sized cap
         * to eliminate per-window device malloc/free churn across XOR windows on GPU_TREE_PASSES_ON_DEVICE=1.
         * Hold slot0_borrow_guard across all subsequent staging allocations, copies, kernel, fence,
         * and cleanup so an OOM retry cannot trim slot 0 out from under live pointers. */
        if(!g_let_ring.slot[0].sync_borrowed && recv_bytes <= let_ring_slot_wire_cap()) {
            const int rc_r0 = let_ring_ensure_slot(0, recv_bytes > 0 ? recv_bytes : 1, (size_t) nblocks, stage_rid, rid_total_nodes);
            if(rc_r0 == -3) {return -3;}
            if(rc_r0 == 1) {
                slot0_borrow_guard.engage();
                buf_dev = g_let_ring.slot[0].dev_wire;
                blk_dev = g_let_ring.slot[0].dev_blk;
                bad_dev = g_let_ring.slot[0].dev_bad;
                if(stage_rid) {
                    f_rid_dev   = g_let_ring.slot[0].dev_rid;
                    rid_off_dev = g_let_ring.slot[0].dev_rid_off;
                }
                using_ring_slot0 = 1;
            }
        }
        /* Non-throwing decline: a device that cannot hold one more receive-buffer-sized block sends the install to the host.
         * If an internal pool trim recorded a controlled stop during allocation, abort with -3 instead of falling back. */
        if(!using_ring_slot0) {
            buf_dev = (unsigned char *) gizmo_gpu_alloc_device(recv_bytes > 0 ? recv_bytes : 1, "let_install_recv");
            if(gizmo_controlled_stop_local_reason() != NULL) {free_dev_bufs_unfenced(); return -3;}
            blk_dev = (struct let_install_block *) gizmo_gpu_alloc_device((size_t) nblocks * sizeof(struct let_install_block), "let_install_blocks");
            if(gizmo_controlled_stop_local_reason() != NULL) {free_dev_bufs_unfenced(); return -3;}
            bad_dev = (long long *) gizmo_gpu_alloc_device(sizeof(long long), "let_install_bad");
            if(gizmo_controlled_stop_local_reason() != NULL) {free_dev_bufs_unfenced(); return -3;}
            if(stage_rid)
            {
                f_rid_dev = (int *) gizmo_gpu_alloc_device(rid_total_nodes * sizeof(int), "let_install_rid");
                if(gizmo_controlled_stop_local_reason() != NULL) {free_dev_bufs_unfenced(); return -3;}
                rid_off_dev = (size_t *) gizmo_gpu_alloc_device((size_t) nblocks * sizeof(size_t), "let_install_rid_off");
                if(gizmo_controlled_stop_local_reason() != NULL) {free_dev_bufs_unfenced(); return -3;}
            }
        }
        if(!buf_dev || !blk_dev || !bad_dev || (stage_rid && (!f_rid_dev || !rid_off_dev)))
        {
            free_dev_bufs_unfenced();
            return -2;
        }
        if(!gizmo_gpu_copy_to_device_staged(buf_dev, recv_buf, recv_bytes))   /* the receive buffer is pageable and 1-2 GB: staged */
        {
            free_dev_bufs_unfenced();
            return -3; /* fail_staged already requested a controlled stop */
        }
        const Kokkos::DefaultExecutionSpace exec;
        auto *pin_blk = using_ring_slot0 && g_let_ring.slot[0].pin_blk_cap >= (size_t)nblocks ? g_let_ring.slot[0].pin_blk : nullptr;
        auto *pin_bad = using_ring_slot0 ? g_let_ring.slot[0].pin_bad : nullptr;
        using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        Kokkos::View<let_install_block *, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged> bto(blk_dev, (size_t)nblocks);
        if(pin_blk) {
            memcpy(pin_blk, blocks_host, (size_t)nblocks * sizeof(*pin_blk));
            Kokkos::deep_copy(exec, bto, Kokkos::View<const let_install_block *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(pin_blk, (size_t)nblocks));
        } else {
            Kokkos::deep_copy(exec, bto, Kokkos::View<const let_install_block *, Kokkos::HostSpace, Unmanaged>(blocks_host, (size_t)nblocks));
        }
        Kokkos::View<long long, GIZMO_KOKKOS_DEVICE_SPACE, Unmanaged> bad_v(bad_dev);
        if(pin_bad) {
            *pin_bad = none;
            Kokkos::deep_copy(exec, bad_v, Kokkos::View<const long long, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(pin_bad));
        } else {
            Kokkos::deep_copy(exec, bad_v, Kokkos::View<const long long, Kokkos::HostSpace, Unmanaged>(&none));
        }
        if(stage_rid)
        {
            Kokkos::View<size_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> odev(rid_off_dev, (size_t) nblocks);
            Kokkos::View<const size_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> ohost(rid_off_host.data(), (size_t) nblocks);
            Kokkos::deep_copy(exec, odev, ohost);
        }
        struct NODE    *No = Nodes;
        struct extNODE *Ex = Extnodes;
        int     *f_tag  = ForeignLeafTag;
        int     *f_type = ForeignLeafType;
        MyFloat *f_zeta = ForeignLeafZeta;
        MyFloat *f_soft = ForeignLeafSoft;
#ifdef LET_FOREIGN_LEAF_IDS
        MyIDType *f_id = ForeignLeafID;
        const int f_id_cap = foreign_id_cap;
#else
        (void) foreign_id_cap;
#endif
        int *f_rid = f_rid_dev;
        const size_t *rid_off_d = rid_off_dev;
        const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
        const int tree_base = host_all->TreeNodeIndexBase, max_nodes = MaxNodes, n_foreign = AllocatedForeignNodes;
        struct gpu_gravity_tree_soa_t mirror = *soa;   /* the mirror's arrays, captured by value */
        const unsigned char *buf = buf_dev;
        const struct let_install_block *blk = blk_dev;
        long long *bad = bad_dev;
        using InstallPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
        Kokkos::parallel_for("let_install_blocks", InstallPolicy(exec, nblocks, GIZMO_LET_INSTALL_TEAM_SIZE), KOKKOS_LAMBDA(const InstallPolicy::member_type &team) {
            const struct let_install_block b = blk[team.league_rank()];
            const size_t r_base = rid_off_d ? rid_off_d[team.league_rank()] : (size_t) 0;
            const unsigned char *kinds = buf + b.kinds_off;
            const unsigned char *payload = buf + b.payload_off, *end = buf + b.end_off;
            int failed = 0;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, b.j1 - b.j0), [&](const int q, long long &off, const bool final) {
                const int j = b.j0 + q;
                const int kind = (int) kinds[j];
                if(final)
                {
                    struct LETNodeWire rec;
                    let_wire_reader rd = {payload + off, end, 0};
                    if(!let_wire_decode(kind, rd, &rec, ti_build) || !let_wire_link_record(rec, b.lo, b.hi, b.exit_to, b.slot_base)) {failed = 1;}
                    else
                    {
                        const int abs_idx = b.slot_base + j;
                        No[abs_idx] = rec.node;
                        Ex[abs_idx] = rec.extnode;
                        const int foreign_slot = abs_idx - (tree_base + max_nodes);
                        if(f_tag && foreign_slot >= 0 && foreign_slot < n_foreign)
                        {
                            f_tag[foreign_slot]  = rec.leaf_tag;
                            f_type[foreign_slot] = rec.leaf_type;
                            f_zeta[foreign_slot] = rec.leaf_ags_zeta;
                            f_soft[foreign_slot] = rec.leaf_force_softening;
                        }
#ifdef LET_FOREIGN_LEAF_IDS
                        if(f_id && foreign_slot >= 0 && foreign_slot < f_id_cap) {f_id[foreign_slot] = rec.leaf_id;}
#endif
                        if(f_rid) {f_rid[r_base + (size_t) q] = rec.remote_id;}
                        struct gpu_gravity_tree_soa_t m = mirror;
                        mirror_put_imported_node(&m, abs_idx, &rec, tree_base, max_nodes);
                    }
                }
                off += (kind >= 0 && kind < LET_WIRE_KIND_COUNT) ? kind_sizes.bytes[kind] : 0;   /* planner validated kind in [1, LET_WIRE_KIND_COUNT) */
            });
            if(failed) {Kokkos::atomic_min(bad, (long long) team.league_rank());}
        });
        if(pin_bad) {
            Kokkos::deep_copy(exec, Kokkos::View<long long, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unmanaged>(pin_bad), bad_v);
        }
        exec.fence("let_install_blocks");
        if(gizmo_gpu_check_last_error("let_install_blocks", nblocks) != 0)
        {
            free_dev_bufs_unfenced();
            return -3;
        }
        {
            if(pin_bad) {bad_host = *pin_bad;}
            else {
                Kokkos::View<long long, Kokkos::HostSpace, Unmanaged> h(&bad_host);
                Kokkos::deep_copy(exec, h, bad_v);
                exec.fence("let_install_readback");
            }
            if(stage_rid && bad_host >= (long long) nblocks)
            {
                Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rhost(rid_stage_host.data(), rid_total_nodes);
                Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rdev(f_rid_dev, rid_total_nodes);
                Kokkos::deep_copy(exec, rhost, rdev);
                exec.fence("let_install_rid_readback");
                for(int b = 0; b < nblocks; b++)
                {
                    const int cnt = blocks_host[b].j1 - blocks_host[b].j0;
                    const size_t r_base = rid_off_host[(size_t) b];
                    const int slot_start = blocks_host[b].slot_base + blocks_host[b].j0 - (tree_base + max_nodes);
                    for(int q = 0; q < cnt; q++)
                    {
                        const int foreign_slot = slot_start + q;
                        if(foreign_slot >= 0 && foreign_slot < n_foreign && foreign_slot < foreign_remote_id_cap)
                        {
                            foreign_remote_id_host[foreign_slot] = rid_stage_host[r_base + (size_t) q];
                        }
                    }
                }
            }
        }
    }
    catch(...)
    {
        try { Kokkos::fence(g_let_install_recover_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gpu_let_install_blocks: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7712, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(7712, "gpu_let_install_blocks: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        free_dev_bufs_unfenced();
        gizmo_request_controlled_stop(7712, "gpu_let_install_blocks: device copy/launch/fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -3;
    }
    free_dev_bufs_unfenced();
    return (bad_host < (long long) nblocks) ? bad_host : -1;
}

struct LetInstallReadback {
    long long *bad_pair;
    const int *ids;
    const let_install_dev_block *blocks;
    int *remote_ids;
    int n_peers, n_blocks, first_slot, foreign_cap, remote_cap;

    long long status(int *bad_peer_out) const
    {
        if(gizmo_gpu_check_last_error("let_install_dev_decode", n_blocks) != 0) {return -3;}
        if(bad_pair[0] < (long long) n_peers) {
            if(bad_peer_out) {*bad_peer_out = (int) bad_pair[0];}
            return -4;
        }
        return bad_pair[1] < (long long) n_blocks ? bad_pair[1] : -1;
    }

    void publish_ids() const
    {
        if(ids) {
            for(int b = 0; b < n_blocks; ++b) {
                const auto &block = blocks[b];
                const int slot_start = block.slot_base + block.j0 - first_slot;
                for(int q = 0; q < block.j1 - block.j0; ++q) {
                    const int slot = slot_start + q;
                    if(slot >= 0 && slot < foreign_cap && slot < remote_cap) {
                        remote_ids[slot] = ids[block.rid_off + size_t(q)];
                    }
                }
            }
        }
    }
};

struct GpuLetInstallPipeline {
    Kokkos::DefaultExecutionSpace ex;
    GizmoGpuEvent completion;
    long long *pinned = nullptr;
    size_t pinned_bytes = 0;
    LetInstallReadback readback{};
    bool event_created = false;
    bool pending = false;

    ~GpuLetInstallPipeline() {
        completion.destroy();
        gizmo_gpu_free_pinned_host(pinned);
    }
};

static void let_install_window_recover(Kokkos::DefaultExecutionSpace &ex)
{
    try {ex.fence(g_let_install_recover_lbl);}
    catch(const std::exception &e) {
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "gpu_let_install_device_window: recovery fence failed: %s", e.what());
        gizmo_fatal_hard_exit_reviewed(7713, fmsg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(7713, "gpu_let_install_device_window: recovery fence failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    gizmo_request_controlled_stop(7713, "gpu_let_install_device_window: device copy/launch/completion failed",
                                  __FILE__, __LINE__, __FUNCTION__);
}

bool gpu_let_install_window_query(GpuLetInstallPipeline *pipeline, long long &result)
{
    const int completion = pipeline->completion.query();
    if(completion == GIZMO_GPU_EVENT_NOT_READY) {return false;}
    if(completion == GIZMO_GPU_EVENT_COMPLETE) {
        result = pipeline->readback.status(nullptr);
        if(result == -1) {pipeline->readback.publish_ids();}
    } else {
        let_install_window_recover(pipeline->ex);
        result = -3;
    }
    pipeline->pending = false;
    let_direct_install_pool.busy = false;
    return true;
}

void gpu_let_install_pipeline_close(GpuLetInstallPipeline *pipeline)
{
    delete pipeline;
}

static long long let_install_device_window(const unsigned char *d_recv_buf, size_t recv_bytes,
                                                   const struct let_install_dev_peer *peers_host, int n_peers,
                                                   const struct let_install_dev_block *blocks_host, int n_blocks,
                                                   integertime ti_build, struct let_wire_kind_sizes kind_sizes,
                                                   int foreign_id_cap, int *foreign_remote_id_host,
                                                   int foreign_remote_id_cap, int *bad_peer_out, bool chunked,
                                                   GpuLetInstallPipeline *pipeline = nullptr)
{
    if(bad_peer_out) {*bad_peer_out = -1;}
    if(n_peers <= 0 || n_blocks <= 0) {return -1;}
    if(!d_recv_buf || !peers_host || !blocks_host) {return -2;}
    auto &pool = let_direct_install_pool;
    if(pool.busy) {return -3;}
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(...) {
        gizmo_request_controlled_stop(7713, "gpu_let_install_device_window: All-mirror sync failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return -3;
    }
    if(gizmo_gpu_default_space_is_host()) {return -2;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {return -2;}

    /* O(n_peers + n_blocks) host descriptor bounds validation before launching any GPU kernel.  Every installed slot
     * [slot_base + j0, slot_base + j1) must lie inside the allocated foreign range of the AoS tree, inside the device
     * mirror's node capacity, and inside its foreign-leaf sidecar, since the decode kernel writes them unchecked. */
    const long long tree_base_ll = (long long) gizmo_host_all_ptr()->TreeNodeIndexBase;
    const long long foreign_lo   = tree_base_ll + (long long) MaxNodes;
    const long long foreign_hi   = foreign_lo + (long long) AllocatedForeignNodes;
    const long long mirror_hi    = tree_base_ll + (long long) gpu_gravity_tree_capacity();
    const long long sidecar_hi   = foreign_lo + (long long) soa->foreign_leaf_cap;
    int next_block = 0;
    for(int a = 0; a < n_peers; a++) {
        const struct let_install_dev_peer &p = peers_host[a];
        if(p.stream_off < 0 || p.span < 0 || p.rcount < 0 ||
           (size_t) p.stream_off > recv_bytes ||
           (size_t) p.span > recv_bytes - (size_t) p.stream_off ||
           (long long) p.rcount > p.span ||
           p.blk_begin != next_block || p.blk_begin > p.blk_end || p.blk_end > n_blocks) {
            if(bad_peer_out) {*bad_peer_out = a;}
            return -4;
        }
        next_block = p.blk_end;
    }
    if(next_block != n_blocks) {return -4;}
    for(int b = 0; b < n_blocks; b++) {
        const struct let_install_dev_block &blk = blocks_host[b];
        if(blk.peer_idx < 0 || blk.peer_idx >= n_peers) {
            if(bad_peer_out) {*bad_peer_out = 0;}
            return -4;
        }
        const struct let_install_dev_peer &p = peers_host[blk.peer_idx];
        const int origin = chunked && p.blk_begin < p.blk_end ? blocks_host[p.blk_begin].j0 : 0;
        if(b < p.blk_begin || b >= p.blk_end ||
           origin < 0 || blk.j0 < origin || blk.j0 > blk.j1 || blk.j1 - origin > p.rcount) {
            if(bad_peer_out) {*bad_peer_out = blk.peer_idx;}
            return -4;
        }
        if(blk.j1 > blk.j0) {
            const long long s_lo = (long long) blk.slot_base + (long long) blk.j0;
            const long long s_hi = (long long) blk.slot_base + (long long) blk.j1;
            if(s_lo < foreign_lo || s_hi > foreign_hi || s_hi > mirror_hi || s_hi > sidecar_hi) {
                if(bad_peer_out) {*bad_peer_out = blk.peer_idx;}
                return -4;
            }
        }
    }

    const int track_rid = (foreign_remote_id_host != NULL && foreign_remote_id_cap > 0);
    size_t rid_total_nodes = 0;
    for(int b = 0; b < n_blocks; b++) {
        const int cnt = blocks_host[b].j1 - blocks_host[b].j0;
        if(cnt > 0) {
            if(blocks_host[b].rid_off > size_t(-1) - size_t(cnt)) {return -4;}
            const size_t end_r = blocks_host[b].rid_off + size_t(cnt);
            if(end_r > rid_total_nodes) {rid_total_nodes = end_r;}
        }
    }
    if(rid_total_nodes > recv_bytes) {return -4;}  /* At least one kind byte per staged record. */
    const int stage_rid = (track_rid && rid_total_nodes > 0) ? 1 : 0;

    /* Host staging declared OUTSIDE try so catch fences before any destructor runs. */
    std::vector<int> rid_stage_host;
    long long bad_pair_local[2];
    long long *bad_pair_host = bad_pair_local;
    int *ids_host = nullptr;
    bool async = pipeline && pipeline->event_created;
    if(async) {
        try {
            const size_t bytes = sizeof(bad_pair_local) + (stage_rid ? rid_total_nodes * sizeof(int) : 0);
            if(bytes > pipeline->pinned_bytes) {
                gizmo_gpu_free_pinned_host(pipeline->pinned);
                pipeline->pinned = nullptr;
                pipeline->pinned_bytes = 0;
                const size_t used = gpu_let_pack_pinned_bytes() + let_mpi_recv_pinned_bytes() +
                                    gpu_let_install_pinned_bytes();
                if(used <= GIZMO_LET_TOTAL_PIN_CAP && bytes <= GIZMO_LET_TOTAL_PIN_CAP - used) {
                    pipeline->pinned = static_cast<long long *>(
                        gizmo_gpu_alloc_pinned_host(bytes, "let_direct_install_readback"));
                    if(pipeline->pinned) {pipeline->pinned_bytes = bytes;}
                }
            }
            async = pipeline->pinned != nullptr;
            if(async) {
                bad_pair_host = pipeline->pinned;
                if(stage_rid) {ids_host = reinterpret_cast<int *>(bad_pair_host + 2);}
            }
        } catch(...) {
            async = false;
            bad_pair_host = bad_pair_local;
            ids_host = nullptr;
        }
    }
    bad_pair_host[0] = n_peers;
    bad_pair_host[1] = n_blocks;
    if(stage_rid && !async) {
        try {
            rid_stage_host.resize(rid_total_nodes);
            ids_host = rid_stage_host.data();
        } catch(const std::bad_alloc &) {
            return -2;
        }
    }

    LetScratchLayout layout;
    const auto peers_off = layout.add<let_install_dev_peer>(n_peers);
    const auto blocks_off = layout.add<let_install_dev_block>(n_blocks);
    const auto blk_sz_off = layout.add<long long>(n_blocks);
    const auto pay_off_off = layout.add<long long>(n_blocks);
    const auto pay_end_off = layout.add<long long>(n_blocks);
    const auto bad_peer_off = layout.add<int>(n_peers);
    const auto bad_pair_off = layout.add<long long>(2);
    const auto rid_off = layout.add<int>(stage_rid ? rid_total_nodes : 0);

    LetScratchBorrow borrow(pool);
    PseudoPinBorrow pin_win_b;
    auto ex = async ? pipeline->ex : Kokkos::DefaultExecutionSpace{};
    try
    {
        const bool ready = pool.reserve(layout.bytes, "let_direct_install_scratch", chunked);
        if(gizmo_controlled_stop_local_reason()) {return -3;}
        if(!ready) {return -2;}
        auto *d_peers = reinterpret_cast<let_install_dev_peer *>(pool.data + peers_off);
        auto *d_blocks = reinterpret_cast<let_install_dev_block *>(pool.data + blocks_off);
        auto *d_blk_sz = reinterpret_cast<long long *>(pool.data + blk_sz_off);
        auto *d_pay_off = reinterpret_cast<long long *>(pool.data + pay_off_off);
        auto *d_pay_end = reinterpret_cast<long long *>(pool.data + pay_end_off);
        auto *d_bad_peer = reinterpret_cast<int *>(pool.data + bad_peer_off);
        auto *d_bad_pair = reinterpret_cast<long long *>(pool.data + bad_pair_off);
        auto *d_rid = stage_rid ? reinterpret_cast<int *>(pool.data + rid_off) : nullptr;

        using DevSpace = GIZMO_KOKKOS_DEVICE_SPACE;
        using Unm      = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        Kokkos::deep_copy(ex,
                          Kokkos::View<struct let_install_dev_peer *, DevSpace, Unm>(d_peers, (size_t) n_peers),
                          Kokkos::View<const struct let_install_dev_peer *, Kokkos::HostSpace, Unm>(peers_host, (size_t) n_peers));
        Kokkos::deep_copy(ex,
                          Kokkos::View<struct let_install_dev_block *, DevSpace, Unm>(d_blocks, (size_t) n_blocks),
                          Kokkos::View<const struct let_install_dev_block *, Kokkos::HostSpace, Unm>(blocks_host, (size_t) n_blocks));
        Kokkos::deep_copy(ex,
                          Kokkos::View<int *, DevSpace, Unm>(d_bad_peer, (size_t) n_peers), 0);
        Kokkos::deep_copy(ex,
                          Kokkos::View<long long *, DevSpace, Unm>(d_bad_pair, 2),
                          Kokkos::View<const long long *, Kokkos::HostSpace, Unm>(bad_pair_host, 2));

        const unsigned char *buf = d_recv_buf;
        const long long recv_bytes_ll = (long long) recv_bytes;

        /* Kernel 1a: validate kind bytes and sum payload bytes per block directly in d_recv_buf. */
        Kokkos::parallel_for("let_install_dev_blk_bytes",
                             Kokkos::TeamPolicy<>(ex, n_blocks, GIZMO_LET_INSTALL_TEAM_SIZE),
                             KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
            const int b = team.league_rank();
            const struct let_install_dev_block blk = d_blocks[b];
            const struct let_install_dev_peer  pr  = d_peers[blk.peer_idx];
            const unsigned char *kinds = buf + pr.stream_off;
            const int cnt = blk.j1 - blk.j0;
            long long blk_bytes = 0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, cnt), [&](const int q, long long &acc) {
                const int origin = chunked ? d_blocks[pr.blk_begin].j0 : 0;
                const int k = (int) kinds[blk.j0 - origin + q];
                const int sz = (k >= LET_WIRE_KIND_FULL && k < LET_WIRE_KIND_COUNT) ? kind_sizes.bytes[k] : 0;
                if(sz <= 0) {
                    Kokkos::atomic_max(&d_bad_peer[blk.peer_idx], 1);
                } else {
                    acc += (long long) sz;
                }
            }, blk_bytes);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                d_blk_sz[b] = blk_bytes;
            });
        });

        /* Kernel 1b: per-peer prefix scan of block payload offsets, exact span fit, and zero-pad check. */
        Kokkos::parallel_for("let_install_dev_peer_plan",
                             Kokkos::TeamPolicy<>(ex, n_peers, GIZMO_LET_INSTALL_TEAM_SIZE),
                             KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
            const int a = team.league_rank();
            const struct let_install_dev_peer pr = d_peers[a];
            const int nb = pr.blk_end - pr.blk_begin;
            const long long pay_base = pr.stream_off + (long long) pr.rcount;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, nb), [&](const int bi, long long &acc, const bool is_final) {
                const int b = pr.blk_begin + bi;
                const long long sz = d_blk_sz[b];
                if(is_final) {
                    d_pay_off[b] = pay_base + acc;
                    d_pay_end[b] = pay_base + acc + sz;
                }
                acc += sz;
            });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                int bad_p = d_bad_peer[a];
                if(!bad_p) {
                    const long long total_end = (nb > 0) ? d_pay_end[pr.blk_end - 1] : pay_base;
                    const long long used = total_end - pr.stream_off;
                    if(pr.stream_off < 0 || pr.span < 0 || pr.stream_off + pr.span > recv_bytes_ll ||
                       used < (long long) pr.rcount || used > pr.span ||
                       (pr.span - used) >= (long long) LET_WIRE_UNIT_BYTES) {
                        bad_p = 1;
                    } else {
                        for(long long q = used; q < pr.span; q++) {
                            if(buf[pr.stream_off + q] != 0) {
                                bad_p = 1;
                                break;
                            }
                        }
                    }
                }
                if(bad_p) {
                    Kokkos::atomic_min(&d_bad_pair[0], (long long) a);
                }
            });
        });

        /* Decode directly from the receive window. Planning has validated all
         * kind and span bounds before any node or identity write. Gate host AoS
         * writes on physical host foreign backing as well as the stale flag so
         * an intervening local-AoS lease can never cause OOB host writes. */
        const bool host_foreign_ready = (Nodes_base != NULL && Extnodes_base != NULL
                                         && force_tree_host_foreign_slots() >= AllocatedForeignNodes);
        const bool mirror_only = gpu_gravity_tree_host_aos_stale() || !host_foreign_ready;
        struct NODE    *No = !mirror_only ? Nodes : nullptr;
        struct extNODE *Ex = !mirror_only ? Extnodes : nullptr;
        int     *f_tag  = !mirror_only ? ForeignLeafTag  : nullptr;
        int     *f_type = !mirror_only ? ForeignLeafType : nullptr;
        MyFloat *f_zeta = !mirror_only ? ForeignLeafZeta : nullptr;
        MyFloat *f_soft = !mirror_only ? ForeignLeafSoft : nullptr;
#ifdef LET_FOREIGN_LEAF_IDS
        MyIDType *f_id = ForeignLeafID;
        const int f_id_cap = foreign_id_cap;
#else
        (void) foreign_id_cap;
#endif
        int *f_rid = d_rid;
        const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
        const int tree_base = host_all->TreeNodeIndexBase, max_nodes = MaxNodes, n_foreign = AllocatedForeignNodes;
        struct gpu_gravity_tree_soa_t mirror = *soa;
        Kokkos::parallel_for("let_install_dev_decode",
                             Kokkos::TeamPolicy<>(ex, n_blocks, GIZMO_LET_INSTALL_TEAM_SIZE),
                             KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
            if(d_bad_pair[0] < (long long) n_peers) {return;}
            const int b_idx = team.league_rank();
            const struct let_install_dev_block b = d_blocks[b_idx];
            const struct let_install_dev_peer pr = d_peers[b.peer_idx];
            const unsigned char *kinds   = buf + pr.stream_off;
            const int origin = chunked ? d_blocks[pr.blk_begin].j0 : 0;
            const unsigned char *payload = buf + d_pay_off[b_idx];
            const unsigned char *end     = buf + d_pay_end[b_idx];
            int failed = 0;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, b.j1 - b.j0), [&](const int q, long long &off, const bool is_final) {
                const int j = b.j0 + q;
                const int kind = (int) kinds[j - origin];
                if(is_final) {
                    const int abs_idx = b.slot_base + j, k = abs_idx - tree_base;
                    const int foreign_slot = k - max_nodes;
                    LetInstallIdentity rec;
                    LetInstallReader rd = {{payload + off, end, 0}};
                    if(!let_install_decode(kind, rd, ti_build, mirror, k, foreign_slot,
                                           No ? No + abs_idx : nullptr, Ex ? Ex + abs_idx : nullptr,
                                           b.lo, b.hi, b.exit_to, b.slot_base, rec)) {
                        failed = 1;
                    } else {
                        if(f_tag && f_type && f_zeta && f_soft && foreign_slot >= 0 && foreign_slot < n_foreign) {
                            f_tag[foreign_slot]  = rec.leaf_tag;
                            f_type[foreign_slot] = rec.leaf_type;
                            f_zeta[foreign_slot] = rec.leaf_ags_zeta;
                            f_soft[foreign_slot] = rec.leaf_force_softening;
                        }
#ifdef LET_FOREIGN_LEAF_IDS
                        if(f_id && foreign_slot >= 0 && foreign_slot < n_foreign && foreign_slot < f_id_cap) {
                            f_id[foreign_slot] = rec.leaf_id;
                        }
#endif
                        if(f_rid) {f_rid[b.rid_off + (size_t) q] = rec.remote_id;}
                    }
                }
                off += (kind >= 0 && kind < LET_WIRE_KIND_COUNT) ? (long long) kind_sizes.bytes[kind] : 0LL;
            });
            if(failed) {Kokkos::atomic_min(&d_bad_pair[1], (long long) b_idx);}
        });

        const LetInstallReadback readback = {bad_pair_host, ids_host, blocks_host, foreign_remote_id_host,
            n_peers, n_blocks, tree_base + max_nodes, n_foreign, foreign_remote_id_cap};
        if(async) {
            using Pinned = GIZMO_KOKKOS_PINNED_HOST_SPACE;
            Kokkos::deep_copy(ex, Kokkos::View<long long *, Pinned, Unm>(bad_pair_host, 2),
                              Kokkos::View<const long long *, DevSpace, Unm>(d_bad_pair, 2));
            if(stage_rid) {
                Kokkos::deep_copy(ex, Kokkos::View<int *, Pinned, Unm>(ids_host, rid_total_nodes),
                                  Kokkos::View<const int *, DevSpace, Unm>(d_rid, rid_total_nodes));
            }
            if(!GizmoGpuEvent::error_pending()) {
                if(!pipeline->completion.record(ex)) {
                    pipeline->readback = readback;
                    pipeline->pending = true;
                    borrow.deferred = true;
                    return -1;
                }
#ifdef KOKKOS_ENABLE_HIP
                (void) hipGetLastError();
#elif defined(KOKKOS_ENABLE_CUDA)
                (void) cudaGetLastError();
#endif
            }
            ex.fence();
            const long long result = readback.status(bad_peer_out);
            if(result == -1) {readback.publish_ids();}
            return result;
        }

        {
            long long *pin_bp = reinterpret_cast<long long *>(pin_win_b.acquire(2u * sizeof(long long)));
            if(pin_bp) {
                Kokkos::deep_copy(ex, Kokkos::View<long long *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_bp, 2),
                                  Kokkos::View<const long long *, DevSpace, Unm>(d_bad_pair, 2));
                ex.fence();
                bad_pair_host[0] = pin_bp[0];
                bad_pair_host[1] = pin_bp[1];
                pin_win_b.release();
            } else {
                Kokkos::deep_copy(ex, Kokkos::View<long long *, Kokkos::HostSpace, Unm>(bad_pair_host, 2),
                                  Kokkos::View<const long long *, DevSpace, Unm>(d_bad_pair, 2));
                ex.fence();
            }
        }
        const long long result = readback.status(bad_peer_out);
        if(result == -1 && stage_rid) {
            const size_t rid_bytes = (size_t) rid_total_nodes * sizeof(int);
            int *pin_rid = reinterpret_cast<int *>(pin_win_b.acquire(rid_bytes));
            if(pin_rid) {
                Kokkos::deep_copy(ex, Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_rid, rid_total_nodes),
                                  Kokkos::View<const int *, DevSpace, Unm>(d_rid, rid_total_nodes));
                ex.fence();
                memcpy(ids_host, pin_rid, rid_bytes);
            } else {
                Kokkos::deep_copy(ex, Kokkos::View<int *, Kokkos::HostSpace, Unm>(ids_host, rid_total_nodes),
                                  Kokkos::View<const int *, DevSpace, Unm>(d_rid, rid_total_nodes));
                ex.fence();
            }
            readback.publish_ids();
        }
        return result;
    }
    catch(...)
    {
        let_install_window_recover(ex);
        return -3;
    }
}

extern "C" long long gpu_let_install_device_window(const unsigned char *buf, size_t bytes,
    const let_install_dev_peer *peers, int np, const let_install_dev_block *blocks, int nb,
    integertime ti, let_wire_kind_sizes sizes, int id_cap, int *remote_ids, int remote_cap, int *bad_peer)
{
    return let_install_device_window(buf, bytes, peers, np, blocks, nb, ti, sizes,
                                     id_cap, remote_ids, remote_cap, bad_peer, false);
}

long long gpu_let_install_direct_chunks(const unsigned char *buf, size_t bytes,
    const let_install_dev_peer *peers, int np, const let_install_dev_block *blocks, int nb,
    integertime ti, let_wire_kind_sizes sizes, int id_cap, int *remote_ids, int remote_cap,
    GpuLetInstallPipeline **pipeline, bool *pending)
{
    if(pending) {*pending = false;}
    if(pipeline && pending && np > 0 && !*pipeline && !GizmoGpuEvent::error_pending()) {
        try {*pipeline = new GpuLetInstallPipeline;}
        catch(...) {*pipeline = nullptr;}
        if(*pipeline) {
            (*pipeline)->event_created = !(*pipeline)->completion.create();
            if(!(*pipeline)->event_created) {
                (void) gizmo_gpu_check_last_error("let_install_event_create", 0, -1, false);
            }
        }
    }
    auto *async = pipeline && pending ? *pipeline : nullptr;
    const long long result = let_install_device_window(buf, bytes, peers, np, blocks, nb, ti, sizes,
                                      id_cap, remote_ids, remote_cap, nullptr, true, async);
    if(async) {*pending = async->pending;}
    return result;
}

/* Each pair carries the local node index and a link or a subtree
 * weight (zero for an empty subtree). Only compact top-leaf metadata crosses the host boundary. */
int gpu_let_direct_topleaves(int *pairs, int count, int base, bool redirect, bool has_subtree, bool *capacity_refused)
{
    if(!count) {return 1;}
    if(!pairs || count < 0 || base != All.TreeNodeIndexBase) {return 0;}
    for(int i = 0; i < count; ++i) {
        const int64_t k = int64_t(pairs[2ULL * i]) - base;
        if(k < 0 || k >= NTopnodes || k >= Numnodestree) {return 0;}
    }
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || Numnodestree > gpu_gravity_tree_capacity() || !soa->sibling ||
       !soa->nextnode || (has_subtree && !soa->N_part)) {return 0;}
    using DevSpace = GIZMO_KOKKOS_DEVICE_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::DefaultExecutionSpace ex;
    auto &pool = let_direct_install_pool;
    LetScratchBorrow borrow(pool);
    PseudoPinBorrow pin_pairs_b;
    try {
        const size_t pair_bytes = 2ULL * (size_t) count * sizeof(int);
        if(!pool.reserve(pair_bytes, "let_direct_install_scratch")) {
            if(capacity_refused) {*capacity_refused = true;}
            return 0;
        }
        int *pin_pairs = reinterpret_cast<int *>(pin_pairs_b.acquire(pair_bytes));
        const auto device = Kokkos::View<int *, DevSpace, Unm>(reinterpret_cast<int *>(pool.data), 2ULL * count);
        if(pin_pairs) {
            memcpy(pin_pairs, pairs, pair_bytes);
            const auto pin_v = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_pairs, 2ULL * count);
            Kokkos::deep_copy(ex, device, pin_v);
        } else {
            const auto host = Kokkos::View<int *, Kokkos::HostSpace, Unm>(pairs, 2ULL * count);
            Kokkos::deep_copy(ex, device, host);
        }
        const int *sibling = soa->sibling;
        const long *npart = soa->N_part;
        int *next = soa->nextnode;
        Kokkos::parallel_for("let_direct_topleaves", Kokkos::RangePolicy<>(ex, 0, count), KOKKOS_LAMBDA(int i) {
            const int k = device(2ULL * i) - base;
            if(redirect) {next[k] = device(2ULL * i + 1);}
            else if(has_subtree) {
                const long n = npart[k];
                device(2ULL * i + 1) = (next[k] >= 0 && next[k] != sibling[k]) ? (n > 0 ? int(n) : 1) : 0;
            }
            else {device(2ULL * i + 1) = sibling[k];}
        });
        if(!redirect) {
            if(pin_pairs) {
                const auto pin_v = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_pairs, 2ULL * count);
                Kokkos::deep_copy(ex, pin_v, device);
            } else {
                const auto host = Kokkos::View<int *, Kokkos::HostSpace, Unm>(pairs, 2ULL * count);
                Kokkos::deep_copy(ex, host, device);
            }
        }
        ex.fence();
        if(gizmo_gpu_check_last_error("let_direct_topleaves", count) != 0) {return 0;}
        if(!redirect && pin_pairs) {memcpy(pairs, pin_pairs, pair_bytes);}
        return 1;
    } catch(...) {
        try {ex.fence(g_let_install_recover_lbl);}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7713, "LET topleaf recovery fence failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
}

/* Run after the foreign pseudo moments are installed. A top leaf that still
 * threads to a pseudo may be bypassed only with both emptiness proofs. */
int gpu_let_finalize_device_topleaves()
{
    const auto *soa = gpu_gravity_tree_soa();
    const int *nodes = gpu_peano_walk_domain_node_index(), *owners = gpu_peano_walk_domain_task();
    if(!soa || !nodes || !owners) {return 1;}
    const auto tree = *soa;
    const int base = gizmo_host_all_ptr()->TreeNodeIndexBase, max_nodes = MaxNodes;
    const int rank = ThisTask, count = NTopleaves;
    const long long pseudo = (long long) base + max_nodes + MaxForeignNodes;
    Kokkos::DefaultExecutionSpace ex;
    int invalid = INT_MAX;
    try {
        Kokkos::parallel_reduce("let_finalize_device_topleaves", Kokkos::RangePolicy<>(ex, 0, count),
            KOKKOS_LAMBDA(int t, int &bad) {
                if(!finalize_foreign_leaf(tree, nodes, owners, base, max_nodes, rank, count, pseudo, t) && t < bad) {bad = t;}
            }, Kokkos::Min<int>(invalid));
        if(gizmo_gpu_check_last_error("let_finalize_device_topleaves", count)) {return 1;}
    } catch(...) {
        try {ex.fence(g_let_install_recover_lbl);}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(7713, "LET finalize recovery fence failed", __FILE__, __LINE__, __FUNCTION__);
        }
        return 1;
    }
    if(invalid < INT_MAX) {
        report_invalid_foreign_leaf(invalid);
        return 1;
    }
    return 0;
}
