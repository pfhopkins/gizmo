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
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "gpu_gravity_tree.h"
#include "let_data.h"   /* ForeignLeaf{Tag,Type,Zeta}[] host sidecar (copied into the SoA below) */
#include "gpu_pseudo_update.h"
#include "forcetree.h"
#include "gravtree_moment_kernel.h"


/* ===================================================================== */
/* gpu_force_flag_localnodes                                             */
/* ===================================================================== */

extern "C" int gpu_force_flag_localnodes(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(NTopleaves <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags || !soa->father || !Nodes_base) {
        printf("gpu_force_flag_localnodes: SoA not ready\n");
        return 1;
    }

    int tree_base = All.TreeNodeIndexBase;
    unsigned int *bitflags_soa = soa->bitflags;
    int          *father_soa   = soa->father;
    struct NODE  *nodes        = Nodes_base;

    /* Copy DomainNodeIndex[0..NTopleaves) and this rank's local topleaf list
     * asynchronously to device storage on a single execution space stream so
     * all copies, flag walks, and the AoS bitflags writeback coalesce into
     * ONE fence with zero host->HBM reads. */
    int n_leaves = NTopleaves;
    using ExSp = Kokkos::DefaultExecutionSpace;
    using MemSp = ExSp::memory_space;
    ExSp ex;
    Kokkos::View<int*, Kokkos::HostSpace> dom_h(
        Kokkos::ViewAllocateWithoutInitializing("ps_dom_h"), n_leaves);
    for(int i = 0; i < n_leaves; i++) {dom_h[i] = DomainNodeIndex[i];}
    Kokkos::View<int*, MemSp> dom_d(
        Kokkos::ViewAllocateWithoutInitializing("ps_dom_d"), n_leaves);
    Kokkos::deep_copy(ex, dom_d, dom_h);

    /* Collect DomainNodeIndex values for topleaves owned by ThisTask.
     * These are exactly the leaves over which the DEPENDS_ON_LOCAL_ELEMENT
     * walk should start.  Keep local_h in function scope until ex.fence(). */
    int n_local = 0;
    for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
        int s = DomainStartList[ThisTask * All.DomainSegmentsPerRank + m];
        int e = DomainEndList[ThisTask * All.DomainSegmentsPerRank + m];
        if(e >= s) {n_local += e - s + 1;}
    }
    Kokkos::View<int*, Kokkos::HostSpace> local_h;
    Kokkos::View<int*, MemSp> local_d;
    if(n_local > 0) {
        local_h = Kokkos::View<int*, Kokkos::HostSpace>(
            Kokkos::ViewAllocateWithoutInitializing("ps_local_h"), n_local);
        int idx = 0;
        for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
            for(int i = DomainStartList[ThisTask * All.DomainSegmentsPerRank + m];
                    i <= DomainEndList[ThisTask * All.DomainSegmentsPerRank + m]; i++) {
                local_h[idx++] = DomainNodeIndex[i];
            }
        }
        local_d = Kokkos::View<int*, MemSp>(
            Kokkos::ViewAllocateWithoutInitializing("ps_local_d"), n_local);
        Kokkos::deep_copy(ex, local_d, local_h);
    }

    constexpr unsigned int TOPLEVEL_BIT  = (1u << BITFLAG_TOPLEVEL);
    constexpr unsigned int INTERNAL_BIT  = (1u << BITFLAG_INTERNAL_TOPLEVEL);
    constexpr unsigned int ANCESTOR_BITS = TOPLEVEL_BIT | INTERNAL_BIT;
    constexpr unsigned int DEPENDS_BIT   = (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT);

    /* Fused Pass 1+2: set BITFLAG_TOPLEVEL on each DomainNodeIndex[i], then walk
     * once up the parent chain setting both BITFLAG_TOPLEVEL and
     * BITFLAG_INTERNAL_TOPLEVEL on every strict ancestor.  father_soa[k] stores
     * the absolute parent index (>= tree_base) or -1 for the root. */
    Kokkos::parallel_for("flag_toplevel_and_internal",
                         Kokkos::RangePolicy<ExSp>(ex, 0, n_leaves),
                         KOKKOS_LAMBDA(int i) {
        int k_abs = dom_d(i);
        if(k_abs < tree_base) {return;}
        int k0 = k_abs - tree_base;
        Kokkos::atomic_fetch_or(&bitflags_soa[k0], TOPLEVEL_BIT);
        int p_abs = father_soa[k0];
        while(p_abs >= tree_base) {
            int k = p_abs - tree_base;
            unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], ANCESTOR_BITS);
            if((old & ANCESTOR_BITS) == ANCESTOR_BITS) {break;}
            p_abs = father_soa[k];
        }
    });

    /* Pass 3: BITFLAG_DEPENDS_ON_LOCAL_ELEMENT — walk from each topleaf
     * owned by ThisTask to root. */
    if(n_local > 0) {
        Kokkos::parallel_for("flag_depends_local",
                             Kokkos::RangePolicy<ExSp>(ex, 0, n_local),
                             KOKKOS_LAMBDA(int j) {
            int k_abs = local_d(j);
            while(k_abs >= tree_base) {
                int k = k_abs - tree_base;
                unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], DEPENDS_BIT);
                if(old & DEPENDS_BIT) {break;}
                k_abs = father_soa[k];
            }
        });
    }

    /* AoS writeback on device: mirror bitflags_soa[0..NTopnodes) -> Nodes_base[k].u.d.bitflags
     * so force_exchange_pseudodata and gpu_topnode_moment_resum read current bitflags from AoS
     * without single-threaded host reads of device-preferred HBM bitflags_soa. */
    if(NTopnodes > 0) {
        Kokkos::parallel_for("flag_writeback_aos",
                             Kokkos::RangePolicy<ExSp>(ex, 0, NTopnodes),
                             KOKKOS_LAMBDA(int k) {
            nodes[k].u.d.bitflags = bitflags_soa[k];
        });
    }

    ex.fence();
    gizmo_gpu_check_last_error("gpu_force_flag_localnodes", NTopnodes);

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
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_RT(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_SINK(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_CR(LOOP_HDR, K_EXPR, N_EXPR) \
        GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_DM(LOOP_HDR, K_EXPR, N_EXPR, E_EXPR) \
    } while(0)

#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_GAS(LOOP_HDR, K_EXPR, N_EXPR) \
    LOOP_HDR { const long _k = (K_EXPR); const struct NODE &_n = (N_EXPR); m->gasmass[_k] = (MyGravFloat) _n.gasmass; }
#else
#define GIZMO_TREE_MIRROR_PUT_MOMENTS_OPT_GAS(LOOP_HDR, K_EXPR, N_EXPR)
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

KOKKOS_INLINE_FUNCTION static void tree_mirror_put_moments_dev_(const struct gpu_gravity_tree_soa_t *m, long k,
                                                                const struct NODE &n, const struct extNODE &e)
{
    GIZMO_TREE_MIRROR_PUT_MOMENTS_WITH(/* single */, k, n, e);
}

/* ===================================================================== */
/* gpu_scatter_pseudo_to_soa                                             */
/* ===================================================================== */

extern "C" int gpu_scatter_pseudo_to_soa(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(NTopleaves <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !Nodes_base || !Extnodes_base) {printf("gpu_scatter_pseudo_to_soa: SoA null\n"); return 1;}

    int tree_base = All.TreeNodeIndexBase;

    /* Collect foreign-rank topleaf SoA indices and scatter AoS -> device-preferred
     * SoA in ONE GPU kernel instead of single-threaded host writes across 25+
     * disjoint HBM arrays (critical at high rank counts where NTopleaves ~ 5e5). */
    int n_foreign = 0;
    for(int ta = 0; ta < NTask; ta++) {
        if(ta == ThisTask) {continue;}
        for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
            int s = DomainStartList[ta * All.DomainSegmentsPerRank + m];
            int e = DomainEndList[ta * All.DomainSegmentsPerRank + m];
            if(e >= s) {n_foreign += e - s + 1;}
        }
    }
    if(n_foreign <= 0) {return 0;}

    using ExSp  = Kokkos::DefaultExecutionSpace;
    using MemSp = ExSp::memory_space;
    ExSp ex;
    Kokkos::View<int*, Kokkos::HostSpace> foreign_h(
        Kokkos::ViewAllocateWithoutInitializing("ps_foreign_h"), n_foreign);
    int idx = 0;
    for(int ta = 0; ta < NTask; ta++) {
        if(ta == ThisTask) {continue;}
        for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
            for(int i = DomainStartList[ta * All.DomainSegmentsPerRank + m];
                    i <= DomainEndList[ta * All.DomainSegmentsPerRank + m]; i++) {
                foreign_h[idx++] = DomainNodeIndex[i] - tree_base;
            }
        }
    }

    Kokkos::View<int*, MemSp> foreign_d(
        Kokkos::ViewAllocateWithoutInitializing("ps_foreign_d"), n_foreign);
    Kokkos::deep_copy(ex, foreign_d, foreign_h);

    const struct gpu_gravity_tree_soa_t soa_v = *soa;
    const struct NODE    *nodes    = Nodes_base;
    const struct extNODE *extnodes = Extnodes_base;

    Kokkos::parallel_for("scatter_pseudo_to_soa",
                         Kokkos::RangePolicy<ExSp>(ex, 0, n_foreign),
                         KOKKOS_LAMBDA(int q) {
        const int k = foreign_d(q);
        const struct NODE    &n = nodes[k];
        const struct extNODE &e = extnodes[k];
        /* Geometry: the owner may have grown this leaf to cover a particle it kept there, and
         * force_exchange_pseudodata_complete has just applied that length to the AoS node. */
        soa_v.len[k] = n.len;
        if(soa_v.node_ti) {soa_v.node_ti[k] = n.Ti_current;}   /* the time that length describes */
        /* Merge the MULTIPLEPARTICLES bit from the exchanged data;
         * preserve all topology bits already set by gpu_force_flag_localnodes. */
        soa_v.bitflags[k] = (soa_v.bitflags[k] & ~(1u << BITFLAG_MULTIPLEPARTICLES))
                          | (n.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES));
        tree_mirror_put_moments_dev_(&soa_v, k, n, e);
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        for(int t = 0; t < 6; t++) {
            soa_v.tidal_tensorps[(long)k * 6 + t] = (MyGravFloat) n.tidal_tensorps_prevstep.data[t];
        }
#endif
    });
    ex.fence();
    gizmo_gpu_check_last_error("scatter_pseudo_to_soa", n_foreign);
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
 * subtrees with OpenMP; SoA mirror is published in one GPU kernel afterwards).
 *
 * Called only for INTERNAL_TOPLEVEL nodes.  When frontier_depth > 0 and depth == frontier_depth,
 * the subtree was already resummed in the parallel phase and we return its precomputed excess.
 * Never calls endrun() directly so it is safe inside OpenMP regions; bad child indices set
 * *bad_child = 1 and the caller invokes endrun(6767) on the main thread. */
static double topnode_resum_node_aos_(int no_abs,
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
            child_excess = topnode_resum_node_aos_(p, tree_base, MaxNodes_, child_nominal_len,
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

    /* --- AoS write (SoA mirror is published in one GPU kernel after all topnodes finish) */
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
    return excess;
}

extern "C" int gpu_topnode_moment_resum(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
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
     * across OpenMP threads over CPU-resident AoS Nodes[]/Extnodes[], then finish
     * the tiny upper tree on the main thread with exact deterministic child order. */
    constexpr int MAX_RESUM_JOBS = 512;
    const int frontier_depth = (NTopnodes >= 4096) ? 3 : 2;
    struct ResumSubtreeJob jobs[MAX_RESUM_JOBS];
    int n_jobs = 0;
    int bad_child = 0;

    collect_resum_frontier_(root_abs, tree_base, MaxNodes_, DomainLen,
                            0, frontier_depth, jobs, &n_jobs, MAX_RESUM_JOBS, &bad_child);
    if(bad_child) {endrun(6767); return 0;}

    if(n_jobs > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_jobs > 1 && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopnodes))
#endif
        for(int j = 0; j < n_jobs; j++) {
            jobs[j].excess = topnode_resum_node_aos_(jobs[j].no_abs, tree_base, MaxNodes_,
                                                     jobs[j].nominal_len, &jobs[j].bad_child,
                                                     frontier_depth, 0, NULL, NULL);
        }
        for(int j = 0; j < n_jobs; j++) {
            if(jobs[j].bad_child) {endrun(6767); return 0;}
        }
        double frontier_excess[MAX_RESUM_JOBS];
        for(int j = 0; j < n_jobs; j++) {frontier_excess[j] = jobs[j].excess;}
        int cursor = 0;
        topnode_resum_node_aos_(root_abs, tree_base, MaxNodes_, DomainLen,
                                &bad_child, 0, frontier_depth, frontier_excess, &cursor);
        if(bad_child) {endrun(6767); return 0;}
    } else {
        topnode_resum_node_aos_(root_abs, tree_base, MaxNodes_, DomainLen,
                                &bad_child, 0, 0, NULL, NULL);
        if(bad_child) {endrun(6767); return 0;}
    }

    /* Publish all updated INTERNAL_TOPLEVEL topnodes from AoS -> device-preferred SoA
     * in ONE GPU kernel at HBM bandwidth instead of single-threaded host->HBM writes. */
    using ExSp = Kokkos::DefaultExecutionSpace;
    ExSp ex;
    const struct gpu_gravity_tree_soa_t soa_v = *soa;
    const struct NODE    *nodes    = Nodes_base;
    const struct extNODE *extnodes = Extnodes_base;
    constexpr unsigned int INTERNAL_BIT  = (1u << BITFLAG_INTERNAL_TOPLEVEL);
    constexpr unsigned int PUBLISH_FLAGS = (1u << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK;

    Kokkos::parallel_for("publish_topnode_resum",
                         Kokkos::RangePolicy<ExSp>(ex, 0, NTopnodes),
                         KOKKOS_LAMBDA(int k) {
        const struct NODE &n = nodes[k];
        if(!(n.u.d.bitflags & INTERNAL_BIT)) {return;}
        const struct extNODE &e = extnodes[k];
        if(n.len > soa_v.len[k]) {soa_v.len[k] = n.len;}
        soa_v.bitflags[k] = (soa_v.bitflags[k] & ~PUBLISH_FLAGS)
                          | (n.u.d.bitflags & PUBLISH_FLAGS);
        tree_mirror_put_moments_dev_(&soa_v, k, n, e);
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        for(int t = 0; t < 6; t++) {
            soa_v.tidal_tensorps[(long)k * 6 + t] = (MyGravFloat) n.tidal_tensorps_prevstep.data[t];
        }
#endif
    });
    ex.fence();
    gizmo_gpu_check_last_error("publish_topnode_resum", NTopnodes);

    return 0;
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
extern "C" void gpu_mirror_publish_imported_batch(struct gpu_gravity_tree_soa_t *m, int no_first,
                                                  const struct LETNodeWire *recs, int n)
{
    if(!m || !recs || n <= 0) {return;}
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
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int q = 0; q < n; q++) {
        const long base = (k0 + q) * 6;
        for(int t = 0; t < 6; t++) {m->tidal_tensorps[base + t] = (MyGravFloat) recs[q].node.tidal_tensorps_prevstep.data[t];}
    }
#endif
    for(int q = 0; q < n; q++) {m->foreign_leaf_tag[fs0 + q]  = recs[q].leaf_tag;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_type[fs0 + q] = recs[q].leaf_type;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_zeta[fs0 + q] = recs[q].leaf_ags_zeta;}
    for(int q = 0; q < n; q++) {m->foreign_leaf_soft[fs0 + q] = recs[q].leaf_force_softening;}
}

extern "C" int gpu_set_soa_nextnode(int abs_idx, int new_nextnode)
{
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->nextnode) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    soa->nextnode[k] = new_nextnode;
    return 0;
}

/* Sibling twin of gpu_set_soa_nextnode: mirror a single AoS sibling write into
 * the SoA node slot.  The walk reads node sibling/nextnode from the SoA, so any
 * host-side node-pointer fixup between tree builds (MAINTAIN_TREE_IN_REARRANGE)
 * must update both. */
extern "C" int gpu_set_soa_sibling(int abs_idx, int new_sibling)
{
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->sibling) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    soa->sibling[k] = new_sibling;
    return 0;
}

/* Bitflags twin of gpu_set_soa_nextnode: the gravity walks classify a node from its SoA bitflags, so a host-side change to a
 * node's flags after the mirror was filled must reach both. */
extern "C" int gpu_set_soa_bitflags(int abs_idx, unsigned int new_bitflags)
{
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(abs_idx);
    if(k < 0) {return 1;}
    soa->bitflags[k] = new_bitflags;
    return 0;
}

extern "C" int gpu_set_soa_foreign_leaf_tag(int abs_idx, int new_tag)
{
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->foreign_leaf_tag) {return 1;}
    const int fs = abs_idx - (All.TreeNodeIndexBase + MaxNodes);
    if(fs < 0 || fs >= soa->foreign_leaf_cap) {return 1;}
    soa->foreign_leaf_tag[fs] = new_tag;
    return 0;
}
