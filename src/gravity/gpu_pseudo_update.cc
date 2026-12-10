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
#include <exception>

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "gpu_gravity_tree.h"
#include "let_data.h"   /* ForeignLeaf{Tag,Type,Zeta}[] host sidecar (copied into the SoA below) */
#include "let_wire_codec.h"   /* the record decoder the device install shares with the host install */
#include "gpu_pseudo_update.h"
#include "forcetree.h"
#include "gravtree_moment_kernel.h"


/* ===================================================================== */
/* Persistent grow-only device staging pool for pseudodata pack/unpack   */
/* and local-node flagging, backed by gizmo_gpu_alloc_device().          */
/* ===================================================================== */
using PsMemSp = Kokkos::DefaultExecutionSpace::memory_space;
using PsUnmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

static int               *s_ps_dom_d    = NULL;
static size_t             s_ps_dom_cap  = 0;
static int               *s_ps_loc_d    = NULL;
static size_t             s_ps_loc_cap  = 0;
static int               *s_ps_nodes_d  = NULL;
static size_t             s_ps_nodes_cap = 0;
static struct DomainNODE *s_ps_wire_d   = NULL;
static size_t             s_ps_wire_cap = 0;
/* Grow-only device metadata staging for gpu_let_install_blocks (bounded by peak(nblocks) <= ceil(AllocatedForeignNodes/4096) + NTopleaves). */
static struct let_install_block *s_let_blk_d   = NULL;
static size_t                    s_let_blk_cap = 0;
static long long                *s_let_bad_d   = NULL;
static int                s_pseudo_soa_published = 0;

template<typename T>
static int ps_ensure_dev_buf_(T **ptr, size_t *cap, size_t need, const char *label)
{
    if(need == 0) {return 0;}
    if(*ptr && *cap >= need) {return 0;}
    if(*ptr) {gizmo_gpu_free_device(*ptr); *ptr = NULL; *cap = 0;}
    *ptr = (T *) gizmo_gpu_alloc_device(need * sizeof(T), label);
    if(!*ptr) {*cap = 0; return -1;}
    *cap = need;
    return 0;
}

extern "C" void gpu_pseudo_scratch_release(void)
{
    s_pseudo_soa_published = 0;
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {
        s_ps_dom_d = NULL; s_ps_dom_cap = 0;
        s_ps_loc_d = NULL; s_ps_loc_cap = 0;
        s_ps_nodes_d = NULL; s_ps_nodes_cap = 0;
        s_ps_wire_d = NULL; s_ps_wire_cap = 0;
        s_let_blk_d = NULL; s_let_blk_cap = 0;
        s_let_bad_d = NULL;
        return;
    }
    if(s_ps_dom_d)   {gizmo_gpu_free_device(s_ps_dom_d);   s_ps_dom_d   = NULL; s_ps_dom_cap   = 0;}
    if(s_ps_loc_d)   {gizmo_gpu_free_device(s_ps_loc_d);   s_ps_loc_d   = NULL; s_ps_loc_cap   = 0;}
    if(s_ps_nodes_d) {gizmo_gpu_free_device(s_ps_nodes_d); s_ps_nodes_d = NULL; s_ps_nodes_cap = 0;}
    if(s_ps_wire_d)  {gizmo_gpu_free_device(s_ps_wire_d);  s_ps_wire_d  = NULL; s_ps_wire_cap  = 0;}
    if(s_let_blk_d)  {gizmo_gpu_free_device(s_let_blk_d);  s_let_blk_d  = NULL; s_let_blk_cap  = 0;}
    if(s_let_bad_d)  {gizmo_gpu_free_device(s_let_bad_d);  s_let_bad_d  = NULL;}
}

extern "C" void gpu_pseudo_reset_soa_published(void)
{
    s_pseudo_soa_published = 0;
}

/* ===================================================================== */
/* gpu_force_flag_localnodes                                             */
/* ===================================================================== */

extern "C" int gpu_force_flag_localnodes(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(NTopleaves <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->bitflags || !soa->father) {
        printf("gpu_force_flag_localnodes: SoA not ready\n");
        return 1;
    }

    int tree_base = All.TreeNodeIndexBase;
    unsigned int *bitflags_soa = soa->bitflags;
    int          *father_soa   = soa->father;

    int n_leaves = NTopleaves;
    if(ps_ensure_dev_buf_(&s_ps_dom_d, &s_ps_dom_cap, (size_t) n_leaves, "ps_dom_d") != 0) {return 1;}
    Kokkos::View<int*, PsMemSp, PsUnmanaged> dom_d(s_ps_dom_d, n_leaves);
    Kokkos::deep_copy(dom_d, Kokkos::View<const int*, Kokkos::HostSpace, PsUnmanaged>(DomainNodeIndex, n_leaves));

    /* Collect DomainNodeIndex values for topleaves owned by ThisTask.
     * These are exactly the leaves over which the DEPENDS_ON_LOCAL_ELEMENT
     * walk should start. */
    int n_local = 0;
    for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
        int s = DomainStartList[ThisTask * All.DomainSegmentsPerRank + m];
        int e = DomainEndList[ThisTask * All.DomainSegmentsPerRank + m];
        if(e >= s) {n_local += e - s + 1;}
    }
    Kokkos::View<int*, PsMemSp, PsUnmanaged> local_d;
    if(n_local > 0) {
        Kokkos::View<int*, Kokkos::HostSpace> local_h(
            Kokkos::ViewAllocateWithoutInitializing("ps_local_h"), n_local);
        int idx = 0;
        for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
            for(int i = DomainStartList[ThisTask * All.DomainSegmentsPerRank + m];
                    i <= DomainEndList[ThisTask * All.DomainSegmentsPerRank + m]; i++) {
                local_h[idx++] = DomainNodeIndex[i];
            }
        }
        if(ps_ensure_dev_buf_(&s_ps_loc_d, &s_ps_loc_cap, (size_t) n_local, "ps_local_d") != 0) {return 1;}
        local_d = Kokkos::View<int*, PsMemSp, PsUnmanaged>(s_ps_loc_d, n_local);
        Kokkos::deep_copy(local_d, local_h);
    }

    constexpr unsigned int TOPLEVEL_BIT = (1u << BITFLAG_TOPLEVEL);
    constexpr unsigned int INTERNAL_BIT = (1u << BITFLAG_INTERNAL_TOPLEVEL);
    constexpr unsigned int DEPENDS_BIT  = (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT);

    /* Passes 1-3 + AoS bitflags writeback run in order on the default execution
     * stream. father_soa[k] holds absolute parent indices (>= tree_base) or -1
     * at the root. Pass 2 starts at each leaf's parent so top-leaves get only
     * BITFLAG_TOPLEVEL and not BITFLAG_INTERNAL_TOPLEVEL. */
    Kokkos::parallel_for("flag_toplevel", n_leaves, KOKKOS_LAMBDA(int i) {
        int k_abs = dom_d(i);
        while(k_abs >= tree_base) {
            int k = k_abs - tree_base;
            unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], TOPLEVEL_BIT);
            if(old & TOPLEVEL_BIT) {break;}
            k_abs = father_soa[k];
        }
    });

    Kokkos::parallel_for("flag_internal_toplevel", n_leaves, KOKKOS_LAMBDA(int i) {
        int k_abs = dom_d(i);
        if(k_abs < tree_base) {return;}
        k_abs = father_soa[k_abs - tree_base];
        while(k_abs >= tree_base) {
            int k = k_abs - tree_base;
            unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], INTERNAL_BIT);
            if(old & INTERNAL_BIT) {break;}
            k_abs = father_soa[k];
        }
    });

    if(n_local > 0) {
        Kokkos::parallel_for("flag_depends_local", n_local, KOKKOS_LAMBDA(int j) {
            int k_abs = local_d(j);
            while(k_abs >= tree_base) {
                int k = k_abs - tree_base;
                unsigned int old = Kokkos::atomic_fetch_or(&bitflags_soa[k], DEPENDS_BIT);
                if(old & DEPENDS_BIT) {break;}
                k_abs = father_soa[k];
            }
        });
    }

    if(NTopnodes > 0 && Nodes_base) {
        struct NODE *nodes_aos = Nodes_base;
        Kokkos::parallel_for("flag_local_aos_wb", NTopnodes, KOKKOS_LAMBDA(int k) {
            nodes_aos[k].u.d.bitflags = bitflags_soa[k];
        });
    }
    Kokkos::fence();
    gizmo_gpu_check_last_error("gpu_force_flag_localnodes", NTopnodes);

    return (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
}

/* The moment fields a node's mirror slot takes from its node record: mass, count, softening, the
 * kernel-length and velocity bounds, the centre of mass and its velocity, and every optional payload.
 * The same for an exchanged pseudo node and an imported node; geometry, time, flags and links differ
 * between those two writers and stay with each. */
static KOKKOS_INLINE_FUNCTION void tree_mirror_put_moments(struct gpu_gravity_tree_soa_t *m, long k,
                                           const struct NODE &n, const struct extNODE &e)
{
    m->mass[k]    = (MyGravFloat) n.u.d.mass;
    m->N_part[k]  = n.N_part;
    m->maxsoft[k] = (MyGravFloat) n.maxsoft;
    m->hmax[k]    = (MyGravFloat) e.hmax;
    m->vmax[k]    = (MyGravFloat) e.vmax;
    m->divVmax[k] = (MyGravFloat) e.divVmax;
    m->s[k]       = {(MyGravFloat) n.u.d.s[0], (MyGravFloat) n.u.d.s[1], (MyGravFloat) n.u.d.s[2]};
    m->node_vs[k] = {(MyGravFloat) e.vs[0], (MyGravFloat) e.vs[1], (MyGravFloat) e.vs[2]};
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    m->gasmass[k] = (MyGravFloat) n.gasmass;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {m->stellar_lum[k * N_RT_FREQ_BINS + b] = (MyGravFloat) n.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        m->chimes_stellar_lum_G0 [k * CHIMES_LOCAL_UV_NBINS + b] = n.chimes_stellar_lum_G0[b];
        m->chimes_stellar_lum_ion[k * CHIMES_LOCAL_UV_NBINS + b] = n.chimes_stellar_lum_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    m->rt_source_lum_s[k]  = {(MyGravFloat) n.rt_source_lum_s[0], (MyGravFloat) n.rt_source_lum_s[1], (MyGravFloat) n.rt_source_lum_s[2]};
    m->rt_source_lum_vs[k] = {(MyGravFloat) e.rt_source_lum_vs[0], (MyGravFloat) e.rt_source_lum_vs[1], (MyGravFloat) e.rt_source_lum_vs[2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    m->sink_lum[k]      = (MyGravFloat) n.sink_lum;
    m->sink_lum_grad[k] = {(MyGravFloat) n.sink_lum_grad[0], (MyGravFloat) n.sink_lum_grad[1], (MyGravFloat) n.sink_lum_grad[2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    m->cr_injection[k] = (MyGravFloat) n.cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    m->sink_mass[k] = (MyGravFloat) n.sink_mass;
    m->sink_pos[k]  = {(MyGravFloat) n.sink_pos[0], (MyGravFloat) n.sink_pos[1], (MyGravFloat) n.sink_pos[2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    m->N_SINK[k]   = n.N_SINK;
    m->sink_vel[k] = {(MyGravFloat) n.sink_vel[0], (MyGravFloat) n.sink_vel[1], (MyGravFloat) n.sink_vel[2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    m->sink_acc[k] = {(MyGravFloat) n.sink_acc[0], (MyGravFloat) n.sink_acc[1], (MyGravFloat) n.sink_acc[2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    m->MaxFeedbackVel[k] = (MyGravFloat) n.MaxFeedbackVel;
#endif
#endif
#ifdef DM_SCALARFIELD_SCREENING
    m->mass_dm[k] = (MyGravFloat) n.mass_dm;
    m->s_dm[k]    = {(MyGravFloat) n.s_dm[0], (MyGravFloat) n.s_dm[1], (MyGravFloat) n.s_dm[2]};
    m->vs_dm[k]   = {(MyGravFloat) e.vs_dm[0], (MyGravFloat) e.vs_dm[1], (MyGravFloat) e.vs_dm[2]};
#endif
}

/* ===================================================================== */
/* Device-side top-leaf pack / fused AoS+SoA foreign unpack              */
/* (uses SSOT pseudo_pack_one_leaf_ / pseudo_unpack_one_foreign_leaf_    */
/* from gpu_pseudo_update.h).                                            */
/* ===================================================================== */

extern "C" int gpu_pseudo_pack_own_leaves(struct DomainNODE *dst_host, const int *own_nodes_host, int n_own)
{
    if(n_own <= 0) {return 0;}
    if(gizmo_gpu_default_space_is_host()) {return -1;}
    if(!dst_host || !own_nodes_host || !Nodes_base || !Extnodes_base || Numnodestree <= 0) {return -1;}
    const size_t alloc_cap = (size_t)((NTopleaves > n_own) ? NTopleaves : n_own);
    if(ps_ensure_dev_buf_(&s_ps_nodes_d, &s_ps_nodes_cap, alloc_cap, "ps_pack_nodes_d") != 0) {return -1;}
    if(ps_ensure_dev_buf_(&s_ps_wire_d,  &s_ps_wire_cap,  alloc_cap, "ps_pack_wire_d")  != 0) {return -1;}

    Kokkos::View<int*, PsMemSp, PsUnmanaged> nodes_d(s_ps_nodes_d, n_own);
    Kokkos::View<struct DomainNODE*, PsMemSp, PsUnmanaged> wire_d(s_ps_wire_d, n_own);
    Kokkos::deep_copy(nodes_d, Kokkos::View<const int*, Kokkos::HostSpace, PsUnmanaged>(own_nodes_host, n_own));

    const int tree_base = All.TreeNodeIndexBase;
    const int num_nodes = Numnodestree;
    const struct NODE *src_nodes = Nodes_base;
    const struct extNODE *src_ext = Extnodes_base;

    int bad_count = 0;
    Kokkos::parallel_reduce("pseudo_pack_own", n_own, KOKKOS_LAMBDA(int k, int &bad_acc) {
        const int off = nodes_d(k) - tree_base;
        if(off < 0 || off >= num_nodes) {
            struct DomainNODE z = {};
            wire_d(k) = z;
            bad_acc += 1;
            return;
        }
        struct DomainNODE w = {};
        pseudo_pack_one_leaf_(w, src_nodes[off], src_ext[off]);
        wire_d(k) = w;
    }, bad_count);
    Kokkos::fence();
    gizmo_gpu_check_last_error("pseudo_pack_own", n_own);
    if(bad_count > 0) {
        printf("Task=%d gpu_pseudo_pack_own_leaves: %d out-of-range node indices (num_nodes=%d)\n",
               ThisTask, bad_count, num_nodes);
        fflush(stdout);
        endrun(90000091);
        return -1;
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {return -1;}

    Kokkos::deep_copy(Kokkos::View<struct DomainNODE*, Kokkos::HostSpace, PsUnmanaged>(dst_host, n_own), wire_d);
    return (gizmo_controlled_stop_local_reason() != NULL) ? -1 : 0;
}

extern "C" int gpu_pseudo_unpack_foreign_leaves(const struct DomainNODE *src_host, const int *nodes_host,
                                                int own_off, int own_count, int tot_leaves, int also_write_soa)
{
    s_pseudo_soa_published = 0;
    if(tot_leaves <= 0 || tot_leaves <= own_count) {
        if(also_write_soa) {s_pseudo_soa_published = 1;}
        return 0;
    }
    if(gizmo_gpu_default_space_is_host()) {return -1;}
    if(!src_host || !nodes_host || !Nodes_base || !Extnodes_base || Numnodestree <= 0) {return -1;}
    struct gpu_gravity_tree_soa_t *soa = also_write_soa ? gpu_gravity_tree_soa() : NULL;
    if(also_write_soa && (!soa || gpu_gravity_tree_capacity() < Numnodestree)) {return -1;}

    if(ps_ensure_dev_buf_(&s_ps_nodes_d, &s_ps_nodes_cap, (size_t) tot_leaves, "ps_unpack_nodes_d") != 0) {return -1;}
    if(ps_ensure_dev_buf_(&s_ps_wire_d,  &s_ps_wire_cap,  (size_t) tot_leaves, "ps_unpack_wire_d")  != 0) {return -1;}

    Kokkos::View<int*, PsMemSp, PsUnmanaged> nodes_d(s_ps_nodes_d, tot_leaves);
    Kokkos::View<struct DomainNODE*, PsMemSp, PsUnmanaged> wire_d(s_ps_wire_d, tot_leaves);
    Kokkos::deep_copy(nodes_d, Kokkos::View<const int*, Kokkos::HostSpace, PsUnmanaged>(nodes_host, tot_leaves));
    Kokkos::deep_copy(wire_d,  Kokkos::View<const struct DomainNODE*, Kokkos::HostSpace, PsUnmanaged>(src_host, tot_leaves));

    const int tree_base = All.TreeNodeIndexBase;
    const int num_nodes = Numnodestree;
    const int own_end   = own_off + own_count;
    struct NODE *dst_nodes = Nodes_base;
    struct extNODE *dst_ext = Extnodes_base;
    struct gpu_gravity_tree_soa_t soa_v = {};
    if(soa) {soa_v = *soa;}
    const int do_soa = (soa != NULL) ? 1 : 0;

    int bad_count = 0;
    Kokkos::parallel_reduce("pseudo_unpack_foreign", tot_leaves, KOKKOS_LAMBDA(int k, int &bad_acc) {
        if(k >= own_off && k < own_end) {return;}
        const int off = nodes_d(k) - tree_base;
        if(off < 0 || off >= num_nodes) {bad_acc += 1; return;}
        struct NODE &nd = dst_nodes[off];
        struct extNODE &ex = dst_ext[off];
        pseudo_unpack_one_foreign_leaf_(wire_d(k), nd, ex);
        if(do_soa) {
            soa_v.len[off] = nd.len;
            if(soa_v.node_ti) {soa_v.node_ti[off] = nd.Ti_current;}
            soa_v.bitflags[off] = (soa_v.bitflags[off] & ~(1u << BITFLAG_MULTIPLEPARTICLES))
                                | (nd.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES));
            struct gpu_gravity_tree_soa_t m_local = soa_v;
            tree_mirror_put_moments(&m_local, off, nd, ex);
        }
    }, bad_count);
    Kokkos::fence();
    gizmo_gpu_check_last_error("pseudo_unpack_foreign", tot_leaves);
    if(bad_count > 0) {
        printf("Task=%d gpu_pseudo_unpack_foreign_leaves: %d out-of-range node indices (num_nodes=%d)\n",
               ThisTask, bad_count, num_nodes);
        fflush(stdout);
        endrun(90000092);
        return -1;
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {return -1;}

    if(do_soa) {s_pseudo_soa_published = 1;}
    return 0;
}

/* ===================================================================== */
/* gpu_scatter_pseudo_to_soa                                             */
/* ===================================================================== */

extern "C" int gpu_scatter_pseudo_to_soa(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(s_pseudo_soa_published) {
        s_pseudo_soa_published = 0;
        return 0;
    }
    if(NTopleaves <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {printf("gpu_scatter_pseudo_to_soa: SoA null\n"); return 1;}

    int tree_base = All.TreeNodeIndexBase;

    /* Copy the just-exchanged AoS foreign pseudo moments → SoA for all
     * foreign-rank topleaves.  This is O(NTopleaves) and runs on the host;
     * the SoA lives in UVM so host writes are visible after a Kokkos::fence.
     * Local (ThisTask) topleaves were already correct in SoA from
     * gpu_moment_refresh; we skip them here. */
    for(int ta = 0; ta < NTask; ta++) {
        if(ta == ThisTask) {continue;}
        for(int m = 0; m < All.DomainSegmentsPerRank; m++) {
            for(int i = DomainStartList[ta * All.DomainSegmentsPerRank + m];
                    i <= DomainEndList[ta * All.DomainSegmentsPerRank + m]; i++) {
                int no = DomainNodeIndex[i];
                int k  = no - tree_base;
                /* Geometry: the owner may have grown this leaf to cover a particle it kept there, and
                 * force_exchange_pseudodata_complete has just applied that length to the AoS node. */
                soa->len[k]     = Nodes[no].len;
                if(soa->node_ti) {soa->node_ti[k] = Nodes[no].Ti_current;}   /* the time that length describes */
                /* Merge the MULTIPLEPARTICLES bit from the exchanged data;
                 * preserve all topology bits already set by gpu_force_flag_localnodes. */
                soa->bitflags[k] = (soa->bitflags[k] & ~(1u << BITFLAG_MULTIPLEPARTICLES))
                                 | (Nodes[no].u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES));
                tree_mirror_put_moments(soa, k, Nodes[no], Extnodes[no]);
            }
        }
    }
    return 0;
}

/* ===================================================================== */
/* gpu_topnode_moment_resum                                              */
/* ===================================================================== */

/* Read one (already finalized, i.e. normalized) child topnode's moments out of the SoA into the
 * shared moment kernel's by-value accumulator, casting to the plain MyFloat venue type.  Mirrors the
 * per-child SoA reads the accumulate loop used to do inline; moment_source_from_child_normalized then
 * re-weights the COM-vector payloads by the child's own mass / luminosity / sink-mass. */
static moment_node_accum<MyFloat> topnode_child_accum_(const struct gpu_gravity_tree_soa_t *soa, int pk)
{
    moment_node_accum<MyFloat> c = {};
    c.mass    = (MyFloat) soa->mass[pk];
    c.s       = Vec3<MyFloat>{(MyFloat)soa->s[pk][0], (MyFloat)soa->s[pk][1], (MyFloat)soa->s[pk][2]};
    c.vs      = Vec3<MyFloat>{(MyFloat)soa->node_vs[pk][0], (MyFloat)soa->node_vs[pk][1], (MyFloat)soa->node_vs[pk][2]};
    c.Npart   = soa->N_part[pk];
    c.hmax    = (MyFloat) soa->hmax[pk];
    c.vmax    = (MyFloat) soa->vmax[pk];
    c.divVmax = (MyFloat) soa->divVmax[pk];
    c.maxsoft = (MyFloat) soa->maxsoft[pk];
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    c.gasmass = (MyFloat) soa->gasmass[pk];
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {c.stellar_lum[b] = (MyFloat) soa->stellar_lum[(long)pk * N_RT_FREQ_BINS + b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        c.chimes_G0 [b] = soa->chimes_stellar_lum_G0 [(long)pk * CHIMES_LOCAL_UV_NBINS + b];
        c.chimes_ion[b] = soa->chimes_stellar_lum_ion[(long)pk * CHIMES_LOCAL_UV_NBINS + b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    c.rt_s  = Vec3<MyFloat>{(MyFloat)soa->rt_source_lum_s[pk][0],  (MyFloat)soa->rt_source_lum_s[pk][1],  (MyFloat)soa->rt_source_lum_s[pk][2]};
    c.rt_vs = Vec3<MyFloat>{(MyFloat)soa->rt_source_lum_vs[pk][0], (MyFloat)soa->rt_source_lum_vs[pk][1], (MyFloat)soa->rt_source_lum_vs[pk][2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    c.sink_lum      = (MyFloat) soa->sink_lum[pk];
    c.sink_lum_grad = Vec3<MyFloat>{(MyFloat)soa->sink_lum_grad[pk][0], (MyFloat)soa->sink_lum_grad[pk][1], (MyFloat)soa->sink_lum_grad[pk][2]};
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    c.cr_inject = (double) soa->cr_injection[pk];
#endif
#ifdef SINK_CALC_DISTANCES
    c.sink_mass = (MyFloat) soa->sink_mass[pk];
    c.sink_pos  = Vec3<MyFloat>{(MyFloat)soa->sink_pos[pk][0], (MyFloat)soa->sink_pos[pk][1], (MyFloat)soa->sink_pos[pk][2]};
#if defined(SINK_NODE_MOTION_TRACKED)
    c.N_SINK   = soa->N_SINK[pk];
    c.sink_vel = Vec3<MyFloat>{(MyFloat)soa->sink_vel[pk][0], (MyFloat)soa->sink_vel[pk][1], (MyFloat)soa->sink_vel[pk][2]};
#endif
#if defined(SPECIAL_POINT_MOTION)
    c.sink_acc = Vec3<MyFloat>{(MyFloat)soa->sink_acc[pk][0], (MyFloat)soa->sink_acc[pk][1], (MyFloat)soa->sink_acc[pk][2]};
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    c.max_fbvel = (MyFloat) soa->MaxFeedbackVel[pk];
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {c.tidal[t] = (MyFloat) soa->tidal_tensorps[(long)pk * 6 + t];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
    c.mass_dm = (MyFloat) soa->mass_dm[pk];
    c.s_dm    = Vec3<MyFloat>{(MyFloat)soa->s_dm[pk][0], (MyFloat)soa->s_dm[pk][1], (MyFloat)soa->s_dm[pk][2]};
    c.vs_dm   = Vec3<MyFloat>{(MyFloat)soa->vs_dm[pk][0], (MyFloat)soa->vs_dm[pk][1], (MyFloat)soa->vs_dm[pk][2]};
#endif
    return c;
}

/* Recursive SoA-native replacement for force_treeupdate_pseudos.
 * Reads moments from soa->* for the 8 children (topnode tree children)
 * of `no_abs`, re-sums them, and writes the result back to soa->[no_k].
 * Also writes back to AoS Nodes[no_abs] / Extnodes[no_abs] for
 * any CPU code that may read them.
 *
 * Called only for INTERNAL_TOPLEVEL nodes (the caller checks the bit
 * before descending).  Topleaf topnodes are never passed here; their
 * moments are read directly by the caller and accumulated. */
/* nominal_len is this node's sidelength in the top tree as force_create_empty_nodes built it: the
 * root spans DomainLen and every child is exactly half its parent.  It is carried down rather than
 * read back because the node's own length may already have been grown.
 *
 * Returns how much this node's subtree needs beyond its nominal cube.  A top-leaf that was grown to
 * cover a particle kept there needs its ancestors grown by the same amount: a child of half-width
 * h_nominal + g sits at offset len/4 inside a parent of nominal half-width len/2, so the parent needs
 * half-width len/2 + g -- the excess passes upward unchanged, and a node takes the largest of its
 * children's.  Every rank runs this over the same exchanged lengths, so the replicated top tree comes
 * out the same on all of them. */
static double topnode_resum_node_(int no_abs,
                                  struct gpu_gravity_tree_soa_t *soa,
                                  int tree_base, int MaxNodes_, double nominal_len)
{
    int no_k = no_abs - tree_base;   /* 0-based SoA index of `no_abs` */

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

    /* Walk 8 children via nextnode + sibling.  For INTERNAL_TOPLEVEL topnodes,
     * nextnode points to the first of 8 topnode children; sibling links them.
     * Mirrors the force_treeupdate_pseudos loop (forcetree.cc:1292-1360). */
    /* Point the shared moment kernel's ref at this node's local accumulators. The accumulate loop
     * below adds each (normalized) child's re-weighted contribution through moment_accum_add_child_
     * normalized; the normalize + store blocks that follow are untouched (finalize unifies in c2). */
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

    int p = soa->nextnode[no_k];   /* first child (absolute index) */
    for(int j = 0; j < 8; j++) {
        if(p < tree_base || p >= tree_base + MaxNodes_) {endrun(6767); return excess;}  /* soft bad-stop: skip OOB SoA read; partial resum drains at next poll */
        int pk = p - tree_base;

        /* Recurse if this child is also an internal topnode. */
        double child_excess;
        if(soa->bitflags[pk] & (1u << BITFLAG_INTERNAL_TOPLEVEL)) {
            child_excess = topnode_resum_node_(p, soa, tree_base, MaxNodes_, child_nominal_len);
        } else {
            child_excess = (double) soa->len[pk] - child_nominal_len;
        }
        if(child_excess > excess) {excess = child_excess;}

        /* Accumulate this (now-finalized) child's re-weighted moments. */
        moment_node_accum<MyFloat> child = topnode_child_accum_(soa, pk);
        moment_accum_add_child_normalized<moment_plain_ops, MyFloat>(acc_ref, child);

        /* Types present below this child.  Gathered here rather than through the moment kernel
         * because acc_ref.bitflags is null at this venue, and re-derived from the children every
         * time rather than accumulated onto what the node already held: this routine also runs on
         * a reused tree, where the previous value can name a type that has since gone. */
        child_types |= NODE_TYPE_PRESENCE(soa->bitflags[pk]);

        /* Per-type h band is host-AoS-only (not in the SoA moment kernel): max over
         * the 8 children's Extnodes bands.  The child is finalized here -- a topleaf
         * carries its cross-rank-applied band (force_exchange_pseudodata_complete), an
         * internal topnode its just-resummed band (recursion above).  Mirrors the CPU
         * force_treeupdate_pseudos up-propagation (forcetree.cc:1197,1320). */
        for(int t = 0; t < 6; t++) {
            if(Extnodes[p].hmax_per_type[t] > hmax_per_type[t]) {hmax_per_type[t] = Extnodes[p].hmax_per_type[t];}
        }

        p = soa->sibling[pk];   /* advance to next sibling */
    }

    /* Normalize the mass-weighted sums in place (COM-style fields divide, tidal keeps its
     * reciprocal-multiply); the sink-distance COM accumulators (sink_pos / sink_vel / sink_acc) are
     * normalized in place here, so the stores below write them directly. acc_ref.bitflags is null;
     * the multiple-particles bit is set just below and applied to both the SoA and AoS bitflags. */
    moment_finalize<MyFloat>(acc_ref, Vec3<MyFloat>{(MyFloat)Nodes[no_abs].center[0],
                                                    (MyFloat)Nodes[no_abs].center[1],
                                                    (MyFloat)Nodes[no_abs].center[2]});

    {   /* Carry this node's own length into what it reports upward: on a reused tree it may already
           exceed nominal, and a parent that did not hear about it would bound less than its contents. */
        const double own_excess = (double) soa->len[no_k] - nominal_len;
        if(own_excess > excess) {excess = own_excess;}
    }

    if(count_particles > 1) {multiple_flag = (1 << BITFLAG_MULTIPLEPARTICLES);}

    /* A top-leaf another rank owns contributes nothing here: this rank holds no particles below it,
     * so its own bits are clear, and the LET never writes any.  That is what keeps the field
     * meaning "present AND owned here", which is what the device walks ask. */
    const unsigned int child_types_field =
        (child_types << BITFLAG_TYPEPRESENT_SHIFT) & BITFLAG_TYPEPRESENT_MASK;

    /* --- write SoA -------------------------------------------------- */
    /* Only ever upward.  This routine also runs on a tree that is being reused, whose lengths already
       carry the growth force_drift_node applied for how far the contents can have moved since the
       build; assigning here would throw that away. */
    {
        const MyFloat wanted = (MyFloat)(nominal_len + excess);
        if(wanted > soa->len[no_k]) {soa->len[no_k] = wanted;}
    }
    soa->mass[no_k]    = (MyGravFloat) mass;
    soa->s[no_k]       = {(MyGravFloat)s[0], (MyGravFloat)s[1], (MyGravFloat)s[2]};
    soa->node_vs[no_k] = {(MyGravFloat)vs[0], (MyGravFloat)vs[1], (MyGravFloat)vs[2]};
    soa->N_part[no_k]  = count_particles;
    soa->hmax[no_k]    = (MyGravFloat) hmax;
    soa->vmax[no_k]    = (MyGravFloat) vmax;
    soa->divVmax[no_k] = (MyGravFloat) divVmax;
    soa->maxsoft[no_k] = (MyGravFloat) maxsoft;
    soa->bitflags[no_k] = (soa->bitflags[no_k] & ~((1u << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK))
                        | (unsigned int) multiple_flag | child_types_field;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    soa->gasmass[no_k] = (MyGravFloat) gasmass;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    soa->cr_injection[no_k] = (MyGravFloat) cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {
        soa->stellar_lum[(long)no_k * N_RT_FREQ_BINS + b] = (MyGravFloat) stellar_lum[b];
    }
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        soa->chimes_stellar_lum_G0 [(long)no_k * CHIMES_LOCAL_UV_NBINS + b] = chimes_G0[b];
        soa->chimes_stellar_lum_ion[(long)no_k * CHIMES_LOCAL_UV_NBINS + b] = chimes_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    soa->rt_source_lum_s[no_k]  = {(MyGravFloat)rt_s[0],
                                    (MyGravFloat)rt_s[1],
                                    (MyGravFloat)rt_s[2]};
    soa->rt_source_lum_vs[no_k] = {(MyGravFloat)rt_vs[0],
                                    (MyGravFloat)rt_vs[1],
                                    (MyGravFloat)rt_vs[2]};
#endif
#ifdef SINK_PHOTONMOMENTUM
    soa->sink_lum[no_k]      = (MyGravFloat) sink_lum;
    soa->sink_lum_grad[no_k] = {(MyGravFloat)sink_lum_grad[0],
                                  (MyGravFloat)sink_lum_grad[1],
                                  (MyGravFloat)sink_lum_grad[2]};
#endif
#ifdef SINK_CALC_DISTANCES
    soa->sink_mass[no_k] = (MyGravFloat) sink_mass;
    if(sink_mass > 0) {
        soa->sink_pos[no_k] = {(MyGravFloat)sink_pos[0], (MyGravFloat)sink_pos[1], (MyGravFloat)sink_pos[2]};
#if defined(SINK_NODE_MOTION_TRACKED)
        soa->N_SINK[no_k] = N_SINK;
        soa->sink_vel[no_k] = {(MyGravFloat)sink_vel[0], (MyGravFloat)sink_vel[1], (MyGravFloat)sink_vel[2]};
#ifdef SPECIAL_POINT_MOTION
        soa->sink_acc[no_k] = {(MyGravFloat)sink_acc[0], (MyGravFloat)sink_acc[1], (MyGravFloat)sink_acc[2]};
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        soa->MaxFeedbackVel[no_k] = (MyGravFloat) max_fbvel;
#endif
#endif
    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
    soa->mass_dm[no_k] = (MyGravFloat) mass_dm;
    soa->s_dm[no_k]    = {(MyGravFloat)s_dm[0], (MyGravFloat)s_dm[1], (MyGravFloat)s_dm[2]};
    soa->vs_dm[no_k]   = {(MyGravFloat)vs_dm[0], (MyGravFloat)vs_dm[1], (MyGravFloat)vs_dm[2]};
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {soa->tidal_tensorps[(long)no_k * 6 + t] = (MyGravFloat) tidal_tensorps_prevstep.data[t];}
#endif

    /* --- AoS writeback (mirrors gpu_moment_refresh fused AoS writeback for topnodes) */
    if((MyFloat)(nominal_len + excess) > Nodes[no_abs].len) {Nodes[no_abs].len = (MyFloat)(nominal_len + excess);}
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
    if(!soa || !soa->bitflags || !soa->nextnode || !soa->sibling) {
        printf("gpu_topnode_moment_resum: SoA not ready\n");
        return 1;
    }

    int tree_base  = All.TreeNodeIndexBase;
    int MaxNodes_ = MaxNodes;

    /* Start the recursive resum from the tree root (absolute index tree_base,
     * SoA index 0).  The root is always INTERNAL_TOPLEVEL when NTask > 1.
     * With NTask == 1 the root is the single topleaf — no resum needed. */
    int root_abs = All.TreeNodeIndexBase;
    int root_k   = 0;
    if(soa->bitflags[root_k] & (1u << BITFLAG_INTERNAL_TOPLEVEL)) {
        topnode_resum_node_(root_abs, soa, tree_base, MaxNodes_, DomainLen);
    }

    return 0;
}

/* ===================================================================== */
/* gpu_mirror_publish_imported_node                                      */
/*                                                                       */
/* Mirror one imported node's decoded record into its SoA slot, and its  */
/* leaf identity into the foreign-indexed identity mirror.  The LET      */
/* install calls it for each record as it is decoded, so the copy runs   */
/* inside the install's parallel decode on the host.  The install has    */
/* checked that the mirror holds every slot of the import.  The          */
/* record's links are final: rebased, and its exits resolved to the      */
/* local topleaf.                                                        */
/* ===================================================================== */
/* One imported node into its mirror slot (k = no - tree_base) and identity slot (no - (tree_base + max_nodes)); the host install
   (gpu_mirror_publish_imported_node) and the device install (gpu_let_install_blocks) both write through this. */
static KOKKOS_INLINE_FUNCTION void mirror_put_imported_node(struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec,
                                                           int tree_base, int max_nodes)
{
    const long k = no - tree_base;   /* SoA index = MaxNodes + foreign slot */
    const struct NODE    &n = rec->node;
    const struct extNODE &e = rec->extnode;
    m->center[k] = n.center;
    m->len[k]    = n.len;
    tree_mirror_put_moments(m, k, n, e);
    if(m->node_ti) {m->node_ti[k] = n.Ti_current;}
    m->bitflags[k] = n.u.d.bitflags;
    m->sibling[k]  = n.u.d.sibling;
    m->nextnode[k] = n.u.d.nextnode;
    m->father[k]   = n.u.d.father;
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int t = 0; t < 6; t++) {m->tidal_tensorps[k * 6 + t] = (MyGravFloat) n.tidal_tensorps_prevstep.data[t];}
#endif
    /* the identity mirror is indexed by the foreign slot, not by the SoA index */
    const int foreign_slot = no - (tree_base + max_nodes);
    m->foreign_leaf_tag[foreign_slot]  = rec->leaf_tag;
    m->foreign_leaf_type[foreign_slot] = rec->leaf_type;
    m->foreign_leaf_zeta[foreign_slot] = rec->leaf_ags_zeta;
    m->foreign_leaf_soft[foreign_slot] = rec->leaf_force_softening;
}

extern "C" void gpu_mirror_publish_imported_node(struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec)
{
    mirror_put_imported_node(m, no, rec, All.TreeNodeIndexBase, MaxNodes);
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


/* =========================================================================
 * gpu_let_install_blocks -- the LET install's decode-and-store pass on the device.
 *
 * The host plans the received streams into blocks (let_wire_plan_stream: kinds checked, records fitted to their stream, a
 * block never across a subtree) and hands them here as offsets into the receive buffer.  The receive buffer is staged to
 * device memory once via pinned-staged H2D and freed before this returns (reading 1-2 GB of unaligned byte-packed wire
 * records directly from pageable host memory over ATS regressed treebuild +280..660 ms/build on GB200).  Block metadata
 * and the failure slot live in grow-only persistent device buffers released in gpu_pseudo_scratch_release().  One team per
 * block: a team prefix sum over the
 * record sizes (from the kind bytes) gives each record's offset, and each lane decodes its records with the shared decoder,
 * resolves their links with the shared rule and stores them -- node, extnode, foreign-leaf identity, mirror -- exactly as
 * the host install's sink does.  Every record has its own slot, so the result does not depend on the order.
 * Returns -1 when every block installed, else the lowest failing block (the host then re-decodes it to name the record),
 * or -2 when the device copy could not be had (nothing has been written; the caller installs on the host).
 * ========================================================================= */
extern "C" long long gpu_let_install_blocks(const unsigned char *recv_buf, size_t recv_bytes,
                                           const struct let_install_block *blocks_host, int nblocks, integertime ti_build,
                                           struct let_wire_kind_sizes kind_sizes, int foreign_id_cap)
{
    if(nblocks <= 0) {return -1;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    /* A build without a device installs on the host: the pass would only copy the receive buffer once more. */
    if(gizmo_gpu_default_space_is_host()) {return -2;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {return -2;}

    /* Persistent tiny metadata buffers (released in gpu_pseudo_scratch_release). */
    if(ps_ensure_dev_buf_(&s_let_blk_d, &s_let_blk_cap, (size_t) nblocks, "let_install_blocks") != 0) {return -2;}
    if(!s_let_bad_d)
    {
        s_let_bad_d = (long long *) gizmo_gpu_alloc_device(sizeof(long long), "let_install_bad");
        if(!s_let_bad_d) {return -2;}
    }

    /* Stage recv_buf into transient device HBM via pinned-staged H2D so the decode kernel reads
     * unaligned wire fields at full HBM bandwidth instead of crossing NVLink-C2C/ATS page tables. */
    unsigned char *buf_dev = (unsigned char *) gizmo_gpu_alloc_device(recv_bytes > 0 ? recv_bytes : 1, "let_install_recv");
    if(!buf_dev) {return -2;}
    gizmo_gpu_copy_to_device_staged(buf_dev, recv_buf, recv_bytes);   /* the receive buffer is pageable and 1-2 GB: staged */
    {
        Kokkos::View<struct let_install_block *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> bto(s_let_blk_d, (size_t) nblocks);
        Kokkos::View<const struct let_install_block *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> bfrom(blocks_host, (size_t) nblocks);
        Kokkos::deep_copy(bto, bfrom);
        const long long none = (long long) nblocks;
        Kokkos::View<long long, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> bad(s_let_bad_d);
        Kokkos::deep_copy(bad, none);
    }
    struct NODE    *No = Nodes;
    struct extNODE *Ex = Extnodes;
    int     *f_tag  = ForeignLeafTag;
    int     *f_type = ForeignLeafType;
    MyFloat *f_zeta = ForeignLeafZeta;
    MyFloat *f_soft = ForeignLeafSoft;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    MyIDType *f_id = ForeignLeafID;
    const int f_id_cap = foreign_id_cap;
#else
    (void) foreign_id_cap;
#endif
    const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
    const int tree_base = host_all->TreeNodeIndexBase, max_nodes = MaxNodes, n_foreign = AllocatedForeignNodes;
    struct gpu_gravity_tree_soa_t mirror = *soa;   /* the mirror's arrays, captured by value */
    const unsigned char *buf = buf_dev;
    const struct let_install_block *blk = s_let_blk_d;
    long long *bad = s_let_bad_d;
    Kokkos::parallel_for("let_install_blocks", Kokkos::TeamPolicy<>(nblocks, Kokkos::AUTO), KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
        const struct let_install_block b = blk[team.league_rank()];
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
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
                        if(f_id && foreign_slot < f_id_cap) {f_id[foreign_slot] = rec.leaf_id;}
#endif
                    }
                    struct gpu_gravity_tree_soa_t m = mirror;
                    mirror_put_imported_node(&m, abs_idx, &rec, tree_base, max_nodes);
                }
            }
            off += (kind >= 0 && kind < LET_WIRE_KIND_COUNT) ? kind_sizes.bytes[kind] : 0;   /* planner validated kind in [1, LET_WIRE_KIND_COUNT) */
        });
        if(failed) {Kokkos::atomic_min(bad, (long long) team.league_rank());}
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("let_install_blocks", nblocks);
    long long bad_host = 0;
    {
        Kokkos::View<long long, Kokkos::HostSpace> h("let_install_bad_h");
        Kokkos::View<long long, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d(s_let_bad_d);
        Kokkos::deep_copy(h, d); bad_host = h();
    }
    if(buf_dev) {gizmo_gpu_free_device(buf_dev);}
    return (bad_host < (long long) nblocks) ? bad_host : -1;
}
