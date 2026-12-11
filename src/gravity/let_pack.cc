/*! \file let_pack.cc
 *  \brief Locally Essential Tree (LET) pack, exchange,
 *         and unpack.  Replaces the iterative gravity export loop with a
 *         one-shot subtree exchange.
 *
 *  Flow per gravity_tree() invocation (after force_treebuild and
 *  force_exchange_pseudodata):
 *
 *    let_run_exchange()
 *      1. let_compute_local_payload  -- our bbox + worst-case opening bounds
 *      2. let_exchange_payloads       -- MPI_Allgather payloads to all ranks
 *      3. let_pack_for_rank(R) for each remote R
 *           recurse our local tree from each topnode; ship every node
 *           let_node_essential_for_rank() flags as "could be opened by some
 *           particle in R".  At leaves, synthesize single-particle NODEs
 *           covering all #ifdef payloads (mirrors force_update_node_recursive
 *           single-particle accumulation, forcetree.cc:752-861).  After a topleaf
 *           subtree is fully emitted, let_relabel_subtree() resolves every sibling
 *           continuation to a WIRE index or the single LET_WIRE_EXIT sentinel, so
 *           the shipped graph is self-contained (no sender indices in topology).
 *      4. let_exchange_nodes          -- MPI_Alltoall counts + zero-copy non-blocking P2P
 *                                        encoded streams + overlapped per-sender stream planning
 *      5. let_install_planned_blocks  -- decode each planned block into its NODE+extNODE foreign slot
 *           range [TreeNodeIndexBase+MaxNodes, TreeNodeIndexBase+MaxNodes+Numforeignnodes); rebase each
 *           wire index to slot_base+wire; map LET_WIRE_EXIT to the local topleaf's
 *           continuation; redirect each affected local topleaf's u.d.nextnode at the
 *           foreign subtree root.  No sender-index reconstruction on the receiver.
 *
 *  Buffer-overflow policy: an import that would exceed the foreign-node index
 *  ceiling MaxForeignNodes is reported as retryable; force_treebuild raises the
 *  ceiling to the demand and rebuilds.
 *  A graceful-shrink fallback to the legacy export path is not implemented; add it only if
 *  practical memory limits ever require it.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <vector>
#include <algorithm>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"  /* gpu_particles_arena_invalidate */
#include "../system/mpi_alltoallv_typed.h"   /* int-overflow-safe MPI_Alltoallv wrapper */
#include "../system/tags.h"                  /* TAG_LET_UNITS, TAG_LET_HDRS */
#include "let_data.h"
#include "let_wire_codec.h"   /* the record encoding, shared with the device install */
#include "../core/timestep_functions.h"   /* dilation, for the motion bound */

#include "gravtree_opening.h"   /* shared opening predicate (cell/AABB variant) */
#include "gravtree_moment_kernel.h"  /* shared node-moment CONSTRUCTION SSOT (add_particle/finalize) */
#include "gravtree_moment_sources.h" /* shared per-particle RT/sink/CR source-input gates */

#include "gpu_pseudo_update.h"  /* gpu_mirror_publish_imported_node, gpu_set_soa_nextnode */
#include "forcetree.h"          /* force_tree_grow_foreign_storage */
#include "gpu_topology_finalize.h"       /* gpu_tree_alloc_bytes / gpu_tree_free_bytes */
#include "gpu_gravity_tree.h"            /* suns_backup: the tree's own direct-child slots; the node mirror's foreign capacity */



/* ----------------------------------------------------------------------
 * Host-DRAM staging of the local tree arrays during let_run_exchange().
 *
 * Placement is governed by two independent machine settings:
 *   - GPU_TREE_NODE_ARRAYS_PLACEMENT == 2 (gpu_tree_node_arrays_on_device()):
 *       places Nodes_base and Extnodes_base in device HBM.
 *   - GPU_TREE_STORAGE_PLACEMENT == 2 (gpu_tree_storage_on_device()):
 *       places Nextnode, Father, and soa->suns_backup in device HBM.
 *
 * Because let_compute_local_payload() and let_pack walk these arrays from
 * host OpenMP threads up to (NTask - 1) times per build, each device-resident
 * group is staged independently via one bulk DMA copy of the live local slice
 * into grow-and-keep host DRAM.  Unshifted base pointers are retained (no
 * out-of-bounds pointer arithmetic) and deactivated before let_exchange_nodes()
 * may grow or mutate the live tree.  Any host allocation failure falls back
 * silently to direct reads of the canonical arrays.
 * ---------------------------------------------------------------------- */
/* Per-particle leaf metadata precomputed once per treebuild in host DRAM so multi-destination
 * LET packing skips repeated CellP/ForceSoftening/source-luminosity lookups and writes compact
 * LEAF_PLAIN / LEAF_RT wire records directly into the compact stream.  kind == 0 falls back to
 * exact full LETNodeWire synthesis and SSOT eligibility checks. */
struct LETLeafMeta {
    MyFloat vmax;
    MyFloat soft;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    MyFloat ags_zeta;
#endif
    unsigned char kind;
};

static void let_pack_release_retained_buffers(void);
static long long let_pack_retained_bytes(void);

struct LETLocalTreeHostStage {
    struct NODE    *nodes_base;
    struct extNODE *extnodes_base;
    int            *suns_base;
    int            *nextnode;
    int            *father;
#ifdef RT_USE_GRAVTREE
    MyFloat        *src_lum;
#ifdef CHIMES_STELLAR_FLUXES
    double         *src_lum_G0;
    double         *src_lum_ion;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat        *bh_lum;
    Vec3<MyFloat>  *bh_angle;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat        *cr_inject;
#endif
    struct LETLeafMeta *leaf_meta;
    int             nodes_cap;
    int             suns_cap;
    int             part_cap;
    int             src_cap;
    int             leaf_meta_cap;
    int             tree_base;
    int             nnodes;
    int             npart;
    int             npart_src;
    int             npart_leaf_meta;
    int             has_nodes;
    int             has_suns;
    int             has_part;
    int             has_sources;
    int             has_leaf_meta;
    int             active;
};
static struct LETLocalTreeHostStage g_let_stage = {};

static void let_local_tree_stage_sources_release(void)
{
#ifdef RT_USE_GRAVTREE
    free(g_let_stage.src_lum);       g_let_stage.src_lum       = NULL;
#ifdef CHIMES_STELLAR_FLUXES
    free(g_let_stage.src_lum_G0);    g_let_stage.src_lum_G0    = NULL;
    free(g_let_stage.src_lum_ion);   g_let_stage.src_lum_ion   = NULL;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    free(g_let_stage.bh_lum);        g_let_stage.bh_lum        = NULL;
    free(g_let_stage.bh_angle);      g_let_stage.bh_angle      = NULL;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    free(g_let_stage.cr_inject);     g_let_stage.cr_inject     = NULL;
#endif
    g_let_stage.src_cap = 0;
    g_let_stage.npart_src = 0;
    g_let_stage.has_sources = 0;
}

extern "C" void let_local_tree_stage_release(void)
{
    free(g_let_stage.nodes_base);    g_let_stage.nodes_base    = NULL;
    free(g_let_stage.extnodes_base); g_let_stage.extnodes_base = NULL;
    free(g_let_stage.suns_base);     g_let_stage.suns_base     = NULL;
    free(g_let_stage.nextnode);      g_let_stage.nextnode      = NULL;
    free(g_let_stage.father);        g_let_stage.father        = NULL;
    free(g_let_stage.leaf_meta);     g_let_stage.leaf_meta     = NULL;
    g_let_stage.nodes_cap = g_let_stage.suns_cap = g_let_stage.part_cap = g_let_stage.leaf_meta_cap = 0;
    g_let_stage.tree_base = g_let_stage.nnodes = g_let_stage.npart = g_let_stage.npart_leaf_meta = 0;
    g_let_stage.has_nodes = g_let_stage.has_suns = g_let_stage.has_part = g_let_stage.has_leaf_meta = 0;
    let_local_tree_stage_sources_release();
    let_pack_release_retained_buffers();
    g_let_stage.active = 0;
}

extern "C" long long let_local_tree_stage_bytes(void)
{
    long long bytes = 0;
    if(g_let_stage.nodes_base)    {bytes += (long long) g_let_stage.nodes_cap * (long long) sizeof(struct NODE);}
    if(g_let_stage.extnodes_base) {bytes += (long long) g_let_stage.nodes_cap * (long long) sizeof(struct extNODE);}
    if(g_let_stage.suns_base)     {bytes += (long long) g_let_stage.suns_cap  * 8LL * (long long) sizeof(int);}
    if(g_let_stage.nextnode)      {bytes += (long long) g_let_stage.part_cap  * (long long) sizeof(int);}
    if(g_let_stage.father)        {bytes += (long long) g_let_stage.part_cap  * (long long) sizeof(int);}
    if(g_let_stage.leaf_meta)     {bytes += (long long) g_let_stage.leaf_meta_cap * (long long) sizeof(struct LETLeafMeta);}
#ifdef RT_USE_GRAVTREE
    if(g_let_stage.src_lum)       {bytes += (long long) g_let_stage.src_cap * (long long) N_RT_FREQ_BINS * (long long) sizeof(MyFloat);}
#ifdef CHIMES_STELLAR_FLUXES
    if(g_let_stage.src_lum_G0)    {bytes += (long long) g_let_stage.src_cap * (long long) CHIMES_LOCAL_UV_NBINS * (long long) sizeof(double);}
    if(g_let_stage.src_lum_ion)   {bytes += (long long) g_let_stage.src_cap * (long long) CHIMES_LOCAL_UV_NBINS * (long long) sizeof(double);}
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(g_let_stage.bh_lum)        {bytes += (long long) g_let_stage.src_cap * (long long) sizeof(MyFloat);}
    if(g_let_stage.bh_angle)      {bytes += (long long) g_let_stage.src_cap * (long long) sizeof(Vec3<MyFloat>);}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    if(g_let_stage.cr_inject)     {bytes += (long long) g_let_stage.src_cap * (long long) sizeof(MyFloat);}
#endif
    bytes += let_pack_retained_bytes();
    return bytes;
}

static void let_local_tree_stage_sources_begin(int npart_src)
{
    g_let_stage.has_sources = 0;
    g_let_stage.npart_src = 0;
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    if(npart_src <= 0) {return;}
    if(g_let_stage.src_cap < npart_src)
    {
#ifdef RT_USE_GRAVTREE
        MyFloat *sl = (MyFloat *) realloc(g_let_stage.src_lum, (size_t) npart_src * (size_t) N_RT_FREQ_BINS * sizeof(MyFloat));
        if(!sl) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.src_lum = sl;
#ifdef CHIMES_STELLAR_FLUXES
        double *g0 = (double *) realloc(g_let_stage.src_lum_G0, (size_t) npart_src * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
        if(!g0) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.src_lum_G0 = g0;
        double *gi = (double *) realloc(g_let_stage.src_lum_ion, (size_t) npart_src * (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double));
        if(!gi) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.src_lum_ion = gi;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        MyFloat *bl = (MyFloat *) realloc(g_let_stage.bh_lum, (size_t) npart_src * sizeof(MyFloat));
        if(!bl) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.bh_lum = bl;
        Vec3<MyFloat> *ba = (Vec3<MyFloat> *) realloc(g_let_stage.bh_angle, (size_t) npart_src * sizeof(Vec3<MyFloat>));
        if(!ba) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.bh_angle = ba;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        MyFloat *cr = (MyFloat *) realloc(g_let_stage.cr_inject, (size_t) npart_src * sizeof(MyFloat));
        if(!cr) {let_local_tree_stage_sources_release(); return;}
        g_let_stage.cr_inject = cr;
#endif
        g_let_stage.src_cap = npart_src;
    }
    MyFloat *dst_sl = NULL;
    double *dst_g0 = NULL, *dst_gi = NULL;
    MyFloat *dst_bl = NULL, *dst_cr = NULL;
    Vec3<MyFloat> *dst_ba = NULL;
#ifdef RT_USE_GRAVTREE
    dst_sl = g_let_stage.src_lum;
#ifdef CHIMES_STELLAR_FLUXES
    dst_g0 = g_let_stage.src_lum_G0;
    dst_gi = g_let_stage.src_lum_ion;
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    dst_bl = g_let_stage.bh_lum;
    dst_ba = g_let_stage.bh_angle;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    dst_cr = g_let_stage.cr_inject;
#endif
    if(gpu_moment_refresh_copy_sources_to_host(npart_src, dst_sl, dst_g0, dst_gi, dst_bl, dst_ba, dst_cr) == 0)
    {
        g_let_stage.npart_src = npart_src;
        g_let_stage.has_sources = 1;
    }
    else
    {
        let_local_tree_stage_sources_release();
    }
#else
    (void) npart_src;
#endif
}

static void let_local_tree_stage_begin(void)
{
    g_let_stage.active = 0;
    g_let_stage.has_nodes = g_let_stage.has_suns = g_let_stage.has_part = g_let_stage.has_sources = g_let_stage.has_leaf_meta = 0;
    g_let_stage.npart_src = 0;
    g_let_stage.npart_leaf_meta = 0;
    if(Numnodestree <= 0) {return;}

    const int stage_nodes   = gpu_tree_node_arrays_on_device();
    const int stage_storage = gpu_tree_storage_on_device();
    const int nnodes = Numnodestree;
    const int npart  = (NumPart < All.TreeParticleSlots) ? ((NumPart > 0) ? NumPart : 0) : All.TreeParticleSlots;
    const int npart_src = (NumPart > 0) ? NumPart : 0;
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int want_nodes = (stage_nodes && Nodes_base && Extnodes_base) ? 1 : 0;
    const int want_suns =
#if TREE_LEAF_BUCKET_SIZE > 1
        (stage_storage && soa && soa->suns_backup && gpu_gravity_tree_capacity() >= nnodes) ? 1 : 0;
#else
        0;
#endif
    const int want_part = (stage_storage && npart > 0 && Nextnode && Father) ? 1 : 0;
    const int want_sources =
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
        gpu_moment_refresh_sources_ready(npart_src);
#else
        0;
#endif
    if(!want_nodes && !want_suns && !want_part && !want_sources) {return;}

    if(want_nodes && g_let_stage.nodes_cap < nnodes) {
        struct NODE *nb = (struct NODE *) realloc(g_let_stage.nodes_base, (size_t) nnodes * sizeof(struct NODE));
        if(!nb) {let_local_tree_stage_release(); return;}
        g_let_stage.nodes_base = nb;
        struct extNODE *eb = (struct extNODE *) realloc(g_let_stage.extnodes_base, (size_t) nnodes * sizeof(struct extNODE));
        if(!eb) {let_local_tree_stage_release(); return;}
        g_let_stage.extnodes_base = eb;
        g_let_stage.nodes_cap = nnodes;
    }
    if(want_suns && g_let_stage.suns_cap < nnodes) {
        int *sb = (int *) realloc(g_let_stage.suns_base, (size_t) nnodes * 8 * sizeof(int));
        if(!sb) {let_local_tree_stage_release(); return;}
        g_let_stage.suns_base = sb;
        g_let_stage.suns_cap = nnodes;
    }
    if(want_part && g_let_stage.part_cap < npart) {
        int *nx = (int *) realloc(g_let_stage.nextnode, (size_t) npart * sizeof(int));
        if(!nx) {let_local_tree_stage_release(); return;}
        g_let_stage.nextnode = nx;
        int *fa = (int *) realloc(g_let_stage.father, (size_t) npart * sizeof(int));
        if(!fa) {let_local_tree_stage_release(); return;}
        g_let_stage.father = fa;
        g_let_stage.part_cap = npart;
    }

    if(want_nodes) {
        gpu_tree_copy_to_host_bytes(g_let_stage.nodes_base,    Nodes_base,    (size_t) nnodes * sizeof(struct NODE));
        gpu_tree_copy_to_host_bytes(g_let_stage.extnodes_base, Extnodes_base, (size_t) nnodes * sizeof(struct extNODE));
        g_let_stage.has_nodes = 1;
    }
    if(want_suns) {
        gpu_tree_copy_to_host_bytes(g_let_stage.suns_base, soa->suns_backup, (size_t) nnodes * 8 * sizeof(int));
        g_let_stage.has_suns = 1;
    }
    if(want_part) {
        gpu_tree_copy_to_host_bytes(g_let_stage.nextnode, Nextnode, (size_t) npart * sizeof(int));
        gpu_tree_copy_to_host_bytes(g_let_stage.father,   Father,   (size_t) npart * sizeof(int));
        g_let_stage.has_part = 1;
    }
    if(want_sources) {
        let_local_tree_stage_sources_begin(npart_src);
    }
    g_let_stage.tree_base = All.TreeNodeIndexBase;
    g_let_stage.nnodes    = nnodes;
    g_let_stage.npart     = npart;
    g_let_stage.active    = 1;
}

static inline void let_local_tree_stage_end(void)
{
    g_let_stage.active = 0;
    g_let_stage.has_leaf_meta = 0;
    g_let_stage.npart_leaf_meta = 0;
}

/* Precompute per-particle compact-leaf metadata once per exchange in parallel across host workers.
 * Non-fatal on allocation failure (pack falls back cleanly to per-particle let_fill_particle_src). */
static void let_local_tree_stage_leaf_meta_begin(int n_workers)
{
    g_let_stage.has_leaf_meta = 0;
    g_let_stage.npart_leaf_meta = 0;
    const int npart = (NumPart > 0) ? NumPart : 0;
    if(npart <= 0) {return;}
    if(g_let_stage.leaf_meta_cap < npart)
    {
        struct LETLeafMeta *lm = (struct LETLeafMeta *) realloc(
            g_let_stage.leaf_meta, (size_t) npart * sizeof(struct LETLeafMeta));
        if(!lm)
        {
            free(g_let_stage.leaf_meta);
            g_let_stage.leaf_meta = NULL;
            g_let_stage.leaf_meta_cap = 0;
            return;
        }
        g_let_stage.leaf_meta = lm;
        g_let_stage.leaf_meta_cap = npart;
    }

    struct LETLeafMeta *const meta = g_let_stage.leaf_meta;
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    const int use_staged_src = (g_let_stage.active && g_let_stage.has_sources) ? 1 : 0;
    const int npart_src = g_let_stage.npart_src;
#endif
    const MyFloat zero_f = (MyFloat) 0;
    (void) zero_f;
#if defined(RT_USE_GRAVTREE) && defined(CHIMES_STELLAR_FLUXES)
    const double zero_d = 0.0;
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_workers) if(n_workers > 1 && npart >= 4096)
#endif
    for(int p = 0; p < npart; p++)
    {
        const struct particle_data *pa = &P[p];
        const MyFloat vmax = (MyFloat) particle_motion_speed_bound(p, P, CellP);
        const MyFloat soft = (MyFloat) ForceSoftening_KernelRadius(p);
        meta[p].vmax = vmax;
        meta[p].soft = soft;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
        meta[p].ags_zeta = (pa->Type == 0) ? (MyFloat) pa->AGS_zeta : (MyFloat) 0;
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
        meta[p].ags_zeta = (MyFloat) pa->AGS_zeta;
#endif
        int ok = 1;
        int has_rt = 0;
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        ok = 0;
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
        if(ok && pa->Type == 5 && (MyFloat) pa->KernelRadius > soft) {ok = 0;}
#endif
#if defined(GRAVTREE_CALCULATE_GAS_MASS_IN_NODE) && defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
        if(ok && pa->Type == 5)
        {
            const MyFloat smr = (MyFloat) pa->Sink_Mass_Reservoir;
            if(memcmp(&smr, &zero_f, sizeof(MyFloat)) != 0) {ok = 0;}
        }
#endif
#ifdef SINK_CALC_DISTANCES
        if(ok && pa->Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {ok = 0;}
#endif
        const MyFloat m = (MyFloat) pa->Mass;
        if(ok && (!isfinite((double) m) || m < (MyFloat) 0 ||
                  !isfinite((double) pa->Pos[0]) || !isfinite((double) pa->Pos[1]) || !isfinite((double) pa->Pos[2]) ||
                  !isfinite((double) pa->Vel[0]) || !isfinite((double) pa->Vel[1]) || !isfinite((double) pa->Vel[2])))
        {
            ok = 0;
        }
        if(ok && sizeof(MyFloat) != sizeof(double) && m > (MyFloat) 0)
        {
            const Vec3<MyFloat> c = {(MyFloat) pa->Pos[0], (MyFloat) pa->Pos[1], (MyFloat) pa->Pos[2]};
            const Vec3<MyFloat> s_from_moment = moment_weighted_vec3<MyFloat>((double) pa->Mass, (double) pa->Pos[0], (double) pa->Pos[1], (double) pa->Pos[2]) / m;
            const Vec3<MyFloat> s_from_wire   = (m * c) / m;
            if(memcmp(&s_from_moment, &s_from_wire, sizeof(Vec3<MyFloat>)) != 0) {ok = 0;}
        }
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
        if(ok)
        {
            if(use_staged_src && p < npart_src)
            {
#ifdef SINK_PHOTONMOMENTUM
                if(pa->Type == 5 && pa->Mass > 0 && g_let_stage.bh_lum[p] > (MyFloat) 0) {ok = 0;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                if(ok && memcmp(&g_let_stage.cr_inject[p], &zero_f, sizeof(MyFloat)) != 0) {ok = 0;}
#endif
#ifdef RT_USE_GRAVTREE
                if(ok)
                {
                    const long base_rt = (long) p * N_RT_FREQ_BINS;
                    double l_tot = 0.0;
                    for(int b = 0; b < N_RT_FREQ_BINS; b++)
                    {
                        const MyFloat v = g_let_stage.src_lum[base_rt + b];
                        if(memcmp(&v, &zero_f, sizeof(MyFloat)) != 0) {has_rt = 1;}
                        l_tot += (double) v;
                    }
#ifdef CHIMES_STELLAR_FLUXES
                    const long base_ch = (long) p * CHIMES_LOCAL_UV_NBINS;
                    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++)
                    {
                        if(memcmp(&g_let_stage.src_lum_G0[base_ch + b], &zero_d, sizeof(double)) != 0 ||
                           memcmp(&g_let_stage.src_lum_ion[base_ch + b], &zero_d, sizeof(double)) != 0)
                        {
                            has_rt = 1;
                        }
                    }
#endif
                    if(has_rt)
                    {
                        if(sizeof(MyFloat) != sizeof(double) || !isfinite(l_tot) || l_tot < 0.0) {ok = 0;}
                    }
                }
#endif
            }
            else
            {
                struct gravtree_source_inputs_t in;
                gravtree_fill_particle_source_inputs(p, P, CellP, &in);
#ifdef SINK_PHOTONMOMENTUM
                if(in.bh_active && pa->Type == 5 && pa->Mass > 0 && in.bh_lum > 0) {ok = 0;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
                if(ok)
                {
                    const MyFloat crv = (MyFloat) in.cr_inject;
                    if(memcmp(&crv, &zero_f, sizeof(MyFloat)) != 0) {ok = 0;}
                }
#endif
#ifdef RT_USE_GRAVTREE
                if(ok && in.rt_active)
                {
                    for(int b = 0; b < N_RT_FREQ_BINS; b++)
                    {
                        const MyFloat v = (MyFloat) in.src_lum[b];
                        if(memcmp(&v, &zero_f, sizeof(MyFloat)) != 0) {ok = 0; break;}
                    }
#ifdef CHIMES_STELLAR_FLUXES
                    if(ok)
                    {
                        for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++)
                        {
                            if(memcmp(&in.src_lum_G0[b], &zero_d, sizeof(double)) != 0 ||
                               memcmp(&in.src_lum_ion[b], &zero_d, sizeof(double)) != 0)
                            {
                                ok = 0; break;
                            }
                        }
                    }
#endif
                }
#endif
            }
        }
#endif
        meta[p].kind = ok ? (unsigned char)(has_rt ? LET_WIRE_KIND_LEAF_RT : LET_WIRE_KIND_LEAF_PLAIN) : (unsigned char) 0;
    }

    g_let_stage.npart_leaf_meta = npart;
    g_let_stage.has_leaf_meta = 1;
}

static inline const struct NODE &let_ro_node(int no)
{
    if(g_let_stage.active && g_let_stage.has_nodes) {
        const int k = no - g_let_stage.tree_base;
        if(k >= 0 && k < g_let_stage.nnodes) {return g_let_stage.nodes_base[k];}
    }
    return Nodes[no];
}

static inline const struct extNODE &let_ro_extnode(int no)
{
    if(g_let_stage.active && g_let_stage.has_nodes) {
        const int k = no - g_let_stage.tree_base;
        if(k >= 0 && k < g_let_stage.nnodes) {return g_let_stage.extnodes_base[k];}
    }
    return Extnodes[no];
}

static inline int let_ro_nextnode(int p)
{
    if(g_let_stage.active && g_let_stage.has_part && p >= 0 && p < g_let_stage.npart) {return g_let_stage.nextnode[p];}
    return Nextnode[p];
}

static inline int let_ro_father(int p)
{
    if(g_let_stage.active && g_let_stage.has_part && p >= 0 && p < g_let_stage.npart) {return g_let_stage.father[p];}
    return Father[p];
}

/* The node size the walk may reach before this tree is rebuilt.  The growth rule is the walk's own
 * (TREE_NODE_WIDENING_DELTA over the undilated drift factor), evaluated over the tree's expected
 * lifetime; vmax already carries each member's own dilation.  Used ONLY to decide essentiality: the
 * node itself ships at its true build-time size, and the receiver widens it the ordinary way. */
static double let_node_len_over_tree_lifetime(int no, double len)
{
    if(tree_lifetime_dti() <= 0) {return len;}
    return len + TREE_NODE_WIDENING_DELTA((double) let_ro_extnode(no).vmax, tree_lifetime_drift());
}


/* Temporary EMIT-time encoding for the last child of an internal node whose parent's sibling
 * wire index is not yet known until recursion returns.  The last child stores
 * LET_EDGE_SENTINEL_ENCODE(parent_wire_idx); once the topleaf subtree is fully emitted,
 * let_relabel_subtree() resolves every encoded value in a single O(N) forward pass (since
 * parent_wire_idx < child_wire_idx strictly holds) to a final WIRE index or LET_WIRE_EXIT.
 * Top-level children under a topleaf map straight to LET_WIRE_EXIT.  These encoded values
 * never reach the receiver -- the installed wire graph carries only wire indices and
 * LET_WIRE_EXIT.  Encoding is valid for non-negative wire indices only.
 */
#define LET_EDGE_SENTINEL_BASE         (-1000000)
#define LET_EDGE_SENTINEL_ENCODE(orig) (LET_EDGE_SENTINEL_BASE - (orig))
/* `<=` (not `<`): ENCODE(0) == BASE must be detected as encoded.  The encode site only ever
 * passes a NON-NEGATIVE parent wire index (top-level exits map straight to LET_WIRE_EXIT),
 * so every real encoded value is <= BASE; LET_WIRE_EXIT (-2) is far above BASE, no collision. */
#define LET_EDGE_SENTINEL_IS_ENCODED(v)  ((v) <= LET_EDGE_SENTINEL_BASE)
#define LET_EDGE_SENTINEL_DECODE(v)      (LET_EDGE_SENTINEL_BASE - (v))

/* Resolved subtree-exit marker on the wire (post pack-side RELABEL): a sibling/
 * nextnode equal to LET_WIRE_EXIT means "leave this foreign subtree", which the
 * receiver maps to the local topleaf's continuation (topleaf_sibling).  Distinct
 * from any valid wire index (>= 0) and from the encoded terminators (< BASE). */


/* ----------------------------------------------------------------------
 * Cluster cover leaves (see struct LETCoverLeaf).  Each rank groups its OWNED-topleaf targets by
 * softening octave and displacement octave into cluster leaves (let_compute_local_payload), and the per-rank cluster lists are
 * Allgatherv'd so every sender holds every receiver's cluster leaves for the cover-tree essentiality test.
 *   g_my_clusters   -- THIS rank's cluster leaves for the current build (producer side).
 *   g_cluster_all   -- every rank's cluster leaves, concatenated by rank (post-Allgatherv).
 *   g_cluster_off   -- prefix-sum offsets: rank R's clusters = g_cluster_all[off[R], off[R+1]).
 * The per-particle scratch the clusters are formed from is described at let_payload_targets.  All grow-only, process-lifetime.
 * UNBUCKETABLE guard: a local particle whose Father chain never reaches an owned topleaf loses its coverage
 * (a real under-import hazard) -> LOUD count + collective controlled stop in let_run_exchange.
 * ---------------------------------------------------------------------- */
/* Malformed singletons found while packing (a one-particle node whose child is not a particle):
 * local tree corruption, reduced and reported collectively at the end of the exchange. */
static long long g_let_malformed_singleton = 0;
static int g_let_malformed_singleton_first = -1;
/* Shipped records found still carrying the kicked bit, summed over this rank's packs (must stay 0). */
static long long g_let_kicked_records = 0;
static int g_let_kicked_records_first = -1;
/* Single-particle leaves this rank sent plain-compact, RT-compact, compact, and in full, this exchange (reported with the exchange). */
static long long g_let_leaves_plain = 0, g_let_leaves_rt = 0, g_let_leaves_compact = 0, g_let_leaves_full = 0;

static struct LETCoverLeaf *g_my_clusters = NULL;
static int g_my_clusters_n = 0, g_my_clusters_cap = 0;
static struct LETCoverLeaf *g_cluster_all = NULL;
static int g_cluster_all_cap = 0;
static int *g_cluster_off = NULL;
static int g_cluster_off_cap = 0;
static long long g_let_unbucketable = 0;          /* local count this build */
static long long g_let_unbucketable_first_id = -1;/* first offending P[i].ID (diagnostic) */

/* The octave a softening or a displacement falls in: a value that is not finite (NaN or infinite) the highest,
 * everything else at or below zero the lowest. */
static inline int let_octave(double x) {return !isfinite(x) ? 2000000000 : ((x > 1e-300) ? (int) floor(log2(x)) : -2000000000);}

/* ----------------------------------------------------------------------
 * Drift-orphan receiver-cover records (see struct LETOrphanRecord).
 *   g_my_orphans      -- THIS rank's records for the current build (producer side).
 *   g_orphan_all      -- every rank's records, concatenated by rank (post-Allgatherv).
 *   g_orphan_off      -- prefix-sum offsets: rank R's records = g_orphan_all[off[R], off[R+1]).
 * Process-lifetime scratch (like g_topleaf_scalars / the pack context's cover arrays); grow-only. */
static struct LETOrphanRecord *g_my_orphans = NULL;
static int g_my_orphans_n = 0, g_my_orphans_cap = 0;
static struct LETOrphanRecord *g_orphan_all = NULL;
static int g_orphan_all_cap = 0;
static int *g_orphan_off = NULL;
static int g_orphan_off_cap = 0;

/* Merge one local orphan target's opening scalars into an orphan record (same worst-case ops as the
 * per-topleaf table: min OldAcc, max soft-by-type, min soft, OR has_sink).  The OldAcc
 * reduction is a TRUE minimum including zero: the walk forms aold = ErrTolForceAcc*OldAcc with
 * no positivity test, so a target with OldAcc==0 has aold==0 and its relative criterion opens
 * EVERY node with mass.  Excluding zero from this minimum therefore certified nodes as
 * non-essential that such a target does open, and the import lost them. */
static inline void let_orphan_merge(struct LETOrphanRecord *r, double oa, double soft, double disp, int ptype)
{
    if(oa < r->s.min_OldAcc) r->s.min_OldAcc = oa;
    if(disp > r->s.max_displacement) r->s.max_displacement = disp;
    if(soft > r->s.max_soft_by_type[ptype]) r->s.max_soft_by_type[ptype] = soft;
    if(soft < r->s.min_soft) r->s.min_soft = soft;
    if(ptype == 5) r->s.has_sink = 1;
}

/* Find (or append) THIS rank's orphan record for reached foreign topleaf t, initialised empty.
 * Orphans are rare, so a compact list with linear-search dedup keeps the blast radius minimal (no
 * NTopleaves-sized scratch); if orphan counts ever explode that is itself a perf signal to report. */
static struct LETOrphanRecord *let_my_orphan_for_topleaf(int t)
{
    for(int k = 0; k < g_my_orphans_n; k++) if(g_my_orphans[k].topleaf == t) return &g_my_orphans[k];
    if(g_my_orphans_n >= g_my_orphans_cap) {
        int nc = g_my_orphans_cap ? 2 * g_my_orphans_cap : 8;
        struct LETOrphanRecord *nb = (struct LETOrphanRecord *)
            realloc(g_my_orphans, (size_t) nc * sizeof(struct LETOrphanRecord));
        if(!nb) { printf("let_my_orphan_for_topleaf: realloc failed (nc=%d, rank=%d). Stopping.\n",
                         nc, ThisTask); fflush(stdout); endrun(90000095); }
        g_my_orphans = nb; g_my_orphans_cap = nc;
    }
    struct LETOrphanRecord *r = &g_my_orphans[g_my_orphans_n++];
    r->topleaf = t; r->_pad = 0;
    r->s.min_OldAcc = DBL_MAX; for(int k = 0; k < 6; k++) r->s.max_soft_by_type[k] = 0.0;
    r->s.min_soft = DBL_MAX; r->s.max_displacement = 0.0; r->s.has_sink = 0; r->s.populated = 1;   /* orphan = a real drifted target -> always covered */
    return r;
}

/* ----------------------------------------------------------------------
 * Step 1: per-rank-payload computation
 * ---------------------------------------------------------------------- */

/* Codes let_target_classify returns for a particle that is not a target in a top-leaf. */
enum {LET_TARGET_NONE = -1, LET_TARGET_UNBUCKETABLE = -2};

/* One local particle as a target of the receiver cover: the top-leaf whose box contains it (owned or not), or
 * LET_TARGET_NONE when it is no target of this tree, or LET_TARGET_UNBUCKETABLE when its Father chain reaches no
 * top-leaf.  For a top-leaf, *oa, *soft and *disp are its opening scalars. */
static inline int let_target_classify(int i, const int *tl_lookup, double *oa, double *soft, double *disp)
{
    if(P[i].Mass <= 0) {return LET_TARGET_NONE;}
    const int t = P[i].Type;
    if(t < 0 || t > 5) {return LET_TARGET_NONE;}

    /* Particles this tree does not contain carry Father[i] == -1: the finalize pass initialises
     * every particle slot to -1 and writes only the ones that ended up in the tree. They are not
     * targets of this tree's walk, so they take no part in the receiver cover -- including them
     * would over-import on their behalf. Trees built over a particle subset (the halo finder's
     * group and candidate trees) are what produces them; a full tree holds every local particle,
     * so nothing is skipped there. */
    const int fi = let_ro_father(i);
    if(fi < 0) {return LET_TARGET_NONE;}

    /* Map particle -> the topleaf whose box contains it, via the Father chain. Top-tree leaves do
     * not nest, so the chain passes through EXACTLY ONE topleaf (the containing one) before climbing
     * internal top-tree nodes to the root -- the first topleaf reached IS that topleaf. */
    int tl = -1, no = fi, guard = 0;
    while(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes && guard++ < 1024)
    {
        int cand = tl_lookup[no - All.TreeNodeIndexBase];
        if(cand >= 0) { tl = cand; break; }
        no = let_ro_node(no).u.d.father;
    }
    /* No topleaf on the Father chain at all -> genuine tree-topology corruption (NOT mere drift): the target has no
     * geometry in ANY cover; the caller counts it for the collective controlled stop in let_run_exchange. */
    if(tl < 0) {return LET_TARGET_UNBUCKETABLE;}

    *oa = (double) P[i].OldAcc;
    *soft = (double) ForceSoftening_KernelRadius(i);
    /* How far this target may move, per axis, before the tree is expected to be rebuilt: the walk evaluates it
       where it is then, not where it is now.  The same bound and the same horizon the pack uses to widen its own
       nodes (TREE_NODE_WIDENING_DELTA widens a node's full width, so one side moves by half of it). */
    double d = 0.5 * TREE_NODE_WIDENING_DELTA(particle_motion_speed_bound(i, P, CellP), tree_lifetime_drift());
    /* A motion bound that is not a number bounds nothing: take it as unbounded, so the cover holds this target
       anywhere rather than nowhere (a NaN would compare false against every maximum and leave its box unwidened). */
    if(!isfinite(d)) {d = DBL_MAX;}
    *disp = d;
    return tl;
}

/* A cluster cover leaf with no members yet, and one member folded into it: tight member bbox, conservative
 * member-max scalars (max soft-by-type, min soft, min OldAcc including zero, max displacement, OR has_sink).
 * Every field is a minimum, maximum or OR, so the result does not depend on the order members arrive in. */
static inline void let_cluster_init(struct LETCoverLeaf *c)
{
    for(int d = 0; d < 3; d++) { c->bmin[d] = DBL_MAX; c->bmax[d] = -DBL_MAX; }
    c->s.min_OldAcc = DBL_MAX; for(int k = 0; k < 6; k++) c->s.max_soft_by_type[k] = 0.0;
    c->s.min_soft = DBL_MAX; c->s.max_displacement = 0.0; c->s.has_sink = 0; c->s.populated = 1;
}
static inline void let_cluster_add(struct LETCoverLeaf *c, const double pos[3], double soft, double oldacc, double disp, int type)
{
    for(int d = 0; d < 3; d++) { if(pos[d] < c->bmin[d]) c->bmin[d] = pos[d]; if(pos[d] > c->bmax[d]) c->bmax[d] = pos[d]; }
    if(type >= 0 && type < 6 && soft > c->s.max_soft_by_type[type]) c->s.max_soft_by_type[type] = soft;
    if(oldacc < c->s.min_OldAcc) c->s.min_OldAcc = oldacc;
    if(soft < c->s.min_soft) c->s.min_soft = soft;
    if(disp > c->s.max_displacement) c->s.max_displacement = disp;
    if(type == 5) c->s.has_sink = 1;
}
static inline void let_cluster_close(struct LETCoverLeaf *c)
{
    if(c->s.min_OldAcc == DBL_MAX) c->s.min_OldAcc = 0.0;   /* conservative-zero (maximally-open relaccel) */
    if(c->s.min_soft   == DBL_MAX) c->s.min_soft   = 0.0;
}

/* The receiver cover of the local targets, built on all host threads: the same clusters, in the same order and
 * with the same values, as collecting every target as a member and sorting the members by (top-leaf, softening
 * octave, displacement octave).  Targets are classified in parallel, bucketed by top-leaf with a counting sort,
 * and each top-leaf's distinct octave pairs are collected and sorted without sorting the particle list; every
 * cluster field is a minimum, maximum or OR, so direct accumulation produces bit-identical clusters.  Also forms
 * the whole-rank scalars, the unbucketable count and the drift-orphan records, the latter in particle order as
 * the serial loop makes them.
 * Scratch: 36 bytes and one int per local particle, grow-only and kept for the run, plus per build one int per
 * top-leaf and one per owned top-leaf and thread. */
static int    *g_lp_tl = NULL, *g_lp_oct = NULL, *g_lp_doct = NULL, *g_lp_order = NULL;
static double *g_lp_val = NULL;   /* oa, soft, disp per particle */
static int     g_lp_cap = 0;

static void let_payload_targets(struct LETPerRankPayload *out, const int *tl_lookup)
{
    const int n = NumPart, ntl = NTopleaves;
    if(n > g_lp_cap || !g_lp_tl)   /* at least one slot, so a rank with no particles still holds valid arrays */
    {
        const size_t cap = (n > 0) ? (size_t) n : 1;
        free(g_lp_tl); free(g_lp_oct); free(g_lp_doct); free(g_lp_order); free(g_lp_val);
        g_lp_tl = (int *) malloc(cap * sizeof(int));  g_lp_oct = (int *) malloc(cap * sizeof(int));
        g_lp_doct = (int *) malloc(cap * sizeof(int)); g_lp_order = (int *) malloc(cap * sizeof(int));
        g_lp_val = (double *) malloc(cap * 3 * sizeof(double));
        if(!g_lp_tl || !g_lp_oct || !g_lp_doct || !g_lp_order || !g_lp_val)
            {printf("let_compute_local_payload: no memory for the threaded cover scratch (%d particles, rank=%d). Stopping.\n", n, ThisTask); fflush(stdout); endrun(90000093);}
        g_lp_cap = (int) cap;
    }
    const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n);
#ifdef _OPENMP
    const int nth = threaded ? omp_get_max_threads() : 1;
#else
    const int nth = 1;
    (void) threaded;
#endif

    /* 1. classify every local particle; whole-rank scalars and the unbucketable count by reduction */
    double min_oa = DBL_MAX, min_soft = DBL_MAX, max_soft_t[6] = {0, 0, 0, 0, 0, 0};
    int has_sink = 0, first_unbucketable = INT_MAX;
    long long n_unbucketable = 0;
#pragma omp parallel for schedule(static) if(threaded) reduction(min: min_oa, min_soft, first_unbucketable) reduction(max: max_soft_t[:6], has_sink) reduction(+: n_unbucketable)
    for(int i = 0; i < n; i++)
    {
        double oa = 0, soft = 0, disp = 0;
        const int tl = let_target_classify(i, tl_lookup, &oa, &soft, &disp);
        g_lp_tl[i] = tl;
        if(tl == LET_TARGET_UNBUCKETABLE) {n_unbucketable++; if(i < first_unbucketable) first_unbucketable = i; continue;}
        if(tl < 0) continue;
        double *v = &g_lp_val[3 * (size_t) i]; v[0] = oa; v[1] = soft; v[2] = disp;
        g_lp_oct[i] = let_octave(soft); g_lp_doct[i] = let_octave(disp);
        const int t = P[i].Type;
        if(oa < min_oa) min_oa = oa;
        if(soft > max_soft_t[t]) max_soft_t[t] = soft;
        if(soft < min_soft) min_soft = soft;
        if(t == 5) has_sink = 1;
    }
    out->min_OldAcc = min_oa; out->min_soft = min_soft; out->has_sink = has_sink;
    for(int t = 0; t < 6; t++) out->max_soft_by_type[t] = max_soft_t[t];
    g_let_unbucketable = n_unbucketable;
    g_let_unbucketable_first_id = n_unbucketable ? (long long) P[first_unbucketable].ID : -1;

    /* 2. drift-orphans (targets in a top-leaf another rank owns): rare, merged in particle order */
    for(int i = 0; i < n; i++)
    {
        const int tl = g_lp_tl[i];
        if(tl >= 0 && DomainTask[tl] != ThisTask)
            {const double *v = &g_lp_val[3 * (size_t) i]; let_orphan_merge(let_my_orphan_for_topleaf(tl), v[0], v[1], v[2], P[i].Type);}
    }

    /* 3. owned targets bucketed by owned top-leaf (in ascending top-leaf order, the order the clusters are listed in):
     *    per-thread counts over static slices, then a stable scatter over the same slices (one parallel region, so both
     *    loops see the same team and the same slicing).  Sized by this rank's top-leaves, not every rank's. */
    std::vector<int> own_of_tl, own_tl, own_start, own_ncl, own_count;
    try {
        own_of_tl.assign((size_t) ntl, -1);
        for(int tl = 0; tl < ntl; tl++) {if(DomainTask[tl] == ThisTask) {own_of_tl[tl] = (int) own_tl.size(); own_tl.push_back(tl);}}
        const size_t nown = own_tl.size();
        own_start.assign(nown + 1, 0); own_ncl.assign(nown + 1, 0); own_count.assign((size_t) nth * (nown + 1), 0);
    } catch(const std::bad_alloc &) {
        printf("let_compute_local_payload: no memory for the cover's top-leaf counts (%d top-leaves, %d threads, rank=%d). Stopping.\n", ntl, nth, ThisTask);
        fflush(stdout); endrun(90000093);
    }
    const int nown = (int) own_tl.size();
    int team = 1;
#pragma omp parallel num_threads(nth) if(threaded)
    {
#ifdef _OPENMP
        const int th = omp_get_thread_num();
#pragma omp single
        team = omp_get_num_threads();
#else
        const int th = 0;
#endif
        int *cnt = &own_count[(size_t) th * (nown + 1)];
#pragma omp for schedule(static)
        for(int i = 0; i < n; i++) {const int tl = g_lp_tl[i]; if(tl >= 0 && own_of_tl[tl] >= 0) cnt[own_of_tl[tl]]++;}
#pragma omp single
        {
            long long run = 0;
            for(int o = 0; o < nown; o++)
            {
                own_start[o] = (int) run;
                for(int t2 = 0; t2 < team; t2++) {int *c = &own_count[(size_t) t2 * (nown + 1) + o]; const int k = *c; *c = (int) run; run += k;}
            }
            own_start[nown] = (int) run;
        }
#pragma omp for schedule(static)
        for(int i = 0; i < n; i++) {const int tl = g_lp_tl[i]; if(tl >= 0 && own_of_tl[tl] >= 0) g_lp_order[cnt[own_of_tl[tl]]++] = i;}
    }

    /* 4. within each owned top-leaf, accumulate one cluster per distinct (softening octave, displacement octave)
     *    in ascending (oct, doct) order without sorting the full particle list.  Because every cluster field is
     *    a min, max, or OR, accumulating directly in bucket order produces bit-identical clusters to sorting all
     *    particles by (oct, doct) first.  Pass 4a finds the distinct keys per topleaf (linear scan up to 16 keys,
     *    local hash map fallback above 16) and sorts only the small distinct-key list; Pass 4b folds each particle
     *    directly into its cluster slot with zero heap allocations. */
    struct LETOctKey { int oct, doct; };
    std::vector<std::vector<LETOctKey>> per_tl_keys;
    try {
        per_tl_keys.resize((size_t) nown);
    } catch(const std::bad_alloc &) {
        printf("let_payload_targets: no memory for per-topleaf octave key table (%d owned top-leaves, rank=%d). Stopping.\n", nown, ThisTask);
        fflush(stdout); g_my_clusters_n = 0; endrun(90000100);
        return;
    }
    int omp_oom = 0;
#pragma omp parallel for schedule(dynamic, 1) if(threaded)
    for(int o = 0; o < nown; o++)
    {
        const int *b = g_lp_order + own_start[o], *e = g_lp_order + own_start[o + 1];
        if(b == e) continue;
        try {
            auto &keys = per_tl_keys[(size_t) o];
            std::unordered_map<uint64_t, int> key_map;
            bool use_map = false;
            for(const int *q = b; q < e; q++)
            {
                const int idx_p = *q;
                const int oc = g_lp_oct[idx_p], dc = g_lp_doct[idx_p];
                if(!use_map)
                {
                    int found = 0;
                    for(size_t k = 0; k < keys.size(); k++)
                    {
                        if(keys[k].oct == oc && keys[k].doct == dc) {found = 1; break;}
                    }
                    if(!found)
                    {
                        keys.push_back({oc, dc});
                        if(keys.size() > 16)
                        {
                            key_map.reserve(32);
                            for(size_t k = 0; k < keys.size(); k++)
                            {
                                const uint64_t h = ((uint64_t)(uint32_t) keys[k].oct << 32) | (uint32_t) keys[k].doct;
                                key_map[h] = (int) k;
                            }
                            use_map = true;
                        }
                    }
                }
                else
                {
                    const uint64_t h = ((uint64_t)(uint32_t) oc << 32) | (uint32_t) dc;
                    if(key_map.find(h) == key_map.end())
                    {
                        key_map.emplace(h, (int) keys.size());
                        keys.push_back({oc, dc});
                    }
                }
            }
            std::sort(keys.begin(), keys.end(), [](const LETOctKey &a, const LETOctKey &b) {
                if(a.oct != b.oct) return a.oct < b.oct;
                return a.doct < b.doct;
            });
            own_ncl[o] = (int) keys.size();
        } catch(const std::bad_alloc &) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            omp_oom = 1;
        }
    }
    if(omp_oom)
    {
        printf("let_payload_targets: out of memory building per-topleaf octave keys (%d owned top-leaves, rank=%d). Stopping.\n", nown, ThisTask);
        fflush(stdout); g_my_clusters_n = 0; endrun(90000100);
        return;
    }
    long long ncl_total = 0;
    for(int o = 0; o < nown; o++) {const int c = own_ncl[o]; own_ncl[o] = (int) ncl_total; ncl_total += c;}
    if(ncl_total > g_my_clusters_cap)
    {
        struct LETCoverLeaf *nb = (struct LETCoverLeaf *) realloc(g_my_clusters, (size_t) ncl_total * sizeof(struct LETCoverLeaf));
        if(!nb) { printf("let_payload_targets: cluster cover realloc failed (n=%lld, rank=%d). Stopping.\n", ncl_total, ThisTask); fflush(stdout); g_my_clusters_n = 0; endrun(90000100); return; }
        g_my_clusters = nb; g_my_clusters_cap = (int) ncl_total;
    }
#pragma omp parallel for schedule(dynamic, 1) if(threaded)
    for(int o = 0; o < nown; o++)
    {
        const int *b = g_lp_order + own_start[o], *e = g_lp_order + own_start[o + 1];
        if(b == e) continue;
        const auto &keys = per_tl_keys[(size_t) o];
        const int nk = (int) keys.size();
        const int base = own_ncl[o];
        for(int k = 0; k < nk; k++) {let_cluster_init(&g_my_clusters[base + k]);}
        for(const int *q = b; q < e; q++)
        {
            const int i = *q;
            const int oc = g_lp_oct[i], dc = g_lp_doct[i];
            int idx = 0;
            if(nk <= 16)
            {
                while(idx < nk && (keys[(size_t) idx].oct != oc || keys[(size_t) idx].doct != dc)) {idx++;}
            }
            else
            {
                auto it = std::lower_bound(keys.begin(), keys.end(), LETOctKey{oc, dc},
                    [](const LETOctKey &a, const LETOctKey &target) {
                        if(a.oct != target.oct) return a.oct < target.oct;
                        return a.doct < target.doct;
                    });
                idx = (int)(it - keys.begin());
            }
            const double pos[3] = {(double) P[i].Pos[0], (double) P[i].Pos[1], (double) P[i].Pos[2]};
            const double *v = &g_lp_val[3 * (size_t) i];
            let_cluster_add(&g_my_clusters[base + idx], pos, v[1], v[0], v[2], P[i].Type);
        }
        for(int k = 0; k < nk; k++) {let_cluster_close(&g_my_clusters[base + k]);}
    }
    g_my_clusters_n = (int) ncl_total;
}

extern "C" void let_compute_local_payload(struct LETPerRankPayload *out)
{
    /* bbox: union of OUR topleaf bboxes (each topleaf's [center-len/2, center+len/2]).
     * NOTE: as of the per-topleaf cover fix the bbox COORDS no longer feed LET
     * essentiality (the pack walks the receiver's per-topleaf cover TREE, built
     * sender-side from replicated topleaf geometry, not this single union box);
     * only has_cover (>=1 owned topleaf) is still consumed. The coords are kept
     * for wire-format compatibility + debug. min_OldAcc/soft/sink below ARE still
     * used (whole-rank worst-case scalars fed to the same predicate). */
    out->bbox_min[0] = out->bbox_min[1] = out->bbox_min[2] = DBL_MAX;
    out->bbox_max[0] = out->bbox_max[1] = out->bbox_max[2] = -DBL_MAX;
    int found_any = 0;
    for(int i = 0; i < NTopleaves; i++)
    {
        if(DomainTask[i] != ThisTask) continue;
        int no = DomainNodeIndex[i];
        if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) continue;
        const struct NODE &nd_tl = let_ro_node(no);
        double cx = (double) nd_tl.center[0];
        double cy = (double) nd_tl.center[1];
        double cz = (double) nd_tl.center[2];
        double half = 0.5 * (double) nd_tl.len;
        if(cx - half < out->bbox_min[0]) out->bbox_min[0] = cx - half;
        if(cy - half < out->bbox_min[1]) out->bbox_min[1] = cy - half;
        if(cz - half < out->bbox_min[2]) out->bbox_min[2] = cz - half;
        if(cx + half > out->bbox_max[0]) out->bbox_max[0] = cx + half;
        if(cy + half > out->bbox_max[1]) out->bbox_max[1] = cy + half;
        if(cz + half > out->bbox_max[2]) out->bbox_max[2] = cz + half;
        found_any = 1;
    }
    if(!found_any)
    {
        /* No local topleaves -> no real cover.  Set a degenerate origin bbox; the
         * has_cover flag below marks this rank so senders ship it nothing (the
         * no-real-receiver guard in let_pack_for_rank).  Without that flag the
         * degenerate cover + min_OldAcc==0 would make the relative criterion open
         * every node and over-ship the whole tree to an empty rank. */
        for(int k = 0; k < 3; k++) {out->bbox_min[k] = out->bbox_max[k] = 0.0;}
    }
    out->has_cover = found_any;   /* >=1 owned topleaf -> a real cover exists */

    /* Per-particle bounds -> CLUSTERS + WHOLE-RANK reduce (let_payload_targets). Each local target is bucketed to its
     * topleaf via the Father chain; owned targets form clusters by (topleaf, softening octave, displacement octave),
     * drifted ones ride an orphan record. The whole-rank payload scalars below are the reduce over all local targets --
     * a conservative wire-compat fallback (has_cover + empty-rank guard). */
    out->min_OldAcc = DBL_MAX;
    for(int t = 0; t < 6; t++) out->max_soft_by_type[t] = 0.0;
    out->min_soft = DBL_MAX;
    out->has_sink = 0;

    g_let_unbucketable = 0; g_let_unbucketable_first_id = -1;

    /* Node[no] -> topleaf index, over ALL topleaves (owned AND foreign). Ownership is checked AFTER lookup
     * (DomainTask[t]==ThisTask), not baked into the map -- one SSOT lookup. */
    int *tl_lookup = (int *) mymalloc("LET_tl_lookup_scalars", (size_t) MaxNodes * sizeof(int));
#ifdef _OPENMP
    const int tl_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, MaxNodes);
#pragma omp parallel for schedule(static) if(tl_threaded)
#endif
    for(int j = 0; j < MaxNodes; j++) tl_lookup[j] = -1;
    for(int t = 0; t < NTopleaves; t++)
    {
        int no = DomainNodeIndex[t];
        if(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes) tl_lookup[no - All.TreeNodeIndexBase] = t;
    }
    g_my_orphans_n = 0;   /* drift-orphan records rebuilt each payload compute */

    let_payload_targets(out, tl_lookup);
    myfree(tl_lookup);

    /* Resolve orphan-record sentinels to conservative bounds (same convention as the owned slice
     * below): min_OldAcc==DBL_MAX -> 0 (maximally-open relaccel), min_soft==DBL_MAX -> 0. A record
     * exists only if >=1 orphan target set min_soft, so min_soft!=DBL_MAX in practice; guard anyway. */
    for(int k = 0; k < g_my_orphans_n; k++)
    {
        struct LETOrphanRecord *r = &g_my_orphans[k];
        if(r->s.min_OldAcc == DBL_MAX) r->s.min_OldAcc = 0.0;
        if(r->s.min_soft   == DBL_MAX) r->s.min_soft   = 0.0;
    }
    out->n_orphans = g_my_orphans_n;

    /* Resolve whole-rank sentinels. NOTE: min_OldAcc==0 does NOT disable the relative criterion --
     * it makes t_aold=0, i.e. the relaccel test is MAXIMALLY OPEN (conservative). First-step/BH logic
     * is what actually avoids the branch; here we only preserve the conservative-zero semantics. */
    if(out->min_OldAcc == DBL_MAX) out->min_OldAcc = 0.0;  /* no positive OldAcc; conservative-zero (maximally open) */
    if(out->min_soft   == DBL_MAX) out->min_soft   = 0.0;  /* empty cover; conservative (opens softening) */

    /* MY rule-1 cluster cover leaves, formed by let_payload_targets: one per distinct (topleaf, softening octave,
     * displacement octave) among the owned targets = tight member bbox + conservative member-max scalars. An empty owned
     * topleaf has no members, so it yields no cluster. This is the SSOT for the receiver cover -- exchanged to every
     * sender below; the whole-rank payload scalars are wire-compat only. */
    out->n_clusters = g_my_clusters_n;
    /* The relative-criterion activation is not shipped: the cell predicate recomputes it sender-side
     * from All.ErrTolTheta + the first-step test (both global, identical on every rank). */
}

/* ----------------------------------------------------------------------
 * Step 2: payload exchange (Allgather)
 * ---------------------------------------------------------------------- */
extern "C" int let_exchange_payloads(const struct LETPerRankPayload *local,
                                      struct LETPerRankPayload *all_ranks)
{
    return MPI_Allgather(local, sizeof(struct LETPerRankPayload), MPI_BYTE,
                         all_ranks, sizeof(struct LETPerRankPayload), MPI_BYTE,
                         MPI_COMM_WORLD);
}

/* ============================================================================
 * Per-receiver COVER TREE. Receiver R's owned-topleaf boxes ([center-len/2,
 * center+len/2]) arranged as a balanced binary AABB tree, so essentiality tests
 * each source node against a HIERARCHY of compact per-topleaf covers instead of
 * one whole-rank union box. A single union box spans ~the whole domain for a
 * spatially-spread rank, driving min_dist(node,cover)->0, which defeats the PM
 * cutoff + theta cull and imports ~the whole global tree; per-topleaf covers
 * restore that selectivity. Built sender-side each exchange from R's exchanged
 * cluster and orphan records (each box widened by its record's max_displacement)
 * and the replicated top-tree geometry; the opening
 * predicate itself (gravtree_open_decision_cell_ch) is untouched -- this only
 * refines which cover boxes feed it. Scratch is grown once and reused across
 * receivers/exchanges (no allocation in the pack recursion); the tree for the
 * receiver currently being packed is held in the pack context, set by
 * let_pack_for_rank before its pack loop (or, for a destination packed in runs,
 * lent to each worker by let_pack_subset_in_runs).
 * ========================================================================== */
/* Cover-tree node carries BOTH geometry (box) AND the conservative per-cover scalar bounds,
 * combined up the tree from the per-topleaf table (min OldAcc / max soft-by-type / min soft /
 * OR has_sink -- the easiest-to-open value over the subtree, so the aggregate-prune stays
 * conservative per field, identical monotonicity to the geometry proof). let_cover_opens feeds
 * these node-local bounds to the untouched predicate instead of the rank-wide payload scalars. */
struct LETCoverNode {
    double cen[3], half[3];
    int c0, c1;                     /* c0<0 => leaf topleaf */
    /* The opening predicate wants the largest softening over the subtree whatever the type, and
     * the relative-accuracy bound already scaled by the tolerance. Both are fixed once the cover is
     * built and were being recomputed on every query -- a six-element reduction and a multiply per
     * cover node visited, against a query per source node per destination rank. Reduced here
     * instead; the per-type array is not read anywhere else, so it does not need to be carried. */
    double max_soft;                /* relsoft:  max over subtree and over types */
    double aold_min;                /* min_OldAcc scaled by the force-accuracy tolerance */
    double min_soft;                /* node-softening open: min over subtree */
    int    has_sink;                /* sink-direct: OR over subtree */
};
/* Opening-criterion terms that do not vary within a build: the mesh cutoff and whether this is the
 * first step, both read from run-wide state. They were being recomputed for every source node the
 * pack visited, for every destination rank; let_refresh_open_constants() sets them once per pack.
 * They are WRITTEN ONLY by that refresh, before the pack begins, and are read-only for the whole of
 * it -- so a pack that is later divided among threads shares them safely, but anything that would
 * write them from inside the pack has to become part of a per-pack context instead. */
static double g_let_rcut = 0.0, g_let_rcut2 = 0.0;
static int    g_let_is_first_step = 0;
static struct let_wire_field_offsets g_let_wire_off = {};

static void let_refresh_open_constants(void)
{
    g_let_rcut = 0.0;
#ifdef PMGRID
    g_let_rcut = (double) All.Rcut[0];
#ifdef PM_PLACEHIGHRESREGION
    if((double) All.Rcut[1] > g_let_rcut) g_let_rcut = (double) All.Rcut[1];
#endif
#endif
    g_let_rcut2 = g_let_rcut * g_let_rcut;
    /* Same first-step value the walk uses (hybrid opening: relative suppressed on step 0). */
    g_let_is_first_step = (All.Ti_Current == 0 && RestartFlag != 1) ? 1 : 0;
    g_let_wire_off = let_wire_compute_field_offsets();
}

struct LETWireTally {
    size_t pay_bytes;
    long long kicked_records;
    int kicked_records_first;
    long long leaves_plain, leaves_rt, leaves_compact, leaves_full;
    int overflow;
};

/* Direct-to-compact wire buffer: stores 1B kind tags, 4B wire-space sibling links (for fast
 * 4-byte-strided let_relabel_subtree), and tightly packed record payloads in wire order. */
struct LETCompactBuf {
    unsigned char *kinds;
    int           *sib;
    unsigned char *pay;
    int            count;
    int            rec_cap;
    size_t         pay_bytes;
    size_t         pay_cap;
    struct LETWireTally tally;
};

static inline long long let_compact_buf_bytes(const struct LETCompactBuf *cb)
{
    return (long long) cb->rec_cap * (long long)(sizeof(unsigned char) + sizeof(int))
         + (long long) cb->pay_cap;
}

static inline void let_compact_buf_reset(struct LETCompactBuf *cb)
{
    cb->count = 0;
    cb->pay_bytes = 0;
    cb->tally = {0, 0, -1, 0, 0, 0, 0, 0};
}

/* Everything one pack of one destination rank mutates, held together rather than spread across
 * file scope.  With a single pack running this only names the state; it is what lets a later pack
 * give each worker its own, since the cover is rebuilt per destination and its leaf array is
 * partitioned in place.  The buffers persist between packs so a destination reuses the previous
 * one's storage instead of reallocating. */
struct LETPackContext {
    struct LETCoverNode *cover;          /* AABB-tree nodes, root at index 0 */
    int                  cover_cap;
    int                  cover_n;        /* nodes used by the current build */
    struct LETCoverLeaf *cover_leaves;   /* this destination's cover leaves (clusters + orphans),
                                          * each an arbitrary AABB plus its opening scalars by value;
                                          * partitioned in place by cover_build */
    int                  cover_leaf_cap;
    /* what the pack has to report once it is finished */
    long long malformed_singleton;
    int       malformed_singleton_first;   /* lowest malformed node index this pack saw */
    long      realloc_fail_msgs;         /* rate-limits the realloc-failure message */
    int       pack_oom;
    /* Wire-buffer growth this pack asked for.  The memory ledger keeps plain counters on the
     * stated assumption that packing is serial, so the growth is tallied here and handed over
     * once the packs are done rather than from inside them.  The running total only grows
     * within an exchange, so one handover reaches the same peak as many small ones. */
    long long wire_grow_bytes;
    long long wire_failed_bytes;
    /* One destination's compact wire records, packed and relabelled directly here; reused across
     * destinations and retained between exchanges up to the bounded aggregate worker budget. */
    struct LETCompactBuf cb;
    /* storage this pack released when it finished (reported to the memory ledger after its growth) */
    long long wire_released_bytes;
    /* single-particle leaves this pack sent plain-compact, RT-compact, compact, and in full */
    long long leaves_plain, leaves_rt, leaves_compact, leaves_full;
    /* shipped records found carrying the kicked bit (must stay 0), and the lowest such node */
    long long kicked_records;
    int       kicked_records_first;
#if TREE_LEAF_BUCKET_SIZE > 1
    /* One multi-particle leaf's members, gathered once and then used EITHER to accumulate that
     * leaf's aggregate OR to emit the members' own wires -- never gathered twice.  Grown once to
     * the leaf size and reused by every leaf this worker packs, for every destination, because the
     * leaf size is a user parameter that may run to thousands. */
    moment_particle_src<MyFloat> *member_src;
    int                          *member_idx;
    int                           member_cap;
#endif
};

/* One packing context per worker.  Sized once for the thread count and kept, so the cover
 * buffers a destination grows are reused by the next destination that worker takes. */
static struct LETPackContext *g_pack_ctx = NULL;
static int                    g_pack_ctx_n = 0;

static void let_compact_buf_free(struct LETCompactBuf *cb, struct LETPackContext *pk_for_ledger)
{
    if(pk_for_ledger) {pk_for_ledger->wire_released_bytes += let_compact_buf_bytes(cb);}
    free(cb->kinds); cb->kinds = NULL;
    free(cb->sib);   cb->sib   = NULL;
    free(cb->pay);   cb->pay   = NULL;
    cb->count = 0;
    cb->rec_cap = 0;
    cb->pay_bytes = 0;
    cb->pay_cap = 0;
    cb->tally = {0, 0, -1, 0, 0, 0, 0, 0};
}

static void let_pack_release_retained_buffers(void)
{
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        let_compact_buf_free(&g_pack_ctx[t].cb, NULL);
    }
}

static long long let_pack_retained_bytes(void)
{
    long long bytes = 0;
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        bytes += let_compact_buf_bytes(&g_pack_ctx[t].cb);
    }
    return bytes;
}

static int let_pack_workers(void)
{
#ifdef _OPENMP
    int n = omp_get_max_threads();
    return (n > 0) ? n : 1;
#else
    return 1;
#endif
}

/* Grow the pool to the requested worker count and clear what each pack reports; the buffers are
 * left alone so they carry over between exchanges. */
static int let_pack_contexts_prepare(int want)
{
    if(want < 1) {want = 1;}
    if(want > g_pack_ctx_n)
    {
        struct LETPackContext *np = (struct LETPackContext *) realloc(g_pack_ctx, (size_t) want * sizeof(struct LETPackContext));
        /* Refused: keep the pool we already have.  The pack then runs on that many workers --
         * never more, because a worker without its own scratch would share another's. */
        if(!np) {return g_pack_ctx_n;}
        memset(np + g_pack_ctx_n, 0, (size_t)(want - g_pack_ctx_n) * sizeof(struct LETPackContext));
        g_pack_ctx = np; g_pack_ctx_n = want;
    }
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        g_pack_ctx[t].cover_n = 0;
        g_pack_ctx[t].malformed_singleton = 0; g_pack_ctx[t].malformed_singleton_first = -1;
        g_pack_ctx[t].realloc_fail_msgs = 0;   g_pack_ctx[t].pack_oom = 0;
        g_pack_ctx[t].wire_grow_bytes = 0;     g_pack_ctx[t].wire_failed_bytes = 0;
        g_pack_ctx[t].kicked_records = 0;      g_pack_ctx[t].kicked_records_first = -1;
        g_pack_ctx[t].wire_released_bytes = 0;
        g_pack_ctx[t].leaves_plain = 0;        g_pack_ctx[t].leaves_rt = 0;
        g_pack_ctx[t].leaves_compact = 0;      g_pack_ctx[t].leaves_full = 0;
    }
    return g_pack_ctx_n;
}

/* Union box of the leaf range [lo,hi) into out[bmin/bmax] (cover leaves carry their own AABB). */
static void cover_union_box(struct LETPackContext *pk, int lo, int hi, double bmin[3], double bmax[3])
{
    bmin[0]=bmin[1]=bmin[2]= DBL_MAX;
    bmax[0]=bmax[1]=bmax[2]=-DBL_MAX;
    for(int k = lo; k < hi; k++) {
        const struct LETCoverLeaf *L = &pk->cover_leaves[k];
        for(int d = 0; d < 3; d++) {
            if(L->bmin[d] < bmin[d]) bmin[d] = L->bmin[d];
            if(L->bmax[d] > bmax[d]) bmax[d] = L->bmax[d];
        }
    }
}

/* BVH build over the leaf range [lo,hi): split at the SPATIAL MEDIAN of the range's longest axis (partition
 * the context's cover leaves in place by leaf-center along that axis), so aggregate boxes are tight and the walk prunes
 * early. Falls back to the index median for a degenerate partition (coincident centers). The node array is pre-sized
 * to 2*nleaf so no realloc moves an entry during the recursion. */
static int cover_build(struct LETPackContext *pk, int lo, int hi)
{
    int idx = pk->cover_n++;
    double bmin[3], bmax[3];
    cover_union_box(pk, lo, hi, bmin, bmax);
    for(int d = 0; d < 3; d++) {
        pk->cover[idx].cen[d]  = 0.5 * (bmin[d] + bmax[d]);
        pk->cover[idx].half[d] = 0.5 * (bmax[d] - bmin[d]);
    }
    if(hi - lo <= 1) {
        pk->cover[idx].c0 = -1; pk->cover[idx].c1 = -1;
        /* leaf: this cover leaf's opening scalars (a rule-1 cluster, or an orphan record) */
        const struct LETTopleafScalars *s = &pk->cover_leaves[lo].s;
        {double m = 0.0; for(int t = 0; t < 6; t++) if(s->max_soft_by_type[t] > m) m = s->max_soft_by_type[t];
         pk->cover[idx].max_soft = m;}
        pk->cover[idx].aold_min = s->min_OldAcc * All.ErrTolForceAcc;
        pk->cover[idx].min_soft = s->min_soft;
        pk->cover[idx].has_sink = s->has_sink;
        return idx;
    }

    int ax = 0; double ext = bmax[0] - bmin[0];
    if(bmax[1] - bmin[1] > ext) { ax = 1; ext = bmax[1] - bmin[1]; }
    if(bmax[2] - bmin[2] > ext) { ax = 2; ext = bmax[2] - bmin[2]; }
    double split = 0.5 * (bmin[ax] + bmax[ax]);
    int i = lo, j = hi - 1;
    while(i <= j) {
        while(i <= j && 0.5 * (pk->cover_leaves[i].bmin[ax] + pk->cover_leaves[i].bmax[ax]) <  split) i++;
        while(i <= j && 0.5 * (pk->cover_leaves[j].bmin[ax] + pk->cover_leaves[j].bmax[ax]) >= split) j--;
        if(i < j) { struct LETCoverLeaf sw = pk->cover_leaves[i]; pk->cover_leaves[i] = pk->cover_leaves[j]; pk->cover_leaves[j] = sw;
                    i++; j--; }
    }
    int mid = i;
    if(mid <= lo || mid >= hi) mid = (lo + hi) / 2;   /* degenerate split -> index median */

    int l = cover_build(pk, lo, mid);
    int r = cover_build(pk, mid, hi);
    pk->cover[idx].c0 = l; pk->cover[idx].c1 = r;
    /* internal node: combine children conservatively (easiest-to-open per field) */
    pk->cover[idx].max_soft = (pk->cover[l].max_soft > pk->cover[r].max_soft) ? pk->cover[l].max_soft : pk->cover[r].max_soft;
    pk->cover[idx].aold_min = (pk->cover[l].aold_min < pk->cover[r].aold_min) ? pk->cover[l].aold_min : pk->cover[r].aold_min;
    pk->cover[idx].min_soft = (pk->cover[l].min_soft < pk->cover[r].min_soft) ? pk->cover[l].min_soft : pk->cover[r].min_soft;
    pk->cover[idx].has_sink = pk->cover[l].has_sink | pk->cover[r].has_sink;
    return idx;
}

/* Build receiver R's cover tree into the pack context's scratch (root = index 0).
 * Leaves cover_n = 0 if R owns no topleaves (caller's has_cover guard already
 * excludes that case). Returns 0 on success, -1 on realloc failure (preserving any
 * prior pointer/capacity, raising pk->pack_oom, and requesting a controlled stop
 * without dereferencing a null pointer). */
static int let_build_cover_tree(struct LETPackContext *pk, int R)
{
    pk->cover_n = 0;
    /* Cover leaves = R's rule-1 clusters (bbox + scalars, straight from the exchange) + R's drift-orphan
     * records (extra leaves at foreign-topleaf boxes). An empty owned topleaf produced no clusters, so it
     * contributes nothing -- the old populated=0 exclusion is now structural. */
    int ncl    = (g_cluster_off ? g_cluster_off[R + 1] - g_cluster_off[R] : 0);
    int n_orph = (g_orphan_off  ? g_orphan_off[R + 1]  - g_orphan_off[R]  : 0);
    int cap_need = ncl + n_orph;
    if(cap_need == 0) return 0;
    if(pk->cover_leaf_cap < cap_need) {
        struct LETCoverLeaf *nl = (struct LETCoverLeaf *) realloc(pk->cover_leaves, (size_t) cap_need * sizeof(struct LETCoverLeaf));
        if(!nl) {
            printf("let_build_cover_tree: cover-leaf realloc failed (cap_need=%d, rank=%d). Stopping.\n",
                   cap_need, ThisTask);
            fflush(stdout);
            pk->pack_oom = 1;
            endrun(90000091);
            return -1;
        }
        pk->cover_leaves = nl; pk->cover_leaf_cap = cap_need;
    }
    int nleaf = 0;
    /* R's clusters: bbox + scalars are self-contained in the exchanged record. */
    for(int k = (g_cluster_off ? g_cluster_off[R] : 0); k < (g_cluster_off ? g_cluster_off[R + 1] : 0); k++)
        pk->cover_leaves[nleaf++] = g_cluster_all[k];
    /* R's drift-orphans: geometry = the reached foreign topleaf's box (replicated top-tree geometry, valid on
     * every rank), scalars = the merged orphan record. Conservative completeness extension -- never drops coverage. */
    for(int k = (g_orphan_off ? g_orphan_off[R] : 0); k < (g_orphan_off ? g_orphan_off[R + 1] : 0); k++) {
        int t  = g_orphan_all[k].topleaf;
        int no = (t >= 0 && t < NTopleaves) ? DomainNodeIndex[t] : -1;
        if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) continue;
        const struct NODE &nd_or = let_ro_node(no);
        double h = 0.5 * (double) nd_or.len;
        struct LETCoverLeaf *L = &pk->cover_leaves[nleaf++];
        for(int d = 0; d < 3; d++) { L->bmin[d] = (double) nd_or.center[d] - h; L->bmax[d] = (double) nd_or.center[d] + h; }
        L->s = g_orphan_all[k].s;
    }
    /* Widen every leaf by how far its targets may move before the tree is rebuilt, so the cover holds them where the
       walk will find them and not only where they were when the import was pruned.  The one place the cover is
       widened, for clusters and orphans alike. */
    for(int k = 0; k < nleaf; k++) {
        const double d = pk->cover_leaves[k].s.max_displacement;
        for(int dim = 0; dim < 3; dim++) {pk->cover_leaves[k].bmin[dim] -= d; pk->cover_leaves[k].bmax[dim] += d;}
    }
    if(nleaf == 0) return 0;
    int need = 2 * nleaf;                  /* balanced tree over nleaf leaves has <= 2*nleaf-1 nodes */
    if(pk->cover_cap < need) {
        struct LETCoverNode *nc = (struct LETCoverNode *) realloc(pk->cover, (size_t) need * sizeof(struct LETCoverNode));
        if(!nc) {
            printf("let_build_cover_tree: cover-node realloc failed (need=%d, rank=%d). Stopping.\n",
                   need, ThisTask);
            fflush(stdout);
            pk->pack_oom = 1;
            endrun(90000092);
            return -1;
        }
        pk->cover = nc; pk->cover_cap = need;
    }
    cover_build(pk, 0, nleaf);                 /* root = node 0 */
    return 0;
}

/* Does ANY of R's per-topleaf covers OPEN this source node? Walk the cover tree
 * with the SAME predicate; prune a subtree whose AGGREGATE box does not open
 * (conservativeness: child box subset of aggregate => min_dist(node,child) >=
 * min_dist(node,aggregate); every distance-decreasing open test that fires for a
 * child fires for the aggregate, and the PM/theta culls only get looser at the
 * larger aggregate distance => aggregate-not-OPEN => no child OPENs). Short-
 * circuits at the first LEAF topleaf that opens. Iterative (balanced tree depth
 * <= ~log2(NTopleaves) < 40; the 64-slot stack cannot overflow for a balanced
 * build, and the guarded conservative return keeps it correct if it ever could).
 * When hint_leaf names the cover leaf that opened the parent source node, test that
 * leaf first to short-circuit deep subtrees in O(1); if floating-point rounding at an
 * ancestor boundary ever disagrees, testing the leaf directly can only return a
 * conservative superset (never under-ships). */
static int let_cover_opens(struct LETPackContext *pk, double cx, double cy, double cz,
                           double sx, double sy, double sz,
                           double len, double mass, double maxsoft, int node_nsink,
                           double rcut, double rcut2, int is_first_step,
                           int hint_leaf, int *opener_out)
{
    if(opener_out) {*opener_out = -1;}
    if(pk->cover_n <= 0) return 0;
    if(hint_leaf >= 0 && hint_leaf < pk->cover_n && pk->cover[hint_leaf].c0 < 0)
    {
        const struct LETCoverNode *hn = &pk->cover[hint_leaf];
        if(gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
               node_nsink, hn->cen, hn->half,
               hn->max_soft, hn->min_soft, hn->aold_min, hn->has_sink,
               rcut, rcut2, is_first_step) == GRAV_OPEN_NODE)
        {
            if(opener_out) {*opener_out = hint_leaf;}
            return 1;
        }
    }
    int stack[64]; int sp = 0; stack[sp++] = 0;   /* root */
    while(sp > 0) {
        int ci = stack[--sp];
        const struct LETCoverNode *cn = &pk->cover[ci];
        /* per-cover (target-local) scalar bounds -> the untouched predicate; the source node's own
         * maxsoft/n_sink stay the caller's node fields (msoft/n_sink), the cover carries the TARGET side. */
        gravtree_open_t d = gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
            node_nsink, cn->cen, cn->half,
            cn->max_soft, cn->min_soft, cn->aold_min, cn->has_sink, rcut, rcut2, is_first_step);
        if(d != GRAV_OPEN_NODE) continue;         /* aggregate doesn't open -> prune this subtree */
        if(cn->c0 < 0) {
            if(opener_out) {*opener_out = ci;}
            return 1;                             /* a real topleaf opens -> essential */
        }
        if(sp + 2 <= 64) { stack[sp++] = cn->c0; stack[sp++] = cn->c1; }
        else return 1;                            /* depth guard (unreachable for balanced tree): conservative */
    }
    return 0;
}

/* ----------------------------------------------------------------------
 * Essential-node check (worst-case opening criterion for "any particle in R")
 *
 * Returns 1 if SOME particle in R might open this node (must ship + recurse).
 * Returns 0 if NO particle in R will open this node (ship as multipole-only OR
 * skip).
 *
 * Routes the decision through the single shared opening predicate
 * (gravtree_open_decision_cell_ch) -- the SAME acceptance geometry the GPU/CPU
 * walk uses, evaluated over R's per-topleaf cover TREE.  essential == (the walk
 * would OPEN).  Each cover node carries BOTH geometry (box) and the TARGET-LOCAL
 * worst-case scalars (min OldAcc / max soft-by-type / min soft / has_sink,
 * combined up from the exchanged per-topleaf table) -- so the cell opens whenever
 * ANY target in that cover would, but no longer inflated to the rank-wide worst
 * case.  The source node's own maxsoft + n_sink stay caller-supplied node fields.
 * ---------------------------------------------------------------------- */
static int let_node_essential_for_rank(struct LETPackContext *pk, double cx, double cy, double cz,
                                       double sx, double sy, double sz,
                                       double len, double mass, double maxsoft,
                                       int n_sink, int hint_leaf = -1, int *opener_out = NULL)
{
    /* Essential iff ANY of R's per-topleaf covers opens this node.  Cover geometry AND
     * per-cover scalar bounds refine the whole-rank worst case (which spanned ~the whole
     * domain / rank-wide scalar extrema and so never let the PM/theta/relative cull prune);
     * the opening predicate itself is untouched. */
    return let_cover_opens(pk, cx, cy, cz, sx, sy, sz, len, mass, maxsoft, n_sink,
                           g_let_rcut, g_let_rcut2, g_let_is_first_step, hint_leaf, opener_out);
}

/* ----------------------------------------------------------------------
 * Single-particle leaf NODE/extNODE synthesis.
 *
 * Builds a LET wire node for ONE particle by routing it through the shared
 * node-moment construction kernel (gravtree_moment_kernel.h) -- the SAME
 * physics body the live GPU node-moment venues use -- instead of a hand-
 * inlined finalized copy.  A moment_node_ref points at the wire's payload
 * storage; the zeroed wire (memset below) is the fresh accumulator, one
 * particle is added, and moment_finalize normalizes in place.  RT/sink/CR
 * source-input gates come from the shared host helper
 * gravtree_fill_particle_source_inputs (gravtree_moment_sources.h).
 *
 * Sets BITFLAG_MULTIPLEPARTICLES (forced after finalize) so the receiver's
 * walk uses the synthesized multipole directly (exact for a single particle)
 * instead of skipping to a non-existent source-side particle, and tags the wire
 * LET_LEAF_TAG_REAL_LEAF so the receiver consumes it with leaf semantics.
 *
 * Two payloads differ from the previous hand-inlined form, both for a
 * single-particle leaf and both matching the live GPU venues + the CPU
 * anchor (so this is a correctness alignment, not dead-field noise):
 *  - rt_source_lum_s: a sink leaf with sink_lum>0 but no stellar luminosity
 *    now gets the geometric-center (== particle position) fallback from
 *    moment_finalize, not 0.  This feeds grav_sink_fb_angleweight under
 *    RT_SEPARATELY_TRACK_LUMPOS + SINK_PHOTONMOMENTUM at np>=2 -- a real
 *    single-particle correctness fix.
 *  - sink_lum_grad: a gated-in sink whose sink_lum_bol returns exactly 0 now
 *    gets finalize's {0,0,1} fallback rather than the raw angle vector.  The
 *    walk filters on sink_lum>0, so this field is never read in that case.
 *
 * Edge pointers (sibling/nextnode) start as the terminator sentinel; the
 * surrounding pack_recurse caller updates them based on the position of
 * this leaf in the iteration chain.
 * ---------------------------------------------------------------------- */
/* Point a moment_node_ref at a wire's own payload storage.  Shared by the single-particle leaf
 * and by the multi-particle leaf's aggregate so both accumulate through the same field wiring;
 * the zeroed wire is the fresh accumulator in either case. */
static void let_wire_moment_ref(struct LETNodeWire *w, moment_node_ref<MyFloat> *ref_out)
{
    moment_node_ref<MyFloat> &ref = *ref_out;
    ref = moment_node_ref<MyFloat>();
    ref.mass     = &w->node.u.d.mass;
    ref.s        = &w->node.u.d.s;
    ref.vs       = &w->extnode.vs;
    ref.Npart    = &w->node.N_part;
    ref.hmax     = &w->extnode.hmax;
    ref.vmax     = &w->extnode.vmax;
    ref.divVmax  = &w->extnode.divVmax;
    ref.maxsoft  = &w->node.maxsoft;
    ref.bitflags = NULL;   /* multiple-particles bit forced below, after finalize */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    ref.gasmass  = &w->node.gasmass;
#endif
#ifdef RT_USE_GRAVTREE
    ref.stellar_lum = &w->node.stellar_lum[0];
#ifdef CHIMES_STELLAR_FLUXES
    ref.chimes_G0  = &w->node.chimes_stellar_lum_G0[0];
    ref.chimes_ion = &w->node.chimes_stellar_lum_ion[0];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    ref.rt_s  = &w->node.rt_source_lum_s;
    ref.rt_vs = &w->extnode.rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    ref.sink_lum      = &w->node.sink_lum;
    ref.sink_lum_grad = &w->node.sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    ref.cr_inject = &w->node.cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    ref.sink_mass = &w->node.sink_mass;
    ref.sink_pos  = &w->node.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    ref.N_SINK   = &w->node.N_SINK;
    ref.sink_vel = &w->node.sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    ref.sink_acc = &w->node.sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    ref.max_fbvel = &w->node.MaxFeedbackVel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    ref.tidal = &w->node.tidal_tensorps_prevstep.data[0];
#endif
#ifdef DM_SCALARFIELD_SCREENING
    ref.mass_dm = &w->node.mass_dm;
    ref.s_dm    = &w->node.s_dm;
    ref.vs_dm   = &w->extnode.vs_dm;
#endif

}

/* Gather ONE particle's source POD.  Split from the emit half below so a multi-particle leaf can
 * gather each member once and then either accumulate the leaf's aggregate or emit that member's
 * own wire from the same gathered copy.  What the two halves together produce for a single
 * particle is what the one function produced before. */
static void let_fill_particle_src(int p_idx, moment_particle_src<MyFloat> *src_out)
{
    struct particle_data *pa = &P[p_idx];

    /* Build the per-particle source POD for the moment kernel.  Geometry/bounds
     * are venue-owned; RT/sink/CR source inputs come from the shared host gate
     * helper (the same gates the GPU precompute venues apply). */
    memset(src_out, 0, sizeof(*src_out));
    moment_particle_src<MyFloat> &src = *src_out;
    src.mass              = (double) pa->Mass;
    src.pos[0] = (double) pa->Pos[0]; src.pos[1] = (double) pa->Pos[1]; src.pos[2] = (double) pa->Pos[2];
    src.vel[0] = (double) pa->Vel[0]; src.vel[1] = (double) pa->Vel[1]; src.vel[2] = (double) pa->Vel[2];
    src.motion_bound      = particle_motion_speed_bound(p_idx, P, CellP);
    src.type              = pa->Type;
    /* hmax and divVmax are not sent on the LET wire (let_wire_codec.h), so only sink maxsoft
     * under SINGLE_STAR_SINK_DYNAMICS reads kernel_radius; particle_divvel and radius_drifts stay 0. */
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(pa->Type == 5) {src.kernel_radius = (double) pa->KernelRadius;}
#endif
    src.force_softening   = ForceSoftening_KernelRadius(p_idx);
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
    src.sink_mass_reservoir = (double) pa->Sink_Mass_Reservoir;
#endif
#if defined(SPECIAL_POINT_MOTION)
    src.acc_prevstep[0] = (double) pa->Acc_Total_PrevStep[0];
    src.acc_prevstep[1] = (double) pa->Acc_Total_PrevStep[1];
    src.acc_prevstep[2] = (double) pa->Acc_Total_PrevStep[2];
#endif
#if defined(SINK_CALC_DISTANCES) && defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    src.max_feedback_vel = (double) pa->MaxFeedbackVel;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int k = 0; k < 6; k++) { src.tidal_prevstep[k] = (double) pa->tidal_tensorps_prevstep.data[k]; }
#endif
    if(g_let_stage.active && g_let_stage.has_sources && p_idx >= 0 && p_idx < g_let_stage.npart_src)
    {
#ifdef RT_USE_GRAVTREE
        const long base_rt = (long) p_idx * N_RT_FREQ_BINS;
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {src.src_lum[k] = (double) g_let_stage.src_lum[base_rt + k];}
#ifdef CHIMES_STELLAR_FLUXES
        const long base_ch = (long) p_idx * CHIMES_LOCAL_UV_NBINS;
        for(int k = 0; k < CHIMES_LOCAL_UV_NBINS; k++) {
            src.src_lum_G0[k]  = g_let_stage.src_lum_G0[base_ch + k];
            src.src_lum_ion[k] = g_let_stage.src_lum_ion[base_ch + k];
        }
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        src.bh_lum = (double) g_let_stage.bh_lum[p_idx];
        if(src.bh_lum > 0) {
            src.bh_angle[0] = (double) g_let_stage.bh_angle[p_idx][0];
            src.bh_angle[1] = (double) g_let_stage.bh_angle[p_idx][1];
            src.bh_angle[2] = (double) g_let_stage.bh_angle[p_idx][2];
        }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        src.cr_inject = (double) g_let_stage.cr_inject[p_idx];
#endif
    }
    else
    {
        struct gravtree_source_inputs_t in;
        gravtree_fill_particle_source_inputs(p_idx, P, CellP, &in);
#ifdef RT_USE_GRAVTREE
        if(in.rt_active) {
            for(int k = 0; k < N_RT_FREQ_BINS; k++) { src.src_lum[k] = (double) in.src_lum[k]; }
#ifdef CHIMES_STELLAR_FLUXES
            for(int k = 0; k < CHIMES_LOCAL_UV_NBINS; k++) {
                src.src_lum_G0[k]  = in.src_lum_G0[k];
                src.src_lum_ion[k] = in.src_lum_ion[k];
            }
#endif
        }
#endif
#ifdef SINK_PHOTONMOMENTUM
        if(in.bh_active) {
            src.bh_lum      = (double) in.bh_lum;
            src.bh_angle[0] = (double) in.bh_angle[0];
            src.bh_angle[1] = (double) in.bh_angle[1];
            src.bh_angle[2] = (double) in.bh_angle[2];
        }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        src.cr_inject = (double) in.cr_inject;
#endif
    }

}


/* Emit ONE particle's leaf wire from an already-gathered source POD. */
static void let_emit_particle_leaf_from_src(int p_idx, const moment_particle_src<MyFloat> *src_in,
                                            int sib_terminator_sentinel, struct LETNodeWire *w)
{
    const moment_particle_src<MyFloat> &src = *src_in;
    struct particle_data *pa = &P[p_idx];
    Vec3<MyFloat> pos = {(MyFloat) pa->Pos[0], (MyFloat) pa->Pos[1], (MyFloat) pa->Pos[2]};

    memset(w, 0, sizeof(struct LETNodeWire));

    w->remote_id = -1 - p_idx;  /* Negative encoding records the source particle index for diagnostics;
                                  * real internal nodes carry their own node index.  What the wire IS
                                  * -- leaf, aggregate, truncated -- is carried by leaf_tag alone;
                                  * neither pack-side relabeling nor receiver install branches on this sign. */

    /* Point a moment_node_ref at the wire's payload storage and run the shared
     * add_particle + finalize (zero == the memset above for a fresh leaf). */
    moment_node_ref<MyFloat> ref;
    let_wire_moment_ref(w, &ref);
    moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, src);
    moment_finalize<MyFloat>(ref, pos);

    /* wire topology + the forced multiple-particles bit (finalize left bitflags
     * untouched since ref.bitflags was null). */
    w->node.center       = pos;
    w->node.u.d.sibling  = sib_terminator_sentinel;
    w->node.u.d.nextnode = sib_terminator_sentinel;
    w->node.u.d.father   = -1;  /* foreign nodes have no father in OUR tree */
    let_leaf_assign set;
    let_leaf_constant_fields(set, *w, (integertime) All.Ti_Current);   /* tag, size, flags, count, build time */
    w->extnode.Ti_lastkicked = All.Ti_Current;
    w->extnode.Flag = 0;

    /* Foreign-leaf identity sidecar: this singleton ships as a synthesized terminal multipole,
     * but the receiver must consume it with particle-leaf secondary-source semantics.  The node
     * moment already carries every other source field (and for a singleton equals the particle
     * value); the two it cannot carry are Type and AGS_zeta.  Mirror the local-leaf AGS guards
     * EXACTLY: Type always, zeta only when the adaptive-softening field exists, else 0. */
    w->leaf_type     = pa->Type;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    w->leaf_id       = pa->ID;
#endif
    w->leaf_force_softening = (MyFloat) src.force_softening;  /* pure ForceSoftening, NOT the node's
                                                              * conflated maxsoft=max(soft,kernel) */
    w->leaf_ags_zeta = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(pa->Type == 0) { w->leaf_ags_zeta = (MyFloat) pa->AGS_zeta; }
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
    w->leaf_ags_zeta = (MyFloat) pa->AGS_zeta;
#endif
}

/* The single-particle leaf, composed from the two halves above. */
static void let_synthesize_particle_leaf(int p_idx, int sib_terminator_sentinel,
                                          struct LETNodeWire *w)
{
    moment_particle_src<MyFloat> src;
    let_fill_particle_src(p_idx, &src);
    let_emit_particle_leaf_from_src(p_idx, &src, sib_terminator_sentinel, w);
}

#if TREE_LEAF_BUCKET_SIZE > 1
/* ----------------------------------------------------------------------
 * Multi-particle leaf export.
 *
 * A leaf holding several particles has no node of its own: the parent's child slot names the first
 * particle and the rest are chained behind it.  Enumerated as it stands, such a leaf therefore
 * ships one wire per member, and the import a receiver must hold grows with the leaf size.  Below,
 * the leaf is offered as ONE aggregate whenever no target on the receiving rank can open it; when
 * one can, its members ship exactly as they always have.
 * ---------------------------------------------------------------------- */

/* Grow this worker's member scratch to the leaf size, once.  Returns 0 if it cannot be had, in
 * which case the caller simply ships the members one at a time as before. */
static int let_bucket_scratch_ready(struct LETPackContext *pk)
{
    if(pk->member_cap >= TREE_LEAF_BUCKET_SIZE) {return 1;}
    moment_particle_src<MyFloat> *ns = (moment_particle_src<MyFloat> *) realloc(
        pk->member_src, (size_t) TREE_LEAF_BUCKET_SIZE * sizeof(moment_particle_src<MyFloat>));
    if(!ns) {return 0;}
    pk->member_src = ns;
    int *ni = (int *) realloc(pk->member_idx, (size_t) TREE_LEAF_BUCKET_SIZE * sizeof(int));
    if(!ni) {return 0;}
    pk->member_idx = ni;
    pk->member_cap = TREE_LEAF_BUCKET_SIZE;
    return 1;
}

/* The members of the leaf that starts at `head`, as the tree itself defines them: the run of
 * particles from one of the parent's child slots up to the next occupied slot, or -- for the last
 * occupied slot -- up to the parent's own continuation.  The slot array is the build's, not an
 * inference from the walk chain, so the boundary is exact even where two leaves sit side by side.
 *
 * Returns the member count and fills `slot_out`/`boundary_out`/`members_out`; 0 if this particle
 * is not a child slot of `no` (nothing to aggregate); -1 if the chain does not close on the
 * boundary within a leaf's worth of members, which is a malformed local tree. */
static int let_bucket_members(int no, int head, int sib_terminator,
                              int *slot_out, int *boundary_out, int *members_out)
{
    const int psoa = no - All.TreeNodeIndexBase;
    if(psoa < 0 || psoa >= Numnodestree) {return 0;}
    const int *suns = NULL;
    if(g_let_stage.active && g_let_stage.has_suns && psoa < g_let_stage.nnodes) {
        suns = g_let_stage.suns_base + (long) psoa * 8;
    } else {
        struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
        if(!soa || !soa->suns_backup) {return 0;}
        suns = soa->suns_backup + (long) psoa * 8;
    }

    int slot = -1;
    for(int k = 0; k < 8; k++) {if(suns[k] == head) {slot = k; break;}}
    if(slot < 0) {return 0;}   /* not a direct child of this node */

    int boundary = sib_terminator;
    for(int k = slot + 1; k < 8; k++) {if(suns[k] >= 0) {boundary = suns[k]; break;}}

    int n = 0, p = head;
    while(p != boundary)
    {
        if(p < 0 || p >= All.TreeParticleSlots) {return -1;}  /* a member has to be a particle */
        if(n >= TREE_LEAF_BUCKET_SIZE) {return -1;}           /* longer than a leaf can be */
        members_out[n++] = p;
        p = let_ro_nextnode(p);
    }
    if(n < 1) {return -1;}
    *slot_out = slot; *boundary_out = boundary;
    return n;
}

/* A CANDIDATE cube for this leaf, derived from the parent's CURRENT geometry: the octant offset and
 * half-length the build's own expression uses, but evaluated on Nodes[no].len as it stands at pack
 * time.
 *
 * That is NOT necessarily the cube the build emitted.  Growing the retained paths widens every
 * ancestor of a particle kept under a top-leaf it no longer falls in, and that runs before this
 * export, so after any retention the parent is longer than it was when its children were placed --
 * and the octant of a longer parent is a different cube.
 *
 * The candidate is therefore validated rather than trusted: every member is tested against it,
 * wrapping the separation first, and if any falls outside, the parent's own cube is used instead.
 * That one does bound every child, precisely because the growth walked the whole ancestor chain.
 * Either way the caller tests and ships the SAME cube, which is what keeps this decision consistent
 * with the one the receiver will make.  The fallback is containment, not compression: a
 * parent-sized candidate will usually be opened, and then the members ship as before. */
static void let_bucket_cube(int no, int slot, const int *members, int n,
                            double *cen_out, double *len_out)
{
    const struct NODE &nd_b = let_ro_node(no);
    const double plen = (double) nd_b.len;
    const double off  = 0.25 * plen;
    double cen[3];
    cen[0] = (double) nd_b.center[0] + ((slot & 1) ? off : -off);
    cen[1] = (double) nd_b.center[1] + ((slot & 2) ? off : -off);
    cen[2] = (double) nd_b.center[2] + ((slot & 4) ? off : -off);

    int inside = 1;
    for(int m = 0; m < n && inside; m++)
    {
        Vec3<double> sep = {(double) P[members[m]].Pos[0] - cen[0],
                            (double) P[members[m]].Pos[1] - cen[1],
                            (double) P[members[m]].Pos[2] - cen[2]};
        nearest_xyz(sep, -1);
        if(fabs(sep[0]) > off || fabs(sep[1]) > off || fabs(sep[2]) > off) {inside = 0;}
    }
    if(inside) {cen_out[0] = cen[0]; cen_out[1] = cen[1]; cen_out[2] = cen[2]; *len_out = 0.5 * plen;}
    else
    {
        cen_out[0] = (double) nd_b.center[0];
        cen_out[1] = (double) nd_b.center[1];
        cen_out[2] = (double) nd_b.center[2];
        *len_out   = plen;
    }
}

/* The leaf aggregate's own drift allowance over the tree's life -- the widening a real node gets
 * from let_node_len_over_tree_lifetime, for the same reason (the tree stands while its particles
 * move).  The aggregate's vmax was accumulated from its members' own motion bounds, so it already
 * carries each member's dilation, and the interval is the undilated one, as for a real node. */
static double let_aggregate_len_over_tree_lifetime_vmax(double vmax, double len)
{
    if(tree_lifetime_dti() <= 0) {return len;}
    return len + TREE_NODE_WIDENING_DELTA(vmax, tree_lifetime_drift());
}

/* Build the leaf's aggregate wire from the members already gathered in the worker's scratch.
 * Keyed by the head particle, which is the only member any sibling continuation can name, so the
 * relabel map resolves a continuation to this wire with no special case. */
static void let_build_bucket_aggregate(struct LETPackContext *pk, int n, int head,
                                       const double *cen, double len, struct LETNodeWire *w)
{
    memset(w, 0, sizeof(struct LETNodeWire));
    /* Keyed by the HEAD particle.  A sibling continuation can only ever name a direct child slot of
     * the parent, and for a leaf that slot holds the head, so keying the aggregate this way lets
     * RELABEL resolve such a continuation to this wire with no special case -- and the members it
     * replaces emit no wires of their own, so the key stays unique within the subtree. */
    w->remote_id = -1 - head;

    moment_node_ref<MyFloat> ref;
    let_wire_moment_ref(w, &ref);
    for(int m = 0; m < n; m++) {moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, pk->member_src[m]);}
    Vec3<MyFloat> c = {(MyFloat) cen[0], (MyFloat) cen[1], (MyFloat) cen[2]};
    moment_finalize<MyFloat>(ref, c);

    w->node.center       = c;
    w->node.len          = (MyFloat) len;
    w->node.u.d.bitflags = (1u << BITFLAG_MULTIPLEPARTICLES);
    w->node.u.d.sibling  = LET_WIRE_EXIT;
    w->node.u.d.nextnode = LET_WIRE_EXIT;
    w->node.u.d.father   = -1;
    w->node.Ti_current   = All.Ti_Current;
    w->extnode.Ti_lastkicked = All.Ti_Current;
    w->extnode.Flag      = 0;

    /* Terminal and not descendable: its members were not shipped.  Tagged the same way as a node
     * the sender's cover closed on, and for the same reason -- a walk that later opens it is
     * asking for a tree that has gone stale, which a rebuild repairs. */
    w->leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
    w->leaf_type = 0; w->leaf_ags_zeta = 0; w->leaf_force_softening = 0; w->_pad1 = 0;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    w->leaf_id = 0;
#endif
}

#endif

/* ----------------------------------------------------------------------
 * Step 3: pack -- recursive walk producing LETNodeWire array for one rank
 *
 * Buffer growth: amortized doubling.  Caller passes (buf, count, capacity);
 * pack functions grow buf in place via realloc.
 * ---------------------------------------------------------------------- */
/* Set when a LET pack-buffer realloc fails. Reset at the top of
 * let_run_exchange. On failure the packer bails (zeroing the failed rank's
 * payload, no partial subtrees) and let_run_exchange returns nonzero so the
 * caller soft-stops; the Alltoallv still runs (zero counts for failed ranks)
 * before the drain, keeping the MPI choreography intact. */
static int g_let_pack_oom = 0;
/* Rate-limit the realloc-failure message: under real OOM this fires thousands of
   times per step and buries the log. The failed bytes are tallied in the memory
   ledger; a few messages plus that total are enough. */
static long g_let_realloc_fail_msgs = 0;
#define LET_REALLOC_FAIL_MSG_CAP 5
static int let_realloc_fail_should_print(struct LETPackContext *pk)
{
    if(pk->realloc_fail_msgs < LET_REALLOC_FAIL_MSG_CAP) {
        if(++pk->realloc_fail_msgs == LET_REALLOC_FAIL_MSG_CAP) {
            printf("LET pack: further realloc-failure messages suppressed; see the memory ledger LET-wire 'failed' bytes.\n");
        }
        return 1;
    }
    return 0;
}

/* Foreign-leaf identity sidecar arrays (declared in let_data.h).  Allocated and zeroed with the
 * foreign-node storage -- in force_treeallocate for the storage it reserves, in
 * force_tree_grow_foreign_storage for an import larger than that -- and freed in force_treefree.
 * NULL whenever no foreign storage exists. */
int     *ForeignLeafTag  = NULL;
int     *ForeignLeafType = NULL;
MyFloat *ForeignLeafZeta = NULL;
MyFloat *ForeignLeafSoft = NULL;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
/* Kept apart from the sidecars above, with its own capacity, so the tree's allocate/grow/free paths are
 * untouched: reserved before every install to cover the foreign storage, and never shrunk. */
MyIDType *ForeignLeafID = NULL;
static int ForeignLeafIDCap = 0;
static int let_foreign_leaf_id_reserve(int n)
{
    if(n > ForeignLeafIDCap)
    {
        MyIDType *p = (MyIDType *) gpu_tree_alloc_host_built_bytes((size_t) n * sizeof(MyIDType), "tree_foreign_id");
        if(!p) {return 1;}
        if(ForeignLeafID) {gpu_tree_free_bytes(ForeignLeafID);}
        ForeignLeafID = p; ForeignLeafIDCap = n;
    }
    if(n > 0) {memset(ForeignLeafID, 0, (size_t) n * sizeof(MyIDType));}
    return 0;
}
/* At shutdown, before Kokkos is finalized. */
void let_foreign_leaf_id_release(void)
{
    if(ForeignLeafID) {gpu_tree_free_bytes(ForeignLeafID);}
    ForeignLeafID = NULL; ForeignLeafIDCap = 0;
}
#endif

static constexpr int LET_WIRE_MAX_CAP = (int) (
    ((size_t) INT_MAX < (SIZE_MAX / sizeof(struct LETNodeWire)))
        ? (size_t) INT_MAX
        : (SIZE_MAX / sizeof(struct LETNodeWire))
);

/* The encoded streams travel in whole units of this many bytes: large enough that an int count of them
 * spans any one exchange, small enough that the zero padding at the end of a stream does not matter. */
#define LET_WIRE_UNIT_BYTES 64

static void grow_compact_buf(struct LETPackContext *pk, struct LETCompactBuf *cb, int needed_recs, size_t needed_pay)
{
    if(needed_recs <= 0 || needed_recs > LET_WIRE_MAX_CAP) {pk->pack_oom = 1; return;}
    if(needed_pay > SIZE_MAX - LET_WIRE_UNIT_BYTES) {pk->pack_oom = 1; return;}

    if(needed_recs > cb->rec_cap)
    {
        size_t new_cap = (cb->rec_cap <= 0) ? 1024u : (size_t) cb->rec_cap;
        while(new_cap < (size_t) needed_recs)
        {
            if(new_cap > (size_t) LET_WIRE_MAX_CAP / 2u) {new_cap = (size_t) needed_recs; break;}
            new_cap *= 2u;
        }
        if(new_cap > (size_t) LET_WIRE_MAX_CAP) {new_cap = (size_t) LET_WIRE_MAX_CAP;}
        unsigned char *nk = (unsigned char *) realloc(cb->kinds, new_cap * sizeof(unsigned char));
        if(!nk)
        {
            if(let_realloc_fail_should_print(pk))
                printf("LET pack: compact kinds realloc failed (cap=%zu)\n", new_cap);
            pk->wire_failed_bytes += (long long)(new_cap - (size_t) cb->rec_cap) * (long long) sizeof(unsigned char);
            pk->pack_oom = 1;
            return;
        }
        cb->kinds = nk;
        int *ns = (int *) realloc(cb->sib, new_cap * sizeof(int));
        if(!ns)
        {
            if(let_realloc_fail_should_print(pk))
                printf("LET pack: compact sib realloc failed (cap=%zu)\n", new_cap);
            pk->wire_failed_bytes += (long long)(new_cap - (size_t) cb->rec_cap) * (long long) sizeof(int);
            /* kinds already grew; account its growth so the ledger matches cb->rec_cap on cleanup */
            pk->pack_oom = 1;
            return;
        }
        cb->sib = ns;
        pk->wire_grow_bytes += (long long)(new_cap - (size_t) cb->rec_cap) * (long long)(sizeof(unsigned char) + sizeof(int));
        cb->rec_cap = (int) new_cap;
    }

    if(needed_pay > cb->pay_cap)
    {
        const size_t max_pay = SIZE_MAX - LET_WIRE_UNIT_BYTES;
        size_t new_pay = (cb->pay_cap == 0) ? (size_t) 65536u : cb->pay_cap;
        while(new_pay < needed_pay)
        {
            if(new_pay > max_pay / 2u) {new_pay = needed_pay; break;}
            new_pay *= 2u;
        }
        if(new_pay > max_pay) {new_pay = max_pay;}
        unsigned char *np = (unsigned char *) realloc(cb->pay, new_pay);
        if(!np)
        {
            if(let_realloc_fail_should_print(pk))
                printf("LET pack: compact payload realloc failed (bytes=%zu, %g MB)\n",
                       new_pay, (double) new_pay / (1024.0 * 1024.0));
            pk->wire_failed_bytes += (long long)(new_pay - cb->pay_cap);
            pk->pack_oom = 1;
            return;
        }
        cb->pay = np;
        pk->wire_grow_bytes += (long long)(new_pay - cb->pay_cap);
        cb->pay_cap = new_pay;
    }
}

/* Exact-capacity pre-reservation bounded by an aggregate host-DRAM budget across workers.
 * Avoids power-of-two oversizing and is non-fatal on OOM (falls back to incremental growth). */
static void pre_reserve_compact_buf(struct LETPackContext *pk, struct LETCompactBuf *cb,
                                    int target_recs, size_t target_pay)
{
    if(target_recs > cb->rec_cap && target_recs > 0 && target_recs <= LET_WIRE_MAX_CAP)
    {
        unsigned char *nk = (unsigned char *) realloc(cb->kinds, (size_t) target_recs * sizeof(unsigned char));
        if(nk)
        {
            cb->kinds = nk;
            int *ns = (int *) realloc(cb->sib, (size_t) target_recs * sizeof(int));
            if(ns)
            {
                cb->sib = ns;
                pk->wire_grow_bytes += (long long)(target_recs - cb->rec_cap) * (long long)(sizeof(unsigned char) + sizeof(int));
                cb->rec_cap = target_recs;
            }
        }
    }
    if(target_pay > cb->pay_cap && target_pay <= SIZE_MAX - LET_WIRE_UNIT_BYTES)
    {
        unsigned char *np = (unsigned char *) realloc(cb->pay, target_pay);
        if(np)
        {
            cb->pay = np;
            pk->wire_grow_bytes += (long long)(target_pay - cb->pay_cap);
            cb->pay_cap = target_pay;
        }
    }
}

/* A shipped record travels as LEAF when it is a single-particle leaf whose left-out fields hold exactly
 * the values its receiver will restore -- so it installs bit for bit as it would have in full. */
static int let_wire_leaf_eligible(const struct LETNodeWire *w)
{
    if(w->leaf_tag != LET_LEAF_TAG_REAL_LEAF) {return 0;}
    let_leaf_matches same = {1};
    let_leaf_derived_fields(same, *w, (integertime) All.Ti_Current);
    return same.ok;
}

/* Given a record that already passed let_wire_leaf_eligible(), check the additional plain-leaf invariants
 * once (avoiding re-running let_leaf_derived_fields). */
static int let_wire_leaf_plain_extra_eligible(const struct LETNodeWire *w)
{
    let_leaf_matches same = {1};
    let_leaf_plain_extra_fields(same, *w);
    return same.ok;
}

#ifdef RT_USE_GRAVTREE
/* Given a synthesized particle leaf that passed let_wire_leaf_eligible() but carries nonzero RT/CHIMES
 * luminosity, check whether transmitting raw particle velocity in extnode.vs reconstructs every omitted
 * field (including rt_source_lum_s, rt_source_lum_vs, and extnode.vs) bit-for-bit identically. */
static int let_wire_leaf_rt_extra_eligible(const struct LETNodeWire *w)
{
    if(w->remote_id >= 0) {return 0;}
    const int p = -1 - w->remote_id;
    if(p < 0 || p >= NumPart) {return 0;}
    const Vec3<MyFloat> raw_v = {(MyFloat) P[p].Vel[0], (MyFloat) P[p].Vel[1], (MyFloat) P[p].Vel[2]};
    let_leaf_matches same = {1};
    let_leaf_rt_derived_fields(same, *w, raw_v);
    return same.ok;
}
#endif

static inline void let_wire_write_record(let_wire_writer &wr, const struct LETNodeWire &rec, int kind)
{
#ifdef RT_USE_GRAVTREE
    if(kind == LET_WIRE_KIND_LEAF_RT)
    {
        struct LETNodeWire tmp = rec;
        const int p = -1 - rec.remote_id;
        tmp.extnode.vs = Vec3<MyFloat>{(MyFloat) P[p].Vel[0], (MyFloat) P[p].Vel[1], (MyFloat) P[p].Vel[2]};
        let_wire_fields(wr, tmp, kind);
        return;
    }
#endif
    let_wire_fields(wr, rec, kind);
}

/* Classify a full LETNodeWire record via the shared SSOT predicates, update cb->tally, and append its
 * compact wire payload directly to cb.  Returns the new wire record index, or -1 on overflow/OOM. */
static int let_compact_append_wire(struct LETPackContext *pk, struct LETCompactBuf *cb,
                                   const struct LETNodeWire *w, size_t *pay_off_out, int *kind_out)
{
    if(w->node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED))
    {
        cb->tally.kicked_records++;
        if(cb->tally.kicked_records_first < 0 || w->remote_id < cb->tally.kicked_records_first)
            {cb->tally.kicked_records_first = w->remote_id;}
    }
    const int leaf  = let_wire_leaf_eligible(w);
    const int plain = leaf ? let_wire_leaf_plain_extra_eligible(w) : 0;
#ifdef RT_USE_GRAVTREE
    const int rt    = (leaf && !plain) ? let_wire_leaf_rt_extra_eligible(w) : 0;
#else
    const int rt    = 0;
#endif
    if(w->leaf_tag == LET_LEAF_TAG_REAL_LEAF)
    {
        if(plain)     {cb->tally.leaves_plain++;}
        else if(rt)   {cb->tally.leaves_rt++;}
        else if(leaf) {cb->tally.leaves_compact++;}
        else          {cb->tally.leaves_full++;}
    }
    const int kind = plain ? LET_WIRE_KIND_LEAF_PLAIN
                   : (rt   ? LET_WIRE_KIND_LEAF_RT
                   : (leaf ? LET_WIRE_KIND_LEAF : LET_WIRE_KIND_FULL));
    const size_t rbytes = (size_t) g_let_wire_off.record_bytes[kind];
    if(rbytes > SIZE_MAX - cb->pay_bytes) {cb->tally.overflow = 1; pk->pack_oom = 1; return -1;}
    grow_compact_buf(pk, cb, cb->count + 1, cb->pay_bytes + rbytes);
    if(pk->pack_oom) {return -1;}
    const int idx = cb->count++;
    const size_t pay_off = cb->pay_bytes;
    cb->kinds[idx] = (unsigned char) kind;
    cb->sib[idx]   = w->node.u.d.sibling;
    let_wire_writer wr = {cb->pay + pay_off};
    let_wire_write_record(wr, *w, kind);
    cb->pay_bytes += rbytes;
    cb->tally.pay_bytes = cb->pay_bytes;
    if(pay_off_out) {*pay_off_out = pay_off;}
    if(kind_out)    {*kind_out = kind;}
    return idx;
}

/* Write a single-particle LEAF_PLAIN or LEAF_RT record directly into cb (caller has already reserved
 * space in cb).  Uses only the fields read by let_wire_fields() for the compile-time compact kind,
 * skipping full LETNodeWire zeroing, moment accumulation, and post-pass eligibility checks. */
static inline int let_compact_write_fast_leaf_reserved(struct LETCompactBuf *cb, int p_idx,
                                                       const struct LETLeafMeta &lm)
{
    const struct particle_data *pa = &P[p_idx];
    const MyFloat m = (MyFloat) pa->Mass;
    struct LETNodeWire w;
    w.node.center          = Vec3<MyFloat>{(MyFloat) pa->Pos[0], (MyFloat) pa->Pos[1], (MyFloat) pa->Pos[2]};
    w.node.u.d.mass        = m;
    w.node.u.d.sibling     = LET_WIRE_EXIT;
    w.extnode.vmax         = lm.vmax;
    w.leaf_type            = pa->Type;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    w.leaf_ags_zeta        = lm.ags_zeta;
#endif
    w.leaf_force_softening = lm.soft;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    w.leaf_id              = pa->ID;
#endif

    const int idx = cb->count++;
    const int kind = (int) lm.kind;
    cb->kinds[idx] = (unsigned char) kind;
    cb->sib[idx]   = LET_WIRE_EXIT;
    let_wire_writer wr = {cb->pay + cb->pay_bytes};
#ifdef RT_USE_GRAVTREE
    if(kind == LET_WIRE_KIND_LEAF_RT)
    {
        const long base_rt = (long) p_idx * N_RT_FREQ_BINS;
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {w.node.stellar_lum[b] = g_let_stage.src_lum[base_rt + b];}
#ifdef CHIMES_STELLAR_FLUXES
        const long base_ch = (long) p_idx * CHIMES_LOCAL_UV_NBINS;
        for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++)
        {
            w.node.chimes_stellar_lum_G0[b]  = g_let_stage.src_lum_G0[base_ch + b];
            w.node.chimes_stellar_lum_ion[b] = g_let_stage.src_lum_ion[base_ch + b];
        }
#endif
        w.extnode.vs = Vec3<MyFloat>{(MyFloat) pa->Vel[0], (MyFloat) pa->Vel[1], (MyFloat) pa->Vel[2]};
        let_wire_fields(wr, w, LET_WIRE_KIND_LEAF_RT);
        cb->tally.leaves_rt++;
    }
    else
#endif
    {
        w.extnode.vs = (m > (MyFloat) 0)
            ? (moment_weighted_vec3<MyFloat>((double) pa->Mass, (double) pa->Vel[0], (double) pa->Vel[1], (double) pa->Vel[2]) / m)
            : Vec3<MyFloat>{(MyFloat) 0, (MyFloat) 0, (MyFloat) 0};
        let_wire_fields(wr, w, LET_WIRE_KIND_LEAF_PLAIN);
        cb->tally.leaves_plain++;
    }
    cb->pay_bytes += (size_t) g_let_wire_off.record_bytes[kind];
    cb->tally.pay_bytes = cb->pay_bytes;
    return idx;
}

static int let_compact_append_particle_leaf(struct LETPackContext *pk, struct LETCompactBuf *cb, int p_idx)
{
    if(g_let_stage.has_leaf_meta && p_idx >= 0 && p_idx < g_let_stage.npart_leaf_meta)
    {
        const struct LETLeafMeta &lm = g_let_stage.leaf_meta[p_idx];
        if(lm.kind != 0)
        {
            const size_t rbytes = (size_t) g_let_wire_off.record_bytes[lm.kind];
            if(rbytes > SIZE_MAX - cb->pay_bytes) {cb->tally.overflow = 1; pk->pack_oom = 1; return -1;}
            grow_compact_buf(pk, cb, cb->count + 1, cb->pay_bytes + rbytes);
            if(pk->pack_oom) {return -1;}
            return let_compact_write_fast_leaf_reserved(cb, p_idx, lm);
        }
    }
    struct LETNodeWire w;
    let_synthesize_particle_leaf(p_idx, LET_WIRE_EXIT, &w);
    return let_compact_append_wire(pk, cb, &w, NULL, NULL);
}

#if TREE_LEAF_BUCKET_SIZE > 1

/* Ship the multi-particle leaf beginning at `child` under `no`, if that is what `child` begins.
 * Both places that enumerate a node's children use this, so a leaf is treated the same whether it
 * hangs under an interior node or directly under a top leaf.
 *
 * Returns 1 when wires were emitted (and sets first/last wire and the next walk target), 0 when
 * `child` is not the head of a multi-particle leaf and the caller should take its own
 * single-particle path, and -1 when the caller must bail (a malformed chain, or a failed wire
 * reservation; `pack_oom` is set in both cases). */
static int let_emit_leaf_group(struct LETPackContext *pk, int no, int child, int sib_terminator,
                               struct LETCompactBuf *cb,
                               int *first_wire, int *last_wire, int *next_child, int hint_leaf)
{
    int slot = -1, boundary = -1, n = 0;
    if(let_bucket_scratch_ready(pk))
    {
        n = let_bucket_members(no, child, sib_terminator, &slot, &boundary, pk->member_idx);
    }
    if(n < 0)
    {
        printf("LET pack FATAL: the leaf under node %d beginning at particle %d does not close on the "
               "parent's next child (rank %d); the local tree is malformed.\n", no, child, ThisTask);
        fflush(stdout); endrun(90001025);
        pk->pack_oom = 1;   /* endrun is a soft stop that returns: raise the flag the callers test,
                               so no truncated subtree is shipped */
        return -1;
    }
    if(n < 2) {return 0;}   /* a single particle, or nothing this node owns: caller's own path */

    double cen[3], len;
    let_bucket_cube(no, slot, pk->member_idx, n, cen, &len);
    const Vec3<MyFloat> cen_f = {(MyFloat) cen[0], (MyFloat) cen[1], (MyFloat) cen[2]};

    /* Fast path when every member carries precomputed compact-leaf metadata (the common case):
     * compute the 5 opening scalars directly without touching CellP or building member_src[],
     * gathering member_src[] only if the bucket closes (~18%) and otherwise streaming compact
     * leaf records directly into cb. */
    int all_cached = g_let_stage.has_leaf_meta ? 1 : 0;
    if(all_cached)
    {
        for(int m = 0; m < n; m++)
        {
            const int p = pk->member_idx[m];
            if(p < 0 || p >= g_let_stage.npart_leaf_meta || g_let_stage.leaf_meta[p].kind == 0)
            {
                all_cached = 0;
                break;
            }
        }
    }

    MyFloat cand_mass = (MyFloat) 0, cand_vmax = (MyFloat) 0, cand_maxsoft = (MyFloat) 0;
    Vec3<MyFloat> cand_s = {};
    int cand_nsink = 0;

    if(all_cached)
    {
        for(int m = 0; m < n; m++)
        {
            const int p = pk->member_idx[m];
            const struct particle_data *pa = &P[p];
            const struct LETLeafMeta &lm = g_let_stage.leaf_meta[p];
            cand_mass += (MyFloat) pa->Mass;
            cand_s    += moment_weighted_vec3<MyFloat>((double) pa->Mass, (double) pa->Pos[0], (double) pa->Pos[1], (double) pa->Pos[2]);
            if(lm.vmax > cand_vmax)    {cand_vmax = lm.vmax;}
            if(lm.soft > cand_maxsoft) {cand_maxsoft = lm.soft;}
        }
        if(cand_mass > (MyFloat) 0) {cand_s = cand_s / cand_mass;}
        else                        {cand_s = cen_f;}
        /* Every particle with N_SINK > 0 (SINK_CALC_DISTANCES special type) has kind == 0,
         * so all_cached guarantees cand_nsink == 0. */
    }
    else
    {
        for(int m = 0; m < n; m++) {let_fill_particle_src(pk->member_idx[m], &pk->member_src[m]);}
        moment_opening_scalars_from_particles<MyFloat>(
            pk->member_src, n, cen_f,
            &cand_mass, &cand_s, &cand_vmax, &cand_maxsoft, &cand_nsink);
#if !((defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS))
        cand_nsink = 0;
#endif
    }

    /* Decided on exactly the geometry the wire carries, so a receiver applying this same predicate
     * to what it was sent cannot open, within this exchange, what was closed here.  Later motion
     * still can, which is what the truncated-aggregate tag and its repair path are for. */
    const double cand_len_decide = let_aggregate_len_over_tree_lifetime_vmax((double) cand_vmax, len);
    const int cand_essential = let_node_essential_for_rank(pk, cen[0], cen[1], cen[2],
            (double) cand_s[0], (double) cand_s[1], (double) cand_s[2],
            cand_len_decide, (double) cand_mass, (double) cand_maxsoft, cand_nsink, hint_leaf, NULL);

    if(!cand_essential)
    {
        /* No target on the receiving rank opens this leaf: gather member_src if skipped above,
         * build the multipole aggregate on the stack, and append its compact record. */
        if(all_cached)
        {
            for(int m = 0; m < n; m++) {let_fill_particle_src(pk->member_idx[m], &pk->member_src[m]);}
        }
        struct LETNodeWire agg;
        let_build_bucket_aggregate(pk, n, child, cen, len, &agg);
        const int wi = let_compact_append_wire(pk, cb, &agg, NULL, NULL);
        if(wi < 0 || pk->pack_oom) {return -1;}
        *first_wire = *last_wire = wi;
    }
    else if(all_cached)
    {
        size_t batch_pay = 0;
        for(int m = 0; m < n; m++)
        {
            const size_t rbytes = (size_t) g_let_wire_off.record_bytes[g_let_stage.leaf_meta[pk->member_idx[m]].kind];
            if(rbytes > SIZE_MAX - batch_pay) {cb->tally.overflow = 1; pk->pack_oom = 1; return -1;}
            batch_pay += rbytes;
        }
        if(batch_pay > SIZE_MAX - cb->pay_bytes) {cb->tally.overflow = 1; pk->pack_oom = 1; return -1;}
        grow_compact_buf(pk, cb, cb->count + n, cb->pay_bytes + batch_pay);
        if(pk->pack_oom) {return -1;}
        *first_wire = cb->count;
        for(int m = 0; m < n; m++)
        {
            const int p = pk->member_idx[m];
            const int wi = let_compact_write_fast_leaf_reserved(cb, p, g_let_stage.leaf_meta[p]);
            if(m > 0) {cb->sib[wi - 1] = wi;}
            *last_wire = wi;
        }
    }
    else
    {
        /* Some target opens it: the members ship individually, emitted from the copies already gathered. */
        *first_wire = cb->count;
        for(int m = 0; m < n; m++)
        {
            struct LETNodeWire w;
            let_emit_particle_leaf_from_src(pk->member_idx[m], &pk->member_src[m], LET_WIRE_EXIT, &w);
            const int wi = let_compact_append_wire(pk, cb, &w, NULL, NULL);
            if(wi < 0 || pk->pack_oom) {return -1;}
            if(m > 0) {cb->sib[wi - 1] = wi;}
            *last_wire = wi;
        }
    }
    *next_child = boundary;
    return 1;
}
#endif

static void grow_hdr_buf(struct LETPackContext *pk, struct LETSubtreeHeader **buf, int needed, int *capacity)
{
    if(needed <= *capacity) return;
    int new_cap = (*capacity == 0) ? 16 : *capacity;
    while(new_cap < needed) new_cap *= 2;
    struct LETSubtreeHeader *nb = (struct LETSubtreeHeader *) realloc(*buf, (size_t)new_cap * sizeof(struct LETSubtreeHeader));
    if(!nb)
    {
        if(let_realloc_fail_should_print(pk))
            printf("LET pack: hdr realloc failed (cap=%d)\n", new_cap);
        pk->wire_failed_bytes += (long long)(new_cap - *capacity) * (long long) sizeof(struct LETSubtreeHeader);
        pk->pack_oom = 1;   /* leave the buffer and capacity unchanged; caller bails before any OOB write */
        return;
    }
    *buf = nb;
    pk->wire_grow_bytes += (long long)(new_cap - *capacity) * (long long) sizeof(struct LETSubtreeHeader);
    *capacity = new_cap;
}

static void pack_recurse(struct LETPackContext *pk, int no, int sib_terminator,
                          int subtree_root_topleaf_no,  /* unused; kept for future per-subtree edge encoding */
                          struct LETCompactBuf *cb, int hint_leaf)
{
    /* Bounds: must be a local internal node */
    if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) return;

    const struct NODE &nd_src = let_ro_node(no);

    /* Single-particle leaf in source tree: bitflag=0 means walk would skip
     * to nextnode (a particle).  We can't ship the particle, so override
     * bitflag to MULTIPLEPARTICLES so receiver uses our multipole.  Exact
     * for single particle.
     *
     * Decided BEFORE the essentiality prune below, because what the tag records is whether the
     * node can be descended, which is a property of the node, not of whether the sender expected
     * anyone to descend it.  A node holding one particle has nothing underneath to resolve and its
     * multipole IS that particle, so it is a real leaf whether or not it was found essential.
     * Never synthesized from leaf_meta: preserves the source tree node's exact multipole/extnode. */
    if(!(nd_src.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)))
    {
        struct LETNodeWire w;
        w.remote_id = no;
        w.leaf_tag = LET_LEAF_TAG_NODE; w.leaf_type = 0; w.leaf_ags_zeta = 0; w.leaf_force_softening = 0; w._pad1 = 0;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
        w.leaf_id = 0;
#endif
        w.node = nd_src;
        w.node.u.d.bitflags &= ~BITFLAG_TYPEPRESENT_MASK;
        w.extnode = let_ro_extnode(no);
        w.node.u.d.sibling = LET_WIRE_EXIT;
        w.node.u.d.nextnode = LET_WIRE_EXIT;
        w.node.u.d.father = -1;

        int p = nd_src.u.d.nextnode;
        if(p >= 0 && p < All.TreeParticleSlots)
        {
            struct particle_data *pa = &P[p];
            w.leaf_tag      = LET_LEAF_TAG_REAL_LEAF;
            w.leaf_type     = pa->Type;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
            w.leaf_id       = pa->ID;
#endif
            w.leaf_force_softening = (MyFloat) ForceSoftening_KernelRadius(p);
            w.leaf_ags_zeta = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
            if(pa->Type == 0) { w.leaf_ags_zeta = (MyFloat) pa->AGS_zeta; }
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
            w.leaf_ags_zeta = (MyFloat) pa->AGS_zeta;
#endif
        }
        else
        {
            printf("LET pack: single-particle node %d has non-particle nextnode %d (rank %d); the local tree "
                   "is malformed -- the exchange stops once every rank has packed.\n", no, p, ThisTask);
            fflush(stdout);
            pk->malformed_singleton++;
            if(pk->malformed_singleton_first < 0) {pk->malformed_singleton_first = no;}
            w.leaf_tag = LET_LEAF_TAG_UNSHIPPABLE_SUBTREE;   /* not a real leaf, and not descendable */
        }
        w.node.u.d.bitflags |= (1u << BITFLAG_MULTIPLEPARTICLES);
        let_compact_append_wire(pk, cb, &w, NULL, NULL);
        return;  /* no children to recurse into */
    }

    int node_nsink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
    node_nsink = nd_src.N_SINK;
#endif
    int my_opener = -1;
    const double len_decide = let_node_len_over_tree_lifetime(no, (double) nd_src.len);
    const int is_essential = let_node_essential_for_rank(
        pk, (double) nd_src.center[0], (double) nd_src.center[1], (double) nd_src.center[2],
        (double) nd_src.u.d.s[0], (double) nd_src.u.d.s[1], (double) nd_src.u.d.s[2],
        len_decide, (double) nd_src.u.d.mass, (double) nd_src.maxsoft, node_nsink,
        hint_leaf, &my_opener);

    /* Always ship the node (parent expects it).  Deciding essentiality before serialization lets us
     * write the final TRUNCATED_AGGREGATE / NODE leaf_tag directly into the compact stream. */
    struct LETNodeWire w;
    w.remote_id = no;
    w.leaf_tag = is_essential ? LET_LEAF_TAG_NODE : LET_LEAF_TAG_TRUNCATED_AGGREGATE;
    w.leaf_type = 0; w.leaf_ags_zeta = 0; w.leaf_force_softening = 0; w._pad1 = 0;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    w.leaf_id = 0;
#endif
    w.node = nd_src;     /* full struct copy including all #ifdef payloads */
    /* The per-node type-presence bits mean "present and owned by the rank that holds this node",
     * so they must not travel: on the receiver this node describes somebody else's particles, and
     * the receiver's walks only ever look for its own. */
    w.node.u.d.bitflags &= ~BITFLAG_TYPEPRESENT_MASK;
    w.extnode = let_ro_extnode(no);
    w.node.u.d.sibling = LET_WIRE_EXIT;
    w.node.u.d.nextnode = LET_WIRE_EXIT;
    w.node.u.d.father = -1;  /* foreign nodes have no local father */

    size_t my_pay_off = 0;
    int my_kind = LET_WIRE_KIND_FULL;
    const int my_idx = let_compact_append_wire(pk, cb, &w, &my_pay_off, &my_kind);
    if(my_idx < 0 || pk->pack_oom) {return;}

    if(!is_essential)
    {
        return;
    }

    /* Multi-particle internal node: enumerate children via nextnode/sibling chain.
     * After processing all children, link them into a sibling chain in cb->sib[]
     * and patch our nextnode (or UNSHIPPABLE_SUBTREE leaf_tag) directly in cb->pay. */
    int first_child_wire_idx = -1;
    int last_child_wire_idx = -1;
    int child = nd_src.u.d.nextnode;
    while(child != sib_terminator && child >= 0)
    {
        int next_child;
        int child_wire_idx = -1;
#if TREE_LEAF_BUCKET_SIZE > 1
        /* A multi-particle leaf emits several wires at once; the level then continues from the
         * last of them rather than the first. */
        int batch_last_wire_idx = -1;
#endif

        if(child < All.TreeParticleSlots)
        {
#if TREE_LEAF_BUCKET_SIZE > 1
            int grp_first = -1, grp_last = -1;
            const int grp = let_emit_leaf_group(pk, no, child, sib_terminator, cb,
                                                &grp_first, &grp_last, &next_child, my_opener);
            if(grp < 0) {return;}
            if(grp > 0) {child_wire_idx = grp_first; batch_last_wire_idx = grp_last;}
            else
#endif
            {
                child_wire_idx = let_compact_append_particle_leaf(pk, cb, child);
                if(child_wire_idx < 0 || pk->pack_oom) {return;}
                next_child = let_ro_nextnode(child);  /* particle's next walk target */
            }
        }
        else if(child < All.TreeNodeIndexBase)
        {
            printf("LET pack FATAL: child index %d falls between the particle slots (%d) and the node index base (%d) (rank %d).\n",
                   child, All.TreeParticleSlots, All.TreeNodeIndexBase, ThisTask); fflush(stdout); endrun(90001024);
            pk->pack_oom = 1;
            return;
        }
        else if(child < All.TreeNodeIndexBase + MaxNodes)
        {
            /* Local internal node -- recurse */
            int child_sib = let_ro_node(child).u.d.sibling;
            child_wire_idx = cb->count;
            pack_recurse(pk, child, child_sib, subtree_root_topleaf_no, cb, my_opener);
            if(pk->pack_oom) return;   /* recursion hit a realloc OOM: bail */
            if(cb->count == child_wire_idx) child_wire_idx = -1;  /* nothing added */
            next_child = child_sib;
        }
        else if(child < All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes)
        {
            /* Foreign node -- shouldn't happen during pack */
            next_child = Nodes[child].u.d.sibling;
            child_wire_idx = -1;
        }
        else
        {
            /* Pseudo-particle -- skip */
            next_child = Nextnode[All.TreeParticleSlots + (child - All.TreeNodeIndexBase - MaxNodes - MaxForeignNodes)];
            child_wire_idx = -1;
        }

        /* Link this child into the sibling chain */
        if(child_wire_idx >= 0)
        {
            if(first_child_wire_idx < 0) first_child_wire_idx = child_wire_idx;
            if(last_child_wire_idx >= 0)
            {
                cb->sib[last_child_wire_idx] = child_wire_idx;
            }
            last_child_wire_idx = child_wire_idx;
#if TREE_LEAF_BUCKET_SIZE > 1
            if(batch_last_wire_idx >= 0) {last_child_wire_idx = batch_last_wire_idx;}
#endif
        }

        child = next_child;
    }

    /* Patch our nextnode to first child (or UNSHIPPABLE_SUBTREE if no children shipped).
     * Always index cb->pay + my_pay_off: grow_compact_buf may have moved cb->pay during recursion. */
    if(first_child_wire_idx >= 0)
    {
        let_wire_patch_int(cb->pay + my_pay_off, g_let_wire_off.nextnode_off[my_kind], first_child_wire_idx);
        if(last_child_wire_idx >= 0)
        {
            cb->sib[last_child_wire_idx] = LET_EDGE_SENTINEL_ENCODE(my_idx);
        }
    }
    else
    {
        let_wire_patch_int(cb->pay + my_pay_off, g_let_wire_off.leaf_tag_off[my_kind], LET_LEAF_TAG_UNSHIPPABLE_SUBTREE);
    }
}

/* ----------------------------------------------------------------------
 * Wire-space terminator resolution (pack side).
 *
 * EMIT links consecutive shipped children by their wire index directly in sib[]; the
 * only deferred links are the "last child of an internal node" sibling
 * terminators, emitted as LET_EDGE_SENTINEL_ENCODE(parent_wire_idx) because the
 * parent's own sibling is assigned after its recursion returns.  Top-level
 * children under a topleaf end directly at LET_WIRE_EXIT.  Since every parent
 * is emitted strictly before its descendants (lo_w <= parent_w < w), a single
 * O(N) forward pass resolves every encoded sibling directly to its final wire
 * index or LET_WIRE_EXIT without sorting or searching a sender->wire map.
 * ---------------------------------------------------------------------- */
static void let_relabel_subtree(int *sib_arr, int lo_w, int hi_w)
{
    for(int w = lo_w; w < hi_w; w++)
    {
        const int sib = sib_arr[w];
        if(LET_EDGE_SENTINEL_IS_ENCODED(sib))
        {
            const int parent_w = LET_EDGE_SENTINEL_DECODE(sib);
            if(parent_w < lo_w || parent_w >= w)
            {
                printf("LET pack FATAL: invalid relabel parent wire index %d for w=%d in [%d,%d) (rank %d).\n",
                       parent_w, w, lo_w, hi_w, ThisTask);
                fflush(stdout);
                endrun(90000073);
                sib_arr[w] = LET_WIRE_EXIT;
            }
            else
            {
                sib_arr[w] = sib_arr[parent_w];
            }
        }
        /* nextnode is never encoded: it is either a plain first-child wire index or LET_WIRE_EXIT. */
    }
}

/* Stamp resolved wire-space sibling links from cb->sib[lo_w..hi_w) into their encoded payload
 * records while the topleaf's payload slice [pay_lo, cb->pay_bytes) is hot in cache. */
static void let_compact_stamp_siblings(struct LETCompactBuf *cb, int lo_w, int hi_w, size_t pay_lo)
{
    unsigned char *rec_p = cb->pay + pay_lo;
    for(int w = lo_w; w < hi_w; w++)
    {
        const int kind = (int) cb->kinds[w];
        let_wire_patch_int(rec_p, g_let_wire_off.sibling_off[kind], cb->sib[w]);
        rec_p += (size_t) g_let_wire_off.record_bytes[kind];
    }
}

/* ----------------------------------------------------------------------
 * The wire codec stream finalization.
 * ---------------------------------------------------------------------- */
static void let_wire_merge_tally(struct LETPackContext *pk, const struct LETWireTally &t)
{
    pk->kicked_records += t.kicked_records;
    if(t.kicked_records_first >= 0 &&
       (pk->kicked_records_first < 0 || t.kicked_records_first < pk->kicked_records_first))
    {
        pk->kicked_records_first = t.kicked_records_first;
    }
    pk->leaves_plain   += t.leaves_plain;
    pk->leaves_rt      += t.leaves_rt;
    pk->leaves_compact += t.leaves_compact;
    pk->leaves_full    += t.leaves_full;
}

/* Allocate a unit-padded wire stream for `n` kind bytes plus `pay_bytes` payload bytes,
 * zero only the unit-alignment tail padding, update pk's wire ledger, and return the unit
 * count (> 0) or -1 on overflow/OOM (setting pk->pack_oom). */
static long long let_wire_alloc_stream(struct LETPackContext *pk, int n, size_t pay_bytes, unsigned char **out)
{
    *out = NULL;
    if(n <= 0) {return 0;}
    const size_t kind_bytes = (size_t) n;
    if(pay_bytes > SIZE_MAX - kind_bytes) {pk->pack_oom = 1; return -1;}
    const size_t total_bytes = kind_bytes + pay_bytes;
    if(total_bytes > SIZE_MAX - (LET_WIRE_UNIT_BYTES - 1)) {pk->pack_oom = 1; return -1;}
    const size_t units = (total_bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
    if(units > (size_t) INT_MAX || units > SIZE_MAX / LET_WIRE_UNIT_BYTES)
    {
        printf("LET pack: rank %d's import for one destination encodes to %g GB, beyond what one exchange can carry.\n",
               ThisTask, (double) total_bytes / 1e9);
        pk->pack_oom = 1;
        return -1;
    }
    const size_t alloc_bytes = units * LET_WIRE_UNIT_BYTES;
    unsigned char *buf = (unsigned char *) malloc(alloc_bytes);
    if(!buf)
    {
        if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire stream malloc failed (%g MB)\n", (double) alloc_bytes / (1024.0 * 1024.0));}
        pk->wire_failed_bytes += (long long) alloc_bytes;
        pk->pack_oom = 1;
        return -1;
    }
    if(alloc_bytes > total_bytes) {memset(buf + total_bytes, 0, alloc_bytes - total_bytes);}
    pk->wire_grow_bytes += (long long) alloc_bytes;
    *out = buf;
    return (long long) units;
}

/* Finalize an already-packed and sibling-stamped compact buffer into a newly allocated stream:
 * merge diagnostics into pk, allocate the exact unit-padded stream, and copy kinds + payload. */
static long long let_wire_finalize_compact_destination(struct LETPackContext *pk,
                                                       const struct LETCompactBuf *cb,
                                                       unsigned char **out)
{
    *out = NULL;
    const int n = cb->count;
    if(n <= 0) {return 0;}
    let_wire_merge_tally(pk, cb->tally);
    if(cb->tally.overflow) {pk->pack_oom = 1; return -1;}
    const long long units = let_wire_alloc_stream(pk, n, cb->pay_bytes, out);
    if(units <= 0) {return units;}
    unsigned char *buf = *out;
    memcpy(buf, cb->kinds, (size_t) n);
    memcpy(buf + (size_t) n, cb->pay, cb->pay_bytes);
    return units;
}

#ifndef SUBFIND   /* see the top-leaf branch in let_pack_topleaves */
/* The essentiality pack_recurse decides for a node, decided for a top leaf before any of it ships. */
static int let_topleaf_essential(struct LETPackContext *pk, int no, int *opener_out)
{
    const struct NODE &nd_tl = let_ro_node(no);
    int node_nsink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
    node_nsink = nd_tl.N_SINK;
#endif
    return let_node_essential_for_rank(pk, (double) nd_tl.center[0], (double) nd_tl.center[1], (double) nd_tl.center[2],
                                       (double) nd_tl.u.d.s[0], (double) nd_tl.u.d.s[1], (double) nd_tl.u.d.s[2],
                                       let_node_len_over_tree_lifetime(no, (double) nd_tl.len), (double) nd_tl.u.d.mass,
                                       (double) nd_tl.maxsoft, node_nsink, -1, opener_out);
}
#endif

/* Pack own top leaves own_topleaves[k0, k1) against the cover already in pk, into out_buf / out_hdr_buf from index 0:
 * every link a record carries is a wire index in [0, count) or LET_WIRE_EXIT, and each subtree header gives the offset of its
 * top leaf's records, so the packs of consecutive ranges concatenate into the pack of their union by adding each range's start
 * to its links and offsets.  Returns the record count; 0 with *out_hdr_count = 0 when a buffer could not grow or the local
 * tree is malformed (pk->pack_oom is raised either way). */
static int let_pack_topleaves(struct LETPackContext *pk, const int *own_topleaves, int k0, int k1,
                              struct LETCompactBuf *out_cb, int stamp_sib,
                              struct LETSubtreeHeader **out_hdr_buf, int *out_hdr_capacity, int *out_hdr_count)
{
    let_compact_buf_reset(out_cb);
    int hdr_count = 0;
    /* Pack each of OUR topleaves' subtrees independently, entering pack_recurse from the
     * topleaf with sib_terminator = topleaf.sibling (topleaves already in R's domain are R's
     * own data and are skipped -- shipping them would be a self-reference).  R sees each
     * shipped subtree as the foreign content for that topleaf: the unpack step rewrites
     * Nodes[topleaf_in_R].u.d.nextnode = subtree_root. */
    for(int k = k0; k < k1; k++)
    {
        const int i = own_topleaves[k];
        int topleaf_no = DomainNodeIndex[i];
        const struct NODE &nd_tl = let_ro_node(topleaf_no);
        int subtree_root = nd_tl.u.d.nextnode;
        int sib_term = nd_tl.u.d.sibling;

        /* Record wire and payload offsets BEFORE this topleaf's pack, so we can relabel,
         * optionally stamp sibling links, and emit a subtree header on the way out. */
        const int wire_offset_before = out_cb->count;
        const size_t pay_offset_before = out_cb->pay_bytes;

        int first_child_wire_idx = -1;
        int last_child_wire_idx  = -1;
        int child = subtree_root;
        int topleaf_opener = -1;
#ifndef SUBFIND
        if((nd_tl.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) && nd_tl.u.d.mass > 0
           && !let_topleaf_essential(pk, topleaf_no, &topleaf_opener)) {continue;}
#endif
        while(child != sib_term && child >= 0)
        {
            int next_child;
            int child_wire_idx = -1;
#if TREE_LEAF_BUCKET_SIZE > 1
            int batch_last_wire_idx = -1;
#endif
            if(child < All.TreeParticleSlots)
            {
#if TREE_LEAF_BUCKET_SIZE > 1
                int grp_first = -1, grp_last = -1;
                const int grp = let_emit_leaf_group(pk, topleaf_no, child, sib_term, out_cb,
                                                    &grp_first, &grp_last, &next_child, topleaf_opener);
                if(grp < 0) {goto pack_oom_bail;}
                if(grp > 0) {child_wire_idx = grp_first; batch_last_wire_idx = grp_last;}
                else
#endif
                {
                    child_wire_idx = let_compact_append_particle_leaf(pk, out_cb, child);
                    if(child_wire_idx < 0 || pk->pack_oom) {goto pack_oom_bail;}
                    next_child = let_ro_nextnode(child);
                }
            }
            else if(child < All.TreeNodeIndexBase)
            {
                printf("LET pack FATAL: child index %d falls between the particle slots (%d) and the node index base (%d) (rank %d).\n",
                       child, All.TreeParticleSlots, All.TreeNodeIndexBase, ThisTask); fflush(stdout); endrun(90001024);
                pk->pack_oom = 1;
                goto pack_oom_bail;
            }
            else if(child < All.TreeNodeIndexBase + MaxNodes)
            {
                int child_sib = let_ro_node(child).u.d.sibling;
                child_wire_idx = out_cb->count;
                pack_recurse(pk, child, child_sib, topleaf_no, out_cb, topleaf_opener);
                if(pk->pack_oom) goto pack_oom_bail;
                if(out_cb->count == child_wire_idx) child_wire_idx = -1;
                next_child = child_sib;
            }
            else
            {
                next_child = Nextnode[All.TreeParticleSlots + (child - All.TreeNodeIndexBase - MaxNodes - MaxForeignNodes)];
            }
            /* Link this child into the top-level sibling chain */
            if(child_wire_idx >= 0)
            {
                if(first_child_wire_idx < 0) first_child_wire_idx = child_wire_idx;
                if(last_child_wire_idx >= 0)
                    out_cb->sib[last_child_wire_idx] = child_wire_idx;
                last_child_wire_idx = child_wire_idx;
#if TREE_LEAF_BUCKET_SIZE > 1
                if(batch_last_wire_idx >= 0) {last_child_wire_idx = batch_last_wire_idx;}
#endif
            }
            child = next_child;
        }
        /* Last top-level child exits the topleaf subtree directly. */
        if(last_child_wire_idx >= 0)
            out_cb->sib[last_child_wire_idx] = LET_WIRE_EXIT;

        /* Emit subtree header if this topleaf shipped any nodes */
        const int subtree_count = out_cb->count - wire_offset_before;
        if(subtree_count > 0)
        {
            /* RELABEL: resolve every encoded last-child sibling terminator in one O(N) forward pass. */
            let_relabel_subtree(out_cb->sib, wire_offset_before, out_cb->count);
            if(stamp_sib)
            {
                let_compact_stamp_siblings(out_cb, wire_offset_before, out_cb->count, pay_offset_before);
            }

            grow_hdr_buf(pk, out_hdr_buf, hdr_count + 1, out_hdr_capacity);
            if(pk->pack_oom) goto pack_oom_bail;
            (*out_hdr_buf)[hdr_count].topleaf_idx = i;
            (*out_hdr_buf)[hdr_count].wire_offset = wire_offset_before;
            (*out_hdr_buf)[hdr_count].count       = subtree_count;
            (*out_hdr_buf)[hdr_count]._pad0       = 0;
            hdr_count++;
        }
    }
    *out_hdr_count = hdr_count;
    return out_cb->count;

pack_oom_bail:
    out_cb->count = 0;
    out_cb->pay_bytes = 0;
    *out_hdr_count = 0;
    return 0;
}

/* One destination's cover, built once and read by every worker that packs a run of top leaves for it. */
static struct LETPackContext *g_pack_dest = NULL;
static int g_pack_dest_n = 0;

/* A run of own top leaves packed directly into a compact wire buffer for one destination. */
struct LETPackRun {
    int r, dest_idx, k0, k1, n, hcnt, hcap, failed;
    struct LETCompactBuf cb;
    struct LETSubtreeHeader *hdr;
    int rec_base, hdr_base;
    size_t pay_off;
};

/* Pack an explicit list of destinations as per-destination particle-weighted runs of own top leaves
 * across all workers.  Destinations are kept in caller order (heaviest first), and each destination's
 * runs are placed by prefix offsets strictly in ascending top-leaf order (k0) over [dest_run_begin[d],
 * dest_run_end[d]) so the emitted wire stream, links, and subtree headers are bitwise-identical to a
 * single unsplit let_pack_for_rank() call.  A cover or buffer failure makes that destination ship
 * nothing while setting g_let_pack_oom / pk->pack_oom so the collective exchange stays in lockstep. */
static void let_pack_subset_in_runs(int n_workers, const int *own_topleaves, int n_own,
                                    const std::vector<int> &dests, const std::vector<int> &dest_runs,
                                    unsigned char **send_per_rank, int *send_count, int *send_units,
                                    struct LETSubtreeHeader **send_hdr_per_rank, int *send_hdr_count)
{
    const int n_sel = (int) dests.size();
    if(n_sel <= 0) {return;}
    if(g_pack_dest_n < n_sel)
    {
        struct LETPackContext *nd = (struct LETPackContext *) realloc(g_pack_dest, (size_t) n_sel * sizeof(struct LETPackContext));
        if(!nd) {printf("LET pack: destination cover table realloc failed (%d destinations)\n", n_sel); g_let_pack_oom = 1; return;}
        memset(nd + g_pack_dest_n, 0, (size_t)(n_sel - g_pack_dest_n) * sizeof(struct LETPackContext));
        g_pack_dest = nd; g_pack_dest_n = n_sel;
    }
    std::vector<long long> weight_prefix;
    std::vector<struct LETPackRun> runs;
    std::vector<int> dest_run_begin, dest_run_end, bounds, dest_cover_ok, dest_total, dest_ok;
    try
    {
        weight_prefix.assign((size_t) n_own + 1, 0);
        for(int k = 0; k < n_own; k++)
        {
            const long np = let_ro_node(DomainNodeIndex[own_topleaves[k]]).N_part;
            weight_prefix[(size_t) k + 1] = weight_prefix[(size_t) k] + ((np > 0) ? np : 1);
        }
        dest_run_begin.assign((size_t) n_sel, 0);
        dest_run_end.assign((size_t) n_sel, 0);
        for(int d = 0; d < n_sel; d++)
        {
            int per_dest = dest_runs[(size_t) d];
            if(per_dest > n_own) {per_dest = n_own;}
            if(per_dest < 1) {per_dest = 1;}
            bounds.assign((size_t) per_dest + 1, 0);
            bounds[(size_t) per_dest] = n_own;
            for(int c = 1, k = 0; c < per_dest; c++)
            {
                const long long target = weight_prefix[(size_t) n_own] * (long long) c / (long long) per_dest;
                while(k < n_own && weight_prefix[(size_t) k + 1] <= target) {k++;}
                bounds[(size_t) c] = (k > bounds[(size_t) c - 1]) ? k : bounds[(size_t) c - 1] + 1;
                if(bounds[(size_t) c] > n_own - (per_dest - c)) {bounds[(size_t) c] = n_own - (per_dest - c);}
            }
            dest_run_begin[(size_t) d] = (int) runs.size();
            for(int c = 0; c < per_dest; c++)
            {
                if(bounds[(size_t) c + 1] > bounds[(size_t) c])
                {
                    struct LETPackRun x = {};
                    x.r = dests[(size_t) d];
                    x.dest_idx = d;
                    x.k0 = bounds[(size_t) c];
                    x.k1 = bounds[(size_t) c + 1];
                    x.cb.tally.kicked_records_first = -1;
                    runs.push_back(x);
                }
            }
            dest_run_end[(size_t) d] = (int) runs.size();
        }
        dest_cover_ok.assign((size_t) n_sel, 1);
        dest_total.assign((size_t) n_sel, 0);
        dest_ok.assign((size_t) n_sel, 0);
    }
    catch(const std::bad_alloc &)
    {
        printf("LET pack: run-schedule scratch allocation failed (%d destinations, %d own topleaves, rank=%d).\n",
               n_sel, n_own, ThisTask);
        fflush(stdout);
        g_let_pack_oom = 1;
        endrun(90000095);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(int d = 0; d < n_sel; d++)
    {
        g_pack_dest[d].pack_oom = 0;
        if(let_build_cover_tree(&g_pack_dest[d], dests[(size_t) d]) != 0) {dest_cover_ok[(size_t) d] = 0;}
    }
    for(int d = 0; d < n_sel; d++)
    {
        if(!dest_cover_ok[(size_t) d]) {g_let_pack_oom = 1;}
    }

    /* Pass 1: pack each run directly into its compact wire buffer across all workers (siblings stay
     * in x.cb.sib[] until Pass 3 stamps them with rec_base directly into the destination stream). */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(int u = 0; u < (int) runs.size(); u++)
    {
        struct LETPackRun &x = runs[(size_t) u];
        if(!dest_cover_ok[(size_t) x.dest_idx]) {x.failed = 1; continue;}
#ifdef _OPENMP
        struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
        struct LETPackContext *pk = &g_pack_ctx[0];
#endif
        const struct LETPackContext *dc = &g_pack_dest[x.dest_idx];
        struct LETCoverNode *own_cover = pk->cover; struct LETCoverLeaf *own_leaves = pk->cover_leaves;
        const int own_cover_n = pk->cover_n, own_cover_cap = pk->cover_cap, own_leaf_cap = pk->cover_leaf_cap;
        const int prev_oom = pk->pack_oom;
        pk->pack_oom = 0;
        pk->cover = dc->cover; pk->cover_n = dc->cover_n; pk->cover_leaves = dc->cover_leaves;
        pk->cover_cap = dc->cover_cap; pk->cover_leaf_cap = dc->cover_leaf_cap;
        x.n = let_pack_topleaves(pk, own_topleaves, x.k0, x.k1, &x.cb, 0 /* stamp_sib */, &x.hdr, &x.hcap, &x.hcnt);
        x.failed = (pk->pack_oom || x.cb.tally.overflow) ? 1 : 0;
        pk->pack_oom = prev_oom | x.failed;
        pk->cover = own_cover; pk->cover_n = own_cover_n; pk->cover_leaves = own_leaves;
        pk->cover_cap = own_cover_cap; pk->cover_leaf_cap = own_leaf_cap;
    }

    /* Pass 2: prefix-scan each destination's runs strictly in ascending top-leaf order, check bounds,
     * merge diagnostics, and allocate each destination's final wire stream and header array. */
    {
        struct LETPackContext *pk = &g_pack_ctx[0];
        for(int d = 0; d < n_sel; d++)
        {
            const int r = dests[(size_t) d];
            const int u0 = dest_run_begin[(size_t) d], u1 = dest_run_end[(size_t) d];
            long long total_ll = 0, htotal_ll = 0;
            size_t total_pay_bytes = 0;
            int failed = dest_cover_ok[(size_t) d] ? 0 : 1;
            int pay_overflow = 0;
            for(int u = u0; u < u1; u++)
            {
                struct LETPackRun &x = runs[(size_t) u];
                failed |= x.failed;
                if(!failed)
                {
                    if(x.cb.pay_bytes > SIZE_MAX - total_pay_bytes) {pay_overflow = 1;}
                    if(!pay_overflow && total_ll <= (long long) INT_MAX && htotal_ll <= (long long) INT_MAX)
                    {
                        x.rec_base = (int) total_ll;
                        x.hdr_base = (int) htotal_ll;
                        x.pay_off  = total_pay_bytes;
                    }
                    total_ll += x.n;
                    htotal_ll += x.hcnt;
                    if(!pay_overflow) {total_pay_bytes += x.cb.pay_bytes;}
                }
            }
            if(pay_overflow || total_ll > (long long) INT_MAX || total_ll > (long long) LET_WIRE_MAX_CAP || htotal_ll > (long long) INT_MAX)
            {
                failed = 1;
            }

            if(!failed && total_ll > 0)
            {
                for(int u = u0; u < u1; u++) {let_wire_merge_tally(pk, runs[(size_t) u].cb.tally);}
            }

            const int total_i  = (!failed && total_ll > 0) ? (int) total_ll  : 0;
            const int htotal_i = (!failed && total_ll > 0) ? (int) htotal_ll : 0;
            long long units = 0;
            const int prev_oom = pk->pack_oom;
            pk->pack_oom = 0;
            if(!failed && total_i > 0)
            {
                int hcap = 0;
                grow_hdr_buf(pk, &send_hdr_per_rank[r], htotal_i, &hcap);
                if(pk->pack_oom) {failed = 1;}
                else
                {
                    units = let_wire_alloc_stream(pk, total_i, total_pay_bytes, &send_per_rank[r]);
                    if(units < 0) {failed = 1;}
                }
            }
            pk->pack_oom = prev_oom | failed;
            const int ok = (!failed && total_i > 0 && units > 0) ? 1 : 0;
            dest_ok[(size_t) d]    = ok;
            dest_total[(size_t) d] = ok ? total_i : 0;
            send_count[r]          = ok ? total_i : 0;
            send_units[r]          = ok ? (int) units : 0;
            send_hdr_count[r]      = ok ? htotal_i : 0;
        }
    }

    /* Pass 3: copy each run's compact kinds and payload straight into the destination's final wire
     * stream, stamp rebased sibling links from x.cb.sib[], rebase nextnode only on non-compact
     * records, and release the run's temporary buffers immediately. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(int u = 0; u < (int) runs.size(); u++)
    {
        struct LETPackRun &x = runs[(size_t) u];
        const int d = x.dest_idx;
        const int r = x.r;
#ifdef _OPENMP
        struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
        struct LETPackContext *pk = &g_pack_ctx[0];
#endif
        if(dest_ok[(size_t) d] && x.n > 0)
        {
            unsigned char *dst_kinds = send_per_rank[r] + (size_t) x.rec_base;
            unsigned char *dst_pay   = send_per_rank[r] + (size_t) dest_total[(size_t) d] + x.pay_off;
            memcpy(dst_kinds, x.cb.kinds, (size_t) x.n);
            memcpy(dst_pay,   x.cb.pay,   x.cb.pay_bytes);
            const int rec_base = x.rec_base;
            unsigned char *rec_p = dst_pay;
            for(int w = 0; w < x.n; w++)
            {
                const int kind = (int) dst_kinds[w];
                int s = x.cb.sib[w];
                if(s >= 0) {s += rec_base;}
                let_wire_patch_int(rec_p, g_let_wire_off.sibling_off[kind], s);
                if(rec_base != 0)
                {
                    const int noff = g_let_wire_off.nextnode_off[kind];
                    if(noff >= 0)
                    {
                        const int nn = let_wire_read_int(rec_p, noff);
                        if(nn >= 0) {let_wire_patch_int(rec_p, noff, nn + rec_base);}
                    }
                }
                rec_p += (size_t) g_let_wire_off.record_bytes[kind];
            }
            if(x.hcnt > 0)
            {
                struct LETSubtreeHeader *dst_hdr = send_hdr_per_rank[r] + x.hdr_base;
                for(int h = 0; h < x.hcnt; h++)
                {
                    struct LETSubtreeHeader hd = x.hdr[h];
                    hd.wire_offset += rec_base;
                    dst_hdr[h] = hd;
                }
            }
        }
        let_compact_buf_free(&x.cb, pk);
        pk->wire_released_bytes += (long long) x.hcap * (long long) sizeof(struct LETSubtreeHeader);
        free(x.hdr); x.hdr = NULL;
    }
}

extern "C" int let_pack_for_rank(struct LETPackContext *pk, int R,
                                  const struct LETPerRankPayload *all_ranks,
                                  const int *own_topleaves, int n_own_topleaves,
                                  struct LETCompactBuf *out_cb,
                                  struct LETSubtreeHeader **out_hdr_buf,
                                  int *out_hdr_capacity,
                                  int *out_hdr_count)
{
    if(!all_ranks[R].has_cover)
    {
        let_compact_buf_reset(out_cb);
        *out_hdr_count = 0;
        return 0;
    }
    if(let_build_cover_tree(pk, R) != 0)
    {
        let_compact_buf_reset(out_cb);
        *out_hdr_count = 0;
        return 0;
    }
    return let_pack_topleaves(pk, own_topleaves, 0, n_own_topleaves, out_cb, 1 /* stamp_sib */,
                              out_hdr_buf, out_hdr_capacity, out_hdr_count);
}

/* ----------------------------------------------------------------------
 * Step 4 + 5: MPI exchange + install in one scope.
 *
 * GIZMO mymalloc is a strict LIFO stack.  An earlier draft returned
 * flat_recv / flat_hdr_recv to the caller while freeing intermediates
 * in this function -- that left the recv buffers mid-stack and
 * triggered "Wrong call of myfree(): not the last allocated block!"
 * the moment any caller tried to free anything below them.  Solution:
 * keep the unpack call inside this scope, so all temporaries can be
 * released in strict reverse-alloc order before returning.
 * ---------------------------------------------------------------------- */
/* A run of one sender's records and where its payload starts, so that decoding it needs nothing from any
 * other block. */
struct let_decode_block {
    const unsigned char *kinds;     /* the sender's kind bytes, indexed by record */
    const unsigned char *payload;   /* this block's first record */
    const unsigned char *end;       /* end of the sender's stream */
    int sender, rcount, j0, j1, slot_base;   /* rcount: the sender's record count */
    /* The subtree this block's records belong to: their links must stay in wire records [lo, hi), and an exit link
     * becomes exit_to, the subtree's local topleaf continuation.  A block no usable header covers has lo = 0,
     * hi = rcount and exit_to = LET_WIRE_EXIT: its exits are left as they arrive. */
    int lo, hi, exit_to;
};

static let_exchange_status_t let_plan_one_sender(
    int r, const unsigned char *stream, int rcount, int runits,
    const struct LETSubtreeHeader *hdrs, int hcount,
    const int *foreign_slot_prefix,
    std::vector<struct let_decode_block> &blocks_out);
static let_exchange_status_t let_install_planned_blocks(
    const unsigned char *recv_buf, size_t recv_units_total,
    const int *recv_count_per_rank,
    const struct LETSubtreeHeader *recv_hdr_buf,
    const int *recv_hdr_count_per_rank,
    const int *foreign_slot_prefix,
    const std::vector<struct let_decode_block> &blocks);

extern "C" let_exchange_status_t let_exchange_nodes(unsigned char **send_buf_per_rank,
                                   const int *send_count_per_rank,
                                   const int *send_units_per_rank,
                                   struct LETSubtreeHeader **send_hdr_per_rank,
                                   const int *send_hdr_count_per_rank,
                                   long long *foreign_needed_out)
{
    /* First exchange the record counts, the encoded sizes and the header counts.  Records decide the
     * foreign slots and capacity; the encoded sizes decide the transport and its rounds. */
    int *send_counts_int = (int *) mymalloc("LET_send_counts",     NTask * sizeof(int));
    int *recv_counts_int = (int *) mymalloc("LET_recv_counts",     NTask * sizeof(int));
    int *send_units_int  = (int *) mymalloc("LET_send_units",      NTask * sizeof(int));
    int *recv_units_int  = (int *) mymalloc("LET_recv_units",      NTask * sizeof(int));
    int *send_hdr_counts = (int *) mymalloc("LET_send_hdr_counts", NTask * sizeof(int));
    int *recv_hdr_counts = (int *) mymalloc("LET_recv_hdr_counts", NTask * sizeof(int));
    {
        /* the three per-peer figures travel together, in one collective */
        int *both = (int *) mymalloc("LET_count_triples", 6 * NTask * sizeof(int));
        for(int r = 0; r < NTask; r++)
        {
            both[3 * r + 0] = send_count_per_rank[r];
            both[3 * r + 1] = send_units_per_rank[r];
            both[3 * r + 2] = send_hdr_count_per_rank[r];
        }
        MPI_Alltoall(both, 3, MPI_INT, both + 3 * NTask, 3, MPI_INT, MPI_COMM_WORLD);
        for(int r = 0; r < NTask; r++)
        {
            send_counts_int[r] = send_count_per_rank[r]; recv_counts_int[r] = both[3 * NTask + 3 * r + 0];
            send_units_int[r]  = send_units_per_rank[r];  recv_units_int[r]  = both[3 * NTask + 3 * r + 1];
            send_hdr_counts[r] = send_hdr_count_per_rank[r]; recv_hdr_counts[r] = both[3 * NTask + 3 * r + 2];
        }
        myfree(both);
    }

    /* Only the receive total is needed here, to settle capacity before any window installs.
     * Each window computes its own send and header totals from its windowed counts. */
    int total_recv = 0;
    for(int r = 0; r < NTask; r++) { total_recv += recv_counts_int[r]; }

    /* The complete receive vector is in hand, so this rank now knows EXACTLY how many foreign
     * nodes it is about to install -- and it knows it before a single one has been installed.
     * That is what makes the foreign arena affordable: it is sized from this rank's own
     * import -- reserved at tree allocation from this rank's past demand, and grown
     * here if this one is larger -- rather than to an index ceiling every rank shares.
     *
     * Two separate questions, in order.  First, does the import fit the INDEX range?  That is the
     * retryable case and only this one: force_treebuild raises the ceiling and rebuilds, which
     * genuinely fixes it.  It is a rank-local question whose answer is reduced before any rank
     * returns, since a rank that left on its own would strand the others in a later collective. */
    long long foreign_needed = (long long) Numforeignnodes + (long long) total_recv;
    if(foreign_needed_out) *foreign_needed_out = foreign_needed;
    int foreign_short_local = (foreign_needed > (long long) MaxForeignNodes) ? 1 : 0;
    int foreign_short_any   = 0;
    MPI_Allreduce(&foreign_short_local, &foreign_short_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(foreign_short_any)
    {
        myfree(recv_hdr_counts); myfree(send_hdr_counts);
        myfree(recv_units_int);  myfree(send_units_int);
        myfree(recv_counts_int); myfree(send_counts_int);
        return LET_OVERFLOW_RETRYABLE;
    }

    /* Second, is the memory there?  Every rank asks -- one importing nothing asks for nothing --
     * and the answers are reduced, because what follows is collective and because a rank whose
     * tree cannot hold the import must not begin installing into it.  Unlike the ceiling this is
     * not retryable: the ceiling can be raised, node memory cannot, so it joins the hard-failure
     * statuses the caller already drains. */
    int grow_failed_local = (force_tree_grow_foreign_storage(foreign_needed) != 0) ? 1 : 0;
    if(!grow_failed_local && AllocatedForeignNodes > 0)
    {
        /* Every foreign slot with storage must have its leaf identity on both sides before anything is installed: the
           install and its mirror copy skip a missing sidecar silently, and the device walk then reads garbage tags. */
        const struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
        const int host_ok = (ForeignLeafTag && ForeignLeafType && ForeignLeafZeta && ForeignLeafSoft) ? 1 : 0;
        const int mirror_ok = (!mirror || !mirror->center)
                              || (mirror->foreign_leaf_tag && mirror->foreign_leaf_cap >= AllocatedForeignNodes
                                  && gpu_gravity_tree_capacity() >= MaxNodes + AllocatedForeignNodes);
        if(!host_ok || !mirror_ok)
        {
            printf("LET install: rank %d has %d foreign slots of storage but %s "
                   "(host sidecar %d, mirror sidecar %d, mirror nodes %d of %d needed). Stopping.\n", ThisTask, AllocatedForeignNodes,
                   host_ok ? "the GPU node mirror lacks room for them" : "the host lacks their foreign-leaf sidecar", host_ok,
                   mirror ? mirror->foreign_leaf_cap : -1, gpu_gravity_tree_capacity(), MaxNodes + AllocatedForeignNodes);
            fflush(stdout);
            grow_failed_local = 1;
        }
    }
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    if(!grow_failed_local && let_foreign_leaf_id_reserve(AllocatedForeignNodes) != 0)
    {
        printf("LET install: rank %d could not allocate the foreign-leaf ID sidecar for %d slots. Stopping.\n", ThisTask, AllocatedForeignNodes);
        fflush(stdout);
        grow_failed_local = 1;
    }
#endif
    int grow_failed_any   = 0;
    MPI_Allreduce(&grow_failed_local, &grow_failed_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(grow_failed_any)
    {
        myfree(recv_hdr_counts); myfree(send_hdr_counts);
        myfree(recv_units_int);  myfree(send_units_int);
        myfree(recv_counts_int); myfree(send_counts_int);
        return LET_FOREIGN_STORAGE_SHORT;
    }

    /* Where a sender's nodes land is a prefix sum over the receive counts, so each sender's slots
     * follow from the counts alone rather than from how many senders have been installed already.
     * Senders can therefore arrive in any order -- including the round order below -- and every
     * foreign node still occupies the same slot, which keeps the walk order, and so the order the
     * gravity sum is accumulated in, exactly as it is without rounds. */
    int *slot_prefix = (int *) mymalloc("LET_slot_prefix", NTask * sizeof(int));
    {
        int acc = Numforeignnodes;
        for(int r = 0; r < NTask; r++) { slot_prefix[r] = acc; acc += recv_counts_int[r]; }
    }

    /* The flattened buffers live in the Base arena, a fixed reservation this exchange cannot grow,
     * so on a large run the whole exchange does not fit at once and has to go out in rounds.
     *
     * Rounds are groups of consecutive steps of the exchange pattern already used elsewhere in the
     * code (pm_periodic, pm_nonperiodic): at step g a rank trades with the rank whose index differs
     * from its own in exactly the bits of g.  Two properties make that the right pattern here.  It
     * is SYMMETRIC -- at each step a rank sends to and receives from the SAME partner -- so a round's
     * receive volume is as predictable to a rank as its send volume, from counts it already has; a
     * rank can therefore size a round against BOTH sides before anything is exchanged.  And it pairs
     * every two ranks exactly once, so walking every step ships everything.
     *
     * A round covers a range of steps that is the SAME on every rank.  How many steps fit differs
     * per rank and differs with position in the walk, so the count is reduced to the smallest any
     * rank can take, each round, and every rank then takes that many.  Partners with nothing to
     * trade contribute zero counts and no copy, but must NOT be stepped over: skipping a step on one
     * rank and not on another would leave the two disagreeing about which partners a round covers.
     *
     * With room the whole walk is one round, which is one exchange over every partner -- what this
     * did before rounds existed.  Under pressure the rounds shorten, in the limit to a single pair,
     * whose cost is one partner's traffic no matter how large the run's total. */
    const size_t unit_sz = LET_WIRE_UNIT_BYTES;   /* the encoded streams travel in whole units */
    const size_t hdr_sz  = sizeof(struct LETSubtreeHeader);

    int pattern_bits = 0;
    while((1 << pattern_bits) < NTask) pattern_bits++;
    const int n_steps = (1 << pattern_bits);   /* steps 1..n_steps-1 cover every pair once */

    /* Spend at most half of what is free on one round, so the round buffers cannot crowd out the
     * scratch the install path still needs while they are held -- and no more units than an int offset
     * can count in either direction. */
    long long round_budget = (long long) FreeBytes / 2;
    if(round_budget > (long long) INT_MAX * (long long) unit_sz) round_budget = (long long) INT_MAX * (long long) unit_sz;
    if(round_budget < 1) round_budget = 1;

    /* Receive-side arena bytes at one step (nodes + headers); sends stream
     * directly from send_buf_per_rank / send_hdr_per_rank via non-blocking P2P
     * with no flat_send / flat_hdr_send copy or arena allocation. */
    auto step_bytes = [&](int step) -> long long {
        int peer = ThisTask ^ step;
        if(peer >= NTask || peer == ThisTask) return 0;
        return (long long) recv_units_int[peer] * (long long) unit_sz
             + (long long) recv_hdr_counts[peer] * (long long) hdr_sz;
    };

    /* The heaviest single pair, over the WHOLE walk rather than however far the rounds got.  It is
     * the floor on how short a round can be made, so it is what says whether pairing can still keep
     * this inside the arena -- and it is wanted most precisely in the run that stops early, which is
     * exactly the run that would not have scanned every step. */
    long long largest_pair_bytes = 0;
    for(int s = 1; s < n_steps; s++)
    {
        long long b = step_bytes(s);
        if(b > largest_pair_bytes) largest_pair_bytes = b;
    }

    /* Allocate receive offsets (in stream units for the encoded streams and in headers
     * for the headers, NOT bytes) and per-round count arrays. Sends stream directly from
     * send_buf_per_rank / send_hdr_per_rank without flattened send copies. All temporaries
     * are freed in strict reverse order at the end of this function. */
    int *recv_offsets          = (int *) mymalloc("LET_recv_offsets",          NTask * sizeof(int));
    int *recv_hdr_offsets      = (int *) mymalloc("LET_recv_hdr_offsets",      NTask * sizeof(int));
    int *round_send_units      = (int *) mymalloc("LET_round_send_units",      NTask * sizeof(int));
    int *round_recv_units      = (int *) mymalloc("LET_round_recv_units",      NTask * sizeof(int));
    int *round_send_hdr_counts = (int *) mymalloc("LET_round_send_hdr_counts", NTask * sizeof(int));
    int *round_recv_hdr_counts = (int *) mymalloc("LET_round_recv_hdr_counts", NTask * sizeof(int));
    int *round_recv_records    = (int *) mymalloc("LET_round_recv_records",    NTask * sizeof(int));

    let_exchange_status_t unpack_status = LET_OK;
    int step = 1;   /* next step of the exchange pattern; the same on every rank */
    int rounds_done = 0;
    long long largest_round_bytes = 0;

    MPI_Datatype let_unit_type = MPI_DATATYPE_NULL;
    MPI_Datatype let_hdr_type  = MPI_DATATYPE_NULL;
    MPI_Type_contiguous((int) unit_sz, MPI_BYTE, &let_unit_type);
    MPI_Type_commit(&let_unit_type);
    MPI_Type_contiguous((int) hdr_sz, MPI_BYTE, &let_hdr_type);
    MPI_Type_commit(&let_hdr_type);

    while(step < n_steps)
    {
        /* How many further steps THIS rank could take within its budget.  At least one, always:
         * a step that does not fit on its own is reported by the check below rather than skipped,
         * and the walk has to keep moving or it would never finish. */
        int steps_here = 0;
        long long acc = 0;
        for(int s = step; s < n_steps; s++)
        {
            long long add = step_bytes(s);
            if(steps_here > 0 && acc + add > round_budget) break;
            acc += add;
            steps_here++;
        }
        if(steps_here < 1) steps_here = 1;

        /* Every rank has to cover the same steps this round, so the round is as short as the
         * shortest any rank can manage.  Reducing it costs one small collective that replaces the
         * two count exchanges a round needed when the receive side was not predictable. */
        int steps_this_round = 0;
        MPI_Allreduce(&steps_here, &steps_this_round, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(steps_this_round < 1) steps_this_round = 1;
        if(step + steps_this_round > n_steps) steps_this_round = n_steps - step;

        for(int r = 0; r < NTask; r++)
        {
            round_send_units[r]     = 0; round_recv_units[r]     = 0; round_recv_records[r] = 0;
            round_send_hdr_counts[r] = 0; round_recv_hdr_counts[r] = 0;
        }
        /* Both directions of a step are the same partner, so this rank already knows what it will
         * receive as well as what it will send -- no exchange is needed to find out.  A step whose
         * partner does not exist, or has nothing to trade, simply contributes nothing. */
        for(int s = step; s < step + steps_this_round; s++)
        {
            int peer = ThisTask ^ s;
            if(peer >= NTask || peer == ThisTask) continue;
            round_send_units[peer]     = send_units_int[peer];
            round_send_hdr_counts[peer] = send_hdr_counts[peer];
            round_recv_units[peer]     = recv_units_int[peer];
            round_recv_records[peer]    = recv_counts_int[peer];
            round_recv_hdr_counts[peer] = recv_hdr_counts[peer];
        }
        step += steps_this_round;

        int r_off = 0, hr_off = 0;
        for(int r = 0; r < NTask; r++)
        {
            recv_offsets[r]     = r_off;
            recv_hdr_offsets[r] = hr_off;
            r_off  += round_recv_units[r];
            hr_off += round_recv_hdr_counts[r];
        }

        /* Both receive buffers must fit in this rank's remaining arena, checked collectively
         * before allocating so any rank short on space stops cleanly with the rest. */
        long long round_bytes = (long long) gizmo_mymalloc_rounded_size((size_t) r_off  * unit_sz + 1)
                              + (long long) gizmo_mymalloc_rounded_size((size_t) hr_off * hdr_sz + 1);
        long long arena_room  = (long long) FreeBytes;
        rounds_done++;
        if(round_bytes > largest_round_bytes) largest_round_bytes = round_bytes;
        /* Ask the allocator itself, so the two receive blocks are tested for the block table as well as
         * for bytes: a request can fit by size and still exhaust the table, which lands on the same
         * hard floor this check exists to keep the run away from. */
        int short_local = gizmo_alloc_fits_this_rank((size_t) round_bytes, 2) ? 0 : 1;
        int short_any   = 0;
        MPI_Allreduce(&short_local, &short_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(short_any)
        {
            if(short_local)
            {
                if(round_bytes > arena_room)
                {
                    printf("LET exchange: rank %d needs %g MB for one round of transport buffers but has "
                           "%g MB of arena left. Raise Working_Mem_Pool_Per_Task_in_MB, or spread the run "
                           "over more ranks. Stopping.\n",
                           ThisTask, (double) round_bytes / (1024.0 * 1024.0),
                           (double) arena_room / (1024.0 * 1024.0));
                }
                else
                {
                    printf("LET exchange: rank %d cannot take the 2 transport buffers for one round: the "
                           "arena has %g MB free, so this is not a shortage of memory but of its table of "
                           "live blocks. Something above is holding an unusual number of allocations. "
                           "Stopping.\n",
                           ThisTask, (double) arena_room / (1024.0 * 1024.0));
                }
                fflush(stdout);
            }
            unpack_status = LET_ARENA_SHORT;
            break;
        }

        unsigned char *flat_recv = (unsigned char *) mymalloc("LET_flat_recv", (size_t) r_off * unit_sz + 1);
        struct LETSubtreeHeader *flat_hdr_recv = (struct LETSubtreeHeader *) mymalloc("LET_flat_hdr_recv",
            (size_t) hr_off * hdr_sz + 1);

        /* Zero-copy non-blocking P2P exchange: post Irecvs directly into flat_recv /
         * flat_hdr_recv and Isends directly from send_buf_per_rank / send_hdr_per_rank.
         * As each sender's stream+header pair completes in MPI_Waitsome, immediately plan
         * its decode blocks on the host while slower peers are still in flight, then run
         * one single batched GPU/host install for the entire window. Any decode/validation
         * error is latched while draining all posted requests and later rounds so collectives
         * never desynchronize. */
        std::vector<MPI_Request> recv_reqs;
        std::vector<int>         recv_req_peer;
        std::vector<int>         recv_req_bit;   /* 1 = units, 2 = hdrs */
        std::vector<MPI_Request> send_reqs;
        std::vector<int>         need_mask((size_t) NTask, 0);
        std::vector<int>         done_mask((size_t) NTask, 0);
        std::vector<std::vector<struct let_decode_block>> peer_blocks((size_t) NTask);
        recv_reqs.reserve((size_t) NTask * 2u);
        recv_req_peer.reserve((size_t) NTask * 2u);
        recv_req_bit.reserve((size_t) NTask * 2u);
        send_reqs.reserve((size_t) NTask * 2u);

        for(int r = 0; r < NTask; r++)
        {
            if(round_recv_units[r] > 0)
            {
                MPI_Request req = MPI_REQUEST_NULL;
                MPI_Irecv(flat_recv + (size_t) recv_offsets[r] * unit_sz, round_recv_units[r],
                          let_unit_type, r, TAG_LET_UNITS, MPI_COMM_WORLD, &req);
                recv_reqs.push_back(req);
                recv_req_peer.push_back(r);
                recv_req_bit.push_back(1);
                need_mask[(size_t) r] |= 1;
            }
            if(round_recv_hdr_counts[r] > 0)
            {
                MPI_Request req = MPI_REQUEST_NULL;
                MPI_Irecv(flat_hdr_recv + (size_t) recv_hdr_offsets[r], round_recv_hdr_counts[r],
                          let_hdr_type, r, TAG_LET_HDRS, MPI_COMM_WORLD, &req);
                recv_reqs.push_back(req);
                recv_req_peer.push_back(r);
                recv_req_bit.push_back(2);
                need_mask[(size_t) r] |= 2;
            }
        }
        for(int r = 0; r < NTask; r++)
        {
            if(round_send_units[r] > 0 && send_buf_per_rank[r])
            {
                MPI_Request req = MPI_REQUEST_NULL;
                MPI_Isend(send_buf_per_rank[r], round_send_units[r],
                          let_unit_type, r, TAG_LET_UNITS, MPI_COMM_WORLD, &req);
                send_reqs.push_back(req);
            }
            if(round_send_hdr_counts[r] > 0 && send_hdr_per_rank[r])
            {
                MPI_Request req = MPI_REQUEST_NULL;
                MPI_Isend(send_hdr_per_rank[r], round_send_hdr_counts[r],
                          let_hdr_type, r, TAG_LET_HDRS, MPI_COMM_WORLD, &req);
                send_reqs.push_back(req);
            }
        }

        let_exchange_status_t round_status = LET_OK;
        /* Check any sender with no posted recv requests (catches malformed rcount>0 with 0 units/hdrs). */
        for(int r = 0; r < NTask; r++)
        {
            if(need_mask[(size_t) r] != 0) {continue;}
            if(round_recv_records[r] != 0 || round_recv_units[r] != 0 || round_recv_hdr_counts[r] != 0)
            {
                if(round_status == LET_OK && unpack_status == LET_OK)
                {
                    const unsigned char *stream = flat_recv + (size_t) recv_offsets[r] * unit_sz;
                    const struct LETSubtreeHeader *hdrs = flat_hdr_recv + (size_t) recv_hdr_offsets[r];
                    round_status = let_plan_one_sender(r, stream, round_recv_records[r], round_recv_units[r],
                                                       hdrs, round_recv_hdr_counts[r], slot_prefix, peer_blocks[(size_t) r]);
                }
            }
        }

        int pending = (int) recv_reqs.size();
        if(pending > 0)
        {
            std::vector<int> done_idx((size_t) pending);
            while(pending > 0)
            {
                int outcount = 0;
                MPI_Waitsome((int) recv_reqs.size(), recv_reqs.data(), &outcount, done_idx.data(), MPI_STATUSES_IGNORE);
                if(outcount <= 0 || outcount == MPI_UNDEFINED) {break;}
                pending -= outcount;
                for(int k = 0; k < outcount; k++)
                {
                    const int idx = done_idx[(size_t) k];
                    const int r   = recv_req_peer[(size_t) idx];
                    done_mask[(size_t) r] |= recv_req_bit[(size_t) idx];
                    if((done_mask[(size_t) r] & need_mask[(size_t) r]) == need_mask[(size_t) r])
                    {
                        if(round_status == LET_OK && unpack_status == LET_OK)
                        {
                            const unsigned char *stream = flat_recv + (size_t) recv_offsets[r] * unit_sz;
                            const struct LETSubtreeHeader *hdrs = flat_hdr_recv + (size_t) recv_hdr_offsets[r];
                            round_status = let_plan_one_sender(r, stream, round_recv_records[r], round_recv_units[r],
                                                               hdrs, round_recv_hdr_counts[r], slot_prefix, peer_blocks[(size_t) r]);
                        }
                    }
                }
            }
        }

        if(!send_reqs.empty())
        {
            MPI_Waitall((int) send_reqs.size(), send_reqs.data(), MPI_STATUSES_IGNORE);
        }

        if(round_status != LET_OK)
        {
            if(unpack_status == LET_OK) {unpack_status = round_status;}
        }
        else if(unpack_status == LET_OK)
        {
            size_t total_blocks = 0;
            for(int r = 0; r < NTask; r++) {total_blocks += peer_blocks[(size_t) r].size();}
            std::vector<struct let_decode_block> blocks;
            blocks.reserve(total_blocks);
            for(int r = 0; r < NTask; r++)
            {
                blocks.insert(blocks.end(), peer_blocks[(size_t) r].begin(), peer_blocks[(size_t) r].end());
            }
            let_exchange_status_t st = let_install_planned_blocks(
                flat_recv, (size_t) r_off, round_recv_records, flat_hdr_recv,
                round_recv_hdr_counts, slot_prefix, blocks);
            if(st != LET_OK) {unpack_status = st;}
        }

        myfree(flat_hdr_recv);
        myfree(flat_recv);
    }

    MPI_Type_free(&let_hdr_type);
    MPI_Type_free(&let_unit_type);

    /* Report how the exchange was split, once per distinct round count.  The figures are reduced
     * over ranks because the interesting ones belong to whichever rank is under most pressure, and
     * that is never reliably rank 0: on one run rank 0's largest round was a quarter of the rank
     * that ran out, on another it was two thirds. The largest single pair is the figure that says
     * whether pairing can keep bounding this at all -- once one pair alone approaches the arena,
     * rounds cannot get any shorter. */
    {
        long long local[3]  = {largest_round_bytes, largest_pair_bytes, (long long) FreeBytes};
        long long global[3] = {0, 0, 0};
        long long leaves_local[4] = {g_let_leaves_plain, g_let_leaves_rt, g_let_leaves_compact, g_let_leaves_full}, leaves[4] = {0, 0, 0, 0};
        MPI_Reduce(local, global, 2, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local[2], &global[2], 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(leaves_local, leaves, 4, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
        {
            /* Report a changed round count, and also whenever the largest round has grown by a
             * quarter since the last report -- the same growth gating the memory ledger uses.  A run
             * that fits in one round the whole way would otherwise say this once, at its smallest,
             * and never show the exchange growing toward the limit it eventually stops at.  Also
             * whenever the share of single-particle leaves sent stripped (plain+RT) or compact moves by more
             * than five points: a leaf whose left-out fields stop matching what its receiver restores
             * still arrives exactly, but in a larger form, so this is the only place that loss would show. */
            static int last_rounds_reported = -1;
            static long long last_largest_reported = 0;
            static double last_compact_share = -1;
            static double last_stripped_share = -1;
            const long long leaves_tot = leaves[0] + leaves[1] + leaves[2] + leaves[3];
            const double compact_share  = (leaves_tot > 0) ? (double)(leaves[0] + leaves[1] + leaves[2]) / (double) leaves_tot : 1.0;
            const double stripped_share = (leaves_tot > 0) ? (double)(leaves[0] + leaves[1]) / (double) leaves_tot : 1.0;
            if(rounds_done != last_rounds_reported ||
               global[0] > last_largest_reported + last_largest_reported / 4 ||
               fabs(compact_share - last_compact_share) > 0.05 ||
               fabs(stripped_share - last_stripped_share) > 0.05)
            {
                last_rounds_reported  = rounds_done;
                last_largest_reported = global[0];
                last_compact_share    = compact_share;
                last_stripped_share   = stripped_share;
                printf("LET exchange: %d round(s) over %d step(s); largest round %g MB, largest single "
                       "pair %g MB, arena free on the tightest rank %g MB; single-particle leaves sent "
                       "plain %lld, rt %lld, compact %lld, in full %lld\n",
                       rounds_done, n_steps - 1,
                       (double) global[0] / (1024.0 * 1024.0),
                       (double) global[1] / (1024.0 * 1024.0),
                       (double) global[2] / (1024.0 * 1024.0), leaves[0], leaves[1], leaves[2], leaves[3]);
                fflush(stdout);
            }
        }
    }

    /* Free everything in strict reverse-alloc order */
    myfree(round_recv_records);
    myfree(round_recv_hdr_counts);
    myfree(round_send_hdr_counts);
    myfree(round_recv_units);
    myfree(round_send_units);
    myfree(recv_hdr_offsets);
    myfree(recv_offsets);
    myfree(slot_prefix);
    myfree(recv_hdr_counts);
    myfree(send_hdr_counts);
    myfree(recv_units_int);
    myfree(send_units_int);
    myfree(recv_counts_int);
    myfree(send_counts_int);
    return unpack_status;
}

/* ----------------------------------------------------------------------
 * Step 5: install received nodes into the Nodes_base[] foreign slot range and
 *         splice them into the local walk.  The wire graph is self-contained
 *         (pack's let_relabel_subtree() resolved all topology to wire indices /
 *         LET_WIRE_EXIT), so the receiver does NOT reconstruct sender topology.
 *
 * Per sender r (recv_count_per_rank[r] records, encoded in recv_units_per_rank[r] stream units):
 *   - decode each record (the wire codec) into a consecutive foreign slot;
 *   - rebase each u.d.{sibling,nextnode} value V of a record in subtree h: V in h's wire
 *     records -> slot_base+V, V == LET_WIRE_EXIT -> the owning local topleaf's
 *     continuation; anything else is a malformed graph, and every rank stops;
 *   - mirror the record into the GPU tree SoA (and its leaf identity);
 *   - each subtree header h (topleaf_idx in the SHARED DomainNodeIndex[]/
 *     DomainTask[] partition) redirects Nodes[DomainNodeIndex[h.topleaf_idx]]
 *     .u.d.nextnode -> slot_base + h.wire_offset (the subtree root).
 *
 * Buffer-overflow policy: if a sender's slots would run past the foreign storage
 * allocated for this import, return LET_OVERFLOW_RETRYABLE without installing; the
 * force_treebuild loop raises the index ceiling and retries.
 * ---------------------------------------------------------------------- */
/* Records one parallel decode task takes at a time. */
#define LET_DECODE_BLOCK_RECORDS 4096

/* Where a subtree header lands on this rank: its local topleaf, and that topleaf's continuation, to which the
 * subtree's exit links resolve.  Returns 0 for a header that does not describe a usable subtree: its records are
 * then left with their exits unresolved and no topleaf is redirected to them. */
static int let_header_target(const struct LETSubtreeHeader *h, int rcount, int *local_topleaf_no, int *exit_to)
{
    if(h->topleaf_idx < 0 || h->topleaf_idx >= NTopleaves) {return 0;}
    if(h->wire_offset < 0 || h->count <= 0 || h->wire_offset > rcount - h->count) {return 0;}
    const int no = DomainNodeIndex[h->topleaf_idx];
    if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) {return 0;}
    *local_topleaf_no = no;
    *exit_to = Nodes[no].u.d.sibling;
    return 1;
}

/* Check one sender's stream and cut it into blocks: every kind known, the records fitting the stream, and
 * what follows them fewer than one unit of zeros.  A block never spans two subtrees: blocks end at every
 * usable header's boundary as well as every LET_DECODE_BLOCK_RECORDS records, and carry their subtree.  The
 * usable headers must come in increasing, non-overlapping order, as pack writes them.  Returns 0 on a
 * malformed stream or contradictory headers. */
static int let_wire_plan_stream(const unsigned char *stream, int rcount, int runits, int slot_base, int sender,
                                const struct LETSubtreeHeader *hdrs, int hcount, std::vector<struct let_decode_block> &blocks)
{
    const size_t span = (size_t) runits * LET_WIRE_UNIT_BYTES;
    if(rcount <= 0 || runits < 0 || (size_t) rcount > span) {return 0;}
    const size_t full_bytes  = let_wire_record_bytes(LET_WIRE_KIND_FULL);
    const size_t leaf_bytes  = let_wire_record_bytes(LET_WIRE_KIND_LEAF);
    const size_t plain_bytes = let_wire_record_bytes(LET_WIRE_KIND_LEAF_PLAIN);
    const size_t rt_bytes    = let_wire_record_bytes(LET_WIRE_KIND_LEAF_RT);
    size_t off = (size_t) rcount;   /* the records follow the kind bytes; off <= span throughout */
    int pos = 0;                    /* first record not yet cut into a block */
    /* cut records [pos, end) into blocks of one context */
    auto cut = [&](int end, int lo, int hi, int exit_to) -> int {
        for(int j0 = pos; j0 < end; j0 += LET_DECODE_BLOCK_RECORDS)
        {
            const int j1 = (end - j0 > LET_DECODE_BLOCK_RECORDS) ? j0 + LET_DECODE_BLOCK_RECORDS : end;
            blocks.push_back({stream, stream + off, stream + span, sender, rcount, j0, j1, slot_base, lo, hi, exit_to});
            for(int j = j0; j < j1; j++)
            {
                const size_t sz = (stream[j] == LET_WIRE_KIND_FULL)       ? full_bytes
                                : (stream[j] == LET_WIRE_KIND_LEAF)       ? leaf_bytes
                                : (stream[j] == LET_WIRE_KIND_LEAF_PLAIN) ? plain_bytes
                                : (stream[j] == LET_WIRE_KIND_LEAF_RT)    ? rt_bytes : 0;
                if(sz == 0 || sz > span - off) {return 0;}
                off += sz;
            }
        }
        pos = end;
        return 1;
    };
    for(int hh = 0; hh < hcount; hh++)
    {
        int topleaf_no, exit_to;
        if(!let_header_target(&hdrs[hh], rcount, &topleaf_no, &exit_to)) {continue;}
        if(hdrs[hh].wire_offset < pos) {return 0;}
        if(!cut(hdrs[hh].wire_offset, 0, rcount, LET_WIRE_EXIT)) {return 0;}
        if(!cut(hdrs[hh].wire_offset + hdrs[hh].count, hdrs[hh].wire_offset, hdrs[hh].wire_offset + hdrs[hh].count, exit_to)) {return 0;}
    }
    if(!cut(rcount, 0, rcount, LET_WIRE_EXIT)) {return 0;}
    if(span - off >= LET_WIRE_UNIT_BYTES) {return 0;}
    for(size_t q = off; q < span; q++) {if(stream[q]) {return 0;}}
    return 1;
}

/* Decode one block, turn each record's wire links into node slots, and hand the record to the destination with
 * its slot.  A link inside the block's subtree becomes that record's slot, and LET_WIRE_EXIT becomes the subtree's
 * local topleaf continuation (left as it is in a block no header covers).  Returns 0 on a record that cannot be
 * decoded or holds a link that is neither; the failing record and its raw links go to *bad_j, *bad_sib, *bad_next
 * when asked for (the caller's report, after the parallel pass). */
template <class Sink>
static int let_wire_decode_block(const struct let_decode_block &b, Sink &sink,
                                 int *bad_j = NULL, int *bad_sib = NULL, int *bad_next = NULL)
{
    const integertime ti_build = (integertime) All.Ti_Current;   /* an imported leaf's build time: now */
    let_wire_reader rd = {b.payload, b.end, 0};
    for(int j = b.j0; j < b.j1; j++)
    {
        struct LETNodeWire rec;
        if(bad_j) {*bad_j = j;}
        if(!let_wire_decode(b.kinds[j], rd, &rec, ti_build)) {return 0;}
        if(!let_wire_link_record(rec, b.lo, b.hi, b.exit_to, b.slot_base))
        {
            if(bad_sib) {*bad_sib = rec.node.u.d.sibling;}
            if(bad_next) {*bad_next = rec.node.u.d.nextnode;}
            return 0;
        }
        sink.put(b.slot_base + j, rec);
    }
    return 1;
}

/* A destination that keeps nothing: re-decoding the failed block through it names the failing record. */
struct let_discard_sink {
    void put(int, const struct LETNodeWire &) const {}
};

/* Decode every block, in parallel: each record lands in its own slot, so the result is the same however the
 * work is split.  Returns the lowest failing block (so what is reported does not depend on thread timing),
 * or -1.  The loop's end is a barrier: every record is in before the caller touches any of them. */
template <class Sink>
static long long let_wire_decode_blocks(const std::vector<struct let_decode_block> &blocks, Sink &sink)
{
    long long first_bad = LLONG_MAX;
    const long long nb = (long long) blocks.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for(long long k = 0; k < nb; k++)
    {
        if(!let_wire_decode_block(blocks[(size_t) k], sink))
        {
#ifdef _OPENMP
#pragma omp critical(let_wire_decode_fail)
#endif
            {if(k < first_bad) {first_bad = k;}}
        }
    }
    return (first_bad == LLONG_MAX) ? -1 : first_bad;
}

/* The install destination: a decoded record into its node slot, its foreign-leaf identity sidecar (at
 * foreign_slot = no - (TreeNodeIndexBase+MaxNodes), NOT the SoA index no-TreeNodeIndexBase; non-leaf records
 * carry leaf_tag 0), and the GPU mirror of both. */
struct let_install_sink {
    struct gpu_gravity_tree_soa_t *mirror;
    void put(int abs_idx, const struct LETNodeWire &rec) const
    {
        Nodes[abs_idx]    = rec.node;
        Extnodes[abs_idx] = rec.extnode;
        const int foreign_slot = abs_idx - (All.TreeNodeIndexBase + MaxNodes);
        if(ForeignLeafTag && foreign_slot >= 0 && foreign_slot < AllocatedForeignNodes)
        {
            ForeignLeafTag[foreign_slot]  = rec.leaf_tag;
            ForeignLeafType[foreign_slot] = rec.leaf_type;
            ForeignLeafZeta[foreign_slot] = rec.leaf_ags_zeta;
            ForeignLeafSoft[foreign_slot] = rec.leaf_force_softening;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
            if(ForeignLeafID && foreign_slot < ForeignLeafIDCap) {ForeignLeafID[foreign_slot] = rec.leaf_id;}
#endif
        }
        gpu_mirror_publish_imported_node(mirror, abs_idx, &rec);
    }
};


static let_exchange_status_t let_plan_one_sender(
    int r, const unsigned char *stream, int rcount, int runits,
    const struct LETSubtreeHeader *hdrs, int hcount,
    const int *foreign_slot_prefix,
    std::vector<struct let_decode_block> &blocks_out)
{
    if(rcount == 0)
    {
        if(runits != 0 || hcount != 0)
        {
            printf("LET install: rank %d sent no records but %d units and %d headers to rank %d; stopping.\n",
                   r, runits, hcount, ThisTask);
            fflush(stdout);
            return LET_UNPACK_INTERNAL;
        }
        return LET_OK;
    }
    /* This sender's slots come from the prefix over the receive counts, not from arrival or
     * round order. The storage was checked against that same complete receive vector (and grown
     * to it if short), so a shortfall here is an internal inconsistency rather than a retryable
     * index-range overflow. */
    if((long long) foreign_slot_prefix[r] + (long long) rcount > (long long) AllocatedForeignNodes)
    {
        printf("LET install FATAL: sender %d needs foreign slots up to %lld but only %d are allocated (rank %d).\n",
               r, (long long) foreign_slot_prefix[r] + (long long) rcount, AllocatedForeignNodes, ThisTask);
        fflush(stdout);
        return LET_UNPACK_INTERNAL;
    }
    const int slot_base = All.TreeNodeIndexBase + MaxNodes + foreign_slot_prefix[r];
    if(!let_wire_plan_stream(stream, rcount, runits, slot_base, r, hdrs, hcount, blocks_out))
    {
        printf("LET install: the stream from rank %d (%d records in %d units, %d subtree headers) is malformed or "
               "its headers overlap, on rank %d; stopping.\n", r, rcount, runits, hcount, ThisTask);
        fflush(stdout);
        return LET_UNPACK_INTERNAL;
    }
    return LET_OK;
}

static let_exchange_status_t let_install_planned_blocks(
    const unsigned char *recv_buf, size_t recv_units_total,
    const int *recv_count_per_rank,
    const struct LETSubtreeHeader *recv_hdr_buf,
    const int *recv_hdr_count_per_rank,
    const int *foreign_slot_prefix,
    const std::vector<struct let_decode_block> &blocks)
{
    struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
    if(!blocks.empty() && (!mirror || !mirror->center || !mirror->foreign_leaf_tag
                           || (long long) gpu_gravity_tree_capacity() < (long long) MaxNodes + AllocatedForeignNodes
                           || mirror->foreign_leaf_cap < AllocatedForeignNodes))
    {
        printf("LET install: rank %d has no device mirror for its %d foreign slots (mirror %s, %d slots for %d local + foreign, "
               "identity mirror %d); stopping.\n", ThisTask, AllocatedForeignNodes, (mirror && mirror->center) ? "present" : "absent",
               gpu_gravity_tree_capacity(), MaxNodes + AllocatedForeignNodes, (mirror && mirror->foreign_leaf_tag) ? mirror->foreign_leaf_cap : 0);
        fflush(stdout);
        return LET_UNPACK_INTERNAL;
    }
    long long bad = -2;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    if(!blocks.empty())
    {
        std::vector<struct let_install_block> dev_blocks(blocks.size());
        for(size_t k = 0; k < blocks.size(); k++)
        {
            const struct let_decode_block &b = blocks[k];
            dev_blocks[k] = {(long long)(b.kinds - recv_buf), (long long)(b.payload - recv_buf), (long long)(b.end - recv_buf),
                             b.sender, b.rcount, b.j0, b.j1, b.slot_base, b.lo, b.hi, b.exit_to};
        }
        struct let_wire_kind_sizes kind_sizes = {{0, 0, 0, 0, 0}};
        kind_sizes.bytes[LET_WIRE_KIND_FULL]       = (int) let_wire_record_bytes(LET_WIRE_KIND_FULL);
        kind_sizes.bytes[LET_WIRE_KIND_LEAF]       = (int) let_wire_record_bytes(LET_WIRE_KIND_LEAF);
        kind_sizes.bytes[LET_WIRE_KIND_LEAF_PLAIN] = (int) let_wire_record_bytes(LET_WIRE_KIND_LEAF_PLAIN);
        kind_sizes.bytes[LET_WIRE_KIND_LEAF_RT]    = (int) let_wire_record_bytes(LET_WIRE_KIND_LEAF_RT);
        bad = gpu_let_install_blocks(recv_buf, recv_units_total * LET_WIRE_UNIT_BYTES, dev_blocks.data(), (int) dev_blocks.size(),
                                     (integertime) All.Ti_Current, kind_sizes,
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
                                     ForeignLeafIDCap);
#else
                                     0);
#endif
    }
#endif
    if(bad == -2)
    {
        let_install_sink sink = {mirror};
        bad = let_wire_decode_blocks(blocks, sink);
    }
    if(bad >= 0)
    {
        const struct let_decode_block &b = blocks[(size_t) bad];
        let_discard_sink discard;
        int j = -1, sib = LET_WIRE_EXIT, next = LET_WIRE_EXIT;
        let_wire_decode_block(b, discard, &j, &sib, &next);
        if(sib == LET_WIRE_EXIT && next == LET_WIRE_EXIT)
            printf("LET install: record %d from rank %d could not be decoded on rank %d; stopping.\n", j, b.sender, ThisTask);
        else
            printf("LET install: record %d from rank %d links outside its subtree's records %d..%d of %d (sibling %d, "
                   "nextnode %d; %d marks an exit) on rank %d; stopping.\n", j, b.sender, b.lo, b.hi - 1, b.rcount, sib, next,
                   LET_WIRE_EXIT, ThisTask);
        fflush(stdout);
        return LET_UNPACK_INTERNAL;
    }

    int hdr_off = 0;
    for(int r = 0; r < NTask; r++)
    {
        const int rcount = recv_count_per_rank[r];
        const int hcount = recv_hdr_count_per_rank[r];
        if(rcount == 0) {continue;}
        const int slot_base = All.TreeNodeIndexBase + MaxNodes + foreign_slot_prefix[r];
        for(int hh = 0; hh < hcount; hh++)
        {
            const struct LETSubtreeHeader *h = &recv_hdr_buf[hdr_off + hh];
            int local_topleaf_no, exit_to;
            if(!let_header_target(h, rcount, &local_topleaf_no, &exit_to)) {continue;}
            Nodes[local_topleaf_no].u.d.nextnode = slot_base + h->wire_offset;
            gpu_set_soa_nextnode(local_topleaf_no, slot_base + h->wire_offset);
        }

        Numforeignnodes += rcount;
        if((long long) Numforeignnodes > Numforeignnodes_highwater) {Numforeignnodes_highwater = Numforeignnodes;}
        hdr_off += hcount;
    }
    return LET_OK;
}

/* ----------------------------------------------------------------------
 * Top-level orchestrator
 * ---------------------------------------------------------------------- */
extern "C" let_exchange_status_t let_run_exchange(long long *foreign_needed_out)
{
    if(foreign_needed_out) *foreign_needed_out = 0;
    /* Defensive no-op if no foreign-node index range has been established yet -- before the
     * first tree allocation, or from a restart file that carries none. */
    if(MaxForeignNodes <= 0) return LET_OK;

    g_let_pack_oom = 0;   /* fresh status for this exchange */

    /* let_synthesize_particle_leaf and let_compute_local_payload read
     * P/CellP and may transitively invoke RT/sink/CR helpers that mutate
     * cached fields in CellP.  Invalidate the GPU particles arena up front
     * so the next gpu_particles_arena_acquire re-seeds from host. */
    gpu_particles_arena_invalidate();

    /* Reset foreign count -- fresh LET each tree-build cycle */
    Numforeignnodes = 0;
    g_let_malformed_singleton = 0; g_let_malformed_singleton_first = -1;
    g_let_kicked_records = 0;      g_let_kicked_records_first = -1;
    g_let_leaves_plain = 0; g_let_leaves_rt = 0; g_let_leaves_compact = 0; g_let_leaves_full = 0;

    /* The horizon the import is pruned against: tree_lifetime_compute, once per build in force_treebuild. */

    /* The foreign-leaf identity sidecar needs no reset here: it is zeroed when it is allocated
     * (with the tree, or by force_tree_grow_foreign_storage below for a larger import), the install
     * writes every slot of this exchange's import, and a slot past the import is reachable from
     * no node. */

    /* All-local receiver cover (WHICH particles): the payload worst-case scalars
     * (min_OldAcc/soft/sink) still cover ALL of R's particles, not just active ones,
     * so inactive / TREECOL / RT consumers stay complete (an active-only cover would
     * silently drop them).
     * Note this is ORTHOGONAL to the per-topleaf cover GEOMETRY (how the boxes are
     * grouped) that the pack now uses: per-topleaf refines min_dist selectivity while
     * this all-local scalar cover keeps completeness. The shared cell predicate
     * (conservative + walk-consistent) + the self-sizing foreign arena keep it safe. */
    /* Stage local tree slices into host DRAM once via bulk DMA when either
     * device-preferred tree placement group is active, so payload + multi-destination
     * pack walks read local DRAM. */
    let_local_tree_stage_begin();

    struct LETPerRankPayload my_payload;
    let_compute_local_payload(&my_payload);

    struct LETPerRankPayload *all_payloads =
        (struct LETPerRankPayload *) mymalloc("LET_payloads", NTask * sizeof(struct LETPerRankPayload));
    let_exchange_payloads(&my_payload, all_payloads);

    /* Exchange the per-rank CLUSTER cover leaves (bbox + scalars). Counts rode the payload Allgather
     * (all_payloads[r].n_clusters), so every rank agrees on the global total and enters/skips the cluster
     * Allgatherv COLLECTIVELY. g_cluster_off[R..R+1) then selects R's clusters when building R's cover.
     * Mirrors the drift-orphan exchange (variable count per rank). */
    {
        if(g_cluster_off_cap < NTask + 1) {
            int *nof = (int *) realloc(g_cluster_off, (size_t)(NTask + 1) * sizeof(int));
            if(!nof) { printf("let cluster exchange: g_cluster_off realloc failed (NTask=%d, rank=%d). Stopping.\n",
                             NTask, ThisTask); fflush(stdout); endrun(90000098); }
            g_cluster_off = nof; g_cluster_off_cap = NTask + 1;
        }
        g_cluster_off[0] = 0;
        for(int r = 0; r < NTask; r++) {
            int c = all_payloads[r].n_clusters; if(c < 0) c = 0;
            g_cluster_off[r + 1] = g_cluster_off[r] + c;
        }
        int total_clusters = g_cluster_off[NTask];
        if(total_clusters > 0) {
            if(g_cluster_all_cap < total_clusters) {
                struct LETCoverLeaf *na = (struct LETCoverLeaf *) realloc(g_cluster_all,
                    (size_t) total_clusters * sizeof(struct LETCoverLeaf));
                if(!na) { printf("let cluster exchange: g_cluster_all realloc failed (total=%d, rank=%d). Stopping.\n",
                                 total_clusters, ThisTask); fflush(stdout); endrun(90000099); }
                g_cluster_all = na; g_cluster_all_cap = total_clusters;
            }
            int *rc = (int *) mymalloc("LET_clus_rc", NTask * sizeof(int));
            int *ro = (int *) mymalloc("LET_clus_ro", NTask * sizeof(int));
            for(int r = 0; r < NTask; r++) {
                rc[r] = (g_cluster_off[r + 1] - g_cluster_off[r]) * (int) sizeof(struct LETCoverLeaf);
                ro[r] =  g_cluster_off[r]                         * (int) sizeof(struct LETCoverLeaf);
            }
            /* Seed MY slice, then in-place Allgatherv (mirrors the orphan-record exchange). */
            if(g_my_clusters_n > 0)
                memcpy((char *) g_cluster_all + ro[ThisTask], g_my_clusters,
                       (size_t) g_my_clusters_n * sizeof(struct LETCoverLeaf));
            MPI_Allgatherv(MPI_IN_PLACE, rc[ThisTask], MPI_BYTE,
                           g_cluster_all, rc, ro, MPI_BYTE, MPI_COMM_WORLD);
            myfree(ro); myfree(rc);
        }
    }

    /* Exchange drift-orphan receiver-cover records. The counts already rode the payload Allgather
     * (all_payloads[r].n_orphans), so every rank agrees on the global total and enters/skips the
     * orphan Allgatherv COLLECTIVELY (no rank-local branch around a collective). g_orphan_off[R..R+1)
     * then selects R's records when building R's cover. */
    {
        if(g_orphan_off_cap < NTask + 1) {
            int *nof = (int *) realloc(g_orphan_off, (size_t)(NTask + 1) * sizeof(int));
            if(!nof) { printf("let orphan exchange: g_orphan_off realloc failed (NTask=%d, rank=%d). Stopping.\n",
                             NTask, ThisTask); fflush(stdout); endrun(90000096); }
            g_orphan_off = nof; g_orphan_off_cap = NTask + 1;
        }
        g_orphan_off[0] = 0;
        for(int r = 0; r < NTask; r++) {
            int c = all_payloads[r].n_orphans; if(c < 0) c = 0;
            g_orphan_off[r + 1] = g_orphan_off[r] + c;
        }
        int total_orphans = g_orphan_off[NTask];
        if(total_orphans > 0) {
            if(g_orphan_all_cap < total_orphans) {
                struct LETOrphanRecord *na = (struct LETOrphanRecord *) realloc(g_orphan_all,
                    (size_t) total_orphans * sizeof(struct LETOrphanRecord));
                if(!na) { printf("let orphan exchange: g_orphan_all realloc failed (total=%d, rank=%d). Stopping.\n",
                                 total_orphans, ThisTask); fflush(stdout); endrun(90000097); }
                g_orphan_all = na; g_orphan_all_cap = total_orphans;
            }
            int *rc = (int *) mymalloc("LET_orph_rc", NTask * sizeof(int));
            int *ro = (int *) mymalloc("LET_orph_ro", NTask * sizeof(int));
            for(int r = 0; r < NTask; r++) {
                rc[r] = (g_orphan_off[r + 1] - g_orphan_off[r]) * (int) sizeof(struct LETOrphanRecord);
                ro[r] =  g_orphan_off[r]                        * (int) sizeof(struct LETOrphanRecord);
            }
            /* Seed MY slice, then in-place Allgatherv (mirrors the per-topleaf scalar table exchange). */
            if(g_my_orphans_n > 0)
                memcpy((char *) g_orphan_all + ro[ThisTask], g_my_orphans,
                       (size_t) g_my_orphans_n * sizeof(struct LETOrphanRecord));
            MPI_Allgatherv(MPI_IN_PLACE, rc[ThisTask], MPI_BYTE,
                           g_orphan_all, rc, ro, MPI_BYTE, MPI_COMM_WORLD);
            myfree(ro); myfree(rc);
        }
    }

    /* Collective controlled stop if ANY rank saw a local particle whose Father chain reaches NO topleaf
     * at all -> genuine tree-topology corruption (its target has geometry in no cover). A particle that
     * merely drifted under a FOREIGN topleaf is NOT unbucketable -- it is handled above as a drift-orphan
     * cover extension. This guard is the real-corruption backstop, NOT a fold-into-every-leaf downgrade. */
    {
        long long unbuck_max = 0;
        MPI_Allreduce(&g_let_unbucketable, &unbuck_max, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        if(unbuck_max > 0)
        {
            if(g_let_unbucketable > 0)
                printf("LET cover: rank=%d had %lld local particle(s) (first ID=%lld) whose Father chain "
                       "reached NO topleaf -- tree-topology corruption. Stopping.\n",
                       ThisTask, g_let_unbucketable, g_let_unbucketable_first_id);
            fflush(stdout);
            endrun(90000094);
        }
    }

    /* Pack per remote rank: each destination's encoded stream (record count, and size in stream units)
     * and its subtree headers. */
    unsigned char **send_per_rank = (unsigned char **) mymalloc("LET_send_perrank", NTask * sizeof(unsigned char *));
    struct LETSubtreeHeader **send_hdr_per_rank = (struct LETSubtreeHeader **) mymalloc("LET_send_hdr_perrank",
        NTask * sizeof(struct LETSubtreeHeader *));
    int *send_count     = (int *) mymalloc("LET_send_count",     NTask * sizeof(int));
    int *send_units     = (int *) mymalloc("LET_send_units",     NTask * sizeof(int));
    int *send_hdr_count = (int *) mymalloc("LET_send_hdr_count", NTask * sizeof(int));
    for(int r = 0; r < NTask; r++) {
        send_per_rank[r] = NULL; send_count[r] = 0; send_units[r] = 0;
        send_hdr_per_rank[r] = NULL; send_hdr_count[r] = 0;
    }

    let_refresh_open_constants();
    /* This rank's top leaves with a subtree to pack, in ascending order.  Which ones qualify does not
     * depend on the destination, so they are found once here rather than by every destination's pack. */
    std::vector<int> own_topleaves;
    for(int i = 0; i < NTopleaves; i++)
    {
        if(DomainTask[i] != ThisTask) continue;
        const int topleaf_no = DomainNodeIndex[i];
        if(topleaf_no < All.TreeNodeIndexBase || topleaf_no >= All.TreeNodeIndexBase + MaxNodes) continue;
        const struct NODE &nd_tl = let_ro_node(topleaf_no);
        const int subtree_root = nd_tl.u.d.nextnode;
        if(subtree_root < 0) continue;                                   /* empty topleaf */
        if(subtree_root == nd_tl.u.d.sibling) continue;                  /* topleaf has no descendants */
        own_topleaves.push_back(i);
    }
    /* Workers for the pack: one destination per worker, or with fewer destinations than workers (two ranks included) each
     * destination split into runs over all of them. */
    const int n_workers = let_pack_contexts_prepare(let_pack_workers());
    if(n_workers <= 0)
    {
        g_let_pack_oom = 1;
    }
    else
    {
    /* Account any worker compact buffers retained from the previous build in this exchange's peak. */
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        g_pack_ctx[t].wire_grow_bytes += let_compact_buf_bytes(&g_pack_ctx[t].cb);
    }
    if(NTask > 1 && !own_topleaves.empty())
    {
        let_local_tree_stage_leaf_meta_begin(n_workers);
    }
    /* Split destinations into work-weighted runs across all workers when there are fewer
     * destinations than workers (fat ranks, e.g. 4 ranks x 36 threads).  When NTask > n_workers,
     * pack destinations directly into pk->scratch in LPT order (avoiding per-run malloc/copy
     * overhead, which was measured to lose on 32-rank zooms).  Both paths emit bitwise-identical
     * wire streams, links, and headers. */
    static std::vector<int> g_last_send_count;
    const int n_dest = NTask - 1, n_own = (int) own_topleaves.size();
    struct HeavyDestSpec { int r; int runs; long long last; };
    std::vector<struct HeavyDestSpec> heavy_specs;
    std::vector<int> heavy_dests, heavy_runs, light_dests;
    int sched_ok = 1;
    try
    {
        if((int) g_last_send_count.size() != NTask) {g_last_send_count.assign((size_t) NTask, 0);}
        long long tot_last = 0;
        for(int r = 0; r < NTask; r++)
        {
            if(r != ThisTask && all_payloads[r].has_cover && g_last_send_count[(size_t) r] > 0)
                {tot_last += (long long) g_last_send_count[(size_t) r];}
        }

        const bool can_split = (n_workers > 1 && n_dest >= 1 && n_own >= 2);
        const long long avg_worker = (tot_last > 0 && n_workers > 0)
                                         ? ((tot_last + (long long) n_workers - 1) / (long long) n_workers) : 0LL;
        constexpr long long HEAVY_STRAGGLER_MIN_RECORDS = 8192;
        for(int r = 0; r < NTask; r++)
        {
            if(r == ThisTask || !all_payloads[r].has_cover) {continue;}
            const long long last_r = (g_last_send_count[(size_t) r] > 0) ? (long long) g_last_send_count[(size_t) r] : 0LL;
            if(can_split && n_dest < n_workers)
            {
                long long r_cnt;
                if(tot_last > 0)
                    {r_cnt = (4LL * (long long) n_workers * last_r + tot_last - 1) / tot_last;}
                else
                    {r_cnt = (4LL * (long long) n_workers + (long long) n_dest - 1) / (long long) n_dest;}
                if(r_cnt < 1) {r_cnt = 1;}
                if(r_cnt > (long long) n_own) {r_cnt = (long long) n_own;}
                heavy_specs.push_back({r, (int) r_cnt, last_r});
            }
            else if(can_split && tot_last > 0 && last_r > avg_worker && last_r >= HEAVY_STRAGGLER_MIN_RECORDS)
            {
                /* Even when n_dest >= n_workers (e.g. 32 ranks x 18 threads on clustered zooms),
                 * a single neighbor can receive 5-10x the per-worker average and stall every other
                 * core and rank at MPI_Alltoall.  Split ONLY those heavy stragglers into runs while
                 * keeping the light destinations on the zero-copy pk->scratch LPT path. */
                long long r_cnt = (2LL * last_r + avg_worker - 1) / avg_worker;
                if(r_cnt < 2) {r_cnt = 2;}
                const long long max_runs = (2LL * (long long) n_workers < (long long) n_own)
                                               ? (2LL * (long long) n_workers) : (long long) n_own;
                if(r_cnt > max_runs) {r_cnt = max_runs;}
                heavy_specs.push_back({r, (int) r_cnt, last_r});
            }
            else
            {
                light_dests.push_back(r);
            }
        }
        if(!heavy_specs.empty())
        {
            std::stable_sort(heavy_specs.begin(), heavy_specs.end(), [](const struct HeavyDestSpec &a, const struct HeavyDestSpec &b) {
                if(a.runs != b.runs) return a.runs > b.runs;
                if(a.last != b.last) return a.last > b.last;
                return a.r < b.r;
            });
            heavy_dests.resize(heavy_specs.size());
            heavy_runs.resize(heavy_specs.size());
            for(size_t d = 0; d < heavy_specs.size(); d++)
            {
                heavy_dests[d] = heavy_specs[d].r;
                heavy_runs[d]  = heavy_specs[d].runs;
            }
        }
        if(!light_dests.empty())
        {
            std::stable_sort(light_dests.begin(), light_dests.end(), [&](int a, int b) {
                return g_last_send_count[(size_t) a] > g_last_send_count[(size_t) b];
            });
        }
    }
    catch(const std::bad_alloc &)
    {
        printf("LET pack: destination schedule allocation failed (NTask=%d, rank=%d).\n", NTask, ThisTask);
        fflush(stdout);
        g_let_pack_oom = 1;
        endrun(90000095);
        sched_ok = 0;
    }

    if(sched_ok && !heavy_dests.empty())
    {
        let_pack_subset_in_runs(n_workers, own_topleaves.data(), n_own, heavy_dests, heavy_runs,
                                send_per_rank, send_count, send_units, send_hdr_per_rank, send_hdr_count);
    }

    constexpr size_t LET_PACK_PRE_RESERVE_BUDGET_BYTES = (size_t) 128u * 1024u * 1024u;
    if(sched_ok && !light_dests.empty())
    {
        /* Dispatch remaining destinations in descending order of previous-build shipped node count
         * (LPT scheduling) so the heaviest remaining neighbor ranks start first under schedule(dynamic).
         * Pre-reserve per-worker compact buffer to exact previous count (+12.5% headroom), capped by
         * the aggregate 128 MiB budget across all workers. */
        const int n_light = (int) light_dests.size();
        const size_t est_rec_bytes = (size_t) g_let_wire_off.record_bytes[LET_WIRE_KIND_LEAF_RT]
                                   + sizeof(unsigned char) + sizeof(int);
        const size_t per_worker_max_recs = (n_workers > 0 && est_rec_bytes > 0)
            ? (LET_PACK_PRE_RESERVE_BUDGET_BYTES / ((size_t) n_workers * est_rec_bytes))
            : 0u;
        const int per_worker_cap_limit = (per_worker_max_recs > (size_t) LET_WIRE_MAX_CAP)
            ? LET_WIRE_MAX_CAP : (int) per_worker_max_recs;
        const size_t per_worker_pay_limit = (n_workers > 0)
            ? (LET_PACK_PRE_RESERVE_BUDGET_BYTES / (size_t) n_workers)
            : 0u;
#ifdef _OPENMP
    /* Exactly as many workers as there are contexts, so a worker's number indexes its own compact
     * buffer and no two can land on the same one. */
#pragma omp parallel for schedule(dynamic) num_threads(n_workers) if(n_workers > 1 && n_light > 1)
#endif
        for(int idx = 0; idx < n_light; idx++)
        {
            const int r = light_dests[(size_t) idx];
            int hcap = 0, hcnt = 0, n = 0;
#ifdef _OPENMP
            struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
            struct LETPackContext *pk = &g_pack_ctx[0];
#endif
            const int prev_oom = pk->pack_oom;
            pk->pack_oom = 0;
            const int last_n = g_last_send_count[(size_t) r];
            if(last_n > 0 && per_worker_cap_limit > 0)
            {
                long long want = (long long) last_n + (long long) (last_n / 8) + 64LL;
                if(want > (long long) per_worker_cap_limit) {want = (long long) per_worker_cap_limit;}
                size_t want_pay = (size_t) want * (size_t) g_let_wire_off.record_bytes[LET_WIRE_KIND_LEAF_RT];
                if(want_pay > per_worker_pay_limit) {want_pay = per_worker_pay_limit;}
                pre_reserve_compact_buf(pk, &pk->cb, (int) want, want_pay);
            }
            n = let_pack_for_rank(pk, r, all_payloads, own_topleaves.data(), n_own,
                                  &pk->cb, &send_hdr_per_rank[r], &hcap, &hcnt);
            /* Finalize this destination's compact stream; on any failure it ships nothing. */
            const long long units = pk->pack_oom ? -1 : let_wire_finalize_compact_destination(pk, &pk->cb, &send_per_rank[r]);
            int dst_oom = pk->pack_oom ? 1 : 0;
            if(units < 0)
            {
                if(send_per_rank[r]) {free(send_per_rank[r]); send_per_rank[r] = NULL;}
                n = 0; hcnt = 0; dst_oom = 1;
            }
            pk->pack_oom = prev_oom | dst_oom;
            send_count[r] = n;
            send_units[r] = (units > 0) ? (int) units : 0;
            send_hdr_count[r] = hcnt;
        }
    }
    if(sched_ok && (int) g_last_send_count.size() == NTask)
    {
        for(int r = 0; r < NTask; r++) {g_last_send_count[(size_t) r] = send_count[r];}
    }
    }
    /* Retain per-worker compact buffers up to the aggregate budget to avoid repeated mmap/page-fault
     * churn across builds; release any oversized worker buffer immediately.  Retained bytes are
     * tracked in let_local_tree_stage_bytes() and reclaimed by let_local_tree_stage_release(). */
    {
        constexpr size_t LET_PACK_RETAIN_BUDGET_BYTES = (size_t) 128u * 1024u * 1024u;
        const long long per_worker_retain_limit = (g_pack_ctx_n > 0)
            ? (long long)(LET_PACK_RETAIN_BUDGET_BYTES / (size_t) g_pack_ctx_n)
            : 0LL;
        for(int t = 0; t < g_pack_ctx_n; t++)
        {
            struct LETPackContext *pk = &g_pack_ctx[t];
            if(let_compact_buf_bytes(&pk->cb) > per_worker_retain_limit)
            {
                let_compact_buf_free(&pk->cb, pk);
            }
        }
    }

    /* Combine what the packs reported.  The count is a total; the reported malformed node is the
     * LOWEST INDEX any pack saw rather than the first one reached, so the message does not depend
     * on which worker took which destination; the failure flag is a disjunction; the wire growth
     * goes to the ledger once, now that no pack is running. */
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        g_let_malformed_singleton += g_pack_ctx[t].malformed_singleton;
        if(g_pack_ctx[t].malformed_singleton_first >= 0 &&
           (g_let_malformed_singleton_first < 0 ||
            g_pack_ctx[t].malformed_singleton_first < g_let_malformed_singleton_first))
            {g_let_malformed_singleton_first = g_pack_ctx[t].malformed_singleton_first;}
        if(g_pack_ctx[t].pack_oom) {g_let_pack_oom = 1;}
        g_let_kicked_records += g_pack_ctx[t].kicked_records;
        if(g_pack_ctx[t].kicked_records_first >= 0 &&
           (g_let_kicked_records_first < 0 || g_pack_ctx[t].kicked_records_first < g_let_kicked_records_first))
            {g_let_kicked_records_first = g_pack_ctx[t].kicked_records_first;}
        if(g_pack_ctx[t].wire_grow_bytes   > 0) {gizmo_let_wire_grow(g_pack_ctx[t].wire_grow_bytes);}
        g_let_leaves_plain   += g_pack_ctx[t].leaves_plain;
        g_let_leaves_rt      += g_pack_ctx[t].leaves_rt;
        g_let_leaves_compact += g_pack_ctx[t].leaves_compact;
        g_let_leaves_full    += g_pack_ctx[t].leaves_full;
        if(g_pack_ctx[t].wire_failed_bytes > 0) {gizmo_let_wire_note_failed(g_pack_ctx[t].wire_failed_bytes);}
    }
    /* Released only after every pack's growth is in, so the peak the ledger keeps includes the scratch. */
    for(int t = 0; t < g_pack_ctx_n; t++) {if(g_pack_ctx[t].wire_released_bytes > 0) {gizmo_let_wire_grow(-g_pack_ctx[t].wire_released_bytes);}}

    /* Exchange + install (let_exchange_nodes inlines per-sender planning and
     * batched install to keep mymalloc LIFO discipline correct). Runs on ALL ranks
     * even after a local pack OOM (failed ranks carry zero send counts) so the
     * exchange stays matched; the nonzero status drains via the caller after return. */
    /* Every rank has now packed, so the malformed-singleton counts are final.  Reduced here rather
     * than earlier: the only writer is pack_recurse, which runs in the loop above, and a check that
     * precedes its writer reads zero forever. */
    {
        long long local[2] = {g_let_malformed_singleton, g_let_kicked_records}, any[2] = {0, 0};
        MPI_Allreduce(local, any, 2, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        if(any[0] > 0 || any[1] > 0)
        {
            if(g_let_malformed_singleton > 0)
                printf("LET pack: rank=%d found %lld single-particle node(s) (lowest node index %d) whose "
                       "child is not a particle -- the local tree is malformed. Stopping.\n",
                       ThisTask, g_let_malformed_singleton, g_let_malformed_singleton_first);
            /* The wire leaves out the momentum a node gathers between kicks, because no node is
               exported while it carries one; finding one means that assumption no longer holds. */
            if(g_let_kicked_records > 0)
                printf("LET pack: rank=%d was about to export %lld node(s) (lowest index %d) still marked as kicked "
                       "since the tree was built; the wire does not carry what such a node needs. Stopping.\n",
                       ThisTask, g_let_kicked_records, g_let_kicked_records_first);
            fflush(stdout);
            endrun(any[1] > 0 ? 90001028 : 90000093);
        }
    }

    /* Deactivate local-tree host staging before let_exchange_nodes() may grow or
     * mutate foreign storage in Nodes_base / Extnodes_base. */
    let_local_tree_stage_end();

    let_exchange_status_t exch_status = let_exchange_nodes(send_per_rank, send_count, send_units,
                       send_hdr_per_rank, send_hdr_count, foreign_needed_out);

    /* Free per-rank send buffers (allocated via realloc, not mymalloc) */
    for(int r = 0; r < NTask; r++) {
        if(send_per_rank[r]) free(send_per_rank[r]);
        if(send_hdr_per_rank[r]) free(send_hdr_per_rank[r]);
    }
    gizmo_let_wire_reset();   /* all wire+hdr buffers for this exchange are freed; zero the running total (high-water kept) */

    /* Cleanup */
    myfree(send_hdr_count);
    myfree(send_units);
    myfree(send_count);
    myfree(send_hdr_per_rank);
    myfree(send_per_rank);
    myfree(all_payloads);
    /* Worst-status wins: a send-buffer malloc failure (g_let_pack_oom) is not
     * fixable by a larger foreign arena, so it outranks a retryable overflow. */
    if(g_let_pack_oom) return LET_PACK_OOM;
    return exch_status;
}

/* ----------------------------------------------------------------------
 * let_finalize_unredirected_foreign_topleaves
 *
 * LET completeness invariant. After let_run_exchange() (foreign subtrees
 * installed + topleaf redirects done) AND force_exchange_pseudodata_complete()
 * (foreign topleaf moments + N_part populated in the AoS NODE), every foreign
 * topleaf reachable by the GPU gravity walk must be in exactly one of:
 *
 *   (1) redirected -- Nodes[DomainNodeIndex[t]].u.d.nextnode points into the
 *       foreign-node range: an installed LET subtree.  Left untouched.
 *   (2) provably empty -- still pointing into the pseudo range, AND the
 *       foreign topleaf has BOTH zero mass moment AND zero N_part.  Such a
 *       topleaf carries no gravitational moment and no structural payload
 *       (RT/CR/sink/etc. ride on real particles, of which there are none),
 *       so opening it contributes exactly nothing: rewrite nextnode := sibling
 *       (AoS + SoA) so the walk skips it instead of hitting the pseudo.
 *   (3) not shipped because no target here would open it (not in SUBFIND
 *       builds) -- still pointing into the pseudo range, a multi-particle
 *       topleaf with consistent moments (mass > 0 AND N_part > 0).  Left on the
 *       pseudo and marked BITFLAG_SUBTREE_NOT_IMPORTED: the gravity walks read
 *       it as a truncated aggregate (grav_classify_node), and one that opens it records a repairable
 *       import shortfall.  A subtree the walk needed and the owner failed to
 *       ship is therefore caught there, by the repair and, if it persists,
 *       the "still needed after the rebuild" stop.
 *
 * Anything else -- a topleaf still pointing into the pseudo range that fits
 * none of these (a single-particle topleaf, inconsistent moments, or any
 * non-empty one in a SUBFIND build) -- is a LET correctness failure: the CPU
 * gravity export path has been retired.  Abort loudly with full context.
 *
 * mass is the physics criterion; N_part is the structural-invariant guard --
 * a topleaf with N_part>0 must never be silently skipped even if its gravity
 * mass moment is zero, and mass>0 with N_part==0 is an inconsistent moment.
 * Both are transmitted to foreign nodes by force_exchange_pseudodata
 * (forcetree.cc: pack line ~1071, unpack line ~1185).
 *
 * Must be called from force_treebuild() AFTER gpu_scatter_pseudo_to_soa(),
 * before any GPU gravity walk reads the SoA.
 * ---------------------------------------------------------------------- */
extern "C" void let_finalize_unredirected_foreign_topleaves(void)
{
    if(MaxForeignNodes <= 0) return;   /* no foreign-node index range: nothing was imported */

    const long long pseudo_lo = (long long)All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes;
    const long long pseudo_hi = pseudo_lo + NTopleaves;
    int n_patched = 0;

    for(int t = 0; t < NTopleaves; t++)
    {
        if(DomainTask[t] == ThisTask) continue;          /* local topleaf */
        int no = DomainNodeIndex[t];
        if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes)
        {
            printf("LET finalize FATAL: foreign topleaf t=%d owner=%d has out-of-range "
                   "DomainNodeIndex=%d (local node range [%d,%d)).\n",
                   t, DomainTask[t], no, All.TreeNodeIndexBase, All.TreeNodeIndexBase + MaxNodes);
            fflush(stdout); endrun(90000063); continue; /* soft bad-stop + skip this topleaf before the Nodes[no] deref; drains at gravtree:after_treebuild before the walk */
        }
        /* The not-imported mark is this build's decision alone: cleared here on every foreign top leaf, set below only where
         * the owner deliberately shipped nothing. */
        if(Nodes[no].u.d.bitflags & (1u << BITFLAG_SUBTREE_NOT_IMPORTED))
        {
            Nodes[no].u.d.bitflags &= ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
            gpu_set_soa_bitflags(no, Nodes[no].u.d.bitflags);
        }
        const long long nn = Nodes[no].u.d.nextnode;
        if(nn < pseudo_lo || nn >= pseudo_hi) continue;  /* already redirected */

        /* Still pointing at a pseudo. Skip ONLY if provably empty by BOTH
         * the gravity moment and the structural particle count. */
        const double mass  = (double) Nodes[no].u.d.mass;
        const long   npart = Nodes[no].N_part;
        if(mass <= 0.0 && npart == 0)
        {
            Nodes[no].u.d.nextnode = Nodes[no].u.d.sibling;
            gpu_set_soa_nextnode(no, Nodes[no].u.d.sibling);
            n_patched++;
        }
#ifndef SUBFIND
        else if(mass > 0.0 && npart > 0 && (Nodes[no].u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)))   /* case (3) */
        {
            Nodes[no].u.d.bitflags |= (1u << BITFLAG_SUBTREE_NOT_IMPORTED);
            gpu_set_soa_bitflags(no, Nodes[no].u.d.bitflags);
        }
#endif
        else
        {
            printf("LET finalize FATAL: foreign topleaf t=%d owner_rank=%d node=%d still "
                   "unredirected (nextnode=%d in pseudo range) and NOT provably empty: "
                   "mass=%g N_part=%ld len=%g sibling=%d. The Locally Essential Tree failed "
                   "to ship this subtree (rank=%d)\n",
                   t, DomainTask[t], no, (int)nn, mass, npart, (double)Nodes[no].len,
                   Nodes[no].u.d.sibling, ThisTask);
            fflush(stdout); endrun(90000064); continue; /* soft bad-stop: incomplete LET state drains at gravtree:after_treebuild before the GPU walk reads it */
        }
    }
}

