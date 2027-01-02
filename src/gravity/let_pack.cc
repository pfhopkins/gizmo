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
 *      4. let_exchange_nodes          -- encode each destination's records compactly (the wire codec);
 *                                        MPI_Alltoall counts + MPI_Alltoallv encoded streams
 *      5. let_unpack_and_install      -- decode each record into its NODE+extNODE foreign slot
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
#if defined(__linux__)
#include <sys/statvfs.h>
#endif
#include <new>
#include <numeric>
#include <atomic>
#include <vector>
#include "../system/mpi_allgatherv_chunked.h"
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_rng.h"
#include "../system/gpu_particles_arena.h"  /* gpu_particles_arena_invalidate */
#include "../system/mpi_alltoallv_typed.h"   /* int-overflow-safe MPI_Alltoallv wrapper */
#include "let_data.h"
#include "let_wire_codec.h"   /* the record encoding, shared with the device install */
#include "../domain/oth_b0_census.h"
#include "../core/timestep_functions.h"   /* dilation, for the motion bound */

#include "gravtree_opening.h"   /* shared opening predicate (cell/AABB variant) */
#include "gravtree_moment_kernel.h"  /* shared node-moment CONSTRUCTION SSOT (add_particle/finalize) */
#include "let_wire_source.h"    /* shared leaf moment and source helpers */
#include "gravtree_treecol_pixels.h"

#include "gpu_pseudo_update.h"  /* gpu_mirror_publish_imported_batch, gpu_set_soa_nextnode */
#include "forcetree.h"          /* force_tree_grow_foreign_storage */

#include "gpu_topology_finalize.h"       /* gpu_tree_alloc_bytes / gpu_tree_free_bytes */
#include "gpu_gravity_tree.h"            /* suns_backup: the tree's own direct-child slots; the node mirror's foreign capacity */
#include "gpu_topology_build.h"          /* gpu_topology_build_particle_topleaf_host_ptr, gpu_topology_build_release_leaf_chain */
#include "gpu_let_pack.h"                /* let_octave_ieee754, gpu_let_compute_local_payload */

extern void force_tree_set_sync_grow_hint(long long global_max_foreign);

extern "C" void gpu_let_install_soa_async_diag(long long *declines, long long *dev_allocs,
                                                long long *slot_waits);

static void let_collect_owned_topleaves(std::vector<int> &out)
{
    const int n_own = domain_collect_owned_topleaves(NULL, 0);
    out.resize((size_t) n_own);
    if(n_own > 0) {
        const int wrote = domain_collect_owned_topleaves(out.data(), n_own);
        out.resize((size_t) wrote);
    }
}



/* The node size the walk may reach before this tree is rebuilt.  The growth rule is the walk's own
 * (TREE_NODE_WIDENING_DELTA over the undilated drift factor), evaluated over the tree's expected
 * lifetime; vmax already carries each member's own dilation.  Used ONLY to decide essentiality: the
 * node itself ships at its true build-time size, and the receiver widens it the ordinary way. */
static double let_node_len_over_tree_lifetime(const extNODE &extnode, double len)
{
    if(tree_lifetime_dti() <= 0) {return len;}
    return len + TREE_NODE_WIDENING_DELTA((double) extnode.vmax, tree_lifetime_drift());
}


/* Temporary EMIT-time encoding for a "last child of a level" sibling whose continuation index
 * is not yet known (it ships later in walk order).  The last child stores
 * LET_EDGE_SENTINEL_ENCODE(sender_continuation); once the topleaf subtree is fully emitted,
 * let_relabel_subtree() resolves every encoded value to a WIRE index (via the per-subtree
 * sender->wire map, which includes synthesized particle leaves) or LET_WIRE_EXIT.  These encoded
 * values never reach the receiver -- the installed wire graph carries only wire indices and
 * LET_WIRE_EXIT.  Encoding is valid for non-negative sender indices only (negative GADGET
 * terminators map straight to LET_WIRE_EXIT at the encode sites).
 */
#define LET_EDGE_SENTINEL_BASE         (-1000000)
#define LET_EDGE_SENTINEL_ENCODE(orig) (LET_EDGE_SENTINEL_BASE - (orig))
/* `<=` (not `<`): ENCODE(0) == BASE must be detected as encoded.  The encode sites only ever
 * pass a NON-NEGATIVE orig (negative GADGET terminators are mapped straight to LET_WIRE_EXIT),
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
 * Exchanged with senders that need their detail for the cover-tree essentiality test.
 *   g_my_clusters   -- THIS rank's cluster leaves for the current build (producer side).
 *   g_cluster_all   -- received cluster leaves, concatenated by rank.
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

static struct LETClusterWire *g_my_clusters = NULL;
static int g_my_clusters_n = 0, g_my_clusters_cap = 0;
static struct LETClusterWire *g_cluster_all = NULL;
static int g_cluster_all_cap = 0;
static int *g_cluster_off = NULL;
static int g_cluster_off_cap = 0;
static int *g_cluster_rc = NULL;
static int g_cluster_rc_cap = 0;
static long long g_let_unbucketable = 0;          /* local count this build */
static long long g_let_unbucketable_first_id = -1;/* first offending P[i].ID (diagnostic) */

/* The octave a softening or a displacement falls in: IEEE-754 exponent extraction (shared
 * bit-identically with gpu_let_pack.cc; zero transcendentals / libm log2 ULP drift). */
static inline int let_octave(double x) {return let_octave_ieee754(x);}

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
static int *g_orphan_rc = NULL;
static int g_orphan_rc_cap = 0;

/* Published only while the current exchange owns its arena slot. The sparse
 * mask remains rank-local even when another rank requested the same owner. */
static const LETClusterWire *g_node_clusters = nullptr;
static const LETOrphanRecord *g_node_orphans = nullptr;

static int let_cluster_count(int owner)
{
    return g_cluster_off ? g_cluster_rc[owner] : 0;
}

static const LETClusterWire *let_clusters(int owner)
{
    return (g_node_clusters ? g_node_clusters : g_cluster_all) + g_cluster_off[owner];
}

static const LETOrphanRecord &let_orphan(int index)
{
    return (g_node_orphans ? g_node_orphans : g_orphan_all)[index];
}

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
        if(!nb) {
            printf("let_my_orphan_for_topleaf: realloc failed (nc=%d, rank=%d). Failing LET pack collectively.\n",
                   nc, ThisTask);
            fflush(stdout);
            return NULL;
        }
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
static inline int let_target_classify(int i, const int *tl_lookup, int pre_tl, uint64_t horizon_mask,
                                      double *oa, double *soft, double *disp)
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
    if(Father[i] < 0) {return LET_TARGET_NONE;}

    /* Map particle -> the topleaf whose box contains it. When a full-tree GPU build populated
     * particle_topleaf directly, verify that the finalized Father[] chain reaches
     * DomainNodeIndex[pre_tl] so LET_TARGET_UNBUCKETABLE detection stays exact. */
    int tl = -1;
    if(tl_lookup)
    {
        int no = Father[i], guard = 0;
        while(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes && guard++ < 1024)
        {
            int cand = tl_lookup[no - All.TreeNodeIndexBase];
            if(cand >= 0) { tl = cand; break; }
            no = Nodes[no].u.d.father;
        }
    }
    else if(pre_tl >= 0 && pre_tl < NTopleaves)
    {
        const int target_node = DomainNodeIndex[pre_tl];
        if(target_node >= All.TreeNodeIndexBase && target_node < All.TreeNodeIndexBase + MaxNodes)
        {
            int no = Father[i], guard = 0;
            while(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes && guard++ < 1024)
            {
                if(no == target_node) { tl = pre_tl; break; }
                no = Nodes[no].u.d.father;
            }
        }
    }
    /* No topleaf on the Father chain at all -> genuine tree-topology corruption (NOT mere drift): the target has no
     * geometry in ANY cover; the caller counts it for the collective controlled stop in let_run_exchange. */
    if(tl < 0) {return LET_TARGET_UNBUCKETABLE;}

    /* Exclude coarse-bin particles that are inactive through this tree's predicted rebuild horizon
     * (after verifying Father[] -> top-leaf integrity above). Sinks (Type == 5) and out-of-range
     * bin indices are always retained; rare woken particles are patched by let_patch_shortfalls(). */
    if(horizon_mask != ~0ULL && t != 5)
    {
        const int tb = (int) P[i].TimeBin;
        if(tb >= 0 && tb < 64 && (((horizon_mask >> tb) & 1ULL) == 0ULL)) {return LET_TARGET_NONE;}
    }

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
static inline struct LETClusterWire let_cluster_pack_wire(const struct LETCoverLeaf *c)
{
    struct LETClusterWire w;
    const double d = c->s.max_displacement;
    for(int dim = 0; dim < 3; dim++) {
        w.bmin[dim] = let_canon_zero(c->bmin[dim] - d);
        w.bmax[dim] = let_canon_zero(c->bmax[dim] + d);
    }
    w.min_OldAcc = let_canon_zero(c->s.min_OldAcc);
    w.min_soft   = let_canon_zero(c->s.min_soft);
    double ms = 0.0;
    for(int t = 0; t < 6; t++) {if(c->s.max_soft_by_type[t] > ms) ms = c->s.max_soft_by_type[t];}
    if(!(ms > 0.0)) ms = 0.0;
    uint64_t bits = 0;
    memcpy(&bits, &ms, sizeof(bits));
    bits &= ~(1ULL << 63);
    if(c->s.has_sink) {bits |= (1ULL << 63);}
    w.max_soft_and_sink = bits;
    return w;
}
static inline void let_cluster_unpack_wire(const struct LETClusterWire *w, double *max_soft_out, int *has_sink_out)
{
    uint64_t bits = w->max_soft_and_sink;
    *has_sink_out = (int)((bits >> 63) & 1ULL);
    bits &= ~(1ULL << 63);
    double ms = 0.0;
    memcpy(&ms, &bits, sizeof(ms));
    *max_soft_out = ms;
}

/* The receiver cover of the local targets, built on all host threads: the same clusters, in the same order and
 * with the same values, as collecting every target as a member and sorting the members by (top-leaf, softening
 * octave, displacement octave).  Targets are classified in parallel, bucketed by top-leaf with a counting sort,
 * and each top-leaf's few members are ordered by octave pair on their own; every cluster field is a minimum,
 * maximum or OR, so how members are grouped onto threads changes nothing.  Also forms the whole-rank scalars,
 * the unbucketable count and the drift-orphan records, the latter in particle order as the serial loop makes them.
 * Scratch: 36 bytes and one int per local particle, grow-only and kept for the run, plus per build one int per top-leaf
 * and one per owned top-leaf and thread. */
static int    *g_lp_tl = NULL, *g_lp_oct = NULL, *g_lp_doct = NULL, *g_lp_order = NULL;
static double *g_lp_val = NULL;   /* oa, soft, disp per particle */
static int     g_lp_cap = 0;
static int     g_let_cover_oom = 0;

static void let_payload_targets(struct LETPerRankPayload *out)
{
    g_let_cover_oom = 0;
    const int n = NumPart, ntl = NTopleaves;
    if(n > g_lp_cap || !g_lp_tl)   /* at least one slot, so a rank with no particles still holds valid arrays */
    {
        const size_t cap = (n > 0) ? (size_t) n : 1;
        free(g_lp_tl); free(g_lp_oct); free(g_lp_doct); free(g_lp_order); free(g_lp_val);
        g_lp_tl = (int *) malloc(cap * sizeof(int));  g_lp_oct = (int *) malloc(cap * sizeof(int));
        g_lp_doct = (int *) malloc(cap * sizeof(int)); g_lp_order = (int *) malloc(cap * sizeof(int));
        g_lp_val = (double *) malloc(cap * 3 * sizeof(double));
        if(!g_lp_tl || !g_lp_oct || !g_lp_doct || !g_lp_order || !g_lp_val)
        {
            printf("let_compute_local_payload: no memory for the threaded cover scratch (%d particles, rank=%d). Failing LET pack collectively.\n", n, ThisTask);
            fflush(stdout);
            free(g_lp_tl); free(g_lp_oct); free(g_lp_doct); free(g_lp_order); free(g_lp_val);
            g_lp_tl = g_lp_oct = g_lp_doct = g_lp_order = NULL;
            g_lp_val = NULL;
            g_lp_cap = 0;
            g_my_clusters_n = 0;
            g_my_orphans_n = 0;
            g_let_cover_oom = 1;
            return;
        }
        g_lp_cap = (int) cap;
    }
    const int threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n);
#ifdef _OPENMP
    const int nth = threaded ? omp_get_max_threads() : 1;
#else
    const int nth = 1;
    (void) threaded;
#endif

    /* Fast path: read the topology build's particle->topleaf table directly on CPU Kokkos
     * builds (zero copy); GPU builds use the Father[] -> tl_lookup path directly without a
     * whole-array pageable D2H copy + fence. */
    int *tl_lookup = NULL;
    const int *fast_pt_src = (n > 0) ? gpu_topology_build_particle_topleaf_host_ptr(n) : NULL;
    const int have_fast_pt = (fast_pt_src != NULL) ? 1 : 0;
    if(!have_fast_pt)
    {
        const size_t tl_bytes = gizmo_mymalloc_rounded_size((size_t) MaxNodes * sizeof(int));
        if(!gizmo_alloc_fits_this_rank(tl_bytes, 1))
        {
            printf("let_compute_local_payload: no arena room for tl_lookup (%d nodes, rank=%d). Failing LET pack collectively.\n",
                   MaxNodes, ThisTask);
            fflush(stdout);
            g_my_clusters_n = 0;
            g_my_orphans_n = 0;
            g_let_cover_oom = 2;
            return;
        }
        tl_lookup = (int *) mymalloc("LET_tl_lookup_scalars", (size_t) MaxNodes * sizeof(int));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, MaxNodes))
#endif
        for(int k = 0; k < MaxNodes; k++) {tl_lookup[k] = -1;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
        for(int t = 0; t < NTopleaves; t++)
        {
            int no = DomainNodeIndex[t];
            if(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes) tl_lookup[no - All.TreeNodeIndexBase] = t;
        }
    }

    /* 1. classify every local particle; whole-rank scalars and the unbucketable count by reduction */
    const uint64_t horizon_mask = tree_horizon_bin_mask();
    double min_oa = DBL_MAX, min_soft = DBL_MAX, max_soft_t[6] = {0, 0, 0, 0, 0, 0};
    int has_sink = 0, first_unbucketable = INT_MAX, any_orphan = 0;
    long long n_unbucketable = 0;
#pragma omp parallel for schedule(static) if(threaded) reduction(min: min_oa, min_soft, first_unbucketable) reduction(max: max_soft_t[:6], has_sink, any_orphan) reduction(+: n_unbucketable)
    for(int i = 0; i < n; i++)
    {
        double oa = 0, soft = 0, disp = 0;
        const int pre_tl = have_fast_pt ? fast_pt_src[i] : -1;
        const int tl = let_target_classify(i, tl_lookup, pre_tl, horizon_mask, &oa, &soft, &disp);
        g_lp_tl[i] = tl;
        if(tl == LET_TARGET_UNBUCKETABLE) {n_unbucketable++; if(i < first_unbucketable) first_unbucketable = i; continue;}
        if(tl < 0) continue;
        if(DomainTask[tl] != ThisTask) {any_orphan = 1;}
        double *v = &g_lp_val[3 * (size_t) i]; v[0] = oa; v[1] = soft; v[2] = disp;
        g_lp_oct[i] = let_octave(soft); g_lp_doct[i] = let_octave(disp);
        const int t = P[i].Type;
        if(oa < min_oa) min_oa = oa;
        if(soft > max_soft_t[t]) max_soft_t[t] = soft;
        if(soft < min_soft) min_soft = soft;
        if(t == 5) has_sink = 1;
    }
    if(tl_lookup) {myfree(tl_lookup); tl_lookup = NULL;}
    out->min_OldAcc = min_oa; out->min_soft = min_soft; out->has_sink = has_sink;
    for(int t = 0; t < 6; t++) out->max_soft_by_type[t] = max_soft_t[t];
    g_let_unbucketable = n_unbucketable;
    g_let_unbucketable_first_id = n_unbucketable ? (long long) P[first_unbucketable].ID : -1;

    /* 2. drift-orphans (targets in a top-leaf another rank owns): rare, merged in particle order */
    if(any_orphan)
    {
        for(int i = 0; i < n; i++)
        {
            const int tl = g_lp_tl[i];
            if(tl >= 0 && DomainTask[tl] != ThisTask)
            {
                struct LETOrphanRecord *orp = let_my_orphan_for_topleaf(tl);
                if(!orp) {
                    g_my_clusters_n = 0;
                    g_my_orphans_n = 0;
                    g_let_cover_oom = 1;
                    return;
                }
                const double *v = &g_lp_val[3 * (size_t) i];
                let_orphan_merge(orp, v[0], v[1], v[2], P[i].Type);
            }
        }
    }

    /* 3. owned targets bucketed by owned top-leaf (in ascending top-leaf order, the order the clusters are listed in):
     *    per-thread counts over static slices, then a stable scatter over the same slices (one parallel region, so both
     *    loops see the same team and the same slicing).  Sized by this rank's top-leaves, not every rank's. */
    std::vector<int> own_of_tl, own_tl, own_start, own_ncl, own_count;
    try {
        own_of_tl.assign((size_t) ntl, -1);
        let_collect_owned_topleaves(own_tl);
        for(size_t o = 0; o < own_tl.size(); o++) {own_of_tl[(size_t) own_tl[o]] = (int) o;}
        const size_t nown = own_tl.size();
        own_start.assign(nown + 1, 0); own_ncl.assign(nown + 1, 0); own_count.assign((size_t) nth * (nown + 1), 0);
    } catch(const std::bad_alloc &) {
        printf("let_compute_local_payload: no memory for the cover's top-leaf counts (%d top-leaves, %d threads, rank=%d). Failing LET pack collectively.\n", ntl, nth, ThisTask);
        fflush(stdout);
        g_my_clusters_n = 0;
        g_my_orphans_n = 0;
        g_let_cover_oom = 1;
        return;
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
     *    in ascending (oct, doct) order without sorting the full particle list.  Every cluster field is a min,
     *    max, or OR, so direct accumulation produces bit-identical clusters to sorting all particles first. */
    struct LETOctKey { int oct, doct; };
    std::vector<std::vector<LETOctKey>> per_tl_keys;
    try {
        per_tl_keys.resize((size_t) nown);
    } catch(const std::bad_alloc &) {
        printf("let_payload_targets: no memory for per-topleaf octave key table (%d owned top-leaves, rank=%d). Failing LET pack collectively.\n", nown, ThisTask);
        fflush(stdout); g_my_clusters_n = 0; g_my_orphans_n = 0; g_let_cover_oom = 1;
        return;
    }
    int omp_oom = 0;
#pragma omp parallel for schedule(dynamic, 16) if(threaded)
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
        printf("let_payload_targets: out of memory building per-topleaf octave keys (%d owned top-leaves, rank=%d). Failing LET pack collectively.\n", nown, ThisTask);
        fflush(stdout); g_my_clusters_n = 0; g_my_orphans_n = 0; g_let_cover_oom = 1;
        return;
    }
    long long ncl_total = 0;
    for(int o = 0; o < nown; o++) {const int c = own_ncl[o]; own_ncl[o] = (int) ncl_total; ncl_total += c;}
    if(ncl_total > g_my_clusters_cap)
    {
        struct LETClusterWire *nb = (struct LETClusterWire *) realloc(g_my_clusters, (size_t) ncl_total * sizeof(struct LETClusterWire));
        if(!nb) {
            printf("let_payload_targets: cluster cover realloc failed (n=%lld, rank=%d). Failing LET pack collectively.\n", ncl_total, ThisTask);
            fflush(stdout);
            g_my_clusters_n = 0;
            g_my_orphans_n = 0;
            g_let_cover_oom = 1;
            return;
        }
        g_my_clusters = nb; g_my_clusters_cap = (int) ncl_total;
    }
    int omp_fold_oom = 0;
#pragma omp parallel for schedule(dynamic, 16) if(threaded)
    for(int o = 0; o < nown; o++)
    {
        const int *b = g_lp_order + own_start[o], *e = g_lp_order + own_start[o + 1];
        if(b == e) continue;
        const auto &keys = per_tl_keys[(size_t) o];
        const int nk = (int) keys.size();
        const int base = own_ncl[o];
        struct LETCoverLeaf stack_cl[16];
        std::vector<struct LETCoverLeaf> heap_cl;
        struct LETCoverLeaf *cl = stack_cl;
        if(nk > 16)
        {
            try { heap_cl.resize((size_t) nk); cl = heap_cl.data(); }
            catch(const std::bad_alloc &) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                omp_fold_oom = 1;
                continue;
            }
        }
        for(int k = 0; k < nk; k++) {let_cluster_init(&cl[k]);}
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
            let_cluster_add(&cl[idx], pos, v[1], v[0], v[2], P[i].Type);
        }
        for(int k = 0; k < nk; k++)
        {
            let_cluster_close(&cl[k]);
            g_my_clusters[base + k] = let_cluster_pack_wire(&cl[k]);
        }
    }
    if(omp_fold_oom)
    {
        printf("let_payload_targets: out of memory folding per-topleaf clusters (rank=%d). Failing LET pack collectively.\n", ThisTask);
        fflush(stdout); g_my_clusters_n = 0; g_my_orphans_n = 0; g_let_cover_oom = 1;
        return;
    }
    g_my_clusters_n = (int) ncl_total;
}

static void let_compute_local_payload_host(struct LETPerRankPayload *out)
{
    memset(out, 0, sizeof(*out));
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
    auto fold_leaf_bbox = [&](int i) {
        int no = DomainNodeIndex[i];
        if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) return;
        double cx = (double) Nodes[no].center[0];
        double cy = (double) Nodes[no].center[1];
        double cz = (double) Nodes[no].center[2];
        double half = 0.5 * (double) Nodes[no].len;
        if(cx - half < out->bbox_min[0]) out->bbox_min[0] = cx - half;
        if(cy - half < out->bbox_min[1]) out->bbox_min[1] = cy - half;
        if(cz - half < out->bbox_min[2]) out->bbox_min[2] = cz - half;
        if(cx + half > out->bbox_max[0]) out->bbox_max[0] = cx + half;
        if(cy + half > out->bbox_max[1]) out->bbox_max[1] = cy + half;
        if(cz + half > out->bbox_max[2]) out->bbox_max[2] = cz + half;
        found_any = 1;
    };
    std::vector<int> my_leaves_bbox;
    try {let_collect_owned_topleaves(my_leaves_bbox);} catch(const std::bad_alloc &) {my_leaves_bbox.clear();}
    if(!my_leaves_bbox.empty())
    {
        for(int i : my_leaves_bbox) {fold_leaf_bbox(i);}
    }
    else
    {
        for(int i = 0; i < NTopleaves; i++) {if(DomainTask[i] == ThisTask) {fold_leaf_bbox(i);}}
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
    else
    {
        for(int k = 0; k < 3; k++) {
            out->bbox_min[k] = let_canon_zero(out->bbox_min[k]);
            out->bbox_max[k] = let_canon_zero(out->bbox_max[k]);
        }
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

    g_my_orphans_n = 0;   /* drift-orphan records rebuilt each payload compute */

    let_payload_targets(out);

    /* Resolve orphan-record sentinels to conservative bounds (same convention as the owned slice
     * below): min_OldAcc==DBL_MAX -> 0 (maximally-open relaccel), min_soft==DBL_MAX -> 0. A record
     * exists only if >=1 orphan target set min_soft, so min_soft!=DBL_MAX in practice; guard anyway. */
    for(int k = 0; k < g_my_orphans_n; k++)
    {
        struct LETOrphanRecord *r = &g_my_orphans[k];
        if(r->s.min_OldAcc == DBL_MAX) r->s.min_OldAcc = 0.0;
        if(r->s.min_soft   == DBL_MAX) r->s.min_soft   = 0.0;
        r->s.min_OldAcc       = let_canon_zero(r->s.min_OldAcc);
        r->s.min_soft         = let_canon_zero(r->s.min_soft);
        r->s.max_displacement = let_canon_zero(r->s.max_displacement);
        for(int t = 0; t < 6; t++) {r->s.max_soft_by_type[t] = let_canon_zero(r->s.max_soft_by_type[t]);}
    }
    out->n_orphans = g_my_orphans_n;

    /* Resolve whole-rank sentinels. NOTE: min_OldAcc==0 does NOT disable the relative criterion --
     * it makes t_aold=0, i.e. the relaccel test is MAXIMALLY OPEN (conservative). First-step/BH logic
     * is what actually avoids the branch; here we only preserve the conservative-zero semantics. */
    if(out->min_OldAcc == DBL_MAX) out->min_OldAcc = 0.0;  /* no positive OldAcc; conservative-zero (maximally open) */
    if(out->min_soft   == DBL_MAX) out->min_soft   = 0.0;  /* empty cover; conservative (opens softening) */
    out->min_OldAcc = let_canon_zero(out->min_OldAcc);
    out->min_soft   = let_canon_zero(out->min_soft);
    for(int t = 0; t < 6; t++) {out->max_soft_by_type[t] = let_canon_zero(out->max_soft_by_type[t]);}

    /* MY rule-1 cluster cover leaves, formed by let_payload_targets: one per distinct (topleaf, softening octave,
     * displacement octave) among the owned targets = tight member bbox + conservative member-max scalars. An empty owned
     * topleaf has no members, so it yields no cluster. This is the SSOT for the receiver cover -- exchanged to every
     * sender below; the whole-rank payload scalars are wire-compat only. */
    out->n_clusters = g_my_clusters_n;
    /* The relative-criterion activation is not shipped: the cell predicate recomputes it sender-side
     * from All.ErrTolTheta + the first-step test (both global, identical on every rank). */
}

static int let_resolve_gpu_orphans(const struct GpuLetOrphanRaw *raw, int n_raw)
{
    g_my_orphans_n = 0;
    for(int k = 0; k < n_raw; k++)
    {
        struct LETOrphanRecord *orp = let_my_orphan_for_topleaf(raw[k].topleaf);
        if(!orp) {return 0;}
        let_orphan_merge(orp, raw[k].oa, raw[k].soft, raw[k].disp, raw[k].type);
    }
    for(int k = 0; k < g_my_orphans_n; k++)
    {
        struct LETOrphanRecord *r = &g_my_orphans[k];
        if(r->s.min_OldAcc == DBL_MAX) r->s.min_OldAcc = 0.0;
        if(r->s.min_soft   == DBL_MAX) r->s.min_soft   = 0.0;
        r->s.min_OldAcc       = let_canon_zero(r->s.min_OldAcc);
        r->s.min_soft         = let_canon_zero(r->s.min_soft);
        r->s.max_displacement = let_canon_zero(r->s.max_displacement);
        for(int t = 0; t < 6; t++) {r->s.max_soft_by_type[t] = let_canon_zero(r->s.max_soft_by_type[t]);}
    }
    return 1;
}

#ifdef LET_GPU_VERIFY_BITWISE
static int g_verify_w1_rc = 0;
#endif

static unsigned long long g_let_host_fallbacks = 0;

unsigned long long let_host_fallbacks(void) {return g_let_host_fallbacks;}

static bool let_try_compute_gpu_payload(struct LETPerRankPayload *out)
{
#ifdef LET_GPU_VERIFY_BITWISE
    g_verify_w1_rc = -2;
#endif
    if(gizmo_gpu_is_host_backend() == 0)
    {
        struct LETPerRankPayload gpu_pay;
        struct LETClusterWire   *gpu_clus = NULL;
        struct GpuLetOrphanRaw  *gpu_orph = NULL;
        int gpu_clus_n = 0, gpu_orph_n = 0;
        long long gpu_unb = 0, gpu_unb_id = -1;
        const int gpu_rc = gpu_let_compute_local_payload(
            &gpu_pay, &gpu_clus, &gpu_clus_n, &gpu_orph, &gpu_orph_n, &gpu_unb, &gpu_unb_id);
#ifdef LET_GPU_VERIFY_BITWISE
        g_verify_w1_rc = gpu_rc;
#endif
        if(gpu_rc < 0)
        {
            free(gpu_clus);
            free(gpu_orph);
            memset(out, 0, sizeof(*out));
            g_my_clusters_n = 0;
            g_my_orphans_n = 0;
            g_let_unbucketable = 0;
            g_let_unbucketable_first_id = -1;
            g_let_cover_oom = 1;
            return true;
        }
        if(gpu_rc > 0)
        {
            g_let_cover_oom = 0;
            if(!let_resolve_gpu_orphans(gpu_orph, gpu_orph_n))
            {
                free(gpu_clus);
                free(gpu_orph);
                memset(out, 0, sizeof(*out));
                g_my_clusters_n = 0;
                g_my_orphans_n = 0;
                g_let_unbucketable = 0;
                g_let_unbucketable_first_id = -1;
                g_let_cover_oom = 1;
                return true;
            }
            free(gpu_orph);
            gpu_orph = NULL;
            gpu_pay.n_orphans = g_my_orphans_n;
#ifdef LET_GPU_VERIFY_BITWISE
            /* Dual-run verification: compare GPU outputs byte-for-byte against host reference. */
            std::vector<struct LETOrphanRecord> gpu_orph_snap;
            if(g_my_orphans_n > 0)
            {
                try
                {
                    gpu_orph_snap.assign(g_my_orphans, g_my_orphans + g_my_orphans_n);
                }
                catch(const std::bad_alloc &)
                {
                    free(gpu_clus);
                    memset(out, 0, sizeof(*out));
                    g_my_clusters_n = 0;
                    g_my_orphans_n = 0;
                    g_let_unbucketable = 0;
                    g_let_unbucketable_first_id = -1;
                    g_let_cover_oom = 1;
                    return true;
                }
            }
            let_compute_local_payload_host(out);
            if(g_let_cover_oom == 0)
            {
                int mismatch = 0;
                if(memcmp(&gpu_pay, out, sizeof(struct LETPerRankPayload)) != 0)
                {
                    printf("LET_GPU_VERIFY_BITWISE MISMATCH [Wave 1 payload] rank=%d: "
                           "gpu(has_cover=%d n_cl=%d n_or=%d oa=%.17g soft=%.17g sink=%d) vs "
                           "host(has_cover=%d n_cl=%d n_or=%d oa=%.17g soft=%.17g sink=%d)\n",
                           ThisTask, gpu_pay.has_cover, gpu_pay.n_clusters, gpu_pay.n_orphans,
                           gpu_pay.min_OldAcc, gpu_pay.min_soft, gpu_pay.has_sink,
                           out->has_cover, out->n_clusters, out->n_orphans,
                           out->min_OldAcc, out->min_soft, out->has_sink);
                    mismatch = 1;
                }
                if(gpu_clus_n != g_my_clusters_n ||
                   (gpu_clus_n > 0 && memcmp(gpu_clus, g_my_clusters, (size_t) gpu_clus_n * sizeof(struct LETClusterWire)) != 0))
                {
                    printf("LET_GPU_VERIFY_BITWISE MISMATCH [Wave 1 clusters] rank=%d: gpu_n=%d host_n=%d\n",
                           ThisTask, gpu_clus_n, g_my_clusters_n);
                    mismatch = 1;
                }
                if((int) gpu_orph_snap.size() != g_my_orphans_n ||
                   (g_my_orphans_n > 0 && memcmp(gpu_orph_snap.data(), g_my_orphans, (size_t) g_my_orphans_n * sizeof(struct LETOrphanRecord)) != 0))
                {
                    printf("LET_GPU_VERIFY_BITWISE MISMATCH [Wave 1 orphans] rank=%d: gpu_n=%d host_n=%d\n",
                           ThisTask, (int) gpu_orph_snap.size(), g_my_orphans_n);
                    mismatch = 1;
                }
                if(gpu_unb != g_let_unbucketable || gpu_unb_id != g_let_unbucketable_first_id)
                {
                    printf("LET_GPU_VERIFY_BITWISE MISMATCH [Wave 1 unbucketable] rank=%d: gpu=(%lld,%lld) host=(%lld,%lld)\n",
                           ThisTask, gpu_unb, gpu_unb_id, g_let_unbucketable, g_let_unbucketable_first_id);
                    mismatch = 1;
                }
                if(mismatch) {fflush(stdout); free(gpu_clus); endrun(90001091); return true;}
            }
            free(gpu_clus);
            return true;
#else
            *out = gpu_pay;
            g_let_unbucketable = gpu_unb;
            g_let_unbucketable_first_id = gpu_unb_id;
            if(gpu_clus_n > 0)
            {
                free(g_my_clusters);
                g_my_clusters = gpu_clus;
                g_my_clusters_cap = gpu_clus_n;
                g_my_clusters_n = gpu_clus_n;
            }
            else
            {
                free(gpu_clus);
                g_my_clusters_n = 0;
            }
            return true;
#endif
        }
    }
    return false;
}

extern "C" void let_compute_local_payload(struct LETPerRankPayload *out)
{
    if(let_try_compute_gpu_payload(out)) {return;}
    if(!Nodes_base || !gpu_gravity_tree_ensure_host_aos("let_fallback")) {
        printf("LET cover: rank %d needs host Nodes_base for the staged cover fallback. Stopping.\n", ThisTask);
        fflush(stdout);
        endrun(90001120);
        memset(out, 0, sizeof(*out));
        g_my_clusters_n = g_my_orphans_n = 0;
        g_let_unbucketable = 0;
        g_let_cover_oom = 1;
        return;
    }
    if(!gizmo_gpu_is_host_backend()) {++g_let_host_fallbacks;}
    let_compute_local_payload_host(out);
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
 * predicate itself (gravtree_open_decision_cell) is untouched -- this only
 * refines which cover boxes feed it. Scratch is grown once and reused across
 * receivers/exchanges (no allocation in the pack recursion); the tree for the
 * receiver currently being packed is held in the pack context, set by
 * let_pack_for_rank before its pack loop (or, for a destination packed in runs,
 * lent to each worker by let_pack_destinations_in_runs).
 * ========================================================================== */
/* struct LETCoverNode is defined in gpu_let_pack.h so host cover BVHs and device
 * let_cover_opens_dev() share a single layout. */
/* Opening-criterion terms that do not vary within a build: the mesh cutoff and whether this is the
 * first step, both read from run-wide state. They were being recomputed for every source node the
 * pack visited, for every destination rank; let_refresh_open_constants() sets them once per pack.
 * They are WRITTEN ONLY by that refresh, before the pack begins, and are read-only for the whole of
 * it -- so a pack that is later divided among threads shares them safely, but anything that would
 * write them from inside the pack has to become part of a per-pack context instead. */
static double g_let_rcut = 0.0, g_let_rcut2 = 0.0;
static int    g_let_is_first_step = 0;

struct LETOpeningConstants {
    double rcut, rcut2;
    double err_tol_force_acc;
    double periodic_half[3];
    double cover_half_limit;
    int is_first_step;
    bool cover_bounds_enabled;
};

static LETOpeningConstants g_let_open = {};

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
    g_let_open.rcut = g_let_rcut;
    g_let_open.rcut2 = g_let_rcut2;
    g_let_open.err_tol_force_acc = All.ErrTolForceAcc;
    g_let_open.is_first_step = g_let_is_first_step;
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
#if (BOX_SHEARING > 1) && !defined(BOX_REFLECT_Y) && !defined(BOX_OUTFLOW_Y)
    g_let_open.cover_bounds_enabled = false;
#else
    g_let_open.cover_bounds_enabled = true;
    g_let_open.cover_half_limit = 0.5 * std::min({boxHalf_X, boxHalf_Y, boxHalf_Z});
#endif
#else
    g_let_open.cover_bounds_enabled = true;
    g_let_open.cover_half_limit = DBL_MAX;
#endif
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(BOX_REFLECT_X) && !defined(BOX_OUTFLOW_X)
    g_let_open.periodic_half[0] = boxHalf_X;
#else
    g_let_open.periodic_half[0] = DBL_MAX;
#endif
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(BOX_REFLECT_Y) && !defined(BOX_OUTFLOW_Y)
    g_let_open.periodic_half[1] = boxHalf_Y;
#else
    g_let_open.periodic_half[1] = DBL_MAX;
#endif
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC) && !defined(BOX_REFLECT_Z) && !defined(BOX_OUTFLOW_Z)
    g_let_open.periodic_half[2] = boxHalf_Z;
#else
    g_let_open.periodic_half[2] = DBL_MAX;
#endif
}

/* Everything one pack of one destination rank mutates, held together rather than spread across
 * file scope.  With a single pack running this only names the state; it is what lets a later pack
 * give each worker its own, since the cover is rebuilt per destination and its leaf array is
 * partitioned in place.  The buffers persist between packs so a destination reuses the previous
 * one's storage instead of reallocating. */
struct let_kw { int key; int wire; };

struct LETPackContext {
    LETOpeningConstants open;
    struct LETCoverNode *cover;          /* AABB-tree nodes, root at index 0 */
    int                  cover_cap;
    int                  cover_n;        /* nodes used by the current build */
    int                  cover_max_depth;/* maximum root-to-leaf depth of the current cover tree */
    int                  cover_balanced_off; /* optional median tree, after the wire decision tree */
    bool                 cover_build_balanced; /* materialize the median tree with the lazy cover */
    int                  last_open_leaf; /* hint: most recent cover leaf that opened a node (-1 if none) */
    int                  cover_lazy_rank;/* >= 0 when cover_root_stub holds rank R's root aggregate only (BVH deferred) */
    struct LETCoverNode  cover_root_stub;/* precomputed root aggregate for lazy BVH materialization */
    struct LETCoverLeaf *cover_leaves;   /* this destination's cover leaves (clusters + orphans),
                                          * each an arbitrary AABB plus its opening scalars by value;
                                          * partitioned in place by cover_build */
    int                  cover_leaf_cap;
    /* what the pack has to report once it is finished */
    long long malformed_singleton;
    int       malformed_singleton_first;   /* lowest malformed node index this pack saw */
    long      realloc_fail_msgs;         /* rate-limits the realloc-failure message */
    int       pack_oom;
    /* Wire-buffer accounting for this worker: live tracks currently allocated bytes owned by this
     * worker (scratch + finalized streams it produced), peak tracks the high-water mark so repeated
     * per-destination realloc/shrink cycles never sum past the real peak. */
    long long wire_live_bytes;
    long long wire_peak_bytes;
    long long wire_failed_bytes;
    /* One destination's full records, packed and relabelled here and then encoded; reused by every
     * destination this worker takes, grown as the largest needs, and released after the packs. */
    struct LETNodeWire *scratch;
    int                 scratch_cap;
    /* Parallel to scratch[0..scratch_cap) during streaming mode (stream_compact_cache != 0):
     * >= 0 holds the particle index of a pre-encoded compact LEAF in g_let_leaf_cache.wire_bytes,
     * -1 marks a full record stored in scratch[]. */
    int                *scratch_cached_p;
    int                 scratch_cached_p_cap;
    int                 stream_compact_cache;
    int                 compact_cache_oom;
    /* Reusable per-worker sender->wire map for let_relabel_subtree; grown on demand and released after packs. */
    struct let_kw      *relabel_map;
    int                 relabel_map_cap;
    /* the kind byte and encoded payload stream of the destination being encoded */
    unsigned char *wire_kinds;   size_t wire_kinds_cap;
    unsigned char *wire_payload; size_t wire_payload_cap;
    /* single-particle leaves this pack sent plain-compact, RT-compact, compact, and in full */
    long long leaves_plain, leaves_rt, leaves_compact, leaves_full;
    /* shipped records found carrying the kicked bit (must stay 0), and the lowest such node */
    long long kicked_records;
    int       kicked_records_first;
    /* opening-predicate evaluations this pack made against receiver covers (per-build LET phase report) */
    long long open_evals;
    double pack_work_s;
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

static int let_pack_workers(void)
{
#ifdef _OPENMP
    int n = omp_get_max_threads();
    return (n > 0) ? n : 1;
#else
    return 1;
#endif
}

static inline void let_wire_note_delta(struct LETPackContext *pk, long long delta)
{
    pk->wire_live_bytes += delta;
    if(pk->wire_live_bytes > pk->wire_peak_bytes) {pk->wire_peak_bytes = pk->wire_live_bytes;}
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
        g_pack_ctx[t].open = g_let_open;
        g_pack_ctx[t].cover_max_depth = 0;
        g_pack_ctx[t].last_open_leaf = -1;
        g_pack_ctx[t].cover_lazy_rank = -1;
        g_pack_ctx[t].malformed_singleton = 0; g_pack_ctx[t].malformed_singleton_first = -1;
        g_pack_ctx[t].realloc_fail_msgs = 0;   g_pack_ctx[t].pack_oom = 0;
        g_pack_ctx[t].compact_cache_oom = 0;
        const long long retained_bytes = (long long) g_pack_ctx[t].scratch_cap * (long long) sizeof(struct LETNodeWire)
                                       + (long long) g_pack_ctx[t].scratch_cached_p_cap * (long long) sizeof(int)
                                       + (long long) g_pack_ctx[t].relabel_map_cap * (long long) sizeof(struct let_kw)
                                       + (long long) g_pack_ctx[t].wire_kinds_cap
                                       + (long long) g_pack_ctx[t].wire_payload_cap;
        g_pack_ctx[t].wire_live_bytes = retained_bytes;
        g_pack_ctx[t].wire_peak_bytes = retained_bytes;
        g_pack_ctx[t].wire_failed_bytes = 0;
        g_pack_ctx[t].kicked_records = 0;      g_pack_ctx[t].kicked_records_first = -1;
        g_pack_ctx[t].open_evals = 0;
        g_pack_ctx[t].pack_work_s = 0.0;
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
    bool bad[3] = {false, false, false};
    for(int k = lo; k < hi; k++) {
        const struct LETCoverLeaf *L = &pk->cover_leaves[k];
        for(int d = 0; d < 3; d++) {
            if(hi - lo > 1 && !(std::isfinite(L->bmin[d]) && std::isfinite(L->bmax[d]) && L->bmin[d] <= L->bmax[d])) {
                bad[d] = true;
            }
            if(L->bmin[d] < bmin[d]) bmin[d] = L->bmin[d];
            if(L->bmax[d] > bmax[d]) bmax[d] = L->bmax[d];
        }
    }
    if(hi - lo > 1) {
        for(int d = 0; d < 3; d++) {
            if(bad[d]) { bmin[d] = -DBL_MAX; bmax[d] = DBL_MAX; }
        }
    }
}

/* The object median bounds depth by ceil(log2(nleaf)), even for coincident centers
 * and sink outliers. Retain the spatial partition for exact wire decisions: rounded
 * aggregate distances at a strict opening threshold can depend on the partition. */
static int cover_build(struct LETPackContext *pk, int lo, int hi, int depth, bool spatial)
{
    if(depth > pk->cover_max_depth) {pk->cover_max_depth = depth;}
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
        pk->cover[idx].aold_min = s->min_OldAcc * g_let_open.err_tol_force_acc;
        pk->cover[idx].min_soft = s->min_soft;
        pk->cover[idx].has_sink = s->has_sink;
        return idx;
    }

    int ax = 0; double ext = bmax[0] - bmin[0];
    if(bmax[1] - bmin[1] > ext) { ax = 1; ext = bmax[1] - bmin[1]; }
    if(bmax[2] - bmin[2] > ext) { ax = 2; ext = bmax[2] - bmin[2]; }
    int mid = lo + (hi - lo) / 2;
    if(spatial) {
        const double split = 0.5 * (bmin[ax] + bmax[ax]);
        int i = lo, j = hi - 1;
        while(i <= j) {
            while(i <= j && 0.5 * (pk->cover_leaves[i].bmin[ax] + pk->cover_leaves[i].bmax[ax]) < split) {i++;}
            while(i <= j && 0.5 * (pk->cover_leaves[j].bmin[ax] + pk->cover_leaves[j].bmax[ax]) >= split) {j--;}
            if(i < j) {std::swap(pk->cover_leaves[i++], pk->cover_leaves[j--]);}
        }
        if(i > lo && i < hi) {mid = i;}
    } else {
        std::nth_element(pk->cover_leaves + lo, pk->cover_leaves + mid, pk->cover_leaves + hi,
                         [ax](const LETCoverLeaf &a, const LETCoverLeaf &b) {
                             return a.bmin[ax] + a.bmax[ax] < b.bmin[ax] + b.bmax[ax];
                         });
    }

    int l = cover_build(pk, lo, mid, depth + 1, spatial);
    int r = cover_build(pk, mid, hi, depth + 1, spatial);
    pk->cover[idx].c0 = l; pk->cover[idx].c1 = r;
    /* internal node: combine children conservatively (easiest-to-open per field) */
    pk->cover[idx].max_soft = (pk->cover[l].max_soft > pk->cover[r].max_soft) ? pk->cover[l].max_soft : pk->cover[r].max_soft;
    pk->cover[idx].aold_min = (pk->cover[l].aold_min < pk->cover[r].aold_min) ? pk->cover[l].aold_min : pk->cover[r].aold_min;
    pk->cover[idx].min_soft = (pk->cover[l].min_soft < pk->cover[r].min_soft) ? pk->cover[l].min_soft : pk->cover[r].min_soft;
    pk->cover[idx].has_sink = pk->cover[l].has_sink | pk->cover[r].has_sink;
    return idx;
}

static int let_cover_orphan_node(int t)
{
    const int no = (t >= 0 && t < NTopleaves) ? DomainNodeIndex[t] : -1;
    return no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes ? no : -1;
}

/* Build receiver R's cover tree into the pack context's scratch (root = index 0).
 * Leaves cover_n = 0 if R owns no topleaves (caller's has_cover guard already
 * excludes that case). realloc failure -> loud controlled stop, never a segfault. */
static void let_build_cover_tree(struct LETPackContext *pk, int R, bool build_balanced = false, bool quiet_oom = false)
{
    pk->cover_n = 0;
    pk->cover_max_depth = 0;
    pk->cover_balanced_off = 0;
    pk->last_open_leaf = -1;
    pk->cover_lazy_rank = -1;
    /* Cover leaves = R's rule-1 clusters (bbox + scalars, straight from the exchange) + R's drift-orphan
     * records (extra leaves at foreign-topleaf boxes). An empty owned topleaf produced no clusters, so it
     * contributes nothing -- the old populated=0 exclusion is now structural. */
    int ncl    = let_cluster_count(R);
    int n_orph = (g_orphan_off  ? g_orphan_off[R + 1]  - g_orphan_off[R]  : 0);
    int cap_need = ncl + n_orph;
    if(cap_need == 0) return;
    if(pk->cover_leaf_cap < cap_need) {
        struct LETCoverLeaf *nl = (struct LETCoverLeaf *) realloc(pk->cover_leaves, (size_t) cap_need * sizeof(struct LETCoverLeaf));
        if(!nl) {
            if(!quiet_oom) {
                printf("let_build_cover_tree: cover-leaf realloc failed (cap_need=%d, rank=%d). Stopping.\n",
                       cap_need, ThisTask); fflush(stdout);
            }
            pk->pack_oom = 1;
            return;
        }
        pk->cover_leaves = nl; pk->cover_leaf_cap = cap_need;
    }
    int nleaf = 0;
    /* R's clusters: bbox (already widened by max_displacement at producer) + packed scalars. */
    for(int k = 0; k < ncl; k++) {
        const struct LETClusterWire *w = &let_clusters(R)[k];
        struct LETCoverLeaf *L = &pk->cover_leaves[nleaf++];
        for(int d = 0; d < 3; d++) { L->bmin[d] = w->bmin[d]; L->bmax[d] = w->bmax[d]; }
        double ms = 0.0; int hs = 0;
        let_cluster_unpack_wire(w, &ms, &hs);
        L->s.min_OldAcc = w->min_OldAcc;
        L->s.max_soft_by_type[0] = ms;
        for(int t = 1; t < 6; t++) { L->s.max_soft_by_type[t] = 0.0; }
        L->s.min_soft = w->min_soft;
        L->s.max_displacement = 0.0;   /* already widened in LETClusterWire */
        L->s.has_sink = hs;
        L->s.populated = 1;
    }
    const int n_cluster_leaves = nleaf;
    /* R's drift-orphans: geometry = the reached foreign topleaf's box (replicated top-tree geometry, valid on
     * every rank), scalars = the merged orphan record. Conservative completeness extension -- never drops coverage. */
    for(int k = (g_orphan_off ? g_orphan_off[R] : 0); k < (g_orphan_off ? g_orphan_off[R + 1] : 0); k++) {
        const int no = let_cover_orphan_node(let_orphan(k).topleaf);
        if(no < 0) continue;
        double h = 0.5 * (double) Nodes[no].len;
        struct LETCoverLeaf *L = &pk->cover_leaves[nleaf++];
        for(int d = 0; d < 3; d++) { L->bmin[d] = (double) Nodes[no].center[d] - h; L->bmax[d] = (double) Nodes[no].center[d] + h; }
        L->s = let_orphan(k).s;
    }
    /* Widen drift-orphan leaves by their max_displacement (cluster leaves were already widened at producer). */
    for(int k = n_cluster_leaves; k < nleaf; k++) {
        const double d = pk->cover_leaves[k].s.max_displacement;
        for(int dim = 0; dim < 3; dim++) {pk->cover_leaves[k].bmin[dim] -= d; pk->cover_leaves[k].bmax[dim] += d;}
    }
    if(nleaf == 0) return;
    int need = 2 * nleaf;                  /* balanced tree over nleaf leaves has <= 2*nleaf-1 nodes */
    if(pk->cover_cap < need) {
        struct LETCoverNode *nc = (struct LETCoverNode *) realloc(pk->cover, (size_t) need * sizeof(struct LETCoverNode));
        if(!nc) {
            if(!quiet_oom) {
                printf("let_build_cover_tree: cover-node realloc failed (need=%d, rank=%d). Stopping.\n",
                       need, ThisTask); fflush(stdout);
            }
            pk->pack_oom = 1;
            return;
        }
        pk->cover = nc; pk->cover_cap = need;
    }
    cover_build(pk, 0, nleaf, 0, true);         /* wire decision root = node 0 */
    if(build_balanced && nleaf > 1 && nleaf <= (1 << 20) && pk->cover_max_depth < 62) {
        const int both = 2 * pk->cover_n;
        if(pk->cover_cap < both) {
            auto *nc = (LETCoverNode *) realloc(pk->cover, (size_t) both * sizeof(LETCoverNode));
            if(!nc) {return;}                  /* the wire decision tree is already usable */
            pk->cover = nc;
            pk->cover_cap = both;
        }
        const int spatial_depth = pk->cover_max_depth;
        pk->cover_balanced_off = pk->cover_n;
        cover_build(pk, 0, nleaf, 0, false);
        pk->cover_n = pk->cover_balanced_off;
        pk->cover_max_depth = spatial_depth;
    }
}

/* Compute rank R's root cover aggregate node in O(ncl + n_orph) without allocating or partitioning
 * a BVH. Returns the number of cover leaves (>0 iff R has a non-empty cover). Exact match to node 0
 * of let_build_cover_tree(pk, R). */
static LETCoverNode let_empty_rank_cover_root()
{
    LETCoverNode root = {};
    root.aold_min = root.min_soft = DBL_MAX;
    root.c0 = root.c1 = -1;
    return root;
}

static int let_compute_rank_root_agg(int R, struct LETCoverNode *out)
{
    double rmin[3] = { DBL_MAX,  DBL_MAX,  DBL_MAX};
    double rmax[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    *out = let_empty_rank_cover_root();
    int nleaf = 0;
    auto merge_leaf = [&](const double bmin[3], const double bmax[3], const struct LETTopleafScalars &s) {
        const double d = s.max_displacement;
        for(int dim = 0; dim < 3; dim++) {
            const double lo = bmin[dim] - d, hi = bmax[dim] + d;
            if(lo < rmin[dim]) {rmin[dim] = lo;}
            if(hi > rmax[dim]) {rmax[dim] = hi;}
        }
        double m = 0.0;
        for(int t = 0; t < 6; t++) {if(s.max_soft_by_type[t] > m) {m = s.max_soft_by_type[t];}}
        if(m > out->max_soft) {out->max_soft = m;}
        const double ao = s.min_OldAcc * g_let_open.err_tol_force_acc;
        if(ao < out->aold_min) {out->aold_min = ao;}
        if(s.min_soft < out->min_soft) {out->min_soft = s.min_soft;}
        out->has_sink |= s.has_sink;
        nleaf++;
    };
    const int ncl = let_cluster_count(R);
    for(int k = 0; k < ncl; k++) {
        const struct LETClusterWire *w = &let_clusters(R)[k];
        for(int dim = 0; dim < 3; dim++) {
            if(w->bmin[dim] < rmin[dim]) {rmin[dim] = w->bmin[dim];}
            if(w->bmax[dim] > rmax[dim]) {rmax[dim] = w->bmax[dim];}
        }
        double ms = 0.0; int hs = 0;
        let_cluster_unpack_wire(w, &ms, &hs);
        if(ms > out->max_soft) {out->max_soft = ms;}
        const double ao = w->min_OldAcc * g_let_open.err_tol_force_acc;
        if(ao < out->aold_min) {out->aold_min = ao;}
        if(w->min_soft < out->min_soft) {out->min_soft = w->min_soft;}
        out->has_sink |= hs;
        nleaf++;
    }
    const int o0 = g_orphan_off ? g_orphan_off[R] : 0;
    const int o1 = g_orphan_off ? g_orphan_off[R + 1] : 0;
    for(int k = o0; k < o1; k++) {
        const int no = let_cover_orphan_node(let_orphan(k).topleaf);
        if(no < 0) {continue;}
        const double h = 0.5 * (double) Nodes[no].len;
        const double bmin[3] = {(double) Nodes[no].center[0] - h, (double) Nodes[no].center[1] - h, (double) Nodes[no].center[2] - h};
        const double bmax[3] = {(double) Nodes[no].center[0] + h, (double) Nodes[no].center[1] + h, (double) Nodes[no].center[2] + h};
        merge_leaf(bmin, bmax, let_orphan(k).s);
    }
    if(nleaf > 0) {
        for(int dim = 0; dim < 3; dim++) {
            out->cen[dim]  = 0.5 * (rmin[dim] + rmax[dim]);
            out->half[dim] = 0.5 * (rmax[dim] - rmin[dim]);
        }
    }
    if(nleaf > 1) {out->c0 = -2;}   /* >1 leaf: materialize full BVH only if root opens */
    return nleaf;
}

static inline void let_init_cover_root_only(struct LETPackContext *pk, int R,
                                            const struct LETCoverNode *root_agg, int nleaf, bool build_balanced)
{
    pk->cover_n = 0;
    pk->cover_max_depth = 0;
    pk->cover_balanced_off = 0;
    pk->cover_build_balanced = build_balanced;
    pk->last_open_leaf = -1;
    if(nleaf <= 0) {
        pk->cover_lazy_rank = -1;
        return;
    }
    pk->cover_root_stub = *root_agg;
    pk->cover_lazy_rank = R;
    pk->cover_n = 1;
}

struct LETSourceQuery {
    double cen[3], com[3], len, mass, soft;
    int n_sink;
};

static LETSourceQuery let_source_node_query(const NODE &node, const extNODE &extnode)
{
    LETSourceQuery q = {{(double) node.center[0], (double) node.center[1], (double) node.center[2]},
                        {(double) node.u.d.s[0], (double) node.u.d.s[1], (double) node.u.d.s[2]},
                        let_node_len_over_tree_lifetime(extnode, (double) node.len),
                        (double) node.u.d.mass, (double) node.maxsoft, 0};
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
    q.n_sink = node.N_SINK;
#endif
    return q;
}

struct LETCoverFrontier {
    LETSourceBounds source;
    int nodes[64];   /* -2 closed, -1 exact test, otherwise index of the two children */
    int n;
};

/* The bucket emitter uses the same essentiality entry point as source nodes. A
 * scoped worker-local frontier lets both its cached and fresh candidates use their
 * actual COM, geometry and lifetime-widened length in the same containment test. */
static thread_local LETCoverFrontier *let_active_frontier = NULL;

struct LETCoverFrontierScope {
    LETCoverFrontier *previous;
    explicit LETCoverFrontierScope(LETCoverFrontier *frontier) : previous(let_active_frontier)
    {
        let_active_frontier = frontier;
    }
    ~LETCoverFrontierScope() {let_active_frontier = previous;}
};

static bool let_source_query_in_bounds(const LETSourceQuery &q, const LETSourceBounds &b)
{
    if(!(q.len >= b.min_len && q.len <= b.max_len && q.mass >= 0 && q.mass <= b.max_mass &&
         q.soft >= 0 && q.soft <= b.max_soft && (q.n_sink <= 0 || b.has_sink))) {return false;}
    for(int d = 0; d < 3; d++) {
        if(!(fabs(q.cen[d] - b.cen[d]) <= b.half && fabs(q.com[d] - b.cen[d]) <= b.half)) {return false;}
    }
    return true;
}

static bool let_cover_bounds_enabled(double len)
{
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
#if (BOX_SHEARING > 1) && !defined(BOX_REFLECT_Y) && !defined(BOX_OUTFLOW_Y)
    return false;                    /* the coupled y wrap is discontinuous in x */
#else
    return len < 0.5 * std::min({boxHalf_X, boxHalf_Y, boxHalf_Z});
#endif
#else
    (void) len;
    return true;
#endif
}

/* The unsigned single-image distance is 1-Lipschitz in each orthogonal axis.
 * Both the source COM and its geometric center lie in b's cube. Expand the
 * distance interval by the cube's radius and roundoff before squaring. On a
 * wrapped axis also require the actual range to stay within the region where
 * the core's second wrap of the reduced distances is idempotent. */
static bool let_source_cover_distances(const LETOpeningConstants &oc, const LETSourceBounds &b, const LETCoverNode &c,
                                       double lower[3], double upper[3], bool bound_cover_descendants = false)
{
    /* Leave room for the relative test's distance^4 times acceleration. */
    if((!oc.cover_bounds_enabled || b.max_len >= oc.cover_half_limit) || !(b.half >= 0 && b.half < 1e50 &&
       b.max_len >= 0 && b.max_len < 1e50 && b.max_mass >= 0 && b.max_mass < 1e50 &&
       b.max_soft >= 0 && b.max_soft < 1e50 && c.aold_min >= 0 && c.aold_min < 1e50 &&
       c.min_soft >= 0 && c.max_soft >= c.min_soft && c.max_soft < 1e50)) {return false;}

    double delta[3] = {b.cen[0] - c.cen[0], b.cen[1] - c.cen[1], b.cen[2] - c.cen[2]};
    gravity_box_nearest_image(delta[0], delta[1], delta[2], -1);
    for(int d = 0; d < 3; d++) {
        const double scale = fabs(b.cen[d]) + fabs(c.cen[d]) + c.half[d] + b.half;
        if(!(scale < 1e50 && c.half[d] >= 0)) {return false;}
        const double wrap_scale = (oc.periodic_half[d] == DBL_MAX) ? 0.0 : oc.periodic_half[d];
        const double radius = b.half + 32 * DBL_EPSILON * (scale + wrap_scale) + DBL_MIN;
        const double dist = fabs(delta[d]) - c.half[d];
        const double cover_radius = bound_cover_descendants ? c.half[d] : 0.0;
        if(!(fabs(b.cen[d] - c.cen[d]) + radius + cover_radius <= 3 * oc.periodic_half[d])) {return false;}
        lower[d] = std::max(0.0, dist - radius);
        upper[d] = std::min(oc.periodic_half[d], std::max(0.0, dist + radius));
    }
    return true;
}

static bool let_source_bound_opens(LETPackContext *pk, const LETCoverNode &c, const double dist[3],
                                   double len, double mass, double soft, int n_sink)
{
    pk->open_evals++;
    return gravtree_open_decision_from_distances(dist[0]*dist[0] + dist[1]*dist[1] + dist[2]*dist[2],
        dist[0], dist[1], dist[2], c.max_soft, c.min_soft, c.aold_min, c.has_sink ? 5 : 0,
        len, mass, soft, pk->open.rcut, pk->open.rcut2, n_sink, pk->open.is_first_step) == GRAV_OPEN_NODE;
}

/* Open the cover branch for every possible child before dropping its ancestor
 * test, and drop a closed branch only if even the closest, heaviest, longest
 * and softest allowed source cannot open it. PM's veto uses the same distances
 * and size extremum. A mixed result stays in the frontier for the exact query. */
static void let_init_cover_frontier(LETCoverFrontier &frontier, const LETSourceQuery &parent)
{
    frontier.source = {{parent.cen[0], parent.cen[1], parent.cen[2]},
                       0.5 * parent.len * (1.0 + 1e-12), parent.len / 16.0, parent.len,
                       parent.mass, parent.soft, parent.n_sink > 0};
    frontier.n = -1;   /* build only after a contained query misses its exact opener hint */
}

static bool let_refine_cover_frontier(LETPackContext *pk, LETCoverFrontier &frontier, int fi, int ci)
{
    frontier.nodes[fi] = -1;
    const LETCoverNode &c = pk->cover[ci];
    const LETSourceBounds &b = frontier.source;
    double lower[3], upper[3];
    if(!let_source_cover_distances(pk->open, b, c, lower, upper)) {return true;}
    if(c.c0 >= 0 && let_source_bound_opens(pk, c, upper, b.min_len, 0, 0, 0)) {
        const int children = frontier.n;
        if(children + 2 > 64) {return false;}
        frontier.nodes[fi] = children;
        frontier.n += 2;
        return let_refine_cover_frontier(pk, frontier, children, c.c0) &&
               let_refine_cover_frontier(pk, frontier, children + 1, c.c1);
    }
    if(!let_source_bound_opens(pk, c, lower, b.max_len, b.max_mass, b.max_soft, b.has_sink)) {frontier.nodes[fi] = -2;}
    return true;
}

static void let_build_cover_frontier(LETPackContext *pk, LETCoverFrontier &frontier)
{
    frontier.nodes[0] = -1;
    frontier.n = 1;
    if(pk->cover_n <= 1 || pk->cover_lazy_rank >= 0 || pk->cover_max_depth >= 62 ||
       !let_cover_bounds_enabled(frontier.source.max_len)) {return;}

    if(!let_refine_cover_frontier(pk, frontier, 0, 0)) {
        frontier.nodes[0] = -1;
        frontier.n = 1;
    }
}

/* Conservative envelope test matching gpu_let_cover_may_open() (gpu_let_select.h):
 * pads internal BVH node half-widths by source-dependent FP rounding error and guards
 * the periodic single-wrap interval so internal rejections can never hide an opening leaf. */
static inline int let_cover_node_may_open(const struct LETPackContext *pk, const struct LETCoverNode *cn,
                                          double cx, double cy, double cz,
                                          double sx, double sy, double sz,
                                          double len, double mass, double maxsoft, int node_nsink)
{
    if(!pk->open.cover_bounds_enabled || !(cn->aold_min >= 0 && cn->aold_min < 1e50 &&
       cn->min_soft >= 0 && cn->max_soft >= cn->min_soft && cn->max_soft < 1e50)) {return 1;}
    double half_pad[3];
    const double qcen[3] = {cx, cy, cz}, qcom[3] = {sx, sy, sz};
    for(int d = 0; d < 3; ++d) {
        const double half_period = pk->open.periodic_half[d];
        const double center_dist = fabs(qcen[d] - cn->cen[d]);
        const double com_dist    = fabs(qcom[d] - cn->cen[d]);
        const double scale = fabs(cn->cen[d]) + cn->half[d] + fabs(qcen[d]) + fabs(qcom[d])
            + (half_period == DBL_MAX ? 0.0 : half_period);
        if(!(scale < 1e50 && cn->half[d] >= 0)) {return 1;}
        half_pad[d] = cn->half[d] + 16.0 * DBL_EPSILON * scale + 1e-30;
        const double md = (center_dist > com_dist) ? center_dist : com_dist;
        if(!(md + half_pad[d] <= 3.0 * half_period)) {return 1;}
    }
    return gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
        node_nsink, cn->cen, half_pad, cn->max_soft, cn->min_soft, cn->aold_min, cn->has_sink,
        pk->open.rcut, pk->open.rcut2, pk->open.is_first_step) == GRAV_OPEN_NODE;
}

/* The wire walk prunes a subtree whose aggregate does not open, and stops as
 * soon as a leaf opens. Keep its original traversal order and stack guard. */
static int let_cover_opens(struct LETPackContext *pk, double cx, double cy, double cz,
                           double sx, double sy, double sz,
                           double len, double mass, double maxsoft, int node_nsink,
                           int hint_leaf, int *opener_out)
{
    if(opener_out) {*opener_out = -1;}
    if(pk->cover_n <= 0) return 0;
    if(pk->cover_lazy_rank >= 0) {
        const struct LETCoverNode *cn = &pk->cover_root_stub;
        pk->open_evals++;
        const int opens = (cn->c0 != -1)
            ? let_cover_node_may_open(pk, cn, cx, cy, cz, sx, sy, sz, len, mass, maxsoft, node_nsink)
            : (gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
                  node_nsink, cn->cen, cn->half, cn->max_soft, cn->min_soft, cn->aold_min, cn->has_sink,
                  pk->open.rcut, pk->open.rcut2, pk->open.is_first_step) == GRAV_OPEN_NODE);
        if(!opens) return 0;           /* root aggregate does not open -> skip BVH build entirely */
        if(cn->c0 == -1) {pk->last_open_leaf = 0; if(opener_out) {*opener_out = 0;} return 1;} /* single-leaf cover opened */
        const int R = pk->cover_lazy_rank;
        let_build_cover_tree(pk, R, pk->cover_build_balanced);
        if(pk->pack_oom || pk->cover_n <= 0) return 0;
    }
    /* O(1) parent-opener fast test: if the cover leaf that opened the parent source node also
     * opens this child, short-circuit immediately (conservative superset, never under-ships). */
    if(hint_leaf >= 0 && hint_leaf < pk->cover_n && pk->cover[hint_leaf].c0 < 0)
    {
        const struct LETCoverNode *hn = &pk->cover[hint_leaf];
        pk->open_evals++;
        if(gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
               node_nsink, hn->cen, hn->half,
               hn->max_soft, hn->min_soft, hn->aold_min, hn->has_sink,
               pk->open.rcut, pk->open.rcut2, pk->open.is_first_step) == GRAV_OPEN_NODE)
        {
            pk->last_open_leaf = hint_leaf;
            if(opener_out) {*opener_out = hint_leaf;}
            return 1;
        }
    }
    /* Branch-priority hint: cover_build assigns preorder DFS indices so left subtree = [c0, c1)
     * and right subtree = [c1, ...).  Pushing the branch containing last_open_leaf second on the
     * LIFO stack pops it first, preserving every ancestor test while reaching the opening leaf in
     * O(log N).  Restricted to covers whose max depth cannot reach the 64-slot stack guard so
     * branch ordering can never alter whether the depth guard fires. */
    const int hint = (pk->cover_max_depth < 62) ? pk->last_open_leaf : -1;
    struct CoverVisit {int ci, fi;};
    CoverVisit stack[64];
    int sp = 1;
    LETCoverFrontier *frontier = let_active_frontier;
    const LETSourceQuery q = {{cx, cy, cz}, {sx, sy, sz}, len, mass, maxsoft, node_nsink};
    stack[0] = {0, -1};
    if(frontier && (frontier->n != 1 || frontier->nodes[0] != -1) &&
       let_source_query_in_bounds(q, frontier->source)) {
        if(frontier->n < 0) {let_build_cover_frontier(pk, *frontier);}
        if(frontier->nodes[0] != -1) {stack[0].fi = 0;}
    }
    /* Substitute certified decisions in the original DFS. The same first opener
     * matters: the next query may test that leaf before visiting any aggregate. */
    while(sp > 0) {
        const CoverVisit task = stack[--sp];
        const int ci = task.ci;
        const struct LETCoverNode *cn = &pk->cover[ci];
        const int children = (task.fi < 0) ? -1 : frontier->nodes[task.fi];
        if(children == -2) {continue;}
        if(children == -1) {
            pk->open_evals++;
            const int opens = (cn->c0 >= 0)
                ? let_cover_node_may_open(pk, cn, cx, cy, cz, sx, sy, sz, len, mass, maxsoft, node_nsink)
                : (gravtree_open_decision_cell_ch(cx, cy, cz, sx, sy, sz, len, mass, maxsoft,
                     node_nsink, cn->cen, cn->half, cn->max_soft, cn->min_soft, cn->aold_min,
                     cn->has_sink, pk->open.rcut, pk->open.rcut2, pk->open.is_first_step) == GRAV_OPEN_NODE);
            if(!opens) {continue;}
        }
        if(cn->c0 < 0) { pk->last_open_leaf = ci; if(opener_out) {*opener_out = ci;} return 1; } /* a real topleaf opens -> essential */
        if(sp + 2 <= 64) {
            const CoverVisit left = {cn->c0, children};
            const CoverVisit right = {cn->c1, children < 0 ? -1 : children + 1};
            if(hint >= cn->c0 && hint < cn->c1) {stack[sp++] = right; stack[sp++] = left;}
            else {stack[sp++] = left; stack[sp++] = right;}
        }
        else return 1;                            /* preserve the original, conservative depth guard */
    }
    return 0;
}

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
                           hint_leaf, opener_out);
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
static void let_fill_particle_src(int p_idx, moment_particle_src<MyFloat> *src_out)
{
    let_fill_particle_src(p_idx, P, CellP, src_out);
}

static void let_emit_particle_leaf_from_src(int p_idx, const moment_particle_src<MyFloat> *src_in,
                                            int sib_terminator_sentinel, struct LETNodeWire *w)
{
    let_emit_particle_leaf_from_src(p_idx, P[p_idx], src_in, All.Ti_Current, sib_terminator_sentinel, w);
}

static inline int let_wire_classify_leaf(const struct LETNodeWire *w);
static inline void let_wire_write_record(let_wire_writer &wr, const struct LETNodeWire &rec, int kind);

/* Wait-free per-exchange lazy cache of pre-encoded compact single-particle leaf wire records
 * (supports LET_WIRE_KIND_LEAF, LET_WIRE_KIND_LEAF_PLAIN, and LET_WIRE_KIND_LEAF_RT).
 * Active only during the destination pack loop in let_run_exchange() when ample arena room is free;
 * avoids re-evaluating particle_motion_speed_bound / ForceSoftening / RT luminosity across destinations,
 * and lets streaming encoding memcpy compact leaves directly into the wire payload with links patched. */
struct LETLeafCache {
    unsigned char *state;      /* [n]: 0=empty, 1=filling, 2=ready LEAF, 3=non-compact, 4=ready LEAF_PLAIN, 5=ready LEAF_RT */
    unsigned char *wire_bytes; /* [n * slot_stride]: pre-encoded compact leaf wire bytes (sibling/nextnode = LET_WIRE_EXIT) */
    size_t         slot_stride;
    size_t         kind_bytes[LET_WIRE_KIND_COUNT];
    size_t         sib_off[LET_WIRE_KIND_COUNT];
    size_t         next_off[LET_WIRE_KIND_COUNT];
    int            n;
};
static struct LETLeafCache g_let_leaf_cache = {NULL, NULL, 0, {0}, {0}, {0}, 0};

static inline int let_leaf_cache_state_to_kind(unsigned char st)
{
    if(st == 4) {return LET_WIRE_KIND_LEAF_PLAIN;}
    if(st == 5) {return LET_WIRE_KIND_LEAF_RT;}
    if(st == 2) {return LET_WIRE_KIND_LEAF;}
    return 0;
}

static inline unsigned char let_leaf_cache_kind_to_state(int kind)
{
    if(kind == LET_WIRE_KIND_LEAF_PLAIN) {return 4;}
    if(kind == LET_WIRE_KIND_LEAF_RT)    {return 5;}
    if(kind == LET_WIRE_KIND_LEAF)       {return 2;}
    return 3;
}

static inline int let_leaf_cache_store_compact(int p_idx, const struct LETNodeWire *w)
{
    const int kind = let_wire_classify_leaf(w);
    if(let_wire_kind_is_leaf(kind) && g_let_leaf_cache.kind_bytes[kind] > 0 &&
       g_let_leaf_cache.kind_bytes[kind] <= g_let_leaf_cache.slot_stride)
    {
        unsigned char *dst = g_let_leaf_cache.wire_bytes + (size_t) p_idx * g_let_leaf_cache.slot_stride;
        let_wire_writer wr = {dst};
        let_wire_write_record(wr, *w, kind);
        const int exit_val = LET_WIRE_EXIT;
        memcpy(dst + g_let_leaf_cache.sib_off[kind], &exit_val, sizeof(int));
        if(g_let_leaf_cache.next_off[kind] != (size_t) -1)
        {
            memcpy(dst + g_let_leaf_cache.next_off[kind], &exit_val, sizeof(int));
        }
        __atomic_store_n(&g_let_leaf_cache.state[p_idx], let_leaf_cache_kind_to_state(kind), __ATOMIC_RELEASE);
        return 1;
    }
    __atomic_store_n(&g_let_leaf_cache.state[p_idx], (unsigned char) 3, __ATOMIC_RELEASE);
    return 0;
}

static inline void let_leaf_cache_publish(int p_idx, const struct LETNodeWire *w)
{
    if(!g_let_leaf_cache.wire_bytes || p_idx < 0 || p_idx >= g_let_leaf_cache.n) {return;}
    unsigned char expected = 0;
    if(__atomic_compare_exchange_n(&g_let_leaf_cache.state[p_idx], &expected, (unsigned char) 1,
                                   false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
    {
        (void) let_leaf_cache_store_compact(p_idx, w);
    }
}

/* The single-particle leaf, composed from the two halves above (with wait-free lazy compact cache). */
static void let_synthesize_particle_leaf(int p_idx, int sib_terminator_sentinel,
                                          struct LETNodeWire *w)
{
    if(g_let_leaf_cache.wire_bytes && p_idx >= 0 && p_idx < g_let_leaf_cache.n)
    {
        const unsigned char st = __atomic_load_n(&g_let_leaf_cache.state[p_idx], __ATOMIC_ACQUIRE);
        const int ck = let_leaf_cache_state_to_kind(st);
        if(ck > 0)
        {
            const unsigned char *src_bytes = g_let_leaf_cache.wire_bytes + (size_t) p_idx * g_let_leaf_cache.slot_stride;
            let_wire_reader rd = {src_bytes, src_bytes + g_let_leaf_cache.kind_bytes[ck], 0};
            if(let_wire_decode(ck, rd, w, (integertime) All.Ti_Current))
            {
                w->remote_id         = -1 - p_idx;
                w->node.u.d.sibling  = sib_terminator_sentinel;
                w->node.u.d.nextnode = sib_terminator_sentinel;
                return;
            }
        }
        if(st == 0)
        {
            unsigned char expected = 0;
            if(__atomic_compare_exchange_n(&g_let_leaf_cache.state[p_idx], &expected, (unsigned char) 1,
                                           false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            {
                moment_particle_src<MyFloat> src;
                let_fill_particle_src(p_idx, &src);
                let_emit_particle_leaf_from_src(p_idx, &src, LET_WIRE_EXIT, w);
                (void) let_leaf_cache_store_compact(p_idx, w);
                w->node.u.d.sibling  = sib_terminator_sentinel;
                w->node.u.d.nextnode = sib_terminator_sentinel;
                return;
            }
        }
    }
    moment_particle_src<MyFloat> src;
    let_fill_particle_src(p_idx, &src);
    let_emit_particle_leaf_from_src(p_idx, &src, sib_terminator_sentinel, w);
}

/* Emit a single-particle leaf into scratch slot `slot_idx`.  In streaming mode when the pre-encoded
 * compact leaf cache hits (or fills with any compact leaf kind), only the topology fields (remote_id,
 * sibling, nextnode) are written into *w and pk->scratch_cached_p[slot_idx] records p_idx so
 * let_stream_encode_subtree() can memcpy the compact wire bytes directly without copying a full
 * struct LETNodeWire or re-running eligibility checks / let_wire_fields(). */
static inline void let_emit_leaf_to_slot(struct LETPackContext *pk, int p_idx, int sib_terminator_sentinel,
                                         struct LETNodeWire *w, int slot_idx)
{
    if(pk->stream_compact_cache && g_let_leaf_cache.wire_bytes && p_idx >= 0 && p_idx < g_let_leaf_cache.n)
    {
        const unsigned char st = __atomic_load_n(&g_let_leaf_cache.state[p_idx], __ATOMIC_ACQUIRE);
        if(let_leaf_cache_state_to_kind(st) > 0)
        {
            w->remote_id         = -1 - p_idx;
            w->node.u.d.sibling  = sib_terminator_sentinel;
            w->node.u.d.nextnode = sib_terminator_sentinel;
            pk->scratch_cached_p[slot_idx] = p_idx;
            return;
        }
        if(st == 0)
        {
            unsigned char expected = 0;
            if(__atomic_compare_exchange_n(&g_let_leaf_cache.state[p_idx], &expected, (unsigned char) 1,
                                           false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            {
                struct LETNodeWire tmp;
                moment_particle_src<MyFloat> src;
                let_fill_particle_src(p_idx, &src);
                let_emit_particle_leaf_from_src(p_idx, &src, LET_WIRE_EXIT, &tmp);
                if(let_leaf_cache_store_compact(p_idx, &tmp))
                {
                    w->remote_id         = -1 - p_idx;
                    w->node.u.d.sibling  = sib_terminator_sentinel;
                    w->node.u.d.nextnode = sib_terminator_sentinel;
                    pk->scratch_cached_p[slot_idx] = p_idx;
                    return;
                }
                *w = tmp;
                w->node.u.d.sibling  = sib_terminator_sentinel;
                w->node.u.d.nextnode = sib_terminator_sentinel;
                pk->scratch_cached_p[slot_idx] = -1;
                return;
            }
        }
    }
    let_synthesize_particle_leaf(p_idx, sib_terminator_sentinel, w);
    if(pk->stream_compact_cache) {pk->scratch_cached_p[slot_idx] = -1;}
}

#if TREE_LEAF_BUCKET_SIZE > 1
/* Wait-free per-exchange lazy cache of multi-particle leaf bucket aggregates (keyed by head particle).
 * Capped at LET_BUCKET_CACHE_MAX_MEMBERS so arbitrary compile-time TREE_LEAF_BUCKET_SIZE values never
 * bloat cache entries; larger buckets fall through cleanly to on-the-fly emission. */
enum { LET_BUCKET_CACHE_MAX_MEMBERS = 16 };
struct LETBucketCacheEntry {
    int                parent_no;
    int                sib_terminator;
    int                n;
    int                boundary;
    int                members[LET_BUCKET_CACHE_MAX_MEMBERS];
    double             cen[3];
    double             len;
    struct LETNodeWire cand;
};
struct LETBucketCache {
    int                        *slot;      /* [n_part]: -1=empty, -2=filling, >=0=pool index */
    struct LETBucketCacheEntry *pool;      /* [pool_cap] */
    int                         n_part;
    int                         pool_cap;
    int                         pool_used;
};
static struct LETBucketCache g_let_bucket_cache = {NULL, NULL, 0, 0, 0};
#endif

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
    if(pk->member_cap >= LET_BUCKET_MAX_REFIT_MEMBERS) {return 1;}
    moment_particle_src<MyFloat> *ns = (moment_particle_src<MyFloat> *) realloc(
        pk->member_src, (size_t) LET_BUCKET_MAX_REFIT_MEMBERS * sizeof(moment_particle_src<MyFloat>));
    if(!ns) {return 0;}
    pk->member_src = ns;
    int *ni = (int *) realloc(pk->member_idx, (size_t) LET_BUCKET_MAX_REFIT_MEMBERS * sizeof(int));
    if(!ni) {return 0;}
    pk->member_idx = ni;
    pk->member_cap = LET_BUCKET_MAX_REFIT_MEMBERS;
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
static int let_bucket_members_from_suns(const int suns[8], int head, int sib_terminator,
                                        int *slot_out, int *boundary_out, int *members_out)
{
    int slot = -1;
    for(int k = 0; k < 8; k++) {if(suns[k] == head) {slot = k; break;}}
    if(slot < 0) {return 0;}   /* not a direct child of this node */

    int boundary = sib_terminator;
    for(int k = slot + 1; k < 8; k++) {if(suns[k] >= 0) {boundary = suns[k]; break;}}

    int n = 0, p = head;
    while(p != boundary)
    {
        if(p < 0 || p >= All.TreeParticleSlots) {return -1;}  /* a member has to be a particle */
        if(n >= LET_BUCKET_MAX_REFIT_MEMBERS) {return -1;}    /* longer than a leaf can be */
        members_out[n++] = p;
        p = Nextnode[p];
    }
    if(n < 1) {return -1;}
    *slot_out = slot; *boundary_out = boundary;
    return n;
}

static int let_bucket_members(int no, int head, int sib_terminator,
                              int *slot_out, int *boundary_out, int *members_out)
{
    const int psoa = no - All.TreeNodeIndexBase;
    if(psoa < 0 || psoa >= Numnodestree) {return 0;}
    if(gpu_gravity_tree_slabs_are_raw_ipc()) {
        int suns_buf[8];
        if(gpu_tree_read_suns_backup_dev(no, suns_buf) != 0) {return 0;}
        return let_bucket_members_from_suns(suns_buf, head, sib_terminator,
                                            slot_out, boundary_out, members_out);
    }
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->suns_backup) {return 0;}
    return let_bucket_members_from_suns(soa->suns_backup + (long) psoa * 8, head, sib_terminator,
                                        slot_out, boundary_out, members_out);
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
    const double plen = (double) Nodes[no].len;
    const double off  = 0.25 * plen;
    double cen[3];
    cen[0] = (double) Nodes[no].center[0] + ((slot & 1) ? off : -off);
    cen[1] = (double) Nodes[no].center[1] + ((slot & 2) ? off : -off);
    cen[2] = (double) Nodes[no].center[2] + ((slot & 4) ? off : -off);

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
        cen_out[0] = (double) Nodes[no].center[0];
        cen_out[1] = (double) Nodes[no].center[1];
        cen_out[2] = (double) Nodes[no].center[2];
        *len_out   = plen;
    }
}

/* The leaf aggregate's own drift allowance over the tree's life -- the widening a real node gets
 * from let_node_len_over_tree_lifetime, for the same reason (the tree stands while its particles
 * move).  The aggregate's vmax was accumulated from its members' own motion bounds, so it already
 * carries each member's dilation, and the interval is the undilated one, as for a real node. */
static double let_aggregate_len_over_tree_lifetime(const struct LETNodeWire *w, double len)
{
    if(tree_lifetime_dti() <= 0) {return len;}
    return len + TREE_NODE_WIDENING_DELTA((double) w->extnode.vmax, tree_lifetime_drift());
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
#ifdef STELLAR_DILATION_LOCAL_FRAME
    bool all_type4 = (n > 0);
#endif
    for(int m = 0; m < n; m++) {
        moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, pk->member_src[m]);
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(P[pk->member_idx[m]].Type != 4) {all_type4 = false;}
#endif
    }
    Vec3<MyFloat> c = {(MyFloat) cen[0], (MyFloat) cen[1], (MyFloat) cen[2]};
    moment_finalize<MyFloat>(ref, c);

    w->node.center       = c;
    w->node.len          = (MyFloat) len;
    w->node.u.d.bitflags = (1u << BITFLAG_MULTIPLEPARTICLES);
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(all_type4) {w->node.u.d.bitflags |= (1u << BITFLAG_PURE_TYPE4_NODE);}
#endif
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
#ifdef LET_FOREIGN_LEAF_IDS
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
#ifdef LET_FOREIGN_LEAF_IDS
/* Kept apart from the sidecars above, with its own capacity, so the tree's allocate/grow/free paths are
 * untouched: reserved before every install to cover the foreign storage, and never shrunk. */
MyIDType *ForeignLeafID = NULL;
static int ForeignLeafIDCap = 0;
static int let_foreign_leaf_id_ensure_cap(int n, bool *fresh_alloc_out = nullptr)
{
    if(fresh_alloc_out) {*fresh_alloc_out = false;}
    if(n > ForeignLeafIDCap)
    {
        MyIDType *p = (MyIDType *) gpu_tree_alloc_host_built_bytes((size_t) n * sizeof(MyIDType), "tree_foreign_id");
        if(!p) {return 1;}
        if(ForeignLeafID && ForeignLeafIDCap > 0) {
            memcpy(p, ForeignLeafID, (size_t) ForeignLeafIDCap * sizeof(MyIDType));
        }
        const int prev_cap = (ForeignLeafID && ForeignLeafIDCap > 0) ? ForeignLeafIDCap : 0;
        if(n > prev_cap) {
            memset(p + prev_cap, 0, (size_t) (n - prev_cap) * sizeof(MyIDType));
        }
        if(ForeignLeafID) {gpu_tree_free_bytes(ForeignLeafID);}
        ForeignLeafID = p; ForeignLeafIDCap = n;
        if(fresh_alloc_out) {*fresh_alloc_out = true;}
    }
    return 0;
}
static int let_foreign_leaf_id_reserve(int n)
{
    bool fresh_alloc = false;
    if(let_foreign_leaf_id_ensure_cap(n, &fresh_alloc) != 0) {return 1;}
    if(n > 0 && !fresh_alloc) {memset(ForeignLeafID, 0, (size_t) n * sizeof(MyIDType));}
    return 0;
}
/* At shutdown, before Kokkos is finalized. */
void let_foreign_leaf_id_release(void)
{
    if(ForeignLeafID) {gpu_tree_free_bytes(ForeignLeafID);}
    ForeignLeafID = NULL; ForeignLeafIDCap = 0;
}
#endif

static void grow_wire_buf(struct LETPackContext *pk, struct LETNodeWire **buf, int needed, int *capacity)
{
    if(needed > *capacity)
    {
        int new_cap = (*capacity == 0) ? 1024 : *capacity;
        while(new_cap < needed)
        {
            if(new_cap > INT_MAX / 2) {new_cap = needed; break;}
            new_cap *= 2;
        }
        struct LETNodeWire *nb = (struct LETNodeWire *) realloc(*buf, (size_t)new_cap * sizeof(struct LETNodeWire));
        if(!nb)
        {
            if(let_realloc_fail_should_print(pk))
                printf("LET pack: realloc failed (cap=%d, sizeof=%zu, total=%g MB)\n",
                       new_cap, sizeof(struct LETNodeWire),
                       (double)new_cap * sizeof(struct LETNodeWire) / (1024.0*1024.0));
            pk->wire_failed_bytes += (long long)(new_cap - *capacity) * (long long) sizeof(struct LETNodeWire);
            pk->pack_oom = 1;   /* leave the buffer and capacity unchanged; caller bails before any OOB write */
            return;
        }
        *buf = nb;
        let_wire_note_delta(pk, (long long)(new_cap - *capacity) * (long long) sizeof(struct LETNodeWire));
        *capacity = new_cap;
    }
    if(pk->stream_compact_cache && buf == &pk->scratch && needed > pk->scratch_cached_p_cap)
    {
        int new_cap = (pk->scratch_cached_p_cap == 0) ? 1024 : pk->scratch_cached_p_cap;
        const int want = (*capacity > needed) ? *capacity : needed;
        while(new_cap < want)
        {
            if(new_cap > INT_MAX / 2) {new_cap = want; break;}
            new_cap *= 2;
        }
        int *nc = (int *) realloc(pk->scratch_cached_p, (size_t) new_cap * sizeof(int));
        if(!nc)
        {
            /* Optional compact-cache tag array failed to grow while full-record scratch succeeded:
             * do not raise pack_oom; let let_pack_topleaves disable compact-cache tagging and
             * repack the current subtree cleanly through the ordinary full-record path. */
            pk->compact_cache_oom = 1;
            return;
        }
        let_wire_note_delta(pk, (long long)(new_cap - pk->scratch_cached_p_cap) * (long long) sizeof(int));
        pk->scratch_cached_p = nc;
        pk->scratch_cached_p_cap = new_cap;
    }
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
                               struct LETNodeWire **buf, int *count, int *capacity,
                               int *first_wire, int *last_wire, int *next_child, int hint_leaf)
{
    int bidx = -1;
    if(g_let_bucket_cache.slot && child >= 0 && child < g_let_bucket_cache.n_part)
    {
        bidx = __atomic_load_n(&g_let_bucket_cache.slot[child], __ATOMIC_ACQUIRE);
        if(bidx >= 0)
        {
            const struct LETBucketCacheEntry *e = &g_let_bucket_cache.pool[bidx];
            if(e->parent_no == no && e->sib_terminator == sib_terminator)
            {
                int cand_nsink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
                cand_nsink = e->cand.node.N_SINK;
#endif
                const double cand_len_decide = let_aggregate_len_over_tree_lifetime(&e->cand, e->len);
                const int cand_essential = let_node_essential_for_rank(pk, e->cen[0], e->cen[1], e->cen[2],
                        (double) e->cand.node.u.d.s[0], (double) e->cand.node.u.d.s[1], (double) e->cand.node.u.d.s[2],
                        cand_len_decide, (double) e->cand.node.u.d.mass, (double) e->cand.node.maxsoft, cand_nsink,
                        hint_leaf, NULL);
                if(!cand_essential)
                {
                    grow_wire_buf(pk, buf, *count + 1, capacity);
                    if(pk->pack_oom || pk->compact_cache_oom) return -1;
                    *first_wire = *last_wire = (*count)++;
                    (*buf)[*first_wire] = e->cand;
                    if(pk->stream_compact_cache) {pk->scratch_cached_p[*first_wire] = -1;}
                }
                else
                {
                    grow_wire_buf(pk, buf, *count + e->n, capacity);
                    if(pk->pack_oom || pk->compact_cache_oom) return -1;
                    *first_wire = *count;
                    for(int m = 0; m < e->n; m++)
                    {
                        const int wi = (*count)++;
                        let_emit_leaf_to_slot(pk, e->members[m], LET_WIRE_EXIT, &(*buf)[wi], wi);
                        if(m > 0) {(*buf)[wi - 1].node.u.d.sibling = wi;}
                        *last_wire = wi;
                    }
                }
                *next_child = e->boundary;
                return 1;
            }
        }
    }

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

    /* Gather each member ONCE.  The same copies serve whichever way the decision goes, so no
     * member is ever gathered twice. */
    for(int m = 0; m < n; m++) {let_fill_particle_src(pk->member_idx[m], &pk->member_src[m]);}

    double cen[3], len;
    let_bucket_cube(no, slot, pk->member_idx, n, cen, &len);

    struct LETNodeWire cand;
    let_build_bucket_aggregate(pk, n, child, cen, len, &cand);

    /* Publish into the wait-free bucket cache so later destinations skip member gathering & aggregation. */
    if(g_let_bucket_cache.slot && bidx == -1 && child >= 0 && child < g_let_bucket_cache.n_part
       && n <= LET_BUCKET_CACHE_MAX_MEMBERS
       && __atomic_load_n(&g_let_bucket_cache.pool_used, __ATOMIC_RELAXED) < g_let_bucket_cache.pool_cap)
    {
        int expected = -1;
        if(__atomic_compare_exchange_n(&g_let_bucket_cache.slot[child], &expected, -2,
                                       false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
        {
            int pidx = __atomic_load_n(&g_let_bucket_cache.pool_used, __ATOMIC_RELAXED);
            int reserved = 0;
            while(pidx >= 0 && pidx < g_let_bucket_cache.pool_cap)
            {
                if(__atomic_compare_exchange_n(&g_let_bucket_cache.pool_used, &pidx, pidx + 1,
                                               true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                {
                    reserved = 1;
                    break;
                }
            }
            if(reserved)
            {
                struct LETBucketCacheEntry *e = &g_let_bucket_cache.pool[pidx];
                e->parent_no = no; e->sib_terminator = sib_terminator;
                e->n = n; e->boundary = boundary;
                for(int m = 0; m < n; m++) {e->members[m] = pk->member_idx[m];}
                e->cen[0] = cen[0]; e->cen[1] = cen[1]; e->cen[2] = cen[2];
                e->len = len;
                e->cand = cand;
                __atomic_store_n(&g_let_bucket_cache.slot[child], pidx, __ATOMIC_RELEASE);
            }
            else
            {
                __atomic_store_n(&g_let_bucket_cache.slot[child], -1, __ATOMIC_RELEASE);
            }
        }
    }

    int cand_nsink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
    cand_nsink = cand.node.N_SINK;
#endif
    /* Decided on exactly the geometry the wire carries, so a receiver applying this same predicate
     * to what it was sent cannot open, within this exchange, what was closed here.  Later motion
     * still can, which is what the truncated-aggregate tag and its repair path are for. */
    const double cand_len_decide = let_aggregate_len_over_tree_lifetime(&cand, len);
    const int cand_essential = let_node_essential_for_rank(pk, cen[0], cen[1], cen[2],
            (double) cand.node.u.d.s[0], (double) cand.node.u.d.s[1], (double) cand.node.u.d.s[2],
            cand_len_decide, (double) cand.node.u.d.mass, (double) cand.node.maxsoft, cand_nsink,
            hint_leaf, NULL);

    if(!cand_essential)
    {
        /* No target on the receiving rank opens this leaf: it ships whole, as one multipole. */
        grow_wire_buf(pk, buf, *count + 1, capacity);
        if(pk->pack_oom || pk->compact_cache_oom) return -1;
        *first_wire = *last_wire = (*count)++;
        (*buf)[*first_wire] = cand;
        if(pk->stream_compact_cache) {pk->scratch_cached_p[*first_wire] = -1;}
    }
    else
    {
        /* Some target opens it: the members ship individually, exactly as they always have,
         * emitted from the copies already gathered. */
        grow_wire_buf(pk, buf, *count + n, capacity);
        if(pk->pack_oom || pk->compact_cache_oom) return -1;
        *first_wire = *count;
        for(int m = 0; m < n; m++)
        {
            const int wi = (*count)++;
            let_emit_particle_leaf_from_src(pk->member_idx[m], &pk->member_src[m],
                                            LET_WIRE_EXIT, &(*buf)[wi]);
            let_leaf_cache_publish(pk->member_idx[m], &(*buf)[wi]);
            if(pk->stream_compact_cache) {pk->scratch_cached_p[wi] = -1;}
            if(m > 0) {(*buf)[wi - 1].node.u.d.sibling = wi;}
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
    while(new_cap < needed)
    {
        if(new_cap > INT_MAX / 2) {new_cap = needed; break;}
        new_cap *= 2;
    }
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
    let_wire_note_delta(pk, (long long)(new_cap - *capacity) * (long long) sizeof(struct LETSubtreeHeader));
    *capacity = new_cap;
}

static void pack_recurse(struct LETPackContext *pk, int no, int sib_terminator,
                          int subtree_root_topleaf_no,  /* unused; kept for future per-subtree edge encoding */
                          struct LETNodeWire **buf, int *count, int *capacity, int hint_leaf)
{
    const int particle_slots = All.TreeParticleSlots;
    const int node_base = All.TreeNodeIndexBase;
    const int node_limit = node_base + MaxNodes;
    /* Bounds: must be a local internal node */
    if(no < node_base || no >= node_limit) return;
    if(Nodes[no].N_part <= 0 && Nodes[no].u.d.mass <= 0) return;

    /* Always ship the node (parent expects it).  Single-particle source-tree nodes have nothing
     * underneath to open and are always emitted as real leaves, so evaluate essentiality only
     * for multi-particle internal nodes below. */
    grow_wire_buf(pk, buf, *count + 1, capacity);
    if(pk->pack_oom || pk->compact_cache_oom) return;   /* realloc failed: bail before the OOB write */
    int my_idx = (*count)++;
    if(pk->stream_compact_cache) {pk->scratch_cached_p[my_idx] = -1;}
    struct LETNodeWire *w = &(*buf)[my_idx];
    w->remote_id = no;
    w->leaf_tag = LET_LEAF_TAG_NODE; w->leaf_type = 0; w->leaf_ags_zeta = 0; w->leaf_force_softening = 0; w->_pad1 = 0;  /* default: node */
#ifdef LET_FOREIGN_LEAF_IDS
    w->leaf_id = 0;
#endif
    w->node = Nodes[no];     /* full struct copy including all #ifdef payloads */
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(!(w->node.u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) &&
       NODE_TYPE_PRESENCE(w->node.u.d.bitflags) == (1u << 4)) {
        w->node.u.d.bitflags |= (1u << BITFLAG_PURE_TYPE4_NODE);
    }
#endif
    /* The per-node type-presence bits mean "present and owned by the rank that holds this node",
     * so they must not travel: on the receiver this node describes somebody else's particles, and
     * the receiver's walks only ever look for its own.  Cleared here rather than on arrival so a
     * foreign node can never be seen carrying them.  (The synthesized-leaf builders below assign
     * their bitflags outright and so carry none already.) */
    w->node.u.d.bitflags &= ~BITFLAG_TYPEPRESENT_MASK;
    w->extnode = Extnodes[no];
    const int source_nextnode = w->node.u.d.nextnode;
    /* Edge pointers default to the subtree-exit marker; EMIT overwrites sibling with a
     * wire index (or an encoded terminator resolved by RELABEL) and nextnode with the
     * first shipped child's wire index when this node is opened-into. */
    w->node.u.d.sibling = LET_WIRE_EXIT;
    w->node.u.d.nextnode = LET_WIRE_EXIT;
    w->node.u.d.father = -1;  /* foreign nodes have no local father */

    /* Single-particle leaf in source tree: bitflag=0 means walk would skip
     * to nextnode (a particle).  We can't ship the particle, so override
     * bitflag to MULTIPLEPARTICLES so receiver uses our multipole.  Exact
     * for single particle.
     *
     * Decided BEFORE the essentiality prune below, because what the tag records is whether the
     * node can be descended, which is a property of the node, not of whether the sender expected
     * anyone to descend it.  A node holding one particle has nothing underneath to resolve and its
     * multipole IS that particle, so it is a real leaf whether or not it was found essential.
     * Tagging a pruned one TRUNCATED instead would put an exactly-representable node in the class
     * that means "the import is short", and would ship it without the leaf identity the receiver
     * restores -- so the same particle would be softened and AGS-symmetrized differently depending
     * on which side of the prune it fell. */
    if(!(w->node.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)))
    {
        /* This single-particle source-tree node is shipped as a multipole, so the receiver
         * must consume it as a real foreign leaf.  Recover the underlying particle from the
         * saved source nextnode and tag the wire with the same leaf identity as the
         * synthesized-leaf path.  Hard-check the child is a real particle (p < TreeParticleSlots); if not, the
         * tree is malformed -- ship it as a truncated aggregate so the receiver treats it as
         * terminal and surfaces it, rather than mis-routing a non-particle as a leaf. */
        const int p = source_nextnode;
        if(p >= 0 && p < particle_slots)
        {
            w->leaf_tag = LET_LEAF_TAG_REAL_LEAF;
            let_fill_leaf_identity(P[p], (MyFloat) ForceSoftening_KernelRadius(p), w);
        }
        else
        {
            /* A one-particle node whose child is not a particle is a malformed local tree, not an
             * import question: no tag the receiver could carry would render it meaningful, and the
             * receiver would only be re-deriving what the sender already knows.  Count it and let
             * the collective check at the end of the exchange stop every rank together, which is
             * how this file already handles the other tree-corruption case. */
            printf("LET pack: single-particle node %d has non-particle nextnode %d (rank %d); the local tree "
                   "is malformed -- the exchange stops once every rank has packed.\n", no, p, ThisTask);
            fflush(stdout);
            pk->malformed_singleton++;
            if(pk->malformed_singleton_first < 0) {pk->malformed_singleton_first = no;}
            w->leaf_tag = LET_LEAF_TAG_UNSHIPPABLE_SUBTREE;   /* not a real leaf, and not descendable */
        }
        w->node.u.d.bitflags |= (1u << BITFLAG_MULTIPLEPARTICLES);
        return;  /* no children to recurse into */
    }

    /* Multi-particle node: check essential-for-R to decide whether to recurse into children or
     * stop here as a truncated multipole. */
    const LETSourceQuery q = let_source_node_query(w->node, w->extnode);
    int my_opener = -1;
    const int is_essential = let_node_essential_for_rank(pk, q.cen[0], q.cen[1], q.cen[2], q.com[0], q.com[1], q.com[2],
                                                         q.len, q.mass, q.soft, q.n_sink, hint_leaf, &my_opener);

    if(!is_essential)
    {
        /* Multipole-only: no target in the receiver's cover opens this node under the predicate we
         * evaluated, so its children are not shipped.  Tag it TRUNCATED so the receiver can tell a
         * node it may descend from one it may not -- if a later walk there does open it, the import
         * is incomplete and the walk must say so rather than quietly accept the multipole. */
        w->leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
        return;
    }

    LETCoverFrontier child_frontier;
    LETCoverFrontier *active = let_active_frontier;
    if(!active || !let_source_query_in_bounds(q, active->source)) {
        let_init_cover_frontier(child_frontier, q);
        active = &child_frontier;
    }
    const LETCoverFrontierScope frontier_scope(active);

    /* Multi-particle internal node: enumerate children via nextnode/sibling chain.
     * For each child:
     *   - particle (< TreeParticleSlots): synthesize a leaf wire
     *   - internal node: recurse
     *   - pseudo (>= TreeNodeIndexBase+MaxNodes+MaxForeignNodes): skip (R has its own access via S->R LET pack)
     *   - foreign (in [TreeNodeIndexBase+MaxNodes, +MaxForeignNodes)): shouldn't appear during pack (we run before unpack)
     *
     * After processing all children, link them into a sibling chain in the WIRE buffer
     * by setting our nextnode to first-child wire-idx, and each child's sibling to
     * next-child wire-idx (last child's sibling = sentinel = "exit subtree"). */
    int first_child_wire_idx = -1;
    int last_child_wire_idx = -1;
    int child = source_nextnode;
    while(child != sib_terminator && child >= 0)
    {
        int next_child;
        int child_wire_idx = -1;
#if TREE_LEAF_BUCKET_SIZE > 1
        /* A multi-particle leaf emits several wires at once; the level then continues from the
         * last of them rather than the first. */
        int batch_last_wire_idx = -1;
#endif

        if(child < particle_slots)
        {
#if TREE_LEAF_BUCKET_SIZE > 1
            int grp_first = -1, grp_last = -1;
            const int grp = let_emit_leaf_group(pk, no, child, sib_terminator, buf, count, capacity,
                                                &grp_first, &grp_last, &next_child, my_opener);
            if(grp < 0) {return;}
            if(grp > 0) {child_wire_idx = grp_first; batch_last_wire_idx = grp_last;}
            else
#endif
            {
                /* Particle leaf -- synthesize */
                grow_wire_buf(pk, buf, *count + 1, capacity);
                if(pk->pack_oom || pk->compact_cache_oom) return;   /* realloc failed: bail before the OOB write */
                child_wire_idx = (*count)++;
                let_emit_leaf_to_slot(pk, child, LET_WIRE_EXIT, &(*buf)[child_wire_idx], child_wire_idx);
                next_child = Nextnode[child];  /* particle's next walk target */
            }
        }
        else if(child < node_base)
        {
            /* Between the particle slots and the node index base lies no valid object: the tree is
             * malformed.  Stop before Nodes[child] is read at a negative offset. */
            printf("LET pack FATAL: child index %d falls between the particle slots (%d) and the node index base (%d) (rank %d).\n",
                   child, All.TreeParticleSlots, All.TreeNodeIndexBase, ThisTask); fflush(stdout); endrun(90001024);
            pk->pack_oom = 1;   /* endrun is a soft stop that returns: raise the pack-failure flag
                                   * the callers already test, so no truncated subtree is shipped */
            return;
        }
        else if(child < node_limit)
        {
            /* Local internal node -- skip if emptied by zero-churn merge compaction, else recurse */
            int child_sib = Nodes[child].u.d.sibling;
            if(Nodes[child].N_part <= 0 && Nodes[child].u.d.mass <= 0)
            {
                child_wire_idx = -1;
            }
            else
            {
                child_wire_idx = *count;
                pack_recurse(pk, child, child_sib, subtree_root_topleaf_no, buf, count, capacity, my_opener);
                if(pk->pack_oom || pk->compact_cache_oom) return;   /* recursion hit a realloc OOM: bail */
                /* If pack_recurse added zero entries (skipped), child_wire_idx == old count;
                 * we need to detect that and not link. */
                if(*count == child_wire_idx) child_wire_idx = -1;  /* nothing added */
            }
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
            next_child = Nextnode[particle_slots + (child - node_base - MaxNodes - MaxForeignNodes)];
            child_wire_idx = -1;
        }

        /* Link this child into the sibling chain */
        if(child_wire_idx >= 0)
        {
            if(first_child_wire_idx < 0) first_child_wire_idx = child_wire_idx;
            if(last_child_wire_idx >= 0)
            {
                /* Update prior-last child's sibling to point to this child's wire idx
                 * (we'll convert wire idx -> remote_id in a moment) */
                (*buf)[last_child_wire_idx].node.u.d.sibling = child_wire_idx;
            }
            last_child_wire_idx = child_wire_idx;
#if TREE_LEAF_BUCKET_SIZE > 1
            if(batch_last_wire_idx >= 0) {last_child_wire_idx = batch_last_wire_idx;}
#endif
        }

        child = next_child;
    }

    /* Set our nextnode to first child (or sentinel if no children shipped) */
    /* (re-fetch &(*buf)[my_idx] -- realloc inside grow_wire_buf may have moved) */
    if(first_child_wire_idx >= 0)
    {
        (*buf)[my_idx].node.u.d.nextnode = first_child_wire_idx;
        if(last_child_wire_idx >= 0)
        {
            /* Preorder exit resolution: when the child loop reached sib_terminator (or a negative
             * GADGET terminator), this level's continuation in the emitted preorder wire graph is
             * *count (the next shipped wire index after this subtree, mapped to LET_WIRE_EXIT by
             * let_relabel_subtree if *count == hi_w).  Only on a premature negative break when
             * sib_terminator >= 0 do we emit the encoded sentinel so let_relabel_subtree's full map
             * preserves exact malformed-tree diagnostics (endrun 90000071/72/73/76). */
            if(child == sib_terminator || sib_terminator < 0)
                (*buf)[last_child_wire_idx].node.u.d.sibling =
                    (sib_terminator < 0) ? LET_WIRE_EXIT : (*count);
            else
                (*buf)[last_child_wire_idx].node.u.d.sibling = LET_EDGE_SENTINEL_ENCODE(sib_terminator);
        }
    }
    else
    {
        /* No children shipped (every child was a pseudo/foreign slot this pack skips), so nextnode
         * stays LET_WIRE_EXIT and there is nothing to descend into.  Same terminal status as the
         * pruned case above, reached by a different route -- tag it the same way.  Re-fetch by index:
         * grow_wire_buf may have moved the buffer during the child recursion. */
        (*buf)[my_idx].leaf_tag = LET_LEAF_TAG_UNSHIPPABLE_SUBTREE;
    }
}

/* ----------------------------------------------------------------------
 * Wire-space terminator resolution (pack side).
 *
 * EMIT links consecutive shipped children by their wire index directly; the
 * only deferred links are the "last child of a level" sibling terminators,
 * emitted as LET_EDGE_SENTINEL_ENCODE(sender_continuation) because the
 * continuation's wire index is not known yet.  Once a topleaf subtree is fully
 * emitted, RELABEL resolves every encoded terminator to a WIRE index (via a
 * per-subtree sender->wire map that INCLUDES synthesized particle leaves, keyed
 * by particle index) or the single LET_WIRE_EXIT sentinel.  The receiver then
 * never reconstructs sender topology: install rebases wire -> slot_base+wire and
 * maps LET_WIRE_EXIT -> the local topleaf's continuation.
 * ---------------------------------------------------------------------- */
static inline bool let_kw_less(const struct let_kw &a, const struct let_kw &b) {return a.key < b.key;}

/* Resolve a sender continuation index `x` to a subtree-local wire index or
 * LET_WIRE_EXIT, mirroring the pack walk's skip of unshipped pseudo/foreign
 * nodes.  A missing in-subtree internal/particle continuation is a hard error
 * (loud + graceful stop): silently skipping it is exactly the class of graph
 * truncation this rewrite removes.  map is sorted by key over [lo_w,hi_w). */
static int let_resolve_continuation(int x, int topleaf_term,
                                    const struct let_kw *map, int map_n, int lo_w, int hi_w)
{
    int bound = (hi_w - lo_w) + NTopleaves + 16, guard = 0;
    while(++guard < bound)
    {
        if(x < 0 || x == topleaf_term) return LET_WIRE_EXIT;          /* the true subtree exit */
        struct let_kw probe; probe.key = x; probe.wire = 0;
        const struct let_kw *hit = std::lower_bound(map, map + map_n, probe, let_kw_less);
        if(hit != map + map_n && hit->key == x) return hit->wire;     /* shipped -> wire (incl synth leaf) */
        /* x is a non-shipped continuation; classify by EXPLICIT range (this is topology-repair
         * code -- an unclassifiable positive index must abort, never index Nodes[] blindly). */
        if(x >= 0 && x < All.TreeParticleSlots)
        {
            printf("LET pack FATAL: particle %d referenced as a sibling continuation but not shipped "
                   "and not the subtree terminator (rank %d).\n", x, ThisTask); fflush(stdout); endrun(90000072);
            return LET_WIRE_EXIT;
        }
        else if(x >= All.TreeNodeIndexBase && x < All.TreeNodeIndexBase + MaxNodes)
        {
            printf("LET pack FATAL: in-subtree internal node %d not shipped but referenced as a "
                   "sibling continuation (rank %d).\n", x, ThisTask); fflush(stdout); endrun(90000071);
            return LET_WIRE_EXIT;
        }
        else if(x >= All.TreeNodeIndexBase + MaxNodes && x < All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes)
            x = Nodes[x].u.d.sibling;                                 /* foreign: skip as the walk does */
        else if(x >= All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes)
            x = Nextnode[All.TreeParticleSlots + (x - All.TreeNodeIndexBase - MaxNodes - MaxForeignNodes)];             /* pseudo: skip as the walk does */
        else
        {
            printf("LET pack FATAL: unclassifiable continuation index %d (rank %d).\n",
                   x, ThisTask); fflush(stdout); endrun(90000076);
            return LET_WIRE_EXIT;
        }
    }
    printf("LET pack FATAL: resolve_continuation guard exceeded (rank %d).\n", ThisTask);
    fflush(stdout); endrun(90000073);
    return LET_WIRE_EXIT;
}

/* RELABEL a just-emitted topleaf subtree [lo_w,hi_w): convert preorder rightmost-spine
 * exits (sibling == hi_w) to LET_WIRE_EXIT in one O(n) pass.  Only if a malformed-tree
 * encoded sentinel is present do we allocate and sort the fallback key->wire map. */
static int let_relabel_subtree(struct LETPackContext *pk, struct LETNodeWire *buf, int lo_w, int hi_w,
                               int topleaf_term)
{
    int has_encoded = 0;
    for(int w = lo_w; w < hi_w; w++)
    {
        const int sib = buf[w].node.u.d.sibling;
        if(sib == hi_w) {buf[w].node.u.d.sibling = LET_WIRE_EXIT;}
        else if(LET_EDGE_SENTINEL_IS_ENCODED(sib)) {has_encoded = 1;}
    }
    if(!has_encoded) {return 0;}
    const int n = hi_w - lo_w;
    if(pk->relabel_map_cap < n)
    {
        int new_cap = (pk->relabel_map_cap > 0) ? pk->relabel_map_cap : 1024;
        while(new_cap < n) {new_cap = (new_cap <= INT_MAX / 2) ? (new_cap * 2) : n;}
        struct let_kw *nm = (struct let_kw *) realloc(pk->relabel_map, (size_t) new_cap * sizeof(struct let_kw));
        if(!nm)
        {
            pk->wire_failed_bytes += (long long)(new_cap - pk->relabel_map_cap) * (long long) sizeof(struct let_kw);
            pk->pack_oom = 1;
            return -1;
        }
        let_wire_note_delta(pk, (long long)(new_cap - pk->relabel_map_cap) * (long long) sizeof(struct let_kw));
        pk->relabel_map = nm;
        pk->relabel_map_cap = new_cap;
    }
    struct let_kw *map_scratch = pk->relabel_map;
    for(int i = 0; i < n; i++)
    {
        int rid = buf[lo_w + i].remote_id;
        map_scratch[i].key  = (rid < 0) ? (-1 - rid) : rid;   /* synth leaf -> particle index; node -> node index */
        map_scratch[i].wire = lo_w + i;
    }
    std::sort(map_scratch, map_scratch + n, let_kw_less);
    for(int w = lo_w; w < hi_w; w++)
    {
        int sib = buf[w].node.u.d.sibling;
        if(LET_EDGE_SENTINEL_IS_ENCODED(sib))
            buf[w].node.u.d.sibling =
                let_resolve_continuation(LET_EDGE_SENTINEL_DECODE(sib), topleaf_term, map_scratch, n, lo_w, hi_w);
        /* nextnode is never encoded: it is either a plain first-child wire index or LET_WIRE_EXIT. */
    }
    return 0;
}

/* ----------------------------------------------------------------------
 * The wire codec.
 *
 * A destination's import is packed and relabelled into full records as above; each record is then
 * encoded into a compact byte stream -- one kind byte per record, then the records back to back --
 * and the receiver decodes it into the same full record before installing.  Two kinds:
 *   FULL -- every field some reader of an imported node uses.  The fields no reader of an imported
 *           node ever touches are not sent, and are installed as fixed values (let_wire_decode).
 *   LEAF -- a single-particle leaf, without what such a leaf's own values determine: its centre of
 *           mass (from its position and mass), its zero size, count, flags and build time, and the
 *           sink fields of a particle that is not a sink.
 * A leaf is sent as LEAF only when decoding the LEAF form gives exactly what decoding the FULL form
 * gives, bit for bit, so the receiver installs the same node either way.  Encoder and decoder share
 * one field list.  Records are read and written with memcpy only: a record's place in the stream
 * carries no alignment.
 *
 * Every field below is listed under the same #if as its declaration in struct NODE / extNODE.  A
 * new NODE or extNODE field that a walk, the drift or the GPU prediction reads on an imported node
 * must be added here, or it arrives as zero.
 * ---------------------------------------------------------------------- */
/* Wire field list, record sizer, decoder, and link resolver live in let_wire_codec.h so the host
 * and device LET installers share one single source of truth. */



/* The encoded streams travel in whole units of this many bytes: large enough that an int count of them
 * spans any one exchange, small enough that the zero padding at the end of a stream does not matter. */
#ifndef LET_WIRE_UNIT_BYTES
#define LET_WIRE_UNIT_BYTES 64
#endif

/* A shipped record travels as LEAF / LEAF_PLAIN / LEAF_RT when it is a single-particle leaf
 * whose left-out fields hold exactly the values its receiver will restore -- routed through
 * let_wire_classify_leaf_ex() in let_wire_codec.h (shared SSOT with gpu_let_pack.cc). */
static inline int let_wire_classify_leaf(const struct LETNodeWire *w)
{
    Vec3<MyFloat> raw_v = {(MyFloat) 0, (MyFloat) 0, (MyFloat) 0};
    int has_raw_v = 0;
#ifdef RT_USE_GRAVTREE
    if(w->remote_id < 0 && w->leaf_tag == LET_LEAF_TAG_REAL_LEAF)
    {
        const int p = -1 - w->remote_id;
        if(p >= 0 && p < NumPart)
        {
            raw_v = Vec3<MyFloat>{(MyFloat) P[p].Vel[0], (MyFloat) P[p].Vel[1], (MyFloat) P[p].Vel[2]};
            has_raw_v = 1;
        }
    }
#endif
    return let_wire_classify_leaf_ex(w, (integertime) All.Ti_Current, raw_v, has_raw_v);
}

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

static inline void let_wire_tally_leaf(struct LETPackContext *pk, int kind)
{
    if(kind == LET_WIRE_KIND_LEAF_PLAIN) {pk->leaves_plain++;}
    else if(kind == LET_WIRE_KIND_LEAF_RT) {pk->leaves_rt++;}
    else if(kind == LET_WIRE_KIND_LEAF) {pk->leaves_compact++;}
    else {pk->leaves_full++;}
}

static inline struct let_wire_kind_sizes let_wire_build_kind_sizes(void)
{
    struct let_wire_kind_sizes ks = {};
    for(int k = LET_WIRE_KIND_FULL; k < LET_WIRE_KIND_COUNT; k++)
    {
        ks.bytes[k] = (int) let_wire_record_bytes(k);
    }
    return ks;
}

/* Encode the n full records of one destination into a newly allocated stream: n kind bytes, then the
 * records, zero-padded to whole units.  The kinds are decided first, so the stream is allocated once at
 * its exact size and written in place.  Returns the number of units, or -1 if the stream could not be
 * had (the pack is then flagged as failed and nothing is shipped). */
static long long let_wire_encode_destination(struct LETPackContext *pk, const struct LETNodeWire *full, int n,
                                             unsigned char **out)
{
    *out = NULL;
    if(n <= 0) {return 0;}
    if(pk->wire_kinds_cap < (size_t) n)
    {
        unsigned char *nk = (unsigned char *) realloc(pk->wire_kinds, (size_t) n);
        if(!nk)
        {
            if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire kind buffer realloc failed (%d records)\n", n);}
            pk->wire_failed_bytes += (long long)(n - (long long) pk->wire_kinds_cap);
            pk->pack_oom = 1;
            return -1;
        }
        let_wire_note_delta(pk, (long long)(n - (long long) pk->wire_kinds_cap));
        pk->wire_kinds = nk; pk->wire_kinds_cap = (size_t) n;
    }
    const struct let_wire_kind_sizes ks = let_wire_build_kind_sizes();
    size_t bytes = (size_t) n;
    for(int j = 0; j < n; j++)
    {
        const struct LETNodeWire *w = &full[j];
        /* The fields left out are read only behind the kicked bit; a shipped record carrying it would make
         * that omission wrong, so it is refused, every time, not assumed. */
        if(w->node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED))
        {
            pk->kicked_records++;
            if(pk->kicked_records_first < 0 || w->remote_id < pk->kicked_records_first) {pk->kicked_records_first = w->remote_id;}
        }
        const int kind = let_wire_classify_leaf(w);
        if(w->leaf_tag == LET_LEAF_TAG_REAL_LEAF) {let_wire_tally_leaf(pk, kind);}
        pk->wire_kinds[j] = (unsigned char) kind;
        bytes += (size_t) ks.bytes[kind];
    }

    const size_t units = (bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
    if(units > (size_t) INT_MAX)
    {
        printf("LET pack: rank %d's import for one destination encodes to %g GB, beyond what one exchange can carry.\n",
               ThisTask, (double) bytes / 1e9);
        pk->pack_oom = 1;
        return -1;
    }
    unsigned char *buf = (unsigned char *) malloc(units * LET_WIRE_UNIT_BYTES);
    if(!buf)
    {
        if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire stream malloc failed (%g MB)\n", (double)(units * LET_WIRE_UNIT_BYTES) / (1024.0 * 1024.0));}
        pk->wire_failed_bytes += (long long)(units * LET_WIRE_UNIT_BYTES);
        pk->pack_oom = 1;
        return -1;
    }
    memcpy(buf, pk->wire_kinds, (size_t) n);
    let_wire_writer wr = {buf + n};
    for(int j = 0; j < n; j++) {let_wire_write_record(wr, full[j], (int) pk->wire_kinds[j]);}
    memset(wr.p, 0, (size_t)(buf + units * LET_WIRE_UNIT_BYTES - wr.p));
    let_wire_note_delta(pk, (long long)(units * LET_WIRE_UNIT_BYTES));
    *out = buf;
    return (long long) units;
}

/* Streaming per-topleaf wire encoder: encodes each relabeled topleaf subtree immediately while its
 * full records are hot in L2/L3 cache into per-worker kind and payload buffers, keeping pk->scratch
 * sized to a single topleaf instead of an entire destination.  Produces the exact same wire format
 * as let_wire_encode_destination(). */
struct let_stream_encoder {
    int    total_records;
    size_t payload_bytes;
    size_t kind_bytes[LET_WIRE_KIND_COUNT];
    size_t sib_off[LET_WIRE_KIND_COUNT];
    size_t next_off[LET_WIRE_KIND_COUNT];
};

static inline void let_stream_encoder_init(struct let_stream_encoder *enc)
{
    enc->total_records = 0;
    enc->payload_bytes = 0;
    for(int k = 0; k < LET_WIRE_KIND_COUNT; k++)
    {
        enc->kind_bytes[k] = 0;
        enc->sib_off[k]    = (size_t) -1;
        enc->next_off[k]   = (size_t) -1;
    }
    for(int k = LET_WIRE_KIND_FULL; k < LET_WIRE_KIND_COUNT; k++)
    {
        enc->kind_bytes[k] = let_wire_record_bytes(k);
        let_wire_kind_link_offsets(k, &enc->sib_off[k], &enc->next_off[k]);
    }
}

static int let_stream_encode_subtree(struct LETPackContext *pk, struct let_stream_encoder *enc,
                                     struct LETNodeWire *sub, int sub_n)
{
    if(sub_n <= 0) {return 0;}
    if((long long) enc->total_records + (long long) sub_n > (long long) INT_MAX)
    {
        pk->pack_oom = 1;
        return -1;
    }
    const int base = enc->total_records;
    const size_t need_kinds = (size_t) base + (size_t) sub_n;
    if(pk->wire_kinds_cap < need_kinds)
    {
        size_t new_cap = pk->wire_kinds_cap ? pk->wire_kinds_cap : 4096;
        while(new_cap < need_kinds) {new_cap = (new_cap <= SIZE_MAX / 2) ? (new_cap * 2) : need_kinds;}
        unsigned char *nk = (unsigned char *) realloc(pk->wire_kinds, new_cap);
        if(!nk)
        {
            if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire kind buffer realloc failed (%zu records)\n", need_kinds);}
            pk->wire_failed_bytes += (long long)(new_cap - pk->wire_kinds_cap);
            pk->pack_oom = 1;
            return -1;
        }
        let_wire_note_delta(pk, (long long)(new_cap - pk->wire_kinds_cap));
        pk->wire_kinds = nk; pk->wire_kinds_cap = new_cap;
    }
    const int *cached_p_arr = (pk->stream_compact_cache && pk->scratch_cached_p) ? pk->scratch_cached_p : NULL;
    /* Pass 1 (L2-hot): rebase wire links, classify kinds, and compute exact payload byte count. */
    size_t sub_pay_bytes = 0;
    for(int j = 0; j < sub_n; j++)
    {
        struct LETNodeWire *w = &sub[j];
        if(w->node.u.d.sibling  >= 0) {w->node.u.d.sibling  += base;}
        if(w->node.u.d.nextnode >= 0) {w->node.u.d.nextnode += base;}
        if(cached_p_arr && cached_p_arr[j] >= 0)
        {
            const int ck = let_leaf_cache_state_to_kind(
                __atomic_load_n(&g_let_leaf_cache.state[cached_p_arr[j]], __ATOMIC_ACQUIRE));
            let_wire_tally_leaf(pk, ck);
            pk->wire_kinds[(size_t) base + (size_t) j] = (unsigned char) ck;
            sub_pay_bytes += enc->kind_bytes[ck];
            continue;
        }
        if(w->node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED))
        {
            pk->kicked_records++;
            if(pk->kicked_records_first < 0 || w->remote_id < pk->kicked_records_first) {pk->kicked_records_first = w->remote_id;}
        }
        const int kind = let_wire_classify_leaf(w);
        if(w->leaf_tag == LET_LEAF_TAG_REAL_LEAF) {let_wire_tally_leaf(pk, kind);}
        pk->wire_kinds[(size_t) base + (size_t) j] = (unsigned char) kind;
        sub_pay_bytes += enc->kind_bytes[kind];
    }
    if(enc->payload_bytes > SIZE_MAX - sub_pay_bytes) {pk->pack_oom = 1; return -1;}
    const size_t new_pay_bytes = enc->payload_bytes + sub_pay_bytes;
    if(need_kinds > SIZE_MAX - new_pay_bytes || need_kinds + new_pay_bytes > SIZE_MAX - LET_WIRE_UNIT_BYTES)
        {pk->pack_oom = 1; return -1;}
    if(pk->wire_payload_cap < new_pay_bytes)
    {
        size_t new_cap = pk->wire_payload_cap ? pk->wire_payload_cap : 65536;
        while(new_cap < new_pay_bytes) {new_cap = (new_cap <= SIZE_MAX / 2) ? (new_cap * 2) : new_pay_bytes;}
        unsigned char *np = (unsigned char *) realloc(pk->wire_payload, new_cap);
        if(!np)
        {
            if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire payload buffer realloc failed (%g MB)\n", (double) new_cap / (1024.0 * 1024.0));}
            pk->wire_failed_bytes += (long long)(new_cap - pk->wire_payload_cap);
            pk->pack_oom = 1;
            return -1;
        }
        let_wire_note_delta(pk, (long long)(new_cap - pk->wire_payload_cap));
        pk->wire_payload = np; pk->wire_payload_cap = new_cap;
    }
    let_wire_writer wr = {pk->wire_payload + enc->payload_bytes};
    const unsigned char *leaf_cache_bytes = cached_p_arr ? g_let_leaf_cache.wire_bytes : NULL;
    const size_t cache_stride = g_let_leaf_cache.slot_stride;
    for(int j = 0; j < sub_n; j++)
    {
        const int kind = (int) pk->wire_kinds[(size_t) base + (size_t) j];
        if(cached_p_arr && cached_p_arr[j] >= 0)
        {
            const size_t rbytes = enc->kind_bytes[kind];
            memcpy(wr.p, leaf_cache_bytes + (size_t) cached_p_arr[j] * cache_stride, rbytes);
            memcpy(wr.p + enc->sib_off[kind], &sub[j].node.u.d.sibling, sizeof(int));
            if(enc->next_off[kind] != (size_t) -1)
            {
                memcpy(wr.p + enc->next_off[kind], &sub[j].node.u.d.nextnode, sizeof(int));
            }
            wr.p += rbytes;
        }
        else
        {
            /* CAAR's ordinary leaves are plain records.  Keep this hot case on the direct
             * field writer; RT leaves retain the helper's velocity substitution. */
            if(kind == LET_WIRE_KIND_LEAF_PLAIN) {let_wire_fields(wr, sub[j], kind);}
            else {let_wire_write_record(wr, sub[j], kind);}
        }
    }
    enc->total_records = base + sub_n;
    enc->payload_bytes = (size_t)(wr.p - pk->wire_payload);
    return 0;
}

static long long let_stream_encoder_finish(struct LETPackContext *pk, const struct let_stream_encoder *enc,
                                           unsigned char **out_kinds, unsigned char **out_payload,
                                           size_t *out_payload_bytes, size_t *retain_kcap, size_t *retain_pcap)
{
    *out_kinds = NULL;
    *out_payload = NULL;
    *out_payload_bytes = 0;
    if(enc->total_records <= 0) {return 0;}
    const size_t n = (size_t) enc->total_records;
    if(n > SIZE_MAX - enc->payload_bytes) {pk->pack_oom = 1; return -1;}
    const size_t bytes = n + enc->payload_bytes;
    const size_t units = (bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
    if(units > (size_t) INT_MAX)
    {
        printf("LET pack: rank %d's import for one destination encodes to %g GB, beyond what one exchange can carry.\n",
               ThisTask, (double) bytes / 1e9);
        pk->pack_oom = 1;
        return -1;
    }
    const size_t pad_bytes = units * LET_WIRE_UNIT_BYTES - bytes;
    const size_t pay_padded = enc->payload_bytes + pad_bytes;
    size_t pay_stored = pay_padded;
    if(pk->wire_payload_cap < pay_padded)
    {
        unsigned char *np = (unsigned char *) realloc(pk->wire_payload, pay_padded);
        if(!np)
        {
            /* Do not raise pack_oom for <=63 bytes of P2P zero-padding: preserve the already-encoded
             * unpadded payload and report its unpadded length so let_exchange_nodes_impl's collective
             * P2P eligibility check cleanly selects the flat_send fallback, which adds the zero pad. */
            if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire payload pad realloc failed (%g MB); falling back to flat_send\n", (double) pay_padded / (1024.0 * 1024.0));}
            pay_stored = enc->payload_bytes;
        }
        else
        {
            let_wire_note_delta(pk, (long long)(pay_padded - pk->wire_payload_cap));
            pk->wire_payload = np; pk->wire_payload_cap = pay_padded;
        }
    }
    if(pay_stored == pay_padded && pad_bytes > 0) {memset(pk->wire_payload + enc->payload_bytes, 0, pad_bytes);}
    /* Keep kinds and (normally zero-padded) payload separate for direct P2P. Retained
     * buffers grow across builds and are trimmed against the aggregate cap after MPI. */
    unsigned char *kbuf = pk->wire_kinds;
    const size_t k_slack = (n / 8 > 65536) ? (n / 8) : 65536;
    if(!retain_kcap && kbuf && pk->wire_kinds_cap > n + k_slack)
    {
        unsigned char *shrunk = (unsigned char *) realloc(kbuf, n);
        if(shrunk)
        {
            kbuf = shrunk;
            let_wire_note_delta(pk, -((long long)(pk->wire_kinds_cap - n)));
        }
    }
    unsigned char *pbuf = pk->wire_payload;
    const size_t pay_keep = (pay_stored > 0) ? pay_stored : 1;
    const size_t p_slack = (pay_keep / 8 > 65536) ? (pay_keep / 8) : 65536;
    if(!retain_pcap && pbuf && pk->wire_payload_cap > pay_keep + p_slack)
    {
        unsigned char *shrunk = (unsigned char *) realloc(pbuf, pay_keep);
        if(shrunk)
        {
            pbuf = shrunk;
            let_wire_note_delta(pk, -((long long)(pk->wire_payload_cap - pay_keep)));
        }
    }
    if(retain_kcap) {*retain_kcap = pk->wire_kinds_cap;}
    if(retain_pcap) {*retain_pcap = pk->wire_payload_cap;}
    pk->wire_kinds = NULL;
    pk->wire_kinds_cap = 0;
    pk->wire_payload = NULL;
    pk->wire_payload_cap = 0;
    *out_kinds = kbuf;
    *out_payload = pbuf;
    *out_payload_bytes = pay_stored;
    return (long long) units;
}

#ifndef SUBFIND   /* see the top-leaf branch in let_pack_topleaves */
/* The essentiality pack_recurse decides for a node, decided for a top leaf before any of it ships. */
static int let_topleaf_essential(struct LETPackContext *pk, const LETSourceQuery &q, int *opener_out)
{
    return let_node_essential_for_rank(pk, q.cen[0], q.cen[1], q.cen[2], q.com[0], q.com[1], q.com[2],
                                       q.len, q.mass, q.soft, q.n_sink, -1, opener_out);
}
#endif

/* Only the CPU streaming path borrows these buffers. The MPI send arrays own
 * their live pointers until exchange completes. Slots left idle by a split
 * destination or a GPU pack are still subject to the same aggregate cap. */
struct LETSendBuffers {
    unsigned char *kinds, *payload;
    size_t kinds_cap, payload_cap;
    LETSubtreeHeader *headers;
    int header_cap;
    bool leased;

    size_t bytes() const {return kinds_cap + payload_cap + (size_t) header_cap * sizeof(LETSubtreeHeader);}

    void release()
    {
        free(kinds);
        free(payload);
        free(headers);
        *this = {};
    }
};

struct LETRunWireBuf {
    unsigned char *kinds, *payload;
    size_t kinds_cap, payload_cap;
    LETSubtreeHeader *hdr;
    int hcap;

    size_t bytes() const {return kinds_cap + payload_cap + (size_t) hcap * sizeof(LETSubtreeHeader);}

    void release()
    {
        free(kinds);
        free(payload);
        free(hdr);
        *this = {};
    }
};

static std::vector<LETSendBuffers> let_send_pool;
static size_t let_send_pool_bytes = 0;
static std::vector<LETRunWireBuf> g_run_wire_pool;
static size_t g_run_wire_pool_bytes = 0;
extern "C" int gizmo_gpu_register_let_pool_cleanup(void (*release)());

static size_t g_pack_ctx_retained_bytes = 0;

static void let_pack_ctx_free_scratch(struct LETPackContext *pk)
{
    const size_t bytes = (size_t) pk->scratch_cap * sizeof(struct LETNodeWire)
                       + (size_t) pk->scratch_cached_p_cap * sizeof(int)
                       + (size_t) pk->relabel_map_cap * sizeof(struct let_kw)
                       + pk->wire_kinds_cap
                       + pk->wire_payload_cap;
    let_wire_note_delta(pk, -(long long) bytes);
    free(pk->scratch);          pk->scratch = NULL;          pk->scratch_cap = 0;
    free(pk->scratch_cached_p); pk->scratch_cached_p = NULL; pk->scratch_cached_p_cap = 0;
    free(pk->relabel_map);      pk->relabel_map = NULL;      pk->relabel_map_cap = 0;
    free(pk->wire_kinds);       pk->wire_kinds = NULL;       pk->wire_kinds_cap = 0;
    free(pk->wire_payload);     pk->wire_payload = NULL;     pk->wire_payload_cap = 0;
}

static void let_pack_release_all()
{
    if(g_pack_ctx) {
        for(int t = 0; t < g_pack_ctx_n; t++) {
            let_pack_ctx_free_scratch(&g_pack_ctx[t]);
            g_pack_ctx[t].wire_live_bytes = 0;
            g_pack_ctx[t].wire_peak_bytes = 0;
        }
    }
    if(g_pack_ctx_retained_bytes > 0) {
        gizmo_let_wire_grow(-(long long) g_pack_ctx_retained_bytes);
        g_pack_ctx_retained_bytes = 0;
    }
    for(auto &slot : let_send_pool) {slot.release();}
    std::vector<LETSendBuffers>().swap(let_send_pool);
    let_send_pool_bytes = 0;
    for(auto &rb : g_run_wire_pool) {rb.release();}
    std::vector<LETRunWireBuf>().swap(g_run_wire_pool);
    g_run_wire_pool_bytes = 0;
}

#ifndef SUBFIND
/* Preorder over the original index range: left child follows its parent and a
 * subtree with m leaves spans 2*m-1 entries. No sorting or reordering of wires. */
static void let_build_source_ranges(LETSourceRange *ranges, const int *leaves, int lo, int hi)
{
    LETSourceRange &r = ranges[0];
    r.end = hi;
    if(hi - lo == 1) {
        const int no = DomainNodeIndex[leaves[lo]];
        const auto &node = Nodes[no];
        r.can_prune = (node.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) && node.u.d.mass > 0;
        if(!r.can_prune) {return;}
        const LETSourceQuery q = let_source_node_query(node, Extnodes[no]);
        auto &b = r.bounds;
        b.max_len = q.len;
        b.max_mass = q.mass;
        b.max_soft = q.soft;
        b.has_sink = q.n_sink > 0;
        for(int d = 0; d < 3; d++) {
            b.cen[d] = q.cen[d];
            const double offset = fabs(q.com[d] - b.cen[d]);
            if(!std::isfinite(offset)) {r.can_prune = false; return;}
            b.half = std::max(b.half, offset);
        }
        r.can_prune = b.max_len >= 0 && b.max_soft >= 0;
        return;
    }
    const int mid = lo + (hi - lo) / 2;
    LETSourceRange *left = ranges + 1, *right = ranges + 2 * (mid - lo);
    let_build_source_ranges(left, leaves, lo, mid);
    let_build_source_ranges(right, leaves, mid, hi);
    r.can_prune = left->can_prune && right->can_prune;
    if(!r.can_prune) {return;}
    const auto &a = left->bounds, &b = right->bounds;
    auto &out = r.bounds;
    out.max_len = std::max(a.max_len, b.max_len);
    out.max_mass = std::max(a.max_mass, b.max_mass);
    out.max_soft = std::max(a.max_soft, b.max_soft);
    out.has_sink = a.has_sink || b.has_sink;
    for(int d = 0; d < 3; d++) {
        const double low = std::min(a.cen[d] - a.half, b.cen[d] - b.half);
        const double high = std::max(a.cen[d] + a.half, b.cen[d] + b.half);
        out.cen[d] = 0.5 * (low + high);
        out.half = std::max(out.half, std::max(fabs(a.cen[d] - out.cen[d]) + a.half,
                                              fabs(b.cen[d] - out.cen[d]) + b.half));
    }
    out.half = std::nextafter(out.half, DBL_MAX);
}

static bool let_source_range_closed(LETPackContext *pk, const LETSourceBounds &b)
{
    if(pk->cover_n <= 0) {return true;}
    if(pk->cover_max_depth >= 62 || !let_cover_bounds_enabled(b.max_len)) {return false;}
    int stack[64] = {pk->cover_balanced_off};
    int sp = 1;
    /* The median tree can reject a range only if every exact cover leaf is
     * closed. The wire walk's deep-stack guard can open even without a leaf,
     * so ranges are never rejected here when that guard is reachable. */
    for(int budget = 16; sp > 0 && budget > 0; budget--) {
        const LETCoverNode &c = pk->cover_lazy_rank >= 0 ? pk->cover_root_stub : pk->cover[stack[--sp]];
        double lower[3], upper[3];
        if(!let_source_cover_distances(pk->open, b, c, lower, upper, pk->cover_balanced_off > 0)) {return false;}
        if(!let_source_bound_opens(pk, c, lower, b.max_len, b.max_mass, b.max_soft, b.has_sink)) {
            if(pk->cover_lazy_rank >= 0) {return true;}
            continue;
        }
        if(c.c0 < 0 || sp + 2 > 64) {return false;}   /* a leaf or an unmaterialized root */
        stack[sp++] = c.c1;
        stack[sp++] = c.c0;
    }
    return sp == 0;
}
#endif

/* Pack own top leaves own_topleaves[k0, k1) against the cover already in pk, into out_buf / out_hdr_buf from index 0:
 * every link a record carries is a wire index in [0, count) or LET_WIRE_EXIT, and each subtree header gives the offset of its
 * top leaf's records, so the packs of consecutive ranges concatenate into the pack of their union by adding each range's start
 * to its links and offsets.  Returns the record count; 0 with *out_hdr_count = 0 when a buffer could not grow or the local
 * tree is malformed (pk->pack_oom is raised either way). */
static int let_pack_topleaves(struct LETPackContext *pk, const int *own_topleaves, int k0, int k1,
                              struct LETNodeWire **out_buf, int *out_capacity,
                              struct LETSubtreeHeader **out_hdr_buf, int *out_hdr_capacity, int *out_hdr_count,
                              struct let_stream_encoder *enc = NULL, const LETSourceRange *source_ranges = NULL,
                              bool use_compact_cache = true)
{
    int count = 0;
    int hdr_count = 0;
    pk->stream_compact_cache = (use_compact_cache && enc != NULL && out_buf == &pk->scratch && g_let_leaf_cache.wire_bytes != NULL) ? 1 : 0;
    pk->compact_cache_oom = 0;
    /* Pack each of OUR topleaves' subtrees independently, entering pack_recurse from the
     * topleaf with sib_terminator = topleaf.sibling (topleaves already in R's domain are R's
     * own data and are skipped -- shipping them would be a self-reference).  R sees each
     * shipped subtree as the foreign content for that topleaf: the unpack step rewrites
     * Nodes[topleaf_in_R].u.d.nextnode = subtree_root. */
#ifndef SUBFIND
    size_t range_idx = 0;
    int range_start = 0;
#else
    (void) source_ranges;
#endif
    for(int k = k0; k < k1; )
    {
#ifndef SUBFIND
        if(source_ranges) {
            const LETSourceRange &r = source_ranges[range_idx++];
            const int span = r.end - range_start;
            if(r.end <= k || (span > 1 && r.can_prune && let_source_range_closed(pk, r.bounds))) {
                range_idx += 2 * (size_t) span - 2;
                range_start = r.end;
                k = std::max(k, r.end);
                continue;
            }
            if(span > 1) {continue;}   /* descend to the left child */
            range_start++;
        }
#endif
        if(enc) {count = 0;}   /* streaming mode reuses out_buf[0..) per topleaf while L2/L3 hot */
        const int i = own_topleaves[k++];
        const int topleaf_no = DomainNodeIndex[i];
        const NODE &topleaf = Nodes[topleaf_no];
        int subtree_root = topleaf.u.d.nextnode;
        int sib_term = topleaf.u.d.sibling;

        /* Record wire offset BEFORE this topleaf's pack, so we can emit a
         * subtree header covering [wire_offset, *count) on the way out. */
        int wire_offset_before = count;

        /* Walk the topleaf's children via the sibling chain starting from subtree_root.
         * Track first/last wire indices so we can link consecutive children's sibling
         * pointers — without this, the receiver's walk would follow child1.sibling =
         * LET_EDGE_SENTINEL_BASE and exit after child1, missing child2..childN. */
        int first_child_wire_idx = -1;
        int last_child_wire_idx  = -1;
        int child = subtree_root;
        int topleaf_opener = -1;
        LETCoverFrontier topleaf_frontier;
#ifndef SUBFIND
        /* A multi-particle top leaf that no target in R's cover would open needs none of its children on R, and R
           already holds the top leaf itself, with this rank's moments, from the top-leaf moment exchange: ship nothing.
           R's copy keeps its pseudo-particle as first child and is marked at install (BITFLAG_SUBTREE_NOT_IMPORTED), which every
           gravity walk on R reads as a truncated aggregate (grav_classify_node): the copy is used where it stands, exactly as it would be with the children
           present, and a walk that opens it -- the copy having gone stale since this build -- records the import as
           short and is repaired, as at any other truncated node.  Not done with SUBFIND, whose potential walk opens by
           its own test and uses a truncated node as it finds it, so there every top leaf keeps its children. */
        if((topleaf.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) && topleaf.u.d.mass > 0) {
            const LETSourceQuery q = let_source_node_query(topleaf, Extnodes[topleaf_no]);
            if(!let_topleaf_essential(pk, q, &topleaf_opener)) {
                if(pk->pack_oom) {goto pack_oom_bail;}
                continue;
            }
            if(topleaf_opener >= 0) {let_init_cover_frontier(topleaf_frontier, q);}
        }
        if(pk->pack_oom) {goto pack_oom_bail;}
#endif
        const LETCoverFrontierScope frontier_scope(topleaf_opener >= 0 ? &topleaf_frontier : NULL);
        while(child != sib_term && child >= 0)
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
                const int grp = let_emit_leaf_group(pk, topleaf_no, child, sib_term, out_buf, &count,
                                                    out_capacity, &grp_first, &grp_last, &next_child, topleaf_opener);
                if(grp < 0)
                {
                    if(pk->compact_cache_oom && !pk->pack_oom) {break;}
                    goto pack_oom_bail;
                }
                if(grp > 0) {child_wire_idx = grp_first; batch_last_wire_idx = grp_last;}
                else
#endif
                {
                    /* Particle directly under topleaf -- synthesize leaf */
                    grow_wire_buf(pk, out_buf, count + 1, out_capacity);
                    if(pk->pack_oom) goto pack_oom_bail;   /* realloc failed: ship nothing for R */
                    if(pk->compact_cache_oom) {break;}
                    child_wire_idx = count;
                    let_emit_leaf_to_slot(pk, child, LET_WIRE_EXIT, &(*out_buf)[count], count);
                    count++;
                    next_child = Nextnode[child];
                }
            }
            else if(child < All.TreeNodeIndexBase)
            {
                /* Malformed: no valid object lives between the particle slots and the node index
                 * base.  Stop before Nodes[child] is read at a negative offset; ship nothing. */
                printf("LET pack FATAL: child index %d falls between the particle slots (%d) and the node index base (%d) (rank %d).\n",
                       child, All.TreeParticleSlots, All.TreeNodeIndexBase, ThisTask); fflush(stdout); endrun(90001024);
                pk->pack_oom = 1;   /* endrun is a soft stop that returns: raise the pack-failure flag
                                       * the callers already test, so the empty payload below is not
                                       * mistaken for a successfully packed LET */
                goto pack_oom_bail;
            }
            else if(child < All.TreeNodeIndexBase + MaxNodes)
            {
                int child_sib = Nodes[child].u.d.sibling;
                child_wire_idx = count;
                pack_recurse(pk, child, child_sib, topleaf_no, out_buf, &count, out_capacity, topleaf_opener);
                if(pk->pack_oom) goto pack_oom_bail;   /* recursion hit a realloc OOM: ship nothing for R */
                if(pk->compact_cache_oom) {break;}
                if(count == child_wire_idx) child_wire_idx = -1;  /* pack_recurse added nothing */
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
                    (*out_buf)[last_child_wire_idx].node.u.d.sibling = child_wire_idx;
                last_child_wire_idx = child_wire_idx;
#if TREE_LEAF_BUCKET_SIZE > 1
                if(batch_last_wire_idx >= 0) {last_child_wire_idx = batch_last_wire_idx;}
#endif
            }
            child = next_child;
        }
        if(pk->compact_cache_oom)
        {
            /* Optional cached-leaf tag array could not grow: release it, disable compact-cache
             * tagging for the rest of this destination, and repack this topleaf via the normal path. */
            if(pk->scratch_cached_p)
            {
                let_wire_note_delta(pk, -((long long) pk->scratch_cached_p_cap * (long long) sizeof(int)));
                free(pk->scratch_cached_p); pk->scratch_cached_p = NULL; pk->scratch_cached_p_cap = 0;
            }
            pk->stream_compact_cache = 0;
            pk->compact_cache_oom = 0;
            count = wire_offset_before;
            k--;
#ifndef SUBFIND
            if(source_ranges) {range_idx--; range_start--;}
#endif
            continue;
        }
        /* Last top-level child exits this topleaf directly (sib_term == topleaf_term).  Only on a
         * premature negative break with sib_term >= 0 do we fall back to the encoded sentinel. */
        if(last_child_wire_idx >= 0)
        {
            if(child == sib_term || sib_term < 0)
                (*out_buf)[last_child_wire_idx].node.u.d.sibling = LET_WIRE_EXIT;
            else
                (*out_buf)[last_child_wire_idx].node.u.d.sibling = LET_EDGE_SENTINEL_ENCODE(sib_term);
        }

        /* Emit subtree header if this topleaf shipped any nodes */
        int subtree_count = count - wire_offset_before;
        if(subtree_count > 0)
        {
            /* RELABEL: resolve encoded sibling terminators using the worker's reusable map
             * (only allocated/sorted when encoded edges are present). */
            if(let_relabel_subtree(pk, *out_buf, wire_offset_before, count, sib_term) != 0) {goto pack_oom_bail;}

            int header_wire_offset = wire_offset_before;
            if(enc)
            {
                header_wire_offset = enc->total_records;
                if(let_stream_encode_subtree(pk, enc, *out_buf, subtree_count) != 0) {goto pack_oom_bail;}
            }

            grow_hdr_buf(pk, out_hdr_buf, hdr_count + 1, out_hdr_capacity);
            if(pk->pack_oom) goto pack_oom_bail;   /* realloc failed: ship nothing for R */
            (*out_hdr_buf)[hdr_count].topleaf_idx = i;
            (*out_hdr_buf)[hdr_count].wire_offset = header_wire_offset;
            (*out_hdr_buf)[hdr_count].count       = subtree_count;
            (*out_hdr_buf)[hdr_count]._pad0       = 0;
            hdr_count++;
        }
    }
    pk->stream_compact_cache = 0;
    *out_hdr_count = hdr_count;
    return enc ? enc->total_records : count;

pack_oom_bail:
    /* realloc failed mid-pack: ship a zero payload for this rank (not a partial
     * subtree). let_run_exchange returns nonzero and the run drains after the
     * pseudodata exchange completes. */
    pk->stream_compact_cache = 0;
    pk->compact_cache_oom = 0;
    *out_hdr_count = 0;
    return 0;
}

/* One destination's cover, built once and read by every worker that packs a run of top leaves for it. */
static struct LETPackContext *g_pack_dest = NULL;
static int g_pack_dest_n = 0;

/* Prior-build per-own-topleaf packed work estimate (keyed on exact own_topleaves layout) so run
 * splitting balances nuclear-zoom hot core leaves instead of raw particle count alone. */
static std::vector<long long> g_let_topleaf_work;
static std::vector<int>       g_let_topleaf_work_leaves;
static int g_let_topleaf_work_ntopleaves = 0;

/* A run of own top leaves packed for one destination, kept until the destination's runs are joined. */
struct LETPackRun {
    int dest, k0, k1, n, hcnt, hcap, failed, leased_pool;
    int record_offset, header_offset;
    size_t payload_offset, payload_bytes, kinds_cap, payload_cap;
    unsigned char *kinds, *payload;
    struct LETSubtreeHeader *hdr;
};

/* The CPU and native packers share the weighted partition: changing a run
 * boundary would reset the cover opener history at a different top leaf.
 * Use about eight runs per worker, weighted by prior packed work when the
 * full top-leaf layout matches, and by particle count otherwise. */
static std::vector<int> let_pack_run_bounds(int n_workers, int n_dests, const int *own_topleaves, int n_own,
                                            bool optional_split, const int *device_weights = nullptr)
{
    const bool have_prior_work = !optional_split && n_own > 0 &&
                                 g_let_topleaf_work_ntopleaves == NTopleaves &&
                                 g_let_topleaf_work.size() == (size_t) n_own &&
                                 g_let_topleaf_work_leaves.size() == (size_t) n_own &&
                                 memcmp(g_let_topleaf_work_leaves.data(), own_topleaves, (size_t) n_own * sizeof(int)) == 0;
    int per_dest = (8 * n_workers + n_dests - 1) / n_dests;
    if(per_dest > n_own) {per_dest = n_own;}
    if(per_dest < 1) {per_dest = 1;}
    std::vector<long long> weight_prefix;
    std::vector<int> bounds;
    weight_prefix.assign((size_t) n_own + 1, 0);
    for(int k = 0; k < n_own; k++)
    {
        const long np = device_weights ? device_weights[k] : Nodes[DomainNodeIndex[own_topleaves[k]]].N_part;
        const long long prior_work = have_prior_work ? g_let_topleaf_work[(size_t) k] : 0;
        const long long weight = prior_work > 0 ? prior_work : (np > 0 ? (long long) np : 1LL);
        weight_prefix[(size_t) k + 1] = weight_prefix[(size_t) k] + weight;
    }
    bounds.assign((size_t) per_dest + 1, 0);
    bounds[(size_t) per_dest] = n_own;
    for(int c = 1, k = 0; c < per_dest; c++)
    {
        const long long target = weight_prefix[(size_t) n_own] * c / per_dest;
        while(k < n_own && weight_prefix[(size_t) k + 1] <= target) {k++;}
        bounds[(size_t) c] = (k > bounds[(size_t) c - 1]) ? k : bounds[(size_t) c - 1] + 1;
        if(bounds[(size_t) c] > n_own - (per_dest - c)) {bounds[(size_t) c] = n_own - (per_dest - c);}
    }
    return bounds;
}

/* Pack a chosen subset of destinations as runs of own top leaves across all workers (used both when fewer
 * destinations than workers exist and when one or more outlier destinations would otherwise dominate a single
 * worker thread in the per-destination loop). Runs are packed and encoded in parallel against the
 * destination covers. Prefix offsets place each fragment in top-leaf order and rebase its links
 * and headers as it is copied into the final stream. Returns 1 if run-split setup succeeded and
 * the pack ran (with done_flags[r] set to 1 for each destination that finished cleanly, and 0 for any optional
 * split destination left for the streaming fallback); returns 0 if setup allocations failed before packing began. */
static int let_pack_subset_in_runs(int n_workers, const int *dests_in, int n_dest_in,
                                   const int *own_topleaves, int n_own,
                                   unsigned char **send_per_rank, int *send_count, int *send_units,
                                   struct LETSubtreeHeader **send_hdr_per_rank, int *send_hdr_count,
                                   int optional_split, unsigned char *done_flags, const LETSourceRange *source_ranges,
                                   std::vector<long long> *open_tests_out = NULL,
                                   const GpuLetPeerStream *native = NULL)
{
    if(n_dest_in <= 0 || n_own < 2) {return 1;}
    if(g_pack_dest_n < n_dest_in)
    {
        struct LETPackContext *nd = (struct LETPackContext *) realloc(g_pack_dest, (size_t) n_dest_in * sizeof(struct LETPackContext));
        if(!nd)
        {
            if(optional_split) {return 0;}
            printf("LET pack: destination cover table realloc failed (%d destinations)\n", n_dest_in);
            g_let_pack_oom = 1;
            return 0;
        }
        memset(nd + g_pack_dest_n, 0, (size_t)(n_dest_in - g_pack_dest_n) * sizeof(struct LETPackContext));
        g_pack_dest = nd; g_pack_dest_n = n_dest_in;
    }
    std::vector<struct LETPackRun> runs;
    std::vector<long long> first_run;
    try
    {
        const std::vector<int> bounds = let_pack_run_bounds(n_workers, n_dest_in, own_topleaves, n_own, optional_split);
        const int per_dest = (int) bounds.size() - 1;
        runs.reserve((size_t) n_dest_in * (size_t) per_dest);
        first_run.resize((size_t) n_dest_in + 1);
        for(int d = 0; d < n_dest_in; d++) {
            first_run[d] = (long long) runs.size();
            if(native && !native[dests_in[d]].replay) {continue;}
            for(int c = 0; c < per_dest; c++) {
                if(bounds[c + 1] <= bounds[c]) {continue;}
                LETPackRun x = {};
                x.dest = d; x.k0 = bounds[c]; x.k1 = bounds[c + 1];
                runs.push_back(x);
            }
        }
        first_run[n_dest_in] = (long long) runs.size();
    }
    catch(const std::bad_alloc &)
    {
        if(optional_split) {return 0;}
        printf("LET pack: run-split setup allocation failed (%d destinations)\n", n_dest_in);
        g_let_pack_oom = 1;
        return 0;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(int d = 0; d < n_dest_in; d++) {
        if(native && !native[dests_in[d]].replay) {g_pack_dest[d].pack_oom = 0; continue;}
        g_pack_dest[d].open = g_let_open;
        g_pack_dest[d].pack_oom = 0;
        let_build_cover_tree(&g_pack_dest[d], dests_in[d], source_ranges != NULL);
    }
    if(!optional_split)
    {
        for(int d = 0; d < n_dest_in; d++) {if(g_pack_dest[d].pack_oom) {g_let_pack_oom = 1;}}
    }

    const long long n_runs = (long long) runs.size();
    if(n_runs <= 0) {return 1;}
    /* Lease persistent per-run wire buffers (when available and not optional_split) to eliminate
     * ~144 x 10 geometric reallocs + GB-scale page faults on every fat-rank tree build. */
    const bool use_run_pool = (!optional_split && !let_send_pool.empty());
    if(use_run_pool && (long long) g_run_wire_pool.size() < n_runs)
    {
        try {g_run_wire_pool.resize((size_t) n_runs, LETRunWireBuf{});}
        catch(const std::bad_alloc &) {}
    }
    const long long run_pool_n = use_run_pool ? (long long) g_run_wire_pool.size() : 0LL;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(long long u = 0; u < n_runs; u++)
    {
#ifdef _OPENMP
        struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
        struct LETPackContext *pk = &g_pack_ctx[0];
#endif
        struct LETPackRun &x = runs[u];
        const struct LETPackContext *dc = &g_pack_dest[x.dest];
        if(dc->pack_oom) {x.failed = 1; continue;}
        const int oom_before = pk->pack_oom;
        const long long open_before = pk->open_evals;
        if(optional_split) {pk->pack_oom = 0;}
        if(u < run_pool_n)
        {
            x.leased_pool = 1;
            LETRunWireBuf &rb = g_run_wire_pool[(size_t) u];
            if(rb.kinds)
            {
                free(pk->wire_kinds);
                let_wire_note_delta(pk, (long long) rb.kinds_cap - (long long) pk->wire_kinds_cap);
                pk->wire_kinds = rb.kinds; pk->wire_kinds_cap = rb.kinds_cap;
                rb.kinds = NULL; rb.kinds_cap = 0;
            }
            if(rb.payload)
            {
                free(pk->wire_payload);
                let_wire_note_delta(pk, (long long) rb.payload_cap - (long long) pk->wire_payload_cap);
                pk->wire_payload = rb.payload; pk->wire_payload_cap = rb.payload_cap;
                rb.payload = NULL; rb.payload_cap = 0;
            }
            if(rb.hdr)
            {
                x.hdr = rb.hdr; x.hcap = rb.hcap;
                let_wire_note_delta(pk, (long long) x.hcap * (long long) sizeof(struct LETSubtreeHeader));
                rb.hdr = NULL; rb.hcap = 0;
            }
        }
        /* the worker reads the destination's cover for this run; its own cover buffers are put back afterwards */
        struct LETCoverNode *own_cover = pk->cover; struct LETCoverLeaf *own_leaves = pk->cover_leaves;
        const int own_cover_n = pk->cover_n, own_cover_cap = pk->cover_cap, own_leaf_cap = pk->cover_leaf_cap;
        const int own_max_depth = pk->cover_max_depth, own_hint = pk->last_open_leaf;
        const int own_balanced_off = pk->cover_balanced_off;
        pk->cover = dc->cover; pk->cover_n = dc->cover_n; pk->cover_leaves = dc->cover_leaves;
        pk->cover_cap = dc->cover_cap; pk->cover_leaf_cap = dc->cover_leaf_cap;
        pk->cover_max_depth = dc->cover_max_depth;
        pk->cover_balanced_off = dc->cover_balanced_off;
        pk->last_open_leaf = -1;
        struct let_stream_encoder enc;
        let_stream_encoder_init(&enc);
        /* Reuse the pre-encoded compact leaf wire cache directly in streaming mode (thread-safe wait-free). */
        x.n = let_pack_topleaves(pk, own_topleaves, x.k0, x.k1, &pk->scratch, &pk->scratch_cap,
                                &x.hdr, &x.hcap, &x.hcnt, &enc, source_ranges, /*use_compact_cache=*/true);
        x.payload_bytes = enc.payload_bytes;
        std::swap(x.kinds, pk->wire_kinds);
        std::swap(x.payload, pk->wire_payload);
        std::swap(x.kinds_cap, pk->wire_kinds_cap);
        std::swap(x.payload_cap, pk->wire_payload_cap);
        if(open_tests_out && open_tests_out->size() == (size_t) NTask)
        {
#ifdef _OPENMP
#pragma omp atomic update
#endif
            (*open_tests_out)[(size_t) dests_in[x.dest]] += pk->open_evals - open_before;
        }
        x.failed = pk->pack_oom ? 1 : 0;
        if(optional_split) {pk->pack_oom = oom_before;}
        pk->cover = own_cover; pk->cover_n = own_cover_n; pk->cover_leaves = own_leaves;
        pk->cover_cap = own_cover_cap; pk->cover_leaf_cap = own_leaf_cap;
        pk->cover_max_depth = own_max_depth;
        pk->cover_balanced_off = own_balanced_off;
        pk->last_open_leaf = own_hint;
    }

    if(!optional_split && n_runs > 0)
    {
        try
        {
            g_let_topleaf_work.assign((size_t) n_own, 0LL);
            for(long long u = 0; u < n_runs; u++)
            {
                const LETPackRun &x = runs[(size_t) u];
                if(x.failed || x.k1 <= x.k0) {continue;}
                const long long span = (long long)(x.k1 - x.k0);
                const long long rec_w = (long long) x.n + 1LL;
                const long long per_leaf = (rec_w + span - 1LL) / span;
                for(int k = x.k0; k < x.k1; k++) {g_let_topleaf_work[(size_t) k] += per_leaf;}
            }
            g_let_topleaf_work_leaves.assign(own_topleaves, own_topleaves + n_own);
            g_let_topleaf_work_ntopleaves = NTopleaves;
        }
        catch(const std::bad_alloc &)
        {
            g_let_topleaf_work.clear();
            g_let_topleaf_work_leaves.clear();
            g_let_topleaf_work_ntopleaves = 0;
        }
    }

    /* Prefix sums over each destination's contiguous runs determine the disjoint copy ranges. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers)
#endif
    for(int d = 0; d < n_dest_in; d++)
    {
#ifdef _OPENMP
        struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
        struct LETPackContext *pk = &g_pack_ctx[0];
#endif
        const int r = dests_in[d];
        if(native && !native[r].replay) {continue;}
        const int oom_before = pk->pack_oom;
        if(optional_split) {pk->pack_oom = 0;}
        int total = 0, htotal = 0, units = 0;
        size_t payload_bytes = 0;
        bool failed = g_pack_dest[d].pack_oom || pk->pack_oom;
        for(long long u = first_run[d]; u < first_run[d + 1] && !failed; u++) {
            LETPackRun &x = runs[u];
            if(x.failed) {failed = true; break;}
            if(x.n > INT_MAX - total || x.hcnt > INT_MAX - htotal || x.payload_bytes > SIZE_MAX - payload_bytes) {
                pk->pack_oom = 1;
                failed = true;
                break;
            }
            x.record_offset = total;
            x.header_offset = htotal;
            x.payload_offset = payload_bytes;
            total += x.n;
            htotal += x.hcnt;
            payload_bytes += x.payload_bytes;
        }
        int hcap = 0;
        LETSendBuffers *slot = let_send_pool.empty() ? NULL : &let_send_pool[(size_t) r];
        if(!failed && total > 0) {
            if(payload_bytes > SIZE_MAX - (size_t) total - (LET_WIRE_UNIT_BYTES - 1)) {
                pk->pack_oom = 1;
            } else {
                const size_t bytes = (size_t) total + payload_bytes;
                const size_t needed_units = (bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
                if(needed_units > (size_t) INT_MAX) {
                    printf("LET pack: rank %d's import for one destination encodes to %g GB, beyond what one exchange can carry.\n",
                           ThisTask, (double) bytes / 1e9);
                    pk->pack_oom = 1;
                } else {
                    if(slot) {
                        slot->leased = true;
                        hcap = slot->header_cap;
                        if(hcap > 0) {let_wire_note_delta(pk, (long long) hcap * (long long) sizeof(struct LETSubtreeHeader));}
                        send_hdr_per_rank[r] = slot->headers;
                        slot->headers = NULL;
                        slot->header_cap = 0;
                    }
                    grow_hdr_buf(pk, &send_hdr_per_rank[r], htotal, &hcap);
                    if(slot) {slot->header_cap = send_hdr_per_rank[r] ? hcap : 0;}
                    if(!pk->pack_oom) {
                        const size_t padded_bytes = needed_units * LET_WIRE_UNIT_BYTES;
                        if(slot && slot->payload) {
                            if(slot->payload_cap >= padded_bytes) {
                                send_per_rank[r] = slot->payload;
                                slot->payload = NULL;
                                let_wire_note_delta(pk, (long long) slot->payload_cap);
                            } else {
                                unsigned char *np = (unsigned char *) realloc(slot->payload, padded_bytes);
                                if(!np) {
                                    if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire stream realloc failed (%g MB)\n", (double) padded_bytes / (1024.0 * 1024.0));}
                                    pk->wire_failed_bytes += (long long) padded_bytes;
                                    pk->pack_oom = 1;
                                } else {
                                    send_per_rank[r] = np;
                                    slot->payload = NULL;
                                    slot->payload_cap = padded_bytes;
                                    let_wire_note_delta(pk, (long long) padded_bytes);
                                }
                            }
                        } else {
                            send_per_rank[r] = (unsigned char *) malloc(padded_bytes);
                            if(!send_per_rank[r]) {
                                if(let_realloc_fail_should_print(pk)) {printf("LET pack: wire stream malloc failed (%g MB)\n", (double) padded_bytes / (1024.0 * 1024.0));}
                                pk->wire_failed_bytes += (long long) padded_bytes;
                                pk->pack_oom = 1;
                            } else {
                                if(slot) {slot->payload_cap = padded_bytes;}
                                let_wire_note_delta(pk, (long long) padded_bytes);
                            }
                        }
                        if(!pk->pack_oom && send_per_rank[r]) {
                            memset(send_per_rank[r] + bytes, 0, padded_bytes - bytes);
                            units = (int) needed_units;
                        }
                    }
                }
            }
        }
        failed |= pk->pack_oom != 0;
        if(failed) {
            if(slot && slot->leased) {
                if(send_hdr_per_rank[r]) {
                    let_wire_note_delta(pk, -((long long) hcap * (long long) sizeof(struct LETSubtreeHeader)));
                    slot->headers = send_hdr_per_rank[r];
                    slot->header_cap = hcap;
                    send_hdr_per_rank[r] = NULL;
                }
                if(send_per_rank[r]) {
                    let_wire_note_delta(pk, -((long long) slot->payload_cap));
                    slot->payload = send_per_rank[r];
                    send_per_rank[r] = NULL;
                }
                slot->leased = false;
            } else if(optional_split && send_hdr_per_rank[r]) {
                let_wire_note_delta(pk, -((long long) hcap * (long long) sizeof(struct LETSubtreeHeader)));
                free(send_hdr_per_rank[r]); send_hdr_per_rank[r] = NULL;
            }
            total = 0; htotal = 0;
        } else if(done_flags) {
            done_flags[r] = 1;
        }
        send_count[r] = total;
        send_units[r] = units;
        send_hdr_count[r] = htotal;
        if(optional_split) {pk->pack_oom = oom_before;}
    }

    struct let_stream_encoder layout;
    let_stream_encoder_init(&layout);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(n_workers) if(n_runs > 1)
#endif
    for(long long u = 0; u < n_runs; u++) {
        LETPackRun &x = runs[u];
        const int r = dests_in[x.dest];
        if(send_units[r] > 0 && x.n > 0) {
            unsigned char *const stream = send_per_rank[r];
            memcpy(stream + x.record_offset, x.kinds, (size_t) x.n);
            unsigned char *payload = stream + send_count[r] + x.payload_offset;
            memcpy(payload, x.payload, x.payload_bytes);
            if(x.record_offset > 0) {
                for(int k = 0; k < x.n; k++) {
                    const int kind = x.kinds[k];
                    for(size_t off : {layout.sib_off[kind], layout.next_off[kind]}) {
                        if(off == (size_t) -1) {continue;}
                        int link;
                        memcpy(&link, payload + off, sizeof(link));
                        if(link >= 0) {
                            link += x.record_offset;
                            memcpy(payload + off, &link, sizeof(link));
                        }
                    }
                    payload += layout.kind_bytes[kind];
                }
            }
            for(int h = 0; h < x.hcnt; h++) {
                LETSubtreeHeader hd = x.hdr[h];
                hd.wire_offset += x.record_offset;
                send_hdr_per_rank[r][x.header_offset + h] = hd;
            }
        }
#ifdef _OPENMP
        struct LETPackContext *pk = &g_pack_ctx[omp_get_thread_num()];
#else
        struct LETPackContext *pk = &g_pack_ctx[0];
#endif
        let_wire_note_delta(pk, -((long long) x.kinds_cap + (long long) x.payload_cap
                                + (long long) x.hcap * (long long) sizeof(struct LETSubtreeHeader)));
        if(x.leased_pool) {
            LETRunWireBuf &rb = g_run_wire_pool[(size_t) u];
            rb.kinds = x.kinds; rb.kinds_cap = x.kinds_cap;
            rb.payload = x.payload; rb.payload_cap = x.payload_cap;
            rb.hdr = x.hdr; rb.hcap = x.hcap;
            x.kinds = NULL; x.payload = NULL; x.hdr = NULL;
            x.kinds_cap = 0; x.payload_cap = 0; x.hcap = 0;
        } else {
            free(x.kinds); free(x.payload); free(x.hdr);
        }
    }
    if(run_pool_n > 0) {
        bool any_oom = (g_let_pack_oom != 0);
        for(int t = 0; t < g_pack_ctx_n && !any_oom; t++) {
            if(g_pack_ctx[t].pack_oom) {any_oom = true;}
        }
        const size_t large_run_cap = 1280ULL * 1024 * 1024;
        const size_t run_pool_cap = (NTask <= 8 && gizmo_tree_speculative_grow_fits(large_run_cap, 0))
                                    ? large_run_cap : (256ULL * 1024 * 1024);
        g_run_wire_pool_bytes = 0;
        for(size_t u = 0; u < g_run_wire_pool.size(); u++) {
            LETRunWireBuf &rb = g_run_wire_pool[u];
            const size_t bytes = rb.bytes();
            if(any_oom || bytes > run_pool_cap - g_run_wire_pool_bytes) {
                rb.release();
            } else {
                g_run_wire_pool_bytes += bytes;
            }
        }
    }
    if(optional_split)
    {
        /* Release split scratch and destination covers before the whole-destination
         * streaming loop handles fallback and unsplit destinations. */
        for(int t = 0; t < g_pack_ctx_n; t++)
        {
            struct LETPackContext *pk = &g_pack_ctx[t];
            if(pk->scratch)
            {
                let_wire_note_delta(pk, -((long long) pk->scratch_cap * (long long) sizeof(struct LETNodeWire)));
                free(pk->scratch); pk->scratch = NULL; pk->scratch_cap = 0;
            }
            if(pk->scratch_cached_p)
            {
                let_wire_note_delta(pk, -((long long) pk->scratch_cached_p_cap * (long long) sizeof(int)));
                free(pk->scratch_cached_p); pk->scratch_cached_p = NULL; pk->scratch_cached_p_cap = 0;
            }
        }
        for(int d = 0; d < g_pack_dest_n; d++)
        {
            free(g_pack_dest[d].cover);        g_pack_dest[d].cover        = NULL; g_pack_dest[d].cover_cap = 0; g_pack_dest[d].cover_n = 0;
            free(g_pack_dest[d].cover_leaves); g_pack_dest[d].cover_leaves = NULL; g_pack_dest[d].cover_leaf_cap = 0;
            g_pack_dest[d].cover_max_depth = 0; g_pack_dest[d].pack_oom = 0;
        }
    }
    return 1;
}

static void let_pack_destinations_in_runs(int n_workers, const struct LETPerRankPayload *all_payloads, const int *own_topleaves, int n_own,
                                          unsigned char **send_per_rank, int *send_count, int *send_units,
                                          struct LETSubtreeHeader **send_hdr_per_rank, int *send_hdr_count,
                                          const LETSourceRange *source_ranges, const GpuLetPeerStream *native)
{
    std::vector<int> dests;
    try
    {
        for(int r = 0; r < NTask; r++) {if(r != ThisTask && all_payloads[r].has_cover) {dests.push_back(r);}}
    }
    catch(const std::bad_alloc &)
    {
        printf("LET pack: destination list allocation failed\n");
        g_let_pack_oom = 1;
        return;
    }
    (void) let_pack_subset_in_runs(n_workers, dests.data(), (int) dests.size(), own_topleaves, n_own,
                                   send_per_rank, send_count, send_units, send_hdr_per_rank, send_hdr_count,
                                   /*optional_split=*/0, /*done_flags=*/NULL, source_ranges, NULL, native);
}

static long long g_let_open_evals = 0;
static unsigned long long g_let_native_ok, g_let_native_declined[GpuLetDeclineCount], g_let_native_open_tests;
static double g_let_native_select_s, g_let_native_encode_s, g_let_native_stage_s;
static double g_let_cover_owner_s, g_let_cover_host_s, g_let_cover_gpu_s;
static unsigned long long g_let_cover_gpu_ok;

static int let_native_decline(GpuLetDecline reason)
{
    if(ThisTask == 0) {++g_let_native_declined[reason];}
    return 0;
}

#ifdef LET_GPU_VERIFY_BITWISE
/* Rebuild each cover independently of the pinned SoA scatter, then replay
 * with the production CPU codec and compare headers, payloads and padding. */
static bool let_verify_native_pack(const GpuLetPackInput &input, const GpuLetPackOutput &gpu,
                                   const int *own_topleaves)
{
    LETPackContext pk = {};
    pk.open = g_let_open;
    LETSubtreeHeader *headers = NULL;
    int header_cap = 0;
    bool match = true;
    for(int k = 0; k < input.nruns && match; )
    {
        const int r = input.runs[k].peer;
        const auto &peer = gpu.peers[r];
        if(peer.replay) {
            while(k < input.nruns && input.runs[k].peer == r) {++k;}
            continue;
        }
        const auto &cover = input.peers[r];
        let_stream_encoder enc;
        let_stream_encoder_init(&enc);
        if(input.runs[k].flags & GpuLetRunLazy)
        {
            const int nleaf = (input.runs[k].flags & GpuLetRunRootClosed)
                ? (cover.root.c0 == -1 ? 1 : 2) : (cover.spatial_count + 1) / 2;
            let_init_cover_root_only(&pk, r, &cover.root, nleaf, input.ranges != NULL);
        }
        else {let_build_cover_tree(&pk, r, input.ranges != NULL);}

        int headers_done = 0;
        for(; k < input.nruns && input.runs[k].peer == r && match; k++)
        {
            const auto &run = input.runs[k];
            int nh = 0;
            pk.last_open_leaf = -1;
            const long long tests_before = pk.open_evals;
            if(!pk.pack_oom)
                let_pack_topleaves(&pk, own_topleaves, run.begin, run.end, &pk.scratch, &pk.scratch_cap,
                                   &headers, &header_cap, &nh, &enc, input.ranges);
            const uint64_t tests = (uint64_t) (pk.open_evals - tests_before);
            if(pk.pack_oom || nh > peer.headers - headers_done ||
               (nh > 0 && memcmp(headers, gpu.headers + peer.header_offset + headers_done,
                                 (size_t) nh * sizeof(LETSubtreeHeader)) != 0))
            {
                printf("LET_GPU_VERIFY_BITWISE MISMATCH [native run] rank=%d peer=%d leaves=[%d,%d) "
                       "cpu_open=%llu gpu_open=%llu cpu_records=%d gpu_peer_records=%d oom=%d\n",
                       ThisTask, r, run.begin, run.end, (unsigned long long) tests,
                       (unsigned long long) gpu.open_tests[k], enc.total_records, peer.records, pk.pack_oom);
                match = false;
            }
            headers_done += nh;
        }
        if(!match) {break;}
        const size_t nr = (size_t) enc.total_records;
        const size_t raw_bytes = nr + enc.payload_bytes;
        const size_t padded = (size_t) peer.units * LET_WIRE_UNIT_BYTES;
        const unsigned char *stream = padded > 0 ? gpu.stream + peer.stream_offset : NULL;
        size_t bad_byte = padded;
        if(padded == ((raw_bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES) * LET_WIRE_UNIT_BYTES)
        {
            for(size_t j = 0; j < padded; j++)
            {
                const unsigned char expected = j < nr ? pk.wire_kinds[j]
                    : j < raw_bytes ? pk.wire_payload[j - nr] : 0;
                if(stream[j] != expected) {bad_byte = j; break;}
            }
        }
        else {match = false;}
        if(!match || enc.total_records != peer.records || headers_done != peer.headers || bad_byte < padded)
        {
            printf("LET_GPU_VERIFY_BITWISE MISMATCH [native stream] rank=%d peer=%d "
                   "cpu_records=%d gpu_records=%d cpu_headers=%d gpu_headers=%d "
                   "cpu_raw_bytes=%zu gpu_padded_bytes=%zu first_bad_byte=%zu\n",
                   ThisTask, r, enc.total_records, peer.records, headers_done, peer.headers,
                   raw_bytes, padded, bad_byte);
            match = false;
        }
    }
    free(headers);
    free(pk.cover);
    free(pk.cover_leaves);
    free(pk.scratch);
    free(pk.scratch_cached_p);
    free(pk.relabel_map);
    free(pk.wire_kinds);
    free(pk.wire_payload);
#if TREE_LEAF_BUCKET_SIZE > 1
    free(pk.member_src);
    free(pk.member_idx);
#endif
    gpu_particles_arena_invalidate();
    if(!match) {fflush(stdout);}
    return match;
}
#endif

/* The native cover uses the reference spatial partition over leaf indices.
 *
 * Owner-built covers.  The partition reads nothing but the ordered leaf boxes, and
 * a peer's cluster records reach every sender byte for byte through the cluster
 * gather.  Each rank therefore partitions its own leaves once and ships only the
 * outcome: the final leaf order and every internal split, in pre-order.  A sender
 * rebuilds the peer's node data bottom-up from its own copy of the leaves
 * (assemble_peer).  This reproduces build() exactly when two conditions hold:
 *   - Orphan boxes match.  They come from top-node geometry, and an owner may have
 *     grown a top-leaf length (gpu_topology_grow_retained_paths) that other ranks
 *     still see as nominal until the pseudo exchange completes.  The owner ships
 *     the orphan boxes it partitioned, and the sender compares them with its own.
 *   - No signed-zero tie.  A min or max over a range does not depend on the visit
 *     order unless +0 and -0 tie for the extreme, so such a tie rejects the topology.
 * Any mismatch builds that peer locally, exactly as before. */
struct LETNativeCoverBuilder {
    using Layout = GpuLetCoverLayout;
    static constexpr int OwnerHeader = 3;      /* status (1 = usable), leaves, orphan leaves */
    static constexpr int OwnerBoxWords = 12;   /* an orphan leaf's bmin[3], bmax[3] as raw doubles */
    using Opening = GpuLetCoverOpening;
    static constexpr int AssembleDepthLimit = GpuLetCompactCover::DepthLimit;
    struct Leaf : GpuLetCoverLeaf {
        double mid[3];
        unsigned invalid;
    };
    struct Box {
        double bmin[3] = {DBL_MAX, DBL_MAX, DBL_MAX};
        double bmax[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        unsigned invalid = 0;

        template<bool reverse = false>
        void add(const Leaf &leaf)
        {
            invalid |= leaf.invalid;
            for(int d = 0; d < 3; ++d) {
                /* The right scan visits the final order backwards. On ties,
                 * pick the earlier leaf as the forward strict reduction does. */
                if(reverse ? leaf.bmin[d] <= bmin[d] : leaf.bmin[d] < bmin[d]) {bmin[d] = leaf.bmin[d];}
                if(reverse ? leaf.bmax[d] >= bmax[d] : leaf.bmax[d] > bmax[d]) {bmax[d] = leaf.bmax[d];}
            }
        }

        bool same_bits(const Box &other) const
        {
            return invalid == other.invalid && memcmp(bmin, other.bmin, sizeof(bmin)) == 0 &&
                   memcmp(bmax, other.bmax, sizeof(bmax)) == 0;
        }
    };

    /* One rank's cover leaves: its clusters, then its drift-orphan records. */
    struct Sources {
        const LETClusterWire *clusters;
        int nclusters;
        const LETOrphanRecord *orphans;
        int norphans;
    };

    struct Span {int lo, hi, escape, depth;};
    struct Reduced {Box box; Opening opening;};
    struct Scratch {
        std::vector<Leaf> leaves;   /* the first nleaves are live; never shrunk */
        size_t nleaves = 0;
        std::vector<int> idx;
        /* assemble_peer only */
        std::vector<unsigned char> seen;
        std::vector<int> kind;   /* right child, or -1 - leaf position */
    };
    Scratch &scratch;
    double *real;
    int *integer;
    size_t stride;
    GpuLetPeerCover &peer;
    const GpuPseudoTopGeometry *top_geometry;
    int *splits = nullptr;   /* owner build: receives each internal split, in pre-order */
    int nsplits = 0;

    static Sources peer_sources(int rank)
    {
        Sources src = {nullptr, 0, nullptr, 0};
        src.nclusters = let_cluster_count(rank);
        if(src.nclusters) {src.clusters = let_clusters(rank);}
        if(g_orphan_off && g_orphan_off[rank + 1] != g_orphan_off[rank]) {
            src.orphans = &let_orphan(g_orphan_off[rank]);
            src.norphans = g_orphan_off[rank + 1] - g_orphan_off[rank];
        }
        return src;
    }

    static size_t owner_words(long long nclusters, long long norphans)
    {
        const long long slots = nclusters + norphans;
        return slots > 0 ? size_t(OwnerHeader + 2 * slots + OwnerBoxWords * norphans) : 0;
    }

    /* An internal node opens on any axis its leaves leave undefined. */
    static void clamp_invalid(Box &box)
    {
        for(int d = 0; d < 3; ++d) {
            if(box.invalid & (1u << d)) {box.bmin[d] = -DBL_MAX; box.bmax[d] = DBL_MAX;}
        }
    }

    void store_box(int slot, const Box &box, double extent[3])
    {
        for(int d = 0; d < 3; ++d) {
            extent[d] = box.bmax[d] - box.bmin[d];
            real[size_t(Layout::Center + d) * stride + slot] = 0.5 * (box.bmin[d] + box.bmax[d]);
            real[size_t(Layout::Half + d) * stride + slot] = 0.5 * extent[d];
        }
    }

    void store_links(int slot, const Opening &opening, int left, int right, int escape)
    {
        real[Layout::MaxSoft * stride + slot] = opening.max_soft;
        real[Layout::MinSoft * stride + slot] = opening.min_soft;
        real[Layout::OldAcc * stride + slot] = opening.aold_min;
        integer[Layout::Left * stride + slot] = left;
        integer[Layout::Right * stride + slot] = right;
        integer[Layout::HasSink * stride + slot] = opening.has_sink;
        integer[Layout::Escape * stride + slot] = escape;
    }

    static Opening combine(const Opening &l, const Opening &r)
    {
        return {l.max_soft > r.max_soft ? l.max_soft : r.max_soft,
                l.min_soft < r.min_soft ? l.min_soft : r.min_soft,
                l.aold_min < r.aold_min ? l.aold_min : r.aold_min, l.has_sink | r.has_sink};
    }

    template<bool topology_only = false>
    Opening build(int lo, int hi, Box box, int node, int escape, int depth)
    {
        peer.max_depth = std::max(peer.max_depth, depth);
        if constexpr(topology_only) {
            if(hi - lo == 1) {return {};}
        }
        const auto &leaves = scratch.leaves;
        auto &idx = scratch.idx;
        const bool internal = hi - lo > 1;
        double extent[3];
        const int slot = peer.offset + node;
        if(internal) {clamp_invalid(box);}   /* the split below reads the clamped box */
        if constexpr(topology_only) {
            for(int d = 0; d < 3; ++d) {extent[d] = box.bmax[d] - box.bmin[d];}
        } else {
            store_box(slot, box, extent);
        }

        int left = -1, right = -1;
        Opening opening = {};
        if(internal) {
            int ax = extent[1] > extent[0] ? 1 : 0;
            if(extent[2] > extent[ax]) {ax = 2;}
            const double split = 0.5 * (box.bmin[ax] + box.bmax[ax]);
            Box lbox, rbox;
            int i = lo, j = hi - 1;
            /* Deeper peers replay on the reference path. Finish their
             * storage with bounded recursion so every uploaded link is valid. */
            while(depth < 62 && i <= j) {
                while(i <= j && leaves[idx[i]].mid[ax] < split) {lbox.add(leaves[idx[i++]]);}
                while(i <= j && leaves[idx[j]].mid[ax] >= split) {rbox.add<true>(leaves[idx[j--]]);}
                if(i < j) {
                    std::swap(idx[i], idx[j]);
                    lbox.add(leaves[idx[i++]]);
                    rbox.add<true>(leaves[idx[j--]]);
                } else if(i == j) {
                    /* An unordered centroid can stall the two-ended scan. */
                    break;
                }
            }
            int mid = i;
            if(i == j || i == lo || i == hi) {
                mid = lo + (hi - lo) / 2;
                lbox = Box{}; rbox = Box{};
                for(int k = lo; k < mid; ++k) {lbox.add(leaves[idx[k]]);}
                for(int k = mid; k < hi; ++k) {rbox.add(leaves[idx[k]]);}
            }
            if constexpr(topology_only) {
                splits[nsplits++] = mid - lo;
                build<true>(lo, mid, lbox, 0, -1, depth + 1);
                build<true>(mid, hi, rbox, 0, -1, depth + 1);
            } else {
                left = node + 1;
                right = node + 2 * (mid - lo);
                const Opening l = build(lo, mid, lbox, left, right, depth + 1);
                const Opening r = build(mid, hi, rbox, right, escape, depth + 1);
                opening = combine(l, r);
            }
        } else if constexpr(!topology_only) {
            opening = leaves[idx[lo]].opening;
        }
        if constexpr(!topology_only) {store_links(slot, opening, left, right, escape);}
        return opening;
    }

    /* Rebuild the shipped tree: a pre-order pass lays out the links, then a
     * reverse pass reduces each node from its children, which it meets just
     * before the node (left on top of right).  Fails on a malformed topology or
     * a signed-zero tie; box returns the root's unclamped reduction. */
    bool assemble(const int *perm, const int *split, int nsplit, Box &box)
    {
        const int nleaf = nsplit + 1, nodes = 2 * nleaf - 1;
        constexpr int Cap = AssembleDepthLimit + 2;   /* either stack holds at most depth + 1 entries */
        auto &kind = scratch.kind;
        kind.resize((size_t) nodes);
        Span spans[Cap];
        int top = 0, next = 0, max_depth = peer.max_depth;
        spans[top++] = {0, nleaf, -1, 0};
        for(int node = 0; node < nodes; ++node) {
            if(top == 0) {return false;}
            const Span span = spans[--top];
            if(span.depth > AssembleDepthLimit) {return false;}
            max_depth = std::max(max_depth, span.depth);
            int left = -1, right = -1;
            if(span.hi - span.lo > 1) {
                if(next >= nsplit || top + 2 > Cap) {return false;}
                const int delta = split[next++];
                if(delta <= 0 || delta >= span.hi - span.lo) {return false;}
                const int mid = span.lo + delta;
                left = node + 1;
                right = node + 2 * (mid - span.lo);
                spans[top++] = {mid, span.hi, span.escape, span.depth + 1};
                spans[top++] = {span.lo, mid, right, span.depth + 1};
                kind[(size_t) node] = right;
            } else {
                kind[(size_t) node] = -1 - span.lo;
            }
            const int slot = peer.offset + node;
            integer[Layout::Left * stride + slot] = left;
            integer[Layout::Right * stride + slot] = right;
            integer[Layout::Escape * stride + slot] = span.escape;
        }
        if(top != 0 || next != nsplit) {return false;}
        /* Reduce in place on the stack, one field at a time, so each load meets the
         * store that produced it. */
        Reduced done[Cap];
        top = 0;
        for(int node = nodes - 1; node >= 0; --node) {
            const int k = kind[(size_t) node];
            const bool internal = k >= 0;
            Reduced *out;
            if(internal) {
                if(top < 2) {return false;}
                const Reduced &l = done[top - 1];
                out = &done[top - 2];   /* the right child's entry becomes l + r */
                Box &b = out->box;
                bool tie = false;
                for(int d = 0; d < 3; ++d) {
                    const double rmin = b.bmin[d], rmax = b.bmax[d], lmin = l.box.bmin[d], lmax = l.box.bmax[d];
                    tie |= (rmin == lmin) & (std::signbit(rmin) != std::signbit(lmin));
                    tie |= (rmax == lmax) & (std::signbit(rmax) != std::signbit(lmax));
                    b.bmin[d] = rmin < lmin ? rmin : lmin;
                    b.bmax[d] = rmax > lmax ? rmax : lmax;
                }
                if(tie) {return false;}
                b.invalid |= l.box.invalid;
                out->opening = combine(l.opening, out->opening);
                --top;
            } else {
                if(top >= Cap) {return false;}
                const Leaf &leaf = scratch.leaves[(size_t) perm[-1 - k]];
                out = &done[top++];
                out->box = Box{};
                out->box.add(leaf);
                out->opening = leaf.opening;
            }
            double extent[3];
            const int slot = peer.offset + node;
            if(internal && out->box.invalid) {
                Box clamped = out->box;
                clamp_invalid(clamped);
                store_box(slot, clamped, extent);
            } else {
                store_box(slot, out->box, extent);
            }
            real[Layout::MaxSoft * stride + slot] = out->opening.max_soft;
            real[Layout::MinSoft * stride + slot] = out->opening.min_soft;
            real[Layout::OldAcc * stride + slot] = out->opening.aold_min;
            integer[Layout::HasSink * stride + slot] = out->opening.has_sink;
        }
        if(top != 1) {return false;}
        peer.max_depth = max_depth;
        box = done[0].box;
        return true;
    }

    static void load_cluster(const LETClusterWire &w, GpuLetCoverLeaf &leaf)
    {
        std::copy_n(w.bmin, 3, leaf.bmin);
        std::copy_n(w.bmax, 3, leaf.bmax);
        double ms = 0.0; int hs = 0;
        let_cluster_unpack_wire(&w, &ms, &hs);
        leaf.opening = {ms > 0.0 ? ms : 0.0, w.min_soft, w.min_OldAcc * g_let_open.err_tol_force_acc, hs};
    }

    static void load_orphan(const LETOrphanRecord &orphan, int no, const GpuPseudoTopGeometry *geometry,
                            GpuLetCoverLeaf &leaf)
    {
        const auto node = geometry ? geometry[no - All.TreeNodeIndexBase]
                                   : GpuPseudoTopGeometry{Nodes[no].center, Nodes[no].len};
        const double h = 0.5 * (double) node.len;
        const auto &s = orphan.s;
        for(int d = 0; d < 3; ++d) {
            leaf.bmin[d] = ((double) node.center[d] - h) - s.max_displacement;
            leaf.bmax[d] = ((double) node.center[d] + h) + s.max_displacement;
        }
        double ms = 0.0;
        for(int t = 0; t < 6; ++t) {if(s.max_soft_by_type[t] > ms) {ms = s.max_soft_by_type[t];}}
        leaf.opening = {ms, s.min_soft, s.min_OldAcc * g_let_open.err_tol_force_acc, s.has_sink};
    }

    static bool owner_header_valid(const Sources &src, const int *topo, size_t words, int nleaf)
    {
        return nleaf > 0 && topo && words == owner_words(src.nclusters, src.norphans) &&
               topo[0] == 1 && topo[1] == nleaf && topo[2] == nleaf - src.nclusters &&
               topo[2] >= 0 && topo[2] <= src.norphans;
    }

    /* Load a rank's leaves in cover order and return the root box; a direct
     * cover also gets its root stub. */
    template<bool partition = true>
    Box gather(const Sources &src, bool direct)
    {
        const int nleaf = (peer.spatial_count + 1) / 2;
        /* Leaves are written in place: copying a freshly built one stalls store forwarding. */
        const size_t slots = (size_t) std::max(nleaf, src.nclusters + src.norphans);
        if(scratch.leaves.size() < slots) {scratch.leaves.resize(slots);}
        if constexpr(partition) {
            scratch.idx.clear();
            scratch.idx.reserve(nleaf);
        }
        size_t count = 0;
        Box root;
        auto append = [&](Leaf &leaf) {
            if(direct) {
                auto &stub = peer.root;
                const auto &o = leaf.opening;
                if(o.max_soft > stub.max_soft) {stub.max_soft = o.max_soft;}
                if(o.min_soft < stub.min_soft) {stub.min_soft = o.min_soft;}
                if(o.aold_min < stub.aold_min) {stub.aold_min = o.aold_min;}
                stub.has_sink |= o.has_sink;
            }
            leaf.invalid = 0;
            for(int d = 0; d < 3; ++d) {
                if constexpr(partition) {leaf.mid[d] = 0.5 * (leaf.bmin[d] + leaf.bmax[d]);}
                if(!(std::isfinite(leaf.bmin[d]) && std::isfinite(leaf.bmax[d]) && leaf.bmin[d] <= leaf.bmax[d]))
                    {leaf.invalid |= 1u << d;}
            }
            root.add(leaf);
            if constexpr(partition) {scratch.idx.push_back((int) count);}
            ++count;
        };
        for(int k = 0; k < src.nclusters; ++k) {
            Leaf &leaf = scratch.leaves[count];
            load_cluster(src.clusters[k], leaf);
            append(leaf);
        }
        for(int k = 0; k < src.norphans; ++k) {
            const auto &orphan = src.orphans[k];
            const int no = let_cover_orphan_node(orphan.topleaf);
            if(no < 0) {continue;}
            Leaf &leaf = scratch.leaves[count];
            load_orphan(orphan, no, top_geometry, leaf);
            append(leaf);
        }
        scratch.nleaves = count;
        if(direct) {
            peer.root.c0 = nleaf > 1 ? -2 : -1;
            for(int d = 0; d < 3; ++d) {
                peer.root.cen[d] = 0.5 * (root.bmin[d] + root.bmax[d]);
                peer.root.half[d] = 0.5 * (root.bmax[d] - root.bmin[d]);
            }
        }
        return root;
    }

    void build_peer(const Sources &src, bool direct)
    {
        if(!peer.spatial_count) {return;}
        const Box root = gather(src, direct);
        build(0, (peer.spatial_count + 1) / 2, root, 0, -1, 0);
    }

    /* Fill this peer from the owner's topology (words long). Leaves the peer as
     * it found it and returns false whenever build_peer could differ. */
    bool assemble_peer(const Sources &src, bool direct, const int *topo, size_t words)
    {
        const int nleaf = (peer.spatial_count + 1) / 2;
        if(!owner_header_valid(src, topo, words, nleaf)) {return false;}
        const GpuLetPeerCover saved = peer;
        const Box root = gather<false>(src, direct);
        bool ok = scratch.nleaves == (size_t) nleaf;
        /* The partition read the owner's orphan boxes; they must be ours too. */
        const int *boxes = topo + OwnerHeader + 2 * (src.nclusters + src.norphans);
        for(int v = 0; ok && v < topo[2]; ++v) {
            const Leaf &leaf = scratch.leaves[(size_t) (src.nclusters + v)];
            const int *b = boxes + (size_t) v * OwnerBoxWords;
            ok = memcmp(b, leaf.bmin, sizeof(leaf.bmin)) == 0 &&
                 memcmp(b + OwnerBoxWords / 2, leaf.bmax, sizeof(leaf.bmax)) == 0;
        }
        const int *perm = topo + OwnerHeader;
        if(ok) {
            scratch.seen.assign((size_t) nleaf, 0);
            for(int k = 0; ok && k < nleaf; ++k) {
                const int p = perm[k];
                ok = p >= 0 && p < nleaf && !scratch.seen[(size_t) p];
                if(ok) {scratch.seen[(size_t) p] = 1;}
            }
        }
        if(ok) {
            Box box;
            ok = assemble(perm, perm + nleaf, nleaf - 1, box) && box.same_bits(root);
        }
        if(!ok) {peer = saved;}
        return ok;
    }
};

int gpu_let_pack_direct(const GpuLetPackInput *in, GpuLetPackOutput *out, bool refreshed);
int gpu_let_direct_chunks(int peer, const int **chunks);
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
int gpu_let_direct_census(int peer, uint64_t *header_bytes, int *topology);
#endif
int gpu_let_direct_topleaves(int *pairs, int count, int base, bool redirect, bool has_subtree = false,
                              bool *capacity_refused = nullptr);
int gpu_let_finalize_device_topleaves();
static bool let_has_host_aos();

/* Owner-built cover topologies (see LETNativeCoverBuilder), gathered after the clusters. */
static std::vector<int> g_my_cover_topo;
static int g_my_cover_depth;
static int *g_cover_topo_all = NULL;
static int g_cover_topo_all_cap = 0;
static std::vector<int> g_cover_topo_rc, g_cover_topo_off;
static bool g_cover_topo_ready = false;
static const int *g_node_topology = nullptr;

struct LetNodeOrphanBox {
    double bmin[3], bmax[3];
    bool valid;
};

struct LetNodeOwnerCover {
    GpuLetPeerCover peer;
    bool assembled;
};

struct LetNodeCovers {
    const LetNodeOwnerCover *owners = nullptr;
    const LetNodeOrphanBox *boxes = nullptr;
    const double *real = nullptr;
    const int *integer = nullptr;
    size_t stride = 0;
    bool pinned = false;
};
static LetNodeCovers g_node_covers;

static bool let_node_cover_peer_matches(int owner, const GpuLetPeerCover &peer,
                                        const GpuPseudoTopGeometry *geometry)
{
    using Builder = LETNativeCoverBuilder;
    if(!g_node_covers.owners) {return false;}
    const auto &shared = g_node_covers.owners[owner];
    if(shared.peer.spatial_count != peer.spatial_count) {return false;}
    /* Sparse cluster demand is local. Another rank's request must not add
     * cluster leaves to a cover that this rank built from orphans alone. */
    if(let_cluster_count(owner) != g_cluster_off[owner + 1] - g_cluster_off[owner]) {return false;}
    for(int k = g_orphan_off[owner]; k < g_orphan_off[owner + 1]; ++k) {
        const auto &orphan = let_orphan(k);
        const int node = let_cover_orphan_node(orphan.topleaf);
        const auto &box = g_node_covers.boxes[k];
        if((node >= 0) != box.valid) {return false;}
        if(node >= 0) {
            GpuLetCoverLeaf leaf;
            Builder::load_orphan(orphan, node, geometry, leaf);
            if(memcmp(box.bmin, leaf.bmin, sizeof(box.bmin)) ||
               memcmp(box.bmax, leaf.bmax, sizeof(box.bmax))) {return false;}
        }
    }
    return true;
}

static bool let_bind_node_covers_direct(std::vector<GpuLetPeerCover> &peers, bool direct,
                                        const GpuPseudoTopGeometry *geometry, int ncover,
                                        unsigned long long &owner_used)
{
    using Layout = GpuLetCoverLayout;
    if(!g_node_covers.owners || !g_node_covers.real || !g_node_covers.integer || !g_node_covers.stride) {
        return false;
    }
    if(g_node_covers.stride > (size_t) INT_MAX ||
       g_node_covers.stride > GIZMO_LET_HOST_COVER_CAP / Layout::BytesPerNode ||
       g_node_covers.stride > (size_t) ncover + (size_t) ncover / 4 + 4096) {
        return false;
    }
    unsigned long long used = 0;
    for(int r = 0; r < NTask; ++r) {
        if(!peers[(size_t) r].spatial_count) {continue;}
        if(!let_node_cover_peer_matches(r, peers[(size_t) r], geometry)) {return false;}
        const auto &shared = g_node_covers.owners[r];
        if(shared.peer.offset < 0 ||
           (size_t) shared.peer.offset + (size_t) shared.peer.spatial_count > g_node_covers.stride) {
            return false;
        }
        used += shared.assembled ? 1ULL : 0ULL;
    }
    for(int r = 0; r < NTask; ++r) {
        if(!peers[(size_t) r].spatial_count) {continue;}
        const auto &shared = g_node_covers.owners[r];
        peers[(size_t) r].offset = shared.peer.offset;
        peers[(size_t) r].max_depth = shared.peer.max_depth;
        if(direct) {peers[(size_t) r].root = shared.peer.root;}
    }
    owner_used = used;
    return true;
}

static bool let_copy_node_cover(int owner, GpuLetPeerCover &peer, bool direct,
                                const GpuPseudoTopGeometry *geometry, double *real, int *integer,
                                size_t stride, bool &assembled)
{
    using Layout = GpuLetCoverLayout;
    if(!let_node_cover_peer_matches(owner, peer, geometry)) {return false;}
    const auto &shared = g_node_covers.owners[owner];
    const size_t count = peer.spatial_count;
    const size_t src = shared.peer.offset, dst = peer.offset;
    for(int f = 0; f < Layout::RealFields; ++f) {
        memcpy(real + f * stride + dst, g_node_covers.real + f * g_node_covers.stride + src, count * sizeof(double));
    }
    for(int f = 0; f < Layout::IntFields; ++f) {
        memcpy(integer + f * stride + dst, g_node_covers.integer + f * g_node_covers.stride + src, count * sizeof(int));
    }
    peer.max_depth = shared.peer.max_depth;
    if(direct) {peer.root = shared.peer.root;}
    assembled = shared.assembled;
    return true;
}
static unsigned long long g_let_cover_owner_used, g_let_cover_owner_local;

static const int *let_owner_cover_topology(int rank, size_t *words)
{
    if(!g_cover_topo_ready || rank < 0 || rank >= NTask || g_cover_topo_rc[(size_t) rank] <= 0) {return nullptr;}
    *words = (size_t) g_cover_topo_rc[(size_t) rank];
    return (g_node_topology ? g_node_topology : g_cover_topo_all) + g_cover_topo_off[(size_t) rank];
}

/* Stage the canonical inputs without building any host BVH nodes. A
 * single unavailable peer sends the whole batch through the host builder. */
static void let_stage_compact_covers(unsigned char *&data, GpuLetCompactCover &layout, size_t ncover,
                                    const std::vector<GpuLetPeerCover> &peers,
                                    const GpuPseudoTopGeometry *geometry, int n_workers)
{
    using Builder = LETNativeCoverBuilder;
    if(!ncover || !g_cover_topo_ready) {return;}
    layout = {NTask, 0};
    for(int r = 0; r < NTask; ++r) {
        const int nleaf = (peers[r].spatial_count + 1) / 2;
        if(!nleaf) {continue;}
        size_t words = 0;
        const int *topo = let_owner_cover_topology(r, &words);
        if(!Builder::owner_header_valid(Builder::peer_sources(r), topo, words, nleaf)) {return;}
        layout.nleaves += nleaf;
    }
    if(layout.device_bytes(ncover) > GpuLetCompactCover::DeviceCap) {return;}
    data = gpu_let_compact_cover_acquire(layout.bytes(), ncover);
    if(!data) {return;}
    auto *desc = layout.peers(data);
    int offset = 0;
    for(int r = 0; r < NTask; ++r) {
        desc[r] = {peers[r], offset};
#ifdef LET_GPU_VERIFY_BITWISE
        if(peers[r].spatial_count) {desc[r].cover.root = let_empty_rank_cover_root();}
#endif
        offset += (peers[r].spatial_count + 1) / 2;
    }
    int invalid = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_workers) reduction(|:invalid)
#endif
    for(int r = 0; r < NTask; ++r) {
        const int nleaf = (desc[r].cover.spatial_count + 1) / 2;
        if(!nleaf) {continue;}
        auto *leaf = layout.leaves(data) + desc[r].leaf_offset;
        auto *order = layout.topology(data) + desc[r].leaf_offset;
        const auto src = Builder::peer_sources(r);
        size_t words = 0;
        const int *owner = let_owner_cover_topology(r, &words);
        const int *perm = owner + Builder::OwnerHeader;
        const int *boxes = perm + 2 * (src.nclusters + src.norphans);
        int count = src.nclusters;
        for(int k = 0; k < count; ++k) {Builder::load_cluster(src.clusters[k], leaf[k]);}
        for(int k = 0; k < src.norphans; ++k) {
            const auto &orphan = src.orphans[k];
            const int no = let_cover_orphan_node(orphan.topleaf);
            if(no < 0) {continue;}
            if(count >= nleaf) {invalid = 1; break;}
            const auto &box = leaf[count];
            Builder::load_orphan(orphan, no, geometry, leaf[count]);
            const int *b = boxes + size_t(count - src.nclusters) * Builder::OwnerBoxWords;
            if(memcmp(b, box.bmin, sizeof(box.bmin)) != 0 ||
               memcmp(b + Builder::OwnerBoxWords / 2, box.bmax, sizeof(box.bmax)) != 0) {invalid = 1;}
            ++count;
        }
        if(count != nleaf) {invalid = 1;}
        /* Reuse the split field to detect duplicates before copying splits. */
        for(int k = 0; k < nleaf; ++k) {order[k].left_leaves = 0;}
        for(int k = 0; k < nleaf; ++k) {
            const int p = perm[k];
            if(p < 0 || p >= nleaf || order[p].left_leaves) {invalid = 1; break;}
            order[p].left_leaves = 1;
            order[k].leaf = p;
        }
        for(int k = 0; k < nleaf - 1; ++k) {order[k].left_leaves = perm[nleaf + k];}
        order[nleaf - 1].left_leaves = 0;
    }
    if(invalid) {gpu_let_compact_cover_release(); data = nullptr;}
}

#ifdef LET_GPU_VERIFY_BITWISE
/* Rebuild an assembled peer locally and compare every slot, link and the root stub.
 * The local build is kept either way. */
static bool let_verify_owner_cover(LETNativeCoverBuilder &builder, int rank, bool direct,
                                   const GpuLetPeerCover &before)
{
    using Layout = GpuLetCoverLayout;
    auto &peer = builder.peer;
    const size_t n = (size_t) peer.spatial_count, stride = builder.stride, offset = (size_t) peer.offset;
    static thread_local std::vector<double> real;
    static thread_local std::vector<int> integer;
    real.resize(n * Layout::RealFields);
    integer.resize(n * Layout::IntFields);
    for(int f = 0; f < Layout::RealFields; ++f)
        {memcpy(&real[f * n], builder.real + f * stride + offset, n * sizeof(double));}
    for(int f = 0; f < Layout::IntFields; ++f)
        {memcpy(&integer[f * n], builder.integer + f * stride + offset, n * sizeof(int));}
    const GpuLetPeerCover assembled = peer;
    peer = before;
    builder.build_peer(LETNativeCoverBuilder::peer_sources(rank), direct);
    bool same = assembled.max_depth == peer.max_depth;
    if(direct) {
        const auto &a = assembled.root, &b = peer.root;
        same = same && a.c0 == b.c0 && a.has_sink == b.has_sink &&
               memcmp(a.cen, b.cen, sizeof(a.cen)) == 0 && memcmp(a.half, b.half, sizeof(a.half)) == 0 &&
               memcmp(&a.max_soft, &b.max_soft, sizeof(double)) == 0 &&
               memcmp(&a.min_soft, &b.min_soft, sizeof(double)) == 0 &&
               memcmp(&a.aold_min, &b.aold_min, sizeof(double)) == 0;
    }
    for(int f = 0; same && f < Layout::RealFields; ++f)
        {same = memcmp(&real[f * n], builder.real + f * stride + offset, n * sizeof(double)) == 0;}
    for(int f = 0; same && f < Layout::IntFields; ++f)
        {same = memcmp(&integer[f * n], builder.integer + f * stride + offset, n * sizeof(int)) == 0;}
    if(!same) {
        printf("LET_GPU_VERIFY_BITWISE MISMATCH [owner cover] rank=%d peer=%d nodes=%zu depth=%d/%d\n",
               ThisTask, rank, n, assembled.max_depth, peer.max_depth);
    }
    return same;
}
#endif

static int let_try_pack_native(int n_workers, int n_cover_dest, bool split_all,
                               const LETPerRankPayload *payloads, const std::vector<int> &own_topleaves,
                               const std::vector<int> &heavy_dests, const LETSourceRange *source_root,
                               GpuLetPackOutput *output, unsigned char **send, LETSubtreeHeader **headers,
                               int *records, int *units, int *header_count, size_t *payload_bytes,
                               std::vector<long long> *open_history, long long *wire_bytes, bool direct = false, bool refreshed = false,
                               const int *device_weights = nullptr)
{
    const double begin = my_second();
    const int n_own = (int) own_topleaves.size();
    std::vector<GpuLetTopLeaf> top;
    std::vector<GpuLetRun> runs;
    std::vector<GpuLetPeerCover> peers;
    std::vector<int> peer_flags;
    const bool device_tree = direct && !let_has_host_aos();
    const bool needs_geometry = device_tree && g_orphan_off && g_orphan_off[NTask];
    const auto *top_geometry = needs_geometry ? force_exchange_pseudodata_top_geometry() : nullptr;
    if(needs_geometry && !top_geometry)
        {return let_native_decline(GpuLetDeclineAvail);}
    using Cover = GpuLetCoverLayout;
    struct CoverBorrow {
        double *real = nullptr;
        int *integer = nullptr;
        ~CoverBorrow() {if(real) {gpu_let_pack_cover_release();}}
    } cover;
    struct CompactBorrow {
        unsigned char *data = nullptr;
        ~CompactBorrow() {clear();}
        void clear() {if(data) {gpu_let_compact_cover_release(); data = nullptr;}}
    } compact;
    GpuLetCompactCover compact_layout = {};
    int ncover = 0;
    try
    {
        top.reserve(own_topleaves.size());
        for(int i : own_topleaves) {top.push_back({i, DomainNodeIndex[i]});}
        const int n_split = split_all ? n_cover_dest : (int) heavy_dests.size();
        std::vector<int> bounds;
        if(n_split > 0) {bounds = let_pack_run_bounds(n_workers, n_split, own_topleaves.data(), n_own, !split_all, device_weights);}
        peers.resize((size_t) NTask);
        peer_flags.resize((size_t) NTask);
#ifndef SUBFIND
        const int range_flag = (source_root || (direct && n_own > 1 && let_cover_bounds_enabled(0))) ? GpuLetRunRange : 0;
#else
        const int range_flag = 0;
#endif
        const bool check_root = source_root && source_root->can_prune;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_workers)
#endif
        for(int r = 0; r < NTask; r++)
        {
            if(r == ThisTask || !payloads[r].has_cover) {continue;}
            const bool split = split_all || std::find(heavy_dests.begin(), heavy_dests.end(), r) != heavy_dests.end();
            const bool lazy = !split && n_own > 1;
            auto &peer = peers[(size_t) r];
            int &flags = peer_flags[(size_t) r];
            flags = range_flag | (lazy ? GpuLetRunLazy : 0);
            if(direct) {peer.root = let_empty_rank_cover_root(); continue;}
            if(!lazy && !check_root) {continue;}
            const int nleaf = let_compute_rank_root_agg(r, &peer.root);
            /* An eager run may bypass range pruning if its spatial tree reaches
             * depth 62. With at most 62 leaves we can rule that out before building it. */
            if(check_root && nleaf > 0 && (lazy || nleaf <= 62))
            {
                const auto &b = source_root->bounds;
                double lower[3], upper[3];
                if(let_source_cover_distances(g_let_open, b, peer.root, lower, upper, !lazy && nleaf > 1))
                {
                    LETPackContext probe = {};
                    probe.open = g_let_open;
                    if(!let_source_bound_opens(&probe, peer.root, lower, b.max_len, b.max_mass, b.max_soft, b.has_sink))
                        {flags |= GpuLetRunRootClosed;}
                }
            }
        }
        size_t cover_capacity = 0;
        for(int r = 0; r < NTask; r++)
        {
            if(r == ThisTask || !payloads[r].has_cover) {continue;}
            const size_t ncl = let_cluster_count(r);
            const int flags = peer_flags[(size_t) r];
            size_t nleaf = 0;
            if(!(flags & GpuLetRunRootClosed)) {
                nleaf = ncl;
                if(g_orphan_off) {
                    for(int k = g_orphan_off[r]; k < g_orphan_off[r + 1]; ++k) {
                        const int node = let_cover_orphan_node(let_orphan(k).topleaf);
                        if(node < 0) {continue;}
                        if(top_geometry && node - All.TreeNodeIndexBase >= NTopnodes)
                            {return let_native_decline(GpuLetDeclineFrontier);}
                        ++nleaf;
                    }
                }
            }
            const size_t spatial_nodes = nleaf ? 2 * nleaf - 1 : 0;
            if(spatial_nodes > GIZMO_LET_HOST_COVER_CAP / Cover::BytesPerNode - cover_capacity)
            {
                return let_native_decline(GpuLetDeclineCoverCap);
            }
            peers[(size_t) r].offset = (int) cover_capacity;
            peers[(size_t) r].spatial_count = (int) spatial_nodes;
            cover_capacity += spatial_nodes;
            if(split_all || std::find(heavy_dests.begin(), heavy_dests.end(), r) != heavy_dests.end())
            {
                for(size_t k = 1; k < bounds.size(); k++)
                    {runs.push_back({r, bounds[k - 1], bounds[k], flags});}
            }
            else
            {
                runs.push_back({r, 0, n_own, flags});
            }
        }
        if(runs.empty() || runs.size() > INT_MAX) {return let_native_decline(GpuLetDeclineFrontier);}
        ncover = (int) cover_capacity;
    }
    catch(const std::bad_alloc &)
    {
        return let_native_decline(GpuLetDeclineAlloc);
    }

    unsigned long long owner_used = 0, owner_local = 0;
    bool direct_node_covers = false;
#if !defined(LET_GPU_VERIFY_BITWISE)
    if(ncover > 0) {
        direct_node_covers = let_bind_node_covers_direct(peers, direct, top_geometry, ncover, owner_used);
    }
#endif
    try {
#ifdef LET_GPU_VERIFY_BITWISE
        /* The wire verifier uses the staged dispatcher. Exercise compact
         * assembly there too so its output goes through the same comparison. */
        const bool try_compact = true;
#else
        const bool try_compact = direct && !direct_node_covers;
#endif
        if(try_compact) {let_stage_compact_covers(compact.data, compact_layout, ncover, peers, top_geometry, n_workers);}
    }
    catch(const std::bad_alloc &)
    {
        return let_native_decline(GpuLetDeclineAlloc);
    }

#ifdef LET_GPU_VERIFY_BITWISE
    std::vector<LETCoverNode> compact_verify_roots;
#endif
    const auto build_host_covers = [&]() {
        if(device_tree) {++g_let_host_fallbacks;}
#ifdef LET_GPU_VERIFY_BITWISE
        if(compact.data) {compact_verify_roots.resize(NTask);}
#endif
        if(!gpu_let_pack_cover_acquire(ncover, &cover.real, &cover.integer)) {return false;}
        int cover_oom = 0, cover_mismatch = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_workers) reduction(|:cover_oom, cover_mismatch) reduction(+:owner_used, owner_local)
#endif
        for(int r = 0; r < NTask; r++)
        {
            auto &peer = peers[(size_t) r];
            if(!peer.spatial_count) {continue;}
            try {
                static thread_local LETNativeCoverBuilder::Scratch scratch;
                LETNativeCoverBuilder builder{scratch, cover.real, cover.integer, size_t(ncover), peer, top_geometry};
                size_t words = 0;
                const int *topo = let_owner_cover_topology(r, &words);
#ifdef LET_GPU_VERIFY_BITWISE
                const GpuLetPeerCover before = peer;
                if(compact.data) {
                    GpuLetPeerCover stub = before;
                    stub.root = let_empty_rank_cover_root();
                    LETNativeCoverBuilder reference{scratch, nullptr, nullptr, 0, stub, top_geometry};
                    reference.gather(LETNativeCoverBuilder::peer_sources(r), true);
                    compact_verify_roots[r] = stub.root;
                }
#endif
                const auto src = LETNativeCoverBuilder::peer_sources(r);
                bool assembled = false;
                const bool shared = let_copy_node_cover(r, peer, direct, top_geometry,
                                                        cover.real, cover.integer, ncover, assembled);
                if(!shared) {
                    assembled = topo && builder.assemble_peer(src, direct, topo, words);
                    if(!assembled) {builder.build_peer(src, direct);}
                }
                owner_used += assembled;
                owner_local += !assembled && topo;
#ifdef LET_GPU_VERIFY_BITWISE
                if((assembled || shared) && !let_verify_owner_cover(builder, r, direct, before)) {cover_mismatch = 1;}
#endif
            }
            catch(const std::bad_alloc &) {cover_oom = 1;}
        }
        if(cover_mismatch) {fflush(stdout);}
        return !cover_oom;
    };

#ifdef LET_GPU_VERIFY_BITWISE
    const bool need_host_covers = true;
#else
    const bool need_host_covers = !compact.data && !direct_node_covers;
#endif
    try {
        if(need_host_covers && !build_host_covers()) {return let_native_decline(GpuLetDeclineCoverOom);}
    } catch(const std::bad_alloc &) {
        return let_native_decline(GpuLetDeclineCoverOom);
    }

    GpuLetPackInput input = {};
    input.top = top.data(); input.runs = runs.data(); input.peers = peers.data();
    if(direct_node_covers) {
        input.cover_real = g_node_covers.real;
        input.cover_int = g_node_covers.integer;
        input.ncover = (int) g_node_covers.stride;
        input.cover_host_pageable = g_node_covers.pinned ? 0 : 1;
    } else {
        input.cover_real = cover.real;
        input.cover_int = cover.integer;
        input.ncover = ncover;
    }
    input.ranges = source_root;
    input.compact_cover = compact.data; input.compact_cover_leaves = compact_layout.nleaves;
#ifdef LET_GPU_VERIFY_BITWISE
    input.compact_verify_roots = compact_verify_roots.data();
#endif
    input.ntop = n_own; input.nruns = (int) runs.size(); input.nranks = NTask;
    input.ti_build = All.Ti_Current; input.lifetime_dti = tree_lifetime_dti(); input.lifetime_drift = tree_lifetime_drift();
    input.rcut = g_let_open.rcut; input.rcut2 = g_let_open.rcut2;
    input.err_tol_force_acc = g_let_open.err_tol_force_acc; input.theta = All.ErrTolTheta;
    std::copy_n(g_let_open.periodic_half, 3, input.periodic_half);
    input.cover_half_limit = g_let_open.cover_half_limit;
    input.first_step = g_let_open.is_first_step; input.bounds_enabled = g_let_open.cover_bounds_enabled;
    double build_s = timediff(begin, my_second());
    double cover_gpu_s = 0;
    force_exchange_pseudodata_progress();
    const auto pack = [&]() {
        return direct ? gpu_let_pack_direct(&input, output, refreshed) : gpu_let_pack_native(&input, output);
    };
    int rc = pack();
    if(compact.data) {
        compact.clear();
        input.compact_cover = nullptr;
        cover_gpu_s = output->cover_gpu_s;
        if(output->cover_gpu_ok) {
            owner_used = (unsigned long long) (2LL * compact_layout.nleaves - ncover);
            owner_local = 0;
            if(ThisTask == 0) {++g_let_cover_gpu_ok;}
        } else if(output->cover_retry_host && !gizmo_controlled_stop_local_reason()) {
            force_exchange_pseudodata_progress();
            const double t_host = my_second();
            if(!need_host_covers && !build_host_covers()) {return let_native_decline(GpuLetDeclineCoverOom);}
            input.cover_real = cover.real;
            input.cover_int = cover.integer;
            build_s += timediff(t_host, my_second());
            rc = pack();
        }
    }
    if(ThisTask == 0) {
        g_let_cover_host_s += build_s;
        g_let_cover_gpu_s += cover_gpu_s;
        g_let_cover_owner_used += owner_used;
        g_let_cover_owner_local += owner_local;
    }
    force_exchange_pseudodata_progress();
    if(direct) {
        if(rc == 1 && open_history->size() == (size_t) NTask) {
            for(size_t k = 0; k < runs.size(); ++k) {
                (*open_history)[runs[k].peer] += (long long) output->open_tests[k];
            }
        }
        return rc;
    }
#ifdef LET_GPU_VERIFY_BITWISE
    if(rc == 1)
    {
        if(!let_verify_native_pack(input, *output, own_topleaves.data()))
        {
            gpu_let_pack_native_release(output->lease);
            output->lease = 0;
            g_let_pack_oom = 1;   /* complete the common exchange before stopping */
            return -1;
        }
    }
#endif
    if(ThisTask == 0)
    {
        g_let_native_select_s += build_s + output->select_s;
        g_let_native_encode_s += output->encode_s;
        g_let_native_stage_s += output->stage_s;
        if(rc == 1) {g_let_native_ok++;}
        if(rc == 0) {let_native_decline(output->decline);}
        printf("..LET Wave61B-v4 rc=%d build_ms=%.3f h2d_ms=%.3f seed_ms=%.3f bfs_ms=%.3f cert_ms=%.3f order_ms=%.3f enc_ms=%.3f d2h_ms=%.3f "
               "cover_bytes=%zu levels=%d tasks=%d tests=%llu cert_tests=%llu replay_peers=%d hint=%d lazy=%d depth=%d topology=%d\n",
               rc, 1e3 * build_s, 1e3 * output->h2d_s, 1e3 * output->seed_s, 1e3 * output->bfs_s,
               1e3 * output->cert_s, 1e3 * output->order_s, 1e3 * output->encode_s,
               1e3 * output->stage_s, size_t(ncover) * Cover::BytesPerNode, output->levels, output->tasks,
               (unsigned long long) output->tests, (unsigned long long) output->cert_tests, output->replayed,
               output->replay_hint, output->replay_lazy, output->replay_depth, output->replay_topology);
    }
    if(rc != 1) {return rc;}

    g_let_leaves_plain += output->leaves_plain;
    g_let_leaves_rt += output->leaves_rt;
    g_let_leaves_compact += output->leaves_compact;
    g_let_leaves_full += output->leaves_full;
    for(size_t k = 0; k < runs.size(); k++)
    {
        const long long tests = (long long) output->open_tests[k];
        g_let_open_evals += tests;
        if(!output->peers[runs[k].peer].replay && open_history->size() == (size_t) NTask)
            {(*open_history)[(size_t) runs[k].peer] += tests;}
    }
    if(ThisTask == 0) {g_let_native_open_tests += (unsigned long long) g_let_open_evals;}
    for(int r = 0; r < NTask; r++)
    {
        const auto &peer = output->peers[r];
        records[r] = peer.records;
        units[r] = peer.units;
        header_count[r] = peer.headers;
        if(peer.units > 0)
        {
            send[r] = const_cast<unsigned char *>(output->stream + peer.stream_offset);
            const size_t stream_bytes = (size_t) peer.units * LET_WIRE_UNIT_BYTES;
            payload_bytes[r] = stream_bytes - (size_t) peer.records;
            *wire_bytes += stream_bytes;
        }
        if(peer.headers > 0)
        {
            headers[r] = const_cast<LETSubtreeHeader *>(output->headers + peer.header_offset);
            *wire_bytes += (long long) peer.headers * sizeof(LETSubtreeHeader);
        }
    }
    return 1;
}

extern "C" int let_pack_for_rank(struct LETPackContext *pk, int R,
                                  const struct LETPerRankPayload *all_ranks,
                                  const int *own_topleaves, int n_own_topleaves,
                                  struct LETNodeWire **out_buf,
                                  int *out_capacity,
                                  struct LETSubtreeHeader **out_hdr_buf,
                                  int *out_hdr_capacity,
                                  int *out_hdr_count)
{
    /* No-real-receiver guard: ship nothing to a receiver with no local cover at all (no owned
     * topleaves -> degenerate origin bbox).  Inactive particles still count; only a rank with
     * zero local cover is skipped.  Without this the all-local cover would over-open the whole
     * tree for an empty rank (its min_OldAcc==0 makes the relative criterion open everything). */
    if(!all_ranks[R].has_cover)
    {
        *out_hdr_count = 0;
        return 0;
    }
    /* Build R's cluster cover tree (file-scope pk->cover*, consumed by
     * let_node_essential_for_rank during this receiver's pack). R's clusters span all of
     * R's particles. */
    let_build_cover_tree(pk, R);
    if(pk->pack_oom) {*out_hdr_count = 0; return 0;}
    return let_pack_topleaves(pk, own_topleaves, 0, n_own_topleaves, out_buf, out_capacity, out_hdr_buf, out_hdr_capacity, out_hdr_count);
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
/* Host-side provenance of installed foreign slots for targeted on-demand LET patching:
 * g_foreign_remote_id maps each foreign slot to the sender's local node index (>= TreeNodeIndexBase)
 * or head particle (-1 - head for truncated leaf-bucket aggregates); g_foreign_slot_prefix and
 * g_patch_slot_ranges map each foreign slot back to its owning sender rank. */
static std::vector<int> g_foreign_remote_id;
static unsigned char *g_flat_recv_pinned = NULL;
static size_t g_flat_recv_pinned_cap = 0;
static long long g_flat_recv_pinned_allocs = 0;

extern "C" size_t gpu_let_install_pinned_bytes(void);
extern "C" size_t let_mpi_recv_pinned_bytes(void) {return g_flat_recv_pinned_cap;}

static unsigned char *let_flat_recv_get_pinned(size_t need)
{
    const size_t reserved = gpu_let_pack_pinned_bytes() + gpu_let_install_pinned_bytes();
    const size_t cap = reserved < GIZMO_LET_TOTAL_PIN_CAP ? GIZMO_LET_TOTAL_PIN_CAP - reserved : 0;
    if(need > cap) {return NULL;}
    if(g_flat_recv_pinned_cap >= need) {return g_flat_recv_pinned;}
    const size_t gran = 4ULL * 1024 * 1024;
    const size_t grow = std::max(need, g_flat_recv_pinned_cap + g_flat_recv_pinned_cap / 4);
    const size_t want = std::min(cap, ((grow + gran - 1) / gran) * gran);
    /* The receive slab is idle between rounds. Replace it within the shared budget. */
    gizmo_gpu_free_pinned_host(g_flat_recv_pinned);
    g_flat_recv_pinned = (unsigned char *) gizmo_gpu_alloc_pinned_host(want, "LET_flat_recv_pinned");
    g_flat_recv_pinned_cap = g_flat_recv_pinned ? want : 0;
    if(g_flat_recv_pinned) {g_flat_recv_pinned_allocs++;}
    return g_flat_recv_pinned;
}
/* The direct decoder publishes provenance to the host as each chunk completes. */
static bool g_foreign_remote_ids_on_host = false;
static int g_foreign_aos_lazy = 0;
static const void *g_foreign_aos_lazy_nodes = NULL;
static const void *g_foreign_aos_lazy_mirror = NULL;
static long g_foreign_aos_lazy_generation = -1;
static unsigned long long g_foreign_aos_mat_count = 0;
static int g_let_recv_buf_is_pinned = 0;

int let_foreign_device_resident_runtime(void)
{
#if LET_FOREIGN_NODES_DEVICE_RESIDENT
    return (!gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent() && gpu_tree_uses_staged_aos_writeback());
#else
    return 0;
#endif
}

int let_foreign_aos_is_lazy(void)
{
    if(!g_foreign_aos_lazy) {return 0;}
    const struct gpu_gravity_tree_soa_t *m = gpu_gravity_tree_soa();
    if((const void *)Nodes_base != g_foreign_aos_lazy_nodes || force_treebuild_generation() != g_foreign_aos_lazy_generation
       || !m || (const void *)m->center != g_foreign_aos_lazy_mirror) {g_foreign_aos_lazy = 0; return 0;}
    return 1;
}

unsigned long long let_foreign_aos_mat_count(void) {return g_foreign_aos_mat_count;}

int let_ensure_foreign_aos_materialized(void)
{
    if(!let_foreign_aos_is_lazy()) {return 0;}
    if(Numforeignnodes > 0 && force_tree_ensure_host_foreign_backing(Numforeignnodes) != 0) {
        gizmo_request_controlled_stop(7713, "LET: foreign AoS host backing allocation failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    g_foreign_aos_lazy_nodes = Nodes_base;
    if(gpu_let_materialize_foreign_aos_from_soa(Numforeignnodes,
                                                (g_foreign_remote_ids_on_host || g_foreign_remote_id.empty()) ? nullptr : g_foreign_remote_id.data(),
                                                (int)g_foreign_remote_id.size()) != 0) {
        gizmo_request_controlled_stop(7713, "LET: foreign AoS materialization failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    g_foreign_aos_lazy = 0;
    g_foreign_aos_mat_count++;
    return 0;
}

void let_release_foreign_receive_buffer(void)
{
    g_foreign_aos_lazy = 0;
    g_foreign_aos_lazy_nodes = NULL;
    g_foreign_aos_lazy_mirror = NULL;
    g_foreign_aos_lazy_generation = -1;
    let_invalidate_direct_refresh();
    if(g_flat_recv_pinned) {gizmo_gpu_free_pinned_host(g_flat_recv_pinned); g_flat_recv_pinned = NULL; g_flat_recv_pinned_cap = 0;}
}

/* Receiver-side refresh cache for in-place foreign LET moment refresh. */
struct LetDirectRecvRefreshCache {
    bool valid = false;
    bool has_patches = false;
    long generation = -1;
    uint64_t horizon_bin_mask = 0ULL;
    long long foreign_needed = 0;
    std::vector<int> recv_header_counts;
    std::vector<int> recv_records;
    std::vector<int> slot_prefix;
    std::vector<LETSubtreeHeader> recv_headers_flat;
    std::vector<int> recv_exit_links;
    std::vector<int> patched_topleaf_links; /* pairs [topleaf_node_abs_idx, pre_patch_nextnode] */
};
static LetDirectRecvRefreshCache g_let_recv_refresh;

void let_invalidate_direct_refresh(void)
{
    g_let_recv_refresh.valid = false;
    g_let_recv_refresh.has_patches = false;
    g_let_recv_refresh.generation = -1;
    g_let_recv_refresh.patched_topleaf_links.clear();
    gpu_let_refresh_direct_invalidate();
}
static std::vector<int> g_foreign_slot_prefix;
struct LETPatchSlotRange { int begin, end, sender; };
static std::vector<struct LETPatchSlotRange> g_patch_slot_ranges;

int let_w3_mpi_buffers_trim_if_idle(void)
{
    return 0;
}
/* Per-slot and per-parent dirty sets for mass-conserving particle-slot swaps since the last LET
 * export. Replacing the coarse global epoch lets untouched buckets patch cleanly while declining
 * (0x20) any bucket whose head slot or parent node experienced a swap (preserving suns_backup
 * validity). Removals/deletions (which can accompany cross-bucket mass transfer from merges or
 * sink accretion) call let_note_particle_slots_rearranged(), setting g_let_rearrange_overflow so
 * exact mass conservation is preserved. Bounded at LET_REARRANGE_DIRTY_CAP with fail-closed
 * fallback on overflow or bad_alloc. */
static constexpr size_t LET_REARRANGE_DIRTY_CAP = 65536;
static std::unordered_set<int> g_let_rearranged_slots;
static std::unordered_set<int> g_let_rearranged_parents;
static std::unordered_set<int> g_let_mass_dirty_slots;
static std::unordered_set<int> g_let_mass_dirty_ancestors;
static std::vector<struct GpuLetPatchDeferredKick> g_let_patch_deferred_kicks;
static bool g_let_direct_rearrange_overflow = false;
static bool g_let_patch_mass_overflow = false;
static bool g_let_patch_slots_rearranged = false;
static bool g_let_moments_refreshed_since_export = false;
static bool g_let_moments_refreshed_untracked = false;
static bool g_let_stale_was_tracked = false;
static uint64_t g_let_unverified_rearrange_epoch = 0;

/* Clear mass-only and moment-refresh shortfall-patch provenance after a successful
 * direct LET refresh. Precondition: force_tree_try_refit_device() has already run
 * gpu_moment_refresh_ex() on local nodes and let_try_refresh_direct() has overwritten
 * all foreign slots [0..foreign_needed) from the freshly updated tree and particles.
 * Structural slot-rearrange provenance (g_let_direct_rearrange_overflow,
 * g_let_patch_slots_rearranged, g_let_rearranged_slots/parents) is deliberately
 * preserved until the next full LET exchange so ZC-rearranged non-exported buckets
 * cannot be mis-patched by a later let_patch_shortfalls(). */
static void let_clear_mass_dirty_after_direct_refresh(void)
{
    if(!g_let_mass_dirty_slots.empty()) {
        if(g_let_mass_dirty_slots.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_mass_dirty_slots);}
        else {g_let_mass_dirty_slots.clear();}
    }
    if(!g_let_mass_dirty_ancestors.empty()) {
        if(g_let_mass_dirty_ancestors.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_mass_dirty_ancestors);}
        else {g_let_mass_dirty_ancestors.clear();}
    }
    g_let_patch_mass_overflow = false;
    g_let_moments_refreshed_since_export = false;
    g_let_moments_refreshed_untracked = false;
    g_let_stale_was_tracked = false;
}

extern "C" void let_note_particle_slots_rearranged(void)
{
    g_let_direct_rearrange_overflow = true;
    g_let_patch_slots_rearranged = true;
    ++g_let_unverified_rearrange_epoch;
    let_invalidate_direct_refresh();
}

/* Mark shortfall-patch provenance dirty for MFV removals covered by a complete
 * zero-churn ZcRearrangeSummary without preemptively wiping direct LET refresh
 * before domain_Decomposition_light runs gpu_let_refresh_direct_verify_rearrange. */
extern "C" void let_note_particle_slots_rearranged_zc(void)
{
    g_let_patch_slots_rearranged = true;
    ++g_let_unverified_rearrange_epoch;
}

extern "C" void let_note_moments_refreshed_ex(int local_stale_flag)
{
    g_let_moments_refreshed_since_export = true;
    if(local_stale_flag != 0 && !g_let_stale_was_tracked)
    {
        g_let_moments_refreshed_untracked = true;
    }
    g_let_stale_was_tracked = false;
}

extern "C" void let_note_moments_refreshed(void)
{
    let_note_moments_refreshed_ex(1);
}

extern "C" uint64_t let_unverified_rearrange_epoch(void)
{
    return g_let_direct_rearrange_overflow ? UINT64_MAX : g_let_unverified_rearrange_epoch;
}

extern "C" void let_note_zc_rearrange_verified(void)
{
    if(!g_let_direct_rearrange_overflow)
    {
        g_let_unverified_rearrange_epoch = 0;
    }
}

extern "C" void let_note_particle_slot_rearranged(int slot, int parent_node)
{
    ++g_let_unverified_rearrange_epoch;
    if(g_let_direct_rearrange_overflow) {return;}
    if(g_let_rearranged_slots.size() >= LET_REARRANGE_DIRTY_CAP
       || g_let_rearranged_parents.size() >= LET_REARRANGE_DIRTY_CAP)
    {
        g_let_direct_rearrange_overflow = true;
        return;
    }
    try
    {
        if(slot >= 0) {g_let_rearranged_slots.insert(slot);}
        if(parent_node >= 0) {g_let_rearranged_parents.insert(parent_node);}
    }
    catch(const std::bad_alloc &)
    {
        g_let_direct_rearrange_overflow = true;
    }
}

extern "C" void let_note_particle_slot_dirty_from_father(int slot)
{
    ++g_let_unverified_rearrange_epoch;
    if(g_let_direct_rearrange_overflow) {return;}
    if(!Father || slot < 0 || slot >= All.TreeParticleSlots)
    {
        g_let_direct_rearrange_overflow = true;
        return;
    }
    const int pno = Father[slot];
    if(pno < All.TreeNodeIndexBase || pno >= All.TreeNodeIndexBase + MaxNodes)
    {
        g_let_direct_rearrange_overflow = true;
        return;
    }
    let_note_particle_slot_rearranged(slot, pno);
}

static void let_note_mass_dirty_entry(int slot, int ancestor_node)
{
    if(g_let_patch_mass_overflow || g_let_direct_rearrange_overflow) {return;}
    if(g_let_mass_dirty_slots.size() >= LET_REARRANGE_DIRTY_CAP
       || g_let_mass_dirty_ancestors.size() >= LET_REARRANGE_DIRTY_CAP)
    {
        g_let_patch_mass_overflow = true;
        return;
    }
    try
    {
        if(slot >= 0) {g_let_mass_dirty_slots.insert(slot);}
        if(ancestor_node >= 0) {g_let_mass_dirty_ancestors.insert(ancestor_node);}
    }
    catch(const std::bad_alloc &)
    {
        g_let_patch_mass_overflow = true;
    }
}

extern "C" void let_note_particle_chain_dirty_from_father(int slot)
{
    /* Mass-only in-place mutations (sink accretion/radiation/swallow, SNe mass zeroing)
     * do not move particle slots or alter Father[] topology; direct LET refresh repacks
     * updated particle masses and refreshed node moments on GPU, so do not bump
     * g_let_unverified_rearrange_epoch except under KETJU_REGULARIZATION (which tracks
     * KetjuTreeMass separately). Type conversions call let_note_particle_slot_dirty_from_father. */
#ifdef KETJU_REGULARIZATION
    ++g_let_unverified_rearrange_epoch;
#endif
    g_let_stale_was_tracked = true;
    if(g_let_patch_mass_overflow || g_let_direct_rearrange_overflow) {return;}
    if(!Father || slot < 0 || slot >= All.TreeParticleSlots)
    {
        g_let_patch_mass_overflow = true;
        return;
    }
    const int tbase = All.TreeNodeIndexBase;
    const int pno = Father[slot];
    if(pno < tbase || pno >= tbase + MaxNodes)
    {
        g_let_patch_mass_overflow = true;
        return;
    }
    let_note_mass_dirty_entry(slot, pno);
    if(g_let_patch_mass_overflow || g_let_direct_rearrange_overflow) {return;}
    const bool use_dev = (gpu_gravity_tree_slabs_are_raw_ipc() != 0)
                      || (gpu_gravity_tree_host_aos_stale() != 0 && gpu_gravity_tree_mirror_canonical() != 0);
    if(use_dev)
    {
        GpuTreeChainNode chain[128];
        int n_chain = 0;
        if(gpu_tree_walk_chain_read_dev(pno, chain, 128, &n_chain) != 0 || n_chain <= 0 || n_chain >= 128)
        {
            g_let_patch_mass_overflow = true;
            return;
        }
        for(int k = 0; k < n_chain; k++)
        {
            let_note_mass_dirty_entry(-1, chain[k].no);
            if(g_let_patch_mass_overflow || g_let_direct_rearrange_overflow) {return;}
        }
        return;
    }
    if(!Nodes)
    {
        g_let_patch_mass_overflow = true;
        return;
    }
    int cur = Nodes[pno].u.d.father;
    for(int guard = 0; guard < 128 && cur >= tbase && cur < tbase + MaxNodes; guard++)
    {
        let_note_mass_dirty_entry(-1, cur);
        if(g_let_patch_mass_overflow || g_let_direct_rearrange_overflow) {return;}
        const int next = Nodes[cur].u.d.father;
        if(next == cur) {break;}
        cur = next;
    }
    if(cur >= tbase && cur < tbase + MaxNodes) {g_let_patch_mass_overflow = true;}
}

/* Records one parallel decode task takes at a time. */
#define LET_DECODE_BLOCK_RECORDS 4096

static size_t let_decode_block_bound(int records, int headers)
{
    if(records <= 0) {return 0;}
    // At most one region per header and one gap on each side. Each nonempty region
    // needs one record for its first block and another full block for each extra block.
    const size_t regions = std::min((size_t) records, 2 * (size_t) headers + 1);
    return regions + ((size_t) records - regions) / LET_DECODE_BLOCK_RECORDS;
}

struct LetAsyncExchangeGuard {
    bool active = false;

    void prepare(size_t wire_bytes, size_t blocks, int recv_buf_is_pinned)
    {
        active = true;
        gpu_let_install_soa_async_prepare(wire_bytes, blocks, AllocatedForeignNodes, recv_buf_is_pinned);
    }

    void end()
    {
        if(active) {
            gpu_let_install_soa_async_exchange_end();
            active = false;
        }
    }

    ~LetAsyncExchangeGuard()
    {
        if(active) {
            (void) gpu_let_install_soa_async_drain_all();
            end();
        }
    }
};

static let_exchange_status_t let_unpack_and_install_peers(
    const unsigned char *recv_buf,
    const int *recv_count_per_rank,
    const int *recv_units_per_rank,
    const int *recv_offsets_per_rank,
    const struct LETSubtreeHeader *recv_hdr_buf,
    const int *recv_hdr_count_per_rank,
    const int *recv_hdr_offsets_per_rank,
    int recv_hdr_count_total,
    const int *foreign_slot_prefix,
    const int *peers,
    int n_peers,
    int *all_soa_gpu_out = NULL);

/* Per-build LET phase timings are reduced by force_treebuild on the existing status collective. */
static double    g_let_grow_s = 0;
static long long g_let_pipe_windows;
static double g_let_pregrow_s, g_let_pipe_encode_s, g_let_pipe_wait_s, g_let_pipe_inst_s;
static double    g_let_phase_t[6] = {0, 0, 0, 0, 0, 0};
static double    g_let_inst_split[5] = {0, 0, 0, 0, 0};
static double    g_let_inst_build[5] = {0, 0, 0, 0, 0};
static double    g_let_setup_split[3] = {0, 0, 0};
static double g_let_meta_owner_s, g_let_meta_issue_s[3], g_let_meta_wait_s[3];
static double g_let_direct_recv_s, g_let_direct_send_s, g_let_direct_serial_s, g_let_direct_credit_s;
static size_t g_let_meta_bytes[3], g_let_sparse_rx, g_let_sparse_full_rx;
static size_t g_let_node_rx, g_let_node_builds;
static double g_let_node_cover_s;
static unsigned long long g_let_sparse_req_peers, g_let_sparse_tot_peers, g_let_sparse_summary_overlap;
static unsigned long long g_let_direct_sent_bytes;
static unsigned long long g_let_meta_overlap[3];
static long long g_let_inst_gpu_ok = 0, g_let_inst_host_fb = 0;

static int let_retained_capacity(int current, int needed, int hard_cap)
{
    if(needed <= current) {return current;}
    long long want = (current > 0) ? (long long) current * 2LL : 1024LL;
    if(want < needed) {want = needed;}
    if(want > hard_cap && needed <= hard_cap) {want = hard_cap;}
    if(want > INT_MAX) {want = needed;}
    return (want < needed || want > INT_MAX) ? needed : (int) want;
}

/* A cover gather overwrites the full live receive range each build. */
template <typename T>
static bool let_grow_cover_receive_table(T *&table, int &capacity, int target, int needed)
{
    free(table);
    capacity = 0;
    table = static_cast<T *>(malloc((size_t) target * sizeof(T)));
    if(!table && target > needed) {
        target = needed;
        table = static_cast<T *>(malloc((size_t) target * sizeof(T)));
    }
    if(table) {capacity = target;}
    return table != NULL;
}

/* Below this many cover leaves in all, building every peer locally costs less than the extra gather. */
static constexpr long long LET_OWNER_COVER_MIN_LEAVES = 8192;

/* Decide from the gathered payload counts, identical on every rank, whether ranks ship
 * owner topologies, and size the tables if so.  Fails only when this rank cannot hold them. */
static bool let_owner_cover_prepare(const LETPerRankPayload *all_payloads, bool *planned, bool sparse)
{
    using Builder = LETNativeCoverBuilder;
    g_cover_topo_ready = false;
    *planned = false;
    if(NTask < 3) {return true;}
    long long leaves = 0, words = 0;
    for(int r = 0; r < NTask; r++) {
        const int ncl = std::max(0, all_payloads[r].n_clusters), norph = std::max(0, all_payloads[r].n_orphans);
        leaves += (long long) ncl + norph;
        words += (long long) Builder::owner_words(ncl, norph);
    }
    if(leaves < LET_OWNER_COVER_MIN_LEAVES || words > (long long) (GIZMO_LET_HOST_COVER_CAP / 4 / sizeof(int))) {return true;}
    *planned = true;
    try {
        g_cover_topo_rc.resize((size_t) NTask);
        g_cover_topo_off.resize((size_t) NTask + 1);
        g_cover_topo_off[0] = 0;
        for(int r = 0; r < NTask; r++) {
            g_cover_topo_rc[(size_t) r] = (int) Builder::owner_words(std::max(0, all_payloads[r].n_clusters),
                                                                     std::max(0, all_payloads[r].n_orphans));
            g_cover_topo_off[(size_t) r + 1] = g_cover_topo_off[(size_t) r] + g_cover_topo_rc[(size_t) r];
        }
        g_my_cover_topo.assign((size_t) g_cover_topo_rc[(size_t) ThisTask], 0);
    } catch(const std::bad_alloc &) {return false;}
    const int total = g_cover_topo_off[(size_t) NTask];
    if(!sparse && g_cover_topo_all_cap < total) {
        const int want = let_retained_capacity(g_cover_topo_all_cap, total, 16 * 1024 * 1024);
        if(!let_grow_cover_receive_table(g_cover_topo_all, g_cover_topo_all_cap, want, total)) {return false;}
    }
    return true;
}

/* Partition this rank's own cover leaves once and record what to ship.  Any failure
 * ships status 0, so every sender builds this rank's cover itself. */
static void let_owner_cover_build()
{
    using Builder = LETNativeCoverBuilder;
    auto &blob = g_my_cover_topo;
    g_my_cover_depth = INT_MAX;
    const Builder::Sources own = {g_my_clusters, g_my_clusters_n, g_my_orphans, g_my_orphans_n};
    if(blob.empty() || blob.size() != Builder::owner_words(own.nclusters, own.norphans)) {return;}
    blob[0] = 0;
    /* Orphan geometry from the view a sender's native pack reads. */
    const GpuPseudoTopGeometry *geometry = nullptr;
    if(own.norphans > 0 && !let_has_host_aos() && !(geometry = force_exchange_pseudodata_top_geometry())) {return;}
    int nleaf = own.nclusters;
    for(int k = 0; k < own.norphans; ++k) {
        const int no = let_cover_orphan_node(own.orphans[k].topleaf);
        if(no < 0) {continue;}
        if(geometry && no - All.TreeNodeIndexBase >= NTopnodes) {return;}
        ++nleaf;
    }
    if(nleaf == 0) {return;}
    const size_t nodes_check = 2 * (size_t) nleaf - 1;
    const size_t node_bytes_check = nodes_check * (Builder::Layout::RealFields * sizeof(double) + Builder::Layout::IntFields * sizeof(int));
    if(node_bytes_check > GIZMO_LET_HOST_COVER_CAP) {return;}
    static Builder::Scratch scratch;
    try {
        GpuLetPeerCover self = {};
        self.spatial_count = (int) nodes_check;
        /* The owner ships only the partition and orphan boxes. */
        Builder builder{scratch, nullptr, nullptr, 0, self, geometry,
                        blob.data() + Builder::OwnerHeader + nleaf};
        const Builder::Box root = builder.gather(own, false);
        if(scratch.nleaves != (size_t) nleaf) {return;}
        builder.build<true>(0, nleaf, root, 0, -1, 0);
        if(builder.nsplits != nleaf - 1) {return;}
        std::copy(scratch.idx.begin(), scratch.idx.end(), blob.begin() + Builder::OwnerHeader);
        int *boxes = blob.data() + Builder::OwnerHeader + 2 * (own.nclusters + own.norphans);
        for(int v = 0; v < nleaf - own.nclusters; ++v) {
            const auto &leaf = scratch.leaves[(size_t) (own.nclusters + v)];
            int *b = boxes + (size_t) v * Builder::OwnerBoxWords;
            memcpy(b, leaf.bmin, sizeof(leaf.bmin));
            memcpy(b + Builder::OwnerBoxWords / 2, leaf.bmax, sizeof(leaf.bmax));
        }
        blob[1] = nleaf;
        blob[2] = nleaf - own.nclusters;
        blob[0] = 1;
        g_my_cover_depth = self.max_depth;
    } catch(const std::bad_alloc &) {blob[0] = 0;}
}

#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
namespace {
constexpr size_t b0_let_byte_limit = 128 * 1024;
constexpr int b0_let_peer_limit = 8;

struct B0LetPeerStream {
    int records = 0, headers = 0;
    size_t bytes = 0, payload_bytes = 0;
    unsigned char stream[b0_let_byte_limit];
    LETSubtreeHeader header[b0_let_byte_limit / sizeof(LETSubtreeHeader)];
};

struct B0LetStreams {
    B0LetPeerStream peers[b0_let_peer_limit];
};

static_assert(2 * sizeof(B0LetStreams) < 5 * 1024 * 1024, "Bound LET census storage");
B0LetStreams *b0_let_streams = nullptr;
int b0_let_prior = 0;
uint64_t b0_let_prior_epoch = 0;
uint64_t b0_let_pending_total = 0, b0_let_pending_sampled = 0;

void oth_b0_let_begin()
{
    b0_let_pending_total = b0_let_pending_sampled = 0;
    if(b0_let_streams)
    {
        for(auto &stream : b0_let_streams[b0_let_prior ^ 1].peers) {stream.records = 0;}
    }
}

/* Count kind bytes, payload and headers for the sampled subtrees. Peer-wide
 * padding and records without a subtree header contribute only to the total. */
void oth_b0_let_streams(unsigned char **streams, unsigned char **split_kinds,
                        const size_t *split_payload_bytes, const int *records, const int *units,
                        LETSubtreeHeader **headers, const int *header_count)
{
    if(!b0_let_streams) {b0_let_streams = new(std::nothrow) B0LetStreams[2];}
    const let_wire_kind_sizes kind_sizes = let_wire_build_kind_sizes();
    for(int step = 1; step <= b0_let_peer_limit; step++)
    {
        const int peer = ThisTask ^ step;
        if(peer >= NTask) {continue;}
        const size_t bytes = (size_t) units[peer] * LET_WIRE_UNIT_BYTES;
        const int nh = header_count[peer], nr = records[peer];
        if(nr <= 0 || (size_t) nr > bytes || !streams[peer] || !headers[peer] || nh <= 0) {continue;}
        const size_t payload_bytes = split_kinds[peer] ? split_payload_bytes[peer] : bytes - nr;
        if(payload_bytes > bytes - nr) {continue;}
        const unsigned char *kinds = split_kinds[peer] ? split_kinds[peer] : streams[peer];
        const unsigned char *payload = split_kinds[peer] ? streams[peer] : streams[peer] + nr;

        uint64_t sampled = 0;
        size_t off = 0;
        int r = 0;
        auto scan_to = [&](int end) {
            for(; r < end; r++)
            {
                const int kind = kinds[r];
                if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT || (size_t) kind_sizes.bytes[kind] > payload_bytes - off)
                    {return false;}
                off += kind_sizes.bytes[kind];
            }
            return true;
        };
        bool valid = true;
        for(int h = 0; h < nh; h++)
        {
            const auto &header = headers[peer][h];
            if(header.wire_offset < r || header.count <= 0 || header.wire_offset > nr - header.count ||
               !scan_to(header.wire_offset))
            {
                valid = false;
                break;
            }
            const size_t start = off;
            if(!scan_to(header.wire_offset + header.count)) {valid = false; break;}
            if(oth_b0_sample_leaf(header.topleaf_idx))
            {
                sampled += sizeof(LETSubtreeHeader) + header.count + off - start;
            }
        }
        if(!valid) {continue;}
        b0_let_pending_sampled += sampled;
        /* Large peers contribute to the denominator even when their streams
         * exceed the comparison budget and cannot establish reuse. */
        if(!b0_let_streams || bytes > b0_let_byte_limit ||
           (size_t) nh > b0_let_byte_limit / sizeof(LETSubtreeHeader)) {continue;}
        auto &pending = b0_let_streams[b0_let_prior ^ 1].peers[step - 1];
        pending.records = nr;
        pending.headers = nh;
        pending.bytes = bytes;
        pending.payload_bytes = payload_bytes;
        memcpy(pending.header, headers[peer], (size_t) nh * sizeof(LETSubtreeHeader));
        memcpy(pending.stream, kinds, nr);
        memcpy(pending.stream + nr, payload, payload_bytes);
    }
}
/* The census compares only kinds, links and full-record identity. Project
 * those fields into its existing comparison image without staging moments. */
void oth_b0_let_direct_streams(const int *records, const int *units,
                               LETSubtreeHeader **headers, const int *header_count)
{
    if(!b0_let_streams) {b0_let_streams = new(std::nothrow) B0LetStreams[2];}
    const auto sizes = let_wire_build_kind_sizes();
    size_t sibling[LET_WIRE_KIND_COUNT], next[LET_WIRE_KIND_COUNT], tag[LET_WIRE_KIND_COUNT] = {};
    for(int k = 1; k < LET_WIRE_KIND_COUNT; ++k) {let_wire_kind_link_offsets(k, &sibling[k], &next[k]);}
    let_wire_node_patch_offsets(LET_WIRE_KIND_FULL, &sibling[LET_WIRE_KIND_FULL], &next[LET_WIRE_KIND_FULL], &tag[LET_WIRE_KIND_FULL]);
    let_wire_node_patch_offsets(LET_WIRE_KIND_NODE_COMPACT, &sibling[LET_WIRE_KIND_NODE_COMPACT], &next[LET_WIRE_KIND_NODE_COMPACT], &tag[LET_WIRE_KIND_NODE_COMPACT]);
    for(int step = 1; step <= b0_let_peer_limit; ++step) {
        const int p = ThisTask ^ step;
        if(p >= NTask || !records[p] || !header_count[p]) {continue;}
        const int nr = records[p], nh = header_count[p];
        const size_t bytes = size_t(units[p]) * LET_WIRE_UNIT_BYTES;
        const bool compare = b0_let_streams && bytes <= b0_let_byte_limit &&
            size_t(nh) <= b0_let_byte_limit / sizeof(LETSubtreeHeader);
        try {
            std::vector<uint64_t> widths(nh);
            std::vector<int> topology(compare ? 5ULL * nr : 0);
            if(!gpu_let_direct_census(p, widths.data(), compare ? topology.data() : nullptr)) {continue;}
            for(int h = 0; h < nh; ++h) {
                if(oth_b0_sample_leaf(headers[p][h].topleaf_idx)) {b0_let_pending_sampled += widths[h];}
            }
            if(!compare) {continue;}
            auto &pending = b0_let_streams[b0_let_prior ^ 1].peers[step - 1];
            pending.headers = nh;
            pending.bytes = bytes;
            pending.payload_bytes = bytes - nr;
            std::copy_n(headers[p], nh, pending.header);
            size_t off = nr;
            for(int r = 0; r < nr; ++r) {
                const int *value = topology.data() + 5 * r;
                const int kind = value[0];
                pending.stream[r] = (unsigned char) kind;
                auto *payload = pending.stream + off;
                memcpy(payload + sibling[kind], value + 1, sizeof(int));
                if(next[kind] != size_t(-1)) {memcpy(payload + next[kind], value + 2, sizeof(int));}
                if(let_wire_kind_is_node(kind)) {memcpy(payload + tag[kind], value + 3, 2 * sizeof(int));}
                off += sizes.bytes[kind];
            }
            pending.records = nr;
        } catch(const std::bad_alloc &) {
            /* A missing sample contributes no reusable bytes. */
        }
    }
}

} // namespace

/* The global treebuild verdict and attachment snapshot precede publication.
 * Retries overwrite only the pending bank. */
void oth_b0_let_commit()
{
    oth_b0_counts[OTH_B0_LET_WIRE_TOTAL] += b0_let_pending_total;
    oth_b0_counts[OTH_B0_LET_WIRE_SAMPLED] += b0_let_pending_sampled;
    if(!b0_let_streams) {return;}
    const int prior = b0_let_prior;
    b0_let_prior ^= 1;
    const bool same_epoch = b0_let_prior_epoch == oth_b0_domain_epoch;
    b0_let_prior_epoch = oth_b0_domain_epoch;
    if(!same_epoch) {return;}

    const let_wire_kind_sizes kind_sizes = let_wire_build_kind_sizes();
    size_t sibling[LET_WIRE_KIND_COUNT], next[LET_WIRE_KIND_COUNT], tag[LET_WIRE_KIND_COUNT] = {};
    for(int kind = 1; kind < LET_WIRE_KIND_COUNT; kind++)
    {
        let_wire_kind_link_offsets(kind, &sibling[kind], &next[kind]);
    }
    let_wire_node_patch_offsets(LET_WIRE_KIND_FULL, &sibling[LET_WIRE_KIND_FULL], &next[LET_WIRE_KIND_FULL], &tag[LET_WIRE_KIND_FULL]);
    let_wire_node_patch_offsets(LET_WIRE_KIND_NODE_COMPACT, &sibling[LET_WIRE_KIND_NODE_COMPACT], &next[LET_WIRE_KIND_NODE_COMPACT], &tag[LET_WIRE_KIND_NODE_COMPACT]);
    for(int slot = 0; slot < b0_let_peer_limit; slot++)
    {
        const auto &current = b0_let_streams[b0_let_prior].peers[slot];
        const auto &previous = b0_let_streams[prior].peers[slot];
        const int nr = current.records, nh = current.headers;
        if(nr <= 0 || previous.records != nr || previous.headers != nh || previous.bytes != current.bytes)
            {continue;}
        const unsigned char *kinds = current.stream, *payload = kinds + nr;
        const size_t payload_bytes = current.payload_bytes;
        size_t off = 0, old_off = 0;
        const auto *old_kinds = previous.stream;
        const auto *old_payload = old_kinds + nr;
        int r = 0;
        for(int h = 0; h < nh; h++)
        {
            const LETSubtreeHeader &now = current.header[h], &old = previous.header[h];
            if(now.wire_offset != r || old.wire_offset != r || now.count != old.count ||
               now.count <= 0 || now.count > nr - r) {break;}
            const size_t start = off;
            bool matches = now.topleaf_idx == old.topleaf_idx && oth_b0_sample_leaf(now.topleaf_idx)
                && oth_b0_let_leaf_eligible(now.topleaf_idx);
            size_t static_bytes = sizeof(LETSubtreeHeader);
            const int end = r + now.count;
            bool valid = true;
            for(; r < end; r++)
            {
                const int kind = kinds[r], old_kind = old_kinds[r];
                if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT || old_kind <= 0 || old_kind >= LET_WIRE_KIND_COUNT)
                {
                    valid = false;
                    break;
                }
                const size_t width = kind_sizes.bytes[kind], old_width = kind_sizes.bytes[old_kind];
                if(off + width > payload_bytes || old_off + old_width > previous.payload_bytes)
                {
                    valid = false;
                    break;
                }
                if(matches)
                {
                    const unsigned char *a = payload + off, *b = old_payload + old_off;
                    matches = kind == old_kind && !memcmp(a + sibling[kind], b + sibling[kind], sizeof(int));
                    if(matches && next[kind] != (size_t) -1)
                    {
                        matches = !memcmp(a + next[kind], b + next[kind], sizeof(int));
                        static_bytes += sizeof(int);
                    }
                    if(matches && let_wire_kind_is_node(kind))
                    {
                        /* leaf_tag and sender-side remote_id are adjacent in node codecs. */
                        matches = !memcmp(a + tag[kind], b + tag[kind], 2 * sizeof(int));
                    }
                    static_bytes += 1 + sizeof(int);   /* kind and sibling */
                }
                off += width;
                old_off += old_width;
            }
            if(!valid) {break;}
            if(!matches) {continue;}
            oth_b0_counts[OTH_B0_LET_REUSABLE] += sizeof(LETSubtreeHeader) + now.count + off - start;
            /* Charge all dynamic record bytes and a leaf key, epoch and count
             * for a delta. Stream padding is included in wire bytes only. */
            constexpr size_t delta_metadata = sizeof(uint64_t) + 2 * sizeof(int);
            if(static_bytes > delta_metadata) {oth_b0_counts[OTH_B0_LET_NET] += static_bytes - delta_metadata;}
        }
    }
}
#endif

/* Scope offsets in the round to the windows, and keep links and installed
 * slots in the original peer stream's index space. */
static let_exchange_status_t let_exchange_direct(const GizmoLetMpiWindows &windows,
    LETSubtreeHeader **send_headers, const int *send_header_counts, const int *recv_header_counts,
    const int *recv_records, const int *slot_prefix, long long foreign_needed, bool &capacity_refused,
    const int *sc, const int *rc, const int *const *send_chunks,
    const GizmoLetMpiWindows *device_aliases,
    bool refresh_same_gen = false,
    const std::vector<LETSubtreeHeader> *cached_recv_headers = nullptr,
    const std::vector<int> *cached_recv_exit_links = nullptr)
{
    const auto &device_windows = device_aliases ? *device_aliases : windows;
    struct Chunk {int end, bytes;};
    static_assert(sizeof(Chunk) == 2 * sizeof(int), "LET chunk descriptor");
    std::vector<int> so, ro, sh, rh, sent, received, header_cursor, leaf_links;
    std::vector<LETSubtreeHeader> header_send, header_recv;
    std::vector<Chunk> chunk_send, chunk_recv;
    struct Window {
        std::vector<GizmoLetWindowSlice> send, recv;
        std::vector<MPI_Request> requests;
        int out_bytes, in_bytes, step, end;

        void reserve(int ranks) {
            send.reserve(ranks);
            recv.reserve(ranks);
            requests.resize(2ULL * ranks);
        }
    } lane[2];
    std::vector<let_install_dev_peer> peers;
    std::vector<let_install_dev_block> blocks;
    int failed = 0;
    try {
        so.resize(NTask); ro.resize(NTask);
        sh.resize(NTask); rh.resize(NTask); sent.resize(NTask); received.resize(NTask);
        header_cursor.resize(NTask);
        lane[0].reserve(NTask); peers.reserve(NTask);
        long long ns = 0, nr = 0;
        size_t nc = 0;
        for(int p = 0; p < NTask; ++p) {
            if(ns > INT_MAX || nr > INT_MAX) {failed = 1; break;}
            sh[p] = int(ns); rh[p] = int(nr);
            if(!refresh_same_gen) {ns += send_header_counts[p];}
            nr += recv_header_counts[p];
            if(rc[p] < 0 || rc[p] > recv_records[p] ||
               nc > size_t(INT_MAX) - size_t(rc[p]) ||
               chunk_send.size() > size_t(INT_MAX) - size_t(sc[p])) {failed = 1; break;}
            ro[p] = int(nc);
            nc += rc[p];
            so[p] = (int) chunk_send.size();
            const int *chunk = send_chunks[p];
            for(int c = 0; c < sc[p]; ++c) {chunk_send.push_back({chunk[2 * c], chunk[2 * c + 1]});}
        }
        if(ns > INT_MAX || nr > INT_MAX / 2) {failed = 1;}
        if(!failed) {
            chunk_recv.resize(nc);
            if(refresh_same_gen) {
                if(!cached_recv_headers || cached_recv_headers->size() != (size_t) nr ||
                   !cached_recv_exit_links || cached_recv_exit_links->size() != (size_t) nr) {failed = 1;}
                else {header_recv = *cached_recv_headers;}
            } else {
                header_send.resize((size_t) ns);
                header_recv.resize((size_t) nr);
                leaf_links.resize(2 * (size_t) nr);
                for(int p = 0; p < NTask; ++p) {
                    if(send_header_counts[p]) {
                        std::copy_n(send_headers[p], send_header_counts[p], header_send.data() + sh[p]);
                    }
                }
            }
        }
    } catch(const std::bad_alloc &) {failed = 1;}
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(failed) {capacity_refused = true; return LET_PACK_OOM;}
    gizmo_mpi_alltoallv_typed(chunk_send.data(), sc, so.data(),
        chunk_recv.data(), rc, ro.data(), sizeof(Chunk), MPI_COMM_WORLD);
    if(!refresh_same_gen) {
        gizmo_mpi_alltoallv_typed(header_send.data(), send_header_counts, sh.data(),
            header_recv.data(), recv_header_counts, rh.data(), sizeof(LETSubtreeHeader), MPI_COMM_WORLD);
    }

    const int tree_base = All.TreeNodeIndexBase;
    for(int p = 0; p < NTask; ++p) {
        int end = 0;
        for(int c = 0; c < rc[p]; ++c) {
            const auto &chunk = chunk_recv[ro[p] + c];
            if(chunk.end <= end || chunk.end > recv_records[p] || chunk.bytes < chunk.end - end ||
               chunk.bytes > GIZMO_LET_WINDOW_BYTES || chunk.bytes % LET_WIRE_UNIT_BYTES) {failed = 1;}
            end = chunk.end;
        }
        if(end != recv_records[p] || (p == ThisTask && end)) {failed = 1;}
        if(!refresh_same_gen) {
            end = 0;
            for(int j = rh[p]; j < rh[p] + recv_header_counts[p]; ++j) {
                const auto &h = header_recv[j];
                if(h.topleaf_idx < 0 || h.topleaf_idx >= NTopleaves || h.count <= 0 ||
                   h.wire_offset < end || h.wire_offset > recv_records[p] - h.count) {failed = 1; continue;}
                const int node = DomainNodeIndex[h.topleaf_idx];
                if(node < tree_base || node - tree_base >= MaxNodes || DomainTask[h.topleaf_idx] != p)
                    {failed = 1; continue;}
                leaf_links[2 * j] = node;
                end = h.wire_offset + h.count;
            }
        }
    }
    const int n_steps = 1 << PTask;
    long long rounds = 0, sent_bytes = 0;
    double wait_s = 0, install_s = 0, credit_s = 0, recv_s = 0, send_s = 0;
    const auto kind_sizes = let_wire_build_kind_sizes();
    /* A full-size chunk fits an empty round. Idle peers add no bytes. */
    auto local_window_end = [&](int begin) {
        int end = begin, out_bytes = 0, in_bytes = 0;
        for(; end < n_steps; ++end) {
            const int p = ThisTask ^ end;
            if(p >= NTask) {continue;}
            const int sb = sent[p] < sc[p] ? chunk_send[so[p] + sent[p]].bytes : 0;
            const int rb = received[p] < rc[p] ? chunk_recv[ro[p] + received[p]].bytes : 0;
            if(sb > GIZMO_LET_WINDOW_BYTES - out_bytes || rb > GIZMO_LET_WINDOW_BYTES - in_bytes) {break;}
            out_bytes += sb; in_bytes += rb;
        }
        return end;
    };
    const int n_headers = int(header_recv.size());
    bool link_no_room = false;
    std::vector<int> saved_exit_links;
    if(!refresh_same_gen && !failed) {
        if(!gpu_let_direct_topleaves(leaf_links.data(), n_headers, tree_base, false, false, &link_no_room)) {
            failed = 1;
        } else if(!device_aliases && NTask > 1) {
            /* Snapshot each foreign topleaf's sibling exit link before post-exchange redirect overwrites it. */
            try {
                saved_exit_links.resize((size_t) n_headers);
                for(int j = 0; j < n_headers; ++j) {saved_exit_links[(size_t) j] = leaf_links[2 * j + 1];}
            } catch(const std::bad_alloc &) {
                saved_exit_links.clear();
            }
        }
    }
    const int first_end = local_window_end(1);
    const auto multiple_chunks = [](int count) {return count > 1;};
    const int has_multi_chunk = (std::any_of(sc, sc + NTask, multiple_chunks) ||
                                 std::any_of(rc, rc + NTask, multiple_chunks)) ? 1 : 0;

    /* Pre-allocate lane[1], encode pipeline, and flat bounded LPT schedule scratch BEFORE
     * the single admission collective so zero heap allocations occur after collective agreement
     * (eliminates the separate pipe_vote and gather_ok MPI_Allreduce barriers per build). */
    GpuLetEncodePipeline *encoder = nullptr;
    struct EncodePipelineGuard {
        GpuLetEncodePipeline *&p;
        ~EncodePipelineGuard() { if(p) { gpu_let_encode_pipeline_close(p); p = nullptr; } }
    } encoder_guard{encoder};
    int serial_local = 1;
    int precomp_alloc_ok = 0;
    const int stride = (n_steps > 1) ? (n_steps - 1) : 0;
    const int max_lpt_bins = (stride > 0) ? std::min(stride, (NTask <= 256) ? 32 : 16) : 0;
    std::vector<MPI_Status> recv_statuses;
    std::vector<int> my_sb, all_sb;
    std::vector<int> sched_steps, sched_round_off;
    std::vector<int> lpt_order, lpt_peak, lpt_bin_of, lpt_bin_cnt, lpt_bin_peak, lpt_bin_out, lpt_bin_in;
    if(!failed && !link_no_room && !device_aliases && n_steps > 1) {
        const size_t extra_per_rank = 2 * (sizeof(GizmoLetWindowSlice) + sizeof(MPI_Request));
        if(size_t(NTask) <= 16 * 1024 * 1024 / extra_per_rank) {
            try {
                lane[1].reserve(NTask);
                serial_local = !gpu_let_encode_pipeline_open(&encoder);
            } catch(const std::bad_alloc &) {
                serial_local = 1;
            }
        }
        if(!serial_local && !has_multi_chunk && NTask <= 1024 && stride > 0) {
            try {
                recv_statuses.resize((size_t)NTask);
                my_sb.assign((size_t)stride, 0);
                all_sb.resize((size_t)NTask * (size_t)stride);
                sched_steps.resize((size_t)stride);
                sched_round_off.resize((size_t)n_steps + 1);
                lpt_order.resize((size_t)stride);
                lpt_peak.resize((size_t)stride);
                lpt_bin_of.resize((size_t)stride);
                lpt_bin_cnt.resize((size_t)max_lpt_bins);
                lpt_bin_peak.resize((size_t)max_lpt_bins);
                lpt_bin_out.resize((size_t)max_lpt_bins * (size_t)NTask);
                lpt_bin_in.resize((size_t)max_lpt_bins * (size_t)NTask);
                for(int s = 1; s < n_steps; ++s) {
                    const int p = ThisTask ^ s;
                    if(p < NTask && sc[p] > 0) {my_sb[(size_t)(s - 1)] = chunk_send[so[p]].bytes;}
                }
                precomp_alloc_ok = 1;
            } catch(const std::bad_alloc &) {
                precomp_alloc_ok = 0;
            }
        }
    }
    const int can_precompute_local = (!serial_local && !has_multi_chunk && NTask <= 1024
                                      && n_steps > 1 && precomp_alloc_ok) ? 1 : 0;
    int admission[] = {failed && !link_no_room, link_no_room, -first_end,
                       first_end < n_steps || has_multi_chunk, has_multi_chunk,
                       serial_local, !can_precompute_local};
    MPI_Allreduce(MPI_IN_PLACE, admission, 7, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(admission[1]) {capacity_refused = true; return LET_PACK_OOM;}
    if(admission[0]) {return LET_UNPACK_INTERNAL;}

    constexpr int install_internal = -3, install_oom = -2, prepare_failed = -1;
    auto failure_status = [&](int code) {
        if(code == install_oom) {capacity_refused = true; return LET_PACK_OOM;}
        return LET_UNPACK_INTERNAL;
    };
    auto prepare_steps = [&](Window &win, const int *steps_ptr, int n_s, int step_tag, int end_tag) {
        win.step = step_tag;
        win.end = end_tag;
        win.send.clear(); win.recv.clear();
        win.out_bytes = win.in_bytes = 0;
        for(int idx = 0; idx < n_s; ++idx) {
            const int s = steps_ptr[idx];
            const int p = ThisTask ^ s;
            if(p >= NTask) {continue;}
            auto append = [p](auto &slices, const auto &chunks, int &c, int n, int off, int &bytes) {
                if(c == n) {return;}
                const int first = c ? chunks[off + c - 1].end : 0;
                const auto &chunk = chunks[off + c];
                slices.push_back({p, first, chunk.end, chunk.bytes, bytes});
                bytes += chunk.bytes;
                ++c;
            };
            append(win.send, chunk_send, sent[p], sc[p], so[p], win.out_bytes);
            append(win.recv, chunk_recv, received[p], rc[p], ro[p], win.in_bytes);
        }
    };
    auto prepare = [&](Window &win, int step, int end) {
        win.step = step;
        win.end = end;
        win.send.clear(); win.recv.clear();
        win.out_bytes = win.in_bytes = 0;
        for(int s = step; s < end; ++s) {
            const int p = ThisTask ^ s;
            if(p >= NTask) {continue;}
            auto append = [p](auto &slices, const auto &chunks, int &c, int n, int off, int &bytes) {
                if(c == n) {return;}
                const int first = c ? chunks[off + c - 1].end : 0;
                const auto &chunk = chunks[off + c];
                slices.push_back({p, first, chunk.end, chunk.bytes, bytes});
                bytes += chunk.bytes;
                ++c;
            };
            append(win.send, chunk_send, sent[p], sc[p], so[p], win.out_bytes);
            append(win.recv, chunk_recv, received[p], rc[p], ro[p], win.in_bytes);
        }
    };
    /* Negotiate the next XOR prefix and gate the current sends in the same
     * vote. Rewinding to a partially drained peer needs its own prefix. */
    auto advance = [&](const Window &win, int status, int &step, int &end) {
        int next = win.end;
        for(int s = win.step; !status && s < win.end; ++s) {
            const int p = ThisTask ^ s;
            if(p < NTask && (sent[p] < sc[p] || received[p] < rc[p])) {next = s; break;}
        }
        int progress[] = {status, next, status ? n_steps : local_window_end(win.end)};
        const double credit_begin = my_second();
        MPI_Allreduce(MPI_IN_PLACE, progress, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        credit_s += timediff(credit_begin, my_second());
        if(progress[0]) {return progress[0];}
        step = progress[1];
        end = progress[2];
        if(step < win.end) {
            end = local_window_end(step);
            const double rewind_begin = my_second();
            MPI_Allreduce(MPI_IN_PLACE, &end, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            credit_s += timediff(rewind_begin, my_second());
        }
        return (step < n_steps && step == end) ? prepare_failed : 0;
    };
    auto post_recvs = [&](int w) {
        /* Both sides post in window order, so MPI matches successive chunks
         * for the same peer in order using the existing tag. */
        auto &win = lane[w];
        int req = 0;
        for(const auto &r : win.recv) {
            const int rc = MPI_Irecv(windows.recv[w] + r.offset, r.bytes, MPI_BYTE, r.peer,
                                     TAG_LET_KINDS, MPI_COMM_WORLD, &win.requests[req++]);
            if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "LET direct MPI_Irecv failed");}
        }
    };
    auto post_sends = [&](int w, bool send_empty = false) {
        auto &win = lane[w];
        size_t req = win.recv.size();
        for(const auto &s : win.send) {
            const int rc = MPI_Isend(send_empty ? nullptr : windows.send[w] + s.offset,
                                     send_empty ? 0 : s.bytes, MPI_BYTE, s.peer,
                                     TAG_LET_KINDS, MPI_COMM_WORLD, &win.requests[req++]);
            if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "LET direct MPI_Isend failed");}
        }
    };
    auto cancel_recvs = [&](int w) {
        auto &win = lane[w];
        /* A failed vote guarantees that no rank posted these sends. */
        for(size_t r = 0; r < win.recv.size(); ++r) {MPI_Cancel(&win.requests[r]);}
        MPI_Waitall((int) win.recv.size(), win.requests.data(), MPI_STATUSES_IGNORE);
    };
    auto plan_install = [&](const Window &win) {
        peers.clear(); blocks.clear();
        size_t rid_offset = 0;
        try {
            for(const auto &r : win.recv) {
                const int p = r.peer, h_end = rh[p] + recv_header_counts[p];
                int h = rh[p] + header_cursor[p];
                const int slot = tree_base + MaxNodes + slot_prefix[p];
                const int block_begin = (int) blocks.size();
                for(int j = r.first; j < r.end;) {
                    while(h < h_end && header_recv[h].wire_offset + header_recv[h].count <= j) {++h;}
                    int lo = 0, hi = recv_records[p], exit = LET_WIRE_EXIT, stop = r.end;
                    if(h < h_end) {
                        const auto &hdr = header_recv[h];
                        if(hdr.wire_offset <= j) {
                            lo = hdr.wire_offset; hi = lo + hdr.count;
                            exit = refresh_same_gen ? (*cached_recv_exit_links)[h] : leaf_links[2 * h + 1];
                            stop = std::min(stop, hi);
                        } else {stop = std::min(stop, hdr.wire_offset);}
                    }
                    stop = j + std::min(stop - j, LET_DECODE_BLOCK_RECORDS);
                    blocks.push_back({(int) peers.size(), j, stop, slot, lo, hi, exit, rid_offset});
                    rid_offset += size_t(stop - j);
                    j = stop;
                }
                header_cursor[p] = h - rh[p];
                peers.push_back({r.offset, r.bytes, p, r.end - r.first, block_begin, (int) blocks.size()});
            }
        } catch(const std::bad_alloc &) {return install_oom;}
        return 0;
    };
    const auto install_status = [=](long long result) {
        return result == -1 ? 0 : (result == -2 ? install_oom : install_internal);
    };
    auto install = [&](int w, GpuLetInstallPipeline **pipeline = nullptr, bool *pending = nullptr) {
        const auto &win = lane[w];
        int id_cap = 0;
#ifdef LET_FOREIGN_LEAF_IDS
        id_cap = ForeignLeafIDCap;
#endif
        const long long result = gpu_let_install_direct_chunks(device_windows.recv[w], win.in_bytes,
            peers.data(), (int) peers.size(), blocks.data(), (int) blocks.size(), All.Ti_Current,
            kind_sizes, id_cap, g_foreign_remote_id.data(), (int) g_foreign_remote_id.size(),
            pipeline, pending);
        return install_status(result);
    };

    int step = 1, end = -admission[2], status = 0;
    if(step < n_steps && end == step) {return LET_UNPACK_INTERNAL;}
    const int serial = (!admission[3] || device_aliases || admission[5] != 0) ? 1 : 0;
    const int can_precompute = (!serial && admission[4] == 0 && admission[6] == 0) ? 1 : 0;
    int precomp_rounds = 0;
    if(serial) {
        gpu_let_encode_pipeline_close(encoder);
        encoder = nullptr;
    } else if(can_precompute) {
        /* OTH-03: precompute a deterministic LPT-balanced XOR-matching round schedule
         * in one MPI_Allgather (zero post-admission heap allocations; every step s in
         * [1, n_steps-1] is an independent symmetric 1-factor matching p = r ^ s). */
        const double credit_begin = my_second();
        MPI_Allgather(my_sb.data(), stride, MPI_INT, all_sb.data(), stride, MPI_INT, MPI_COMM_WORLD);
        credit_s += timediff(credit_begin, my_second());

        for(int s = 1; s < n_steps; ++s) {
            int peak = 0;
            for(int r = 0; r < NTask; ++r) {
                const int p = r ^ s;
                if(p >= NTask) {continue;}
                const int sb = all_sb[(size_t)r * (size_t)stride + (size_t)(s - 1)];
                const int rb = all_sb[(size_t)p * (size_t)stride + (size_t)(s - 1)];
                if(sb > peak) {peak = sb;}
                if(rb > peak) {peak = rb;}
            }
            lpt_peak[(size_t)(s - 1)] = peak;
            lpt_order[(size_t)(s - 1)] = s;
        }
        std::sort(lpt_order.begin(), lpt_order.end(), [&](int a, int b) {
            const int pa = lpt_peak[(size_t)(a - 1)], pb = lpt_peak[(size_t)(b - 1)];
            return (pa != pb) ? (pa > pb) : (a < b);
        });
        int n_bins = 0;
        bool lpt_ok = true;
        for(int idx = 0; idx < stride; ++idx) {
            const int s = lpt_order[(size_t)idx];
            if(lpt_peak[(size_t)(s - 1)] > GIZMO_LET_WINDOW_BYTES) {lpt_ok = false; break;}
            int best_b = -1;
            int best_peak = INT_MAX;
            for(int b = 0; b < n_bins; ++b) {
                int cand_peak = lpt_bin_peak[(size_t)b];
                bool fits = true;
                const size_t boff = (size_t)b * (size_t)NTask;
                for(int r = 0; r < NTask; ++r) {
                    const int p = r ^ s;
                    if(p >= NTask) {continue;}
                    const int sb = all_sb[(size_t)r * (size_t)stride + (size_t)(s - 1)];
                    const int rb = all_sb[(size_t)p * (size_t)stride + (size_t)(s - 1)];
                    if(sb > GIZMO_LET_WINDOW_BYTES - lpt_bin_out[boff + (size_t)r] ||
                       rb > GIZMO_LET_WINDOW_BYTES - lpt_bin_in[boff + (size_t)r]) {
                        fits = false;
                        break;
                    }
                    const int no = lpt_bin_out[boff + (size_t)r] + sb;
                    const int ni = lpt_bin_in[boff + (size_t)r] + rb;
                    if(no > cand_peak) {cand_peak = no;}
                    if(ni > cand_peak) {cand_peak = ni;}
                }
                if(fits && cand_peak < best_peak) {
                    best_peak = cand_peak;
                    best_b = b;
                }
            }
            if(best_b < 0) {
                if(n_bins >= max_lpt_bins) {lpt_ok = false; break;}
                best_b = n_bins++;
                const size_t boff = (size_t)best_b * (size_t)NTask;
                std::fill(lpt_bin_out.begin() + (ptrdiff_t)boff, lpt_bin_out.begin() + (ptrdiff_t)(boff + (size_t)NTask), 0);
                std::fill(lpt_bin_in.begin() + (ptrdiff_t)boff, lpt_bin_in.begin() + (ptrdiff_t)(boff + (size_t)NTask), 0);
                lpt_bin_cnt[(size_t)best_b] = 0;
                lpt_bin_peak[(size_t)best_b] = 0;
                best_peak = lpt_peak[(size_t)(s - 1)];
            }
            const size_t boff = (size_t)best_b * (size_t)NTask;
            for(int r = 0; r < NTask; ++r) {
                const int p = r ^ s;
                if(p >= NTask) {continue;}
                lpt_bin_out[boff + (size_t)r] += all_sb[(size_t)r * (size_t)stride + (size_t)(s - 1)];
                lpt_bin_in[boff + (size_t)r]  += all_sb[(size_t)p * (size_t)stride + (size_t)(s - 1)];
            }
            lpt_bin_peak[(size_t)best_b] = best_peak;
            lpt_bin_of[(size_t)(s - 1)] = best_b;
            lpt_bin_cnt[(size_t)best_b] += 1;
        }
        if(lpt_ok && n_bins >= 2) {
            sched_round_off[0] = 0;
            for(int b = 0; b < n_bins; ++b) {
                sched_round_off[(size_t)(b + 1)] = sched_round_off[(size_t)b] + lpt_bin_cnt[(size_t)b];
                lpt_bin_cnt[(size_t)b] = sched_round_off[(size_t)b];
            }
            for(int s = 1; s < n_steps; ++s) {
                const int b = lpt_bin_of[(size_t)(s - 1)];
                sched_steps[(size_t)(lpt_bin_cnt[(size_t)b]++)] = s;
            }
            precomp_rounds = n_bins;
        } else {
            /* Deterministic contiguous-prefix fallback using the same pre-allocated flat buffers. */
            int cur = 1, r_idx = 0, w_pos = 0;
            sched_round_off[0] = 0;
            while(cur < n_steps) {
                int global_end = n_steps;
                for(int r = 0; r < NTask; ++r) {
                    int out_b = 0, in_b = 0, e = cur;
                    for(; e < global_end; ++e) {
                        const int p = r ^ e;
                        if(p >= NTask) {continue;}
                        const int sb = all_sb[(size_t)r * (size_t)stride + (size_t)(e - 1)];
                        const int rb = all_sb[(size_t)p * (size_t)stride + (size_t)(e - 1)];
                        if(sb > GIZMO_LET_WINDOW_BYTES - out_b || rb > GIZMO_LET_WINDOW_BYTES - in_b) {break;}
                        out_b += sb; in_b += rb;
                    }
                    if(e < global_end) {global_end = e;}
                    if(global_end == cur) {break;}
                }
                if(global_end <= cur) {r_idx = 0; break;}
                for(int s = cur; s < global_end; ++s) {sched_steps[(size_t)(w_pos++)] = s;}
                sched_round_off[(size_t)(++r_idx)] = w_pos;
                cur = global_end;
            }
            precomp_rounds = r_idx;
        }
    }
    if(serial) {
        /* One-window schedules and a refused lookahead keep the original
         * encode, agree, exchange, install sequence. */
        while(step < n_steps) {
            auto &win = lane[0];
            prepare(win, step, end);
            if(!status) {status = plan_install(win);}
            if(!status && !win.send.empty() &&
               !gpu_let_encode_window(win.send.data(), (int) win.send.size(), device_windows.send[0])) {
                status = prepare_failed;
            }
            if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
            status = advance(win, status, step, end);
            if(status) {return failure_status(status);}
            const double wait_begin = my_second();
            post_recvs(0);
            post_sends(0);
            MPI_Waitall((int)(win.send.size() + win.recv.size()), win.requests.data(), MPI_STATUSES_IGNORE);
            wait_s += timediff(wait_begin, my_second());
            const double install_begin = my_second();
            status = install(0);
            install_s += timediff(install_begin, my_second());
            ++rounds;
            sent_bytes += win.out_bytes;
        }
        if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
        MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    } else if(precomp_rounds >= 2) {
        /* Each peer occurs once in this schedule. Independent windows can
         * post sends and install in readiness order into fixed foreign slots. */
        enum class SendState {Queued, Encoding, Posted, Done};
        struct Progress {
            int round = -1;
            SendState send = SendState::Queued;
            bool received = false, installed = false;
            double recv_begin = 0, send_begin = 0;
        } progress[2];
        GpuLetInstallPipeline *installer = nullptr;
        int encoding = -1, installing = -1;
        int next_round = 0;
        const int n_rounds = precomp_rounds;
        double encode_s = 0, install_begin = 0;

        auto refill = [&](int w) {
            if(next_round == n_rounds) {return;}
            auto &p = progress[w];
            const int r_lo = sched_round_off[(size_t)next_round];
            const int r_hi = sched_round_off[(size_t)(next_round + 1)];
            prepare_steps(lane[w], sched_steps.data() + r_lo, r_hi - r_lo, r_lo, r_hi);
            p = {};
            p.round = next_round++;
            p.recv_begin = my_second();
            post_recvs(w);
        };
        auto send_window = [&](int w, bool encoded) {
            auto &p = progress[w];
            p.send_begin = my_second();
            /* A failed producer still matches every posted receive. A short
             * frame prevents a peer from decoding an uninitialized window. */
            post_sends(w, !encoded);
            p.send = SendState::Posted;
        };
        auto test = [](int n, MPI_Request *req, MPI_Status *statuses) {
            if(!n) {return true;}
            int done = 0;
            const int rc = MPI_Testall(n, req, &done, statuses);
            if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "LET direct MPI_Testall failed");}
            return done != 0;
        };

        auto kick_encode = [&]() {
            if(encoding >= 0) {return;}
            // Prefer an older queued window when both need the shared encoder.
            const int first = (progress[1].round >= 0 && (progress[0].round < 0 || progress[1].round < progress[0].round)) ? 1 : 0;
            for(int i = 0; i < 2; ++i) {
                const int w = first ^ i;
                auto &p = progress[w];
                const auto &send = lane[w].send;
                if(p.round < 0 || p.send != SendState::Queued) {continue;}
                if(send.empty() || status == install_internal || gizmo_controlled_stop_local_reason()) {
                    send_window(w, send.empty());
                    continue;
                }
                /* A local scratch refusal still permits valid outgoing data. */
                const double begin = my_second();
                const bool ok = gpu_let_encode_window(send.data(), (int) send.size(), windows.send[w], encoder);
                encode_s += timediff(begin, my_second());
                if(ok) {
                    p.send = SendState::Encoding;
                    encoding = w;
                    break;
                }
                status = install_internal;
                send_window(w, false);
            }
        };

        refill(0);
        kick_encode();
        refill(1);
        const double progress_begin = my_second();
        while(rounds < n_rounds) {
            if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
            if(encoding >= 0) {
                int ok = 0;
                if(gpu_let_encode_window_query(encoder, ok)) {
                    if(!ok || gizmo_controlled_stop_local_reason()) {status = install_internal;}
                    send_window(encoding, ok && status != install_internal);
                    encoding = -1;
                    kick_encode();
                }
            }

            for(int w = 0; w < 2; ++w) {
                auto &p = progress[w];
                auto &win = lane[w];
                if(p.round < 0) {continue;}
                if(!p.received && test((int) win.recv.size(), win.requests.data(), recv_statuses.data())) {
                    p.received = true;
                    recv_s += timediff(p.recv_begin, my_second());
                    for(size_t r = 0; r < win.recv.size(); ++r) {
                        int got = 0;
                        if(MPI_Get_count(&recv_statuses[r], MPI_BYTE, &got) != MPI_SUCCESS ||
                           got != win.recv[r].bytes) {status = install_internal;}
                    }
                }
                if(p.send == SendState::Posted &&
                   test((int) win.send.size(), win.requests.data() + win.recv.size(), MPI_STATUSES_IGNORE)) {
                    p.send = SendState::Done;
                    send_s += timediff(p.send_begin, my_second());
                }
            }

            if(installing >= 0) {
                long long result;
                if(gpu_let_install_window_query(installer, result)) {
                    status = std::min(status, install_status(result));
                    install_s += timediff(install_begin, my_second());
                    progress[installing].installed = true;
                    installing = -1;
                }
            }
            if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
            if(installing < 0) {
                for(int w = 0; w < 2; ++w) {
                    auto &p = progress[w];
                    if(p.round < 0 || !p.received || p.installed) {continue;}
                    if(!status && !lane[w].recv.empty()) {
                        install_begin = my_second();
                        bool pending = false;
                        try {
                            status = plan_install(lane[w]);
                            if(!status) {status = install(w, &installer, &pending);}
                        } catch(...) {
                            status = install_internal;
                            pending = false;
                        }
                        if(pending) {
                            installing = w;
                            break;
                        }
                        install_s += timediff(install_begin, my_second());
                    }
                    p.installed = true;
                }
            }

            for(int w = 0; w < 2; ++w) {
                auto &p = progress[w];
                if(p.round < 0 || !p.installed || p.send != SendState::Done) {continue;}
                ++rounds;
                sent_bytes += lane[w].out_bytes;
                p.round = -1;
                refill(w);
            }

            kick_encode();
            force_exchange_pseudodata_progress();
        }
        /* Install time is elapsed time through the readback. Charge the
         * remaining pipeline wall time to progress, with overlap counted once. */
        wait_s += std::max(0., timediff(progress_begin, my_second()) - install_s - encode_s);
        gpu_let_install_pipeline_close(installer);
        if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
        const double final_vote_begin = my_second();
        MPI_Request final_vote;
        const int rc_vote = MPI_Iallreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD, &final_vote);
        if(rc_vote != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc_vote, "LET direct MPI_Iallreduce failed");}
        while(!test(1, &final_vote, MPI_STATUSES_IGNORE)) {
            force_exchange_pseudodata_progress();
        }
        credit_s += timediff(final_vote_begin, my_second());
        gpu_let_encode_pipeline_close(encoder);
        encoder = nullptr;
        g_let_pipe_windows += rounds;
        g_let_pipe_encode_s += encode_s;
        g_let_pipe_wait_s += wait_s;
        g_let_pipe_inst_s += install_s;
    } else {
        double encode_s = 0;
        auto begin_encode = [&](int w) {
            const auto &send = lane[w].send;
            if(send.empty()) {return true;}
            const double begin = my_second();
            const bool ok = gpu_let_encode_window(send.data(), (int) send.size(), windows.send[w], encoder);
            encode_s += timediff(begin, my_second());
            return ok;
        };
        auto finish_encode = [&](int w) {
            if(lane[w].send.empty()) {return true;}
            const double begin = my_second();
            const bool ok = gpu_let_encode_window_finish(encoder);
            encode_s += timediff(begin, my_second());
            return ok;
        };

        prepare(lane[0], step, end);
        status = advance(lane[0], 0, step, end);
        if(!status) {
            prepare(lane[1], step, end);
            post_recvs(0);
            post_recvs(1);
            status = begin_encode(0) && finish_encode(0) ? 0 : prepare_failed;
            if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
            MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if(status) {cancel_recvs(0); cancel_recvs(1);}
        }

        for(int w = 0; !status;) {
            auto &win = lane[w];
            const int other = w ^ 1;
            const bool lookahead = step < n_steps;
            post_sends(w);
            /* Encode reads only the leased local sources. Install writes the
             * reserved foreign range, so it can use the normal stream. */
            const bool launched = lookahead && begin_encode(other);

            if(!gizmo_controlled_stop_local_reason()) {status = plan_install(win);}
            double wait_begin = my_second();
            MPI_Waitall((int) win.recv.size(), win.requests.data(), MPI_STATUSES_IGNORE);
            const double recv_wait = timediff(wait_begin, my_second());
            recv_s += recv_wait;
            wait_s += recv_wait;
            const double install_begin = my_second();
            if(!status && !gizmo_controlled_stop_local_reason()) {status = install(w);}
            install_s += timediff(install_begin, my_second());
            wait_begin = my_second();
            MPI_Waitall((int) win.send.size(), win.requests.data() + win.recv.size(), MPI_STATUSES_IGNORE);
            const double send_wait = timediff(wait_begin, my_second());
            send_s += send_wait;
            wait_s += send_wait;
            ++rounds;
            sent_bytes += win.out_bytes;

            if(!lookahead) {
                if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
                MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                break;
            }
            const bool encoded = launched && finish_encode(other);
            if(!status && !encoded) {status = prepare_failed;}
            if(gizmo_controlled_stop_local_reason()) {status = install_internal;}
            status = advance(lane[other], status, step, end);
            if(status) {
                cancel_recvs(other);
                break;
            }
            /* Both request sets and the synchronous install have released w. */
            if(step < n_steps) {
                prepare(win, step, end);
                post_recvs(w);
            }
            w = other;
        }
        gpu_let_encode_pipeline_close(encoder);
        encoder = nullptr;
        g_let_pipe_windows += rounds;
        // Encode counts only exposed host enqueue and fence time.
        g_let_pipe_encode_s += encode_s;
        g_let_pipe_wait_s += wait_s;
        g_let_pipe_inst_s += install_s;
    }
    if(status) {return failure_status(status);}

    if(!refresh_same_gen) {
        for(int p = 0; p < NTask; ++p) {
            const int slot = tree_base + MaxNodes + slot_prefix[p];
            for(int j = rh[p]; j < rh[p] + recv_header_counts[p]; ++j) {
                leaf_links[2 * j + 1] = slot + header_recv[j].wire_offset;
            }
        }
        failed = !gpu_let_direct_topleaves(leaf_links.data(), n_headers, tree_base, true);
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(failed) {return LET_UNPACK_INTERNAL;}
        if(Nodes_base && !gpu_gravity_tree_host_aos_stale()) {
            for(int j = 0; j < n_headers; ++j) {Nodes[leaf_links[2 * j]].u.d.nextnode = leaf_links[2 * j + 1];}
        }
    }
    Numforeignnodes = (int) foreign_needed;
    const bool host_foreign_missing = (force_tree_host_foreign_slots() < Numforeignnodes) || gpu_gravity_tree_host_aos_stale();
    if(Numforeignnodes && Nodes_base && host_foreign_missing) {
        g_foreign_remote_ids_on_host = true;
        g_foreign_aos_lazy = 1;
        g_foreign_aos_lazy_nodes = Nodes_base;
        g_foreign_aos_lazy_mirror = gpu_gravity_tree_soa()->center;
        g_foreign_aos_lazy_generation = refresh_same_gen ? force_treebuild_generation()
                                                         : (force_treebuild_generation() + 1);
    }
    if(refresh_same_gen) {
        gpu_tree_note_foreign_mutation();
        grav_host_tree_invalidate();
    } else if(!device_aliases && NTask > 1 && Numforeignnodes == (int) foreign_needed &&
              saved_exit_links.size() == (size_t) n_headers) {
        try {
            g_let_recv_refresh.generation = force_treebuild_generation() + 1;
            g_let_recv_refresh.horizon_bin_mask = tree_horizon_bin_mask();
            g_let_recv_refresh.foreign_needed = foreign_needed;
            g_let_recv_refresh.recv_header_counts.assign(recv_header_counts, recv_header_counts + NTask);
            g_let_recv_refresh.recv_records.assign(recv_records, recv_records + NTask);
            g_let_recv_refresh.slot_prefix.assign(slot_prefix, slot_prefix + NTask);
            g_let_recv_refresh.recv_headers_flat = header_recv;
            g_let_recv_refresh.recv_exit_links = std::move(saved_exit_links);
            g_let_recv_refresh.patched_topleaf_links.clear();
            g_let_recv_refresh.has_patches = false;
            g_let_recv_refresh.valid = true;
        } catch(const std::bad_alloc &) {
            g_let_recv_refresh.valid = false;
            g_let_recv_refresh.has_patches = false;
            g_let_recv_refresh.patched_topleaf_links.clear();
        }
    }
    Numforeignnodes_highwater = std::max((long long) Numforeignnodes_highwater, foreign_needed);
    g_let_phase_t[3] = wait_s; g_let_phase_t[4] = install_s; g_let_phase_t[5] = 0;
    if(ThisTask == 0) {
        g_let_direct_sent_bytes += sent_bytes;
        g_let_direct_recv_s += recv_s;
        g_let_direct_send_s += send_s;
        if(serial) {g_let_direct_serial_s += wait_s;}
        g_let_direct_credit_s += credit_s;
    }
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    b0_let_pending_total += uint64_t(sent_bytes) + header_send.size() * sizeof(LETSubtreeHeader);
#endif
    if(PRINT_STATUS_THIS_STEP) {
        long long global = 0;
        MPI_Reduce(&sent_bytes, &global, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            if(device_aliases) {
                printf("LET GPU-packed pinned: %lld rounds, %lld payload bytes\n", rounds, global);
            } else {
                printf("LET GPU-direct: %lld rounds, %lld device payload bytes, 0 host payload bytes\n", rounds, global);
            }
        }
    }
    return LET_OK;
}

/* Host cover, selection, install and repair still read the AoS tree. */
static bool let_has_host_aos()
{
    return Nodes_base && Extnodes_base && !gpu_gravity_tree_host_aos_stale();
}

static void let_stop_missing_host_aos(const char *operation)
{
    if(ThisTask == 0) {
        printf("LET %s requires host Nodes_base and Extnodes_base on every rank. Stopping.\n", operation);
        fflush(stdout);
    }
    endrun(90001121);
}

/* Outstanding pseudodata still drains in the caller, in collective order. */
static bool let_require_host_aos(const char *operation)
{
    int missing = !gpu_gravity_tree_ensure_host_aos("let_fallback") || !let_has_host_aos();
    MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(missing) {let_stop_missing_host_aos(operation);}
    return !missing;
}

static let_exchange_status_t let_exchange_nodes_impl(unsigned char **send_buf_per_rank,
                                   unsigned char **send_kinds_per_rank,
                                   const size_t *send_payload_bytes_per_rank,
                                   const int *send_count_per_rank,
                                   const int *send_units_per_rank,
                                   struct LETSubtreeHeader **send_hdr_per_rank,
                                   const int *send_hdr_count_per_rank,
                                   long long *foreign_needed_out,
                                   int *all_soa_gpu_out = NULL,
                                   long long invalid_count = 0, int invalid_first = -1,
                                   const GizmoLetMpiWindows *direct = nullptr, bool *capacity_refused = nullptr,
                                   const GizmoLetMpiWindows *device_aliases = nullptr)
{
    /* A previous lazy import belongs to the old exchange/tree.  Its foreign slots
     * are about to be reused, so invalidate the token without materializing it. */
    g_foreign_aos_lazy = 0;
    g_foreign_aos_lazy_nodes = NULL;
    g_foreign_aos_lazy_mirror = NULL;
    g_foreign_aos_lazy_generation = -1;
    double mpi_wait_s = 0.0, install_s = 0.0, drain_s = 0.0;
    int all_soa_gpu_local = 0;
    const bool source_packed_here = (all_soa_gpu_out != nullptr);
    if(!all_soa_gpu_out) {all_soa_gpu_out = &all_soa_gpu_local;}
    *all_soa_gpu_out = gpu_let_foreign_device_resident_supported();
    // GPU installs form a prefix of the XOR steps, even though their slots are in rank order.
    int async_step_end = 1;
    /* First exchange the record counts, the encoded sizes and the header counts.  Records decide the
     * foreign slots and capacity; the encoded sizes decide the transport and its rounds. */
    static std::vector<int> s_send_counts_int, s_recv_counts_int, s_send_units_int, s_recv_units_int;
    static std::vector<int> s_send_hdr_counts, s_recv_hdr_counts, s_peer_counts;
    static std::vector<int> s_send_chunk_counts, s_recv_chunk_counts;
    static std::vector<const int *> s_send_chunks;
    const int nfields = direct ? 4 : 3;
    int local_alloc_ok = 1;
    try
    {
        s_send_counts_int.resize((size_t) NTask); s_recv_counts_int.resize((size_t) NTask);
        s_send_units_int.resize((size_t) NTask); s_recv_units_int.resize((size_t) NTask);
        s_send_hdr_counts.resize((size_t) NTask); s_recv_hdr_counts.resize((size_t) NTask);
        s_peer_counts.resize(2ULL * nfields * NTask);
        if(direct) {
            s_send_chunk_counts.resize(NTask);
            s_recv_chunk_counts.resize(NTask);
            s_send_chunks.resize(NTask);
        }
    }
    catch(const std::bad_alloc &)
    {
        local_alloc_ok = 0;
    }
    /* The public transport-only entry point has no source-pack diagnostics. */
    long long any[] = {source_packed_here ? g_let_malformed_singleton : 0,
                       source_packed_here ? g_let_kicked_records : 0,
                       invalid_count, !local_alloc_ok, !direct && !let_has_host_aos()};
    MPI_Allreduce(MPI_IN_PLACE, any, 5, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(source_packed_here) {OTH_B0_SAVED(1);}
    if(any[0] > 0 || any[1] > 0 || any[2] > 0)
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
        if(invalid_count > 0)
            printf("LET pack FATAL: rank=%d found %lld invalid child indices (lowest index %d; "
                   "particle slots %d, node base %d, live nodes %d).\n", ThisTask,
                   invalid_count, invalid_first,
                   All.TreeParticleSlots, All.TreeNodeIndexBase, Numnodestree);
        fflush(stdout);
        endrun(any[1] > 0 ? 90001028 : any[2] > 0 ? 90001024 : 90000093);
        return LET_UNPACK_INTERNAL;    /* the caller still drains the posted pseudo exchange */
    }
    if(any[4]) {
        let_stop_missing_host_aos("staged install");
        return LET_UNPACK_INTERNAL;
    }
    if(any[3]) {return LET_PACK_OOM;}
    int *send_counts_int = s_send_counts_int.data();
    int *recv_counts_int = s_recv_counts_int.data();
    int *send_units_int  = s_send_units_int.data();
    int *recv_units_int  = s_recv_units_int.data();
    int *send_hdr_counts = s_send_hdr_counts.data();
    int *recv_hdr_counts = s_recv_hdr_counts.data();
    {
        /* Chunk counts ride the direct metadata exchange so both chunk
         * tables can be reserved and voted on together. */
        int *out = s_peer_counts.data(), *in = out + size_t(nfields) * NTask;
        for(int r = 0; r < NTask; r++)
        {
            int *fields = out + size_t(nfields) * r;
            fields[0] = send_count_per_rank[r];
            fields[1] = send_units_per_rank[r];
            fields[2] = send_hdr_count_per_rank[r];
            if(direct) {
                fields[3] = s_send_chunk_counts[r] = gpu_let_direct_chunks(r, &s_send_chunks[r]);
            }
        }
        MPI_Alltoall(out, nfields, MPI_INT, in, nfields, MPI_INT, MPI_COMM_WORLD);
        for(int r = 0; r < NTask; r++)
        {
            const int *fields = in + size_t(nfields) * r;
            send_counts_int[r] = send_count_per_rank[r]; recv_counts_int[r] = fields[0];
            send_units_int[r] = send_units_per_rank[r]; recv_units_int[r] = fields[1];
            send_hdr_counts[r] = send_hdr_count_per_rank[r]; recv_hdr_counts[r] = fields[2];
            if(direct) {s_recv_chunk_counts[r] = fields[3];}
        }
    }

    /* Only the receive total is needed here, to settle capacity before any window installs.
     * Accumulate in 64-bit so large imports cannot wrap before the collective overflow check. */
    long long total_recv = 0;
    for(int r = 0; r < NTask; r++) { total_recv += (long long) recv_counts_int[r]; }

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
    static std::vector<int> s_slot_prefix;
    int slot_alloc_ok = 1;
    try {s_slot_prefix.resize((size_t) NTask);} catch(const std::bad_alloc &) {slot_alloc_ok = 0;}
    const int direct_device_only = (direct && gpu_gravity_tree_host_aos_stale()
                                    && !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent()) ? 1 : 0;
    long long foreign_needed = (long long) Numforeignnodes + total_recv;
    if(foreign_needed_out) *foreign_needed_out = foreign_needed;
    const long long needs_grow_local = force_tree_foreign_needs_physical_grow_mode(foreign_needed, direct_device_only);
    int pre_sidecar_bad = 0;
#ifdef LET_FOREIGN_LEAF_IDS
    /* Keep vote slot 1 purely about physical node storage: ensure ForeignLeafID capacity
     * locally on the steady direct no-grow path (without full memset since direct device
     * decode overwrites every installed slot [Numforeignnodes..foreign_needed), zeroing
     * non-leaves), folding any allocation failure into pre_sidecar_bad (vote slot [4] ->
     * LET_FOREIGN_STORAGE_SHORT). */
    if(direct && needs_grow_local == 0 && foreign_needed > 0 && slot_alloc_ok)
    {
        const int want_id = ((long long) AllocatedForeignNodes > foreign_needed)
            ? AllocatedForeignNodes : (int) foreign_needed;
        if(let_foreign_leaf_id_ensure_cap(want_id) != 0
           && (want_id == (int) foreign_needed || let_foreign_leaf_id_ensure_cap((int) foreign_needed) != 0))
        {
            printf("LET install: rank %d could not allocate the foreign-leaf ID sidecar for %lld slots. Stopping.\n",
                   ThisTask, foreign_needed);
            fflush(stdout);
            pre_sidecar_bad = 1;
        }
    }
#endif
    if(direct && needs_grow_local == 0 && !pre_sidecar_bad && foreign_needed > 0 && AllocatedForeignNodes > 0)
    {
        const struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
        const int host_ok = direct_device_only
                            || (Nodes_base && ForeignLeafTag && ForeignLeafType && ForeignLeafZeta && ForeignLeafSoft
                                && force_tree_host_foreign_slots() >= AllocatedForeignNodes);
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
            pre_sidecar_bad = 1;
        }
    }
    long long foreign_vote_local[5] = {
        (foreign_needed > (long long) MaxForeignNodes) ? 1 : 0,
        needs_grow_local,
        foreign_needed,
        slot_alloc_ok ? 0 : 1,
        pre_sidecar_bad ? 1 : 0
    };
    long long foreign_vote_any[5] = {0, 0, 0, 0, 0};
    MPI_Allreduce(foreign_vote_local, foreign_vote_any, 5, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(foreign_vote_any[0])
    {
        return LET_OVERFLOW_RETRYABLE;
    }

    const double grow_begin = my_second();
    int p2p_meta_ok_local = 1;
    int pre_payload_p2p_bad = 0;
    const size_t unit_sz = LET_WIRE_UNIT_BYTES;   /* the encoded streams travel in whole units */
    const size_t hdr_sz  = sizeof(struct LETSubtreeHeader);
    int pattern_bits = 0;
    while((1 << pattern_bits) < NTask) pattern_bits++;
    const int n_steps = (1 << pattern_bits);   /* steps 1..n_steps-1 cover every pair once */
    long long round_budget = (long long) FreeBytes / 2;
    if(round_budget > (long long) INT_MAX * (long long) unit_sz) round_budget = (long long) INT_MAX * (long long) unit_sz;
    if(round_budget < 1) round_budget = 1;
    auto step_bytes_fb = [&](int step) -> long long {
        int peer = ThisTask ^ step;
        if(peer >= NTask || peer == ThisTask) return 0;
        return (long long) send_units_int[peer] * (long long) unit_sz
             + (long long) recv_units_int[peer] * (long long) unit_sz
             + (long long) send_hdr_counts[peer] * (long long) hdr_sz
             + (long long) recv_hdr_counts[peer] * (long long) hdr_sz;
    };
    auto step_bytes_p2p = [&](int step) -> long long {
        int peer = ThisTask ^ step;
        if(peer >= NTask || peer == ThisTask) return 0;
        return (long long) recv_units_int[peer] * (long long) unit_sz
             + (long long) recv_hdr_counts[peer] * (long long) hdr_sz;
    };
    static std::vector<int> s_send_offsets, s_recv_offsets, s_send_hdr_offsets, s_recv_hdr_offsets;
    static std::vector<int> s_round_send_units, s_round_recv_units, s_round_send_hdr_counts;
    static std::vector<int> s_round_recv_hdr_counts, s_round_recv_records;
    const bool steady_direct_no_grow = (direct && foreign_vote_any[1] == 0);
    if(steady_direct_no_grow)
    {
        g_let_grow_s = timediff(grow_begin, my_second());
        g_let_pregrow_s += g_let_grow_s;
        if(foreign_vote_any[4]) {return LET_FOREIGN_STORAGE_SHORT;}
        if(foreign_vote_any[3]) {return LET_PACK_OOM;}
    }
    else
    {
        /* force_tree_grow_foreign_storage reserves geometric + patch headroom when it fits,
         * proactively piggybacks tight ranks when foreign_vote_any[1] is set (0 extra barriers),
         * and falls back silently to exact foreign_needed under memory pressure. */
        force_tree_set_sync_grow_hint(foreign_vote_any[2]);
        force_tree_set_device_only_foreign_grow(direct_device_only);
        int grow_failed_local = (force_tree_grow_foreign_storage(foreign_needed, foreign_vote_any[1] != 0) != 0) ? 1 : 0;
        if(!grow_failed_local && foreign_needed > 0 && AllocatedForeignNodes > 0)
        {
            const struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
            const int host_ok = direct_device_only
                                || (Nodes_base && ForeignLeafTag && ForeignLeafType && ForeignLeafZeta && ForeignLeafSoft
                                    && force_tree_host_foreign_slots() >= AllocatedForeignNodes);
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
#ifdef LET_FOREIGN_LEAF_IDS
        if(!grow_failed_local && let_foreign_leaf_id_reserve(AllocatedForeignNodes) != 0)
        {
            if((long long) AllocatedForeignNodes == foreign_needed
               || let_foreign_leaf_id_reserve((int) foreign_needed) != 0)
            {
                printf("LET install: rank %d could not allocate the foreign-leaf ID sidecar for %lld slots. Stopping.\n",
                       ThisTask, foreign_needed);
                fflush(stdout);
                grow_failed_local = 1;
            }
        }
#endif
        p2p_meta_ok_local = !grow_failed_local && slot_alloc_ok;
        for(int s = 1; !direct && s < n_steps && p2p_meta_ok_local; s++)
        {
            const int peer = ThisTask ^ s;
            if(peer >= NTask || peer == ThisTask) continue;
            if(recv_units_int[peer] > 0)
            {
                const uint64_t rstream = (uint64_t) recv_units_int[peer] * (uint64_t) unit_sz;
                const uint64_t rk = (recv_counts_int[peer] > 0) ? (uint64_t) recv_counts_int[peer] : 0ULL;
                if(rk == 0 || rk > rstream) {p2p_meta_ok_local = 0; break;}
            }
            if(send_units_int[peer] > 0)
            {
                const uint64_t sstream = (uint64_t) send_units_int[peer] * (uint64_t) unit_sz;
                const uint64_t sk = (send_count_per_rank[peer] > 0) ? (uint64_t) send_count_per_rank[peer] : 0ULL;
                if(sk == 0 || sk > sstream || !send_buf_per_rank[peer]) {p2p_meta_ok_local = 0; break;}
                if(send_kinds_per_rank && send_kinds_per_rank[peer])
                {
                    if(!send_payload_bytes_per_rank || send_payload_bytes_per_rank[peer] != (size_t)(sstream - sk))
                        {p2p_meta_ok_local = 0; break;}
                }
            }
            if(send_hdr_counts[peer] > 0 && !send_hdr_per_rank[peer]) {p2p_meta_ok_local = 0; break;}
        }
        int off_alloc_ok = 1;
        if(!direct && !grow_failed_local && slot_alloc_ok) try
        {
            s_send_offsets.resize((size_t) NTask); s_recv_offsets.resize((size_t) NTask);
            s_send_hdr_offsets.resize((size_t) NTask); s_recv_hdr_offsets.resize((size_t) NTask);
            s_round_send_units.resize((size_t) NTask); s_round_recv_units.resize((size_t) NTask);
            s_round_send_hdr_counts.resize((size_t) NTask); s_round_recv_hdr_counts.resize((size_t) NTask);
            s_round_recv_records.resize((size_t) NTask);
        }
        catch(const std::bad_alloc &)
        {
            off_alloc_ok = 0;
        }
        int pre_payload[] = {grow_failed_local, !slot_alloc_ok, !p2p_meta_ok_local, !off_alloc_ok};
        MPI_Allreduce(MPI_IN_PLACE, pre_payload, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        pre_payload_p2p_bad = pre_payload[2];
        g_let_grow_s = timediff(grow_begin, my_second());
        if(direct) {g_let_pregrow_s += g_let_grow_s;}
        if(pre_payload[0]) {return LET_FOREIGN_STORAGE_SHORT;}
        OTH_B0_SAVED(pre_payload[1] ? 1 : 3);
        if(pre_payload[1] || pre_payload[3]) {return LET_PACK_OOM;}
    }
    int *slot_prefix = s_slot_prefix.data();
    {
        int acc = Numforeignnodes;
        for(int r = 0; r < NTask; r++) { slot_prefix[r] = acc; acc += recv_counts_int[r]; }
        g_patch_slot_ranges.clear();
        try
        {
            g_foreign_slot_prefix.resize((size_t) NTask + 1);
            for(int r = 0; r < NTask; r++) { g_foreign_slot_prefix[(size_t) r] = slot_prefix[r]; }
            g_foreign_slot_prefix[(size_t) NTask] = acc;
            const int n_rid = direct ? (int) foreign_needed : AllocatedForeignNodes;
            g_foreign_remote_id.resize((size_t) n_rid);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_rid))
#endif
            for(int q = 0; q < n_rid; q++) {g_foreign_remote_id[(size_t) q] = INT_MIN;}
        }
        catch(const std::bad_alloc &)
        {
            /* Patch provenance is purely an optimization; clear it cleanly so MPI continues
             * and any later shortfall falls back to a full tree rebuild. */
            g_foreign_slot_prefix.clear();
            g_foreign_remote_id.clear();
        }
    }

    if(direct) {
        *all_soa_gpu_out = 1;
        return let_exchange_direct(*direct, send_hdr_per_rank, send_hdr_counts, recv_hdr_counts,
                                   recv_counts_int, slot_prefix, foreign_needed, *capacity_refused,
                                   s_send_chunk_counts.data(), s_recv_chunk_counts.data(), s_send_chunks.data(),
                                   device_aliases);
    }
    const bool p2p_meta_ok_all = (pre_payload_p2p_bad == 0);

    /* The heaviest single pair, over the WHOLE walk rather than however far the rounds got.  It is
     * the floor on how short a round can be made, so it is what says whether pairing can still keep
     * this inside the arena -- and it is wanted most precisely in the run that stops early, which is
     * exactly the run that would not have scanned every step. */
    long long largest_pair_bytes = 0;
    for(int s = 1; s < n_steps; s++)
    {
        long long b = p2p_meta_ok_all ? step_bytes_p2p(s) : step_bytes_fb(s);
        if(b > largest_pair_bytes) largest_pair_bytes = b;
    }
    int *send_offsets = s_send_offsets.data(), *recv_offsets = s_recv_offsets.data();
    int *send_hdr_offsets = s_send_hdr_offsets.data(), *recv_hdr_offsets = s_recv_hdr_offsets.data();
    int *round_send_units = s_round_send_units.data(), *round_recv_units = s_round_recv_units.data();
    int *round_send_hdr_counts = s_round_send_hdr_counts.data();
    int *round_recv_hdr_counts = s_round_recv_hdr_counts.data(), *round_recv_records = s_round_recv_records.data();

    let_exchange_status_t unpack_status = LET_OK;
    int step = 1;   /* next step of the exchange pattern; the same on every rank */
    int rounds_done = 0;
    long long largest_round_bytes = 0;

    /* These buffers are outside the mymalloc stack: they are reused between rounds and
     * trimmed after an unusually large build, so their lifetime cannot disturb LIFO frees. */
    static std::vector<unsigned char> s_flat_recv;
    static std::vector<struct LETSubtreeHeader> s_flat_hdr_recv;
    static std::vector<MPI_Request> win_reqs[2];
    static std::vector<int> win_peers[2];

    auto chunk_reqs = [](uint64_t bytes) -> uint64_t {
        return (bytes + GIZMO_ALLTOALLV_P2P_CHUNK_BYTES - 1) / GIZMO_ALLTOALLV_P2P_CHUNK_BYTES;
    };
    auto round_bytes = [&](long long su, long long ru, long long sh, long long rh, bool p2p) {
        size_t bytes = gizmo_mymalloc_rounded_size((size_t) ru * unit_sz + 1)
                     + gizmo_mymalloc_rounded_size((size_t) rh * hdr_sz + 1);
        if(!p2p)
        {
            bytes += gizmo_mymalloc_rounded_size((size_t) su * unit_sz + 1)
                   + gizmo_mymalloc_rounded_size((size_t) sh * hdr_sz + 1);
        }
        return bytes;
    };
    auto window_steps = [](int steps) {
        return (steps >= 16) ? IMIN(64, IMAX(16, steps / 8)) : steps;
    };

    while(step < n_steps)
    {
        /* Each lane is a monotone prefix that fits both the sizing budget and actual
         * arena admission. Permit a single pair above the sizing budget if it fits
         * in the arena, as in the unrounded sizing path. */
        int prefixes[] = {0, 0};
        long long su = 0, ru = 0, sh = 0, rh = 0;
        uint64_t requests = 0, admitted_requests = 0, first_step_requests = 0;
        bool p2p_room = p2p_meta_ok_all, fb_room = true;
        for(int s = step; s < n_steps && (p2p_room || fb_room); s++)
        {
            const int peer = ThisTask ^ s;
            if(peer < NTask)
            {
                su += send_units_int[peer]; ru += recv_units_int[peer];
                sh += send_hdr_counts[peer]; rh += recv_hdr_counts[peer];
            }
            if(su > INT_MAX || ru > INT_MAX || sh > INT_MAX || rh > INT_MAX) {break;}
            const long long recv_bytes = ru * (long long) unit_sz + rh * (long long) hdr_sz;
            const long long both_bytes = recv_bytes + su * (long long) unit_sz + sh * (long long) hdr_sz;
            if(p2p_room)
            {
                p2p_room = (s == step || recv_bytes <= round_budget)
                    && gizmo_alloc_fits_this_rank(round_bytes(su, ru, sh, rh, true), 2);
                if(p2p_room && peer < NTask)
                {
                    const uint64_t send = (uint64_t) send_units_int[peer] * unit_sz;
                    const uint64_t recv = (uint64_t) recv_units_int[peer] * unit_sz;
                    const uint64_t sk = send ? (uint64_t) send_counts_int[peer] : 0;
                    const uint64_t rk = recv ? (uint64_t) recv_counts_int[peer] : 0;
                    requests += chunk_reqs(sk) + chunk_reqs(send - sk) + chunk_reqs(rk) + chunk_reqs(recv - rk)
                              + chunk_reqs((uint64_t) send_hdr_counts[peer] * hdr_sz)
                              + chunk_reqs((uint64_t) recv_hdr_counts[peer] * hdr_sz);
                    p2p_room = (requests <= (uint64_t) INT_MAX);
                }
                if(p2p_room)
                {
                    prefixes[0]++;
                    admitted_requests = requests;
                    if(s == step) {first_step_requests = requests;}
                }
            }
            if(fb_room)
            {
                fb_room = (s == step || both_bytes <= round_budget)
                    && gizmo_alloc_fits_this_rank(round_bytes(su, ru, sh, rh, false), 4);
                if(fb_room) {prefixes[1]++;}
            }
        }

        win_reqs[0].clear(); win_reqs[1].clear();
        win_peers[0].clear(); win_peers[1].clear();
        if(prefixes[0])
        {
            /* Any agreed prefix is shorter, so this reservation also covers every
             * window the vote can select. Posting cannot reallocate metadata. */
            auto reserve_windows = [&](int steps, uint64_t reqs) {
                try
                {
                    for(int w = 0; w < 2; w++)
                    {
                        win_reqs[w].reserve((size_t) reqs);
                        win_peers[w].reserve((size_t) window_steps(steps));
                    }
                }
                catch(const std::bad_alloc &) {return false;}
                return true;
            };
            if(!reserve_windows(prefixes[0], admitted_requests))
            {
                prefixes[0] = (prefixes[0] > 1 && reserve_windows(1, first_step_requests)) ? 1 : 0;
            }
        }

        int admitted[2];
        MPI_Allreduce(prefixes, admitted, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        OTH_B0_SAVED(1);
        const bool p2p_ok_all = (admitted[0] > 0);
        const int steps_this_round = p2p_ok_all ? admitted[0] : admitted[1];
        if(steps_this_round == 0)
        {
            if(prefixes[0] == 0 || prefixes[1] == 0)
            {
                printf("LET exchange: rank %d cannot admit XOR step %d (P2P prefix %d, fallback prefix %d, "
                       "%g MB arena free). Raise Working_Mem_Pool_Per_Task_in_MB or spread the run over more ranks. Stopping.\n",
                       ThisTask, step, prefixes[0], prefixes[1], (double) FreeBytes / (1024.0 * 1024.0));
                fflush(stdout);
            }
            unpack_status = LET_ARENA_SHORT;
            break;
        }

        for(int r = 0; r < NTask; r++)
        {
            round_send_units[r]     = 0; round_recv_units[r]     = 0; round_recv_records[r] = 0;
            round_send_hdr_counts[r] = 0; round_recv_hdr_counts[r] = 0;
        }
        /* Both directions of a step are the same partner, so this rank already knows what it will
         * receive as well as what it will send -- no exchange is needed to find out.  A step whose
         * partner does not exist, or has nothing to trade, simply contributes nothing. */
        const int round_s0 = step;
        const int round_s1 = step + steps_this_round;
        for(int s = round_s0; s < round_s1; s++)
        {
            int peer = ThisTask ^ s;
            if(peer >= NTask || peer == ThisTask) continue;
            round_send_units[peer]     = send_units_int[peer];
            round_send_hdr_counts[peer] = send_hdr_counts[peer];
            round_recv_units[peer]     = recv_units_int[peer];
            round_recv_records[peer]    = recv_counts_int[peer];
            round_recv_hdr_counts[peer] = recv_hdr_counts[peer];
        }

        int s_off = 0, r_off = 0, hs_off = 0, hr_off = 0;
        for(int r = 0; r < NTask; r++)
        {
            send_offsets[r]     = s_off;
            recv_offsets[r]     = r_off;
            send_hdr_offsets[r] = hs_off;
            recv_hdr_offsets[r] = hr_off;
            s_off  += round_send_units[r];
            r_off  += round_recv_units[r];
            hs_off += round_send_hdr_counts[r];
            hr_off += round_recv_hdr_counts[r];
        }

#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
        if(source_packed_here)
        {
            b0_let_pending_total += (uint64_t) s_off * unit_sz + (uint64_t) hs_off * hdr_sz;
        }
#endif
        step = round_s1;
        const int win_step = window_steps(steps_this_round);
        const int n_win = (steps_this_round + win_step - 1) / win_step;
        rounds_done++;
        largest_round_bytes = std::max(largest_round_bytes,
            (long long) round_bytes(s_off, r_off, hs_off, hr_off, p2p_ok_all));

        if(p2p_ok_all)
        {
            unsigned char *flat_recv = NULL;
            struct LETSubtreeHeader *flat_hdr_recv = NULL;
            int flat_recv_persistent = 0, flat_hdr_recv_persistent = 0;
            try
            {
                const size_t need = (size_t) r_off * unit_sz + 1;
                if(let_foreign_device_resident_runtime()) {
                    flat_recv = let_flat_recv_get_pinned(need);
                    if(flat_recv) {flat_recv_persistent = 2;}
                }
                if(!flat_recv) {s_flat_recv.resize(need); flat_recv = s_flat_recv.data(); flat_recv_persistent = 1;}
            }
            catch(const std::bad_alloc &)
            {
                flat_recv = (unsigned char *) mymalloc("LET_flat_recv", (size_t) r_off * unit_sz + 1);
            }
            try
            {
                s_flat_hdr_recv.resize((size_t) hr_off);
                flat_hdr_recv = s_flat_hdr_recv.data();
                flat_hdr_recv_persistent = 1;
            }
            catch(const std::bad_alloc &)
            {
                flat_hdr_recv = (struct LETSubtreeHeader *) mymalloc("LET_flat_hdr_recv",
                    (size_t) hr_off * hdr_sz + 1);
            }

            /* On the windowed P2P path, lay out recv_offsets and recv_hdr_offsets in XOR
             * step order (s = round_s0 .. round_s1 - 1) so every window w occupies ONE
             * contiguous byte slice of flat_recv completely disjoint from window w+1's
             * in-flight MPI_Irecv destinations, and GPU install uploads each byte once. */
            int p2p_r_off = 0, p2p_hr_off = 0;
            for(int s = round_s0; s < round_s1; s++)
            {
                const int peer = ThisTask ^ s;
                if(peer >= NTask || peer == ThisTask) continue;
                recv_offsets[peer]     = p2p_r_off;
                recv_hdr_offsets[peer] = p2p_hr_off;
                p2p_r_off  += round_recv_units[peer];
                p2p_hr_off += round_recv_hdr_counts[peer];
            }

            LetAsyncExchangeGuard async_exchange;
            if(*all_soa_gpu_out && unpack_status == LET_OK && r_off > 0)
            {
                size_t max_win_wire_bytes = 0, max_win_blocks = 0;
                for(int w = 0; w < n_win; w++)
                {
                    const int s0 = round_s0 + w * win_step;
                    const int s1 = IMIN(round_s1, s0 + win_step);
                    size_t win_units = 0, win_blocks = 0;
                    for(int s = s0; s < s1; s++)
                    {
                        const int peer = ThisTask ^ s;
                        if(peer >= NTask || peer == ThisTask) {continue;}
                        win_units += (size_t) round_recv_units[peer];
                        win_blocks += let_decode_block_bound(round_recv_records[peer], round_recv_hdr_counts[peer]);
                    }
                    max_win_wire_bytes = std::max(max_win_wire_bytes, win_units * unit_sz);
                    max_win_blocks = std::max(max_win_blocks, win_blocks);
                }
                async_exchange.prepare(max_win_wire_bytes, max_win_blocks, flat_recv_persistent == 2);
            }

            /* Windowed double-buffered XOR direct-P2P exchange: up to 2 windows are live
             * concurrently (<= 128 peers -> <= 768 unchunked requests/rank, plus any extra
             * chunked requests for payloads > GIZMO_ALLTOALLV_P2P_CHUNK_BYTES, down from
             * ~6,138 at 1024 ranks), overlapping host/GPU decode of window w with NIC
             * transfers of window w+1 into disjoint XOR-ordered slices of flat_recv. */
            auto post_chunked_vec = [&](std::vector<MPI_Request> &reqs, int is_send, const void *sptr, void *rptr, uint64_t nbytes, int peer, int tag) {
                uint64_t off = 0;
                while(off < nbytes)
                {
                    const uint64_t rem = nbytes - off;
                    const int chunk = (rem > GIZMO_ALLTOALLV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLTOALLV_P2P_CHUNK_BYTES : (int) rem;
                    MPI_Request req = MPI_REQUEST_NULL;
                    int rc = MPI_SUCCESS;
                    if(is_send)
                        rc = MPI_Isend((const unsigned char *) sptr + off, chunk, MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req);
                    else
                        rc = MPI_Irecv((unsigned char *) rptr + off, chunk, MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req);
                    if(rc != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, is_send ? "let_exchange_nodes: MPI_Isend failed" : "let_exchange_nodes: MPI_Irecv failed");
                    reqs.push_back(req);
                    off += (uint64_t) chunk;
                }
            };
            auto post_window = [&](int w, std::vector<MPI_Request> &reqs, std::vector<int> &peers) {
                reqs.clear();
                peers.clear();
                const int s0 = round_s0 + w * win_step;
                const int s1 = IMIN(round_s1, s0 + win_step);
                for(int s = s0; s < s1; s++)
                {
                    const int peer = ThisTask ^ s;
                    if(peer >= NTask || peer == ThisTask) continue;
                    if(round_recv_units[peer] > 0 || round_recv_hdr_counts[peer] > 0 || round_recv_records[peer] != 0)
                    {
                        peers.push_back(peer);
                    }
                    if(round_recv_units[peer] > 0)
                    {
                        unsigned char *dst = flat_recv + (size_t) recv_offsets[peer] * unit_sz;
                        const uint64_t rstream = (uint64_t) round_recv_units[peer] * (uint64_t) unit_sz;
                        const uint64_t rk = (uint64_t) round_recv_records[peer];
                        post_chunked_vec(reqs, 0, NULL, dst, rk, peer, TAG_LET_KINDS);
                        if(rstream > rk) {post_chunked_vec(reqs, 0, NULL, dst + rk, rstream - rk, peer, TAG_LET_PAY);}
                    }
                    if(round_recv_hdr_counts[peer] > 0)
                    {
                        post_chunked_vec(reqs, 0, NULL, flat_hdr_recv + recv_hdr_offsets[peer],
                                         (uint64_t) round_recv_hdr_counts[peer] * (uint64_t) hdr_sz, peer, TAG_LET_HDR);
                    }
                }
                for(int s = s0; s < s1; s++)
                {
                    const int peer = ThisTask ^ s;
                    if(peer >= NTask || peer == ThisTask) continue;
                    if(round_send_units[peer] > 0)
                    {
                        const uint64_t sstream = (uint64_t) round_send_units[peer] * (uint64_t) unit_sz;
                        const uint64_t sk = (uint64_t) send_count_per_rank[peer];
                        const int split = (send_kinds_per_rank && send_kinds_per_rank[peer]) ? 1 : 0;
                        const unsigned char *kptr = split ? send_kinds_per_rank[peer] : send_buf_per_rank[peer];
                        const unsigned char *pptr = split ? send_buf_per_rank[peer] : (send_buf_per_rank[peer] + sk);
                        post_chunked_vec(reqs, 1, kptr, NULL, sk, peer, TAG_LET_KINDS);
                        if(sstream > sk) {post_chunked_vec(reqs, 1, pptr, NULL, sstream - sk, peer, TAG_LET_PAY);}
                    }
                    if(round_send_hdr_counts[peer] > 0)
                    {
                        post_chunked_vec(reqs, 1, send_hdr_per_rank[peer], NULL,
                                         (uint64_t) round_send_hdr_counts[peer] * (uint64_t) hdr_sz, peer, TAG_LET_HDR);
                    }
                }
            };

            if(n_win > 0)
            {
                const double t_wait = my_second();
                post_window(0, win_reqs[0], win_peers[0]);
                mpi_wait_s += timediff(t_wait, my_second());
            }
            for(int w = 0; w < n_win; w++)
            {
                const int cur = w & 1;
                const int nxt = (w + 1) & 1;
                const double t_wait = my_second();
                if(w + 1 < n_win)
                {
                    post_window(w + 1, win_reqs[nxt], win_peers[nxt]);
                }
                if(!win_reqs[cur].empty())
                {
                    const int rc = MPI_Waitall((int) win_reqs[cur].size(), win_reqs[cur].data(), MPI_STATUSES_IGNORE);
                    if(rc != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, "let_exchange_nodes: MPI_Waitall failed");
                    win_reqs[cur].clear();
                }
                mpi_wait_s += timediff(t_wait, my_second());
                force_exchange_pseudodata_progress();
                if(unpack_status == LET_OK && !win_peers[cur].empty())
                {
                    const double t_install = my_second();
                    g_let_recv_buf_is_pinned = (flat_recv_persistent == 2);
                    let_exchange_status_t st = let_unpack_and_install_peers(
                        flat_recv, round_recv_records, round_recv_units, recv_offsets,
                        flat_hdr_recv, round_recv_hdr_counts, recv_hdr_offsets, hr_off,
                        slot_prefix, win_peers[cur].data(), (int) win_peers[cur].size(), all_soa_gpu_out);
                    install_s += timediff(t_install, my_second());
                    if(st != LET_OK) {unpack_status = st;}
                    else if(*all_soa_gpu_out) {async_step_end = IMIN(round_s1, round_s0 + (w + 1) * win_step);}
                    g_let_recv_buf_is_pinned = 0;
                }
                force_exchange_pseudodata_progress();
            }

            const double t_drain = my_second();
            const long long bad_gpu = gpu_let_install_soa_async_drain_all();
            async_exchange.end();
            drain_s += timediff(t_drain, my_second());
            if(bad_gpu == -3 || (bad_gpu >= 0 && unpack_status == LET_OK)) {unpack_status = LET_UNPACK_INTERNAL;}

            if(!flat_hdr_recv_persistent) {myfree(flat_hdr_recv);}
            if(!flat_recv_persistent) {myfree(flat_recv);}
        }
        else
        {
            unsigned char *flat_send = (unsigned char *) mymalloc("LET_flat_send", (size_t) s_off * unit_sz + 1);
            unsigned char *flat_recv = NULL;
            int flat_recv_persistent = 0;
            try
            {
                const size_t need = (size_t) r_off * unit_sz + 1;
                if(let_foreign_device_resident_runtime()) {
                    flat_recv = let_flat_recv_get_pinned(need);
                    if(flat_recv) {flat_recv_persistent = 2;}
                }
                if(!flat_recv) {s_flat_recv.resize(need); flat_recv = s_flat_recv.data(); flat_recv_persistent = 1;}
            }
            catch(const std::bad_alloc &)
            {
                flat_recv = (unsigned char *) mymalloc("LET_flat_recv", (size_t) r_off * unit_sz + 1);
            }
            struct LETSubtreeHeader *flat_hdr_send = (struct LETSubtreeHeader *) mymalloc("LET_flat_hdr_send",
                (size_t) hs_off * hdr_sz + 1);
            struct LETSubtreeHeader *flat_hdr_recv = NULL;
            int flat_hdr_recv_persistent = 0;
            try
            {
                s_flat_hdr_recv.resize((size_t) hr_off);
                flat_hdr_recv = s_flat_hdr_recv.data();
                flat_hdr_recv_persistent = 1;
            }
            catch(const std::bad_alloc &)
            {
                flat_hdr_recv = (struct LETSubtreeHeader *) mymalloc("LET_flat_hdr_recv",
                    (size_t) hr_off * hdr_sz + 1);
            }

            /* Concatenate this window's per-rank send buffers */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(s_off > 65536)
#endif
            for(int r = 0; r < NTask; r++)
            {
                if(round_send_units[r] > 0 && send_buf_per_rank[r])
                {
                    unsigned char *dst = flat_send + (size_t) send_offsets[r] * unit_sz;
                    const size_t stream_bytes = (size_t) round_send_units[r] * unit_sz;
                    if(send_kinds_per_rank && send_kinds_per_rank[r])
                    {
                        const size_t nk = (size_t) send_count_per_rank[r];
                        const size_t np = send_payload_bytes_per_rank[r];
                        if(nk > 0) {memcpy(dst, send_kinds_per_rank[r], nk);}
                        if(np > 0) {memcpy(dst + nk, send_buf_per_rank[r], np);}
                        if(nk + np < stream_bytes) {memset(dst + nk + np, 0, stream_bytes - (nk + np));}
                    }
                    else
                    {
                        memcpy(dst, send_buf_per_rank[r], stream_bytes);
                    }
                }
                if(round_send_hdr_counts[r] > 0 && send_hdr_per_rank[r])
                {
                    memcpy(flat_hdr_send + send_hdr_offsets[r], send_hdr_per_rank[r],
                           (size_t) round_send_hdr_counts[r] * hdr_sz);
                }
            }

            LetAsyncExchangeGuard async_exchange;
            if(*all_soa_gpu_out && unpack_status == LET_OK && r_off > 0)
            {
                size_t blocks = 0;
                for(int r = 0; r < NTask; r++) {
                    blocks += let_decode_block_bound(round_recv_records[r], round_recv_hdr_counts[r]);
                }
                async_exchange.prepare((size_t) r_off * unit_sz, blocks, flat_recv_persistent == 2);
            }

            /* MPI exchanges (parallel for nodes + headers). Counts and displacements
             * are in element units, not bytes -- see system/mpi_alltoallv_typed.h. */
            const double t_wait = my_second();
            gizmo_mpi_alltoallv_typed(flat_send,     round_send_units,     send_offsets,
                                      flat_recv,     round_recv_units,     recv_offsets,
                                      unit_sz, MPI_COMM_WORLD);
            gizmo_mpi_alltoallv_typed(flat_hdr_send, round_send_hdr_counts, send_hdr_offsets,
                                      flat_hdr_recv, round_recv_hdr_counts, recv_hdr_offsets,
                                      hdr_sz, MPI_COMM_WORLD);
            mpi_wait_s += timediff(t_wait, my_second());

            /* Install this window's senders while their buffers are still alive on the mymalloc stack.
             * Each lands at its prefix slot, so the result does not depend on which window carried it.
             * Retain the first unpack failure while still finishing the remaining collective exchanges. */
            if(unpack_status == LET_OK)
            {
                const double t_install = my_second();
                g_let_recv_buf_is_pinned = (flat_recv_persistent == 2);
                let_exchange_status_t st = let_unpack_and_install_peers(
                    flat_recv, round_recv_records, round_recv_units, NULL,
                    flat_hdr_recv, round_recv_hdr_counts, NULL, hr_off,
                    slot_prefix, NULL, 0, all_soa_gpu_out);
                install_s += timediff(t_install, my_second());
                if(st != LET_OK) {unpack_status = st;}
                else if(*all_soa_gpu_out) {async_step_end = round_s1;}
                g_let_recv_buf_is_pinned = 0;
            }

            const double t_drain = my_second();
            const long long bad_gpu = gpu_let_install_soa_async_drain_all();
            async_exchange.end();
            drain_s += timediff(t_drain, my_second());
            if(bad_gpu == -3 || (bad_gpu >= 0 && unpack_status == LET_OK)) {unpack_status = LET_UNPACK_INTERNAL;}

            if(!flat_hdr_recv_persistent) {myfree(flat_hdr_recv);}
            myfree(flat_hdr_send);
            if(!flat_recv_persistent) {myfree(flat_recv);}
            myfree(flat_send);
        }
    }

    if(unpack_status == LET_OK && g_foreign_aos_lazy && !*all_soa_gpu_out)
    {
        // All GPU events have drained. Materialize only the slots that were installed
        // on the GPU before fallback, preserving host-decoded records and remote IDs.
        const double t_materialize = my_second();
        int first = -1, count = 0;
        for(int r = 0; r <= NTask; r++)
        {
            const int records = (r < NTask) ? recv_counts_int[r] : 0;
            if(r < NTask && (ThisTask ^ r) < async_step_end)
            {
                if(records > 0 && first < 0) {first = slot_prefix[r];}
                count += records;
            }
            else if((records > 0 || r == NTask) && count > 0)
            {
                if(gpu_let_materialize_foreign_aos_range_from_soa(first, count,
                       g_foreign_remote_id.empty() ? NULL : g_foreign_remote_id.data(),
                       (int) g_foreign_remote_id.size()) != 0)
                {
                    unpack_status = LET_UNPACK_INTERNAL;
                    break;
                }
                first = -1;
                count = 0;
            }
        }
        g_foreign_aos_lazy = 0;
        g_foreign_aos_mat_count++;
        const double elapsed = timediff(t_materialize, my_second());
        install_s += elapsed;
        g_let_inst_split[3] += elapsed;
        g_let_inst_build[3] += elapsed;
    }

    /* Do not let a one-off large exchange permanently retain more than the bounded arenas. */
    if(s_flat_recv.capacity() > 256ULL * 1024 * 1024)
        std::vector<unsigned char>().swap(s_flat_recv);
    if(s_flat_hdr_recv.capacity() * sizeof(struct LETSubtreeHeader) > 64ULL * 1024 * 1024)
        std::vector<struct LETSubtreeHeader>().swap(s_flat_hdr_recv);

    /* Report how the exchange was split, once per distinct round count. Gate the diagnostic
     * reductions on PRINT_STATUS_THIS_STEP (or multi-round pressure, which is rank-uniform) so
     * single-round non-full steps do not pay three extra MPI_Reduce collectives just for logging. */
    if(PRINT_STATUS_THIS_STEP || rounds_done > 1)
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
    g_let_phase_t[3] = mpi_wait_s;
    g_let_phase_t[4] = install_s;
    g_let_phase_t[5] = drain_s;
    return unpack_status;
}

extern "C" let_exchange_status_t let_exchange_nodes(unsigned char **send_buf_per_rank,
                                   const int *send_count_per_rank,
                                   const int *send_units_per_rank,
                                   struct LETSubtreeHeader **send_hdr_per_rank,
                                   const int *send_hdr_count_per_rank,
                                   long long *foreign_needed_out)
{
    return let_exchange_nodes_impl(send_buf_per_rank, NULL, NULL,
                                   send_count_per_rank, send_units_per_rank,
                                   send_hdr_per_rank, send_hdr_count_per_rank,
                                   foreign_needed_out);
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
/* LET_DECODE_BLOCK_RECORDS is defined above let_exchange_nodes_impl(). */

/* A run of one sender's records and where its payload starts, so that decoding it needs nothing from any
 * other block. */
struct let_decode_block {
    const unsigned char *kinds;     /* the sender's kind bytes, indexed by record */
    const unsigned char *payload;   /* this block's first record */
    const unsigned char *end;       /* exclusive end of this block's payload (set by let_wire_plan_stream) */
    int sender, rcount, j0, j1, slot_base;   /* rcount: the sender's record count */
    /* The subtree this block's records belong to: their links must stay in wire records [lo, hi), and an exit link
     * becomes exit_to, the subtree's local topleaf continuation.  A block no usable header covers has lo = 0,
     * hi = rcount and exit_to = LET_WIRE_EXIT: its exits are left as they arrive. */
    int lo, hi, exit_to;
};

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
                                const struct LETSubtreeHeader *hdrs, int hcount, std::vector<struct let_decode_block> &blocks,
                                int allow_omp = 0)
{
    const size_t span = (size_t) runits * LET_WIRE_UNIT_BYTES;
    if(rcount <= 0 || runits < 0 || (size_t) rcount > span) {return 0;}
    const struct let_wire_kind_sizes ks = let_wire_build_kind_sizes();
    /* First cut the header intervals into block descriptors (no per-record byte scan yet). */
    const size_t base_idx = blocks.size();
    auto fail_plan = [&]() -> int { blocks.resize(base_idx); return 0; };
    int pos = 0;
    auto push_cuts = [&](int end, int lo, int hi, int exit_to) {
        for(int j0 = pos; j0 < end; j0 += LET_DECODE_BLOCK_RECORDS)
        {
            const int j1 = (end - j0 > LET_DECODE_BLOCK_RECORDS) ? j0 + LET_DECODE_BLOCK_RECORDS : end;
            blocks.push_back({stream, NULL, NULL, sender, rcount, j0, j1, slot_base, lo, hi, exit_to});
        }
        pos = end;
    };
    for(int hh = 0; hh < hcount; hh++)
    {
        int topleaf_no, exit_to;
        if(!let_header_target(&hdrs[hh], rcount, &topleaf_no, &exit_to)) {continue;}
        if(hdrs[hh].wire_offset < pos) {return fail_plan();}
        push_cuts(hdrs[hh].wire_offset, 0, rcount, LET_WIRE_EXIT);
        push_cuts(hdrs[hh].wire_offset + hdrs[hh].count, hdrs[hh].wire_offset, hdrs[hh].wire_offset + hdrs[hh].count, exit_to);
    }
    push_cuts(rcount, 0, rcount, LET_WIRE_EXIT);
    const size_t n_new = blocks.size() - base_idx;
    if(allow_omp && rcount >= 16384 && n_new >= 32)
    {
        std::vector<size_t> blk_len(n_new, 0);
        int any_bad = 0;
        const long long n_new_ll = (long long) n_new;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_bad)
#endif
        for(long long bi = 0; bi < n_new_ll; bi++)
        {
            const struct let_decode_block &b = blocks[base_idx + (size_t) bi];
            size_t len = 0;
            int local_bad = 0;
            for(int j = b.j0; j < b.j1; j++)
            {
                const int k = (int) stream[j];
                const size_t sz = (k >= LET_WIRE_KIND_FULL && k < LET_WIRE_KIND_COUNT) ? (size_t) ks.bytes[k] : 0;
                if(sz == 0) {local_bad = 1; break;}
                len += sz;
            }
            if(local_bad) {any_bad = 1;}
            else {blk_len[(size_t) bi] = len;}
        }
        if(any_bad) {return fail_plan();}
        size_t off = (size_t) rcount;
        for(size_t bi = 0; bi < n_new; bi++)
        {
            const size_t len = blk_len[bi];
            if(len > span - off) {return fail_plan();}
            blocks[base_idx + bi].payload = stream + off;
            off += len;
            blocks[base_idx + bi].end = stream + off;
        }
        if(span - off >= LET_WIRE_UNIT_BYTES) {return fail_plan();}
        for(size_t q = off; q < span; q++) {if(stream[q]) {return fail_plan();}}
        return 1;
    }
    size_t off = (size_t) rcount;
    for(size_t bi = 0; bi < n_new; bi++)
    {
        struct let_decode_block &b = blocks[base_idx + bi];
        const size_t blk_start = off;
        for(int j = b.j0; j < b.j1; j++)
        {
            const int k = (int) stream[j];
            const size_t sz = (k >= LET_WIRE_KIND_FULL && k < LET_WIRE_KIND_COUNT) ? (size_t) ks.bytes[k] : 0;
            if(sz == 0 || sz > span - off) {return fail_plan();}
            off += sz;
        }
        b.payload = stream + blk_start;
        b.end = stream + off;
    }
    if(span - off >= LET_WIRE_UNIT_BYTES) {return fail_plan();}
    for(size_t q = off; q < span; q++) {if(stream[q]) {return fail_plan();}}
    return 1;
}

/* Decode one block, turn each record's wire links into node slots, and hand the record to the destination with
 * its slot.  A link inside the block's subtree becomes that record's slot, and LET_WIRE_EXIT becomes the subtree's
 * local topleaf continuation (left as it is in a block no header covers).  Returns 0 on a record that cannot be
 * decoded or holds a link that is neither; the failing record and its raw links go to *bad_j, *bad_sib, *bad_next
 * when asked for (the caller's report, after the parallel pass). */
enum { LET_DECODE_SOA_BATCH = 64 };

template <class Sink>
static int let_wire_decode_block(const struct let_decode_block &b, Sink &sink,
                                 int *bad_j = NULL, int *bad_sib = NULL, int *bad_next = NULL)
{
    const integertime ti_build = (integertime) All.Ti_Current;   /* an imported leaf's build time: now */
    let_wire_reader rd = {b.payload, b.end, 0};
    struct LETNodeWire batch[LET_DECODE_SOA_BATCH];
    for(int j0 = b.j0; j0 < b.j1; j0 += LET_DECODE_SOA_BATCH)
    {
        const int bn = ((b.j1 - j0) < LET_DECODE_SOA_BATCH) ? (b.j1 - j0) : LET_DECODE_SOA_BATCH;
        for(int q = 0; q < bn; q++)
        {
            const int j = j0 + q;
            struct LETNodeWire &rec = batch[q];
            if(bad_j) {*bad_j = j;}
            if(!let_wire_decode(b.kinds[j], rd, &rec, ti_build)) {return 0;}
            if(!let_wire_link_record(rec, b.lo, b.hi, b.exit_to, b.slot_base))
            {
                if(bad_sib) {*bad_sib = rec.node.u.d.sibling;}
                if(bad_next) {*bad_next = rec.node.u.d.nextnode;}
                return 0;
            }
        }
        sink.put_batch(b.slot_base + j0, batch, bn);
    }
    return 1;
}

/* A destination that keeps nothing: re-decoding the failed block through it names the failing record. */
struct let_discard_sink {
    void put_batch(int, const struct LETNodeWire *, int) const {}
};

/* Decode every per-sender block vector directly in parallel without flattening into a duplicate array.
 * Returns the lowest failing global block index (in ascending sender order), or -1. */
template <class Sink>
static long long let_wire_decode_blocks_sharded(const std::vector<std::vector<struct let_decode_block>> &sender_blocks,
                                                const std::vector<long long> &sender_block_off,
                                                long long total_blocks, Sink &sink)
{
    long long first_bad = LLONG_MAX;
    const int n_senders = (int) sender_blocks.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for(long long k = 0; k < total_blocks; k++)
    {
        auto it = std::upper_bound(sender_block_off.begin(), sender_block_off.begin() + n_senders + 1, k);
        const int r = (int)(it - sender_block_off.begin()) - 1;
        const size_t loc = (size_t)(k - sender_block_off[(size_t) r]);
        if(!let_wire_decode_block(sender_blocks[(size_t) r][loc], sink))
        {
#ifdef _OPENMP
#pragma omp critical(let_wire_decode_fail)
#endif
            {if(k < first_bad) {first_bad = k;}}
        }
    }
    return (first_bad == LLONG_MAX) ? -1 : first_bad;
}

/* The install destination: a decoded batch into AoS node slots, the foreign-leaf identity sidecar,
 * and field-by-field SoA mirror publication so host->HBM writes coalesce into cache-line bursts. */
struct let_install_sink {
    struct gpu_gravity_tree_soa_t *mirror;
    void put(int abs_idx, const struct LETNodeWire &rec) const {put_batch(abs_idx, &rec, 1);}
    void put_batch(int abs_first, const struct LETNodeWire *recs, int n) const
    {
        const int foreign_base = All.TreeNodeIndexBase + MaxNodes;
        const int g_rid_n = (int) g_foreign_remote_id.size();
        for(int q = 0; q < n; q++)
        {
            const int abs_idx = abs_first + q;
            const struct LETNodeWire &rec = recs[q];
            Nodes[abs_idx]    = rec.node;
            Extnodes[abs_idx] = rec.extnode;
            const int foreign_slot = abs_idx - foreign_base;
            if(ForeignLeafTag && foreign_slot >= 0 && foreign_slot < AllocatedForeignNodes)
            {
                ForeignLeafTag[foreign_slot]  = rec.leaf_tag;
                ForeignLeafType[foreign_slot] = rec.leaf_type;
                ForeignLeafZeta[foreign_slot] = rec.leaf_ags_zeta;
                ForeignLeafSoft[foreign_slot] = rec.leaf_force_softening;
                if(foreign_slot < g_rid_n) {g_foreign_remote_id[(size_t) foreign_slot] = rec.remote_id;}
#ifdef LET_FOREIGN_LEAF_IDS
                if(ForeignLeafID && foreign_slot < ForeignLeafIDCap) {ForeignLeafID[foreign_slot] = rec.leaf_id;}
#endif
            }
        }
        if(mirror) {gpu_mirror_publish_imported_batch(mirror, abs_first, recs, n);}
    }
};


static let_exchange_status_t let_unpack_and_install_peers(
    const unsigned char *recv_buf,
    const int *recv_count_per_rank,
    const int *recv_units_per_rank,
    const int *recv_offsets_per_rank,
    const struct LETSubtreeHeader *recv_hdr_buf,
    const int *recv_hdr_count_per_rank,
    const int *recv_hdr_offsets_per_rank,
    int recv_hdr_count_total,
    const int *foreign_slot_prefix,
    const int *peers,
    int n_peers,
    int *all_soa_gpu_out)
{
    const double install_begin = my_second();
    double install_plan_s = 0.0, install_gpu_begin_s = 0.0, install_host_decode_s = 0.0;
    double install_header_redirect_s = 0.0;
    struct let_active_sender {
        int r, rcount, runits, hcount, slot_base, bad;
        const unsigned char *stream;
        const struct LETSubtreeHeader *hdrs;
    };
    static std::vector<struct let_active_sender> active_senders;
    static std::vector<std::vector<struct let_decode_block>> sender_blocks;
    static std::vector<long long> sender_block_off;
    static std::vector<struct let_install_block> device_blocks;

    /* Pass 1: validate sender metadata for this peer subset (or all ranks when peers==NULL),
     * plan each nonempty sender's stream into blocks in parallel, and install into disjoint
     * foreign slots (AoS + SoA mirror). */
    size_t recv_units_min = SIZE_MAX, recv_units_max = 0;
    const int count_iter = peers ? n_peers : NTask;
    {
        active_senders.clear();
        size_t unit_off = 0;  /* running offset when recv_offsets_per_rank == NULL */
        int hdr_scan = 0;     /* running offset when recv_hdr_offsets_per_rank == NULL */
        try
        {
            for(int idx = 0; idx < count_iter; idx++)
            {
                const int r = peers ? peers[idx] : idx;
                const int rcount = recv_count_per_rank[r], runits = recv_units_per_rank[r], hcount = recv_hdr_count_per_rank[r];
                const size_t my_uoff = recv_offsets_per_rank ? (size_t) recv_offsets_per_rank[r] : unit_off;
                const int my_hoff = recv_hdr_offsets_per_rank ? recv_hdr_offsets_per_rank[r] : hdr_scan;
                if(hcount < 0 || my_hoff < 0 || hcount > recv_hdr_count_total - my_hoff)
                {
                    printf("LET install: rank %d sent %d subtree headers at offset %d exceeding %d received, on rank %d; stopping.\n",
                           r, hcount, my_hoff, recv_hdr_count_total, ThisTask);
                    fflush(stdout);
                    return LET_UNPACK_INTERNAL;
                }
                const unsigned char *stream = recv_buf + my_uoff * LET_WIRE_UNIT_BYTES;
                const struct LETSubtreeHeader *hdrs = recv_hdr_buf + my_hoff;
                unit_off += (size_t) runits;
                hdr_scan += hcount;
                if(runits > 0) {
                    if(my_uoff < recv_units_min) {recv_units_min = my_uoff;}
                    if(my_uoff + (size_t) runits > recv_units_max) {recv_units_max = my_uoff + (size_t) runits;}
                }
                if(rcount == 0)
                {
                    if(runits != 0 || hcount != 0)
                    {
                        printf("LET install: rank %d sent no records but %d units and %d headers to rank %d; stopping.\n",
                               r, runits, hcount, ThisTask);
                        fflush(stdout);
                        return LET_UNPACK_INTERNAL;
                    }
                    continue;
                }
                if((long long) foreign_slot_prefix[r] + (long long) rcount > (long long) AllocatedForeignNodes)
                {
                    printf("LET install FATAL: sender %d needs foreign slots up to %lld but only %d are allocated (rank %d).\n",
                           r, (long long) foreign_slot_prefix[r] + (long long) rcount, AllocatedForeignNodes, ThisTask);
                    fflush(stdout);
                    return LET_UNPACK_INTERNAL;
                }
                active_senders.push_back({r, rcount, runits, hcount,
                                          All.TreeNodeIndexBase + MaxNodes + foreign_slot_prefix[r],
                                          0, stream, hdrs});
            }
        }
        catch(const std::bad_alloc &)
        {
            printf("LET install: rank %d out of host memory listing nonempty senders; stopping.\n", ThisTask);
            fflush(stdout);
            return LET_UNPACK_INTERNAL;
        }
        if(!peers && hdr_scan != recv_hdr_count_total)
        {
            printf("LET install: %d subtree headers received but the senders' counts add to %d, on rank %d; stopping.\n",
                   recv_hdr_count_total, hdr_scan, ThisTask);
            fflush(stdout);
            return LET_UNPACK_INTERNAL;
        }

        const int n_active = (int) active_senders.size();
        if(n_active > 0)
        {
            try
            {
                sender_blocks.resize((size_t) n_active);
                for(auto &blocks : sender_blocks) {blocks.clear();}
                sender_block_off.resize((size_t) n_active + 1);
                std::fill(sender_block_off.begin(), sender_block_off.end(), 0);
            }
            catch(const std::bad_alloc &)
            {
                printf("LET install: rank %d out of host memory planning decode blocks (%d active senders); stopping.\n",
                       ThisTask, n_active);
                fflush(stdout);
                return LET_UNPACK_INTERNAL;
            }

            const int plan_inner_omp = (n_active * 2 < let_pack_workers()) ? 1 : 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(n_active > 1 && !plan_inner_omp)
#endif
            for(int a = 0; a < n_active; a++)
            {
                struct let_active_sender &s = active_senders[(size_t) a];
                try
                {
                    if(!let_wire_plan_stream(s.stream, s.rcount, s.runits, s.slot_base, s.r,
                                             s.hdrs, s.hcount, sender_blocks[(size_t) a], plan_inner_omp))
                    {
                        s.bad = 1;
                    }
                }
                catch(const std::bad_alloc &)
                {
                    s.bad = 2;
                }
            }
            for(int a = 0; a < n_active; a++)
            {
                const struct let_active_sender &s = active_senders[(size_t) a];
                if(s.bad == 1)
                {
                    printf("LET install: the stream from rank %d (%d records in %d units, %d subtree headers) is malformed or "
                           "its headers overlap, on rank %d; stopping.\n", s.r, s.rcount,
                           s.runits, s.hcount, ThisTask);
                    fflush(stdout);
                    return LET_UNPACK_INTERNAL;
                }
                if(s.bad == 2)
                {
                    printf("LET install: rank %d out of host memory planning decode blocks from sender %d; stopping.\n",
                           ThisTask, s.r);
                    fflush(stdout);
                    return LET_UNPACK_INTERNAL;
                }
            }

            long long total_blocks = 0;
            for(int a = 0; a < n_active; a++)
            {
                sender_block_off[(size_t) a] = total_blocks;
                total_blocks += (long long) sender_blocks[(size_t) a].size();
            }
            sender_block_off[(size_t) n_active] = total_blocks;
            install_plan_s += timediff(install_begin, my_second());

            if(total_blocks > 0)
            {
                /* Every record is mirrored as it is decoded, so the mirror must hold every slot of the import: the build
                 * acquired it and the exchange grew it to the foreign storage, so a shortfall here is internal. */
                struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
                if(!mirror || !mirror->center || !mirror->foreign_leaf_tag
                   || (long long) gpu_gravity_tree_capacity() < (long long) MaxNodes + AllocatedForeignNodes
                   || mirror->foreign_leaf_cap < AllocatedForeignNodes)
                {
                    printf("LET install: rank %d has no device mirror for its %d foreign slots (mirror %s, %d slots for %d local + foreign, "
                           "identity mirror %d); stopping.\n", ThisTask, AllocatedForeignNodes, (mirror && mirror->center) ? "present" : "absent",
                           gpu_gravity_tree_capacity(), MaxNodes + AllocatedForeignNodes, (mirror && mirror->foreign_leaf_tag) ? mirror->foreign_leaf_cap : 0);
                    fflush(stdout);
                    return LET_UNPACK_INTERNAL;
                }
                long long bad = -2;
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
                /* On the device where the tree passes run there: flatten planned blocks as offsets into the
                 * receive buffer, which the device copies once for the pass and frees after it. */
                if(total_blocks <= (long long) INT_MAX && recv_units_min < recv_units_max)
                {
                    try
                    {
                        /* On the windowed P2P path, recv_offsets is laid out in XOR step order so
                         * [recv_units_min, recv_units_max) is the exact contiguous slice owned by
                         * this completed window — never touching any in-flight next-window MPI_Irecv
                         * region and uploading each received byte exactly once. */
                        const unsigned char *win_buf = recv_buf + recv_units_min * LET_WIRE_UNIT_BYTES;
                        const size_t win_bytes = (recv_units_max - recv_units_min) * LET_WIRE_UNIT_BYTES;
                        device_blocks.clear();
                        device_blocks.reserve((size_t) total_blocks);
                        for(int a = 0; a < n_active; a++)
                        {
                            for(const struct let_decode_block &b : sender_blocks[(size_t) a])
                            {
                                device_blocks.push_back({(long long)(b.kinds - win_buf), (long long)(b.payload - win_buf), (long long)(b.end - win_buf),
                                                      b.sender, b.rcount, b.j0, b.j1, b.slot_base, b.lo, b.hi, b.exit_to});
                            }
                        }
                        const struct let_wire_kind_sizes kind_sizes = let_wire_build_kind_sizes();
                        const double gpu_begin = my_second();
                        bad = gpu_let_install_blocks(win_buf, win_bytes, device_blocks.data(), (int) device_blocks.size(),
                                                     (integertime) All.Ti_Current, kind_sizes,
#ifdef LET_FOREIGN_LEAF_IDS
                                                     ForeignLeafIDCap,
#else
                                                     0,
#endif
                                                     g_foreign_remote_id.empty() ? NULL : g_foreign_remote_id.data(),
                                                     (int) g_foreign_remote_id.size());
                        install_gpu_begin_s += timediff(gpu_begin, my_second());
                        if(bad != -2) {g_let_inst_gpu_ok++;}
                    }
                    catch(const std::bad_alloc &)
                    {
                        bad = -2;   /* fall back to host install */
                    }
                    catch(...)
                    {
                        return LET_UNPACK_INTERNAL;
                    }
                }
                if(bad == -3) {return LET_UNPACK_INTERNAL;}
#else
                /* Discrete non-coherent GPUs (!GPU_TREE_PASSES_ON_DEVICE): launch GPU decode
                 * directly into HBM tree SoA asynchronously while host OpenMP concurrently
                 * decodes host-resident AoS + ForeignLeaf* + g_foreign_remote_id (zero CPU
                 * XNACK writes to HBM SoA and zero GPU writes to host AoS). */
                if(all_soa_gpu_out && *all_soa_gpu_out
                   && total_blocks <= (long long) INT_MAX && recv_units_min < recv_units_max)
                {
                    int async_launched = 0;
                    try
                    {
                        const unsigned char *win_buf = recv_buf + recv_units_min * LET_WIRE_UNIT_BYTES;
                        const size_t win_bytes = (recv_units_max - recv_units_min) * LET_WIRE_UNIT_BYTES;
                        device_blocks.clear();
                        device_blocks.reserve((size_t) total_blocks);
                        for(int a = 0; a < n_active; a++)
                        {
                            for(const struct let_decode_block &b : sender_blocks[(size_t) a])
                            {
                                device_blocks.push_back({(long long)(b.kinds - win_buf), (long long)(b.payload - win_buf), (long long)(b.end - win_buf),
                                                      b.sender, b.rcount, b.j0, b.j1, b.slot_base, b.lo, b.hi, b.exit_to});
                            }
                        }
                        const struct let_wire_kind_sizes kind_sizes = let_wire_build_kind_sizes();
                        const double gpu_begin = my_second();
                        const int rc_async = gpu_let_install_soa_async_begin(
                            win_buf, win_bytes, device_blocks.data(), (int) device_blocks.size(),
                            (integertime) All.Ti_Current, kind_sizes, g_let_recv_buf_is_pinned);
                        install_gpu_begin_s += timediff(gpu_begin, my_second());
                        if(rc_async == -3)
                        {
                            (void) gpu_let_install_soa_async_drain_all();
                            return LET_UNPACK_INTERNAL;
                        }
                        async_launched = (rc_async == 1) ? 1 : 0;
                    }
                    catch(const std::bad_alloc &)
                    {
                        async_launched = 0;
                    }
                    catch(...)
                    {
                        (void) gpu_let_install_soa_async_drain_all();
                        return LET_UNPACK_INTERNAL;
                    }
                    if(async_launched)
                    {
                        g_let_inst_gpu_ok++;
                        if(gpu_let_foreign_device_resident_supported())
                        {
                            /* Device-resident foreign nodes have no host AoS image yet.
                             * The device decoder is the sole install; its drain reports
                             * malformed records through the existing collective status. */
                            bad = -1;
                            g_foreign_remote_ids_on_host = false;
                            g_foreign_aos_lazy = 1;
                            g_foreign_aos_lazy_nodes = (const void *)Nodes_base;
                            const struct gpu_gravity_tree_soa_t *lazy_m = gpu_gravity_tree_soa();
                            g_foreign_aos_lazy_mirror = lazy_m ? (const void *)lazy_m->center : NULL;
                            /* force_treebuild publishes the new tree generation immediately
                             * after this exchange; bind the token to that generation. */
                            g_foreign_aos_lazy_generation = force_treebuild_generation() + 1;
                        }
                        else
                        {
                            if(!gizmo_gpu_is_host_backend()) {++g_let_host_fallbacks;}
                            let_install_sink host_only_sink = {NULL};
                            const long long bad_cpu = let_wire_decode_blocks_sharded(
                                sender_blocks, sender_block_off, total_blocks, host_only_sink);
                            if(bad_cpu >= 0 && gpu_let_install_soa_async_drain_all() == -3)
                                {return LET_UNPACK_INTERNAL;}
                            bad = bad_cpu;
                        }
                    }
                    else
                    {
                        *all_soa_gpu_out = 0;
                    }
                }
                else if(all_soa_gpu_out)
                {
                    *all_soa_gpu_out = 0;
                }
#endif
                if(bad == -2)   /* the host install: no device pass asked for, or none could be had */
                {
                    g_let_inst_host_fb++;
                    if(!gizmo_gpu_is_host_backend()) {++g_let_host_fallbacks;}
                    const double host_decode_begin = my_second();
                    if(g_foreign_aos_lazy)
                    {
                        const long long prior_bad = gpu_let_install_soa_async_drain_all();
                        if(prior_bad == -3 || prior_bad >= 0) {return LET_UNPACK_INTERNAL;}
                    }
                    let_install_sink sink = {mirror};
                    bad = let_wire_decode_blocks_sharded(sender_blocks, sender_block_off, total_blocks, sink);
                    install_host_decode_s += timediff(host_decode_begin, my_second());
                }
                if(bad >= 0)
                {
                    auto it = std::upper_bound(sender_block_off.begin(), sender_block_off.end(), bad);
                    const int bad_a = (int)(it - sender_block_off.begin()) - 1;
                    const size_t bad_loc = (size_t)(bad - sender_block_off[(size_t) bad_a]);
                    const struct let_decode_block &b = sender_blocks[(size_t) bad_a][bad_loc];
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
            }
        }
    }

    /* Pass 2, sender by sender, now that every record is in, linked and mirrored: point each subtree's local
     * topleaf at the subtree's root (AoS + SoA). Precompute per-sender header offsets and parallelize over
     * total headers when large (distinct local topleaves per header -> race-free). */
    const double header_redirect_begin = my_second();
    std::vector<int> hdr_off_per_idx;
    int hdr_off = 0;
    try {
        hdr_off_per_idx.assign((size_t) count_iter, 0);
        for(int idx = 0; idx < count_iter; idx++) {
            const int r = peers ? peers[idx] : idx;
            const int my_hoff = recv_hdr_offsets_per_rank ? recv_hdr_offsets_per_rank[r] : hdr_off;
            hdr_off_per_idx[(size_t) idx] = my_hoff;
            if(recv_count_per_rank[r] == 0) {continue;}
            Numforeignnodes += recv_count_per_rank[r];
            if((long long) Numforeignnodes > Numforeignnodes_highwater) {Numforeignnodes_highwater = Numforeignnodes;}
            hdr_off += recv_hdr_count_per_rank[r];
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(hdr_off >= 2048 && count_iter > 1)
#endif
        for(int idx = 0; idx < count_iter; idx++) {
            const int r = peers ? peers[idx] : idx;
            const int rcount = recv_count_per_rank[r];
            const int hcount = recv_hdr_count_per_rank[r];
            if(rcount == 0 || hcount == 0) {continue;}
            const int slot_base = All.TreeNodeIndexBase + MaxNodes + foreign_slot_prefix[r];
            const int base_h = hdr_off_per_idx[(size_t) idx];
            for(int hh = 0; hh < hcount; hh++) {
                const struct LETSubtreeHeader *h = &recv_hdr_buf[base_h + hh];
                int local_topleaf_no, exit_to;
                if(!let_header_target(h, rcount, &local_topleaf_no, &exit_to)) {continue;}
                Nodes[local_topleaf_no].u.d.nextnode = slot_base + h->wire_offset;
                gpu_set_soa_nextnode(local_topleaf_no, slot_base + h->wire_offset);
            }
        }
    } catch(const std::bad_alloc &) {
        hdr_off = 0;
        for(int idx = 0; idx < count_iter; idx++) {
            const int r = peers ? peers[idx] : idx;
            const int rcount = recv_count_per_rank[r];
            const int hcount = recv_hdr_count_per_rank[r];
            const int base_h = recv_hdr_offsets_per_rank ? recv_hdr_offsets_per_rank[r] : hdr_off;
            if(rcount == 0) {continue;}
            const int slot_base = All.TreeNodeIndexBase + MaxNodes + foreign_slot_prefix[r];
            for(int hh = 0; hh < hcount; hh++) {
                const struct LETSubtreeHeader *h = &recv_hdr_buf[base_h + hh];
                int local_topleaf_no, exit_to;
                if(!let_header_target(h, rcount, &local_topleaf_no, &exit_to)) {continue;}
                Nodes[local_topleaf_no].u.d.nextnode = slot_base + h->wire_offset;
                gpu_set_soa_nextnode(local_topleaf_no, slot_base + h->wire_offset);
            }
            Numforeignnodes += rcount;
            if((long long) Numforeignnodes > Numforeignnodes_highwater) {Numforeignnodes_highwater = Numforeignnodes;}
            hdr_off += hcount;
        }
    }

    install_header_redirect_s += timediff(header_redirect_begin, my_second());
    /* Keep ordinary builds allocation-free while preventing one exceptional import from
     * pinning an unbounded decode-plan capacity for the rest of the run. */
    size_t retained_block_capacity = 0;
    for(const auto &blocks : sender_blocks) {retained_block_capacity += blocks.capacity();}
    if(active_senders.capacity() > (size_t) NTask)
        std::vector<struct let_active_sender>().swap(active_senders);
    if(sender_blocks.capacity() > (size_t) NTask || retained_block_capacity > 1048576ULL)
        std::vector<std::vector<struct let_decode_block>>().swap(sender_blocks);
    if(device_blocks.capacity() > 1048576ULL)
        std::vector<struct let_install_block>().swap(device_blocks);
    g_let_inst_split[0] += install_plan_s;
    g_let_inst_split[1] += install_gpu_begin_s;
    g_let_inst_split[2] += install_host_decode_s;
    g_let_inst_split[3] += 0.0;
    g_let_inst_split[4] += install_header_redirect_s;
    g_let_inst_build[0] += install_plan_s;
    g_let_inst_build[1] += install_gpu_begin_s;
    g_let_inst_build[2] += install_host_decode_s;
    g_let_inst_build[3] += 0.0;
    g_let_inst_build[4] += install_header_redirect_s;

    return LET_OK;
}

extern "C" let_exchange_status_t let_unpack_and_install(const unsigned char *recv_buf,
                                       const int *recv_count_per_rank,
                                       const int *recv_units_per_rank,
                                       const struct LETSubtreeHeader *recv_hdr_buf,
                                       const int *recv_hdr_count_per_rank,
                                       int recv_hdr_count_total,
                                       const int *foreign_slot_prefix)
{
    return let_unpack_and_install_peers(recv_buf, recv_count_per_rank, recv_units_per_rank, NULL,
                                        recv_hdr_buf, recv_hdr_count_per_rank, NULL, recv_hdr_count_total,
                                        foreign_slot_prefix, NULL, 0);
}

/* ----------------------------------------------------------------------
 * Top-level orchestrator
 * ---------------------------------------------------------------------- */
/* Where this rank's latest let_run_exchange spent its wall-clock, and how many opening tests its host pack evaluated,
 * for the per-build LET phase report force_treebuild prints (reduced over ranks in a collective the build already makes).
 * Plain my_second() brackets: no fence, no collective of its own.  Zero for a build that imports nothing. */
long long let_grow_report_local()
{
    return (long long) (1.0e6 * g_let_grow_s);
}

void let_phase_report_local(long long out[18])
{
    static int let_report_builds = 0;
    for(int k = 0; k < 6; k++) {out[k] = (long long) (1.0e6 * g_let_phase_t[k]);}
    out[6] = g_let_open_evals;
    for(int k = 0; k < 5; k++) {out[7 + k] = (long long) (1.0e6 * g_let_inst_build[k]);}
    long long async_sub[6] = {0, 0, 0, 0, 0, 0};
    gpu_let_install_soa_async_subtimers(async_sub);
    for(int k = 0; k < 6; k++) {out[12 + k] = async_sub[k];}
    for(int k = 0; k < 5; k++) {g_let_inst_build[k] = 0.0;}
    let_report_builds++;
    if(ThisTask == 0 && (let_report_builds % 10) == 0)
    {
        printf("..LET inst split (rank0, cum s, builds=%d): plan=%.2f gpu_beg=%.2f host_dec=%.2f aos_wb=%.2f hdr_red=%.2f | gpu_ok=%lld host_fb=%lld\n",
               let_report_builds, g_let_inst_split[0], g_let_inst_split[1], g_let_inst_split[2],
               g_let_inst_split[3], g_let_inst_split[4], g_let_inst_gpu_ok, g_let_inst_host_fb);
        printf("..LET setup split (rank0, cum s): pay=%.2f meta=%.2f open=%.2f\n",
               g_let_setup_split[0], g_let_setup_split[1], g_let_setup_split[2]);
        printf("..LET breakdown (rank0, cum s): meta_prep=%.3f owner=%.3f "
               "gather_issue(cl/or/top)=%.3f/%.3f/%.3f gather_wait=%.3f/%.3f/%.3f "
               "gather_MiB=%.1f/%.1f/%.1f overlap=%llu/%llu/%llu "
               "direct_tx_MiB=%.1f wait(recv/send/serial)=%.3f/%.3f/%.3f credit_vote=%.3f "
               "req_peers/tot_peers=%llu/%llu sparse_rx_MiB=%.1f full_rx_MiB=%.1f summary_overlap=%llu\n",
               g_let_setup_split[1] - g_let_meta_owner_s
                   - std::accumulate(g_let_meta_issue_s, g_let_meta_issue_s + 3, 0.0)
                   - std::accumulate(g_let_meta_wait_s, g_let_meta_wait_s + 3, 0.0),
               g_let_meta_owner_s, g_let_meta_issue_s[0], g_let_meta_issue_s[1], g_let_meta_issue_s[2],
               g_let_meta_wait_s[0], g_let_meta_wait_s[1], g_let_meta_wait_s[2],
               g_let_meta_bytes[0] / 1048576.0, g_let_meta_bytes[1] / 1048576.0, g_let_meta_bytes[2] / 1048576.0,
               g_let_meta_overlap[0], g_let_meta_overlap[1], g_let_meta_overlap[2],
               g_let_direct_sent_bytes / 1048576.0, g_let_direct_recv_s, g_let_direct_send_s,
               g_let_direct_serial_s, g_let_direct_credit_s,
               g_let_sparse_req_peers, g_let_sparse_tot_peers,
               g_let_sparse_rx / 1048576.0, g_let_sparse_full_rx / 1048576.0, g_let_sparse_summary_overlap);
        if(g_let_node_builds) {
            printf("..LET shared metadata (rank0 node, cum): builds=%zu received_MiB=%.1f assemble_rank0_s=%.3f\n",
                   g_let_node_builds, g_let_node_rx / 1048576.0, g_let_node_cover_s);
        }
        const auto *dec = g_let_native_declined;
        const auto total = std::accumulate(dec + 1, dec + GpuLetDeclineCount, 0ULL);
        printf("..let_gpu_pack (rank0, cum): ok=%llu dec=%llu dec_avail=%llu dec_cover_cap=%llu dec_cover_oom=%llu "
               "dec_hbm_cap=%llu dec_alloc=%llu dec_frontier=%llu open_tests=%llu select_s=%.3f encode_s=%.3f stage_s=%.3f cover_s=%.3f "
               "cover_owner_s=%.3f cover_host_s=%.3f cover_gpu_s=%.3f cover_gpu_ok=%llu cover_owner=%llu cover_local=%llu "
               "pipe_wins=%lld pregrow_s=%.3f pipe_encode_s=%.3f pipe_wait_s=%.3f pipe_inst_s=%.3f\n",
               g_let_native_ok, total, dec[GpuLetDeclineAvail], dec[GpuLetDeclineCoverCap], dec[GpuLetDeclineCoverOom],
               dec[GpuLetDeclineHbmCap], dec[GpuLetDeclineAlloc], dec[GpuLetDeclineFrontier], g_let_native_open_tests,
               g_let_native_select_s, g_let_native_encode_s, g_let_native_stage_s,
               g_let_cover_owner_s + g_let_cover_host_s + g_let_cover_gpu_s,
               g_let_cover_owner_s, g_let_cover_host_s, g_let_cover_gpu_s, g_let_cover_gpu_ok,
               g_let_cover_owner_used, g_let_cover_owner_local,
               g_let_pipe_windows, g_let_pregrow_s, g_let_pipe_encode_s, g_let_pipe_wait_s, g_let_pipe_inst_s);
        fflush(stdout);
    }
}

/* The early setup owns its MPI buffers through the finalize passes. The
 * blocking path uses the very same admission, payload and cover preparation. */
struct LetCoverGather {
    std::vector<int> counts, displs;
    const void *send = nullptr;
    void *recv = nullptr;
    const int *elements = nullptr, *offsets = nullptr;
    int nsend = 0;
    size_t extent = 0;
    bool deferred = false;
    int rd_mask = 0;
    MPI_Request requests[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    void post_hop()
    {
        const int peer = ThisTask ^ rd_mask;
        const int own = ThisTask & ~(rd_mask - 1), remote = peer & ~(rd_mask - 1);
        auto *base = static_cast<unsigned char *>(recv);
        const int in = (int) (extent * (offsets[remote + rd_mask] - offsets[remote]));
        const int out = (int) (extent * (offsets[own + rd_mask] - offsets[own]));
        int err = MPI_Irecv(base + extent * offsets[remote], in, MPI_BYTE, peer,
                            TAG_ALLGATHERV_P2P, MPI_COMM_WORLD, &requests[0]);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cluster gather MPI_Irecv");}
        err = MPI_Isend(base + extent * offsets[own], out, MPI_BYTE, peer,
                        TAG_ALLGATHERV_P2P, MPI_COMM_WORLD, &requests[1]);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cluster gather MPI_Isend");}
    }

    void issue(const void *sb, int ns, void *rb, const int *rc, const int *off,
               size_t size, bool overlap, bool cluster)
    {
        send = sb; nsend = ns; recv = rb; elements = rc; offsets = off; extent = size;
        const size_t bytes = size * (size_t) off[NTask];
        const bool sparse = std::find(rc, rc + NTask, 0) != rc + NTask;
        const bool power_of_two = (NTask & (NTask - 1)) == 0;
        const bool large_dense = power_of_two && bytes > GIZMO_ALLGATHERV_P2P_DENSE_BYTES;
        const bool striped = GizmoNodeStripeAllgatherOk && GizmoNodeCount >= GIZMO_ALLGATHERV_STRIPE_MIN_NODES
                             && bytes >= GIZMO_ALLGATHERV_STRIPE_MIN_BYTES;
        /* Start the flat cluster route during finalization. Only this gather
         * uses the P2P tag here, and it drains before the pseudo exchange. */
        deferred = false;
        if(overlap && cluster && large_dense && !sparse && !striped &&
           bytes <= GIZMO_ALLGATHERV_P2P_CHUNK_BYTES) {
            if(ns != rc[ThisTask]) {gizmo_fatal_fast_exit(90009104, "LET cluster gather count mismatch");}
            memcpy(static_cast<unsigned char *>(rb) + size * off[ThisTask], sb, size * ns);
            rd_mask = 1;
            post_hop();
            return;
        }
        deferred = !overlap || bytes > INT_MAX || large_dense ||
                   (sparse && bytes > GIZMO_ALLGATHERV_P2P_SPARSE_BYTES);
        if(deferred) {return;}
        try {
            counts.resize(NTask);
            displs.resize(NTask);
        } catch(const std::bad_alloc &) {
            /* Allocation must not allow ranks to disagree about the MPI
             * sequence. Use a record datatype and the existing arrays. */
            MPI_Datatype record = MPI_DATATYPE_NULL;
            gizmo_mpi_allgatherv_ensure_elem_type(&record, size);
            static const char dummy = 0;
            const int err = MPI_Iallgatherv(ns ? sb : &dummy, ns, record, rb, rc, off,
                                            record, MPI_COMM_WORLD, &requests[0]);
            if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover MPI_Iallgatherv");}
            MPI_Type_free(&record);
            return;
        }
        for(int r = 0; r < NTask; ++r) {
            counts[r] = (int) (size * rc[r]);
            displs[r] = (int) (size * off[r]);
        }
        static const char dummy = 0;
        const int err = MPI_Iallgatherv(ns ? sb : &dummy, (int) (size * ns), MPI_BYTE,
                                        rb, counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD, &requests[0]);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover MPI_Iallgatherv");}
    }

    void advance_hop()
    {
        rd_mask *= 2;
        if(rd_mask == NTask) {rd_mask = 0;}
        else {post_hop();}
    }

    void progress()
    {
        while(rd_mask) {
            int done = 0;
            const int err = MPI_Testall(2, requests, &done, MPI_STATUSES_IGNORE);
            if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cluster gather MPI_Testall");}
            if(!done) {return;}
            advance_hop();
        }
    }

    void finish()
    {
        if(deferred) {
            gizmo_mpi_allgatherv_typed(send, nsend, recv, elements, offsets, extent, MPI_COMM_WORLD);
        } else {
            do {
                const int err = MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
                if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover gather MPI_Waitall");}
                if(rd_mask) {advance_hop();}
            } while(rd_mask);
        }
        extent = 0;
    }
};

/* The first three levels of the owner's spatial partition give up to eight
 * disjoint leaf ranges. Coarse boxes only certify a whole-peer omission;
 * a requested peer still uses its original ordered leaves and partition. */
struct LETCoverSummary {
    static constexpr int MaxBranches = 8;
    LETCoverNode root;
    LETCoverNode branches[MaxBranches];
    int valid, nbranches;
};

static LETCoverSummary let_summarize_cover(bool owner_topology)
{
    LETCoverSummary summary = {};
    if(g_my_clusters_n <= 0 || g_my_orphans_n) {return summary;}

    using Builder = LETNativeCoverBuilder;
    const auto summarize = [](int lo, int hi, const int *order, LETCoverNode &out) {
        Builder::Box box;
        out = let_empty_rank_cover_root();
        for(int j = lo; j < hi; ++j) {
            Builder::Leaf leaf = {};
            Builder::load_cluster(g_my_clusters[order ? order[j] : j], leaf);
            const auto &o = leaf.opening;
            if(!(o.aold_min >= 0 && o.aold_min < 1e50 &&
                 o.min_soft >= 0 && o.max_soft >= o.min_soft && o.max_soft < 1e50)) {return false;}
            for(int d = 0; d < 3; ++d) {
                if(!(fabs(leaf.bmin[d]) < 1e50 && fabs(leaf.bmax[d]) < 1e50 &&
                     leaf.bmin[d] <= leaf.bmax[d])) {return false;}
            }
            box.add(leaf);
            out.max_soft = std::max(out.max_soft, o.max_soft);
            out.min_soft = std::min(out.min_soft, o.min_soft);
            out.aold_min = std::min(out.aold_min, o.aold_min);
            out.has_sink |= o.has_sink;
        }
        for(int d = 0; d < 3; ++d) {
            out.cen[d] = 0.5 * (box.bmin[d] + box.bmax[d]);
            out.half[d] = 0.5 * (box.bmax[d] - box.bmin[d]);
        }
        return true;
    };
    summary.valid = summarize(0, g_my_clusters_n, nullptr, summary.root);
    /* Below depth 62 the owner's finite-box spatial splits match the host
     * splits, and the host traversal's 64-entry stack cannot force an open. */
    if(!summary.valid || !owner_topology || g_my_cover_depth >= 62 || g_my_clusters_n <= 1) {return summary;}
    const int *order = g_my_cover_topo.data() + Builder::OwnerHeader;
    const int *splits = order + g_my_clusters_n;
    const auto visit = [&](auto &&self, int lo, int hi, int split, int levels) -> void {
        if(!levels || hi - lo == 1) {
            summarize(lo, hi, order, summary.branches[summary.nbranches++]);
            return;
        }
        const int left = splits[split];
        self(self, lo, lo + left, split + 1, levels - 1);
        self(self, lo + left, hi, split + left, levels - 1);
    };
    visit(visit, 0, g_my_clusters_n, 0, 3);
    return summary;
}

/* Reuse the finalized owned pseudo snapshot on a mirror-only build. A mixed
 * precision build with a live AoS can also query a narrower SoA, so request
 * every peer in that case. A direct singleton still exports its particle,
 * but has no cover-dependent decision. */
static bool let_sparse_sources(std::vector<LETSourceBounds> &bounds)
{
    bounds.clear();
    const bool host = let_has_host_aos();
#ifdef GRAVITY_MIXED_PRECISION
    if(host && !gizmo_gpu_is_host_backend()) {return false;}
#endif
    size_t count = 0, pos = 0;
    const auto *snapshot = host ? nullptr : force_exchange_pseudodata_owned_nodes(&count);
    const int segments = All.DomainSegmentsPerRank;
    if(!DomainStartList || !DomainEndList || segments <= 0 || !DomainTask || !DomainNodeIndex) {return false;}
    try {
        for(int m = 0; m < segments; ++m) {
            const int seg = ThisTask * segments + m;
            for(int i = DomainStartList[seg]; i <= DomainEndList[seg]; ++i) {
                if(i < 0 || i >= NTopleaves || DomainTask[i] != ThisTask || (!host && pos == count)) {return false;}
                const int no = DomainNodeIndex[i];
                if(no < All.TreeNodeIndexBase || no - All.TreeNodeIndexBase >= MaxNodes) {return false;}
                const auto *staged = host ? nullptr : &snapshot[pos++];
                const auto &n = host ? Nodes[no] : staged->node;
                const int child = n.u.d.nextnode, sibling = n.u.d.sibling;
                if(child < 0 || child == sibling) {continue;}
                if(!(n.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) || !(n.u.d.mass > 0)) {
                    if(child >= All.TreeParticleSlots ||
                       (host ? Nextnode[child] : staged->particle_successor) != sibling) {return false;}
                    continue;
                }

                const auto &ext = host ? Extnodes[no] : staged->ext;
                if(tree_lifetime_dti() > 0 && !(ext.vmax >= 0 && tree_lifetime_drift() >= 0)) {return false;}
                const auto q = let_source_node_query(n, ext);
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
                if(q.n_sink > 0 && !((double) SINGLE_STAR_DIRECT_GRAVITY_RADIUS / UNIT_LENGTH_IN_AU >= 0)) {return false;}
#endif
                if(!(q.len >= 0 && q.len < 1e50 && q.soft >= 0 && q.soft < 1e50 &&
                     q.mass > 0 && q.mass < 1e50)) {return false;}
                /* Bound both moment-evaluation venues, including contraction
                 * in lifetime widening and the squared opening comparisons. */
                const double up = 1 + 32 * DBL_EPSILON;
                LETSourceBounds b = {{q.cen[0], q.cen[1], q.cen[2]}, 0, 0,
                                     q.len * up, q.mass * up, q.soft * up, q.n_sink > 0};
                for(int d = 0; d < 3; ++d) {
                    if(!(fabs(q.cen[d]) < 1e50 && fabs(q.com[d]) < 1e50)) {return false;}
                    b.half = std::max(b.half, fabs(q.com[d] - q.cen[d]));
                }
                bounds.push_back(b);
            }
        }
    } catch(const std::bad_alloc &) {return false;}
    return host || pos == count;
}

static bool let_sparse_cover_closed(const LETCoverSummary &summary, const std::vector<LETSourceBounds> &sources)
{
    if(!summary.valid) {return false;}
    LETPackContext probe = {};
    probe.open = g_let_open;
    const auto closed = [&](const LETSourceBounds &b, LETCoverNode c, bool descendants) {
        double lower[3], upper[3];
        if(!let_source_cover_distances(probe.open, b, c, lower, upper, descendants)) {return false;}
        /* Round towards opening before comparing against strict thresholds. */
        const double down = 1 - 32 * DBL_EPSILON;
        c.aold_min *= down;
        c.max_soft *= 1 + 32 * DBL_EPSILON;
        for(double &x : lower) {x *= down;}
        return !let_source_bound_opens(&probe, c, lower, b.max_len, b.max_mass, b.max_soft, b.has_sink);
    };
    for(const auto &b : sources) {
        if(closed(b, summary.root, false)) {continue;}
        if(!summary.nbranches) {return false;}
        for(int k = 0; k < summary.nbranches; ++k) {
            if(!closed(b, summary.branches[k], true)) {return false;}
        }
    }
    return true;
}

/* Hill 24B. Two epoch slots per node share one retained MPI window. The
 * 512 MiB metadata and existing 512 MiB host-cover limits bound each slot.
 * Owner striping only needs uniform node membership. It does not rely on the
 * contiguous world ranks or power-of-two node count of the striped allgather.
 * Growth charges the entire replacement (both slots) to host/cgroup
 * headroom before allocation. Only the node leader allocates bytes.
 *
 * The normal world setup vote precedes admission. For eligible layouts all
 * ranks then take the same headroom and allocation votes before changing
 * transport. Node MAX forms the demand union. Every owner is assigned to
 * exactly one node rank; a world Alltoall of request flags routes the exact
 * records to that rank. It alone receives, expands, and assembles that
 * owner's slices. Completion and sync/barrier/sync publish the entire slot
 * before any peer can read it. Pack/retry decisions use no node collectives.
 *
 * Readers hold the slot through the exchange. The next admitted generation
 * alternates slots. Its world request exchange also orders reuse after the
 * previous readers. Growth and clean shutdown retire the window collectively.
 *
 * Net treebuild targets are 2.5–3.5 s on 16N CAAR S833 and 15–21 s on 128N.
 * Both are measurement gates; payload transfer and GPU uploads still cost time.
 */
struct LetNodeArena {
    MPI_Win win = MPI_WIN_NULL;
    unsigned char *base = nullptr;
    size_t capacity = 0;
    int slot = 1;
    bool pinned = false;
    bool allocation_failed = false;

    void release()
    {
        if(pinned && base) {
            gpu_let_host_unregister(base);
            pinned = false;
        }
        if(win != MPI_WIN_NULL) {
            check(MPI_Win_unlock_all(win), "LET node window unlock");
            check(MPI_Win_free(&win), "LET node window free");
        }
        base = nullptr;
        capacity = 0;
    }

    static void check(int err, const char *where)
    {
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, where);}
    }

    static bool shm_headroom_ok(size_t allocation_bytes)
    {
        int local_ok = 1;
#if defined(__linux__)
        if(GizmoNodeRankOfTask == 0 && allocation_bytes > 0) {
            struct statvfs sv;
            if(statvfs("/dev/shm", &sv) == 0) {
                const unsigned long long avail =
                    (unsigned long long) sv.f_bavail * (unsigned long long) sv.f_frsize;
                const unsigned long long margin = 256ULL << 20;
                if(avail < (unsigned long long) allocation_bytes + margin) {local_ok = 0;}
            }
        }
#else
        (void) allocation_bytes;
#endif
        int all_ok = 0;
        check(MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "LET shm headroom check");
        return all_ok != 0;
    }

    unsigned char *acquire(size_t bytes)
    {
        if(allocation_failed) {return nullptr;}
        if(bytes > capacity) {
            /* Grow geometrically (~1.5x, 16 MiB aligned) so steady-state treebuild growth
             * does not repeatedly re-create and page-fault /dev/shm windows; fall back to
             * exact 1 MiB rounding if the geometric size exceeds RAM or /dev/shm headroom. */
            const size_t min_rounded = (bytes + (1u << 20) - 1) & ~size_t((1u << 20) - 1);
            const size_t geom_target = std::max(bytes + bytes / 2, capacity + capacity / 2);
            const size_t geom_rounded = (geom_target + (16u << 20) - 1) & ~size_t((16u << 20) - 1);
            size_t rounded = geom_rounded;
            size_t alloc_total = 2 * rounded;
            MPI_Aint allocation = GizmoNodeRankOfTask == 0 ? (MPI_Aint) alloc_total : 0;
            /* Check physical RAM + /dev/shm headroom globally BEFORE MPI_Win_allocate_shared so
             * we never call MPI_Win_allocate_shared under tight memory (avoids Open MPI 5.0.11
             * asymmetric leader-failure hangs under MPI_ERRORS_RETURN). */
            if(!gizmo_node_headroom_admits(allocation) || !shm_headroom_ok(alloc_total)) {
                rounded = min_rounded;
                alloc_total = 2 * rounded;
                allocation = GizmoNodeRankOfTask == 0 ? (MPI_Aint) alloc_total : 0;
                if(!gizmo_node_headroom_admits(allocation) || !shm_headroom_ok(alloc_total)) {
                    release();
                    return nullptr;
                }
            }

            MPI_Win next = MPI_WIN_NULL;
            void *mapping = nullptr;
            check(MPI_Win_allocate_shared(allocation, 1, MPI_INFO_NULL, GizmoNodeComm, &mapping, &next),
                  "LET node window allocate");
            MPI_Aint mapped = 0;
            int disp = 0, has_model = 0;
            int *model = nullptr;
            int usable = next != MPI_WIN_NULL &&
                MPI_Win_shared_query(next, 0, &mapped, &disp, &mapping) == MPI_SUCCESS &&
                mapping && mapped >= (MPI_Aint) alloc_total &&
                MPI_Win_get_attr(next, MPI_WIN_MODEL, &model, &has_model) == MPI_SUCCESS &&
                has_model && model && *model == MPI_WIN_UNIFIED;
            int all_usable = 0;
            check(MPI_Allreduce(&usable, &all_usable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "LET window admission");
            if(!all_usable) {
                if(next != MPI_WIN_NULL) {check(MPI_Win_free(&next), "LET unused node window free");}
                release();
                allocation_failed = true;
                return nullptr;
            }
            release();
            check(MPI_Win_lock_all(MPI_MODE_NOCHECK, next), "LET node window lock");
            win = next;
            base = static_cast<unsigned char *>(mapping);
            capacity = rounded;
            pinned = gpu_let_host_register(base, alloc_total) != 0;
        }
        slot ^= 1;
        return base + slot * capacity;
    }

    void publish() const
    {
        check(MPI_Win_sync(win), "LET node window publish");
        check(MPI_Barrier(GizmoNodeComm), "LET node window barrier");
        check(MPI_Win_sync(win), "LET node window acquire");
    }
};

static LetNodeArena g_let_node_arena;

void let_pack_free_node_arena()
{
    g_let_node_arena.release();
}

/* Keep alignment between differently typed tables in a slot. */
template<class T>
static T *let_node_table(unsigned char *base, size_t &offset, size_t count)
{
    offset = (offset + alignof(T) - 1) & ~(size_t)(alignof(T) - 1);
    T *out = base && count ? reinterpret_cast<T *>(base + offset) : nullptr;
    offset += count * sizeof(T);
    return out;
}

struct LetNodeTables {
    LETClusterWire *clusters = nullptr;
    LETOrphanRecord *orphans = nullptr;
    int *topology = nullptr;
    LetNodeOwnerCover *owners = nullptr;
    LetNodeOrphanBox *boxes = nullptr;
    double *real = nullptr;
    int *integer = nullptr;
    size_t stride = 0;

    size_t layout(unsigned char *base, int ncl, int norph, int ntopo, size_t nodes)
    {
        using Cover = GpuLetCoverLayout;
        size_t offset = 0;
        clusters = let_node_table<LETClusterWire>(base, offset, ncl);
        orphans = let_node_table<LETOrphanRecord>(base, offset, norph);
        topology = let_node_table<int>(base, offset, ntopo);
        owners = let_node_table<LetNodeOwnerCover>(base, offset, nodes ? NTask : 0);
        boxes = let_node_table<LetNodeOrphanBox>(base, offset, nodes ? norph : 0);
        real = let_node_table<double>(base, offset, nodes * Cover::RealFields);
        integer = let_node_table<int>(base, offset, nodes * Cover::IntFields);
        stride = nodes;
        return offset;
    }
};

struct LetTreeSetup {
    std::vector<LETPerRankPayload> payloads;
    LetCoverGather gathers[3];
    enum : unsigned char {RequestCover = 1, RequestOrphans = 2, RequestFailed = 4};
    LetNodeTables node;
    std::vector<unsigned char> node_demand;
    double node_cover_s = 0;
    size_t node_rx = 0;
    let_exchange_status_t status = LET_OK;
    bool prepared = false, topology_deferred = false, owner_topology = false, membership_invalid = false;
    double payload_s = 0, metadata_s = 0, owner_s = 0;
    double issue_s[3] = {}, wait_s[3] = {};
    size_t bytes[3] = {};
    bool overlap[3] = {};

    bool sparse = false, summary_overlap = false;
    LETCoverSummary local_summary;
    std::vector<LETCoverSummary> summaries;
    std::vector<LETSourceBounds> source_bounds;
    std::vector<unsigned char> demand, incoming;
    std::vector<int> short_offsets;
    std::vector<uint16_t> short_send, short_recv;
    std::vector<MPI_Request> sparse_requests;
    MPI_Request summary_request = MPI_REQUEST_NULL;
    size_t sparse_rx = 0, full_rx = 0;
    int req_peers = 0, tot_peers = 0;

    void reset()
    {
        node = {};
        node_cover_s = 0;
        node_rx = 0;
        g_node_clusters = nullptr;
        g_node_orphans = nullptr;
        g_node_topology = nullptr;
        g_cover_topo_ready = false;
        g_node_covers = {};
        /* All posted requests have drained. Retain the MPI/payload workspace. */
        for(auto &gather : gathers) {gather.extent = 0;}
        status = LET_OK;
        sparse = summary_overlap = false;
        sparse_rx = full_rx = 0;
        req_peers = tot_peers = 0;
        prepared = topology_deferred = owner_topology = membership_invalid = false;
        payload_s = metadata_s = owner_s = 0;
        std::fill_n(issue_s, 3, 0.0);
        std::fill_n(wait_s, 3, 0.0);
        std::fill_n(bytes, 3, 0);
        std::fill_n(overlap, 3, false);
    }

    bool admit_node_tables(int ncl, int norph, int ntopo)
    {
        using Cover = GpuLetCoverLayout;
        constexpr size_t metadata_cap = 512u * 1024u * 1024u;
        size_t nodes = 2 * (size_t(ncl) + norph);
        const size_t cover_bytes = nodes * Cover::BytesPerNode + size_t(NTask) * sizeof(LetNodeOwnerCover)
            + size_t(norph) * sizeof(LetNodeOrphanBox);
        if(cover_bytes > GIZMO_LET_HOST_COVER_CAP) {nodes = 0;}
        const size_t metadata = node.layout(nullptr, ncl, norph, ntopo, 0);
        if(metadata > metadata_cap) {return false;}
        const size_t bytes = node.layout(nullptr, ncl, norph, ntopo, nodes);
        auto *base = g_let_node_arena.acquire(bytes);
        if(!base) {return false;}
        node.layout(base, ncl, norph, ntopo, nodes);
        /* A successful admission makes the replicated retained buffers redundant. */
        free(g_cluster_all); g_cluster_all = nullptr; g_cluster_all_cap = 0;
        free(g_orphan_all); g_orphan_all = nullptr; g_orphan_all_cap = 0;
        free(g_cover_topo_all); g_cover_topo_all = nullptr; g_cover_topo_all_cap = 0;
        return true;
    }

    void issue(int k, const void *sb, int ns, void *rb, const int *rc, const int *off,
               size_t size, bool allow_overlap)
    {
        const double start = my_second();
        gathers[k].issue(sb, ns, rb, rc, off, size, allow_overlap, k == 0);
        issue_s[k] += timediff(start, my_second());
        bytes[k] = size * (size_t) off[NTask];
        overlap[k] = !gathers[k].deferred;
    }

    void finish(bool include_deferred)
    {
        for(int k = 0; k < 3; ++k) {
            auto &gather = gathers[k];
            if(!gather.extent || (!include_deferred && gather.deferred)) {continue;}
            const double start = my_second();
            gather.finish();
            const double elapsed = timediff(start, my_second());
            wait_s[k] += elapsed;
            metadata_s += elapsed;
        }
    }

    void issue_summary(bool early)
    {
        const double start = my_second();
        local_summary = let_summarize_cover(owner_topology && !topology_deferred);
        const int err = MPI_Iallgather(&local_summary, sizeof(local_summary), MPI_BYTE,
                                       summaries.data(), sizeof(local_summary), MPI_BYTE,
                                       MPI_COMM_WORLD, &summary_request);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover summary MPI_Iallgather");}
        summary_overlap = early;
        issue_s[0] += timediff(start, my_second());
    }

    void finish_summary()
    {
        if(summary_request == MPI_REQUEST_NULL) {return;}
        const double start = my_second();
        const int err = MPI_Wait(&summary_request, MPI_STATUS_IGNORE);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover summary MPI_Wait");}
        const double elapsed = timediff(start, my_second());
        wait_s[0] += elapsed;
        metadata_s += elapsed;
    }

    static bool short_topology(const LETPerRankPayload &p)
    {
        return !p.n_orphans && p.n_clusters > 0 && p.n_clusters <= UINT16_MAX;
    }

    let_exchange_status_t issue_sparse()
    {
        using Builder = LETNativeCoverBuilder;
        finish_summary();
        const double start = my_second();
        const bool can_certify = sparse && let_sparse_sources(source_bounds);
#ifdef _OPENMP
        const int workers = let_pack_workers();
#pragma omp parallel for schedule(dynamic, 4) num_threads(workers) if(can_certify && workers > 1 && source_bounds.size() * NTask >= 4096)
#endif
        for(int r = 0; r < NTask; ++r) {
            const auto &p = payloads[r];
            const bool eligible = r != ThisTask && p.has_cover && (p.n_clusters || p.n_orphans);
            const bool requested = !sparse || (eligible && (!can_certify || !let_sparse_cover_closed(summaries[r], source_bounds)));
            demand[r] = requested ? RequestCover : 0;
        }
        if(node.clusters) {
            /* The union covers clusters and topology. Orphans retain their
             * original full visibility and use the same owner assignment. */
            LetNodeArena::check(MPI_Allreduce(demand.data(), node_demand.data(), NTask, MPI_UNSIGNED_CHAR,
                                              MPI_MAX, GizmoNodeComm), "LET node demand union");
        }
        g_cluster_off[0] = 0;
        short_offsets[0] = 0;
        req_peers = tot_peers = 0;
        full_rx = sparse_rx = 0;
        if(owner_topology) {g_cover_topo_off[0] = 0;}
        for(int r = 0; r < NTask; ++r) {
            const auto &p = payloads[r];
            const int words = owner_topology ? (int) Builder::owner_words(p.n_clusters, p.n_orphans) : 0;
            if(r != ThisTask) {
                full_rx += sizeof(LETClusterWire) * (size_t) p.n_clusters + sizeof(int) * (size_t) words;
                tot_peers += p.has_cover && (p.n_clusters || p.n_orphans);
            }
            req_peers += demand[r];
            g_cluster_rc[r] = demand[r] ? p.n_clusters : 0;
            g_cluster_off[r + 1] = g_cluster_off[r] + (node.clusters ? p.n_clusters : g_cluster_rc[r]);
            const bool receive = node.clusters ? node_demand[r] && r % GizmoRanksThisNode == GizmoNodeRankOfTask
                                               : demand[r];
            const int compact = receive && short_topology(p) ? words : 0;
            short_offsets[r + 1] = short_offsets[r] + compact;
            if(owner_topology) {
                g_cover_topo_rc[r] = demand[r] ? words : 0;
                g_cover_topo_off[r + 1] = g_cover_topo_off[r] + (node.clusters ? words : g_cover_topo_rc[r]);
            }
        }

        bool allocated = true;
        const int cl = g_cluster_off[NTask], top = owner_topology ? g_cover_topo_off[NTask] : 0;
        if(!node.clusters && cl > g_cluster_all_cap) {
            const int want = let_retained_capacity(g_cluster_all_cap, cl, 16 * 1024 * 1024);
            allocated &= let_grow_cover_receive_table(g_cluster_all, g_cluster_all_cap, want, cl);
        }
        if(!node.clusters && top > g_cover_topo_all_cap) {
            const int want = let_retained_capacity(g_cover_topo_all_cap, top, 16 * 1024 * 1024);
            allocated &= let_grow_cover_receive_table(g_cover_topo_all, g_cover_topo_all_cap, want, top);
        }
        try {
            short_recv.resize(short_offsets[NTask]);
            if(owner_topology && short_topology(payloads[ThisTask])) {
                short_send.assign(g_my_cover_topo.begin(), g_my_cover_topo.end());
            } else {short_send.clear();}
        } catch(const std::bad_alloc &) {allocated = false;}
        auto &requests = node.clusters ? node_demand : demand;
        if(node.clusters) {
            for(int r = 0; r < NTask; ++r) {
                const auto &p = payloads[r];
                node_rx += size_t(p.n_orphans) * sizeof(LETOrphanRecord);
                if(requests[r]) {
                    const size_t words = owner_topology ? Builder::owner_words(p.n_clusters, p.n_orphans) : 0;
                    node_rx += size_t(p.n_clusters) * sizeof(LETClusterWire) +
                        words * (short_topology(p) ? sizeof(uint16_t) : sizeof(int));
                }
                requests[r] |= p.n_orphans ? RequestOrphans : 0;
                if(r % GizmoRanksThisNode != GizmoNodeRankOfTask) {requests[r] = 0;}
            }
        }
        if(!allocated) {
            printf("LET sparse cover receive workspace allocation failed (rank=%d).\n", ThisTask);
            fflush(stdout);
            std::fill(requests.begin(), requests.end(), RequestFailed);
        }

        /* A failure code travels to every rank in the same request exchange.
         * After this vote the point-to-point phase needs no allocations. */
        int err = MPI_Alltoall(requests.data(), 1, MPI_UNSIGNED_CHAR, incoming.data(), 1,
                               MPI_UNSIGNED_CHAR, MPI_COMM_WORLD);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover requests MPI_Alltoall");}
        if(std::find(incoming.begin(), incoming.end(), RequestFailed) != incoming.end()) {return LET_COVER_OOM;}

        MPI_Datatype cluster_type = MPI_DATATYPE_NULL, orphan_type = MPI_DATATYPE_NULL;
        gizmo_mpi_allgatherv_ensure_elem_type(&cluster_type, sizeof(LETClusterWire));
        if(node.orphans) {gizmo_mpi_allgatherv_ensure_elem_type(&orphan_type, sizeof(LETOrphanRecord));}
        const auto post = [&](bool send, int peer, void *buf, int count, MPI_Datatype type, int tag) {
            sparse_requests.push_back(MPI_REQUEST_NULL);
            auto *req = &sparse_requests.back();
            const int rc = send ? MPI_Isend(buf, count, type, peer, tag, MPI_COMM_WORLD, req)
                                : MPI_Irecv(buf, count, type, peer, tag, MPI_COMM_WORLD, req);
            if(rc != MPI_SUCCESS) {gizmo_fatal_fast_exit(rc, "LET sparse cover transfer");}
        };
        auto *clusters = node.clusters ? node.clusters : g_cluster_all;
        auto *topology = node.clusters ? node.topology : g_cover_topo_all;
        size_t short_words = 0;
        for(int r = 0; r < NTask; ++r) {
            const auto &p = payloads[r];
            if(requests[r] & RequestOrphans) {
                post(false, r, node.orphans + g_orphan_off[r], p.n_orphans, orphan_type, TAG_LET_COVER_ORPHANS);
                bytes[1] += size_t(p.n_orphans) * sizeof(LETOrphanRecord);
            }
            if(!(requests[r] & RequestCover)) {continue;}
            if(p.n_clusters) {
                post(false, r, clusters + g_cluster_off[r], p.n_clusters, cluster_type, TAG_LET_COVER_CLUSTERS);
                bytes[0] += size_t(p.n_clusters) * sizeof(LETClusterWire);
            }
            if(!owner_topology) {continue;}
            const int count = (int) Builder::owner_words(p.n_clusters, p.n_orphans);
            if(!count) {continue;}
            if(short_offsets[r + 1] != short_offsets[r]) {
                post(false, r, short_recv.data() + short_offsets[r], count, MPI_UINT16_T, TAG_LET_COVER_TOPOLOGY);
                short_words += count;
            } else {
                post(false, r, topology + g_cover_topo_off[r], count, MPI_INT, TAG_LET_COVER_TOPOLOGY);
            }
            bytes[2] += size_t(count) * sizeof(int);
        }
        for(int r = 0; r < NTask; ++r) {
            if(incoming[r] & RequestOrphans) {
                post(true, r, g_my_orphans, g_my_orphans_n, orphan_type, TAG_LET_COVER_ORPHANS);
            }
            if(!(incoming[r] & RequestCover)) {continue;}
            if(g_my_clusters_n) {post(true, r, g_my_clusters, g_my_clusters_n, cluster_type, TAG_LET_COVER_CLUSTERS);}
            if(!owner_topology || g_my_cover_topo.empty()) {continue;}
            const int count = (int) g_my_cover_topo.size();
            if(short_send.empty()) {post(true, r, g_my_cover_topo.data(), count, MPI_INT, TAG_LET_COVER_TOPOLOGY);}
            else {post(true, r, short_send.data(), count, MPI_UINT16_T, TAG_LET_COVER_TOPOLOGY);}
        }
        MPI_Type_free(&cluster_type);
        if(orphan_type != MPI_DATATYPE_NULL) {MPI_Type_free(&orphan_type);}
        bytes[2] -= short_words * sizeof(uint16_t);
        sparse_rx = bytes[0] + bytes[2];
        const double elapsed = timediff(start, my_second());
        issue_s[0] += elapsed;
        metadata_s += elapsed;
        return LET_OK;
    }

    void assemble_node_covers(int workers)
    {
        if(!node.owners) {return;}
        using Builder = LETNativeCoverBuilder;
        const bool host_aos = let_has_host_aos();
        const auto *geometry = g_orphan_off[NTask] && !host_aos
            ? force_exchange_pseudodata_top_geometry() : nullptr;
        const double start = my_second();
        const int nthr = workers > 0 ? workers : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#else
        (void) nthr;
#endif
        for(int r = GizmoNodeRankOfTask; r < NTask; r += GizmoRanksThisNode) {
            auto &out = node.owners[r];
            out = {};
            const auto &p = payloads[r];
            const int ncl = node_demand[r] & RequestCover ? p.n_clusters : 0;
            if(!p.has_cover || (!ncl && !p.n_orphans) || (p.n_orphans && !host_aos && !geometry)) {continue;}
            const Builder::Sources src = {node.clusters + g_cluster_off[r], ncl,
                p.n_orphans ? node.orphans + g_orphan_off[r] : nullptr, p.n_orphans};
            int leaves = ncl;
            bool valid = true;
            for(int k = 0; k < p.n_orphans; ++k) {
                const int no = let_cover_orphan_node(src.orphans[k].topleaf);
                auto &box = node.boxes[g_orphan_off[r] + k];
                box.valid = no >= 0;
                if(no < 0) {continue;}
                if(geometry && no - All.TreeNodeIndexBase >= NTopnodes) {valid = false; break;}
                GpuLetCoverLeaf leaf;
                Builder::load_orphan(src.orphans[k], no, geometry, leaf);
                memcpy(box.bmin, leaf.bmin, sizeof(box.bmin));
                memcpy(box.bmax, leaf.bmax, sizeof(box.bmax));
                ++leaves;
            }
            if(!valid || !leaves) {continue;}
            GpuLetPeerCover peer = {let_empty_rank_cover_root(), 2 * (g_cluster_off[r] + g_orphan_off[r]),
                                   2 * leaves - 1, 0};
            try {
                const size_t words = owner_topology && (node_demand[r] & RequestCover)
                    ? (size_t)(g_cover_topo_off[r + 1] - g_cover_topo_off[r]) : 0;
                static thread_local Builder::Scratch scratch;
                Builder builder{scratch, node.real, node.integer, node.stride, peer, geometry};
                out.assembled = words && builder.assemble_peer(src, true, node.topology + g_cover_topo_off[r], words);
                if(!out.assembled) {builder.build_peer(src, true);}
                out.peer = peer;
            } catch(const std::bad_alloc &) {
                /* A zero descriptor sends this owner through the local builder. */
            }
        }
        node_cover_s += timediff(start, my_second());
    }

    void finish_sparse(int workers)
    {
        if(!sparse && !node.clusters) {return;}
        const double start = my_second();
        const int err = MPI_Waitall((int) sparse_requests.size(), sparse_requests.data(), MPI_STATUSES_IGNORE);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET sparse cover MPI_Waitall");}
        for(int r = 0; r < NTask; ++r) {
            if(short_offsets[r + 1] != short_offsets[r]) {
                std::copy(short_recv.data() + short_offsets[r], short_recv.data() + short_offsets[r + 1],
                          (node.clusters ? node.topology : g_cover_topo_all) + g_cover_topo_off[r]);
            }
        }
        sparse_requests.clear();
        const double elapsed = timediff(start, my_second());
        wait_s[0] += elapsed;
        metadata_s += elapsed;
        if(node.clusters) {
            assemble_node_covers(workers);
            const double publish_start = my_second();
            g_let_node_arena.publish();
            const double publish_s = timediff(publish_start, my_second());
            wait_s[0] += publish_s;
            metadata_s += publish_s;
            g_node_clusters = node.clusters;
            g_node_orphans = node.orphans;
            g_node_topology = node.topology;
            g_node_covers = {node.owners, node.boxes, node.real, node.integer, node.stride, g_let_node_arena.pinned};
        }
    }

    void build_topology(bool overlap)
    {
        const double start = my_second();
        let_owner_cover_build();
        const double elapsed = timediff(start, my_second());
        owner_s += elapsed;
        g_let_cover_owner_s += elapsed;
        if(sparse || node.clusters) {return;}
        issue(2, g_my_cover_topo.data(), (int) g_my_cover_topo.size(), g_cover_topo_all,
              g_cover_topo_rc.data(), g_cover_topo_off.data(), sizeof(int), overlap);
    }
};

static LetTreeSetup g_early_let_setup;

void let_progress_treebuild_setup()
{
    auto &setup = g_early_let_setup;
    if(setup.summary_request != MPI_REQUEST_NULL) {
        const double start = my_second();
        int done = 0;
        const int err = MPI_Test(&setup.summary_request, &done, MPI_STATUS_IGNORE);
        if(err != MPI_SUCCESS) {gizmo_fatal_fast_exit(err, "LET cover summary MPI_Test");}
        const double elapsed = timediff(start, my_second());
        setup.issue_s[0] += elapsed;
        setup.metadata_s += elapsed;
    }
    if(setup.gathers[0].rd_mask) {
        const double start = my_second();
        setup.gathers[0].progress();
        const double elapsed = timediff(start, my_second());
        setup.issue_s[0] += elapsed;
        setup.metadata_s += elapsed;
    }
}

static let_exchange_status_t let_prepare_tree_setup(LetTreeSetup &setup, int native_eligible,
                                                    bool needs_host_tree, bool early)
{
    const double start = my_second();
    LETPerRankPayload my_payload = {};
    const bool missing_staged_aos = needs_host_tree &&
        (!gpu_gravity_tree_ensure_host_aos("let_fallback") || !let_has_host_aos());
    bool declined = false;
    if(early) {
        declined = gizmo_controlled_stop_local_reason() || !let_try_compute_gpu_payload(&my_payload);
    } else if(!missing_staged_aos) {
        let_compute_local_payload(&my_payload);
    }
    int alloc_failed = 0;
    if(!declined && !missing_staged_aos) {
        try {setup.payloads.resize(NTask);}
        catch(const std::bad_alloc &) {alloc_failed = 1;}
    }
    int pay_fail_local[] = {!declined && (g_let_cover_oom == 1 || alloc_failed),
                            !declined && g_let_cover_oom == 2, missing_staged_aos, declined};
    int pay_fail_all[4] = {};
    MPI_Allreduce(pay_fail_local, pay_fail_all, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(pay_fail_all[3]) {return LET_OK;}
    setup.prepared = true;
    if(pay_fail_all[2]) {
        let_stop_missing_host_aos("reference exchange setup");
        return LET_UNPACK_INTERNAL;
    }
    if(pay_fail_all[0] || pay_fail_all[1]) {return pay_fail_all[0] ? LET_COVER_OOM : LET_ARENA_SHORT;}
    auto *all_payloads = setup.payloads.data();
    let_exchange_payloads(&my_payload, all_payloads);
    const double meta_start = my_second();
    setup.payload_s = timediff(start, meta_start);

    let_refresh_open_constants();
    long long cluster_count = 0;
    for(const auto &p : setup.payloads) {cluster_count += p.n_clusters;}
    const long long full_cl_bytes = cluster_count * (long long) sizeof(LETClusterWire);
    /* The M13 control averages about 6 MiB of clusters per build. Keep
     * small builds and single/nonuniform nodes on the existing route.
     * The backend predicate is a compile-time Kokkos property of this binary. */
    const bool node_candidate = GizmoUniformNodeSize > 1 && GizmoNodeCount > 1 &&
        full_cl_bytes >= 8LL * 1024 * 1024 && !gizmo_gpu_is_host_backend();
#if !defined(SUBFIND) && !defined(LET_GPU_VERIFY_BITWISE)
    const long long summary_bytes = (long long) NTask * (long long) sizeof(LETCoverSummary);
    setup.sparse = NTask >= 3 && cluster_count >= LET_OWNER_COVER_MIN_LEAVES &&
        full_cl_bytes > 2 * summary_bytes &&
        g_let_open.cover_bounds_enabled;
#endif

    /* Agree on cover receive-table allocation, unbucketable particles and arena
     * preflight in one reduction before either cover gather. */
    int total_clusters = 0, total_orphans = 0;
    bool owner_topo = false;
    {
        int clus_fail_local = 0, orph_fail_local = 0;
        int retained_ok_local = 1;
        bool node_plan_ok = node_candidate && GizmoNodeComm != MPI_COMM_NULL && GizmoRanksThisNode > 1;
        if(setup.sparse) {
            try {
                setup.summaries.resize(NTask);
                setup.demand.resize(NTask);
                setup.incoming.resize(NTask);
                setup.short_offsets.resize((size_t) NTask + 1);
                setup.sparse_requests.reserve(4 * (size_t) NTask);
            } catch(const std::bad_alloc &) {retained_ok_local = 0;}
        }
        if(node_plan_ok) {
            try {
                setup.demand.resize(NTask);
                setup.incoming.resize(NTask);
                setup.short_offsets.resize((size_t) NTask + 1);
                setup.node_demand.resize(NTask);
                setup.sparse_requests.reserve(6 * (size_t) NTask);
            } catch(const std::bad_alloc &) {node_plan_ok = false;}
        }
        if(g_cluster_off_cap < NTask + 1) {
            const int want = NTask + 1;
            int *nof = (int *) realloc(g_cluster_off, (size_t) want * sizeof(int));
            if(!nof) { printf("let cluster exchange: g_cluster_off realloc failed (NTask=%d, rank=%d). Stopping.\n",
                             NTask, ThisTask); fflush(stdout); clus_fail_local = 1; }
            else { g_cluster_off = nof; g_cluster_off_cap = want; }
        }
        if(g_cluster_rc_cap < NTask) {
            const int want = let_retained_capacity(g_cluster_rc_cap, NTask, 4 * 1024 * 1024);
            int *nr = (int *) realloc(g_cluster_rc, (size_t) want * sizeof(int));
            if(!nr) {retained_ok_local = 0;}
            else {g_cluster_rc = nr; g_cluster_rc_cap = want;}
        }
        if(!clus_fail_local && g_cluster_rc_cap >= NTask) {
            long long off_ll = 0;
            g_cluster_off[0] = 0;
            for(int r = 0; r < NTask; r++) {
                const int c = std::max(0, all_payloads[r].n_clusters);
                off_ll += c;
                if(off_ll > INT_MAX) {
                    printf("let cluster exchange: total clusters (%lld) exceeds INT_MAX (rank=%d). Stopping.\n",
                           off_ll, ThisTask); fflush(stdout); clus_fail_local = 2; break;
                }
                g_cluster_rc[r] = c;
                g_cluster_off[r + 1] = (int) off_ll;
            }
            if(!clus_fail_local) {
                total_clusters = g_cluster_off[NTask];
                if(!node_candidate && !setup.sparse && g_cluster_all_cap < total_clusters) {
                    const int want = let_retained_capacity(g_cluster_all_cap, total_clusters, 16 * 1024 * 1024);
                    if(!let_grow_cover_receive_table(g_cluster_all, g_cluster_all_cap, want, total_clusters)) {
                        printf("let cluster exchange: g_cluster_all allocation failed (total=%d, rank=%d). Stopping.\n",
                               total_clusters, ThisTask); fflush(stdout); clus_fail_local = 1;
                    }
                }
            }
        }

        if(g_orphan_off_cap < NTask + 1) {
            int *nof = (int *) realloc(g_orphan_off, (size_t)(NTask + 1) * sizeof(int));
            if(!nof) { printf("let orphan exchange: g_orphan_off realloc failed (NTask=%d, rank=%d). Stopping.\n",
                             NTask, ThisTask); fflush(stdout); orph_fail_local = 1; }
            else { g_orphan_off = nof; g_orphan_off_cap = NTask + 1; }
        }
        if(g_orphan_rc_cap < NTask) {
            const int want = let_retained_capacity(g_orphan_rc_cap, NTask, 4 * 1024 * 1024);
            int *nr = (int *) realloc(g_orphan_rc, (size_t) want * sizeof(int));
            if(!nr) {retained_ok_local = 0;}
            else {g_orphan_rc = nr; g_orphan_rc_cap = want;}
        }
        if(!orph_fail_local && g_orphan_rc_cap >= NTask) {
            long long off_ll = 0;
            g_orphan_off[0] = 0;
            for(int r = 0; r < NTask; r++) {
                const int c = std::max(0, all_payloads[r].n_orphans);
                off_ll += c;
                if(off_ll > INT_MAX) {
                    printf("let orphan exchange: total orphans (%lld) exceeds INT_MAX (rank=%d). Stopping.\n",
                           off_ll, ThisTask); fflush(stdout); orph_fail_local = 2; break;
                }
                g_orphan_rc[r] = c;
                g_orphan_off[r + 1] = (int) off_ll;
            }
            if(!orph_fail_local) {
                total_orphans = g_orphan_off[NTask];
                if(!node_candidate && g_orphan_all_cap < total_orphans) {
                    const int want = let_retained_capacity(g_orphan_all_cap, total_orphans, 16 * 1024 * 1024);
                    if(!let_grow_cover_receive_table(g_orphan_all, g_orphan_all_cap, want, total_orphans)) {
                        printf("let orphan exchange: g_orphan_all allocation failed (total=%d, rank=%d). Stopping.\n",
                               total_orphans, ThisTask); fflush(stdout); orph_fail_local = 1;
                    }
                }
            }
        }

        const size_t meta_bytes =
              gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(unsigned char *))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(unsigned char *))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(size_t))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(struct LETSubtreeHeader *))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(int))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(int))
            + gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(int));
        const int meta_ok = early ? force_tree_let_metadata_fits(meta_bytes, 7)
                                  : gizmo_alloc_fits_this_rank(meta_bytes, 7);

        /* Owner topologies are optional: a rank that cannot hold them opts every rank out. */
        bool topo_planned = false;
        const bool topo_ok_local = let_owner_cover_prepare(all_payloads, &topo_planned, setup.sparse || node_candidate);

        long long prep_local[8] = {
            retained_ok_local ? 0LL : 1LL,
            (long long) clus_fail_local,
            (long long) orph_fail_local,
            g_let_unbucketable,
            meta_ok ? 0LL : 1LL,
            topo_ok_local ? 0LL : 1LL,
            (native_eligible && gpu_let_pack_native_available()) ? 1LL : 0LL,
            node_plan_ok ? 0LL : 1LL
        };
        long long prep_all[8] = {};
        MPI_Allreduce(prep_local, prep_all, node_candidate ? 8 : 7, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        owner_topo = topo_planned && prep_all[5] == 0 && prep_all[6] > 0;
        if(prep_all[0] > 0) { return LET_COVER_OOM; }
        if(prep_all[1] == 2 || prep_all[2] == 2) { return LET_UNPACK_INTERNAL; }
        if(prep_all[1] > 0 || prep_all[2] > 0) { return LET_COVER_OOM; }
        if(prep_all[3] > 0)
        {
            if(g_let_unbucketable > 0)
                printf("LET cover: rank=%d had %lld local particle(s) (first ID=%lld) whose Father chain "
                       "reached NO topleaf -- tree-topology corruption. Stopping.\n",
                       ThisTask, g_let_unbucketable, g_let_unbucketable_first_id);
            fflush(stdout);
            setup.membership_invalid = true;
            return LET_UNPACK_INTERNAL;
        }
        if(prep_all[4] > 0)
        {
            if(!meta_ok)
            {
                if(meta_bytes > FreeBytes)
                {
                    printf("LET pack: rank %d cannot allocate 7 send-metadata arrays (%g MB requested, %g MB arena free).\n",
                           ThisTask, (double) meta_bytes / (1024.0 * 1024.0), (double) FreeBytes / (1024.0 * 1024.0));
                }
                else
                {
                    printf("LET pack: rank %d lacks 7 free arena block-table slots for send-metadata arrays (%g MB requested, %g MB arena free).\n",
                           ThisTask, (double) meta_bytes / (1024.0 * 1024.0), (double) FreeBytes / (1024.0 * 1024.0));
                }
                fflush(stdout);
            }
            return LET_ARENA_SHORT;
        }
        if(node_candidate) {
            const int topo_words = owner_topo ? g_cover_topo_off[NTask] : 0;
            const bool shared = !prep_all[7] && prep_all[6] &&
                setup.admit_node_tables(total_clusters, total_orphans, topo_words);
            if(!shared) {
                int fail[2] = {}, any[2] = {};
                if(!setup.sparse && total_clusters > g_cluster_all_cap) {
                    const int want = let_retained_capacity(g_cluster_all_cap, total_clusters, 16 * 1024 * 1024);
                    fail[0] |= !let_grow_cover_receive_table(g_cluster_all, g_cluster_all_cap, want, total_clusters);
                }
                if(total_orphans > g_orphan_all_cap) {
                    const int want = let_retained_capacity(g_orphan_all_cap, total_orphans, 4 * 1024 * 1024);
                    fail[0] |= !let_grow_cover_receive_table(g_orphan_all, g_orphan_all_cap, want, total_orphans);
                }
                if(!setup.sparse && topo_words > g_cover_topo_all_cap) {
                    const int want = let_retained_capacity(g_cover_topo_all_cap, topo_words, 16 * 1024 * 1024);
                    fail[1] = !let_grow_cover_receive_table(g_cover_topo_all, g_cover_topo_all_cap, want, topo_words);
                }
                LetNodeArena::check(MPI_Allreduce(fail, any, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                                    "LET fallback receive table status");
                if(any[0]) {return LET_COVER_OOM;}
                if(any[1]) {owner_topo = false;}
            }
        }
    }
    setup.owner_topology = owner_topo;
    if(total_clusters > 0 && !setup.sparse && !setup.node.clusters) {
        setup.issue(0, g_my_clusters, g_my_clusters_n, g_cluster_all, g_cluster_rc,
                    g_cluster_off, sizeof(LETClusterWire), early);
    }
    if(total_orphans > 0 && !setup.node.clusters) {
        setup.issue(1, g_my_orphans, g_my_orphans_n, g_orphan_all, g_orphan_rc,
                    g_orphan_off, sizeof(LETOrphanRecord), early);
    }
    /* Orphan topology uses geometry from the pseudo publication. */
    setup.topology_deferred = owner_topo && early && (setup.sparse ? g_my_orphans_n : total_orphans) > 0;
    if(owner_topo && !setup.topology_deferred) {setup.build_topology(early);}
    if(setup.sparse) {setup.issue_summary(early);}
    setup.metadata_s = timediff(meta_start, my_second());
    return LET_OK;
}

void let_begin_treebuild_setup(int native_eligible)
{
#if defined(LET_GPU_VERIFY_BITWISE)
    (void) native_eligible;
#else
    if(NTask <= 1 || MaxForeignNodes <= 0 || gizmo_gpu_is_host_backend() || !native_eligible) {return;}
    auto &setup = g_early_let_setup;
    setup.reset();
    setup.status = let_prepare_tree_setup(setup, native_eligible, false, true);
#endif
}

void let_wait_treebuild_setup()
{
    g_early_let_setup.finish_summary();
    g_early_let_setup.finish(false);
}

enum class LetWindowAttempt { Preferred, Pinned, Reference };

static let_exchange_status_t let_run_exchange_impl(long long *foreign_needed_out, int native_eligible,
                                                    LetWindowAttempt window_attempt, bool refreshed)
{
    struct LetLeafChainReleaseGuard {
        ~LetLeafChainReleaseGuard() {
            gpu_topology_build_release_leaf_chain();
        }
    } leaf_chain_release_guard;
    (void) leaf_chain_release_guard;

#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    oth_b0_let_begin();
#endif
    for(int k = 0; k < 6; k++) {g_let_phase_t[k] = 0;}
    g_let_grow_s = 0;
    for(int k = 0; k < 5; k++) {g_let_inst_build[k] = 0.0;}
    g_let_open_evals = 0;
    if(foreign_needed_out) *foreign_needed_out = 0;
    g_cover_topo_ready = false;   /* owner topologies describe one exchange's clusters */
    /* Defensive no-op if no foreign-node index range has been established yet -- before the
     * first tree allocation, or from a restart file that carries none. */
    if(MaxForeignNodes <= 0 || NTask <= 1) return LET_OK;
#ifdef LET_GPU_VERIFY_BITWISE
    const bool try_window = false;
    (void)window_attempt;
    (void)refreshed;
#else
    const bool try_direct = window_attempt == LetWindowAttempt::Preferred && gizmo_mpi_gpu_direct_enabled();
    const bool try_window = window_attempt != LetWindowAttempt::Reference && native_eligible &&
        !gizmo_gpu_is_host_backend() && (try_direct || gpu_gravity_tree_aos_canonical_retired());
#endif
    const double t_phase_start = my_second();

    g_let_pack_oom = 0;   /* fresh status for this exchange */
    if(!g_let_rearranged_slots.empty()) {
        if(g_let_rearranged_slots.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_rearranged_slots);}
        else {g_let_rearranged_slots.clear();}
    }
    if(!g_let_rearranged_parents.empty()) {
        if(g_let_rearranged_parents.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_rearranged_parents);}
        else {g_let_rearranged_parents.clear();}
    }
    if(!g_let_mass_dirty_slots.empty()) {
        if(g_let_mass_dirty_slots.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_mass_dirty_slots);}
        else {g_let_mass_dirty_slots.clear();}
    }
    if(!g_let_mass_dirty_ancestors.empty()) {
        if(g_let_mass_dirty_ancestors.bucket_count() > 2048) {std::unordered_set<int>().swap(g_let_mass_dirty_ancestors);}
        else {g_let_mass_dirty_ancestors.clear();}
    }
    g_let_patch_deferred_kicks.clear();
    g_let_direct_rearrange_overflow = false;
    g_let_patch_mass_overflow = false;
    g_let_patch_slots_rearranged = false;
    g_let_moments_refreshed_since_export = false;
    g_let_moments_refreshed_untracked = false;
    g_let_stale_was_tracked = false;
    g_let_unverified_rearrange_epoch = 0;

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

    static LetTreeSetup staged_setup;
    auto &setup = window_attempt == LetWindowAttempt::Preferred ? g_early_let_setup : staged_setup;
    struct SetupReset {
        LetTreeSetup &setup;
        ~SetupReset() {setup.reset();}
    } reset{setup};
    if(!setup.prepared) {setup.status = let_prepare_tree_setup(setup, native_eligible, !try_window, false);}
    if(setup.status != LET_OK) {
        if(setup.membership_invalid) {endrun(90000094);}
        return setup.status;
    }
    auto *all_payloads = setup.payloads.data();
    if(setup.topology_deferred) {
        /* Geometry is now published. Start eligible topology traffic before
         * completing any cluster/orphan tables still on the blocking route. */
        const double start = my_second();
        setup.build_topology(NTask >= 64);
        setup.metadata_s += timediff(start, my_second());
    }
    if(setup.sparse || setup.node.clusters) {
        setup.status = setup.issue_sparse();
        if(setup.status != LET_OK) {
            setup.finish(true);
            return setup.status;
        }
    }
    setup.finish(true);
    g_cover_topo_ready = setup.owner_topology;
    const double t_phase_pack = my_second();
    g_let_phase_t[0] = timediff(t_phase_start, t_phase_pack);
    unsigned char **send_per_rank = (unsigned char **) mymalloc("LET_send_perrank", NTask * sizeof(unsigned char *));
    unsigned char **send_kinds_per_rank = (unsigned char **) mymalloc("LET_send_kinds", NTask * sizeof(unsigned char *));
    size_t *send_payload_bytes = (size_t *) mymalloc("LET_send_paybytes", NTask * sizeof(size_t));
    struct LETSubtreeHeader **send_hdr_per_rank = (struct LETSubtreeHeader **) mymalloc("LET_send_hdr_perrank",
        NTask * sizeof(struct LETSubtreeHeader *));
    int *send_count     = (int *) mymalloc("LET_send_count",     NTask * sizeof(int));
    int *send_units     = (int *) mymalloc("LET_send_units",     NTask * sizeof(int));
    int *send_hdr_count = (int *) mymalloc("LET_send_hdr_count", NTask * sizeof(int));
    for(int r = 0; r < NTask; r++) {
        send_per_rank[r] = NULL; send_kinds_per_rank[r] = NULL; send_payload_bytes[r] = 0;
        send_count[r] = 0; send_units[r] = 0;
        send_hdr_per_rank[r] = NULL; send_hdr_count[r] = 0;
    }

    let_refresh_open_constants();
    /* This rank's top leaves with a subtree to pack, in ascending order.  Which ones qualify does not
     * depend on the destination, so they are found once here rather than by every destination's pack. */
    std::vector<int> own_topleaves, device_weights;
    try {
        std::vector<int> cand_leaves;
        let_collect_owned_topleaves(cand_leaves);
        own_topleaves.reserve(cand_leaves.size());
        const int base = All.TreeNodeIndexBase;
        std::vector<int> links;
        const bool host_top = let_has_host_aos();
        if(!host_top) {links.reserve(2 * cand_leaves.size());}
        for(int i : cand_leaves) {
            const int no = DomainNodeIndex[i];
            if(no < base || no - base >= MaxNodes) {continue;}
            if(host_top) {
                const int root = Nodes[no].u.d.nextnode;
                if(root < 0 || root == Nodes[no].u.d.sibling) {continue;}
            } else {
                links.push_back(no);
                links.push_back(0);
            }
            own_topleaves.push_back(i);
        }
        if(!host_top && !links.empty()) {
            if(!gpu_let_direct_topleaves(links.data(), (int) own_topleaves.size(), base, false, true)) {
                own_topleaves.clear();
                g_let_pack_oom = 1;
            } else {
                device_weights.reserve(own_topleaves.size());
                size_t count = 0;
                for(size_t i = 0; i < own_topleaves.size(); ++i) {
                    const int weight = links[2 * i + 1];
                    if(weight) {
                        own_topleaves[count++] = own_topleaves[i];
                        device_weights.push_back(weight);
                    }
                }
                own_topleaves.resize(count);
            }
        }
    } catch(const std::bad_alloc &) {
        own_topleaves.clear();
        g_let_pack_oom = 1;
    }
    /* Workers for the pack: one destination per worker, or with fewer destinations than workers (two ranks included) each
     * destination split into runs over all of them. */
    const int n_workers = let_pack_contexts_prepare(let_pack_workers());
    setup.finish_sparse(n_workers);
    /* Destinations are packed independently: each builds its own cover, walks the local topleaves
     * against it, and fills the buffer belonging to that destination alone.  Nothing is shared but
     * the tree being read, so the only thing a worker needs of its own is the scratch it packs
     * into.  Dynamic, because how much a destination opens varies several-fold between the nearest
     * and the farthest and a fixed split would leave workers idle.  With fewer destinations than workers
     * each destination is split into runs of top leaves instead (let_pack_destinations_in_runs).  The
     * per-destination reports are combined after the loop, not from inside it. */
    /* Set up temporary pack-lifetime wait-free caches from the already-mapped Base arena when
     * at least two remote ranks have active covers (so leaves/buckets can be reused across
     * destinations) and the caches fit well within remaining FreeBytes.
     * Released in strict LIFO order immediately after the pack loop before let_exchange_nodes(). */
    int n_cover_dest = 0;
    for(int r = 0; r < NTask; r++) {if(r != ThisTask && all_payloads[r].has_cover) {n_cover_dest++;}}

    const int n_dest = NTask - 1, n_own = (int) own_topleaves.size();
    std::vector<LETSourceRange> source_ranges;
    const LETSourceRange *source_root = nullptr;
    const bool split_all = n_workers > 1 && n_dest >= 1 && n_dest < n_workers && n_own >= 2;
    std::vector<int> heavy_dests;
    std::vector<long long> open_tests_this_build;
    const int par_dest = (n_workers > 1 && NTask > 2) ? 1 : 0;
#ifdef _OPENMP
    static std::vector<int> g_last_send_count;
    static std::vector<long long> g_last_open_tests;
    static std::vector<size_t> g_last_send_payload_bytes;
    std::vector<int> dest_order;
    const int have_pay_hist = (par_dest && (int) g_last_send_count.size() == NTask && (int) g_last_send_payload_bytes.size() == NTask) ? 1 : 0;
    const int have_open_hist = (par_dest && (int) g_last_open_tests.size() == NTask) ? 1 : 0;
    if(par_dest && !split_all && !g_let_pack_oom)
    {
        const int have_hist = ((int) g_last_send_count.size() == NTask) ? 1 : 0;
        try
        {
            dest_order.resize((size_t) NTask);
            open_tests_this_build.assign((size_t) NTask, 0);
            for(int idx = 0; idx < NTask; idx++) {dest_order[(size_t) idx] = idx;}
            double my_c[3];
            for(int d = 0; d < 3; d++) {my_c[d] = 0.5 * (all_payloads[ThisTask].bbox_min[d] + all_payloads[ThisTask].bbox_max[d]);}
            auto dist2_to = [&](int r) -> double {
                double s = 0.0;
                for(int d = 0; d < 3; d++)
                {
                    const double c = 0.5 * (all_payloads[r].bbox_min[d] + all_payloads[r].bbox_max[d]) - my_c[d];
                    s += c * c;
                }
                return s;
            };
            std::sort(dest_order.begin(), dest_order.end(), [&](int a, int b) {
                const long long wa = (have_open_hist ? g_last_open_tests[(size_t) a] : 0);
                const long long wb = (have_open_hist ? g_last_open_tests[(size_t) b] : 0);
                const long long sa = have_hist ? (long long) g_last_send_count[(size_t) a] * 8 : 0;
                const long long sb = have_hist ? (long long) g_last_send_count[(size_t) b] * 8 : 0;
                const long long ca = (wa > sa) ? wa : sa;
                const long long cb = (wb > sb) ? wb : sb;
                if(ca != cb) {return ca > cb;}
                const double da = dist2_to(a), db = dist2_to(b);
                if(da != db) {return da < db;}
                return a < b;
            });
            /* If any outlier destination exceeds a full worker's share of this rank's prior LET record
             * volume (ordered by prior volume, with center distance breaking ties), split up to n_workers
             * such destinations across all workers in top-leaf runs first so no single thread stalls the
             * rank (and downstream Alltoallv) on a giant pack. */
            if(have_hist && n_own >= 2)
            {
                long long total_prev = 0;
                for(int r = 0; r < NTask; r++)
                {
                    if(r != ThisTask && all_payloads[r].has_cover)
                    {
                        const long long ot = have_open_hist ? g_last_open_tests[(size_t) r] : 0;
                        const long long sc = have_hist ? (long long) g_last_send_count[(size_t) r] * 8 : 0;
                        total_prev += (ot > sc) ? ot : sc;
                    }
                }
                if(total_prev > 0)
                {
                    for(int ord = 0; ord < NTask && (int) heavy_dests.size() < n_workers; ord++)
                    {
                        const int r = dest_order[(size_t) ord];
                        if(r == ThisTask || !all_payloads[r].has_cover) {continue;}
                        const long long ot = have_open_hist ? g_last_open_tests[(size_t) r] : 0;
                        const long long sc = have_hist ? (long long) g_last_send_count[(size_t) r] * 8 : 0;
                        const long long cost = (ot > sc) ? ot : sc;
                        if(cost >= 2048 && cost * (long long) n_workers > total_prev)
                            {heavy_dests.push_back(r);}
                    }
                }
            }
        }
        catch(const std::bad_alloc &)
        {
            dest_order.clear();
            heavy_dests.clear();
        }
    }
#endif
    (void) par_dest;

    uint64_t native_lease = 0;
    GpuLetPackOutput native_output = {};
    int native_rc = 0;
    long long native_wire_bytes = 0;
    GizmoLetMpiWindows direct_windows = {};
    GizmoLetMpiWindows pinned_device_aliases = {};
    bool pinned_transport = false;
    int direct = 0;  /* windowed device encoder and installer */
    struct PinnedWindows {
        GizmoLetMpiWindows windows = {};
        void release() {
            gizmo_gpu_free_pinned_host(windows.send[0]);
            gizmo_gpu_free_pinned_host(windows.recv[0]);
            windows = {};
        }
        ~PinnedWindows() {release();}
    } pinned;
#ifndef LET_GPU_VERIFY_BITWISE
    if(try_window) {
        const bool has_work = n_own > 0 && n_cover_dest > 0;
        int admission[] = {
            !g_let_pack_oom && (!has_work || (n_workers > 0 && gpu_let_pack_native_available())),
            try_direct && gizmo_gpu_let_mpi_windows(&direct_windows)
        };
        MPI_Allreduce(MPI_IN_PLACE, admission, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        direct = admission[0];
        if(direct && !admission[1]) {
            pinned.windows.send[0] = static_cast<unsigned char *>(
                gizmo_gpu_alloc_pinned_host(GIZMO_LET_WINDOW_BYTES, "let_wire_send"));
            pinned.windows.recv[0] = static_cast<unsigned char *>(
                gizmo_gpu_alloc_pinned_host(GIZMO_LET_WINDOW_BYTES, "let_wire_recv"));
            direct = gpu_let_map_pinned_windows(pinned.windows, pinned_device_aliases);
            MPI_Allreduce(MPI_IN_PLACE, &direct, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if(direct) {
                direct_windows = pinned.windows;
                pinned_transport = true;
            } else {
                pinned.release();
            }
        }
        if(direct) {
#if defined(GRAVITY_MIXED_PRECISION) && !defined(SUBFIND)
            /* The staged query uses full-precision AoS moments. Keep those
             * exact bounds when that image is available. */
            const bool use_host_ranges = has_work && let_has_host_aos() && n_own > 1 && let_cover_bounds_enabled(0);
            if(use_host_ranges) {
                try {
                    source_ranges.resize(2 * (size_t) n_own - 1);
                    let_build_source_ranges(source_ranges.data(), own_topleaves.data(), 0, n_own);
                    source_root = source_ranges.data();
                } catch(const std::bad_alloc &) {source_ranges.clear();}
            }
            const bool bounds_ok = !use_host_ranges || source_root;
#else
            const bool bounds_ok = true;
#endif
            native_rc = bounds_ok;
            if(bounds_ok && has_work) {
                native_rc = let_try_pack_native(n_workers, n_cover_dest, split_all, all_payloads, own_topleaves,
                    heavy_dests, source_root, &native_output, send_per_rank, send_hdr_per_rank, send_count,
                    send_units, send_hdr_count, send_payload_bytes, &open_tests_this_build, &native_wire_bytes,
                    true, refreshed, device_weights.empty() ? nullptr : device_weights.data());
            }
            int vstats[4] = {
                native_rc < 0 ? 2 :
                    (native_rc != 1 || native_output.replayed || gizmo_controlled_stop_local_reason()),
                native_rc != 1 ? (int) native_output.decline : 0,
                native_output.replayed,
                native_output.tasks
            };
            MPI_Allreduce(MPI_IN_PLACE, vstats, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            const int verdict = vstats[0];
            direct = verdict == 0;
            if(verdict != 0) {
                if(ThisTask == 0) {
                    printf("..LET device window pack fallback: verdict=%d max_decline=%d max_replayed=%d max_tasks=%d\n",
                           verdict, vstats[1], vstats[2], vstats[3]);
                }
                std::fill(open_tests_this_build.begin(), open_tests_this_build.end(), 0);
                gpu_let_pack_native_release(native_output.lease);
                if(native_rc >= 0) {native_output = {};}
                native_output.lease = 0;
                native_rc = verdict == 2 ? -1 : 0;
            } else {
                native_lease = native_output.lease;
                g_let_leaves_plain += native_output.leaves_plain;
                g_let_leaves_rt += native_output.leaves_rt;
                g_let_leaves_compact += native_output.leaves_compact;
                g_let_leaves_full += native_output.leaves_full;
                for(int p = 0; native_output.peers && p < NTask; ++p) {
                    const auto &peer = native_output.peers[p];
                    send_count[p] = peer.records;
                    send_units[p] = peer.units;
                    send_hdr_count[p] = peer.headers;
                    if(peer.headers) {
                        send_hdr_per_rank[p] = const_cast<LETSubtreeHeader *>(native_output.headers + peer.header_offset);
                    }
                    if(peer.units) {
                        send_payload_bytes[p] = size_t(peer.units) * LET_WIRE_UNIT_BYTES - peer.records;
                        native_wire_bytes += size_t(peer.units) * LET_WIRE_UNIT_BYTES;
                    }
                    native_wire_bytes += size_t(peer.headers) * sizeof(LETSubtreeHeader);
                }
            }
        }
    }
#endif
    if(!direct) {
        pinned.release();
        if(try_window && !gizmo_gpu_is_host_backend()) {++g_let_host_fallbacks;}
        if(!let_require_host_aos("fallback to reference LET transport")) {
            myfree(send_hdr_count);
            myfree(send_units);
            myfree(send_count);
            myfree(send_hdr_per_rank);
            myfree(send_payload_bytes);
            myfree(send_kinds_per_rank);
            myfree(send_per_rank);

            return LET_UNPACK_INTERNAL;
        }
    }
#ifndef SUBFIND
    if(!direct && native_rc >= 0 && n_workers > 0 && n_own > 1 && n_cover_dest > 0 && let_cover_bounds_enabled(0)) {
        try {
            source_ranges.resize(2 * (size_t) n_own - 1);
            let_build_source_ranges(source_ranges.data(), own_topleaves.data(), 0, n_own);
            source_root = source_ranges.data();
        } catch(const std::bad_alloc &) {source_ranges.clear();}
    }
#endif
    if(!direct && native_rc >= 0 && native_eligible && !g_let_pack_oom && n_workers > 0 && n_own > 0 && n_cover_dest > 0)
    {
        if(!gpu_let_pack_native_available()) {let_native_decline(GpuLetDeclineAvail);}
        else
        {
            native_rc = let_try_pack_native(n_workers, n_cover_dest, split_all, all_payloads, own_topleaves,
                                            heavy_dests, source_root, &native_output, send_per_rank,
                                            send_hdr_per_rank, send_count, send_units, send_hdr_count, send_payload_bytes,
                                            &open_tests_this_build, &native_wire_bytes);
            native_lease = native_output.lease;
        }
    }
    if(native_rc < 0)
    {
        g_let_malformed_singleton = (long long) native_output.malformed_count;
        g_let_malformed_singleton_first = native_output.malformed;
        g_let_kicked_records = (long long) native_output.kicked_count;
        g_let_kicked_records_first = native_output.kicked;
    }

    const auto *native_peers = native_rc == 1 ? native_output.peers : NULL;
    const int n_cpu_dests = native_peers ? native_output.replayed : n_cover_dest;
    if(native_rc == 0 || (native_peers && native_output.replayed))
    {
    if(!gizmo_gpu_is_host_backend() && n_own > 0 && n_cpu_dests > 0) {++g_let_host_fallbacks;}
    /* Host let_synthesize_particle_leaf may transitively invoke RT/sink/CR helpers that mutate
     * cached fields in CellP.  Invalidate the GPU particles arena only when host packing runs. */
    if(!own_topleaves.empty() && n_cover_dest > 0) {gpu_particles_arena_invalidate();}
    int leaf_cache_alloc = 0;
#if TREE_LEAF_BUCKET_SIZE > 1
    int bucket_cache_alloc = 0;
#endif
    const int cache_npart = (NumPart < All.TreeParticleSlots) ? NumPart : All.TreeParticleSlots;
    if(n_workers > 0 && n_cpu_dests >= 2 && !own_topleaves.empty() && cache_npart > 0)
    {
        size_t lc_kind_bytes[LET_WIRE_KIND_COUNT] = {0};
        size_t lc_sib_off[LET_WIRE_KIND_COUNT];
        size_t lc_next_off[LET_WIRE_KIND_COUNT];
        for(int k = 0; k < LET_WIRE_KIND_COUNT; k++) {lc_sib_off[k] = (size_t)-1; lc_next_off[k] = (size_t)-1;}
        size_t max_leaf_rec_bytes = 0;
        int lc_ok = 1;
        for(int k = LET_WIRE_KIND_LEAF; k < LET_WIRE_KIND_COUNT; k++)
        {
            if(!let_wire_kind_is_leaf(k)) {continue;}
            lc_kind_bytes[k] = let_wire_record_bytes(k);
            let_wire_kind_link_offsets(k, &lc_sib_off[k], &lc_next_off[k]);
            if(lc_kind_bytes[k] == 0 || lc_sib_off[k] + sizeof(int) > lc_kind_bytes[k] ||
               (lc_next_off[k] != (size_t)-1 && lc_next_off[k] + sizeof(int) > lc_kind_bytes[k]))
                {lc_ok = 0;}
            if(lc_kind_bytes[k] > max_leaf_rec_bytes) {max_leaf_rec_bytes = lc_kind_bytes[k];}
        }
        if(lc_ok && max_leaf_rec_bytes > 0)
        {
            const size_t leaf_bytes = gizmo_mymalloc_rounded_size((size_t) cache_npart * sizeof(unsigned char))
                                    + gizmo_mymalloc_rounded_size((size_t) cache_npart * max_leaf_rec_bytes);
            if(leaf_bytes <= FreeBytes / 8 && gizmo_alloc_fits_this_rank(leaf_bytes, 2))
            {
                g_let_leaf_cache.state      = (unsigned char *) mymalloc("LET_leaf_cstate", (size_t) cache_npart * sizeof(unsigned char));
                g_let_leaf_cache.wire_bytes = (unsigned char *) mymalloc("LET_leaf_cwire",  (size_t) cache_npart * max_leaf_rec_bytes);
                g_let_leaf_cache.slot_stride = max_leaf_rec_bytes;
                for(int k = 0; k < LET_WIRE_KIND_COUNT; k++)
                {
                    g_let_leaf_cache.kind_bytes[k] = lc_kind_bytes[k];
                    g_let_leaf_cache.sib_off[k]    = lc_sib_off[k];
                    g_let_leaf_cache.next_off[k]   = lc_next_off[k];
                }
                g_let_leaf_cache.n          = cache_npart;
                const int use_omp_lc = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, cache_npart);
                const size_t lc_chunk = 65536;
                const size_t lc_nchunks = ((size_t) cache_npart + lc_chunk - 1) / lc_chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp_lc)
#endif
                for(size_t ci = 0; ci < lc_nchunks; ci++)
                {
                    const size_t lo = ci * lc_chunk;
                    const size_t hi = (lo + lc_chunk < (size_t) cache_npart) ? (lo + lc_chunk) : (size_t) cache_npart;
                    memset(g_let_leaf_cache.state + lo, 0, hi - lo);
                }
                (void) use_omp_lc;
                leaf_cache_alloc = 1;
            }
        }
#if TREE_LEAF_BUCKET_SIZE > 1
        const int max_buckets = (cache_npart / 2 > 0) ? (cache_npart / 2) : 1;
        int bpool_cap = max_buckets;
        size_t b_bytes = gizmo_mymalloc_rounded_size((size_t) cache_npart * sizeof(int))
                       + gizmo_mymalloc_rounded_size((size_t) bpool_cap * sizeof(struct LETBucketCacheEntry));
        if(b_bytes > FreeBytes / 8)
        {
            bpool_cap = (max_buckets / 2 > 0) ? (max_buckets / 2) : 1;
            b_bytes = gizmo_mymalloc_rounded_size((size_t) cache_npart * sizeof(int))
                    + gizmo_mymalloc_rounded_size((size_t) bpool_cap * sizeof(struct LETBucketCacheEntry));
        }
        if(b_bytes <= FreeBytes / 8 && gizmo_alloc_fits_this_rank(b_bytes, 2))
        {
            g_let_bucket_cache.slot = (int *) mymalloc("LET_bkt_cslot", (size_t) cache_npart * sizeof(int));
            g_let_bucket_cache.pool = (struct LETBucketCacheEntry *) mymalloc("LET_bkt_cpool", (size_t) bpool_cap * sizeof(struct LETBucketCacheEntry));
            g_let_bucket_cache.n_part    = cache_npart;
            g_let_bucket_cache.pool_cap  = bpool_cap;
            g_let_bucket_cache.pool_used = 0;
            const int use_omp_bc = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, cache_npart);
            const size_t bc_chunk = 16384;
            const size_t bc_nchunks = ((size_t) cache_npart + bc_chunk - 1) / bc_chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(use_omp_bc)
#endif
            for(size_t ci = 0; ci < bc_nchunks; ci++)
            {
                const size_t lo = ci * bc_chunk;
                const size_t hi = (lo + bc_chunk < (size_t) cache_npart) ? (lo + bc_chunk) : (size_t) cache_npart;
                memset(g_let_bucket_cache.slot + lo, 0xFF, (hi - lo) * sizeof(int));
            }
            (void) use_omp_bc;
            bucket_cache_alloc = 1;
        }
#endif
    }
    if(g_let_pack_oom || n_workers <= 0)
    {
        /* Leaf-list OOM or no scratch to pack into.  The send counts are already zero, so this rank ships nothing
         * and reports the failure the same way a refused wire buffer does. */
        g_let_pack_oom = 1;
    }
    else
    {
    /* Fewer destinations than workers (fat ranks: a few ranks per node, each with many threads): one destination per worker
     * would leave most of them idle while the slowest destination is packed alone.  Each destination is then packed as runs of
     * own top leaves on all workers, against that destination's cover built once, and the runs are joined in top-leaf order --
     * the same records, links and headers as one pack of all the top leaves. */
    if(n_cpu_dests > 0 && gizmo_gpu_register_let_pool_cleanup(let_pack_release_all)) {
        const size_t pool_total = let_send_pool_bytes + g_run_wire_pool_bytes;
        if(let_send_pool.size() != (size_t) NTask || (pool_total &&
           !gizmo_tree_speculative_grow_fits(pool_total, 0))) {
            let_pack_release_all();
        }
        try {let_send_pool.resize((size_t) NTask);}
        catch(const std::bad_alloc &) {let_pack_release_all();}
    }
    if(split_all)
    {
        let_pack_destinations_in_runs(n_workers, all_payloads, own_topleaves.data(), n_own,
                                      send_per_rank, send_count, send_units, send_hdr_per_rank, send_hdr_count, source_root, native_peers);
    }
    else
    {
#ifdef _OPENMP
    std::vector<unsigned char> heavy_done;
    if(!heavy_dests.empty())
    {
        try
        {
            heavy_done.assign((size_t) NTask, 0);
            if(!let_pack_subset_in_runs(n_workers, heavy_dests.data(), (int) heavy_dests.size(),
                                        own_topleaves.data(), n_own,
                                        send_per_rank, send_count, send_units, send_hdr_per_rank, send_hdr_count,
                                        /*optional_split=*/1, heavy_done.data(), source_root,
                                        &open_tests_this_build, native_peers))
            {
                heavy_done.clear();
            }
        }
        catch(const std::bad_alloc &) {heavy_done.clear();}
    }
#endif
    /* Precompute each rank's root cover aggregate once in parallel so remote ranks whose root box
     * never opens any of our topleaves skip let_build_cover_tree() completely (exact same wire output). */
    std::vector<struct LETCoverNode> rank_root_agg;
    std::vector<int> rank_root_nleaf;
    int have_rank_roots = 0;
    if(own_topleaves.size() > 1 && NTask > 1) {
        try {
            rank_root_agg.resize((size_t) NTask);
            rank_root_nleaf.assign((size_t) NTask, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(n_workers) if(par_dest)
#endif
            for(int r = 0; r < NTask; r++) {
                if(r == ThisTask || !all_payloads[r].has_cover || (native_peers && !native_peers[r].replay)) {continue;}
                rank_root_nleaf[(size_t) r] = let_compute_rank_root_agg(r, &rank_root_agg[(size_t) r]);
            }
            have_rank_roots = 1;
        } catch(const std::bad_alloc &) {
            rank_root_agg.clear();
            rank_root_nleaf.clear();
            have_rank_roots = 0;
        }
    }
    /* let_send_pool was initialized above before both run-split and per-destination paths. */

    auto pack_destination = [&](int r, LETPackContext *pk) {
        const long long open_before = pk->open_evals;
        if(r == ThisTask) {send_count[r] = 0; send_hdr_count[r] = 0;
#ifdef _OPENMP
            if(open_tests_this_build.size() == (size_t) NTask) {open_tests_this_build[(size_t) r] = 0;}
#endif
            return;}
        int hcap = 0, hcnt = 0, n = 0;
        if(!all_payloads[r].has_cover)
        {
            send_count[r] = 0; send_units[r] = 0; send_hdr_count[r] = 0;
#ifdef _OPENMP
            if(open_tests_this_build.size() == (size_t) NTask) {open_tests_this_build[(size_t) r] = 0;}
#endif
            return;
        }
        long long units = 0;
        if(own_topleaves.size() <= 1)
        {
            n = let_pack_for_rank(pk, r, all_payloads, own_topleaves.data(), (int) own_topleaves.size(),
                                  &pk->scratch, &pk->scratch_cap,
                                  &send_hdr_per_rank[r], &hcap, &hcnt);
            units = pk->pack_oom ? -1 : let_wire_encode_destination(pk, pk->scratch, n, &send_per_rank[r]);
        }
        else
        {
            if(have_rank_roots) {
                let_init_cover_root_only(pk, r, &rank_root_agg[(size_t) r], rank_root_nleaf[(size_t) r], source_root != NULL);
            } else {
                let_build_cover_tree(pk, r, source_root != NULL);
            }
            if(pk->pack_oom)
            {
                n = 0; hcnt = 0; units = -1;
            }
            else
            {
                struct let_stream_encoder enc;
                let_stream_encoder_init(&enc);
                LETSendBuffers *slot = let_send_pool.empty() ? NULL : &let_send_pool[(size_t) r];
                if(slot) {
                    slot->leased = true;
                    if(slot->kinds) {
                        free(pk->wire_kinds);
                        let_wire_note_delta(pk, (long long) slot->kinds_cap - (long long) pk->wire_kinds_cap);
                        pk->wire_kinds = slot->kinds; pk->wire_kinds_cap = slot->kinds_cap;
                        slot->kinds = NULL; slot->kinds_cap = 0;
                    }
                    if(slot->payload) {
                        free(pk->wire_payload);
                        let_wire_note_delta(pk, (long long) slot->payload_cap - (long long) pk->wire_payload_cap);
                        pk->wire_payload = slot->payload; pk->wire_payload_cap = slot->payload_cap;
                        slot->payload = NULL; slot->payload_cap = 0;
                    }
                    hcap = slot->header_cap;
                    let_wire_note_delta(pk, (long long) hcap * sizeof(LETSubtreeHeader));
                    send_hdr_per_rank[r] = slot->headers;
                    slot->headers = NULL;
                }
#ifdef _OPENMP
                /* Best-effort history pre-reservation from prior build to eliminate ~9x geometric
                 * realloc doublings per destination; a failed pre-reserve falls back silently. */
                if(have_pay_hist && g_last_send_count[(size_t) r] > 0)
                {
                    const size_t prev_k = (size_t) g_last_send_count[(size_t) r];
                    const size_t want_k = prev_k + (prev_k >> 3) + 64;
                    if(pk->wire_kinds_cap < want_k)
                    {
                        unsigned char *nk = (unsigned char *) realloc(pk->wire_kinds, want_k);
                        if(nk) {let_wire_note_delta(pk, (long long)(want_k - pk->wire_kinds_cap)); pk->wire_kinds = nk; pk->wire_kinds_cap = want_k;}
                    }
                    const size_t prev_p = g_last_send_payload_bytes[(size_t) r];
                    if(prev_p > 0)
                    {
                        const size_t want_p = prev_p + (prev_p >> 3) + 4096;
                        if(pk->wire_payload_cap < want_p)
                        {
                            unsigned char *np = (unsigned char *) realloc(pk->wire_payload, want_p);
                            if(np) {let_wire_note_delta(pk, (long long)(want_p - pk->wire_payload_cap)); pk->wire_payload = np; pk->wire_payload_cap = want_p;}
                        }
                    }
                }
#endif
                n = let_pack_topleaves(pk, own_topleaves.data(), 0, (int) own_topleaves.size(),
                                       &pk->scratch, &pk->scratch_cap,
                                       &send_hdr_per_rank[r], &hcap, &hcnt, &enc, source_root);
                /* Finalize this destination's encoded stream; on any failure it ships nothing, like a failed pack. */
                units = pk->pack_oom ? -1 : let_stream_encoder_finish(pk, &enc, &send_kinds_per_rank[r], &send_per_rank[r],
                    &send_payload_bytes[r], slot ? &slot->kinds_cap : NULL, slot ? &slot->payload_cap : NULL);
                if(slot) {
                    slot->header_cap = hcap;
                    if(units <= 0) {
                        slot->kinds = pk->wire_kinds; slot->kinds_cap = pk->wire_kinds_cap;
                        slot->payload = pk->wire_payload; slot->payload_cap = pk->wire_payload_cap;
                        let_wire_note_delta(pk, -((long long) slot->kinds_cap + (long long) slot->payload_cap));
                        pk->wire_kinds = NULL; pk->wire_kinds_cap = 0;
                        pk->wire_payload = NULL; pk->wire_payload_cap = 0;
                    }
                }
            }
        }
        if(units < 0)
        {
            if(send_kinds_per_rank[r]) {free(send_kinds_per_rank[r]); send_kinds_per_rank[r] = NULL;}
            if(send_per_rank[r]) {free(send_per_rank[r]); send_per_rank[r] = NULL;}
            send_payload_bytes[r] = 0;
            n = 0; hcnt = 0;
        }
        send_count[r] = n;
        send_units[r] = (units > 0) ? (int) units : 0;
        send_hdr_count[r] = hcnt;
#ifdef _OPENMP
        if(open_tests_this_build.size() == (size_t) NTask) {open_tests_this_build[(size_t) r] = pk->open_evals - open_before;}
#endif
    };

    /* Only the thread that entered this team can call MPI (MPI_THREAD_FUNNELED).
     * Workers claim the next destination as soon as they have finished packing. */
    std::atomic<int> next_ord{0};
    const double pack_work_begin = my_second();
#ifdef _OPENMP
#pragma omp parallel num_threads(n_workers) if(par_dest)
#endif
    {
#ifdef _OPENMP
        const int worker = omp_get_thread_num();
#else
        const int worker = 0;
#endif
        struct LETPackContext *pk = &g_pack_ctx[worker];
        for(;;)
        {
            if(worker == 0) {force_exchange_pseudodata_progress();}
            const int ord = next_ord.fetch_add(1, std::memory_order_relaxed);
            if(ord >= NTask) {break;}
#ifdef _OPENMP
            const int r = dest_order.empty() ? ord : dest_order[(size_t) ord];
            if(!heavy_done.empty() && heavy_done[(size_t) r]) {continue;}
#else
            const int r = ord;
#endif
            if(native_peers && !native_peers[r].replay) {continue;}
            const double dest_begin = my_second();
            pack_destination(r, pk);
            pk->pack_work_s += timediff(dest_begin, my_second());
        }
    }
    force_exchange_pseudodata_progress();
#ifdef _OPENMP
    if(ThisTask == 0)
    {
        static long long split_builds = 0;
        static double split_prep_cum = 0.0, split_work_wall_cum = 0.0, split_work_thr_cum = 0.0;
        static long long split_open_tests_cum = 0;
        double work_sum = 0.0, work_max = 0.0;
        long long open_evals_build = 0;
        for(int t = 0; t < n_workers; t++)
        {
            work_sum += g_pack_ctx[t].pack_work_s;
            if(g_pack_ctx[t].pack_work_s > work_max) {work_max = g_pack_ctx[t].pack_work_s;}
            open_evals_build += g_pack_ctx[t].open_evals;
        }
        const double prep_s = pack_work_begin - t_phase_pack;
        split_builds++;
        split_prep_cum += prep_s;
        split_work_wall_cum += work_max;
        split_work_thr_cum += work_sum / (double) ((n_workers > 0) ? n_workers : 1);
        split_open_tests_cum += open_evals_build;
        if((split_builds % 20) == 0)
        {
            const double imbal = (split_work_thr_cum > 0.0) ? (split_work_wall_cum / split_work_thr_cum) : 0.0;
            long long async_declines = 0, async_dev_allocs = 0, async_slot_waits = 0;
            gpu_let_install_soa_async_diag(&async_declines, &async_dev_allocs, &async_slot_waits);
            printf("..LET pack split (rank0, cum s): prep %.2f work_wall %.2f thr_avg %.2f (imbal %.2f) | open_tests=%lld | async dec=%lld alloc=%lld swait=%lld palloc=%lld\n",
                   split_prep_cum, split_work_wall_cum, split_work_thr_cum, imbal, split_open_tests_cum,
                   async_declines, async_dev_allocs, async_slot_waits, g_flat_recv_pinned_allocs);
            fflush(stdout);
        }
    }
#endif
    }
    }

    /* Release temporary pack-lifetime caches in strict LIFO order before let_exchange_nodes(). */
#if TREE_LEAF_BUCKET_SIZE > 1
    if(bucket_cache_alloc)
    {
        myfree(g_let_bucket_cache.pool);
        myfree(g_let_bucket_cache.slot);
        g_let_bucket_cache = {NULL, NULL, 0, 0, 0};
    }
#endif
    if(leaf_cache_alloc)
    {
        myfree(g_let_leaf_cache.wire_bytes);
        myfree(g_let_leaf_cache.state);
        g_let_leaf_cache = {NULL, NULL, 0, {0,0,0,0,0}, {0,0,0,0,0}, {0,0,0,0,0}, 0};
    }

    /* Retain per-worker scratch buffers across treebuilds up to a bounded 256 MiB cap so
     * repeated builds (FIF/STARFORGE/fire2ics) avoid 180+ multi-MB malloc/realloc/munmap
     * page-fault cycles per build. Release immediately on OOM or when over cap.
     * Note: pk->wire_live_bytes already tracks net delta (growth minus any freed bytes) for
     * this build, so total_wire_live equals (new_retained_bytes - old_retained_bytes) exactly. */
    const bool any_worker_oom = [&]() {
        if(g_let_pack_oom) {return true;}
        for(int t = 0; t < g_pack_ctx_n; t++) {if(g_pack_ctx[t].pack_oom) {return true;}}
        return false;
    }();
    const bool can_retain_ctx = !any_worker_oom && gizmo_gpu_register_let_pool_cleanup(let_pack_release_all);
    const size_t ctx_retain_cap = (size_t) (256ULL * 1024ULL * 1024ULL);
    size_t new_retained_bytes = 0;
    for(int t = 0; t < g_pack_ctx_n; t++)
    {
        struct LETPackContext *pk = &g_pack_ctx[t];
        const size_t bytes = (size_t) pk->scratch_cap * sizeof(struct LETNodeWire)
                           + (size_t) pk->scratch_cached_p_cap * sizeof(int)
                           + (size_t) pk->relabel_map_cap * sizeof(struct let_kw)
                           + pk->wire_kinds_cap
                           + pk->wire_payload_cap;
        if(can_retain_ctx && bytes > 0 && new_retained_bytes + bytes <= ctx_retain_cap)
        {
            new_retained_bytes += bytes;
        }
        else
        {
            let_pack_ctx_free_scratch(pk);
        }
    }
    g_pack_ctx_retained_bytes = new_retained_bytes;

    /* Combine what the packs reported.  The count is a total; the reported malformed node is the
     * LOWEST INDEX any pack saw rather than the first one reached, so the message does not depend
     * on which worker took which destination; the failure flag is a disjunction; the wire upper-bound
     * peak and remaining live bytes go to the ledger once, now that no pack is running. */
    long long total_wire_peak = 0, total_wire_live = 0;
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
        total_wire_peak += g_pack_ctx[t].wire_peak_bytes;
        total_wire_live += g_pack_ctx[t].wire_live_bytes;
        g_let_leaves_plain   += g_pack_ctx[t].leaves_plain;
        g_let_leaves_rt      += g_pack_ctx[t].leaves_rt;
        g_let_leaves_compact += g_pack_ctx[t].leaves_compact;
        g_let_leaves_full    += g_pack_ctx[t].leaves_full;
        g_let_open_evals     += g_pack_ctx[t].open_evals;
        if(g_pack_ctx[t].wire_failed_bytes > 0) {gizmo_let_wire_note_failed(g_pack_ctx[t].wire_failed_bytes);}
    }
    if(g_let_pack_oom && !g_run_wire_pool.empty()) {
        for(size_t u = 0; u < g_run_wire_pool.size(); u++) {g_run_wire_pool[u].release();}
        g_run_wire_pool_bytes = 0;
    }
    if(total_wire_peak > 0) {gizmo_let_wire_grow(total_wire_peak);}
    if(total_wire_live < total_wire_peak) {gizmo_let_wire_grow(total_wire_live - total_wire_peak);}

    }
    if(!direct && native_wire_bytes > 0) {gizmo_let_wire_grow(native_wire_bytes);}

    const double t_phase_xchg = my_second();
    g_let_phase_t[1] = timediff(t_phase_pack, t_phase_xchg);

    /* Exchange + install (let_exchange_nodes inlines let_unpack_and_install
     * to keep mymalloc LIFO discipline correct). Runs on ALL ranks even after a
     * local pack OOM (failed ranks carry zero send counts) so the Alltoallv stays
     * matched; the nonzero status drains via the caller after this returns. */
    OTH_SPLIT_SCOPE(OTH_LET);
    if(!native_lease) {
        gpu_let_pack_trim_if_idle();
        if(direct) {gpu_let_pack_native_trim_device_if_idle();}
    }
    int all_soa_gpu = 0;
    bool direct_capacity_refused = false;
    let_exchange_status_t exch_status = let_exchange_nodes_impl(send_per_rank, send_kinds_per_rank, send_payload_bytes,
                       send_count, send_units,
                       send_hdr_per_rank, send_hdr_count, foreign_needed_out, &all_soa_gpu,
                       native_rc < 0 ? (long long) native_output.invalid_count : 0, native_output.invalid,
                       direct ? &direct_windows : nullptr, &direct_capacity_refused,
                       pinned_transport ? &pinned_device_aliases : nullptr);
    if(!direct_capacity_refused) {
        g_let_setup_split[0] += setup.payload_s;
        g_let_setup_split[1] += setup.metadata_s;
        if(ThisTask == 0) {
            g_let_meta_owner_s += setup.owner_s;
            if(setup.node.clusters) {
                ++g_let_node_builds;
                g_let_node_rx += setup.node_rx;
                g_let_node_cover_s += setup.node_cover_s;
                g_let_cover_host_s += setup.node_cover_s;
            }
            g_let_sparse_rx += setup.sparse_rx;
            g_let_sparse_full_rx += setup.full_rx;
            g_let_sparse_req_peers += setup.req_peers;
            g_let_sparse_tot_peers += setup.tot_peers;
            g_let_sparse_summary_overlap += setup.summary_overlap;
            for(int k = 0; k < 3; ++k) {
                g_let_meta_issue_s[k] += setup.issue_s[k];
                g_let_meta_wait_s[k] += setup.wait_s[k];
                g_let_meta_bytes[k] += setup.bytes[k];
                g_let_meta_overlap[k] += setup.overlap[k];
            }
        }
    }
    if(direct && exch_status == LET_OK && native_output.peers) {
        if(ThisTask == 0) {
            ++g_let_native_ok;
            g_let_native_select_s += native_output.select_s;
            g_let_native_encode_s += native_output.encode_s;
            g_let_native_open_tests += native_output.tests;
        }
        g_let_open_evals += native_output.tests;
    }
#ifdef _OPENMP
    if(par_dest && !split_all && native_rc >= 0 && !direct_capacity_refused)
    {
        try
        {
            g_last_send_count.assign(send_count, send_count + NTask);
            if(open_tests_this_build.size() == (size_t) NTask) {g_last_open_tests = open_tests_this_build;}
            else {g_last_open_tests.clear();}
            g_last_send_payload_bytes.assign(send_payload_bytes, send_payload_bytes + NTask);
        }
        catch(const std::bad_alloc &) {g_last_send_count.clear(); g_last_send_payload_bytes.clear();}
    }
#endif
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
    if(exch_status == LET_OK)
    {
        if(direct) {oth_b0_let_direct_streams(send_count, send_units, send_hdr_per_rank, send_hdr_count);}
        else {
            oth_b0_let_streams(send_per_rank, send_kinds_per_rank, send_payload_bytes, send_count, send_units,
                               send_hdr_per_rank, send_hdr_count);
        }
    }
#endif

#ifdef LET_GPU_VERIFY_BITWISE
    {
        const int local_verify[2] = {g_verify_w1_rc, native_rc};
        int min_verify[2] = {};
        int replay_peers = 0;
        MPI_Reduce(local_verify, min_verify, 2, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&native_output.replayed, &replay_peers, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
        {
            printf("LET_GPU_VERIFY_BITWISE: Wave1=%s(min_rc=%d)\n",
                   (min_verify[0] == 1) ? "PASS" : "FALLBACK", min_verify[0]);
            printf("LET_GPU_VERIFY_BITWISE: Wave61B=%s (min_rc=%d replay_peers=%d)\n",
                   min_verify[1] == 1 ? (replay_peers ? "PARTIAL" : "PASS") : min_verify[1] < 0 ? "FAIL" : "FALLBACK",
                   min_verify[1], replay_peers);
            fflush(stdout);
        }
    }
#endif

    /* Reclaim streaming buffers only after every MPI operation has completed.
     * Bound idle memory per rank and drop the cache on an allocation failure. */
    if(!native_peers || native_output.replayed)
    {
    const size_t large_send_cap = 1280ULL * 1024 * 1024;
    const size_t send_pool_cap = (NTask <= 8 && gizmo_tree_speculative_grow_fits(large_send_cap, 0))
                                 ? large_send_cap : (512ULL * 1024 * 1024);
    let_send_pool_bytes = 0;
    for(int r = 0; r < NTask; r++) {
        if(!let_send_pool.empty()) {
            auto &slot = let_send_pool[(size_t) r];
            if(slot.leased) {
                if(send_kinds_per_rank[r]) {slot.kinds = send_kinds_per_rank[r]; send_kinds_per_rank[r] = NULL;}
                if(send_per_rank[r]) {slot.payload = send_per_rank[r]; send_per_rank[r] = NULL;}
                slot.headers = send_hdr_per_rank[r]; send_hdr_per_rank[r] = NULL;
                slot.leased = false;
            }
            const size_t bytes = slot.bytes();
            if(g_let_pack_oom || (exch_status != LET_OK && exch_status != LET_OVERFLOW_RETRYABLE) ||
               bytes > send_pool_cap - let_send_pool_bytes) {slot.release();}
            else {let_send_pool_bytes += bytes;}
        }
        if(native_peers && !native_peers[r].replay) {continue;}
        if(send_kinds_per_rank[r]) free(send_kinds_per_rank[r]);
        if(send_per_rank[r]) free(send_per_rank[r]);
        if(send_hdr_per_rank[r]) free(send_hdr_per_rank[r]);
    }
    }
    if(native_lease != 0) {gpu_let_pack_native_release(native_lease);}
    gizmo_let_wire_reset();   /* end transient wire accounting (high-water kept) */
    if(g_pack_ctx_retained_bytes > 0) {gizmo_let_wire_grow((long long) g_pack_ctx_retained_bytes);}

    /* Cleanup (strict LIFO myfree order) */
    myfree(send_hdr_count);
    myfree(send_units);
    myfree(send_count);
    myfree(send_hdr_per_rank);
    myfree(send_payload_bytes);
    myfree(send_kinds_per_rank);
    myfree(send_per_rank);

    /* Worst-status wins: a send-buffer malloc failure (g_let_pack_oom) is not
     * fixable by a larger foreign arena, so it outranks a retryable overflow. */
    g_let_phase_t[2] = timediff(t_phase_xchg, my_second());
    if(direct_capacity_refused) {
        /* All device traffic has drained and no topleaf or foreign count has
         * been published. The staged exchange can reuse the same slots. */
        gpu_let_pack_native_trim_device_if_idle();
        pinned.release();
        setup.reset();
        return let_run_exchange_impl(foreign_needed_out, native_eligible, pinned_transport ? LetWindowAttempt::Reference : LetWindowAttempt::Pinned, refreshed);
    }
    if(g_let_pack_oom) return LET_PACK_OOM;
    if(native_rc < 0) return LET_UNPACK_INTERNAL;
#if !(defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE)
    if(exch_status == LET_OK && Numforeignnodes > 0 && !all_soa_gpu) {
        gpu_gravity_tree_prefetch_foreign_soa(0, Numforeignnodes);
        if(gizmo_controlled_stop_local_reason() != NULL) {exch_status = LET_UNPACK_INTERNAL;}
    }
#endif
    g_let_phase_t[2] = timediff(t_phase_xchg, my_second());   /* the foreign prefetch belongs to the install */
    return exch_status;
}

extern "C" let_exchange_status_t let_run_exchange(long long *foreign_needed_out, int native_eligible)
{
    let_invalidate_direct_refresh();
    particle_arena::wait_host_ready(
        particle_arena::fields(particle_arena::FG_STELLAR)
#if defined(SINK_PHOTONMOMENTUM) && !defined(SINK_FOLLOW_ACCRETED_ANGMOM)
        | particle_arena::fields(particle_arena::FG_GRAD)
#endif
        , "let_run_exchange");
    const bool refreshed = gpu_particles_arena_take_let_moment_refresh();
    return let_run_exchange_impl(foreign_needed_out, native_eligible, LetWindowAttempt::Preferred, refreshed);
}

int let_can_refresh_direct_ex(int npart, int live_nodes, long expected_gen, uint64_t active_bin_mask,
                              int *horizon_only_out, int *reason_out)
{
    if(horizon_only_out) {*horizon_only_out = 0;}
    if(reason_out) {*reason_out = 0;}
    if(NTask <= 1) {return 0;}
    if(!g_let_recv_refresh.valid || g_let_recv_refresh.generation != expected_gen) {
        if(reason_out) {*reason_out = 1;}
        return 0;
    }
    if(g_let_direct_rearrange_overflow || g_let_unverified_rearrange_epoch != 0ULL) {
        if(reason_out) {*reason_out = 2;}
        return 0;
    }
    if(g_let_recv_refresh.has_patches) {
        if(Numforeignnodes < (int) g_let_recv_refresh.foreign_needed) {
            if(reason_out) {*reason_out = 3;}
            return 0;
        }
    } else {
        if(Numforeignnodes != (int) g_let_recv_refresh.foreign_needed) {
            if(reason_out) {*reason_out = 3;}
            return 0;
        }
    }
    if(!gpu_let_refresh_direct_available(npart, live_nodes)) {
        if(reason_out) {*reason_out = 4;}
        return 0;
    }
    GizmoLetMpiWindows direct_windows = {};
    if(!gizmo_gpu_let_mpi_windows(&direct_windows)) {
        if(reason_out) {*reason_out = 5;}
        return 0;
    }
    if((active_bin_mask & ~g_let_recv_refresh.horizon_bin_mask) != 0ULL) {
        if(horizon_only_out) {*horizon_only_out = 1;}
        if(reason_out) {*reason_out = 6;}
        return 0;
    }
    return 1;
}

int let_can_refresh_direct(int npart, int live_nodes, long expected_gen, uint64_t active_bin_mask)
{
    return let_can_refresh_direct_ex(npart, live_nodes, expected_gen, active_bin_mask, NULL, NULL);
}

#ifdef KETJU_REGULARIZATION
static void let_ketju_invalidate_foreign_index(void);
#endif

int let_try_refresh_direct(long long *foreign_needed_out)
{
    if(foreign_needed_out) {*foreign_needed_out = 0;}
    if(NTask <= 1) {return 0;}
    particle_arena::wait_host_ready(
        particle_arena::fields(particle_arena::FG_STELLAR)
#if defined(SINK_PHOTONMOMENTUM) && !defined(SINK_FOLLOW_ACCRETED_ANGMOM)
        | particle_arena::fields(particle_arena::FG_GRAD)
#endif
        , "let_try_refresh_direct");
    (void) gpu_particles_arena_take_let_moment_refresh();

    GizmoLetMpiWindows direct_windows = {};
    GpuLetPackOutput native_output = {};
    int pack_ok = 0;
    if(g_let_recv_refresh.valid && gizmo_gpu_let_mpi_windows(&direct_windows)) {
        pack_ok = gpu_let_refresh_direct((integertime) All.Ti_Current, tree_lifetime_drift(),
                                         tree_lifetime_dti(), &native_output);
    }
    int all_ok = 0;
    MPI_Allreduce(&pack_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!all_ok) {
        if(native_output.lease != 0) {gpu_let_pack_native_release(native_output.lease);}
        return 0;
    }

    std::vector<int> send_cc((size_t) NTask, 0), recv_cc((size_t) NTask, 0);
    std::vector<const int *> send_chunks((size_t) NTask, nullptr);
    for(int r = 0; r < NTask; ++r) {
        send_cc[(size_t) r] = gpu_let_direct_chunks(r, &send_chunks[(size_t) r]);
    }
    MPI_Alltoall(send_cc.data(), 1, MPI_INT, recv_cc.data(), 1, MPI_INT, MPI_COMM_WORLD);

    const bool had_patches = g_let_recv_refresh.has_patches;
    bool capacity_refused = false;
    const let_exchange_status_t st = let_exchange_direct(
        direct_windows, nullptr, nullptr,
        g_let_recv_refresh.recv_header_counts.data(),
        g_let_recv_refresh.recv_records.data(),
        g_let_recv_refresh.slot_prefix.data(),
        g_let_recv_refresh.foreign_needed,
        capacity_refused,
        send_cc.data(), recv_cc.data(), send_chunks.data(),
        nullptr, /*refresh_same_gen=*/true,
        &g_let_recv_refresh.recv_headers_flat,
        &g_let_recv_refresh.recv_exit_links);
    if(native_output.lease != 0) {gpu_let_pack_native_release(native_output.lease);}
    if(st != LET_OK) {
        let_invalidate_direct_refresh();
        return capacity_refused ? 0 : -1;
    }
    if(had_patches) {
        /* let_exchange_direct(refresh_same_gen=true) overwrote every foreign slot in
         * [0..foreign_needed) (restoring any patched truncated foreign parents) and reset
         * Numforeignnodes = foreign_needed. Restore any patched foreign topleaves back to their
         * exact pre-patch pseudo nextnode so the caller's finalize_foreign_leaf() re-establishes
         * BITFLAG_SUBTREE_NOT_IMPORTED (or skips empty topleaves) cleanly. */
        int restore_failed = 0;
        const int n_restore = (int) (g_let_recv_refresh.patched_topleaf_links.size() / 2);
        if(n_restore > 0) {
            if(!gpu_let_direct_topleaves(g_let_recv_refresh.patched_topleaf_links.data(), n_restore,
                                         All.TreeNodeIndexBase, /*redirect=*/true)) {
                restore_failed = 1;
            } else {
                gpu_tree_note_nextnode_mutation_device();
                if(Nodes_base && !gpu_gravity_tree_host_aos_stale()) {
                    for(int j = 0; j < n_restore; ++j) {
                        const int no = g_let_recv_refresh.patched_topleaf_links[2ULL * (size_t) j];
                        const int orig_nn = g_let_recv_refresh.patched_topleaf_links[2ULL * (size_t) j + 1ULL];
                        Nodes[no].u.d.nextnode = orig_nn;
                    }
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &restore_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(restore_failed) {
            let_invalidate_direct_refresh();
            return -1;
        }
        g_patch_slot_ranges.clear();
        g_let_patch_deferred_kicks.clear();
        g_let_recv_refresh.patched_topleaf_links.clear();
        g_let_recv_refresh.has_patches = false;
#ifdef KETJU_REGULARIZATION
        let_ketju_invalidate_foreign_index();
#endif
    }
    let_clear_mass_dirty_after_direct_refresh();
    if(foreign_needed_out) {*foreign_needed_out = g_let_recv_refresh.foreign_needed;}
    return 1;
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
    if(!let_has_host_aos()) {
        if(gpu_let_finalize_device_topleaves()) {endrun(90000064);}
        return;
    }

    const long long pseudo_lo = (long long)All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes;
    const long long pseudo_hi = pseudo_lo + NTopleaves;
    int n_patched = 0;
    int first_bad_oor = INT_MAX, first_bad_unred = INT_MAX;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_patched) reduction(min:first_bad_oor,first_bad_unred) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NTopleaves))
#endif
    for(int t = 0; t < NTopleaves; t++)
    {
        if(DomainTask[t] == ThisTask) continue;          /* local topleaf */
        int no = DomainNodeIndex[t];
        if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes)
        {
            if(t < first_bad_oor) {first_bad_oor = t;}
            continue;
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
            if(t < first_bad_unred) {first_bad_unred = t;}
        }
    }
    if(first_bad_oor < INT_MAX)
    {
        const int t = first_bad_oor;
        printf("LET finalize FATAL: foreign topleaf t=%d owner=%d has out-of-range "
               "DomainNodeIndex=%d (local node range [%d,%d)).\n",
               t, DomainTask[t], DomainNodeIndex[t], All.TreeNodeIndexBase, All.TreeNodeIndexBase + MaxNodes);
        fflush(stdout); endrun(90000063);
    }
    if(first_bad_unred < INT_MAX)
    {
        const int t = first_bad_unred;
        const int no = DomainNodeIndex[t];
        const long long nn = Nodes[no].u.d.nextnode;
        printf("LET finalize FATAL: foreign topleaf t=%d owner_rank=%d node=%d still "
               "unredirected (nextnode=%d in pseudo range) and NOT provably empty: "
               "mass=%g N_part=%ld len=%g sibling=%d. The Locally Essential Tree failed "
               "to ship this subtree (rank=%d)\n",
               t, DomainTask[t], no, (int)nn, (double)Nodes[no].u.d.mass, Nodes[no].N_part,
               (double)Nodes[no].len, Nodes[no].u.d.sibling, ThisTask);
        fflush(stdout); endrun(90000064);
    }
    (void) n_patched;
}

/* ----------------------------------------------------------------------
 * Targeted on-demand LET patch for small shortfalls between rebuilds
 * ---------------------------------------------------------------------- */
static int let_foreign_sender_rank(int abs_idx)
{
    const int off = abs_idx - (All.TreeNodeIndexBase + MaxNodes);
    if(off < 0 || off >= Numforeignnodes) {return -1;}
    for(size_t k = 0; k < g_patch_slot_ranges.size(); k++)
    {
        if(off >= g_patch_slot_ranges[k].begin && off < g_patch_slot_ranges[k].end)
        {
            return g_patch_slot_ranges[k].sender;
        }
    }
    if(g_foreign_slot_prefix.size() == (size_t) NTask + 1 && off < g_foreign_slot_prefix[(size_t) NTask])
    {
        auto it = std::upper_bound(g_foreign_slot_prefix.begin(), g_foreign_slot_prefix.end(), off);
        if(it != g_foreign_slot_prefix.begin())
        {
            int r = (int)((it - g_foreign_slot_prefix.begin()) - 1);
            if(r >= 0 && r < NTask) {return r;}
        }
    }
    return -1;
}

struct LETPatchRequest {
    int foreign_no;
    int remote_id;
    int is_topleaf;
    int _pad;
};

struct LETPatchHeader {
    int foreign_no;
    int wire_offset;
    int count;
    int is_topleaf;
};

static int let_patch_emit_particle_wire(int p_idx, const struct DriftKickTableView &tables, std::vector<struct LETNodeWire> &out)
{
    if(P[p_idx].Ti_current > All.Ti_Current) {return 0;}
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
    const int pa_gravitates = (P[p_idx].GravitatingMass() > 0);
#endif
    moment_particle_src<MyFloat> src;
    let_fill_particle_src(p_idx, &src);
    if(P[p_idx].Ti_current < All.Ti_Current)
    {
        /* Predict particle position, velocity, and (for MFV/boundaries) mass at the walk
         * time using the exact read-only particle motion predictor without mutating P[]/CellP[]. */
        struct particle_motion_prediction motion(P, CellP, p_idx);
        predict_particle_motion(motion, All.Ti_Current, &tables);
        for(int k = 0; k < 3; k++) {src.pos[k] = motion.pos_[k]; src.vel[k] = motion.vel_[k];}
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
        src.mass = pa_gravitates ? motion.mass_ : 0.0;
#else
        src.mass = motion.mass_;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        src.dustmass = treecol_pixels_dust_mass(p_idx, motion.mass_, P, CellP);
#endif
    }
    struct LETNodeWire w;
    let_emit_particle_leaf_from_src(p_idx, &src, LET_WIRE_EXIT, &w);
    w.node.Ti_current = All.Ti_Current;
    out.push_back(w);
    return 1;
}

static int let_patch_emit_internal_child_from_record(int c, const struct NODE &nd, const struct extNODE &ex,
                                                     const struct DriftKickTableView &tables,
                                                     std::vector<struct LETNodeWire> &out,
                                                     unsigned int *decline_mask_out = nullptr)
{
    if(c < All.TreeNodeIndexBase || c >= All.TreeNodeIndexBase + MaxNodes) {return 0;}
    const bool patch_rearr_overflow = g_let_direct_rearrange_overflow || g_let_patch_mass_overflow || g_let_patch_slots_rearranged;
    if(g_let_moments_refreshed_since_export
       && (g_let_moments_refreshed_untracked || patch_rearr_overflow
           || g_let_rearranged_parents.count(c) != 0 || g_let_mass_dirty_ancestors.count(c) != 0))
    {
        if(decline_mask_out) {*decline_mask_out |= (1u << 5);}
        return 0;
    }
    if(!(nd.u.d.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)))
    {
        if(patch_rearr_overflow || g_let_moments_refreshed_untracked
           || g_let_rearranged_parents.count(c) != 0
           || (g_let_moments_refreshed_since_export && g_let_mass_dirty_ancestors.count(c) != 0))
        {
            if(decline_mask_out) {*decline_mask_out |= (1u << 5);}
            return 0;
        }
        const int p = nd.u.d.nextnode;
        if(p >= 0 && p < All.TreeParticleSlots && p != nd.u.d.sibling && Father[p] == c)
        {
            if(g_let_rearranged_slots.count(p) != 0 || g_let_mass_dirty_slots.count(p) != 0)
            {
                if(decline_mask_out) {*decline_mask_out |= (1u << 5);}
                return 0;
            }
            return let_patch_emit_particle_wire(p, tables, out);
        }
        return 0;
    }
    struct LETNodeWire w;
    memset(&w, 0, sizeof(w));
    w.remote_id = c;
    w.leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
    w.node = nd;
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(!(w.node.u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) &&
       NODE_TYPE_PRESENCE(w.node.u.d.bitflags) == (1u << 4)) {
        w.node.u.d.bitflags |= (1u << BITFLAG_PURE_TYPE4_NODE);
    }
#endif
    w.node.u.d.bitflags &= ~BITFLAG_TYPEPRESENT_MASK;
    w.extnode = ex;
    bool defer_kick_on_wire = false;
    if(w.node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED))
    {
        if(w.extnode.Ti_lastkicked != w.node.Ti_current) {
            if(decline_mask_out) {*decline_mask_out |= (1u << 9);}
            return 0;
        }
        if(w.node.Ti_current == All.Ti_Current) {
            int kick_conflicts_dt0 = 0;
#if defined(SINK_DYNFRICTION_FROMTREE) || defined(COMPUTE_JERK_IN_GRAVTREE) || defined(STELLAR_DILATION_LOCAL_FRAME)
            if(w.extnode.dp[0] != 0 || w.extnode.dp[1] != 0 || w.extnode.dp[2] != 0) {kick_conflicts_dt0 = 1;}
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
            if(w.node.sink_mass > 0 && (w.extnode.sink_dp[0] != 0 || w.extnode.sink_dp[1] != 0 || w.extnode.sink_dp[2] != 0)) {
                kick_conflicts_dt0 = 1;
            }
#elif defined(SINK_CALC_DISTANCES) && (defined(SPECIAL_POINT_WEIGHTED_MOTION) || defined(SINGLE_STAR_TIMESTEPPING) || defined(SPECIAL_POINT_MOTION))
            if(w.extnode.dp[0] != 0 || w.extnode.dp[1] != 0 || w.extnode.dp[2] != 0) {kick_conflicts_dt0 = 1;}
#endif
            if(kick_conflicts_dt0) {
                /* Preserve pre-kick vs/sink_vel on the wire for bit-identical dt_drift==0
                 * walks at All.Ti_Current; receiver strips BITFLAG_NODEHASBEENKICKED before
                 * install and folds dp/sink_dp on the first future tick ti > Ti_current. */
                defer_kick_on_wire = true;
            }
        }
        if(!defer_kick_on_wire) {
            const node_motion_in_arrays mnode = {&w.node, &w.extnode, 0};
            node_motion_fold_kick(mnode);
            w.node.u.d.bitflags &= ~(1u << BITFLAG_NODEHASBEENKICKED);
        }
    }
    if(!defer_kick_on_wire) {
        w.extnode.dp = Vec3<MyFloat>{0, 0, 0};
    }
    w.extnode.Flag = 0;
    w.node.u.d.sibling = LET_WIRE_EXIT;
    w.node.u.d.nextnode = LET_WIRE_EXIT;
    w.node.u.d.father = -1;
    out.push_back(w);
    return 1;
}

static int let_patch_emit_internal_child(int c, const struct DriftKickTableView &tables,
                                         std::vector<struct LETNodeWire> &out,
                                         unsigned int *decline_mask_out = nullptr)
{
    if(c < All.TreeNodeIndexBase || c >= All.TreeNodeIndexBase + MaxNodes) {return 0;}
    return let_patch_emit_internal_child_from_record(c, Nodes[c], Extnodes[c], tables, out, decline_mask_out);
}

static bool let_require_host_aos_scoped(const char *operation, bool need_local)
{
    int missing = 0;
    if(need_local) {
        if(!gizmo_gpu_is_host_backend() && gpu_gravity_tree_host_aos_stale()) {++g_let_host_fallbacks;}
        missing = (!gpu_gravity_tree_ensure_host_aos("let_fallback") || !let_has_host_aos()) ? 1 : 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(missing) {let_stop_missing_host_aos(operation);}
    return !missing;
}

extern "C" int let_patch_shortfalls(long long *nodes_added_global_out, long long *roots_patched_global_out)
{
    if(nodes_added_global_out) {*nodes_added_global_out = 0;}
    if(roots_patched_global_out) {*roots_patched_global_out = 0;}
    if(NTask <= 1) {return 0;}

    struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
    int local_ok = (MaxForeignNodes > 0 && mirror && mirror->center) ? 1 : 0;
    unsigned int decline_mask = 0u;

    std::vector<int> local_nodes_vec;
    int overflow = 0;
    int n_local = 0;
    try {
        local_nodes_vec.resize(GRAVITY_SHORTFALL_NODE_CAP);
        n_local = gravity_get_incomplete_import_nodes(local_nodes_vec.data(), GRAVITY_SHORTFALL_NODE_CAP, &overflow);
    } catch(const std::bad_alloc &) {
        local_ok = 0;
        decline_mask |= (1u << 10);
    }
    const int *local_nodes = local_nodes_vec.data();
    if(overflow) {local_ok = 0; decline_mask |= (1u << 0);}
    if(gravity_incomplete_import_count() > 0 && n_local == 0) {local_ok = 0; decline_mask |= (1u << 1);}

    /* Phase 1 (OTH-03 SoA-native): on GPU backends where local AoS is stale and/or foreign AoS
     * is lazy, inspect ONLY the <=GRAVITY_SHORTFALL_NODE_CAP shortfall slots from HBM mirror without materializing
     * whole-tree local or foreign host AoS. Always enter let_require_host_aos_scoped collectively
     * on every rank so collective order can never diverge across ranks with mixed AoS state. */
    const bool has_local_sf = (local_ok && n_local > 0);
    const bool gpu_backend  = !gizmo_gpu_is_host_backend();
    const bool local_stale  = (gpu_gravity_tree_host_aos_stale() != 0);
    const bool foreign_lazy = (let_foreign_aos_is_lazy() != 0);
    const bool phase1_soa   = gpu_backend && (local_stale || foreign_lazy);
    if(!let_require_host_aos_scoped("targeted shortfall repair", has_local_sf && !phase1_soa)) {
        gizmo_exit_bad_stop_if_requested("LET targeted shortfall repair");
        return 0;
    }
    if(has_local_sf && !phase1_soa && foreign_lazy && let_ensure_foreign_aos_materialized() != 0) {
        local_ok = 0; decline_mask |= (1u << 2);
    }
    if(gizmo_controlled_stop_local_reason()) {local_ok = 0; decline_mask |= (1u << 11);}

    std::vector<struct GpuLetPatchShortfallInfo> sf_info;
    std::unordered_map<int, int> shortfall_exit_to;
    std::unordered_map<int, int> shortfall_topleaf_orig_next;
    if(local_ok && has_local_sf && phase1_soa)
    {
        try
        {
            sf_info.resize((size_t) n_local);
        }
        catch(const std::bad_alloc &)
        {
            local_ok = 0;
            decline_mask |= (1u << 10);
        }
        if(local_ok && gpu_let_patch_inspect_shortfalls(local_nodes, n_local,
                                                        g_foreign_remote_ids_on_host ? 1 : 0,
                                                        sf_info.data()) != 0)
        {
            local_ok = 0;
            decline_mask |= (1u << 2);
        }
    }

    unsigned int r08_sub = 0u;
    unsigned int r20_sub = 0u;
    auto note_r20 = [&]() {
        if(g_let_moments_refreshed_untracked) {r20_sub |= (1u << 0);}
        if(g_let_patch_slots_rearranged)      {r20_sub |= (1u << 1);}
        if(g_let_direct_rearrange_overflow)   {r20_sub |= (1u << 2);}
        if(g_let_patch_mass_overflow)         {r20_sub |= (1u << 3);}
    };
    auto report_decline = [&](unsigned int local_mask) {
        if(local_mask & (1u << 5)) {note_r20();}
        unsigned int dbg_in[3] = {local_mask, r08_sub, r20_sub};
        unsigned int dbg_out[3] = {0u, 0u, 0u};
        MPI_Allreduce(dbg_in, dbg_out, 3, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
        static unsigned long long s_decline_prints = 0;
        if(ThisTask == 0 && dbg_out[0] != 0u) {
            ++s_decline_prints;
            if(s_decline_prints <= 10 || (s_decline_prints % 50) == 0) {
                printf("..let_patch_shortfalls declined #%llu (reason_mask=0x%x r08_sub=0x%x r20_sub=0x%x)\n",
                       s_decline_prints, dbg_out[0], dbg_out[1], dbg_out[2]);
                fflush(stdout);
            }
        }
    };

    std::vector<std::vector<struct LETPatchRequest>> req_by_sender;
    std::vector<int> req_scnt, req_rcnt, req_sdis, req_rdis;
    try
    {
        req_by_sender.resize((size_t) NTask);
        req_scnt.assign((size_t) NTask, 0);
        req_rcnt.assign((size_t) NTask, 0);
        req_sdis.assign((size_t) NTask, 0);
        req_rdis.assign((size_t) NTask, 0);
        if(local_ok)
        {
            const bool eff_local_stale  = (gpu_gravity_tree_host_aos_stale() != 0);
            const bool eff_foreign_lazy = (let_foreign_aos_is_lazy() != 0);
            for(int k = 0; k < n_local; k++)
            {
                const int no = local_nodes[k];
                if(no >= All.TreeNodeIndexBase + MaxNodes && no < All.TreeNodeIndexBase + MaxNodes + Numforeignnodes)
                {
                    const int foff = no - (All.TreeNodeIndexBase + MaxNodes);
                    int fl_tag = -1;
                    int rid = INT_MIN;
                    int sib = -1;
                    if(eff_foreign_lazy)
                    {
                        if(k >= (int) sf_info.size() || !sf_info[(size_t) k].valid) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 0); break;}
                        fl_tag = sf_info[(size_t) k].foreign_leaf_tag;
                        sib    = sf_info[(size_t) k].sibling;
                        rid    = g_foreign_remote_ids_on_host
                               ? ((foff < (int) g_foreign_remote_id.size()) ? g_foreign_remote_id[(size_t) foff] : INT_MIN)
                               : sf_info[(size_t) k].remote_id;
                    }
                    else
                    {
                        if(!ForeignLeafTag || !Nodes) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 0); break;}
                        fl_tag = ForeignLeafTag[foff];
                        sib    = Nodes[no].u.d.sibling;
                        rid    = (foff < (int) g_foreign_remote_id.size()) ? g_foreign_remote_id[(size_t) foff] : INT_MIN;
                    }
                    if(fl_tag != LET_LEAF_TAG_TRUNCATED_AGGREGATE) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 1); break;}
                    const int sender = let_foreign_sender_rank(no);
                    if(sender < 0 || sender >= NTask || sender == ThisTask) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 2); break;}
                    if(rid == INT_MIN) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 3); break;}
                    /* rid belongs to the sender's tree arena; the owning rank validates its upper bound
                     * against its own MaxNodes when fulfilling the request below. */
                    if(rid >= 0 && rid < All.TreeNodeIndexBase) {local_ok = 0; decline_mask |= (1u << 3); r08_sub |= (1u << 4); break;}
                    shortfall_exit_to[no] = sib;
                    struct LETPatchRequest req = {no, rid, 0, 0};
                    req_by_sender[(size_t) sender].push_back(req);
                }
                else if(no >= All.TreeNodeIndexBase && no < All.TreeNodeIndexBase + MaxNodes)
                {
                    unsigned int bf = 0u;
                    int sib = -1;
                    int orig_nn = -1;
                    if(eff_local_stale)
                    {
                        if(k >= (int) sf_info.size() || !sf_info[(size_t) k].valid) {local_ok = 0; decline_mask |= (1u << 4); break;}
                        bf      = sf_info[(size_t) k].bitflags;
                        sib     = sf_info[(size_t) k].sibling;
                        orig_nn = sf_info[(size_t) k].nextnode;
                    }
                    else
                    {
                        if(!Nodes) {local_ok = 0; decline_mask |= (1u << 4); break;}
                        bf      = Nodes[no].u.d.bitflags;
                        sib     = Nodes[no].u.d.sibling;
                        orig_nn = Nodes[no].u.d.nextnode;
                    }
                    if(!(bf & (1u << BITFLAG_SUBTREE_NOT_IMPORTED))) {local_ok = 0; decline_mask |= (1u << 4); break;}
                    /* O(1) node-to-topleaf lookup cached per treebuild generation (built lazily on first
                     * top-leaf shortfall so normal steps pay zero overhead). */
                    static long g_tl_lookup_gen = -1;
                    static std::vector<int> g_node_to_topleaf;
                    const long cur_gen = force_treebuild_generation();
                    if(g_tl_lookup_gen != cur_gen || (int) g_node_to_topleaf.size() < NTopnodes)
                    {
                        g_node_to_topleaf.assign((size_t)(NTopnodes > 0 ? NTopnodes : 1), -1);
                        for(int t = 0; t < NTopleaves; t++)
                        {
                            const int off = DomainNodeIndex[t] - All.TreeNodeIndexBase;
                            if(off >= 0 && off < NTopnodes) {g_node_to_topleaf[(size_t) off] = t;}
                        }
                        g_tl_lookup_gen = cur_gen;
                    }
                    const int off = no - All.TreeNodeIndexBase;
                    const int found_tl = (off >= 0 && off < (int) g_node_to_topleaf.size()) ? g_node_to_topleaf[(size_t) off] : -1;
                    if(found_tl < 0 || DomainTask[found_tl] < 0 || DomainTask[found_tl] >= NTask || DomainTask[found_tl] == ThisTask)
                    {
                        local_ok = 0; decline_mask |= (1u << 4); break;
                    }
                    shortfall_exit_to[no] = sib;
                    shortfall_topleaf_orig_next[no] = orig_nn;
                    struct LETPatchRequest req = {no, found_tl, 1, 0};
                    req_by_sender[(size_t) DomainTask[found_tl]].push_back(req);
                }
                else
                {
                    local_ok = 0; decline_mask |= (1u << 4); break;
                }
            }
        }
    }
    catch(const std::bad_alloc &)
    {
        local_ok = 0;
        decline_mask |= (1u << 10);
    }

    int global_ok = 0;
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!global_ok) {report_decline(decline_mask); return 0;}

    /* Exchange patch request counts */
    int req_stot = 0, req_rtot = 0;
    for(int r = 0; r < NTask; r++) {req_scnt[(size_t) r] = (int) req_by_sender[(size_t) r].size(); req_sdis[(size_t) r] = req_stot; req_stot += req_scnt[(size_t) r];}
    MPI_Alltoall(req_scnt.data(), 1, MPI_INT, req_rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int r = 0; r < NTask; r++) {req_rdis[(size_t) r] = req_rtot; req_rtot += req_rcnt[(size_t) r];}

    /* Phase 2 collective check: sender ranks with canonical device mirror gather ONLY the
     * requested parents and their direct internal children from HBM SoA (zero whole-tree AoS
     * materialization). Collective is still entered unconditionally on every rank. */
    const bool sender_local_stale = (gpu_gravity_tree_host_aos_stale() != 0);
    const bool sender_soa = (req_rtot > 0) && sender_local_stale && gpu_backend && (gpu_gravity_tree_mirror_canonical() != 0);
    if(!let_require_host_aos_scoped("targeted shortfall repair sender",
                                    req_rtot > 0 && !sender_soa && (sender_local_stale || !let_has_host_aos()))) {
        gizmo_exit_bad_stop_if_requested("LET targeted shortfall repair");
        return 0;
    }

    /* Pre-allocate request exchange buffers and reply containers before collective Alltoallv. */
    std::vector<struct LETPatchRequest> req_sbuf, req_rbuf;
    std::vector<std::vector<struct LETNodeWire>> reply_wires;
    std::vector<std::vector<struct LETPatchHeader>> reply_hdrs;
    std::vector<int> w_scnt, w_rcnt, w_sdis, w_rdis;
    std::vector<int> h_scnt, h_rcnt, h_sdis, h_rdis, reply_count_pairs;
    std::vector<MPI_Request> req_p2p_reqs;
    int req_buf_ok = 1;
    const uint64_t req_nreqs = gizmo_mpi_alltoallv_p2p_req_count(
        req_scnt.data(), req_rcnt.data(), sizeof(struct LETPatchRequest), MPI_COMM_WORLD);
    if(req_nreqs > (uint64_t) INT_MAX) {req_buf_ok = 0;}
    if(req_buf_ok)
    {
        try
        {
            req_sbuf.resize((size_t)(req_stot > 0 ? req_stot : 1));
            req_rbuf.resize((size_t)(req_rtot > 0 ? req_rtot : 1));
            req_p2p_reqs.resize((size_t) req_nreqs);
            reply_wires.resize((size_t) NTask);
            reply_hdrs.resize((size_t) NTask);
            w_scnt.assign((size_t) NTask, 0); w_rcnt.assign((size_t) NTask, 0);
            w_sdis.assign((size_t) NTask, 0); w_rdis.assign((size_t) NTask, 0);
            h_scnt.assign((size_t) NTask, 0); h_rcnt.assign((size_t) NTask, 0);
            h_sdis.assign((size_t) NTask, 0); h_rdis.assign((size_t) NTask, 0);
            reply_count_pairs.resize((size_t) 4 * NTask);
        }
        catch(const std::bad_alloc &)
        {
            req_buf_ok = 0;
        }
    }
    MPI_Allreduce(&req_buf_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!global_ok) {return 0;}

    for(int r = 0; r < NTask; r++)
    {
        if(req_scnt[(size_t) r] > 0)
        {
            memcpy(&req_sbuf[(size_t) req_sdis[(size_t) r]], req_by_sender[(size_t) r].data(),
                   (size_t) req_scnt[(size_t) r] * sizeof(struct LETPatchRequest));
        }
    }
    gizmo_mpi_alltoallv_p2p_with_reqs(req_sbuf.data(), req_scnt.data(), req_sdis.data(),
                                      req_rbuf.data(), req_rcnt.data(), req_rdis.data(),
                                      sizeof(struct LETPatchRequest), MPI_COMM_WORLD,
                                      req_p2p_reqs.data(), req_p2p_reqs.size());

    /* Fulfill each incoming request on the owning rank */
    const struct DriftKickTableView patch_tables = drift_kick_table_view_host();
    const int max_wires_per_sender = 8192;
    int sender_ok = 1;
    int sender_total_wires = 0;
    try
    {
        std::unordered_map<int, struct GpuLetPatchParentInfo> soa_parents;
        std::unordered_map<int, std::pair<struct NODE, struct extNODE>> soa_children;
        if(sender_soa && req_rtot > 0)
        {
            std::vector<int> parent_nos;
            std::unordered_set<int> parent_seen;
            parent_nos.reserve((size_t) req_rtot);
            const bool patch_rearr_overflow = g_let_direct_rearrange_overflow || g_let_patch_mass_overflow || g_let_patch_slots_rearranged;
            for(int q = 0; q < req_rtot && sender_ok; q++)
            {
                const struct LETPatchRequest &req = req_rbuf[(size_t) q];
                if(g_let_moments_refreshed_untracked
                   || (g_let_moments_refreshed_since_export && patch_rearr_overflow))
                {
                    sender_ok = 0; decline_mask |= (1u << 5); break;
                }
                int pno = -1;
                if(!req.is_topleaf && req.remote_id < 0)
                {
#if TREE_LEAF_BUCKET_SIZE > 1
                    const int head = -1 - req.remote_id;
                    if(patch_rearr_overflow || g_let_rearranged_slots.count(head) != 0)
                    {
                        sender_ok = 0; decline_mask |= (1u << 5); break;
                    }
                    if(head < 0 || head >= All.TreeParticleSlots) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    pno = Father[head];
#else
                    sender_ok = 0; decline_mask |= (1u << 6); break;
#endif
                }
                else
                {
                    pno = req.is_topleaf
                        ? ((req.remote_id >= 0 && req.remote_id < NTopleaves) ? DomainNodeIndex[req.remote_id] : -1)
                        : req.remote_id;
                }
                if(pno < All.TreeNodeIndexBase || pno >= All.TreeNodeIndexBase + Numnodestree)
                {
                    sender_ok = 0; decline_mask |= (1u << 6); break;
                }
                if(g_let_moments_refreshed_since_export
                   && (g_let_rearranged_parents.count(pno) != 0 || g_let_mass_dirty_ancestors.count(pno) != 0))
                {
                    sender_ok = 0; decline_mask |= (1u << 5); break;
                }
                if(parent_seen.insert(pno).second) {parent_nos.push_back(pno);}
            }
            if(sender_ok && !parent_nos.empty())
            {
                std::vector<struct GpuLetPatchParentInfo> pinfo(parent_nos.size());
                if(gpu_let_patch_gather_parents(parent_nos.data(), (int) parent_nos.size(), pinfo.data()) != 0)
                {
                    sender_ok = 0; decline_mask |= (1u << 2);
                }
                else
                {
                    std::vector<int> child_nos;
                    std::unordered_set<int> child_seen;
                    for(size_t i = 0; i < parent_nos.size(); i++)
                    {
                        if(!pinfo[i].valid) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                        soa_parents[parent_nos[i]] = pinfo[i];
                        for(int s = 0; s < 8; s++)
                        {
                            const int c = pinfo[i].suns[s];
                            if(c >= All.TreeNodeIndexBase && c < All.TreeNodeIndexBase + Numnodestree)
                            {
                                if(child_seen.insert(c).second) {child_nos.push_back(c);}
                            }
                        }
                    }
                    if(sender_ok && !child_nos.empty())
                    {
                        std::vector<struct NODE> c_nodes(child_nos.size());
                        std::vector<struct extNODE> c_ext(child_nos.size());
                        std::vector<int> c_valid(child_nos.size(), 0);
                        if(gpu_let_patch_gather_nodes(child_nos.data(), (int) child_nos.size(),
                                                      c_nodes.data(), c_ext.data(), c_valid.data()) != 0)
                        {
                            sender_ok = 0; decline_mask |= (1u << 2);
                        }
                        else
                        {
                            for(size_t i = 0; i < child_nos.size(); i++)
                            {
                                if(c_valid[i]) {soa_children[child_nos[i]] = {c_nodes[i], c_ext[i]};}
                            }
                        }
                    }
                }
            }
        }

        const bool patch_rearr_overflow = g_let_direct_rearrange_overflow || g_let_patch_mass_overflow || g_let_patch_slots_rearranged;
        for(int r = 0; r < NTask && sender_ok; r++)
        {
            for(int q = 0; q < req_rcnt[(size_t) r] && sender_ok; q++)
            {
                if(g_let_moments_refreshed_untracked
                   || (g_let_moments_refreshed_since_export && patch_rearr_overflow))
                {
                    sender_ok = 0; decline_mask |= (1u << 5); break;
                }
                const struct LETPatchRequest &req = req_rbuf[(size_t)(req_rdis[(size_t) r] + q)];
                auto &wvec = reply_wires[(size_t) r];
                const int base_off = (int) wvec.size();
                std::vector<struct LETNodeWire> sub;

                if(!req.is_topleaf && req.remote_id < 0)
                {
#if TREE_LEAF_BUCKET_SIZE > 1
                    /* Reject cached particle-head bucket ids only if this head slot or its parent
                     * node was touched by a slot rearrangement (MAINTAIN_TREE_IN_REARRANGE) after
                     * this LET was exported (or if the dirty set overflowed). */
                    const int head = -1 - req.remote_id;
                    if(patch_rearr_overflow || g_let_rearranged_slots.count(head) != 0)
                    {
                        sender_ok = 0; decline_mask |= (1u << 5); break;
                    }
                    if(head < 0 || head >= All.TreeParticleSlots) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    const int parent = Father[head];
                    if(parent < All.TreeNodeIndexBase || parent >= All.TreeNodeIndexBase + MaxNodes) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    if(g_let_rearranged_parents.count(parent) != 0)
                    {
                        sender_ok = 0; decline_mask |= (1u << 5); break;
                    }
                    int slot = -1, boundary = -1;
                    int member_idx[LET_BUCKET_MAX_REFIT_MEMBERS];
                    int nm = 0;
                    if(sender_soa)
                    {
                        auto pit = soa_parents.find(parent);
                        if(pit == soa_parents.end()) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                        nm = let_bucket_members_from_suns(pit->second.suns, head, pit->second.sibling, &slot, &boundary, member_idx);
                    }
                    else
                    {
                        nm = let_bucket_members(parent, head, Nodes[parent].u.d.sibling, &slot, &boundary, member_idx);
                    }
                    if(nm < 1 || sender_total_wires + nm > max_wires_per_sender) {sender_ok = 0; decline_mask |= (1u << 8); break;}
                    for(int m = 0; m < nm; m++) {
                        const int mp = member_idx[m];
                        if(g_let_rearranged_slots.count(mp) != 0 || g_let_mass_dirty_slots.count(mp) != 0) {
                            sender_ok = 0; decline_mask |= (1u << 5); break;
                        }
                        if(!let_patch_emit_particle_wire(mp, patch_tables, sub)) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    }
#else
                    sender_ok = 0; decline_mask |= (1u << 6); break;
#endif
                }
                else
                {
                    const int no = req.is_topleaf
                        ? ((req.remote_id >= 0 && req.remote_id < NTopleaves) ? DomainNodeIndex[req.remote_id] : -1)
                        : req.remote_id;
                    if(no < All.TreeNodeIndexBase || no >= All.TreeNodeIndexBase + MaxNodes) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    if(g_let_moments_refreshed_since_export
                       && (g_let_rearranged_parents.count(no) != 0 || g_let_mass_dirty_ancestors.count(no) != 0))
                    {
                        sender_ok = 0; decline_mask |= (1u << 5); break;
                    }
                    const struct GpuLetPatchParentInfo *pinfo_ptr = nullptr;
                    int sib_term = -1, child = -1;
                    if(sender_soa)
                    {
                        auto pit = soa_parents.find(no);
                        if(pit == soa_parents.end()) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                        pinfo_ptr = &pit->second;
                        sib_term = pinfo_ptr->sibling;
                        child = pinfo_ptr->nextnode;
                    }
                    else
                    {
                        sib_term = Nodes[no].u.d.sibling;
                        child = Nodes[no].u.d.nextnode;
                    }
                    if(child < 0 || child == sib_term) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                    int miss_gathers = 0;
                    while(child != sib_term && child >= 0)
                    {
                        if(child < All.TreeParticleSlots)
                        {
                            if(patch_rearr_overflow || g_let_rearranged_parents.count(no) != 0)
                            {
                                sender_ok = 0; decline_mask |= (1u << 5); break;
                            }
#if TREE_LEAF_BUCKET_SIZE > 1
                            int slot = -1, boundary = -1;
                            int member_idx[LET_BUCKET_MAX_REFIT_MEMBERS];
                            const int nm = sender_soa
                                ? let_bucket_members_from_suns(pinfo_ptr->suns, child, sib_term, &slot, &boundary, member_idx)
                                : let_bucket_members(no, child, sib_term, &slot, &boundary, member_idx);
                            if(nm < 0) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                            if(nm >= 2)
                            {
                                if(sender_total_wires + (int) sub.size() + nm > max_wires_per_sender) {sender_ok = 0; decline_mask |= (1u << 8); break;}
                                for(int m = 0; m < nm; m++) {
                                    const int mp = member_idx[m];
                                    if(g_let_rearranged_slots.count(mp) != 0 || g_let_mass_dirty_slots.count(mp) != 0) {
                                        sender_ok = 0; decline_mask |= (1u << 5); break;
                                    }
                                    if(!let_patch_emit_particle_wire(mp, patch_tables, sub)) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                                }
                                if(!sender_ok) {break;}
                                child = boundary;
                                continue;
                            }
#endif
                            if(g_let_rearranged_slots.count(child) != 0 || g_let_mass_dirty_slots.count(child) != 0) {
                                sender_ok = 0; decline_mask |= (1u << 5); break;
                            }
                            if(!let_patch_emit_particle_wire(child, patch_tables, sub)) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                            child = Nextnode[child];
                        }
                        else if(child >= All.TreeNodeIndexBase && child < All.TreeNodeIndexBase + MaxNodes)
                        {
                            if(sender_soa)
                            {
                                auto cit = soa_children.find(child);
                                if(cit == soa_children.end())
                                {
                                    if(++miss_gathers > 64) {sender_ok = 0; decline_mask |= (1u << 6); break;}
                                    struct NODE tmp_nd;
                                    struct extNODE tmp_ex;
                                    int tmp_ok = 0;
                                    if(gpu_let_patch_gather_nodes(&child, 1, &tmp_nd, &tmp_ex, &tmp_ok) != 0 || !tmp_ok)
                                    {
                                        sender_ok = 0; decline_mask |= (1u << 6); break;
                                    }
                                    cit = soa_children.emplace(child, std::make_pair(tmp_nd, tmp_ex)).first;
                                }
                                unsigned int child_mask = 0;
                                if(!let_patch_emit_internal_child_from_record(child, cit->second.first, cit->second.second, patch_tables, sub, &child_mask))
                                {
                                    sender_ok = 0; decline_mask |= (child_mask ? child_mask : (1u << 6)); break;
                                }
                                child = cit->second.first.u.d.sibling;
                            }
                            else
                            {
                                unsigned int child_mask = 0;
                                if(!let_patch_emit_internal_child(child, patch_tables, sub, &child_mask))
                                {
                                    sender_ok = 0; decline_mask |= (child_mask ? child_mask : (1u << 6)); break;
                                }
                                child = Nodes[child].u.d.sibling;
                            }
                        }
                        else
                        {
                            /* Pseudo or foreign child: cannot patch cleanly; fall back to full rebuild */
                            sender_ok = 0; decline_mask |= (1u << 7); break;
                        }
                        if(sender_total_wires + (int) sub.size() > max_wires_per_sender) {sender_ok = 0; decline_mask |= (1u << 8); break;}
                    }
                }

                if(!sender_ok || sub.empty()) {sender_ok = 0; break;}
                /* Chain direct children in relative wire indices [0 .. count-1], last exits with LET_WIRE_EXIT */
                const int nsub = (int) sub.size();
                for(int k = 0; k < nsub; k++)
                {
                    const int next_sib = (k + 1 < nsub) ? (k + 1) : LET_WIRE_EXIT;
                    sub[(size_t) k].node.u.d.sibling = next_sib;
                    sub[(size_t) k].node.u.d.nextnode = next_sib;
                    wvec.push_back(sub[(size_t) k]);
                }
                sender_total_wires += nsub;
                struct LETPatchHeader hdr = {req.foreign_no, base_off, nsub, req.is_topleaf};
                reply_hdrs[(size_t) r].push_back(hdr);
            }
        }
    }
    catch(const std::bad_alloc &)
    {
        sender_ok = 0;
    }

    MPI_Allreduce(&sender_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!global_ok) {report_decline(decline_mask); return 0;}
    if(sender_total_wires > 0) {gpu_particles_arena_invalidate();}

    /* Exchange reply counts (wires + headers), verify foreign headroom and pre-allocate all
     * transport + install-time storage collectively before mutating any tree link. */
    int w_stot = 0, w_rtot = 0, h_stot = 0, h_rtot = 0;
    for(int r = 0; r < NTask; r++)
    {
        w_scnt[(size_t) r] = (int) reply_wires[(size_t) r].size(); w_sdis[(size_t) r] = w_stot; w_stot += w_scnt[(size_t) r];
        h_scnt[(size_t) r] = (int) reply_hdrs[(size_t) r].size();  h_sdis[(size_t) r] = h_stot; h_stot += h_scnt[(size_t) r];
    }
    int *reply_recv = reply_count_pairs.data() + (size_t) 2 * NTask;
    for(int r = 0; r < NTask; r++)
    {
        reply_count_pairs[2 * r] = w_scnt[r];
        reply_count_pairs[2 * r + 1] = h_scnt[r];
    }
    MPI_Alltoall(reply_count_pairs.data(), 2, MPI_INT, reply_recv, 2, MPI_INT, MPI_COMM_WORLD);
    OTH_B0_SAVED(1);
    int recv_nonempty_senders = 0;
    for(int r = 0; r < NTask; r++)
    {
        w_rcnt[r] = reply_recv[2 * r];
        h_rcnt[r] = reply_recv[2 * r + 1];
        w_rdis[(size_t) r] = w_rtot; w_rtot += w_rcnt[(size_t) r];
        h_rdis[(size_t) r] = h_rtot; h_rtot += h_rcnt[(size_t) r];
        if(w_rcnt[(size_t) r] > 0 && h_rcnt[(size_t) r] > 0) {recv_nonempty_senders++;}
    }

    const bool post_foreign_lazy = (let_foreign_aos_is_lazy() != 0);
    const bool post_local_stale  = (gpu_gravity_tree_host_aos_stale() != 0);
    const bool use_gpu_install   = (w_rtot > 0 && gpu_backend);
    struct PatchPoolReserveGuard {
        bool held = false;
        ~PatchPoolReserveGuard() {if(held) {gpu_let_patch_install_end_reserve();}}
    } patch_pool_guard;

    int room_ok = 1;
    if(w_rtot > 0)
    {
        const long long post_foreign = (long long) Numforeignnodes + (long long) w_rtot;
        if(!post_foreign_lazy)
        {
            if(post_foreign <= (long long) AllocatedForeignNodes
               && post_foreign > (long long) force_tree_host_foreign_slots())
            {
                if(force_tree_ensure_host_foreign_backing((int) post_foreign) != 0) {room_ok = 0;}
            }
            if(room_ok)
            {
                room_ok = (Nodes_base && Extnodes_base && ForeignLeafTag && mirror->foreign_leaf_tag
                           && post_foreign <= (long long) force_tree_host_foreign_slots()
                           && post_foreign <= (long long) AllocatedForeignNodes
                           && (long long) MaxNodes + post_foreign <= (long long) gpu_gravity_tree_capacity()
                           && post_foreign <= (long long) mirror->foreign_leaf_cap) ? 1 : 0;
            }
        }
        else
        {
            room_ok = (mirror->foreign_leaf_tag
                       && post_foreign <= (long long) AllocatedForeignNodes
                       && (long long) MaxNodes + post_foreign <= (long long) gpu_gravity_tree_capacity()
                       && post_foreign <= (long long) mirror->foreign_leaf_cap) ? 1 : 0;
            if(room_ok && !g_foreign_remote_ids_on_host && post_foreign > (long long) gpu_let_soa_async_remote_id_cap())
            {
                room_ok = 0;
            }
        }
#ifdef LET_FOREIGN_LEAF_IDS
        if(!ForeignLeafID || Numforeignnodes + w_rtot > ForeignLeafIDCap) {room_ok = 0;}
#endif
        if(room_ok && use_gpu_install)
        {
            if(gpu_let_patch_install_supported() && gpu_let_patch_install_begin_reserve(w_rtot, h_rtot)) {patch_pool_guard.held = true;}
            else {room_ok = 0;}
        }
        if(!room_ok) {decline_mask |= (1u << 12);}
    }
    std::vector<struct LETNodeWire> w_sbuf, w_rbuf;
    std::vector<struct LETPatchHeader> h_sbuf, h_rbuf;
    std::vector<MPI_Request> reply_p2p_reqs;
    std::vector<int> gpu_wire_abs_idx;
    std::vector<struct LETNodeWire> gpu_wire_recs;
    std::vector<struct GpuLetPatchParentOp> gpu_parent_ops;
    if(room_ok)
    {
        const uint64_t w_nreqs = gizmo_mpi_alltoallv_p2p_req_count(
            w_scnt.data(), w_rcnt.data(), sizeof(struct LETNodeWire), MPI_COMM_WORLD);
        const uint64_t h_nreqs = gizmo_mpi_alltoallv_p2p_req_count(
            h_scnt.data(), h_rcnt.data(), sizeof(struct LETPatchHeader), MPI_COMM_WORLD);
        const uint64_t max_nreqs = (w_nreqs > h_nreqs) ? w_nreqs : h_nreqs;
        if(max_nreqs > (uint64_t) INT_MAX)
        {
            room_ok = 0;
        }
        else
        {
            try
            {
                w_sbuf.resize((size_t)(w_stot > 0 ? w_stot : 1));
                w_rbuf.resize((size_t)(w_rtot > 0 ? w_rtot : 1));
                h_sbuf.resize((size_t)(h_stot > 0 ? h_stot : 1));
                h_rbuf.resize((size_t)(h_rtot > 0 ? h_rtot : 1));
                reply_p2p_reqs.resize((size_t) max_nreqs);
                g_patch_slot_ranges.reserve(g_patch_slot_ranges.size() + (size_t) recv_nonempty_senders);
                g_let_patch_deferred_kicks.reserve(g_let_patch_deferred_kicks.size() + (size_t) w_rtot);
                const size_t needed_ids = size_t(Numforeignnodes) + (size_t) w_rtot;
                if(g_foreign_remote_id.size() < needed_ids) {g_foreign_remote_id.resize(needed_ids, INT_MIN);}
                if(use_gpu_install)
                {
                    gpu_wire_abs_idx.reserve((size_t) w_rtot);
                    gpu_wire_recs.reserve((size_t) w_rtot);
                    gpu_parent_ops.reserve((size_t) h_rtot);
                }
            }
            catch(const std::bad_alloc &)
            {
                room_ok = 0;
            }
        }
    }
    MPI_Allreduce(&room_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!global_ok) {report_decline(decline_mask); return 0;}

    /* Exchange reply headers and wire payloads (no allocations below this line). */
    for(int r = 0; r < NTask; r++)
    {
        if(w_scnt[(size_t) r] > 0)
        {
            memcpy(&w_sbuf[(size_t) w_sdis[(size_t) r]], reply_wires[(size_t) r].data(),
                   (size_t) w_scnt[(size_t) r] * sizeof(struct LETNodeWire));
        }
        if(h_scnt[(size_t) r] > 0)
        {
            memcpy(&h_sbuf[(size_t) h_sdis[(size_t) r]], reply_hdrs[(size_t) r].data(),
                   (size_t) h_scnt[(size_t) r] * sizeof(struct LETPatchHeader));
        }
    }
    gizmo_mpi_alltoallv_p2p_with_reqs(w_sbuf.data(), w_scnt.data(), w_sdis.data(),
                                      w_rbuf.data(), w_rcnt.data(), w_rdis.data(),
                                      sizeof(struct LETNodeWire), MPI_COMM_WORLD,
                                      reply_p2p_reqs.data(), reply_p2p_reqs.size());
    gizmo_mpi_alltoallv_p2p_with_reqs(h_sbuf.data(), h_scnt.data(), h_sdis.data(),
                                      h_rbuf.data(), h_rcnt.data(), h_rdis.data(),
                                      sizeof(struct LETPatchHeader), MPI_COMM_WORLD,
                                      reply_p2p_reqs.data(), reply_p2p_reqs.size());

    /* Install patched children in place into existing foreign headroom.
     * On GPU backends, write HBM mirror (and device remote_ids when canonical) via one batched
     * GPU kernel; sync host AoS / remote_ids only for ranges currently materialized on host. */
    let_install_sink host_only_sink = {use_gpu_install ? NULL : mirror};
    const int foreign_base = All.TreeNodeIndexBase + MaxNodes;
    const long long pseudo_lo = (long long) All.TreeNodeIndexBase + MaxNodes + MaxForeignNodes;
    const long long pseudo_hi = pseudo_lo + NTopleaves;
    long long keep_refresh_bad = 0;
    for(int r = 0; r < NTask; r++)
    {
        const int rwc = w_rcnt[(size_t) r];
        const int rhc = h_rcnt[(size_t) r];
        if(rwc == 0 || rhc == 0) {continue;}
        const int slot_start_off = Numforeignnodes;
        const int sender_slot_base = foreign_base + slot_start_off;
        for(int hh = 0; hh < rhc; hh++)
        {
            const struct LETPatchHeader &h = h_rbuf[(size_t)(h_rdis[(size_t) r] + hh)];
            auto exit_it = shortfall_exit_to.find(h.foreign_no);
            if(exit_it == shortfall_exit_to.end())
            {
                gizmo_fatal_hard_exit_reviewed(7713, "let_patch_shortfalls: reply header target missing from local shortfall table",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            const int exit_to = exit_it->second;
            const int sub_base = sender_slot_base + h.wire_offset;
            for(int k = 0; k < h.count; k++)
            {
                struct LETNodeWire rec = w_rbuf[(size_t)(w_rdis[(size_t) r] + h.wire_offset + k)];
                rec.node.u.d.sibling  = (rec.node.u.d.sibling  == LET_WIRE_EXIT) ? exit_to : (sub_base + rec.node.u.d.sibling);
                rec.node.u.d.nextnode = (rec.node.u.d.nextnode == LET_WIRE_EXIT) ? exit_to : (sub_base + rec.node.u.d.nextnode);
                const int abs_idx = sub_base + k;
                const int fslot = abs_idx - foreign_base;
                if(rec.node.u.d.bitflags & (1u << BITFLAG_NODEHASBEENKICKED))
                {
                    struct GpuLetPatchDeferredKick dk;
                    memset(&dk, 0, sizeof(dk));
                    dk.abs_idx = abs_idx;
                    dk.ti_kick = rec.node.Ti_current;
                    for(int j = 0; j < 3; ++j) {dk.dp[j] = rec.extnode.dp[j];}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                    for(int j = 0; j < 3; ++j) {dk.rt_dp[j] = rec.extnode.rt_source_lum_dp[j];}
                    rec.extnode.rt_source_lum_dp = Vec3<MyDouble>{0, 0, 0};
#endif
#ifdef DM_SCALARFIELD_SCREENING
                    for(int j = 0; j < 3; ++j) {dk.dp_dm[j] = rec.extnode.dp_dm[j];}
                    rec.extnode.dp_dm = Vec3<MyDouble>{0, 0, 0};
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                    for(int j = 0; j < 3; ++j) {dk.sink_dp[j] = rec.extnode.sink_dp[j];}
                    rec.extnode.sink_dp = Vec3<MyDouble>{0, 0, 0};
#endif
                    g_let_patch_deferred_kicks.push_back(dk);
                    rec.node.u.d.bitflags &= ~(1u << BITFLAG_NODEHASBEENKICKED);
                    rec.extnode.dp = Vec3<MyFloat>{0, 0, 0};
                }
                if(use_gpu_install)
                {
                    gpu_wire_abs_idx.push_back(abs_idx);
                    gpu_wire_recs.push_back(rec);
                }
                if(!post_foreign_lazy)
                {
                    host_only_sink.put(abs_idx, rec);
                }
                else
                {
                    if(g_foreign_remote_ids_on_host && fslot >= 0 && fslot < (int) g_foreign_remote_id.size())
                    {
                        g_foreign_remote_id[(size_t) fslot] = rec.remote_id;
                    }
#ifdef LET_FOREIGN_LEAF_IDS
                    if(ForeignLeafID && fslot >= 0 && fslot < ForeignLeafIDCap)
                    {
                        ForeignLeafID[fslot] = rec.leaf_id;
                    }
#endif
                }
            }
            if(use_gpu_install)
            {
                gpu_parent_ops.push_back({h.foreign_no, sub_base, h.is_topleaf});
            }
            else
            {
                gpu_set_soa_nextnode(h.foreign_no, sub_base);
                if(h.is_topleaf)
                {
                    const unsigned int new_bf = Nodes[h.foreign_no].u.d.bitflags & ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
                    gpu_set_soa_bitflags(h.foreign_no, new_bf);
                }
                else
                {
                    gpu_set_soa_foreign_leaf_tag(h.foreign_no, LET_LEAF_TAG_NODE);
                }
            }
            if(h.is_topleaf)
            {
                if(g_let_recv_refresh.valid && !keep_refresh_bad)
                {
                    auto orig_it = shortfall_topleaf_orig_next.find(h.foreign_no);
                    if(orig_it == shortfall_topleaf_orig_next.end()
                       || (long long) orig_it->second < pseudo_lo || (long long) orig_it->second >= pseudo_hi)
                    {
                        keep_refresh_bad = 1;
                    }
                    else
                    {
                        bool seen = false;
                        for(size_t j = 0; j + 1 < g_let_recv_refresh.patched_topleaf_links.size(); j += 2)
                        {
                            if(g_let_recv_refresh.patched_topleaf_links[j] == h.foreign_no) {seen = true; break;}
                        }
                        if(!seen)
                        {
                            try
                            {
                                g_let_recv_refresh.patched_topleaf_links.push_back(h.foreign_no);
                                g_let_recv_refresh.patched_topleaf_links.push_back(orig_it->second);
                            }
                            catch(const std::bad_alloc &)
                            {
                                keep_refresh_bad = 1;
                            }
                        }
                    }
                }
                if(!post_local_stale)
                {
                    Nodes[h.foreign_no].u.d.nextnode = sub_base;
                    Nodes[h.foreign_no].u.d.bitflags &= ~(1u << BITFLAG_SUBTREE_NOT_IMPORTED);
                }
            }
            else if(!post_foreign_lazy)
            {
                const int foff = h.foreign_no - foreign_base;
                Nodes[h.foreign_no].u.d.nextnode = sub_base;
                ForeignLeafTag[foff] = LET_LEAF_TAG_NODE;
            }
        }
        struct LETPatchSlotRange range = {slot_start_off, slot_start_off + rwc, r};
        g_patch_slot_ranges.push_back(range);
        Numforeignnodes += rwc;
        if((long long) Numforeignnodes > Numforeignnodes_highwater) {Numforeignnodes_highwater = Numforeignnodes;}
    }
    if(use_gpu_install && (!gpu_wire_recs.empty() || !gpu_parent_ops.empty()))
    {
        if(gpu_let_patch_install_soa(gpu_wire_abs_idx.data(), gpu_wire_recs.data(), (int) gpu_wire_recs.size(),
                                     gpu_parent_ops.data(), (int) gpu_parent_ops.size(),
                                     (!g_foreign_remote_ids_on_host && post_foreign_lazy) ? 1 : 0) != 0)
        {
            gizmo_fatal_hard_exit_reviewed(7713, "let_patch_shortfalls: device mirror install failed after reply exchange",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(w_rtot > 0 || h_rtot > 0) {
        grav_host_tree_invalidate();
        gpu_tree_note_foreign_mutation();
    }
#if !(defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE)
    if(!use_gpu_install && w_rtot > 0 && Numforeignnodes >= w_rtot) {
        gpu_gravity_tree_prefetch_foreign_soa(Numforeignnodes - w_rtot, w_rtot);
    }
#endif

    long long patch_local[3] = {(long long) w_rtot, (long long) h_rtot, keep_refresh_bad};
    long long patch_global[3] = {0, 0, 0};
    MPI_Allreduce(patch_local, patch_global, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(patch_global[2] > 0) {
        /* Any rank failed to record pre-patch topleaf nextnode: invalidate collectively fail-closed. */
        let_invalidate_direct_refresh();
    } else if(patch_global[0] > 0 || patch_global[1] > 0) {
        /* Preserve cached direct LET refresh metadata across shortfall patches; let_try_refresh_direct()
         * overwrites [0..foreign_needed), restores patched topleaf nextnodes, and discards patch tails. */
        if(g_let_recv_refresh.valid) {g_let_recv_refresh.has_patches = true;}
    }
    if(nodes_added_global_out) {*nodes_added_global_out = patch_global[0];}
    if(roots_patched_global_out) {*roots_patched_global_out = patch_global[1];}
#if !(defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE)
    gizmo_exit_bad_stop_if_requested("let_patch_shortfalls:prefetch");
#endif
    return 1;
}


#ifdef KETJU_REGULARIZATION
/* KETJU (ketju_coupling.cc, ketju_refresh_partner_copies): overwrite this task's imported copy of a region member, a single-particle
   leaf made at the last tree build, with the state the integration gave the member for this time, in the node arrays, the host walk's
   compact copy and the device mirror. The copies are found by the identity the leaves carry (LET_FOREIGN_LEAF_IDS, let_leaf_identity): an index of the
   imported star leaves, made once per tree build and extended by the leaves a patch adds. */
static std::unordered_map<MyIDType, int> KetjuForeignLeaf; /* identity -> node; -1: more than one leaf with it */
static long KetjuForeignLeafGeneration = -1;
static int KetjuForeignLeafScanned = 0;
static void let_ketju_invalidate_foreign_index(void)
{
    KetjuForeignLeaf.clear();
    KetjuForeignLeafScanned = 0;
    KetjuForeignLeafGeneration = -1;
}
void let_ketju_refresh_foreign_leaf(MyIDType id, MyIDType child, const double pos[3], const double vel[3], double mass)
{
    if(Numforeignnodes <= 0) {return;}
    if(!gpu_gravity_tree_ensure_host_aos("ketju_refresh_foreign_leaf")
       || !Nodes || !Extnodes || !ForeignLeafTag || !ForeignLeafType
       || !ForeignLeafZeta || !ForeignLeafSoft
       || force_tree_host_foreign_slots() < Numforeignnodes) {return;}
    const MyIDType key = let_ketju_leaf_key(id, child);
    const int base = All.TreeNodeIndexBase + MaxNodes;
    if(KetjuForeignLeafGeneration != force_treebuild_generation() || Numforeignnodes < KetjuForeignLeafScanned) { /* a new tree, or the old one retired by a domain decomposition: its leaves are gone */
        KetjuForeignLeaf.clear(); KetjuForeignLeafScanned = 0; KetjuForeignLeafGeneration = force_treebuild_generation();
    }
    for(int slot = KetjuForeignLeafScanned; slot < Numforeignnodes && ForeignLeafID && slot < ForeignLeafIDCap; slot++)
    {
        if(ForeignLeafTag[slot] != LET_LEAF_TAG_REAL_LEAF || ForeignLeafType[slot] != 4) {continue;}
        auto ins = KetjuForeignLeaf.emplace(ForeignLeafID[slot], base + slot);
        if(!ins.second) {ins.first->second = -1;}
    }
    if(Numforeignnodes > KetjuForeignLeafScanned) {KetjuForeignLeafScanned = Numforeignnodes;}
    auto it = KetjuForeignLeaf.find(key);
    if(it == KetjuForeignLeaf.end() || it->second < 0) {return;}
    const int no = it->second, slot = no - base;
    struct NODE &n = Nodes[no]; struct extNODE &e = Extnodes[no];
    for(int k = 0; k < 3; k++) {n.center[k] = pos[k]; n.u.d.s[k] = pos[k]; e.vs[k] = vel[k]; e.dp[k] = 0;}
    n.u.d.mass = mass;
    n.Ti_current = All.Ti_Current; e.Ti_lastkicked = All.Ti_Current;
    n.u.d.bitflags &= ~(1u << BITFLAG_NODEHASBEENKICKED);
    struct LETNodeWire rec; memset(&rec, 0, sizeof(rec));
    rec.node = n; rec.extnode = e; rec.leaf_tag = ForeignLeafTag[slot]; rec.leaf_type = ForeignLeafType[slot];
    rec.leaf_ags_zeta = ForeignLeafZeta[slot]; rec.leaf_force_softening = ForeignLeafSoft[slot]; rec.leaf_id = key;
    struct gpu_gravity_tree_soa_t *mirror = gpu_gravity_tree_soa();
    if(mirror) {gpu_mirror_publish_imported_node(mirror, no, &rec);}
    gpu_tree_note_foreign_mutation();
    grav_host_tree_sync_node(no);
}
#endif

extern "C" void let_fold_deferred_patch_kicks(integertime ti_now)
{
    if(g_let_patch_deferred_kicks.empty()) {return;}
    const int foreign_base = All.TreeNodeIndexBase + MaxNodes;
    const int foreign_end  = foreign_base + Numforeignnodes;
    std::vector<struct GpuLetPatchDeferredKick> due;
    size_t keep = 0;
    for(size_t i = 0; i < g_let_patch_deferred_kicks.size(); ++i)
    {
        const struct GpuLetPatchDeferredKick &dk = g_let_patch_deferred_kicks[i];
        if(dk.abs_idx < foreign_base || dk.abs_idx >= foreign_end) {continue;}
        if(dk.ti_kick < ti_now) {
            due.push_back(dk);
        } else {
            if(keep != i) {g_let_patch_deferred_kicks[keep] = dk;}
            ++keep;
        }
    }
    g_let_patch_deferred_kicks.resize(keep);
    if(due.empty()) {return;}
    if(gpu_let_patch_install_supported())
    {
        if(gpu_let_patch_fold_kicks_soa(due.data(), (int)due.size()) != 0)
        {
            gizmo_request_controlled_stop(7713, "let_fold_deferred_patch_kicks: device fold failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
    if(!let_foreign_aos_is_lazy() && Nodes && Extnodes)
    {
        for(const auto &dk : due)
        {
            const int no = dk.abs_idx;
            for(int j = 0; j < 3; ++j) {Extnodes[no].dp[j] = dk.dp[j];}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            for(int j = 0; j < 3; ++j) {Extnodes[no].rt_source_lum_dp[j] = dk.rt_dp[j];}
#endif
#ifdef DM_SCALARFIELD_SCREENING
            for(int j = 0; j < 3; ++j) {Extnodes[no].dp_dm[j] = dk.dp_dm[j];}
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            for(int j = 0; j < 3; ++j) {Extnodes[no].sink_dp[j] = dk.sink_dp[j];}
#endif
            const node_motion_in_arrays mnode = {Nodes, Extnodes, no};
            node_motion_fold_kick(mnode);
            Nodes[no].u.d.bitflags &= ~(1u << BITFLAG_NODEHASBEENKICKED);
            grav_host_tree_sync_node(no);
        }
    }
}
