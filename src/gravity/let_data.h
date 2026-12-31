/*! \file let_data.h
 *  \brief Locally Essential Tree (LET) wire-format and
 *         per-rank-payload data structures.
 *
 *  Replaces the iterative do-while(ndone<NTask) gravity export with a
 *  one-shot LET exchange: each rank ships every other rank the local-tree
 *  subtrees that are "essential" for that rank's particles, then walks its
 *  own particles through the resulting foreign tree without mid-walk MPI.
 *
 *  This header defines:
 *    - struct LETPerRankPayload  -- ~96 bytes / remote rank, broadcast via
 *      MPI_Allgather to inform the LET pack on every rank what each remote
 *      rank's particles look like (worst-case bounds for opening criteria).
 *    - struct LETNodeWire        -- the full record of one shipped foreign node
 *      { remote_id, NODE, extNODE, leaf identity }.  A destination's import is
 *      packed and relabelled into these; what crosses the network is their compact
 *      encoding (let_pack.cc, the wire codec), and the receiver decodes it back
 *      into this form before installing.
 */
#ifndef GIZMO_LET_DATA_H
#define GIZMO_LET_DATA_H

#include <stdint.h>
#include "../declarations/allvars.h"

/* Device-callable without forcing a Kokkos dependency on host-only includers. */
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif


/* How a foreign (imported) node was shipped, carried per node on the LET wire and mirrored into
 * the receiver's ForeignLeafTag sidecar.  This is what makes "can this node be descended?" an
 * explicit property of the import rather than something the walk infers from pointer values.
 *
 * The sender prunes the import against its own evaluation of the opening predicate: a node no
 * target on the receiving rank would open is shipped WITHOUT its children.  Any later walk that
 * evaluates the predicate STRICTER than the sender did can then ask to descend a node whose
 * children were never sent.  Inferring that from `nextnode < 0` catches it only under the last
 * topleaf, where the subtree's exit resolves to "end of walk"; under every other topleaf the exit
 * resolves to a VALID SIBLING, so the walk steps out of the foreign subtree and drops that node's
 * mass with no diagnostic at all.  Tagging the truncation where it happens makes the test exact
 * for every topleaf. */
#define LET_LEAF_TAG_NODE                0  /* interior node; its children were shipped -> descendable */
#define LET_LEAF_TAG_REAL_LEAF           1  /* single-particle leaf; terminal, consume with leaf semantics */
#define LET_LEAF_TAG_TRUNCATED_AGGREGATE 2  /* aggregate shipped multipole-only because the sender's cover
                                             * closed on it; terminal, NOT descendable.  A rebuild against
                                             * current positions re-runs that cover test, so a walk that
                                             * opens one of these is asking for a tree that is merely
                                             * stale -- repairable. */
#define LET_LEAF_TAG_UNSHIPPABLE_SUBTREE 3  /* aggregate the sender found ESSENTIAL but could not ship
                                             * whole: every child was a pseudo-particle or another rank's
                                             * foreign node, so the children are not this sender's to
                                             * send.  Terminal like the above, and NOT repairable -- the
                                             * condition is topological, so rebuilding reproduces it
                                             * exactly.  The two must not share a tag: the repair would
                                             * spend a full tree+LET rebuild and then stop anyway.
                                             * A malformed singleton (a one-particle node whose child is
                                             * not a particle) is also marked with this, but no walk ever
                                             * sees it: that is local tree corruption, and the pack stops
                                             * the run collectively once every rank has packed. */

/* Single source of truth for per-rank distinct truncated foreign-node shortfall capture
 * (shared across forcetree.cc host ledger, gpu_gravtree.cc device hash table, and let_pack.cc
 * targeted shortfall repair). Sized for Active-Horizon LET wakeup bursts without 0x3 overflow. */
#define GRAVITY_SHORTFALL_NODE_CAP 4096

/* Single source of truth for maximum members in a multi-particle leaf bucket across in-place
 * refit + split insertion (shared across gpu_let_source.h, gpu_let_pack.cc, and let_pack.cc). */
#define LET_BUCKET_MAX_REFIT_MEMBERS ((TREE_LEAF_BUCKET_SIZE) + 64)

typedef enum {
    GRAV_NODE_LOCAL = 0,        /* not imported: ordinary local tree node */
    GRAV_NODE_FOREIGN_OPENABLE, /* imported with its children -> may be descended */
    GRAV_NODE_FOREIGN_LEAF,     /* imported single-particle leaf: terminal, leaf semantics */
    GRAV_NODE_FOREIGN_TRUNCATED,/* multipole-only (imported so, or another rank's top leaf whose subtree was not shipped):
                                 * terminal, and opening it means the import is short */
    GRAV_NODE_FOREIGN_UNSHIPPABLE /* terminal, and opening it means the import is short in a way no
                                   * rebuild can fix -- the sender never owned the children */
} grav_node_kind_t;

/* Classify a node ONCE, before any decision that might descend it.  Both walks call this ahead of
 * the single-particle branch AND the acceptance predicate, so the wire tag is the single authority
 * on descendability and no path can reach `nextnode` on a node whose children were never sent.
 * The nextnode<0 sentinel is kept as a backstop: a node the packer failed to tag is still treated
 * as terminal rather than followed. */
KOKKOS_INLINE_FUNCTION
grav_node_kind_t grav_classify_node(int in_foreign, int leaf_tag, int nextnode, unsigned int bitflags)
{
    /* Another rank's top leaf that no target here would open, so its owner shipped nothing for it (marked at install, and only
     * there): the replicated copy already carries the owner's moments.  It is used where it stands, exactly like a truncated
     * imported aggregate, and opening it means the import is short.  Any other node of this rank's own tree is local, so a
     * pointer into the pseudo-particles from an unmarked node still reaches the walks' pseudo-particle stop. */
    if(!in_foreign) {return (bitflags & (1u << BITFLAG_SUBTREE_NOT_IMPORTED)) ? GRAV_NODE_FOREIGN_TRUNCATED : GRAV_NODE_LOCAL;}
    if(leaf_tag == LET_LEAF_TAG_REAL_LEAF) {return GRAV_NODE_FOREIGN_LEAF;}
    if(leaf_tag == LET_LEAF_TAG_UNSHIPPABLE_SUBTREE) {return GRAV_NODE_FOREIGN_UNSHIPPABLE;}
    if(leaf_tag == LET_LEAF_TAG_TRUNCATED_AGGREGATE || nextnode < 0) {return GRAV_NODE_FOREIGN_TRUNCATED;}
    return GRAV_NODE_FOREIGN_OPENABLE;
}

/* A terminal node is consumed where it stands; only these two kinds may reach the accept path
 * after the predicate says OPEN. */
KOKKOS_INLINE_FUNCTION
int grav_node_is_terminal(grav_node_kind_t k)
{
    return (k == GRAV_NODE_FOREIGN_LEAF || k == GRAV_NODE_FOREIGN_TRUNCATED
            || k == GRAV_NODE_FOREIGN_UNSHIPPABLE);
}

/* ----------------------------------------------------------------------
 * Per-rank payload (LET pack input)
 *
 * Each rank computes its own LETPerRankPayload at gravity_tree() entry
 * (or tree-build entry) and MPI_Allgathers to all NTask ranks.  The
 * receiving rank uses the payload to evaluate "could ANY particle in R's
 * domain open my node n" — the over-include criterion that decides what
 * to ship.
 *
 * Worst-case bounds:
 *   bbox_min/max         : union AABB of R's owned topleaf boxes. RETAINED FOR
 *                          WIRE COMPAT + has_cover ONLY -- the LET pack no longer
 *                          uses these coords for essentiality: it walks R's
 *                          per-topleaf cover TREE (each topleaf box tested
 *                          separately, built sender-side from replicated topleaf
 *                          geometry), which restores the min_dist selectivity the
 *                          single union box destroyed for spatially-spread ranks.
 *   min_OldAcc           : min(P[i].OldAcc) over R's particles.  The
 *                          relative criterion `M*len² > r⁴ * OldAcc * C`
 *                          opens more aggressively when OldAcc is small;
 *                          shipping the min over-includes safely.
 *   max_soft_by_type[6]  : max softening kernel radius per particle Type.
 *                          Adaptive softening (ADAPTIVE_GRAVSOFT_*) makes
 *                          this a real per-particle scan; for fixed soft
 *                          this is just All.SofteningTable[t].
 *   min_soft             : min softening kernel radius over the cover.  The
 *                          min counterpart of max_soft_by_type, feeding the
 *                          non-NEIGHBORS node-softening open (t_h < msoft).
 *   has_sink             : (any P[i].Type == 5).  Gates the
 *                          SINGLE_STAR_DIRECT_GRAVITY_RADIUS criterion.
 *   has_cover            : this rank owns at least one local topleaf (a real
 *                          cover).  A receiver with has_cover==0 -- an empty
 *                          rank with no particles -- is shipped nothing; its
 *                          degenerate origin-cover would otherwise over-open the
 *                          whole tree (min_OldAcc==0 -> relative crit opens all).
 *
 * NOT shipped per-rank (the sender recomputes it identically from global
 * state): the relative-criterion activation (All.ErrTolTheta + the first-step
 * test).  Also already known to all: All.ErrTolForceAcc, All.Rcut[0..1],
 * All.BoxSize, SINGLE_STAR_DIRECT_GRAVITY_RADIUS.
 * ---------------------------------------------------------------------- */
struct LETPerRankPayload {
    double bbox_min[3];
    double bbox_max[3];
    double min_OldAcc;
    double max_soft_by_type[6];
    double min_soft;        /* min target softening over the cover; feeds the non-NEIGHBORS
                               node-softening open (t_h < msoft), the min counterpart of
                               max_soft_by_type used by the relative softening open. */
    int    has_sink;
    int    has_cover;       /* rank owns >=1 local topleaf; receivers with has_cover==0 (empty
                               ranks) are shipped nothing -- the no-real-receiver guard. */
    int    n_orphans;       /* count of this rank's drift-orphan receiver-cover records (see
                               LETOrphanRecord). Rides this Allgather so every rank learns every
                               rank's orphan count -> the orphan-record Allgatherv is entered
                               collectively (all ranks agree total>0) or skipped (total==0). */
    int    n_clusters;      /* count of this rank's rule-1 cluster cover leaves (see LETCoverLeaf).
                               Rides this Allgather exactly like n_orphans so the cluster-cover
                               Allgatherv is entered collectively (all ranks agree total>0). */
    /* NOTE (per-cover scalar refinement): min_OldAcc/max_soft_by_type/min_soft/has_sink here are
       the WHOLE-RANK worst case, DERIVED (reduced) from the per-topleaf LETTopleafScalars table so
       they can never drift from it (SSOT). LET essentiality now reads the per-TOPLEAF scalars from
       that table (target-local, tighter); these whole-rank values remain for has_cover + wire-compat
       + a conservative fallback (e.g. the empty-owned-topleaf case, baked into the table by the owner). */
};
/* LETPerRankPayload sizeof = 14 doubles + 3 ints (+4 tail pad) = 128 B (8-B aligned).
 * Per-rank Allgather bandwidth: NTask * 128 B (e.g. 128 KB at NTask=1024) -- negligible. */

/* Per-topleaf worst-case opening-criterion scalars for the LET cover tree. One record per topleaf,
 * aggregated over the OWNER rank's particles falling in that topleaf, Allgatherv'd (mirroring the
 * DomainMoment exchange) so every sender holds every receiver-topleaf's scalars. The LET cover tree
 * feeds each source node the DECIDING topleaf's OWN scalars instead of the rank-wide worst case:
 * a strictly TARGET-LOCAL refinement of the same opening predicate (fewer spurious opens; strict
 * subset of the whole-rank essential set; the permanent under-import detector is the hard gate). */
struct LETTopleafScalars {
    double min_OldAcc;           /* relative-accel criterion (min over the topleaf's particles) */
    double max_soft_by_type[6];  /* relative-softening open (max per type over the topleaf) */
    double min_soft;             /* non-NEIGHBORS node-softening open (min over the topleaf) */
    double max_displacement;     /* how far, per axis, any of these targets may move over the tree's expected lifetime;
                                  * the sender widens the leaf's box by it, as it widens its own nodes by their vmax */
    int    has_sink;             /* sink-direct gate (any Type-5 in the topleaf) */
    int    populated;            /* 1 iff this owned topleaf actually holds >=1 local target particle; 0 = empty
                                  * (no real targets). Empty leaves formerly got a whole-rank worst-case fallback
                                  * (port-safety over-coverage) which made them FALSE targets and defeated the
                                  * per-topleaf PM-cull -> whole-tree LET import. Cover excludes !populated leaves. */
};

/* Drift-orphan receiver-cover record.  Under ADAPTIVE_TREEFORCE_UPDATE the tree is REUSED while
 * particles drift; a particle still RESIDENT/local on rank R can drift so its Father chain reaches a
 * topleaf t whose DomainTask[t] != R (t is only the current tree geometry containing it -- NOT a
 * change of which rank owns the target).  Such a target is outside every one of R's OWNED-topleaf
 * cover boxes, so R's per-topleaf cover would drop it -> under-import.  Instead R publishes one orphan
 * record per reached foreign topleaf t (merged worst-case over R's local orphans reaching t); every
 * sender appends it to R's cover as an extra leaf with topleaf t's box geometry + these scalars.
 * The receiver rank R is implied by the Allgatherv slice this record arrives in (see g_orphan_off). */
struct LETOrphanRecord {
    int    topleaf;              /* reached foreign topleaf t: cover-leaf geometry = DomainNodeIndex[t] box */
    int    _pad;                 /* 8-B align */
    struct LETTopleafScalars s;  /* merged worst-case opening scalars over R's local targets reaching t */
};

/* One RULE-1 cluster cover leaf: an arbitrary AABB over a group of R's target particles + the conservative
 * opening scalars over that group.  A rank's targets are grouped WITHIN each populated owned topleaf by
 * softening OCTAVE (floor(log2(ForceSoftening_KernelRadius))) and by the octave of their displacement over
 * the tree's lifetime -- one cluster per distinct pair present -- so an over-softened subset gets its OWN
 * tight box carrying its large softening instead of smearing that softening over the whole topleaf box (the
 * measured LET over-import), and a few fast targets get their own box widened by their own motion instead of
 * widening everyone else's.  Senders receive a rank's clusters when they need its full cover for the essentiality test.  This struct doubles as the in-memory cover-leaf scratch (clusters + orphans both become these). */
struct LETCoverLeaf {
    double bmin[3], bmax[3];     /* tight AABB over the group's member positions at build time (arbitrary, NOT
                                  * Nodes[]-backed); the sender widens it by s.max_displacement */
    struct LETTopleafScalars s;  /* min_OldAcc / max_soft_by_type / min_soft / max_displacement / has_sink over the group
                                  * (populated=1) */
};

/* Compact 72-byte exact wire representation of one rule-1 cluster cover leaf (vs 128 B LETCoverLeaf):
 *   - bmin/bmax are already widened by max_displacement at the producer (so consumers skip re-widening clusters,
 *     while drift-orphan records remain unchanged and are widened at the consumer).
 *   - max_soft (max over all 6 types, >= 0) and has_sink (1 bit) are bit-packed into max_soft_and_sink via
 *     integer memcpy on bit 63 (immune to -ffast-math sign-of-zero folding).
 * Cuts the global cluster Allgatherv payload and host storage by 43.75% with bit-identical cover geometry/scalars. */
struct LETClusterWire {
    double   bmin[3], bmax[3];
    double   min_OldAcc;
    double   min_soft;
    uint64_t max_soft_and_sink;
};
#ifdef __cplusplus
static_assert(sizeof(struct LETClusterWire) == 72, "LETClusterWire must remain 72 bytes");
#endif

/* ----------------------------------------------------------------------
 * Full record for one shipped foreign node.
 *
 * The sender packs a destination's import into these { remote_id, NODE, extNODE, leaf identity }
 * records; the wire codec in let_pack.cc then encodes each one into a compact form that leaves out
 * the fields no reader of an imported node uses, and the receiver decodes that back into this
 * record before installing it.  Both sides have identical compile flags, so they agree on the
 * fields.
 *
 * By the time a node is shipped, the SENDER has relabelled NODE.u.d.{sibling,nextnode}
 * into WIRE-LOCAL topology: each value is either a wire index into this sender's
 * payload (the receiver rebases it to slot_base+wire) or LET_WIRE_EXIT (the receiver
 * maps it to the owning topleaf's continuation).  The receiver never reconstructs
 * sender topology; remote_id is retained for identity/debug only, NOT consulted for
 * graph wiring.  (.father is set to -1 on install: foreign nodes have no local father.)
 * ---------------------------------------------------------------------- */
struct LETNodeWire {
    int    remote_id;      /* sender's Nodes_base index (identity/debug only; NOT topology) */
    int    leaf_tag;       /* LET_LEAF_TAG_* (gravtree_opening.h): 0 = node whose children were
                            * shipped, 1 = real single-particle leaf, 2 = aggregate shipped
                            * multipole-only because the sender's opening test closed on it --
                            * terminal and NOT descendable, which the receiver's walk must know
                            * explicitly rather than infer from a continuation pointer.
                            * A foreign singleton (one particle, shipped as a synthesized terminal
                            * multipole) must be consumed with PARTICLE-LEAF secondary-source
                            * semantics, not node semantics -- see the leaf-identity sidecar below
                            * and the receiver walk's foreign-leaf routing. */
    struct NODE    node;   /* full NODE struct, sender's u.d form (post-build) */
    struct extNODE extnode;/* full extNODE struct */
    /* Leaf-identity sidecar -- meaningful iff leaf_tag==1.  The synthesized node moment already
     * carries every other source field (mass/pos/vel/soft/RT/sink/CR/tidal), and for a singleton
     * those aggregates equal the particle value.  The two fields a node moment CANNOT carry are the
     * particle Type and AGS_zeta, which the leaf secondary-source path needs (ptype_sec / zeta_sec).
     * Carried at MyFloat (double) so a foreign leaf delivers the SAME zeta the source particle's home
     * rank delivers through its local-leaf path -- preserving force reciprocity exactly. */
    MyFloat leaf_ags_zeta; /* source particle AGS_zeta -> zeta_sec; 0 when adaptive softening is off */
    MyFloat leaf_force_softening; /* source particle ForceSoftening -> h_p.  The node moment carries
                            * maxsoft = max(ForceSoftening, KernelRadius) (conflated for the opening
                            * criterion), which OVER-softens an accepted leaf relative to the local-leaf
                            * force (which uses the pure ForceSoftening) -- the rank-asymmetric softening
                            * that injects momentum under adaptive softening.  Carry the pure value. */
    int     leaf_type;     /* source particle Type -> ptype_sec */
    int     _pad1;         /* explicit tail pad: keeps an array of these records 8-byte aligned */
#ifdef LET_FOREIGN_LEAF_IDS
    MyIDType leaf_id;      /* source particle ID for a real leaf, 0 otherwise: the key into the Hermite
                            * passes' owner-side source table (HermiteGhostTab). KETJU_REGULARIZATION: a star's
                            * leaf carries its ID and child number combined (let_leaf_identity) */
#endif
};
#ifdef __cplusplus
#include <cstddef>
/* The full record lives in arrays (the pack's scratch) and as the decoder's output; it never crosses the
 * network as such -- the wire codec in let_pack.cc sends its fields one by one.  Assert the structural /
 * alignment invariants (NOT a brittle compile-flag-dependent numeric size) so an accidental reorder or
 * misalignment fails loudly at compile time. */
static_assert(offsetof(struct LETNodeWire, node) % alignof(struct NODE) == 0,
              "LETNodeWire.node misaligned vs struct NODE alignment");
static_assert(sizeof(struct LETNodeWire) >= sizeof(struct NODE) + sizeof(struct extNODE),
              "LETNodeWire smaller than its NODE+extNODE payload");
static_assert(sizeof(struct LETNodeWire) % 8 == 0,
              "LETNodeWire not 8-byte aligned");
#endif
/* What a record costs on the wire is set by the codec's field list, not by this struct: a FULL record
 * carries every field a reader of an imported node uses, a LEAF record (most single-particle leaves)
 * fewer; both depend on the compile flags. */

/* ----------------------------------------------------------------------
 * Foreign-leaf sidecar arrays (receiver side).
 *
 * The receiver walk reads node fields from Nodes_base[] (CPU) / the GPU SoA, neither of which can
 * carry per-foreign-leaf particle identity (NODE is shared with the local tree and must not be
 * fattened).  These three parallel arrays hold the installed leaf identity for the foreign-node
 * range, sized AllocatedForeignNodes and indexed by foreign_slot = no - (TreeNodeIndexBase + MaxNodes) --
 * NOT the ordinary node SoA index no - TreeNodeIndexBase.  Allocated and zeroed with the foreign-node
 * storage (in force_treeallocate for the storage it reserves, in force_tree_grow_foreign_storage for a
 * larger import) and freed in force_treefree; the install writes every slot of the import, and a slot
 * past it is reachable from no node.  The GPU mirror lives in the tree SoA
 * (foreign_leaf_*), copied from these by gpu_mirror_publish_imported_batch.
 * ---------------------------------------------------------------------- */
extern int     *ForeignLeafTag;   /* one of LET_LEAF_TAG_* above: NODE (descendable), REAL_LEAF, or
                                   * TRUNCATED_AGGREGATE.  Read it through grav_classify_node -- the
                                   * last two are both terminal but mean different things, so a bare
                                   * nonzero test would consume a truncated aggregate as a leaf. */
extern int     *ForeignLeafType;  /* source particle Type for a foreign leaf  (-> ptype_sec) */
extern MyFloat *ForeignLeafZeta;  /* source particle AGS_zeta for a foreign leaf (-> zeta_sec) */
extern MyFloat *ForeignLeafSoft;  /* source particle ForceSoftening for a foreign leaf (-> h_p) */
#ifdef LET_FOREIGN_LEAF_IDS
extern MyIDType *ForeignLeafID;   /* source particle ID for a foreign leaf, same indexing; SharedSpace, own capacity */
#endif

/* Subtree-exit on the wire: a relabelled sibling/nextnode that leaves the shipped
 * subtree carries LET_WIRE_EXIT (defined in let_pack.cc), which the receiver maps to
 * the owning topleaf's continuation per the subtree header.  It is the only edge that
 * leaves a subtree; all other topology is wire-local. */

/* ----------------------------------------------------------------------
 * Per-subtree header
 *
 * Sender emits one LETSubtreeHeader per OUR topleaf shipped to a given
 * receiver R.  The header tells the receiver:
 *   - which LOCAL topleaf (DomainNodeIndex[topleaf_idx]) this foreign
 *     subtree is the contents of, so the receiver can redirect that
 *     topleaf's u.d.nextnode at the foreign subtree root, AND know which
 *     local topleaf's continuation each LET_WIRE_EXIT maps to.
 *   - the range [wire_offset, wire_offset+count) inside the sender's flat
 *     LETNodeWire payload that contains this subtree.  The first wire
 *     entry (at wire_offset) is the subtree root.
 *
 * All ranks share the same DomainTask[]/DomainNodeIndex[] partition on a
 * given build, so topleaf_idx is rank-agnostic and well-defined on the
 * receiver.
 *
 * Headers are exchanged in their own parallel MPI_Alltoall+Alltoallv
 * step, mirroring the node-payload exchange.
 * ---------------------------------------------------------------------- */
struct LETSubtreeHeader {
    int topleaf_idx;    /* index into DomainNodeIndex[]; rank-agnostic */
    int wire_offset;    /* offset into the sender's flat LETNodeWire array */
    int count;          /* number of LETNodeWire entries in this subtree */
    int _pad0;          /* align to 16 B */
};

/* ----------------------------------------------------------------------
 * Function prototypes (defined in let_pack.cc)
 * ---------------------------------------------------------------------- */

#ifdef __cplusplus
extern "C" {
#endif

/*! Compute this rank's LETPerRankPayload from local particle state.  Called
 *  once per gravity-tree build, just before the LET exchange.  bbox spans all MY
 *  topleaves and per-particle bounds span all NumPart: always safe, including for
 *  RT/TREECOL walks that may consult foreign-tree column density for non-active
 *  particles. */
void let_compute_local_payload(struct LETPerRankPayload *out);

/*! MPI_Allgather all ranks' LETPerRankPayload into a buffer indexed by rank
 *  (so payload[r] gives rank r's payload).  Returns 0 on success. */
int  let_exchange_payloads(const struct LETPerRankPayload *local,
                           struct LETPerRankPayload *all_ranks /* sized NTask */);

/*! Pack the local subtree of nodes essential for rank R into a LETNodeWire
 *  array.  Walks Nodes_base[] from the root, including each node n the shared
 *  opening predicate would OPEN for R's cover (let_node_essential_for_rank).
 *  Ships nothing to a receiver with no local cover (all_ranks[R].has_cover==0).
 *  own_topleaves[0..n_own_topleaves) lists this rank's top leaves that have
 *  a subtree to pack, in ascending order; it does not depend on R, so the caller builds it once
 *  per exchange.  Returns the number of nodes packed; *out grown as needed. */
struct LETPackContext;   /* the packing scratch, private to let_pack.cc */
int  let_pack_for_rank(struct LETPackContext *pk, int R,
                       const struct LETPerRankPayload *all_ranks,
                       const int *own_topleaves, int n_own_topleaves,
                       struct LETNodeWire **out_buf,
                       int *out_capacity,
                       struct LETSubtreeHeader **out_hdr_buf,
                       int *out_hdr_capacity,
                       int *out_hdr_count);

/*! LET exchange outcome.  Distinguishes the retryable foreign-arena overflow
 *  (force_treebuild grows the arena and rebuilds) from non-retryable failures
 *  (a bigger arena cannot fix a send-buffer malloc failure or a malformed
 *  exchange).  Worst status wins when reduced across ranks:
 *  PACK_OOM/UNPACK_INTERNAL > OVERFLOW_RETRYABLE > OK. */
typedef enum {
    LET_OK = 0,
    LET_OVERFLOW_RETRYABLE,   /* receiver foreign arena too small; rebuild larger */
    LET_PACK_OOM,             /* send-buffer realloc failed; not retryable */
    LET_COVER_OOM,            /* rank-local cover/exchange-table host heap OOM; already reported locally,
                                 decided collectively so every rank carries it without printing wire-OOM */
    LET_ARENA_SHORT,          /* a round of transport buffers does not fit the Base arena; not
                                 retryable, and decided collectively, so every rank carries it.
                                 Separate from PACK_OOM because that one is a single rank's failed
                                 realloc: the two want different reporting, and only the rank that
                                 is actually short has anything to say about this one. */
    LET_FOREIGN_STORAGE_SHORT,/* no node memory to hold the foreign nodes this rank counted; decided
                                 collectively, so every rank carries it.  Distinct from
                                 OVERFLOW_RETRYABLE, which means the import does not fit the INDEX
                                 range and IS fixed by rebuilding with a larger ceiling: this one is
                                 the memory itself running out, which a rebuild cannot change. */
    LET_UNPACK_INTERNAL       /* malformed exchange; not retryable */
} let_exchange_status_t;

/*! Adaptive lower bound (in nodes) on the foreign-node INDEX ceiling MaxForeignNodes.
 *  0 at startup; force_treebuild ratchets it up when an import does not fit the index
 *  range, so the range follows the run's evolving clustering.  force_treeallocate is the
 *  sole consumer, and it starts the range from the local tree's own size plus a synthesis
 *  allowance, which does not predict what a rank imports; this floor is what sizes the range
 *  thereafter.  Restart-persisted, since it co-determines the index layout a restart file's
 *  serialized node indices were written against.
 *  It does NOT hold node memory: the nodes are allocated to this rank's own imports
 *  (AllocatedForeignNodes), so a generous ceiling costs only its Nextnode ints. */
extern long long RuntimeMinLETForeignNodes;

/*! Since-start high-water of Numforeignnodes (the peak foreign nodes actually
 *  installed by any LET exchange). Diagnostic only: the memory ledger reports
 *  foreign "used" from this, because Numforeignnodes itself is reset to 0 by
 *  force_treeallocate before a controlled-stop ledger fires -- current-at-print
 *  would read a misleading 0. Updated at the let_pack install site. */
extern long long Numforeignnodes_highwater;

/*! MPI exchange + local install in one scope, in two passes.  The first
 *  Alltoalls per-rank record counts, encoded sizes (in stream units) and header
 *  counts; the second Alltoallvs the encoded streams and LETSubtreeHeader bytes;
 *  then directly calls
 *  let_unpack_and_install on the received buffers before freeing all
 *  scratch in strict LIFO order.  Inlining the install keeps mymalloc
 *  stack discipline correct -- earlier draft returned flat_recv /
 *  flat_hdr_recv to the caller, leaving them mid-stack and triggering
 *  "not the last allocated block" aborts when intermediates were freed.
 *
 *  the second pass runs in windows over the peer offsets rather than as one exchange of
 *  everything, because the flattened send and receive buffers live in the Base
 *  arena, which is a fixed reservation and on a large run cannot hold a whole
 *  exchange at once.  Each window is sized from the arena's own remaining space,
 *  so a run with room still exchanges in a single window. */
let_exchange_status_t let_exchange_nodes(unsigned char **send_buf_per_rank,
                        const int *send_count_per_rank,
                        const int *send_units_per_rank,
                        struct LETSubtreeHeader **send_hdr_per_rank,
                        const int *send_hdr_count_per_rank,
                        long long *foreign_needed_out);

/*! Decode the received streams and install the foreign nodes into Nodes_base[] / Extnodes_base[] /
 *  SoA at slots [TreeNodeIndexBase+MaxNodes, TreeNodeIndexBase+MaxNodes+Numforeignnodes): rebase each
 *  wire-local sibling/nextnode to slot_base+wire, map LET_WIRE_EXIT to the owning
 *  topleaf's continuation, redirect each affected local topleaf's u.d.nextnode to
 *  the corresponding foreign subtree root.  Returns LET_OK on success.
 *
 *  foreign_slot_prefix[r] is where sender r's nodes start, as a prefix sum over the
 *  whole receive vector.  A sender therefore occupies the same slots whichever
 *  exchange window carried it, which is what lets the walk -- and so the order the
 *  gravity sum accumulates in -- stay independent of the exchange schedule.
 *
 *  Capacity is checked against the complete receive vector by the caller, before
 *  the first window installs anything; the per-sender bound in here is the
 *  backstop.  On overflow the return is RETRYABLE and force_treebuild ratchets the
 *  arena and rebuilds -- all overflow messaging is owned by that loop. */
let_exchange_status_t let_unpack_and_install(const unsigned char *recv_buf,
                            const int *recv_count_per_rank,
                            const int *recv_units_per_rank,
                            const struct LETSubtreeHeader *recv_hdr_buf,
                            const int *recv_hdr_count_per_rank,
                            int recv_hdr_count_total,
                            const int *foreign_slot_prefix);

/*! Top-level LET exchange.  Called from gravity_tree() after the local tree
 *  is built and force_exchange_pseudodata() has run.  Composes the four
 *  steps above; resets Numforeignnodes to 0 first.  Returns a typed status and
 *  (on overflow) the total foreign-node capacity the receiver needed, so the
 *  force_treebuild retry loop can ratchet RuntimeMinLETForeignNodes. */
let_exchange_status_t let_run_exchange(long long *foreign_needed_out, int native_eligible);

/*! Targeted on-demand LET patch for incomplete imports.  Fetches only the missing
 *  children of truncated foreign nodes recorded by the walk from their owning ranks
 *  and installs them in place into existing foreign headroom, avoiding a global
 *  tree rebuild when a small handful of nodes are opened after drift/feedback.
 *  Collective across MPI_COMM_WORLD.  Returns 1 if all shortfalls were patched
 *  in place (caller may re-run the walk immediately), or 0 if a full tree rebuild
 *  is required (e.g. shortfall list overflow, insufficient foreign headroom, or
 *  unpatchable target). */
int let_patch_shortfalls(long long *nodes_added_global_out, long long *roots_patched_global_out);
void let_fold_deferred_patch_kicks(integertime ti_now);

/*! Notify the LET patch provenance tracker that local particle slots in the standing
 *  tree were swapped, removed, or participated in a discrete mass-transfer event:
 *  - let_note_particle_slots_rearranged(): global invalidation (used on MFV removals,
 *    total-destruction feedback, or when Father[] is unavailable).
 *  - let_note_particle_slot_rearranged(slot, parent_node): per-slot + parent invalidation.
 *  - let_note_particle_slot_dirty_from_father(slot): per-slot + Father[slot] invalidation
 *    with fail-closed global invalidation if Father is null or out of range.
 *  - let_note_moments_refreshed(): invalidate shortfall patching after force_refresh_node_moments()
 *    updates local aggregate masses without re-exporting LET. */
void let_note_particle_slots_rearranged(void);
void let_note_particle_slots_rearranged_zc(void);
void let_note_particle_slot_rearranged(int slot, int parent_node);
void let_note_particle_slot_dirty_from_father(int slot);
void let_note_particle_chain_dirty_from_father(int slot);
void let_note_moments_refreshed(void);
void let_note_moments_refreshed_ex(int local_stale_flag);
uint64_t let_unverified_rearrange_epoch(void);
void let_note_zc_rearrange_verified(void);

/*! LET completeness finalizer.  Call from force_treebuild() after
 *  gpu_scatter_pseudo_to_soa(): redirects provably-empty unredirected foreign
 *  topleaves to skip-to-sibling, aborts on any non-empty unredirected one. */
void let_finalize_unredirected_foreign_topleaves(void);

#ifdef __cplusplus
}
#endif

/* Advance early cluster traffic between finalization and pseudo publication. */
void let_progress_treebuild_setup();

#endif /* GIZMO_LET_DATA_H */
