/* gpu_gravity_tree.h
 *
 * GPU-resident SoA mirror of the gravity tree (NODE / extNODE arrays).
 *
 * Build still happens on CPU (force_treebuild → Nodes_base AoS); this layer
 * provides the SoA mirror so a GPU walk kernel can do coalesced
 * reads. Retired once the tree builds directly on the GPU.
 *
 * Lifetime: acquire() takes Nodes_host + Extnodes_host pointers and a
 * capacity. If the SoA already mirrors the latest CPU tree, returns the
 * cached pointers without re-copying. Otherwise reseeds. invalidate() marks
 * the mirror stale (call after force_treebuild, force_update_node_recursive,
 * domain decomp). release() frees the SharedSpace storage.
 *
 * Fields mirrored: the subset the walk reads. center/len for opening, s/mass
 * for force, sibling/nextnode for traversal, bitflags for opening type,
 * maxsoft for adaptive softening. The optional payload families
 * (RT_USE_GRAVTREE, SINK_*, tidal tensor, DM_SCALARFIELD_SCREENING) are
 * mirrored too, gated by the same #ifdefs as the AoS NODE definition; the
 * GPU gravity walk consumes them directly from the SoA.
 *
 * Memory model: GIZMO_KOKKOS_SHARED_SPACE (UVM) so host writes during
 * acquire are visible to device kernels without explicit deep_copy. Per-field
 * SoA arrays (Vec3 fields kept as Vec3 arrays for now; can split into x/y/z
 * if profiling shows coalescing benefit).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef GIZMO_GPU_GRAVITY_TREE_H
#define GIZMO_GPU_GRAVITY_TREE_H

struct NODE;
struct extNODE;


#ifdef __cplusplus
extern "C" {
#endif

/* SoA view exposed to GPU kernels. All pointers live in SharedSpace; indices
 * match the AoS Nodes[] convention (callers index by [no - All.TreeNodeIndexBase] when
 * using the base array, or by absolute Nodes[] index after applying the
 * NTopnodes offset — the exact indexing convention is not yet finalized). */
struct gpu_gravity_tree_soa_t {
    /* Geometric / opening criterion — KEEP MyFloat (double) always. Node
     * center and sidelength drive the opening criterion directly; reducing
     * precision here would lose geometric accuracy independent of flag state. */
    Vec3<MyFloat>  *center;     /* geometric center of node */
    MyFloat        *len;        /* sidelength */
    /* Multipole (currently monopole): MyGravFloat (= float when
     * GRAVITY_MIXED_PRECISION is set, double otherwise). Force-kernel
     * accumulators and moment storage. Narrowing cast happens at seed time
     * from the MyFloat-typed NODE. */
    Vec3<MyGravFloat> *s;       /* center of mass */
    MyGravFloat       *mass;    /* total mass */
    /* Walk traversal — integer bookkeeping, untouched by precision flag. */
    int            *sibling;
    int            *nextnode;
    int            *father;     /* parent node index (needed by GPU moment-refresh dependency-counter walk) */
    unsigned int   *bitflags;
    /* Force kernel */
    MyGravFloat    *maxsoft;
    long           *N_part;
    /* Foreign-leaf identity sidecar (GPU mirror of the host ForeignLeaf* arrays).  Sized
     * AllocatedForeignNodes and indexed by foreign_slot = no - (TreeNodeIndexBase+MaxNodes) == (node SoA idx) -
     * MaxNodes -- a DIFFERENT index than every other array above (which use no - TreeNodeIndexBase).  The GPU
     * walk computes foreign_slot explicitly and bounds-checks it so the two conventions can never be
     * confused.  Populated for each installed foreign node by gpu_mirror_publish_imported_batch. */
    int            *foreign_leaf_tag;   /* LET_LEAF_TAG_* : 0 = descendable node, 1 = real
                                         * single-particle leaf, 2 = truncated aggregate */
    int            *foreign_leaf_type;  /* source particle Type   -> ptype_sec */
    MyFloat        *foreign_leaf_zeta;  /* source particle AGS_zeta -> zeta_sec (double; preserves reciprocity) */
    MyFloat        *foreign_leaf_soft;  /* source particle ForceSoftening -> h_p (pure, NOT node maxsoft) */
    int             foreign_leaf_cap;   /* allocated length of the foreign_leaf_* arrays (== AllocatedForeignNodes) */
    int             nnodes;     /* number of valid entries */
    /* Nextnode[] mirror — used for particle-level traversal: when the walk
     * lands on `no < TreeParticleSlots`, advance via nextnode_aux[no]. Sized for
     * TreeParticleSlots + NTopnodes so the pseudo-particle region is addressable
     * (though Tier-1 GPU walk aborts on pseudo-particle rather than
     * following it). */
    int            *nextnode_aux;
    int             nextnode_aux_size;
    /* Build-time suns[8] per internal node, snapshotted before
     * force_update_node_recursive overwrites the union with the d struct.
     * Sized [suns_backup_cap * 8].  The GPU nextnode-threading kernel reads from
     * here to reconstruct DFS-order links in parallel. */
    int            *suns_backup;
    int             suns_backup_cap;

    /* --- Optional payloads: gated by the same flags as the AoS
     *     NODE definition in allvars.h. Each block is present iff the host
     *     NODE carries the field. Moment/force storage → MyGravFloat.
     *     CHIMES arrays stay double — chemistry tolerances force it. */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyGravFloat    *gasmass;          /* [nnodes] */
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    MyGravFloat    *dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    MyGravFloat    *stellar_lum;      /* flat [nnodes * N_RT_FREQ_BINS] */
#ifdef CHIMES_STELLAR_FLUXES
    double         *chimes_stellar_lum_G0;  /* flat [nnodes * CHIMES_LOCAL_UV_NBINS] — keep double */
    double         *chimes_stellar_lum_ion; /* flat [nnodes * CHIMES_LOCAL_UV_NBINS] — keep double */
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyGravFloat> *rt_source_lum_s;  /* from NODE */
    Vec3<MyGravFloat> *rt_source_lum_vs; /* from extNODE */
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyGravFloat       *sink_lum;
    Vec3<MyGravFloat> *sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyGravFloat    *cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    MyGravFloat       *sink_mass;
    Vec3<MyGravFloat> *sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    Vec3<MyGravFloat> *sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    Vec3<MyGravFloat> *sink_acc;
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    int            *N_SINK;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    MyGravFloat    *MaxFeedbackVel;
#endif
#endif
    /* Unconditional Extnodes mirrors. Needed by the GPU moment
     * kernel which replaces force_update_node_recursive; these are
     * always computed during moment accumulation regardless of which physics
     * flags are on. The prior SINK_DYNFRICTION_FROMTREE/COMPUTE_JERK_IN_GRAVTREE
     * guard on node_vs was removed — vs is now always present. */
    Vec3<MyGravFloat> *node_vs;       /* mirror of Extnodes[].vs */
    MyGravFloat       *hmax;          /* Extnodes[].hmax — gas kernel extent */
    MyGravFloat       *vmax;          /* Extnodes[].vmax */
    MyGravFloat       *divVmax;       /* Extnodes[].divVmax */
    MyFloat           *hmax_per_type; /* flat [hmax_per_type_cap * 6] local-node mirror of Extnodes[].hmax_per_type[6] */
    int                hmax_per_type_cap; /* right-sized to MaxNodes+1 (local nodes only; 0 for foreign) */
    /* Pending-kick state of LOCAL nodes (same hmax_per_type_cap bound), canonical only while the host
     * AoS is retired for this tree (gpu_gravity_tree_host_aos_stale): the extNODE fields a kick writes and
     * a drift folds, at the AoS precision (MyDouble / integertime), so materializing the AoS from the
     * mirror is lossless.  `flag` is the extNODE.Flag pass stamp for device passes that dedupe through it.
     * Foreign nodes carry no pending kick. */
    Vec3<MyDouble>    *dp;
    integertime       *ti_lastkicked;
    int               *flag;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyDouble>    *rt_dp;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    Vec3<MyDouble>    *dp_dm;
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    Vec3<MyDouble>    *sink_dp;
#endif
    /* Per-node Ti_current, mirrored for the device.
     *
     * A ONEWAY device walk cannot take a lock, so it cannot drift a node it
     * reaches; instead it widens the node's own bound by how far that node could
     * have moved since it was last advanced -- and that needs the node's time,
     * which no other mirrored field carries.  integertime, not a float: it is
     * compared for equality against All.Ti_Current and fed to get_drift_factor,
     * and a rounded copy of either would be a different node's answer. */
    integertime       *node_ti;       /* mirror of Nodes[].Ti_current */
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    /* 6-component symmetric tensor moment: [xx,yy,zz,xy,xz,yz]. Flat layout
     * [nnodes * 6]. Accumulated by GPU moment kernel; walk consumption not
     * yet wired in (walk guard unchanged). */
    MyGravFloat       *tidal_tensorps;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyGravFloat       *mass_dm;
    Vec3<MyGravFloat> *s_dm;
    Vec3<MyGravFloat> *vs_dm;         /* from Extnodes */
#endif
};

/* ============================================================================
 * HOST AoS LEASE (OTH-03).  On a build that can hold the whole tree losslessly in the
 * GPU mirror (MyGravFloat == MyFloat), force_treebuild leaves Nodes_base/Extnodes_base
 * unwritten. The
 * mirror is the canonical tree and the device kick/drift/kernel-length passes update it
 * alone.  The AoS is materialized from the mirror, whole and once per tree generation,
 * when a legacy caller acquires the host image. That lease hands authority to the
 * legacy dual-write path until the next build. Sparse and compact Mode B reads borrow
 * the mirror without taking this lease.
 *
 *   - any host READER or WRITER of local Nodes[]/Extnodes[] calls
 *     gpu_gravity_tree_ensure_host_aos("site") once, outside any threaded region, before
 *     its first access (O(1) when the AoS is already current);
 *   - a device pass that would write the AoS asks gpu_gravity_tree_host_aos_stale() and,
 *     when it answers 1, writes the mirror's canonical fields instead.
 *
 * ensure() answers for the LOCAL range only: the lazily installed foreign range keeps its own
 * lease (let_ensure_foreign_aos_materialized), taken by the readers that descend imported nodes.
 * ========================================================================== */
/* 1 when this run's builds leave the AoS unwritten (the capability; constant per run).
 * The predicate LET pack/unpack asks to decide whether to skip its AoS mirroring. */
int  gpu_gravity_tree_aos_canonical_retired(void);
unsigned long long gpu_gravity_tree_aos_retired_builds(void);
/* 1 while the CURRENT tree's AoS has not been materialized (the mirror is canonical). */
int  gpu_gravity_tree_host_aos_stale(void);
/* Bitmask of tree SharedSpace ranges that may hold host-resident pages and need S3 bulk prefetch. */
#define GIZMO_TREE_S3_PF_WALK     1u
#define GIZMO_TREE_S3_PF_FOREIGN  2u
#define GIZMO_TREE_S3_PF_NEXTNODE 4u
#define GIZMO_TREE_S3_PF_ALL      (GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN | GIZMO_TREE_S3_PF_NEXTNODE)
/* Returns bitmask of GIZMO_TREE_S3_PF_* slabs that require SharedSpace->HBM bulk prefetch before S3 copy;
 * 0 when all tracked slabs are device-placed and untouched on host since GPU residency/prefetch. */
unsigned int gpu_gravity_tree_slabs_need_s3_prefetch(void);
void gpu_gravity_tree_note_slabs_host_touched(unsigned int mask);
void gpu_gravity_tree_note_slabs_device_migrated(unsigned int mask);
/* 1 while the device kick/drift passes must update the LOCAL tree in the mirror alone: the AoS is
 * stale and the mirror carries the local pending-kick arrays for every local node. */
int  gpu_gravity_tree_mirror_canonical(void);
/* force_treebuild only, at the point the staged writeback would have run: the mirror is complete
 * and the AoS was not written.  Records GlobFlag, the extNODE.Flag value a written AoS carries. */
void gpu_gravity_tree_mark_host_aos_stale(void);
void gpu_gravity_tree_mark_host_aos_stale_same_gen(void);
void gpu_gravity_tree_retag_host_aos_stale_generation(long expected_gen, long new_gen);
/* Materialize the local AoS from the mirror if stale (O(1) otherwise, and safe to ask from a threaded
 * region then).  1 = the local AoS is current.  0 = materialization failed: a controlled stop is
 * requested, the lease STAYS stale, and the caller must not read the node arrays.  Asked stale inside a
 * threaded region it hard-exits (the region's other threads would read the unwritten AoS). */
void gpu_gravity_tree_rebind_stale_aos(void);
int  gpu_gravity_tree_ensure_host_aos(const char *site);
/* Per-site materialization census (rank-local): how many ensure() calls actually materialized. */
void gpu_gravity_tree_host_aos_diag(void);

/* O(1) read of one LOCAL or installed-foreign node from the mirror, for host readers that need a
 * handful of fields and must not materialize the whole AoS.  0 = filled, 1 = no mirror slot.
 * Valid while the AoS is stale (the mirror is canonical) and while it is current for every field
 * the build/moment pass owns (center, len, mass, s, N_part, maxsoft, topology); drifted fields
 * (s, len, hmax, vmax, vs) are the mirror's, which never under-states a bound. */
struct gpu_tree_node_view_t {
    Vec3<MyFloat> center;
    MyFloat       len;
    Vec3<MyFloat> s;
    MyFloat       mass;
    MyFloat       maxsoft;
    MyFloat       hmax;
    MyFloat       vmax;
    long          N_part;
    unsigned int  bitflags;
    int           sibling, nextnode, father;
    integertime   ti_current;
};
/* Read-only sender geometry in top-node slot order. Links are relative to
 * this array and terminate at mapped top leaves. */
enum {GX_SENDER_TOP_LEAF = -2};
struct GxSenderRoutingNode {
    double center[3];
    MyFloat len;
    int child, sibling;
};
struct SourceReachRemoteLeafPrep;
int gpu_build_sender_routing_nodes(struct GxSenderRoutingNode *out, int count);
int gpu_build_sender_remote_leaves(struct SourceReachRemoteLeafPrep *out_remote,
                                   unsigned char *out_fb_flag,
                                   const int *leaf_node_off_dev,
                                   const float *widen_allowed_dev,
                                   const float *growth_allowed_dev,
                                   const unsigned char *stale_dev,
                                   const float *widen_allowed_host,
                                   const float *growth_allowed_host,
                                   const unsigned char *stale_host,
                                   int n_leaves,
                                   unsigned int type_mask,
                                   double j_reach_scale,
                                   double now_drift,
                                   int *out_fb_count,
                                   const int *leaf_node_off_host,
                                   struct SourceReachRemoteLeafPrep *remote_pin_host);
int gpu_gravity_tree_read_root_count(long *count);
int gpu_gravity_tree_read_node_soa(int no, struct gpu_tree_node_view_t *out);

/* Acquire SoA mirror sized for at least min_nodes.  Simplified to
 * a pure capacity-grow / pointer-grab.  No AoS->SoA seeding ever happens
 * here — the build pipeline (gpu_nextnode_backup_suns -> emit_bfs ->
 * finalize_father -> finalize_sibling -> moment_refresh -> nextnode_thread)
 * populates the SoA end-to-end, and the GPU drift kernel
 * (gpu_force_drift_nodes) writes both UVM AoS and the SoA mirror in one
 * pass.  Nodes_host / Extnodes_host are unused (kept in the signature for
 * source compatibility; pass Nodes_base / Extnodes_base or NULL). */
void gpu_gravity_tree_acquire(int min_nodes,
                              struct NODE    *Nodes_host,
                              struct extNODE *Extnodes_host);

/* Grow the mirror to min_nodes slots while PRESERVING what it holds -- the counterpart to
 * acquire() for the one point that runs after the build kernels: the LET exchange, which learns
 * how many foreign nodes this rank receives only once the counts have been exchanged, and must
 * add room for them without disturbing the local tree already in the mirror.  Transactional:
 * on failure the previous arrays are still installed and valid.  Only the live ranges move:
 * the local tree [0, local_live) and the installed foreign slots [MaxNodes, keep_nodes); the
 * local-only slab is kept in place when MaxNodes is unchanged.  Returns 1 on success, 0 on
 * failure.  Callers: force_tree_grow_foreign_storage only. */
int gpu_gravity_tree_grow_foreign(int min_nodes, int keep_nodes, int local_live, int quiet);

/* Nextnode[] is allocated in SharedSpace by force_treeallocate
 * (forcetree.cc).  This setter aliases soa->nextnode_aux to that pointer; no
 * separate buffer, no per-walk memcpy.  Pass NULL/0 from force_treefree to
 * clear the alias before the underlying buffer is freed. */
void gpu_gravity_tree_alias_nextnode(int *Nextnode_host, int n);

/* Free SharedSpace storage, plus the drift and moment-refresh pools keyed to it.
 * Called from force_treefree(), so the mirror lives exactly as long as the AoS tree
 * it derives from: it is reallocated once per tree epoch, not held for the run.
 * Nothing may read the mirror between a release and the next build — acquire() marks
 * the arrays valid without seeding them, so a read there sees uninitialized topology
 * rather than the NULL a stale-pointer check would catch. */
void gpu_gravity_tree_release(void);
/* Complete all in-flight staged-AoS LET SoA installs. */
long long gpu_let_install_soa_async_drain_all(void);
/* Logically retire the mirror and its currency/dirty state while retaining its
 * underlying SharedSpace allocations for reuse across lightweight repartitions. */
void gpu_gravity_tree_retire(void);

/* Accessors. Returns NULL pointers / 0 capacity when not held or stale. */
struct gpu_gravity_tree_soa_t *gpu_gravity_tree_soa(void);
int gpu_gravity_tree_capacity(void);
/* Backing slots excluding the unused top-node growth reserve. */
int gpu_gravity_tree_capacity_unpadded(void);
int gpu_gravity_tree_foreign_leaf_cap(void);
int gpu_gravity_tree_valid(void);
size_t gpu_gravity_tree_slab_bytes_for(int n, int foreign_cap);
/* The mirror slot of tree node `no`, or -1 when the mirror has none.  The node index range
 * (MaxNodes + AllocatedForeignNodes) can be larger than the mirror, so every host write into
 * the mirror is bounded by the mirror's own capacity through this one test. */
int gpu_gravity_tree_mirror_slot(int no);

/* GPU pre-walk drift kernel — replaces the host loop in
 * gpu_gravtree_walk_primary that called force_drift_node + mark_dirty per
 * stale-Ti_current node.  Mutates Nodes[]/Extnodes[] (UVM) and SoA mirrors
 * in a single kernel; no AoS->SoA reseed afterwards.  Returns 0 on success,
 * nonzero on internal error (SoA not ready). */
/* Sweep node geometry current, also rewriting the SoA mirror of nodes that
   are ALREADY at the target time. A host lazy drift advances a node without
   touching its mirror, so those two can disagree; the ordinary sweep skips
   such nodes and preserves the disagreement. Pass nonzero to pay for a full
   mirror rewrite instead of declining. */
int gpu_force_drift_nodes_ex(integertime time1, int refresh_mirrors_already_current, bool *canonical_apply_started = nullptr);
int gpu_force_drift_nodes(integertime time1);
void gpu_force_drift_release(void);
void gpu_gravtree_tables_release(void);   /* frees the drift/gravkick table mirror the walk TU keeps */

/* Record that the SoA+AoS node geometry is drifted to `ti` (snapshots the
 * current treebuild generation).  Called by the drift sweep on success so every
 * sweep caller records certification.  The stamp is read by
 * gpu_gravity_tree_nodes_current_at below, and is invalidated on SoA
 * realloc/free/rebuild. */
void gpu_gravity_soa_mark_drift_certified(integertime time1);

/* Record that the tree was BUILT current at `ti` (snapshots the treebuild
 * generation).  Called by the MAIN-STEP tree build only, after force_treebuild
 * returns and only when a full drift has proven the particles reached `ti`.
 * ⛔ Not from force_treebuild itself: that routine also builds group-local and
 * subset trees (subfind), whose geometry must never certify the step's device
 * consumers, and it cannot tell which kind of build it is being asked for. */
void gpu_gravity_tree_mark_born_current(integertime ti);

/* Retire both currency records.  Called by tree teardown: node arrays going
 * away must not leave a record claiming their geometry is current. */
void gpu_gravity_tree_invalidate_currency(void);

/* THE question a device consumer of node geometry should ask: is that geometry
 * current at `ti`?  True if the drift sweep certified it OR the tree was built
 * current at it, AND the mirror those records describe still exists.  Asking
 * only whether the drift sweep ran would miss a tree freshly built at `ti`, which
 * is fully current with no sweep at all.  The converse does not hold: a host tree
 * update (TreeUpdateHostBelowActive) on a reused tree advances only the nodes its
 * active elements reach, so after one only those nodes are current and this
 * answers false. */
int gpu_gravity_tree_nodes_current_at(integertime ti);

/* ============================================================================
 * THE NODE DIRTY SET — class-(a) mirror repair, O(Ndirty).
 *
 * `force_drift_node` advances a node's AoS geometry WITHOUT writing its device
 * mirror, so every such call leaves one node whose mirror is behind its own AoS.
 * Repairing that by sweeping the whole tree costs O(Nnodes) to fix a set measured
 * at ~9,200 nodes per rank per span -- 0.46% of the ~1.99M mirrors a sweep
 * rewrites. This records exactly which nodes are behind, so only those are redone.
 *
 * SAME ALGORITHM AS THE PARTICLE TOUCHED SET (mesh/neighbor_list.h), for the same
 * reason: a generation STAMP that is never cleared, a COMPACTED list that makes
 * the set enumerable in O(Ndirty), and an ATOMIC append cursor. A plain dirty BYTE
 * array cannot be enumerated without an O(Nnodes) scan -- which reintroduces the
 * cost being removed -- and an unsynchronised append list is a data race.
 * It is a separate INSTANCE, not shared storage: this one is owned by gravity
 * (force_drift_node has seven callers, six of them outside Mode-D) and its epoch
 * runs from a host advance until that node's mirror repair completes, a different
 * lifetime from the particle set's one-call span.
 *
 * CAPACITY is MaxNodes + AllocatedForeignNodes -- this rank's foreign storage,
 * which covers its live installed range; the same bound the device walk tests, and NOT the run-wide ceiling
 * MaxForeignNodes (the worst rank's import, deliberately generous). Foreign nodes
 * ARE dirtied in practice: 274 per rank per span, present in 91.5% of spans.
 * ========================================================================== */
/* HOST ONLY, storage and both sides of it: the host lazy drift claims, and the claims are
 * answered on the host before each device gravity walk.  No kernel may read the set; its
 * pages then never migrate, every step the host walk runs.
 *
 * What the answer reads, snapshotted once the claim phase is over.  `usable` is 0 when the
 * fail-safe fired this epoch or the storage is missing, and the caller must then sweep. */
struct gpu_node_dirty_view_t {
    const int *list;    /* [count] claimed node indices */
    int        count;
    int        cap;     /* the stamp range: index - base must lie in [0, cap) */
    int        base;    /* All.TreeNodeIndexBase */
    int        usable;
};
struct gpu_node_dirty_view_t gpu_node_dirty_view(void);
void gpu_node_dirty_begin_epoch(void);              /* the claims are ANSWERED: fresh epoch */
void gpu_node_dirty_claim(int no);                  /* host claim, from force_drift_node */
int  gpu_node_dirty_count(void);                    /* claims outstanding in this epoch */
void gpu_node_dirty_mark_unsafe(void);              /* a claimer lost track of a change: the next repair sweeps */
/* Bring every listed node current at `ti` -- drifting the ones behind it and publishing every
 * mirror field the gravity walk reads -- instead of sweeping the whole tree.  Defined beside
 * the sweep (gpu_force_drift.cc) because it runs the sweep's own per-node units.
 * 0 = the listed set stands at `ti`; 1 = the caller must take the full sweep. */
int  gpu_node_dirty_bring_gravity_current(integertime time1);
/* Rank-zero cumulative timings for nonempty repairs. The drift bracket includes the
 * inline pack (or direct publication), and pub covers the staged copy and scatter. */
void gpu_node_dirty_repair_diag(long long *calls, long long *nodes, double *fence_s, double *drift_s,
                               double *pub_s, double *modeb_s, long long *scatter_calls);
/* The per-node work of the sweep for an explicit list of node indices (mirror slot = index - base,
 * slot < cap): drift each listed node behind `time1` and publish its mirror.  0 = done, 1 = the
 * caller must sweep instead.  Called only by the device tree update, with the claim list it wrote on the
 * device in its own scratch block -- never with the host's node dirty set, which the host answers above. */
int  gpu_device_node_list_bring_current(const int *list, int n, int base, int cap, integertime time1);
/* Unique device-only list. Optional drifted[i] selects full Mode-B publication.
 * Marks canonical_apply_started before launching drift, which can fold pending kicks.
 * Returns 1 for a preflight refusal and 2 for invalid state or a device error. */
int gpu_device_node_list_bring_current_device(const int *list, int n, integertime time1,
                                              unsigned char *drifted, bool certified, bool &canonical_apply_started);
#ifdef KOKKOS_VERSION
/* Bounded local sparse kick. The host reads the same gate after the receipt fence. */
struct ForceKickClaims {
    int count, top_count, invalid, overflow, rows, validated, drifted, drift_failed;
    int modeb_counts[2];
    int modeb_inline;

    KOKKOS_INLINE_FUNCTION bool claimed(int nactive) const
    {
        return !invalid && !overflow && rows == nactive;
    }

    KOKKOS_INLINE_FUNCTION bool ready(int nactive) const
    {
        return claimed(nactive) && validated == count;
    }
};

struct DriftKickTableView;
bool gpu_force_kick_prepare_sparse_drift(struct DriftKickTableView &tables, bool certified);
int gpu_force_kick_peek_launch_error(const char *tag, int n);
int gpu_force_kick_enqueue_sparse_drift(const Kokkos::DefaultExecutionSpace &exec,
    const struct gpu_gravity_tree_soa_t &mirror, const int *list, const int *pending, int cap,
    int base, int nodes, int nactive, integertime ti, unsigned char *drifted, bool certified,
    struct DriftKickTableView tables, double max_radius, struct ForceKickClaims *claims,
    bool &canonical_apply_started);
#endif
/* Device-only preflight and drift for the bounded local hmax receipt.
 * The caller drains this execution instance before accepting the status. */
struct GpuHmaxTinyGuard {
    int count, overflow, invalid, drift_failed, validated, drifted;
};
#ifdef KOKKOS_VERSION
bool gpu_hmax_enqueue_tiny_claim_drift(const Kokkos::DefaultExecutionSpace &exec, const int *active, int nactive,
                                       const struct particle_data *particles, int *claimed, int cap, int depth,
                                       int stamp, integertime ti, struct GpuHmaxTinyGuard *status);
int gpu_hmax_enqueue_remote_claim_drift(const Kokkos::DefaultExecutionSpace &exec,
    const struct gpu_gravity_tree_soa_t &tree, const struct DomainHmaxPacked *records, int count,
    int *claimed, int cap, int depth, int base, int ntop, int stamp, integertime ti,
    bool certified, struct DriftKickTableView tables, double max_radius, struct GpuHmaxTinyGuard *status,
    bool &canonical_apply_started);
#endif
/* Publish the listed nodes' mirrors again from their canonical state, without drifting: for a caller that changed the
 * canonical fields of a list it brought current above.  0 = done, 1 = no mirror or an index outside it. */
int  gpu_device_node_list_publish(const int *list, int n, int base, int cap);
/* The kernel-length update (force_update_hmax) on the device, local part: bring the active chains current, raise their
 * bands, and list the changed top-level nodes in DomainList / DomainNumChanged (a device-written buffer, released by
 * gpu_force_update_hmax_release); when reach_records is non-NULL, copy one record per active element into it (in
 * ActiveParticleList order) for the host's source-reach-map test.  It takes two fresh GlobFlag values, the second the
 * stamp of the changed-node list, so a caller adding to the list afterwards dedupes against GlobFlag as it stands.
 * 0 = taken (done, or stopped through endrun with nothing to send: the caller still joins the exchange); 1 = not taken
 * (no node has changed; the caller runs the host form).  The release, after the exchange, publishes the drifted nodes'
 * mirrors and frees the list. */
enum { GPU_HMAX_CLAIM_OVERFLOW = 2 };
int gpu_force_update_hmax_local(void);
/* A completed local tiny receipt reports its record count, or -1 if absent. */
int gpu_force_hmax_tiny_receipt_records(void);
int gpu_force_hmax_reach_changed(int no);
int gpu_force_hmax_reach_changed_slot(int slot, int no);
int  gpu_force_update_hmax_available(void);   /* 1 when the local part runs on the device (GPU_TREE_PASSES_ON_DEVICE, not a host backend) */
/* The per-type bands of a fresh tree on the device (force_refresh_hmax_per_type_host's result): 0 = done, 1 = not taken. */
int  gpu_refresh_hmax_per_type(int numnodestree);
/* Discrete-HBM SoA-first variant: raises per-type bands on GPU into soa->hmax_per_type (0 host XNACK
 * reads of P[] and 0 GPU XNACK reads/writes of AoS), then copies compact bands D2H into Extnodes_base. */
int  gpu_refresh_hmax_per_type_soa(int numnodestree);
int  gpu_refresh_hmax_per_type_soa_device_only(int numnodestree, int complete = 1);
void gpu_force_update_hmax_release(void);
void gpu_node_dirty_grow_to(int cap);   /* keep the set as large as the mirror when foreign storage grows */
void gpu_node_dirty_release(void);
long long gpu_node_dirty_unsafe_events(void);   /* fail-safe firings, run-total; a silent
                                                   permanent revert to sweeping must be visible */

/* Is the device-visible geometry safe for a ONEWAY walk that WIDENS ON OPEN?
 *
 * Deliberately NOT gpu_gravity_tree_nodes_current_at(): that certifies "every
 * mirror is current", which widen-on-open does not need and cannot achieve --
 * reusing it would either keep forcing the sweep or silently weaken its meaning
 * for gravity and the other sweep callers, none of which widen. This is an
 * ADDITIONAL predicate, never a redefinition. */
int  gpu_gravity_tree_oneway_safe_at(integertime ti);


/* GPU moment-refresh kernel. Computes local-tree node moments
 * (mass, COM, vs, hmax, vmax, divVmax, maxsoft, bitflags + all conditional
 * payloads) directly on the device, using dependency-counter atomics on
 * device-local scratch and bulk seed of the SharedSpace SoA.
 *
 * After the kernel returns, the SoA is fully populated for nodes
 * [TreeNodeIndexBase, TreeNodeIndexBase+Numnodestree) AND the Nodes[]/Extnodes[] AoS arrays
 * are written back so that the CPU pseudo-particle path
 * (force_exchange_pseudodata + force_treeupdate_pseudos) sees identical
 * values to what it would have produced.
 *
 * `active_root_node` reserved for a future subtree-hint optimization. Initial
 * callers pass -1 (= whole tree from TreeNodeIndexBase..TreeNodeIndexBase+Numnodestree).
 *
 * Returns 0 on success, nonzero on failure (allocation, bad state, etc). */
int gpu_moment_refresh(int active_root_node);
int gpu_moment_refresh_ex(int active_root_node, int writeback_aos, int complete = 1, int keep_internal_singleton = 0);
/* Fused zero-XNACK SoA->AoS writeback on discrete non-coherent GPUs: packs complete
 * Nodes_base[0..n) + Extnodes_base[0..n) on device in 65536-node HBM chunks and DMAs D2H
 * directly into host-resident AoS without any GPU kernel touching Nodes_base/Extnodes_base.
 * Returns 0 on success, nonzero if declined/failed (caller falls back to direct path). */
int gpu_tree_materialize_aos_direct(int n);
int gpu_tree_writeback_all_to_aos_staged(int n, int include_hmax_per_type, int complete = 1);
/* SSOT predicate: 1 when discrete non-coherent HBM GPU should keep Nodes_base/Extnodes_base
 * host-resident during force_treebuild and use staged H2D/D2H transfers instead of GPU UVM touches. */
int gpu_tree_uses_staged_aos_writeback(void);

/* Free the persistent gpu_moment_refresh scratch pools (source-input buffers +
 * Father mirror).  Reached through gpu_gravity_tree_release(), so these pools
 * follow the tree epoch: dropped when the tree is freed, regrown by the next
 * refresh. */
void gpu_moment_refresh_release(void);

/* Read-only view of the per-particle precomputed RT/sink/CR source inputs populated by
 * gpu_moment_refresh() for the current build, reused directly by GPU LET packing without
 * re-evaluating host physics callbacks or invalidating the GPU particles arena. */
struct gpu_moment_refresh_precomputed_view_t {
    int npart;
    int valid;
#ifdef RT_USE_GRAVTREE
    const MyFloat *src_lum;             /* [npart * N_RT_FREQ_BINS] */
#ifdef CHIMES_STELLAR_FLUXES
    const double  *src_lum_G0;          /* [npart * CHIMES_LOCAL_UV_NBINS] */
    const double  *src_lum_ion;         /* [npart * CHIMES_LOCAL_UV_NBINS] */
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
    const MyFloat       *bh_lum;        /* [npart] */
    const Vec3<MyFloat> *bh_angle;      /* [npart] */
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    const MyFloat *cr_inject;           /* [npart] */
#endif
};
struct gpu_moment_refresh_precomputed_view_t gpu_moment_refresh_precomputed_view(void);

/* Bulk write SoA[k=0..n) back into Nodes[TreeNodeIndexBase+k] / Extnodes[TreeNodeIndexBase+k].
 * Invokes from gpu_moment_refresh(); declared here so unit-test scaffolding
 * could call it directly. Caller must have a valid SoA acquired. */
void gpu_moment_writeback_to_aos(int n);

/* Snapshot Nodes_base[k].u.suns[0..7] for k in [0..n) into the
 * SoA's suns_backup buffer.  MUST be called BEFORE force_update_node_recursive
 * overwrites the union with the d struct.  Idempotent; safe to call multiple
 * times during the force_treebuild retry loop (each call refreshes from AoS).
 * Allocates the suns_backup buffer on first use if needed. */
struct GpuTreeTopologySeed {
    MyFloat len;
    MyFloat center[3];
    int suns_rel[8];
    int leaf;  /* -1 for internal top nodes */
};
int gpu_gravity_tree_trim_top_seed();
/* Returns 1 when the relative device seed was already resident. */
int gpu_nextnode_backup_suns(int n, const struct GpuTreeTopologySeed *seed, uint64_t skeleton);

/* GPU nextnode-threading kernel.  Recomputes the DFS pre-order
 * `nextnode` link for each internal node (in soa->nextnode + AoS Nodes[].u.d.nextnode)
 * and `Nextnode` for each particle / pseudo-particle (in soa->nextnode_aux + AoS Nextnode[]).
 * Inputs: SoA's suns_backup (populated via gpu_nextnode_backup_suns), sibling[].
 * Returns 0 on success, nonzero on failure. */
int gpu_nextnode_thread(void);
int gpu_nextnode_thread_ex(int writeback_aos, int complete = 1);
int gpu_nextnode_writeback_aos(int n);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Compact read-only host-DRAM mirror of local + foreign LET gravity nodes for
 * host gravity walks (force_treeevaluate + force_treeevaluate_ewald_correction)
 * when GPU_TREE_NODE_ARRAYS_PLACEMENT == 2 places canonical Nodes[]/Extnodes[]
 * in device HBM. Zero allocation on CPU-only or host-placed GPU builds; lazily
 * GPU-packed into GIZMO_KOKKOS_PINNED_HOST_SPACE (0 B device HBM, zero
 * MPI_Allreduce on rank-local lazy path) and read without mutating canonical
 * Nodes[]/Extnodes[] (read-only SSOT node_motion_prediction).
 * ========================================================================== */
struct alignas(64) GravHostNode {
    /* Cache line 0 (64 B): hot opening-criterion geometry + monopole */
    double center[3];
    double len;
    double s[3];
    double mass;
    /* Cache line 1 (64 B): traversal, drift clock, kick check, foreign-leaf identity */
    double maxsoft;
    double vmax;
    integertime ti_current;
    integertime ti_lastkicked;
    int nextnode;
    int sibling;
    unsigned int bitflags;
    int fl_tag;
    int fl_type;
    int pad_;
    double fl_soft;
    /* Cache line 2+: velocity/kick motion + optional physics payloads */
    double fl_zeta;
    double vs[3];
    double dp[3];
    long N_part;
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    MyIDType fl_id;
#endif
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    MyFloat gasmass;
#endif
#ifdef RT_USE_GRAVTREE
    MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
    double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS];
    double chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    Vec3<MyFloat>  rt_source_lum_s;
    Vec3<MyFloat>  rt_source_lum_vs;
    Vec3<MyDouble> rt_source_lum_dp;
#endif
#ifdef SINK_PHOTONMOMENTUM
    MyFloat       sink_lum;
    Vec3<MyFloat> sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    MyFloat cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    MyFloat       sink_mass;
    Vec3<MyFloat> sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    Vec3<MyFloat>  sink_vel;
    Vec3<MyDouble> sink_dp;
    int            N_SINK;
#endif
#if defined(SPECIAL_POINT_MOTION)
    Vec3<MyFloat> sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    MyFloat MaxFeedbackVel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    SymmetricTensor2<MyFloat> tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyFloat        mass_dm;
    Vec3<MyFloat>  s_dm;
    Vec3<MyFloat>  vs_dm;
    Vec3<MyDouble> dp_dm;
#endif
};

struct GravHostTreeView {
    const GravHostNode *nodes;
    int tree_base;
    int max_nodes;
    int num_local;
    int num_foreign;
};

static inline const GravHostNode *grav_host_node_ptr(const GravHostTreeView *gv, int no)
{
    if(!gv || !gv->nodes) {return NULL;}
    const int off = no - gv->tree_base;
    if(off >= 0 && off < gv->num_local) {return &gv->nodes[off];}
    const int foff = off - gv->max_nodes;
    if(foff >= 0 && foff < gv->num_foreign) {return &gv->nodes[gv->num_local + foff];}
    return NULL;
}

#ifdef __cplusplus
extern "C" {
#endif
void grav_host_tree_ensure_built(int host_candidates);
const struct GravHostTreeView *grav_host_tree_view_if_ready(void);
int  grav_host_tree_is_active(void);
void grav_host_tree_invalidate(void);
void grav_host_tree_free(void);
void grav_host_tree_sync_node(int no);
void grav_host_tree_sync_nodes(const int *nodes, int n);
void grav_host_tree_sync_nodes_from_device(const int *node_list_dev, int n, const int *node_list_host);
void grav_host_tree_set_nextnode(int no, int new_nextnode);
void grav_host_tree_set_sibling(int no, int new_sibling);
void grav_host_tree_set_bitflags(int no, unsigned int new_bitflags);
void grav_host_tree_set_foreign_leaf_tag(int no, int new_tag);

/* S3 same-node GPU gravity work-lease slab descriptors & node-local handshake (OTH-08). */
struct gpu_gravity_tree_slab_desc_t {
    const void *walk_slab;    size_t walk_bytes;    size_t walk_hot_bytes;
    const void *build_slab;   size_t build_bytes;
    const void *foreign_slab; size_t foreign_bytes;
    const int  *node_nextnode_slab; size_t node_nextnode_bytes;
    uint64_t    walk_ipc_gen;
    uint64_t    build_ipc_gen;
    uint64_t    foreign_ipc_gen;
    int         slabs_are_raw_ipc;
    int nnodes;
    int suns_cap;
    int foreign_cap;
};
struct gpu_gravity_tree_walk_field_span_t {
    size_t byte_offset;    /* offset within walk_slab */
    size_t elem_bytes;     /* per-node stride in bytes (sizeof(T) * multiplicity) */
    int    is_drift_mutable; /* 1 if gpu_foreign_node_drift_in_mirror writes this field */
};
int  gpu_gravity_tree_get_slab_desc(struct gpu_gravity_tree_slab_desc_t *out);
int  gpu_gravity_tree_walk_hot_field_spans(int n, int suns_cap, int foreign_cap,
                                           struct gpu_gravity_tree_walk_field_span_t *out, int max_out);
int  gpu_gravity_tree_slabs_are_raw_ipc(void);
void gpu_gravity_tree_mark_slab_ipc_exported(int slab_kind); /* 0=walk, 1=build, 2=foreign */
void gpu_gravtree_s3_retire_external_ipc_ptr(void *ptr);
uint64_t gpu_tree_foreign_mutation_generation(void);
void     gpu_tree_note_foreign_mutation(void);
uint64_t gpu_tree_local_static_mutation_generation(void);
void     gpu_tree_note_local_static_mutation(void);
uint64_t gpu_tree_nextnode_mutation_generation(void);
void     gpu_tree_note_nextnode_mutation(void);
void     gpu_tree_note_nextnode_mutation_device(void);
void     gpu_tree_note_topleaf_patch(int mirror_slot);
int      gpu_tree_topleaf_patch_hi_for_gen(long treebuild_gen);
int  gpu_gravity_tree_rebind_soa(int n, int suns_cap, int foreign_cap,
                                 void *walk_base, void *build_base, void *foreign_base,
                                 int *node_nextnode_base, int *nextnode_aux,
                                 struct gpu_gravity_tree_soa_t *out_soa);
void gpu_gravtree_s3_node_entry(const int *idx, int local_n_active);
void gpu_gravtree_s3_node_finish(void);
void gpu_gravtree_s3_report_window(long long call_count);
void gpu_gravtree_s3_shutdown_release(void);

/* Device-safe O(1)/O(depth) single-node and ancestor-chain helpers for raw DeviceSpace TreeSoA. */
struct GpuTreeChainNode {
    int           no;
    int           father;
    unsigned int  bitflags;
    Vec3<MyFloat> center;
    MyFloat       len;
    MyGravFloat   vmax;
    MyGravFloat   hmax;
    MyFloat       hmax_per_type[6];
};
int  gpu_tree_walk_chain_read_dev(int start_no, struct GpuTreeChainNode *out, int max_depth, int *n_out);
void gpu_tree_note_type_presence_dev(int start_no, unsigned int type_bit);
int  gpu_tree_raise_node_hmax_dev(int father_no, MyFloat parent_hmax, int ptype, MyFloat htmp, MyFloat *new_hmax_out);
void gpu_tree_soa_raise_vmax_dev(int no, MyFloat vmax_aos);
void gpu_tree_soa_raise_len_dev(int no, MyFloat len_aos);
void gpu_tree_soa_mark_kick_dev(int no, MyFloat vmax_aos);
void gpu_tree_soa_raise_hmax_typed_dev(int no, int type, MyFloat rad, int scalar_eligible, MyFloat scalar_rad);
void gpu_tree_soa_set_sibling_dev(int slot, int val);
void gpu_tree_soa_set_bitflags_dev(int slot, unsigned int val);
void gpu_tree_soa_set_foreign_leaf_tag_dev(int fslot, int val);
void gpu_tree_sync_sparse_kicks_to_soa_dev(const int *slots, const MyFloat *vmaxs, int n_kicked);
int  gpu_tree_read_suns_backup_dev(int no, int suns_out[8]);
int  gpu_gravity_tree_read_mode_b_node_dev(struct ModeBHostNode *out, int slot);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
struct let_install_dev_peer;
struct let_install_dev_block;
struct let_wire_kind_sizes;
struct GpuLetInstallPipeline;
/* With pipeline and pending supplied, a pending install borrows its input
 * window and descriptors until query returns true. The final result then uses
 * the synchronous install's status codes. Close after draining the installer. */
long long gpu_let_install_direct_chunks(const unsigned char *buf, size_t bytes,
    const let_install_dev_peer *peers, int np, const let_install_dev_block *blocks, int nb,
    integertime ti, let_wire_kind_sizes sizes, int id_cap, int *remote_ids, int remote_cap,
    GpuLetInstallPipeline **pipeline = nullptr, bool *pending = nullptr);
bool gpu_let_install_window_query(GpuLetInstallPipeline *pipeline, long long &result);
void gpu_let_install_pipeline_close(GpuLetInstallPipeline *pipeline);
#endif

#endif /* GIZMO_GPU_GRAVITY_TREE_H */
