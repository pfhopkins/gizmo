/* gpu_pseudo_update.h
 *
 * GPU/SoA-native replacements for the three CPU end-game stages that run
 * after gpu_topology_writeback_d_to_aos in force_treebuild (and in
 * force_refresh_node_moments):
 *
 *   6.7a  gpu_force_flag_localnodes()    replaces force_flag_localnodes()
 *   6.7b  gpu_scatter_pseudo_to_soa()    post-exchange AoS→SoA scatter
 *   6.7c  gpu_topnode_moment_resum()     replaces force_treeupdate_pseudos()
 *
 * The trailing gpu_gravity_tree_mark_all_dirty() call and the entire
 * mark_dirty/dirty_/seed_dirty_ machinery have been removed.
 * The SoA stays authoritative throughout: build kernels populate it, the
 * GPU drift kernel updates it in-place per stale-Ti_current node.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef GIZMO_GPU_PSEUDO_UPDATE_H
#define GIZMO_GPU_PSEUDO_UPDATE_H

#include "forcetree.h"


#ifdef __cplusplus
extern "C" {
#endif

/* Apply a sorted slot map and publish the final links for the touched slots.
 * Returns 1 on success, 0 on decline, -1 after a failed mutating launch. */
int gpu_tree_remap_walk_pointers(const int *keys, const int *vals, int npairs,
                                int part_scan_end, int pseudo_base, int n_pseudo,
                                int n_local, int n_foreign, int max_nodes,
                                const int *slot_indices, const int *slot_next_vals, int nslots);

/* Reset every foreign topleaf's nextnode back to its pseudo-particle index and clear
 * BITFLAG_SUBTREE_NOT_IMPORTED on GPU so a fresh let_run_exchange() can run cleanly
 * on a refitted standing local tree. Returns 0 on success, 1 on decline/error. */
int gpu_topology_reset_foreign_topleaves_for_fresh_let(void);

/* Validate Father[] for split parents and merge survivors on GPU (do_insert == 0), or
 * validate, gather parent nodes (<4 KB D2H), and splice split daughters into Nextnode[]/Father[]
 * on GPU (do_insert != 0) with zero host XNACK touches.
 * Returns 1 on success, 0 on pre-launch decline/invalid Father[], -1 after a failed mutating launch. */
int gpu_tree_check_and_insert_splits(const int *split_parents, const int *split_daughters, int n_splits,
                                     const int *merge_survivors, int n_merges,
                                     int *split_parent_nodes_out, int *merge_parent_nodes_out,
                                     int do_insert);

/* Device-parallel whole-tree walk-link & Father[] compaction for preserve-tree rearrange:
 * reconstructs dense d_o2n[0..orig_npart) and d_n2o[0..new_npart) on GPU from sparse O(K)
 * moved pairs, resolves Nextnode[], Father[], node nextnode/sibling, and suns_backup[] in
 * O(1) GPU launches, gathers moved_old_father_out[0..n_sparse_o2n) (<8 KB D2H), and records
 * exact (old_head, new_head) pairs for eliminated suns_backup[] octant heads.
 * Returns 1 on success, 0 on pre-launch decline, -1 after a failed mutating launch. */
int gpu_tree_remap_compaction(const int *sparse_o2n_idx, const int *sparse_o2n_val, int n_sparse_o2n,
                              const int *sparse_n2o_idx, const int *sparse_n2o_val, int n_sparse_n2o,
                              int orig_npart, int new_npart,
                              int part_scan_end, int pseudo_base, int n_pseudo,
                              int n_local, int n_foreign, int max_nodes,
                              int *moved_old_father_out,
                              int *elim_head_keys_out, int *elim_head_vals_out,
                              int elim_head_cap, int *n_elim_heads_out);

/* Bitflag pass.  Three GPU parallel_for waves up father_soa:
 *   1. BITFLAG_TOPLEVEL              from each DomainNodeIndex[i]
 *   2. BITFLAG_INTERNAL_TOPLEVEL     from parent of each DomainNodeIndex[i]
 *   3. BITFLAG_DEPENDS_ON_LOCAL_ELEMENT  from each ThisTask-owned topleaf
 * Then mirrors bitflags_soa[0..NTopnodes) → Nodes[].u.d.bitflags (AoS) so
 * that force_exchange_pseudodata (still CPU) can read correct
 * bitflags from AoS.  Replaces force_flag_localnodes().  Returns 0 on
 * success. */
int gpu_force_flag_localnodes(void);

/* After force_exchange_pseudodata() has scattered foreign-rank
 * pseudo moments into AoS Nodes[], copy them into the corresponding SoA
 * slots so the SoA is authoritative for all topleaf nodes.  O(NTopleaves)
 * CPU loop.  Returns 0 on success. */
int gpu_scatter_pseudo_to_soa(void);

struct GpuPseudoTopNode {
    NODE node;
    extNODE ext;
    int particle_successor;   /* successor of a direct particle child, or INT_MIN */
};

/* Local snapshot in DomainStartList segment order during pseudo publication. */
const GpuPseudoTopNode *force_exchange_pseudodata_owned_nodes(size_t *count);

struct GpuPseudoTopGeometry {
    Vec3<MyFloat> center;
    MyFloat len;
};

/*! Pseudo-particle exchange wire format.  Lifted to file scope so
 *  the issue/complete halves of force_exchange_pseudodata can share the type
 *  across the LET overlap window. */
struct DomainNODE
    {
        Vec3<MyFloat> s;
        Vec3<MyFloat> vs;
        MyFloat mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        MyFloat gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        MyFloat dustmass;
#endif
        MyFloat hmax;
        MyFloat hmax_per_type[6];   /* cross-rank per-type h band (mirror of Extnodes.hmax_per_type) */
        /* The owner's sidelength for this top-leaf.  Every rank builds the top tree to the same
           nominal geometry, but the owner may have grown this leaf to cover a particle it kept there
           after the particle drifted out of the leaf's nominal cube.  That growth is not a function of
           anything else on the wire -- unlike the drift growth, which every rank reproduces from vmax
           by the same rule -- so without it a remote walk can accept the nominal box and be wrong. */
        MyFloat len;
        MyFloat vmax;
        MyFloat divVmax;
        long N_part;
        MyFloat maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        MyFloat cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
        MyFloat stellar_lum[N_RT_FREQ_BINS];
#ifdef CHIMES_STELLAR_FLUXES
        double chimes_stellar_lum_G0[CHIMES_LOCAL_UV_NBINS];
        double chimes_stellar_lum_ion[CHIMES_LOCAL_UV_NBINS];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        Vec3<MyFloat> rt_source_lum_s;
        Vec3<MyFloat> rt_source_lum_vs;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        SymmetricTensor2<MyFloat> tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
        Vec3<MyFloat> s_dm;
        Vec3<MyFloat> vs_dm;
        MyFloat mass_dm;
#endif
        unsigned int bitflags;
#ifdef PAD_STRUCTURES
        int pad[3];
#endif
    };

#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
/* Sparse side-stream record for top-leaves with non-default sink moments:
 * avoids shipping 64-120 B of sink fields on >99.9% of dark top-leaves while
 * preserving value-identical unpacked Nodes[] moments across all configs. */
struct DomainSINK
    {
        int leaf_idx;
#ifdef SINK_PHOTONMOMENTUM
        MyFloat sink_lum;
        Vec3<MyFloat> sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
        MyFloat sink_mass;
        Vec3<MyFloat> sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
        int N_SINK;
        Vec3<MyFloat> sink_vel;
#ifdef SPECIAL_POINT_MOTION
        Vec3<MyFloat> sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
        MyFloat MaxFeedbackVel;
#endif
#endif
#endif
    };

#endif

#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
KOKKOS_INLINE_FUNCTION void domain_sink_set_default(struct NODE &nd)
{
#ifdef SINK_PHOTONMOMENTUM
    nd.sink_lum = (MyFloat)0;
    nd.sink_lum_grad = Vec3<MyFloat>{(MyFloat)0, (MyFloat)0, (MyFloat)1};
#endif
#ifdef SINK_CALC_DISTANCES
    nd.sink_mass = (MyFloat)0;
    nd.sink_pos = Vec3<MyFloat>{};
#if defined(SINK_NODE_MOTION_TRACKED)
    nd.N_SINK = 0;
    nd.sink_vel = Vec3<MyFloat>{};
#ifdef SPECIAL_POINT_MOTION
    nd.sink_acc = Vec3<MyFloat>{};
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    nd.MaxFeedbackVel = (MyFloat)0;
#endif
#endif
#endif
}

KOKKOS_INLINE_FUNCTION void pseudo_apply_domain_sink(NODE &node, const DomainSINK &ds)
{
#ifdef SINK_PHOTONMOMENTUM
    node.sink_lum = ds.sink_lum;
    node.sink_lum_grad = ds.sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    node.sink_mass = ds.sink_mass;
    node.sink_pos = ds.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    node.sink_vel = ds.sink_vel;
    node.N_SINK = ds.N_SINK;
#ifdef SPECIAL_POINT_MOTION
    node.sink_acc = ds.sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    node.MaxFeedbackVel = ds.MaxFeedbackVel;
#endif
#endif
#endif
}
#endif

/* Use the same moment conversion and flag merge for the host and device copies. */
KOKKOS_INLINE_FUNCTION void pseudo_apply_domain_moment(NODE &node, extNODE &ext, const DomainNODE &dm)
{
    node.u.d.s = dm.s;
    ext.vs = dm.vs;
    node.u.d.mass = dm.mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    node.gasmass = dm.gasmass;
#endif
    ext.hmax = dm.hmax;
    for(int t = 0; t < 6; t++) ext.hmax_per_type[t] = dm.hmax_per_type[t];
    /* The receiver's own copy is the nominal cube, so the maximum is the owner's value;
       taken as a maximum rather than an assignment so the node can only ever bound more
       of its contents, never less. */
    if(dm.len > node.len) {node.len = dm.len;}
    ext.vmax = dm.vmax;
    ext.divVmax = dm.divVmax;
    node.N_part = dm.N_part;
    /* The type-presence bits mean "present AND owned here"; this top-leaf is
     * another rank's, so ours are cleared rather than imported.  The remote
     * multiple-particles bit is the only thing taken from the wire. */
    node.u.d.bitflags = (node.u.d.bitflags
                                & (~((1 << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK)))
                             | (dm.bitflags & ((1 << BITFLAG_MULTIPLEPARTICLES)));
#ifdef STELLAR_DILATION_LOCAL_FRAME
    node.u.d.bitflags &= ~(1u << BITFLAG_PURE_TYPE4_NODE);
    if(NODE_TYPE_PRESENCE(dm.bitflags) == (1u << 4)) {
        node.u.d.bitflags |= (1u << BITFLAG_PURE_TYPE4_NODE);
    }
#endif
    node.maxsoft = dm.maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    node.cr_injection = dm.cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    int k; for(k=0;k<N_RT_FREQ_BINS;k++) {node.stellar_lum[k] = dm.stellar_lum[k];}
#ifdef CHIMES_STELLAR_FLUXES
    for (k = 0; k < CHIMES_LOCAL_UV_NBINS; k++)
    {
        node.chimes_stellar_lum_G0[k] = dm.chimes_stellar_lum_G0[k];
        node.chimes_stellar_lum_ion[k] = dm.chimes_stellar_lum_ion[k];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    node.rt_source_lum_s = dm.rt_source_lum_s;
    ext.rt_source_lum_vs = dm.rt_source_lum_vs;
#endif
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
    domain_sink_set_default(node);
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    node.tidal_tensorps_prevstep = dm.tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    node.s_dm = dm.s_dm;
    node.mass_dm = dm.mass_dm;
    ext.vs_dm = dm.vs_dm;
#endif
}

struct GpuPseudoForeignSlot {
    int node_slot;
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
    int sink_index;
#endif
};

int gpu_gather_owned_pseudo_nodes(const int *slots, GpuPseudoTopNode *host, int count);
int gpu_gather_pseudo_top_geometry(GpuPseudoTopGeometry *host);
int gpu_scatter_foreign_pseudo_nodes(const GpuPseudoForeignSlot *slots, const DomainNODE *moments,
                                    int own_start, int own_count, int foreign_count, bool defer
#if defined(SINK_CALC_DISTANCES) || defined(SINK_PHOTONMOMENTUM)
                                    , const DomainSINK *sinks, size_t sink_count
#endif
                                    );

/* Mirror a contiguous batch of `n` imported decoded records starting at absolute node index
 * `no_first` into the SoA `m`, streaming one field array at a time. */
struct gpu_gravity_tree_soa_t;
struct LETNodeWire;
void gpu_mirror_publish_imported_batch(struct gpu_gravity_tree_soa_t *m, int no_first,
                                       const struct LETNodeWire *recs, int n);
void gpu_mirror_publish_imported_node(struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec);
/* The LET install's decode-and-store pass on the device (GPU_TREE_PASSES_ON_DEVICE): -1 = every block installed, >= 0 = the lowest
   failing block, -2 = not taken (no device copy; nothing written), -3 = device failure (controlled stop requested; slots may be
   partially written, caller must not fall back to host install). */
struct let_install_block;
struct let_wire_kind_sizes;
long long gpu_let_install_blocks(const unsigned char *recv_buf, size_t recv_bytes, const struct let_install_block *blocks, int nblocks,
                                 integertime ti_build, struct let_wire_kind_sizes kind_sizes, int foreign_id_cap,
                                 int *foreign_remote_id_host, int foreign_remote_id_cap);

/* Concurrent split-install for discrete non-coherent GPUs (!GPU_TREE_PASSES_ON_DEVICE):
 * gpu_let_install_soa_async_begin() uploads the window's wire bytes and launches an asynchronous
 * device kernel that decodes/relinks directly into HBM tree SoA (zero writes to host AoS),
 * returning 1 when launched so host OpenMP can concurrently decode host AoS, 0 on decline, or
 * -3 on controlled stop. Prepare before posting the windows, then drain before ending the
 * exchange. gpu_let_install_soa_async_finish() returns -1 (all OK), >=0 (lowest bad block),
 * or -3 (device failure). */
void gpu_let_install_soa_async_prepare(size_t max_win_wire_bytes, size_t max_win_blocks,
                                       int foreign_slots_needed, int recv_buf_is_pinned);
void gpu_let_install_soa_async_exchange_end(void);
int       gpu_let_install_soa_async_begin(const unsigned char *recv_buf, size_t recv_bytes,
                                          const struct let_install_block *blocks, int nblocks,
                                           integertime ti_build, struct let_wire_kind_sizes kind_sizes,
                                           int recv_buf_is_pinned);
long long gpu_let_install_soa_async_finish(void);
int       gpu_let_foreign_device_resident_supported(void);
int       gpu_let_install_soa_async_remote_ids_from_host(int slot0, const int *src, int n);
int       gpu_let_soa_async_remote_id_cap(void);

/* SoA-native targeted LET shortfall patching (OTH-03): inspect, sender-gather, and receiver-install
 * operate directly on HBM mirror slots without materializing whole-tree host local/foreign AoS. */
struct GpuLetPatchShortfallInfo {
    unsigned int bitflags;
    int sibling;
    int nextnode;
    int foreign_leaf_tag;
    int remote_id;
    int valid;
};

struct GpuLetPatchParentInfo {
    int sibling;
    int nextnode;
    int suns[8];
    int valid;
};

struct GpuLetPatchParentOp {
    int foreign_no;
    int new_nextnode;
    int is_topleaf;
};

struct GpuLetPatchDeferredKick {
    int abs_idx;
    integertime ti_kick;
    MyDouble dp[3];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    MyDouble rt_dp[3];
#endif
#ifdef DM_SCALARFIELD_SCREENING
    MyDouble dp_dm[3];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    MyDouble sink_dp[3];
#endif
};

int  gpu_let_patch_fold_kicks_soa(const struct GpuLetPatchDeferredKick *kicks, int n_kicks);

int  gpu_let_patch_inspect_shortfalls(const int *local_nodes, int n_local, int remote_ids_on_host,
                                      struct GpuLetPatchShortfallInfo *out_info);
int  gpu_let_patch_gather_parents(const int *parent_nos, int n_parents,
                                  struct GpuLetPatchParentInfo *out_parents);
int  gpu_let_patch_gather_nodes(const int *node_nos, int n_nodes,
                                struct NODE *out_nodes, struct extNODE *out_ext, int *out_valid);
int  gpu_let_patch_install_supported(void);
int  gpu_let_patch_install_begin_reserve(int n_wires, int n_parents);
void gpu_let_patch_install_end_reserve(void);
int  gpu_let_patch_install_soa(const int *wire_abs_idx, const struct LETNodeWire *wires, int n_wires,
                               const struct GpuLetPatchParentOp *parents, int n_parents,
                               int write_dev_remote_ids);

/* Rebuild host foreign records from the device mirror when lazy LET install is
 * active.  The remote-id sidecar is copied back with the same operation. */
int gpu_let_materialize_foreign_aos_from_soa(int n_foreign, int *remote_id_host, int remote_id_cap);
int gpu_let_materialize_foreign_aos_range_from_soa(int first, int n_foreign, int *remote_id_host, int remote_id_cap);

/* Wave 3 zero-H2D device LET install directly from a DeviceSpace receive buffer (d_recv_buf).
 * Host cuts blocks from tiny headers only (never touches received wire payload); GPU validates
 * all kind bytes, span alignment, and trailing zero padding, plans exact per-block byte offsets,
 * and decodes/relinks/installs into Nodes[], Extnodes[], ForeignLeaf*, g_foreign_remote_id,
 * and the GPU tree SoA mirror in one fenced sequence.
 *
 * Returns:
 *   -1 : all peers and blocks installed cleanly.
 *   >=0: lowest failing decode/link block index (*bad_peer_out == -1).
 *   -2 : device scratch allocation declined (nothing written; caller may fall back to host).
 *   -3 : device fault / controlled stop requested (slots may be partially written).
 *   -4 : malformed peer stream or invalid host peer/block descriptor (zero slots written;
 *        *bad_peer_out receives the lowest failing peer index if non-NULL). */
struct let_install_dev_peer {
    long long stream_off;
    long long span;
    int       sender;
    int       rcount;
    int       blk_begin;
    int       blk_end;
};
struct let_install_dev_block {
    int    peer_idx;
    int    j0, j1;
    int    slot_base;
    int    lo, hi, exit_to;
    size_t rid_off;
};
long long gpu_let_install_device_window(const unsigned char *d_recv_buf, size_t recv_bytes,
                                        const struct let_install_dev_peer *peers_host, int n_peers,
                                        const struct let_install_dev_block *blocks_host, int n_blocks,
                                        integertime ti_build, struct let_wire_kind_sizes kind_sizes,
                                        int foreign_id_cap, int *foreign_remote_id_host,
                                        int foreign_remote_id_cap, int *bad_peer_out);

/* Release persistent LET install slot buffers (used by gpu_let_install_blocks()) before Kokkos::finalize(). */
void gpu_let_install_ring_release(void);
/* OOM reclaim hook: frees persistent LET install slot buffers only when idle (not acquiring
 * or synchronously borrowed by gpu_let_install_blocks()). */
int gpu_let_install_ring_trim_if_idle(void);

/* Mirror a single AoS field write into the corresponding SoA
 * slot.  Used by let_unpack_and_install to redirect a local topleaf's
 * nextnode at the foreign subtree root inside SoA, since the topleaf's SoA
 * entry was last populated by the GPU build pipeline (which knew nothing
 * about LET).  abs_idx is the full Node index. */
int gpu_set_soa_nextnode(int abs_idx, int new_nextnode);

/* Sibling twin of gpu_set_soa_nextnode (same role for u.d.sibling).  Used by the
 * MAINTAIN_TREE_IN_REARRANGE pointer fixups to keep the SoA node thread coherent
 * with their AoS edits between full tree builds. */
int gpu_set_soa_sibling(int abs_idx, int new_sibling);

/* Bitflags twin of gpu_set_soa_nextnode: mirror one node's AoS bitflags word into its SoA slot. */
int gpu_set_soa_bitflags(int abs_idx, unsigned int new_bitflags);

/* Mirror one foreign node's leaf_tag update into the SoA foreign-leaf sidecar (used when
 * an on-demand LET patch attaches children to a previously truncated foreign node). */
int gpu_set_soa_foreign_leaf_tag(int abs_idx, int new_tag);

/* Re-sum ancestor topnode moments directly in SoA after the foreign pseudo
 * data is in place.  GPU builds use gpu_topnode_moment_resum_device() when
 * the required SoA fields are resident; Frontier_CPU/non-GPU/unsupported or
 * OOM cases use the exact host AoS fallback. Returns 0 on success, 2 for LET
 * finalization failure, and 1 for other failures. */
int gpu_topnode_moment_resum(long *root_count = nullptr, bool finalize = false);
int gpu_pseudo_publication_drain();

#ifdef __cplusplus
}
#endif


#ifdef __cplusplus
const GpuPseudoTopGeometry *force_exchange_pseudodata_top_geometry();
#endif

#endif /* GIZMO_GPU_PSEUDO_UPDATE_H */
