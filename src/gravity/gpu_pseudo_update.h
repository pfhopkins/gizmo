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


#ifdef __cplusplus
extern "C" {
#endif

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
    bool publish;
};
int gpu_exchange_pseudo_top_slice(GpuPseudoTopNode *host, int write);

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
 * OOM cases use the exact host AoS fallback.  Returns 0 on success. */
int gpu_topnode_moment_resum(void);
/* GPU bottom-up level-by-level SoA resum; returns 1 when the caller should use
 * the exact host AoS fallback, and a negative value on a launched-device error. */
int gpu_topnode_moment_resum_device(void);

#ifdef __cplusplus
}
#endif


#ifdef __cplusplus
const GpuPseudoTopNode *force_exchange_pseudodata_top_geometry();
#endif

#endif /* GIZMO_GPU_PSEUDO_UPDATE_H */
