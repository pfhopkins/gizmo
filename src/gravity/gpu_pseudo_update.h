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
#include <type_traits>
#endif
#include "forcetree.h"   /* BITFLAG_MULTIPLEPARTICLES, BITFLAG_TYPEPRESENT_MASK */

/*! Pseudo-particle exchange wire format shared between forcetree.cc and
 *  gpu_pseudo_update.cc. Both TUs must compile with identical config guards. */
struct DomainNODE
    {
        Vec3<MyFloat> s;
        Vec3<MyFloat> vs;
        MyFloat mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
        MyFloat gasmass;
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
#ifdef SINK_PHOTONMOMENTUM
        MyFloat sink_lum; Vec3<MyFloat> sink_lum_grad;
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

#ifdef __cplusplus
static_assert(std::is_trivially_copyable<DomainNODE>::value,
              "DomainNODE must remain trivially copyable for MPI wire exchange and device DMA");
#endif

#ifndef GIZMO_PSEUDO_FN_QUAL
#ifdef KOKKOS_INLINE_FUNCTION
#define GIZMO_PSEUDO_FN_QUAL KOKKOS_INLINE_FUNCTION
#else
#define GIZMO_PSEUDO_FN_QUAL inline
#endif
#endif

/* Shared SSOT pack/unpack helpers used by both device kernels (gpu_pseudo_update.cc)
 * and host fallbacks (forcetree.cc). */
static GIZMO_PSEUDO_FN_QUAL void pseudo_pack_one_leaf_(struct DomainNODE &dst,
                                                       const struct NODE &nd,
                                                       const struct extNODE &ex)
{
    dst.s       = nd.u.d.s;
    dst.vs      = ex.vs;
    dst.mass    = nd.u.d.mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    dst.gasmass = nd.gasmass;
#endif
    dst.hmax    = ex.hmax;
    for(int t = 0; t < 6; t++) {dst.hmax_per_type[t] = ex.hmax_per_type[t];}
    dst.len     = nd.len;
    dst.vmax    = ex.vmax;
    dst.divVmax = ex.divVmax;
    dst.bitflags = nd.u.d.bitflags;
    dst.N_part  = nd.N_part;
    dst.maxsoft = nd.maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    dst.cr_injection = nd.cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {dst.stellar_lum[b] = nd.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        dst.chimes_stellar_lum_G0[b]  = nd.chimes_stellar_lum_G0[b];
        dst.chimes_stellar_lum_ion[b] = nd.chimes_stellar_lum_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    dst.rt_source_lum_s  = nd.rt_source_lum_s;
    dst.rt_source_lum_vs = ex.rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    dst.sink_lum      = nd.sink_lum;
    dst.sink_lum_grad = nd.sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    dst.sink_mass = nd.sink_mass;
    dst.sink_pos  = nd.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    dst.sink_vel = nd.sink_vel;
    dst.N_SINK   = nd.N_SINK;
#ifdef SPECIAL_POINT_MOTION
    dst.sink_acc = nd.sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    dst.MaxFeedbackVel = nd.MaxFeedbackVel;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    dst.tidal_tensorps_prevstep = nd.tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    dst.s_dm    = nd.s_dm;
    dst.mass_dm = nd.mass_dm;
    dst.vs_dm   = ex.vs_dm;
#endif
}

static GIZMO_PSEUDO_FN_QUAL void pseudo_unpack_one_foreign_leaf_(const struct DomainNODE &src,
                                                                 struct NODE &nd,
                                                                 struct extNODE &ex)
{
    nd.u.d.s    = src.s;
    ex.vs       = src.vs;
    nd.u.d.mass = src.mass;
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    nd.gasmass  = src.gasmass;
#endif
    ex.hmax     = src.hmax;
    for(int t = 0; t < 6; t++) {ex.hmax_per_type[t] = src.hmax_per_type[t];}
    /* Taken as a maximum rather than an assignment so the node can only ever
     * bound more of its contents, never less (owner may have grown it). */
    if(src.len > nd.len) {nd.len = src.len;}
    ex.vmax     = src.vmax;
    ex.divVmax  = src.divVmax;
    nd.N_part   = src.N_part;
    /* Type-presence bits mean "present AND owned here"; this top-leaf belongs
     * to another rank so ours are cleared, and only MULTIPLEPARTICLES comes from the wire. */
    nd.u.d.bitflags = (nd.u.d.bitflags & (~((1u << BITFLAG_MULTIPLEPARTICLES) | BITFLAG_TYPEPRESENT_MASK)))
                    | (src.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES));
    nd.maxsoft  = src.maxsoft;
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    nd.cr_injection = src.cr_injection;
#endif
#ifdef RT_USE_GRAVTREE
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {nd.stellar_lum[b] = src.stellar_lum[b];}
#ifdef CHIMES_STELLAR_FLUXES
    for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; b++) {
        nd.chimes_stellar_lum_G0[b]  = src.chimes_stellar_lum_G0[b];
        nd.chimes_stellar_lum_ion[b] = src.chimes_stellar_lum_ion[b];
    }
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    nd.rt_source_lum_s  = src.rt_source_lum_s;
    ex.rt_source_lum_vs = src.rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    nd.sink_lum      = src.sink_lum;
    nd.sink_lum_grad = src.sink_lum_grad;
#endif
#ifdef SINK_CALC_DISTANCES
    nd.sink_mass = src.sink_mass;
    nd.sink_pos  = src.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    nd.sink_vel = src.sink_vel;
    nd.N_SINK   = src.N_SINK;
#ifdef SPECIAL_POINT_MOTION
    nd.sink_acc = src.sink_acc;
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
    nd.MaxFeedbackVel = src.MaxFeedbackVel;
#endif
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    nd.tidal_tensorps_prevstep = src.tidal_tensorps_prevstep;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    nd.s_dm    = src.s_dm;
    nd.mass_dm = src.mass_dm;
    ex.vs_dm   = src.vs_dm;
#endif
}

#ifdef __cplusplus
extern "C" {
#endif

/* Bitflag pass.  Three GPU parallel_for waves up father_soa:
 *   1. BITFLAG_TOPLEVEL                  from each DomainNodeIndex[i]
 *   2. BITFLAG_INTERNAL_TOPLEVEL         from parent of each DomainNodeIndex[i]
 *   3. BITFLAG_DEPENDS_ON_LOCAL_ELEMENT  from each ThisTask-owned topleaf
 * Then mirrors bitflags_soa[0..NTopnodes) → Nodes[].u.d.bitflags (AoS) on the
 * device so both host and device readers see identical topnode bitflags.
 * Replaces force_flag_localnodes().  Returns 0 on success. */
int gpu_force_flag_localnodes(void);

/* Ensure foreign-rank top-leaf moments are present in the SoA after
 * force_exchange_pseudodata_complete(). Returns immediately when the fused
 * device unpack already published the SoA; otherwise runs the O(NTopleaves)
 * host scatter from AoS to SoA. Returns 0 on success. */
int gpu_scatter_pseudo_to_soa(void);

/* Reset the private fused-unpack publication state at the start of every
 * force_exchange_pseudodata_post() call (covers retries and refreshes). */
void gpu_pseudo_reset_soa_published(void);

/* Device-side pack of ThisTask's owned top-leaves from HBM-placed Nodes_base/Extnodes_base
 * into dst_host[0..n_own). Returns 0 on success, -1 on host-space/CPU/OOM/device-error fallback. */
int gpu_pseudo_pack_own_leaves(struct DomainNODE *dst_host, const int *own_nodes_host, int n_own);

/* Device-side unpack of foreign top-leaves from src_host[0..tot_leaves) (skipping
 * [own_off, own_off + own_count)) into Nodes_base/Extnodes_base and optionally SoA in one pass.
 * Returns 0 on success, -1 on host-space/CPU/OOM/device-error fallback. */
int gpu_pseudo_unpack_foreign_leaves(const struct DomainNODE *src_host, const int *nodes_host,
                                     int own_off, int own_count, int tot_leaves, int also_write_soa);

/* Free grow-only device staging buffers held by gpu_pseudo_update.cc.
 * Called from gpu_gravity_tree_release() and gizmo_kokkos_finalize(). */
void gpu_pseudo_scratch_release(void);

/* Mirror one imported node's decoded record `rec` (absolute index `no`) into the SoA `m`, so the GPU walk
 * can read it.  Called by the LET install for each record it decodes, after checking that `m` holds every
 * slot of the import. */
struct gpu_gravity_tree_soa_t;
struct LETNodeWire;
void gpu_mirror_publish_imported_node(struct gpu_gravity_tree_soa_t *m, int no, const struct LETNodeWire *rec);
/* The LET install's decode-and-store pass on the device (GPU_TREE_PASSES_ON_DEVICE): -1 = every block installed, >= 0 = the lowest
   failing block, -2 = not taken (no device copy; nothing written). */
struct let_install_block;
struct let_wire_kind_sizes;
long long gpu_let_install_blocks(const unsigned char *recv_buf, size_t recv_bytes, const struct let_install_block *blocks, int nblocks,
                                 integertime ti_build, struct let_wire_kind_sizes kind_sizes, int foreign_id_cap);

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

/* Re-sum ancestor topnode moments directly in SoA after the
 * foreign pseudo data is in place (i.e. after gpu_scatter_pseudo_to_soa).
 * Recursive CPU walk of the topnode tree (all NTopnodes nodes; typically
 * O(100-1000) so CPU is fine).  Reads/writes SoA bitflags, s, mass,
 * node_vs, hmax, vmax, divVmax, N_part, maxsoft + all conditional payloads.
 * Replaces force_treeupdate_pseudos().  Returns 0 on success. */
int gpu_topnode_moment_resum(void);

#ifdef __cplusplus
}
#endif


#endif /* GIZMO_GPU_PSEUDO_UPDATE_H */
