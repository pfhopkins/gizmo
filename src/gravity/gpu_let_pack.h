/* gpu_let_pack.h
 *
 * GPU-native Locally Essential Tree (LET) cover classification.
 *
 * Host-safe header: contains no Kokkos headers so host-only TUs (let_pack.cc)
 * can include it directly.  Device-callable helpers carry a guarded
 * KOKKOS_INLINE_FUNCTION annotation.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef GIZMO_GPU_LET_PACK_H
#define GIZMO_GPU_LET_PACK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

struct LETPerRankPayload;
struct LETClusterWire;
struct LETOrphanRecord;
struct LETSubtreeHeader;

struct GpuLetOpenNode {
    double cen[3];
    double com[3];
    double len;
    double mass;
    double soft;
    int n_sink;
    unsigned int bitflags;
    long n_part;
    int sibling;
    int nextnode;
    int leaf_tag;
    int leaf_type;
    double leaf_ags_zeta;
    double leaf_force_softening;
};

#if TREE_LEAF_BUCKET_SIZE > 1
/* Fixed-size, host-safe description of a multi-particle leaf bucket. */
struct GpuLetBucketNode {
    double cen[3], com[3], len, mass, soft;
    int n_sink, parent_no, sib_terminator, boundary, n_members;
    int members[TREE_LEAF_BUCKET_SIZE];
};
#endif

struct GpuLetPreEncodedTable {
    int num_part;
    int num_nodes;
    int particle_slots;
    int node_base;
    uint64_t total_particle_bytes;
    uint64_t total_node_bytes;
#if TREE_LEAF_BUCKET_SIZE > 1
    int num_buckets;
    uint64_t total_bucket_bytes;
    int *p_bucket_idx;
    struct GpuLetBucketNode *buckets;
    unsigned char *b_kind;
    uint64_t *b_off;
    unsigned char *b_bytes;
#endif

    unsigned char *p_kind;
    uint64_t *p_off;
    unsigned char *p_bytes;

    unsigned char *n_kind;
    uint64_t *n_off;
    unsigned char *n_bytes;
    struct GpuLetOpenNode *open_nodes;

    const int *own_topleaves;
    int n_own;
    const int *domain_node_index;
    int n_topleaves;
    const int *nextnode;
    int nextnode_len;
    int max_nodes;
    int max_foreign_nodes;
    int this_task;
    double err_tol_theta;
    double err_tol_theta_sq;
    double err_tol_force_acc_global;
    double box_size[3];
    double box_half[3];
    int periodic_flag;
    int leaf_tag_node;
    int leaf_tag_real_leaf;
    int leaf_tag_truncated;
    int leaf_tag_unshippable;

    int kind_size[5];
    int kind_sib_off[5];
    int kind_next_off[5];
    int full_tag_off;
};

/* Cover-tree BVH node (shared SSOT layout between host let_pack.cc and device
 * gpu_let_pack.cc).  Carries both box geometry (center/half-widths) and conservative
 * per-subtree target opening scalar bounds. */
struct LETCoverNode {
    double cen[3], half[3];
    int c0, c1;                     /* c0 < 0 => leaf cover box */
    double max_soft;                /* relsoft:  max over subtree and over types */
    double aold_min;                /* min_OldAcc scaled by All.ErrTolForceAcc */
    double min_soft;                /* node-softening open: min over subtree */
    int    has_sink;                /* sink-direct: OR over subtree */
};

struct GpuLetDestCover {
    int ntask;
    int total_cover_nodes;
    struct LETCoverNode *cover;
    int *cover_off;
    int *cover_cnt;
    double *rcut;
    double *rcut2;
    double *err_tol_force_acc;
    double *periodic_half;
    double *cover_half_limit;
    int *is_first_step;
    unsigned char *cover_bounds_enabled;
};

/* Bit-exact IEEE-754 binary64 octave extraction (zero transcendentals, zero libm log2
 * ULP drift across CPU/HIP/CUDA).
 *   - Non-finite (NaN or +/-Inf, biased exponent 0x7FF) -> +2000000000
 *   - Values <= 1e-300 (includes 0, negatives, subnormals) -> -2000000000
 *   - Finite positive normals > 1e-300 -> exact floor(log2(x)) == biased_exp - 1023
 * Shared by host let_pack.cc and device gpu_let_pack.cc so cluster bucketing is
 * strictly bit-identical across all backends. */
KOKKOS_INLINE_FUNCTION int let_octave_ieee754(double x)
{
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    const uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
    if(exp_bits == 0x7FFULL) {return 2000000000;}
    if(!(x > 1e-300)) {return -2000000000;}
    return (int) exp_bits - 1023;
}

/* IEEE-754 finiteness test immune to -ffast-math / device math quirks. */
KOKKOS_INLINE_FUNCTION int let_isfinite_ieee754(double x)
{
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return (((bits >> 52) & 0x7FFULL) != 0x7FFULL) ? 1 : 0;
}

/* Canonicalize IEEE-754 negative zero (-0.0 -> +0.0) so order-independent parallel
 * min/max reductions produce identical bit patterns regardless of reduction order. */
KOKKOS_INLINE_FUNCTION double let_canon_zero(double v)
{
    return (v == 0.0) ? 0.0 : v;
}

/* Compact raw drift-orphan record compacted on the GPU and returned in ascending
 * particle_idx order so host let_my_orphan_for_topleaf() / let_orphan_merge()
 * produces bit-identical LETOrphanRecord entries and ordering. */
struct GpuLetOrphanRaw {
    int    particle_idx;
    int    topleaf;
    int    type;
    int    _pad;
    double oa;
    double soft;
    double disp;
};

#ifdef __cplusplus
extern "C" {
#endif

/* Compute local LETPerRankPayload, rule-1 LETClusterWire array, and compact
 * raw drift-orphan records on the GPU.
 *
 * Returns:
 *   1 : succeeded on GPU.  *out, *unbucketable_out, *unbucketable_first_id_out are
 *       populated.  *clusters_out (malloc'd, length *clusters_n_out) and *orphans_out
 *       (malloc'd, length *orphans_n_out, sorted ascending by particle_idx) are owned
 *       by the caller and must be free()'d or adopted.
 *   0 : declined (CPU backend, subset/mp!=NULL build, empty rank, host Father[], or
 *       HBM allocation declined).  Caller falls back to host let_compute_local_payload().
 *  -1 : host malloc failure allocating output arrays (caller treats as LET_COVER_OOM). */
int gpu_let_compute_local_payload(struct LETPerRankPayload *out,
                                  struct LETClusterWire **clusters_out,
                                  int *clusters_n_out,
                                  struct GpuLetOrphanRaw **orphans_out,
                                  int *orphans_n_out,
                                  long long *unbucketable_out,
                                  long long *unbucketable_first_id_out);

int gpu_let_pack_all_destinations(
    const struct GpuLetPreEncodedTable *local,
    const struct GpuLetDestCover *dest,
    unsigned char **send_per_rank,
    unsigned char **send_kinds_per_rank,
    size_t *send_payload_bytes,
    int *send_count,
    int *send_units,
    struct LETSubtreeHeader **send_hdr_per_rank,
    int *send_hdr_count,
    long long *open_evals,
    long long leaf_counts[4]);

const char *gpu_let_pack_last_reason(void);

void gpu_let_pack_release(void);

#ifdef __cplusplus
}
#endif

#endif /* GIZMO_GPU_LET_PACK_H */
