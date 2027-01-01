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

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#if defined(GIZMO_GPU_LET_PACK_VERIFY) && !defined(LET_GPU_VERIFY_BITWISE)
#define LET_GPU_VERIFY_BITWISE
#endif

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

struct LETPerRankPayload;
struct LETClusterWire;
struct LETOrphanRecord;
struct LETSubtreeHeader;

/* Shared by the pinned send slab, MPI receive slab and asynchronous install arenas. */
inline constexpr size_t GIZMO_LET_TOTAL_PIN_CAP = 1536ULL * 1024 * 1024;
inline constexpr size_t GIZMO_LET_TOTAL_DEV_CAP = 2ULL * 1024 * 1024 * 1024;

inline constexpr size_t GIZMO_LET_HOST_COVER_CAP = 512ULL * 1024 * 1024;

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

/* Field-major host/device cover layout. Child and escape links are peer-local. */
struct GpuLetCoverLayout {
    enum {Center = 0, Half = 3, MaxSoft = 6, MinSoft, OldAcc, RealFields};
    enum {Left = 0, Right, HasSink, Escape, IntFields};
    static constexpr size_t BytesPerNode = RealFields * sizeof(double) + IntFields * sizeof(int);
};

/* Compact 96-byte AoS device cover node for divergent BVH traversal (replaces 12+ strided
 * field-major arrays with 1.5 contiguous cache lines per BVH visit; drops unused Right link). */
struct alignas(16) GpuLetCoverNode {
    double cen[3];
    double half[3];
    double max_soft;
    double min_soft;
    double aold_min;
    int c0;
    int escape;
    int has_sink;
    int _pad;
};
static_assert(sizeof(GpuLetCoverNode) == 96 && alignof(GpuLetCoverNode) == 16, "LET AoS cover node layout");

struct LETSourceBounds {
    double cen[3], half;
    double min_len, max_len, max_mass, max_soft;
    bool has_sink;
};

struct LETSourceRange {
    LETSourceBounds bounds;
    int end;
    bool can_prune;
};

struct GpuLetTopLeaf {int topleaf_idx, node;};
enum {GpuLetRunLazy = 1, GpuLetRunRange = 2, GpuLetRunRootClosed = 4};
struct GpuLetRun {int peer, begin, end, flags;};
struct GpuLetPeerCover {
    LETCoverNode root;
    int offset, spatial_count, max_depth;
};

/* One pinned upload: rank-indexed descriptors, canonical leaves, then the
 * owner's leaf permutation and internal splits (preorder) for each rank. */
struct GpuLetCompactCoverPeer {GpuLetPeerCover cover; int leaf_offset;};
struct GpuLetCoverOpening {double max_soft, min_soft, aold_min; int has_sink;};
struct GpuLetCoverLeaf {double bmin[3], bmax[3]; GpuLetCoverOpening opening;};
struct GpuLetCoverTopology {int leaf, left_leaves;};
struct GpuLetCompactCover {
    int nranks, nleaves;
    static constexpr int DepthLimit = 128;
    /* 6188191 vs 6188268 proved persistent-pinned host OpenMP cover assembly (1.40 s)
     * beats the serial-forward GPU cover kernel (2.15 s GPU + 1.4 s exchange contention).
     * Keep compact device assembly disabled (DeviceCap=0) until a fully parallel GPU kernel wins. */
    static constexpr size_t DeviceCap = 0;

    size_t bytes() const
    {
        return size_t(nranks) * sizeof(GpuLetCompactCoverPeer) +
               size_t(nleaves) * (sizeof(GpuLetCoverLeaf) + sizeof(GpuLetCoverTopology));
    }
    template<class Byte>
    KOKKOS_INLINE_FUNCTION auto peers(Byte *data) const
    {
        using T = std::conditional_t<std::is_const_v<Byte>, const GpuLetCompactCoverPeer, GpuLetCompactCoverPeer>;
        return reinterpret_cast<T *>(data);
    }
    template<class Byte>
    KOKKOS_INLINE_FUNCTION auto leaves(Byte *data) const
    {
        using T = std::conditional_t<std::is_const_v<Byte>, const GpuLetCoverLeaf, GpuLetCoverLeaf>;
        return reinterpret_cast<T *>(peers(data) + nranks);
    }
    template<class Byte>
    KOKKOS_INLINE_FUNCTION auto topology(Byte *data) const
    {
        using T = std::conditional_t<std::is_const_v<Byte>, const GpuLetCoverTopology, GpuLetCoverTopology>;
        return reinterpret_cast<T *>(leaves(data) + nleaves);
    }
    size_t device_bytes(size_t ncover) const
    {
        return bytes() + ncover * GpuLetCoverLayout::BytesPerNode + size_t(nranks) * sizeof(GpuLetPeerCover);
    }
};
static_assert(sizeof(GpuLetCompactCoverPeer) % alignof(GpuLetCoverLeaf) == 0 &&
              sizeof(GpuLetCoverLeaf) % alignof(GpuLetCoverTopology) == 0, "packed cover alignment");

struct GpuLetSelection {int source, aux, sibling, nextnode;};
struct GpuLetBucketOpeningMember {
    double weighted[3], mass, soft, vmax;
    int nsink;
    bool outside;
};
enum GpuLetReplay {GpuLetReplayTopology = 1, GpuLetReplayDepth = 2,
                   GpuLetReplayHint = 4, GpuLetReplayLazy = 8};
struct GpuLetPeerStream {
    uint64_t stream_offset, header_offset;
    int records, units, headers, replay;
};

struct GizmoLetWindowSlice;
struct GpuLetEncodePipeline;
struct LetEncodeSlice {
    int record, prefix, bytes, offset;
};

/* One encode can be pending at a time. Finish it before handing the send
 * slab to MPI or releasing the pipeline and its pinned descriptors. */
bool gpu_let_encode_pipeline_open(GpuLetEncodePipeline **pipeline);
void gpu_let_encode_pipeline_close(GpuLetEncodePipeline *pipeline);
struct GizmoLetMpiWindows;
int gpu_let_map_pinned_windows(const GizmoLetMpiWindows &host, GizmoLetMpiWindows &device);
int gpu_let_encode_window(const GizmoLetWindowSlice *slices, int nslice, unsigned char *window,
                          GpuLetEncodePipeline *pipeline = nullptr);
int gpu_let_encode_window_finish(GpuLetEncodePipeline *pipeline);
/* True when the encoder has released its buffers, with the verdict in ok.
 * Falls back to finish if the completion event could not be recorded. */
bool gpu_let_encode_window_query(GpuLetEncodePipeline *pipeline, int &ok);

/* The host supplies compact metadata in peer and source order. The dispatcher
 * uploads these arrays and supplies the live source extents. */
struct GpuLetPackInput {
    const GpuLetTopLeaf *top;
    const GpuLetRun *runs;
    const GpuLetPeerCover *peers;
    const double *cover_real;
    const int *cover_int;
    const LETSourceRange *ranges;
    const unsigned char *compact_cover;
    int compact_cover_leaves;
#ifdef LET_GPU_VERIFY_BITWISE
    const LETCoverNode *compact_verify_roots;
#endif
    int ntop, nruns, nranks, ncover;
    int64_t ti_build, lifetime_dti;
    double lifetime_drift, rcut, rcut2, err_tol_force_acc, theta;
    double periodic_half[3], cover_half_limit;
    int first_step, bounds_enabled;
    int cover_host_pageable;
    int particle_slots, node_base, max_nodes, max_foreign, live_nodes, npart, ngas;
};

enum GpuLetDecline {
    GpuLetDeclineNone, GpuLetDeclineAvail, GpuLetDeclineCoverCap, GpuLetDeclineCoverOom,
    GpuLetDeclineHbmCap, GpuLetDeclineAlloc, GpuLetDeclineFrontier, GpuLetDeclineCount
};

struct GpuLetPackOutput {
    const unsigned char *stream;
    const LETSubtreeHeader *headers;
    const GpuLetPeerStream *peers;
    const uint64_t *open_tests;
    uint64_t lease;
    int leaves_plain, leaves_rt, leaves_compact, leaves_full;
    int malformed, invalid, kicked;
    uint64_t malformed_count, invalid_count, kicked_count;
    double select_s, encode_s, stage_s;
    double h2d_s, seed_s, bfs_s, cert_s, order_s;
    double cover_gpu_s;
    bool cover_gpu_ok, cover_retry_host;
    GpuLetDecline decline;
    int levels, tasks, replayed, replay_hint, replay_lazy, replay_depth, replay_topology;
    uint64_t tests, cert_tests;
};

static_assert(sizeof(LETCoverNode) == 88 && sizeof(GpuLetTopLeaf) == 8 && sizeof(GpuLetRun) == 16 &&
              sizeof(GpuLetSelection) == 16 && sizeof(GpuLetPeerStream) == 32, "LET producer layout");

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

int gpu_let_pack_native_available(void);
/* Best-effort host-DMA pinning for a persistent shared host arena (returns 1 if pinned, 0 otherwise). */
int gpu_let_host_register(void *ptr, size_t bytes);
void gpu_let_host_unregister(void *ptr);
/* Rank-local borrow of pinned H2D scratch. A nonempty successful borrow stays
 * live through gpu_let_pack_native(), which fences uploads before returning. */
int gpu_let_pack_cover_acquire(size_t ncover, double **real, int **integer);
unsigned char *gpu_let_compact_cover_acquire(size_t bytes, size_t ncover);
void gpu_let_compact_cover_release(void);
void gpu_let_pack_cover_release(void);
size_t gpu_let_pack_native_device_bytes(void);
int gpu_let_pack_native_trim_to_fit_if_idle(size_t target_max_bytes);
int gpu_let_pack_native_trim_device_if_idle(void);
int gpu_let_pack_native_trim_if_idle(void);
void gpu_let_pack_native_shutdown(void);
/* 1 leases a complete stream, 0 declines to the CPU, -1 reports invalid source data. */
int gpu_let_pack_native(const GpuLetPackInput *in, GpuLetPackOutput *out);
void gpu_let_pack_native_release(uint64_t lease);
void gpu_let_refresh_direct_invalidate(void);
int  gpu_let_refresh_direct_available(int npart, int live_nodes);
int  gpu_let_refresh_direct_verify_rearrange(const int *orig_keys, const int *final_vals, int n_map,
                                             const int *split_parents, int n_split_parents,
                                             const int *split_parent_nodes, int n_split_parent_nodes,
                                             const int *dirty_parents, int n_dirty_parents,
                                             const int *elim_head_keys, const int *elim_head_vals, int n_elim_heads,
                                             int *leaf_dirty_out);
int  gpu_let_refresh_direct_apply_remap(const int *orig_keys, const int *final_vals, int n_map,
                                        const int *split_parents, const int *split_daughters, int n_split_parents,
                                        const int *split_parent_nodes, int n_split_parent_nodes,
                                        const int *elim_head_keys, const int *elim_head_vals, int n_elim_heads,
                                        int new_npart);
int  gpu_let_refresh_direct(integertime ti_build, double lifetime_drift, integertime lifetime_dti,
                            GpuLetPackOutput *out);
void gpu_let_pack_release(void);
int gpu_let_pack_trim_if_idle(void);
size_t let_mpi_recv_pinned_bytes(void);
size_t gpu_let_pack_pinned_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* GIZMO_GPU_LET_PACK_H */
