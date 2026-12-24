/* gpu_dirty_tracker.h — per-cache h-dirty bitset registry.
 *
 * Replaces the global g_dirty_list/g_dirty_all pair in gpu_neighbor_list.cc
 * with per-cache state, so multiple persistent SIDX caches (gas-only,
 * alltypes, future home/ghost segments) can each track their own pending
 * h refresh state.
 *
 * Design (locked in plan v5):
 *  - Each cache registers a dense range [base, base+count) (segment-keyed
 *    by particle index, as the marks are).
 *    Bitset sized count bits, indexed by (j - base).
 *  - Each cache also names the fields it depends on (position, radius,
 *    type); a mark names the fields that changed and reaches only the caches
 *    that depend on one of them.
 *  - mark_indices(j[], n, fields) walks every registered cache, range-routes
 *    per-j, sets bits in every such cache whose range covers j. Same for
 *    mark_range.
 *  - consume(handle, callback) iterates set bits via __builtin_ctzll,
 *    invokes callback(j) for each, clears that cache's bitset + all_dirty
 *    flag. Other caches' state is untouched.
 *  - popcount(handle) returns the unique-index count for promote-threshold
 *    decisions.
 *
 * Threading: marks fire from single-threaded host paths (density iter
 * post-loop, lazy drift post-walk, ghost exchange post-import, etc.).
 * No cross-thread concurrency on the tracker itself.
 *
 * Multi-rank: tracker state is per-rank. No MPI involved. */

#ifndef GPU_DIRTY_TRACKER_H
#define GPU_DIRTY_TRACKER_H

#include <stdint.h>

typedef int gpu_dirty_handle_t; /* opaque; -1 == invalid */

/* What a mark says changed, and what a cache depends on. */
#define GPU_DIRTY_FIELD_POSITION 1u
#define GPU_DIRTY_FIELD_RADIUS   2u
#define GPU_DIRTY_FIELD_TYPE     4u
#define GPU_DIRTY_FIELD_SPATIAL  (GPU_DIRTY_FIELD_POSITION | GPU_DIRTY_FIELD_RADIUS)   /* a drift moves both */
#define GPU_DIRTY_FIELD_ALL      (GPU_DIRTY_FIELD_SPATIAL | GPU_DIRTY_FIELD_TYPE)

/* Register a dense particle-index range. Allocates a bitset sized to count
 * bits (rounded up to 64-bit word boundary). Returns a handle, or -1 on
 * out-of-slots. The caller stores the handle and unregisters it on cache
 * free.
 *
 * start_clean tells the tracker whether the cache's h values are already
 * current. Pass 1 when the caller has just written every row from the live
 * P[] (nothing can have changed since), so the first consume does no work.
 * Pass 0 when the backing store is uninitialised or of unknown age, which
 * makes the first consume refresh the whole range.
 *
 * fields: the GPU_DIRTY_FIELD_* the cache's rows are computed from.
 * promote_threshold: unique dirty indices above which the cache is treated as
 * wholly dirty (<= 0: the default). */
gpu_dirty_handle_t gpu_dirty_tracker_register(int base, int count, int start_clean, unsigned fields, int promote_threshold);

/* Free the bitset and free the slot for reuse. Safe to call with -1. */
void gpu_dirty_tracker_unregister(gpu_dirty_handle_t handle);

/* Mark a list of particle indices whose `fields` changed, in every cache that
 * depends on one of those fields. Each j is range-checked against each cache;
 * bit set in every cache that covers it. Promote-to-all fires per cache when
 * popcount > that cache's threshold. O(n * n_caches). */
void gpu_dirty_tracker_mark_indices(const int *indices, int n, unsigned fields);

/* Mark a contiguous range [start, end). Faster than mark_indices when
 * marking a large region (e.g. full-drift over [0, NumPart)) because
 * each cache's bitset can be set in O((end-start)/64) word writes. */
void gpu_dirty_tracker_mark_range(int start, int end, unsigned fields);

/* Iterate set bits for one cache's bitset, calling callback(j) for each.
 * If the cache's all_dirty flag is set, callback fires for every j in
 * [base, base+count). Either way, the bitset and all_dirty are cleared at
 * the end. */
void gpu_dirty_tracker_consume(gpu_dirty_handle_t handle,
                               void (*callback)(int j, void *userdata),
                               void *userdata);

/* Clear one cache's bitset and all_dirty without visiting anything, for a
 * caller that refreshes the whole range itself. */
void gpu_dirty_tracker_clear(gpu_dirty_handle_t handle);

/* Number of unique dirty indices for one cache. Returns count if
 * all_dirty is set; otherwise the popcount of the bitset. Used by callers
 * to decide whether to take a fast all-refresh path. */
int gpu_dirty_tracker_popcount(gpu_dirty_handle_t handle);

/* Reports whether a cache's all_dirty flag is set (without consuming).
 * Useful for diagnostic prints. */
int gpu_dirty_tracker_is_all_dirty(gpu_dirty_handle_t handle);

// A device mark batch is ordered with host consumers by the caller.
constexpr int GPU_DIRTY_MAX_CACHES = 8;
struct GpuDirtyDeviceTarget {
    uint64_t *bits;
    int *popcount;
    int *used, *touched_words;
    int base, count;
};
struct GpuDirtyDeviceTargets {
    GpuDirtyDeviceTarget targets[GPU_DIRTY_MAX_CACHES];
    int size;
};
GpuDirtyDeviceTargets gpu_dirty_tracker_device_targets(unsigned fields);

#ifdef KOKKOS_VERSION
KOKKOS_INLINE_FUNCTION
void gpu_dirty_mark_device(const GpuDirtyDeviceTargets &targets, int j)
{
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for(int h = 0; h < GPU_DIRTY_MAX_CACHES; ++h) {
        if(h >= targets.size) {break;}
        const auto &target = targets.targets[h];
        const int row = j - target.base;
        if(row < 0 || row >= target.count) {continue;}
        const uint64_t mask = uint64_t{1} << (row % 64);
        const int word = row / 64;
        const uint64_t before = Kokkos::atomic_fetch_or(target.bits + word, mask);
        if(!before) {target.touched_words[Kokkos::atomic_fetch_add(target.used, 1)] = word;}
        if(!(before & mask)) {Kokkos::atomic_inc(target.popcount);}
    }
}
#endif

#endif /* GPU_DIRTY_TRACKER_H */
