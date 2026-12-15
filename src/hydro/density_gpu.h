#pragma once

/* Include after the GIZMO and Kokkos configuration. Stream dispatch declarations
 * are visible only in translation units that include Kokkos_Core.hpp. */
#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM)
#include <cstdint>
#include <vector>

struct gizmo_gpu_copy_region;
struct transport_level_rows;
struct transport_substep_pair_geom;

#ifdef KOKKOS_CORE_HPP
struct TransportLongRowSlice {
    const int *device_ids = nullptr;
    int host_count = -1; // Invalid metadata. Zero is a valid short-only slice.
};

bool hydro_substep_upload_long_row_batch(const gizmo_gpu_copy_region *regions, int required, int total,
                                         bool &long_ids_valid);
const std::vector<int> *hydro_substep_long_row_ids(int n_act);
TransportLongRowSlice hydro_substep_long_row_slice(const std::vector<int> &long_ids,
                                                   const int *device_ids, int n_act);
void hydro_substep_cached_launch_slice(const Kokkos::DefaultExecutionSpace &exec, int count,
                                       const int *row_map, transport_level_rows levels,
                                       const transport_substep_pair_geom *geom, int64_t geom_pairs,
                                       TransportLongRowSlice long_rows = {});
#endif

/* Rows and events are managed by the compact cache on the default stream. */
int hydro_substep_dev_cache_launch_prewait_noghost_chunk(int c_max, int row_begin, int max_rows, int *n_due_out);
int hydro_substep_dev_cache_prewait_chunk_done(void);
#endif

#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM) && defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) \
    && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) \
    && !defined(TRANSPORT_SUBCYCLE_COOLING)
#define TRANSPORT_SUBSTEP_PREWAIT
void transport_substep_kick_build_prewait(const transport_level_rows &levels,
    const int64_t *offsets, const int *neighbors);
void hydro_substep_dev_cache_reset_prewait_round(void);
int hydro_substep_dev_cache_begin_prewait_round(int c_max, const transport_level_rows &levels,
    const transport_substep_pair_geom *geom, int64_t geom_pairs);
#if defined(KOKKOS_CORE_HPP) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define TRANSPORT_SUBSTEP_PREWAIT_GPU
void hydro_substep_dev_cache_build_prewait(const std::vector<int> &interior_rows,
    const transport_level_rows &levels, const int64_t *offsets, const int *neighbors);
void hydro_substep_dev_cache_note_local_kick_enqueued(void);
bool hydro_substep_dev_cache_launch_prewait_remainder(const Kokkos::DefaultExecutionSpace &exec,
    bool include_exports);
#endif
#endif
