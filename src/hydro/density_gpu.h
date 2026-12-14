#pragma once

/* Include after the GIZMO configuration and Kokkos declarations. */
#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM)
#include <cstdint>
#include <vector>

struct gizmo_gpu_copy_region;
struct transport_level_rows;
struct transport_substep_pair_geom;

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
