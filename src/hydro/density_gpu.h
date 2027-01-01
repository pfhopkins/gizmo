#pragma once

/* Include after the GIZMO configuration and Kokkos declarations. */
#if defined(TRANSPORT_SUBSTEP_COMPACT_HBM)
#include <cstdint>
#include <vector>

struct gizmo_gpu_copy_region;
struct transport_level_rows;
struct transport_substep_pair_geom;

enum TransportKickRowFlag {
    TSUB_KICK_BAD_INDEX = 1,
    TSUB_KICK_OUTSIDE_CELLS = 2,
    TSUB_KICK_SPLIT_COOLING = 4,
    TSUB_KICK_INELIGIBLE = 8
};

KOKKOS_INLINE_FUNCTION int transport_kick_row_flag(int i, const particle_data *p, const gas_cell_data *cells,
                                                   int num_part, int num_gas, int slots)
{
    if(i < 0) {return TSUB_KICK_INELIGIBLE;}
    if(i >= num_part) {return TSUB_KICK_BAD_INDEX;}
    if(p[i].Type != 0 || !(p[i].Mass > 0)) {return TSUB_KICK_INELIGIBLE;}
    if(i >= num_gas) {return TSUB_KICK_BAD_INDEX;}
    if(i >= slots) {return TSUB_KICK_OUTSIDE_CELLS;}
#ifdef COOLING
    if(cells[i].CoolingIsOperatorSplitThisTimestep != 0) {return TSUB_KICK_SPLIT_COOLING;}
#else
    (void)cells;
#endif
    return 0;
}

int hydro_substep_dev_cache_first_kick_flags(int rows);

struct TransportLongRowSlice {
    const int *device_ids = nullptr;
    int host_count = -1; // Invalid metadata. Zero is a valid short-only slice.
};

bool hydro_substep_upload_long_row_batch(const gizmo_gpu_copy_region *regions, int required, int total,
                                         bool &long_ids_valid);
bool hydro_substep_long_row_ids_valid(int n_act);
const std::vector<int> *hydro_substep_long_row_ids(int n_act);
const int *hydro_substep_long_row_ids_device(int n_act, int *count_out);
TransportLongRowSlice hydro_substep_long_row_slice(const std::vector<int> &long_ids,
                                                   const int *device_ids, int n_act);
void hydro_substep_cached_launch_slice(const Kokkos::DefaultExecutionSpace &exec, int count,
                                       const int *row_map, transport_level_rows levels,
                                       const transport_substep_pair_geom *geom, int64_t geom_pairs,
                                       TransportLongRowSlice long_rows = {});
#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
struct transport_substep_kick_ghost_export;
void hydro_substep_dev_cache_set_pending_boundary_publish(
    const struct transport_substep_kick_ghost_export *buf, int count, int slots);
void hydro_substep_dev_cache_clear_pending_boundary_publish(void);
void hydro_substep_dev_cache_flush_pending_boundary_publish(const Kokkos::DefaultExecutionSpace &exec);
void hydro_substep_dev_cache_get_csr_views(const int64_t **offsets_out,
                                           const int64_t **pair_starts_out,
                                           const int **neighbors_out,
                                           int *csr_rows_out);
int  hydro_substep_dev_cache_unpack_ghosts_device_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                                          const int *d_slots, const char *d_buf, int n,
                                                          size_t rb, const int *h_slots, int class_id);
#endif
int hydro_substep_dev_staging_is_warm(int n_act, int64_t n_pairs);

using GhostStrideUnpackOnExecFn = int (*)(const Kokkos::DefaultExecutionSpace &exec,
                                          const int *d_slots, const char *d_buf, int n,
                                          size_t rb, const int *h_slots, int class_idx, void *ctx);
int ghost_refresh_stride_plan_async_stage_send_enqueue_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                                               int max_class, size_t rb);
int ghost_refresh_stride_plan_finish_async_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                                   const struct ghost_compact_record *rec,
                                                   GhostStrideUnpackOnExecFn unpack_fn = nullptr,
                                                   void *unpack_ctx = nullptr);
#endif

struct ghost_compact_record;
void transport_substep_kick_join_to_default_exec(const Kokkos::DefaultExecutionSpace &def_exec);
void transport_substep_kick_drain_dual_streams(const char *who);
int  transport_substep_kick_dual_stream_finish_async(const struct ghost_compact_record *rec);
