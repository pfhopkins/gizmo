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

/* Classify against the generation-tagged export LUT using the cached CSR's
 * actual row starts (the logical offsets can be reordered independently). */
bool hydro_substep_classify_ring2(int rows, const uint64_t *boundary,
                                int boundary_slots, uint32_t generation, uint8_t *ring2);
#ifdef TRANSPORT_SUBSTEP_PAIR_FLUX
enum class TransportInteriorGroup { Ring2, Deep };
bool hydro_substep_prepare_split_pair_slices(const int64_t *offsets, int rows, const int *export_rows,
                                            int n_export, const uint8_t *ring2);
TransportPairSlice hydro_substep_interior_pair_slice(int n_rows, int64_t n_pairs,
                                                    TransportInteriorGroup group);
#endif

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
