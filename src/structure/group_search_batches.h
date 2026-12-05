#ifndef GROUP_SEARCH_BATCHES_H
#define GROUP_SEARCH_BATCHES_H

/* Bounded forms of the cross-type neighbour-list builders, for the batched FOF search. Declared here, not in
   gpu_neighbor_list.h or group_search.h, so files that do not use them compile exactly as before. */

#include <vector>
#include <cstdint>
#include "../declarations/allvars.h"
#include "../mesh/neighbor_list.h"

struct gpu_spatial_index_t;

/* As the seven-argument form, with cached_idx: a spatial index of P_host kept by the caller across calls (built on first use);
 * max_pairs >= 0 with fit_sources: above that many pairs `out` comes back empty and *fit_sources is the longest prefix of the
 * active particles that fits (at least one); no stop is requested */
void gpu_build_cross_type_neighbor_list(struct particle_data *P_host, int num_total, int *i_active_indices, int num_active,
                                        const double *i_search_radii_host, int j_type_bitmask, int search_mode,
                                        neighbor_list_t *out, gpu_spatial_index_t *cached_idx, int64_t max_pairs, int *fit_sources);

/* As the six-argument form, with cached_idx: a spatial index of `particles` kept by the caller across calls (built on first use,
   freed by the caller); max_pairs >= 0 with fit_sources: above that many pairs nl comes back empty and *fit_sources is the
   longest prefix of the sources that fits (at least one), to be searched again */
void group_search_build_cross_type_nl(std::vector<particle_data> &particles, int *sources, int nsources,
                                      double *radii, int j_type_mask, neighbor_list_t *nl,
                                      gpu_spatial_index_t *cached_idx, int64_t max_pairs, int *fit_sources);

#endif
