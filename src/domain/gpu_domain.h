/* gpu_domain.h -- direct (GPU-resident) domain_exchange wire API of gpu_domain.cc.
 * Include after allvars.h. MPI only ever sees fixed migration slabs. */
#ifndef GIZMO_GPU_DOMAIN_H
#define GIZMO_GPU_DOMAIN_H

constexpr int GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES = 256 * 1024 * 1024;
constexpr int DOMAIN_MAX_SUBCYCLE_TOTAL_BANDS = 6;
constexpr int DOMAIN_MAX_SUBCYCLE_HIFREQ_BANDS = 5;
constexpr int DOMAIN_MAX_SUBCYCLE_BANDS = DOMAIN_MAX_SUBCYCLE_TOTAL_BANDS + DOMAIN_MAX_SUBCYCLE_HIFREQ_BANDS;
constexpr int DOMAIN_MAX_COOLING_BANDS = 5;
constexpr int DOMAIN_MAX_GRAV_BANDS = 4;
#if !(DOMAIN_TIMEBINS == 1)
#define DOMAIN_GRAV_BANDS_BALANCED 1
#endif
#if defined(COOLING) && !defined(CHIMES) && !defined(COOL_GRACKLE) && !defined(SGCHEM_ACTS_ON_GAS) && !(DOMAIN_TIMEBINS == 1)
#define DOMAIN_COOLING_WORK_BALANCED 1
#endif

/* Generate resident keys, with explicit publication for a host consumer. */
int gpu_domain_build_keys(int n);
int gpu_domain_build_keys_and_check_extent(int n, int *outgrown_out);
void gpu_domain_invalidate_keys(void);
int gpu_domain_copy_keys(peanokey *key_out, int n);
int gpu_domain_copy_leaves_to_host(int *pleaf_out, int n);
int gpu_domain_dest_from_leaves(const int *owners, int nleaves, int n);
/* Fused 1-fence dest_from_leaves + flag_exports + count_togo. Returns:
 *  1 = dest, Type|=(32|16), *bytes_out, togo[], togo_gas[] all ready;
 *  2 = dest, Type|=32, *bytes_out ready (exceeded max_bytes_for_bit16; bit 16 cleared for serial loop);
 *  0 = declined (fall back to unfused path). */
int gpu_domain_dest_flag_and_count_togo(const int *owners, int nleaves, int n, int this_task, int ntask,
                                        int grnr, uint64_t p_bytes, uint64_t g_bytes,
                                        uint64_t max_bytes_for_bit16, uint64_t *bytes_out,
                                        int *togo, int *togo_gas);

/* Device-resident costing and fused top-leaf histogramming (OTH-05). */
struct GpuDomainCostTotals {
    double sums[5];
    double extra_all;
    double subcycle_total;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && !(DOMAIN_TIMEBINS == 1)
    double subcycle_raw_by_bin[TIMEBINS];
    double subcycle_hifreq_raw_by_bin[TIMEBINS];
#endif
#ifdef DOMAIN_COOLING_WORK_BALANCED
    double cooling_raw_by_bin[TIMEBINS];
    long long cooling_hinted_count;
    long long cooling_gas_count;
#endif
#ifdef DOMAIN_GRAV_BANDS_BALANCED
    double grav_raw_by_bin[TIMEBINS];
#if defined(GALSF) && !defined(CHIMES)
    double extra_raw_by_bin[TIMEBINS];
#endif
#endif
    int    ntype[6];
};
int gpu_domain_cost_totals(int n, int prepay, int grnr, uint64_t active_timebin_mask,
                           int subcycle_ref_bin, struct GpuDomainCostTotals *out);
int gpu_domain_timebin_totals(int n, int prepay, int grnr, uint64_t active_timebin_mask,
                              double stellar_prior_scale, int ntb, const int *last_k_for_bin,
                              double *grav_out, double *hydro_out);
struct GpuDomainSumCostParams {
    int n;
    int n_topnodes;
    int n_topleaves;
    int prepay;
    int grnr;
    uint64_t active_timebin_mask;
    double inv_grav_total;
    double inv_hydro_total;
    double stellar_prior_scale;
    double subcycle_norm_factor;
    int subcycle_ref_bin;
    int n_sub_bands;
    int n_sub_total_bands;
    const signed char *sub_band_for_bin;
    const signed char *sub_hi_band_for_bin;
    int add_subcycle_to_work;
    double cooling_norm_factor;
    int cooling_ref_bin;
    int n_cool_bands;
    const signed char *cool_band_for_bin;
    int add_cooling_to_work;
    int n_grav_bands;
    const signed char *grav_band_for_bin;
    int ntb;
    const int *last_k_for_bin;
};
int gpu_domain_sumcost_fits(int n, int n_topnodes, int n_topleaves, int ntb, int n_sub_bands, int n_cool_bands,
                            int n_grav_bands = 0);
int gpu_domain_sumcost_leaves_device(const struct GpuDomainSumCostParams *params, bool defer_fence = false);
int gpu_domain_sumcost_reduce_to_segments(int n_topleaves, int n_segments,
                                          const int *seg_start, const int *seg_end,
                                          int n_sub_bands, int n_cool_bands, int n_grav_bands,
                                          double *seg_out, int n_timebins = 0);
int gpu_domain_sumcost_leaves_copy_d2h(const struct GpuDomainSumCostParams *params,
                                       float *local_work_out, float *local_work_gas_out,
                                       float *local_work_sub_out, float *local_work_cool_out,
                                       float *local_work_grav_out,
                                       int *local_count_out, int *local_count_gas_out,
                                       float *bin_grav_out, float *bin_hydro_out);
int gpu_domain_sumcost_leaves(const struct GpuDomainSumCostParams *params,
                              float *local_work_out, float *local_work_gas_out,
                              float *local_work_sub_out, float *local_work_cool_out,
                              float *local_work_grav_out,
                              int *local_count_out, int *local_count_gas_out,
                              float *bin_grav_out, float *bin_hydro_out);

struct GizmoDomainMpiWindows;
/* Agree on the slab size on the first eligible exchange, then reuse the fixed pool. */
int gpu_domain_migration_window_bytes(void);
int gpu_domain_migration_windows(struct GizmoDomainMpiWindows *windows);
/* Fixed-address pinned staging slab for intra-node migration slices (freed with migration windows). */
struct DomainMigrationPinRun {
    size_t dev_off;
    size_t pin_off;
    size_t bytes;
};
int gpu_domain_migration_pin_slab(int slab, unsigned char **pin_send, unsigned char **pin_recv, size_t *cap_bytes);
int gpu_domain_migration_copy_runs_async(unsigned char *pin_buf, unsigned char *dev_buf,
                                         const struct DomainMigrationPinRun *runs, int n_runs, int d2h);

/* One message: the rows [first, first + count) of a stream (gas streams < NTask), packed as
 * particle_data[count] | (gas) gas_cell_data[count] at gas_offset | peanokey[count] at key_offset.
 * Sends index the export order; receives give the destination slot in P[]/CellP[]. */
struct DomainMigrationSlice {
    int peer, stream, first, count, offset, gas_offset, key_offset, bytes;
};

/* Reserve persistent device scratch for one direct exchange (keys + per-round slice table)
 * and prepare the send keys once. A null send_keys gathers resident keys in export order. Receive keys land in device scratch:
 * gas rows [gas_base, gas_base + nrecv_gas), others [other_base, other_base + nrecv - nrecv_gas). */
int  gpu_domain_exchange_begin(int nsend, const peanokey *send_keys, int nrecv, int nrecv_gas,
                               int gas_base, int other_base, int max_slices, int window_bytes);
/* Validate and upload the immutable descriptors for the next encode/decode. */
int  gpu_domain_exchange_prepare(const struct DomainMigrationSlice *sends, int nsends,
                                 const struct DomainMigrationSlice *recvs, int nrecvs);
/* Async callers must finish the kernel before reusing descriptors or the slab. */
int  gpu_domain_exchange_encode(unsigned char *window_send, bool remapped, bool async);
int  gpu_domain_exchange_decode(const unsigned char *window_recv, bool async);
/* 1: complete, 0: pending, -1: failed and drained. */
int  gpu_domain_exchange_query(bool block);
/* Copy the received keys to the host once, after the last round. */
int  gpu_domain_exchange_recv_keys(peanokey *gas_dst, int nrecv_gas, peanokey *other_dst, int nrecv_other);
/* Seconds per phase of particle-capacity migrations, accumulated by gpu_domain_resize_device_rows. */
struct GpuResizeTiming {double alloc, prefetch, zero, copy;};
/* Full decomposition has retired the tree and drained particle users. Try a
 * fresh device-preferred managed buffer, preserving the prefix and zeroing its tail. */
void *gpu_domain_resize_device_rows(const void *src, size_t bytes, size_t prefix, const char *label, size_t arena_bytes,
                                    struct GpuResizeTiming *timing);
int resize_particle_storage_at_domain_boundary(int new_maxpart);

bool gpu_domain_reset_work_history(int n, float decay = 0.0f);

/* Fallback pack reusing the export order a declined direct exchange already left on the device.
 * Returns 0 (untouched) if that order is not current for (n, count_togo). */
int  gpu_domain_pack_exports_reusing_order(int n, long count_togo, long count_togo_gas,
                                           struct particle_data *part_host, struct gas_cell_data *gas_host);

/* Device reduction for find_dt_displacement_constraint (avoids full-arena host P[] XNACK scan). */
int  gpu_domain_displacement_stats(int n, double v[6], double mim[6], double mnm[6], long long count[6]);

/* Batched single-fence compaction + disjoint non-gas boundary relocation for domain_exchange_direct. */
struct GpuDomainCompactBatch {
    const int *park_part_dst, *park_part_src; int n_park_part;
    const int *park_cell_dst, *park_cell_src; int n_park_cell;
    const int *gas_dst, *gas_src;             int n_gas;
    const int *other_dst, *other_src;         int n_other;
    int shift_dst, shift_src, shift_count;
};
int  gpu_domain_exchange_compact_batch(const struct GpuDomainCompactBatch *batch);

#endif
