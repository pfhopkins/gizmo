/* gpu_domain.h -- direct (GPU-resident) domain_exchange wire API of gpu_domain.cc.
 * Include after allvars.h. MPI only ever sees fixed migration slabs. */
#ifndef GIZMO_GPU_DOMAIN_H
#define GIZMO_GPU_DOMAIN_H

constexpr int GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES = 256 * 1024 * 1024;

/* Generate resident keys, with explicit publication for a host consumer. */
int gpu_domain_build_keys(int n);
int gpu_domain_copy_keys(peanokey *key_out, int n);
int gpu_domain_copy_leaves_to_host(int *pleaf_out, int n);
int gpu_domain_dest_from_leaves(const int *owners, int nleaves, int n);

/* Device-resident costing and fused top-leaf histogramming (OTH-05). */
struct GpuDomainCostTotals {
    double sums[5];
    double extra_all;
    double subcycle_total;
    double subcycle_hist_total;
    int    subcycle_hist_valid;
    int    ntype[6];
};
int gpu_domain_cost_totals(int n, int prepay, int grnr, uint64_t active_timebin_mask,
                           struct GpuDomainCostTotals *out);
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
    int use_subcycle_hist;
    int ntb;
    const int *last_k_for_bin;
};
int gpu_domain_sumcost_fits(int n, int n_topnodes, int n_topleaves, int ntb, int has_subcycle);
int gpu_domain_sumcost_leaves(const struct GpuDomainSumCostParams *params,
                              float *local_work_out, float *local_work_gas_out,
                              float *local_work_sub_out, int *local_count_out,
                              int *local_count_gas_out, float *bin_grav_out,
                              float *bin_hydro_out);

struct GizmoDomainMpiWindows;
/* Agree on the slab size on the first eligible exchange, then reuse the fixed pool. */
int gpu_domain_migration_window_bytes(void);
int gpu_domain_migration_windows(struct GizmoDomainMpiWindows *windows);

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

bool gpu_domain_reset_work_history(int n);

/* Single-authority per-gas-cell accumulated smoothed-level subcycle work history (OTH-07).
 * Lives on device HBM when particle storage is device-resident on discrete GPU, or host memory
 * on host/coherent/CPU backends; kept synchronized across rearrange/spawn/elimination. */
void gpu_domain_subcycle_history_reset(int n_gas);
void gpu_domain_subcycle_history_invalidate(void);
void gpu_domain_subcycle_history_sync_layout_gen(int n_gas);
int  gpu_domain_subcycle_history_is_valid(int n_gas);
void gpu_domain_subcycle_history_resize(int new_n_gas);
void gpu_domain_subcycle_history_zero_slots(const int *slots, int count);
void gpu_domain_subcycle_history_move_disjoint(const int *dst, const int *src, int count, int new_n_gas);
void gpu_domain_subcycle_history_move_seq(const int *dst, const int *src, int count, int new_n_gas);
void gpu_domain_subcycle_history_accumulate_device(const int *d_active, const uint64_t *d_tagged_strides,
                                                   uint64_t stride_stamp, int stride_span,
                                                   int n_rows, int n_sub, int sentinel, int n_gas);
void gpu_domain_subcycle_history_accumulate_host(const int *h_active, const int *h_stride,
                                                 int n_rows, int n_sub, int sentinel, int n_gas);
const float *gpu_domain_subcycle_history_host_cache_acquire(int n_gas, int *n_out);
void gpu_domain_subcycle_history_host_cache_release(void);

/* Fallback pack reusing the export order a declined direct exchange already left on the device.
 * Returns 0 (untouched) if that order is not current for (n, count_togo). */
int  gpu_domain_pack_exports_reusing_order(int n, long count_togo, long count_togo_gas,
                                           struct particle_data *part_host, struct gas_cell_data *gas_host);

#endif
