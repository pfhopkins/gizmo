/* gpu_domain.h -- direct (GPU-resident) domain_exchange wire API of gpu_domain.cc.
 * Include after allvars.h. MPI only ever sees fixed migration slabs. */
#ifndef GIZMO_GPU_DOMAIN_H
#define GIZMO_GPU_DOMAIN_H

int gpu_domain_find_closest_eligible_gas(int ngas, double px, double py, double pz, int *best_j_out);

#include <vector>

constexpr int GIZMO_DOMAIN_MIGRATION_WINDOW_BYTES = 256 * 1024 * 1024;

/* Generate resident keys, with explicit publication for a host consumer. */
int gpu_domain_build_keys(int n);
int gpu_domain_copy_keys(peanokey *key_out, int n);
int gpu_domain_dest_from_leaves(const int *owners, int nleaves, int n);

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

/* Exact device build of reconstruct_timebins' threading: next/prev[0, n), first/last/count/count_gas
 * per bin, and the active list (active bins ascending, slots ascending, positive mass). 1 when done;
 * 0 when declined or failed, after which the caller rebuilds every output on the host. */
int  gpu_domain_timebin_links(int n, const int *active_bins, int *next, int *prev, int *first, int *last,
                              int *count, int *count_gas, std::vector<int> &active);

/* Fallback pack reusing the export order a declined direct exchange already left on the device.
 * Returns 0 (untouched) if that order is not current for (n, count_togo). */
int  gpu_domain_pack_exports_reusing_order(int n, long count_togo, long count_togo_gas,
                                           struct particle_data *part_host, struct gas_cell_data *gas_host);

#endif
