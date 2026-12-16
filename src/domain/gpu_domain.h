/* gpu_domain.h -- direct (GPU-resident) domain_exchange wire API of gpu_domain.cc.
 * Include after allvars.h. MPI only ever sees the fixed GizmoLetMpiWindows slabs. */
#ifndef GIZMO_GPU_DOMAIN_H
#define GIZMO_GPU_DOMAIN_H

/* One message: the rows [first, first + count) of a stream (gas streams < NTask), packed as
 * particle_data[count] | (gas) gas_cell_data[count] at gas_offset | peanokey[count] at key_offset.
 * Sends index the export order; receives give the destination slot in P[]/CellP[]. */
struct DomainMigrationSlice {
    int peer, stream, first, count, offset, gas_offset, key_offset, bytes;
};

/* Reserve persistent device scratch for one direct exchange (keys + per-round slice table)
 * and upload the send keys (in export order) once. Receive keys land in device scratch:
 * gas rows [gas_base, gas_base + nrecv_gas), others [other_base, other_base + nrecv - nrecv_gas). */
int  gpu_domain_exchange_begin(int nsend, const peanokey *send_keys, int nrecv, int nrecv_gas,
                               int gas_base, int other_base, int max_slices);
/* One round: upload the slice table, encode every send into window_send with one kernel, fence.
 * remapped: export order entries carry (cell << 32 | part) after round-0 parking. */
int  gpu_domain_exchange_encode(const struct DomainMigrationSlice *sends, int nsends,
                                const struct DomainMigrationSlice *recvs, int nrecvs,
                                unsigned char *window_send, bool remapped);
/* Decode every receive of the round (table from the last encode call) with one kernel, fence. */
int  gpu_domain_exchange_decode(int nrecvs, const unsigned char *window_recv);
/* Copy the received keys to the host once, after the last round. */
int  gpu_domain_exchange_recv_keys(peanokey *gas_dst, int nrecv_gas, peanokey *other_dst, int nrecv_other);
/* Full decomposition has retired the tree and drained particle users. Try a
 * fresh device-preferred managed buffer, preserving the prefix and zeroing its tail. */
void *gpu_domain_resize_device_rows(const void *src, size_t bytes, size_t prefix, const char *label, size_t arena_bytes);
int resize_particle_storage_at_domain_boundary(int new_maxpart);

/* Fallback pack reusing the export order a declined direct exchange already left on the device.
 * Returns 0 (untouched) if that order is not current for (n, count_togo). */
int  gpu_domain_pack_exports_reusing_order(int n, long count_togo, long count_togo_gas,
                                           struct particle_data *part_host, struct gas_cell_data *gas_host);

#endif
