/* gpu_peano_walk.h
 *
 * Host-side mirror lifecycle for the device Peano walk.  GPU kernels that
 * need to map particles to topleaves call into the
 * device-side primitives in gpu_peano_walk_functions.h, which read from
 * device-only mirrors (Device HBM on discrete GPUs, SharedSpace on coherent
 * APU/host backends) of TopNodes[], DomainNodeIndex[], and DomainTask[].
 * This header declares the host-side lifecycle:
 *
 *   - gpu_peano_walk_acquire(): copy host TopNodes[] / DomainNodeIndex[] /
 *     DomainTask[] into the device mirrors (scales up to O(10^5-10^6) entries
 *     at 1,024 ranks).  Should be called after force_create_empty_nodes
 *     (which populates DomainNodeIndex) and before any GPU build kernel.
 *
 *   - gpu_peano_walk_release(): free device mirrors.  Called at
 *     shutdown / from gpu_gravity_tree_release().
 *
 *   - gpu_peano_walk_topnodes() / gpu_peano_walk_domain_node_index() /
 *     gpu_peano_walk_domain_task():
 *     accessors for device-accessible pointers ONLY (must NOT be dereferenced
 *     on the host).  Return NULL until acquire() has been called.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef GIZMO_GPU_PEANO_WALK_H
#define GIZMO_GPU_PEANO_WALK_H

#include <stdint.h>


struct topnode_data;  /* forward decl; defined in declarations/allvars.h */

#ifdef __cplusplus
extern "C" {
#endif

/* Copy host TopNodes[0..NTopnodes), DomainNodeIndex[0..NTopleaves), and
 * DomainTask[0..NTopleaves) into device-only mirrors (Device HBM on discrete
 * GPUs).  Allocates / grows mirrors on first call or capacity growth, and
 * skips redundant uploads when a mirror's epoch + count + host pointer match.
 * Returns 0 on success. */
int gpu_peano_walk_acquire(void);

/* Mark device mirrors dirty when their host source arrays are mutated or swapped
 * (full/light domain decomposition, domain parking/restoration, restart read, or
 * force_create_empty_nodes populating DomainNodeIndex). */
void gpu_peano_walk_mark_topnodes_dirty(void);
void gpu_peano_walk_mark_domain_task_dirty(void);
void gpu_peano_walk_mark_domain_idx_dirty(void);
void gpu_peano_walk_mark_all_dirty(void);

/* Current TopNodes and DomainTask host-mutation epochs. */
uint64_t gpu_peano_walk_topnodes_epoch(void);
uint64_t gpu_peano_walk_domain_task_epoch(void);

/* Free device mirrors.  Idempotent. */
void gpu_peano_walk_release(void);

/* Device-only accessors (do not dereference on host) -- return NULL if not yet acquired. */
const struct topnode_data *gpu_peano_walk_topnodes(void);
const int                 *gpu_peano_walk_domain_node_index(void);
const int                 *gpu_peano_walk_domain_task(void);

/* Pure read-only currency checks for the already-uploaded DomainNodeIndex / DomainTask
 * device mirrors (live device ptr, live host src ptr identity, capacity >= NTopleaves,
 * uploaded length == NTopleaves, nonzero uploaded epoch == current host-mutation epoch).
 * Assumes host arrays are live (not called mid-teardown). Zero allocation, upload, fence,
 * or state mutation. Returns 1 if current (writing the strictly monotonic upload sequence
 * ID of the live uploaded mirror to *upload_seq_out when non-null, distinguishing every
 * replacement upload even at the same device address/length/host epoch), 0 otherwise
 * (*upload_seq_out = 0). */
int gpu_peano_walk_domain_node_index_current(uint64_t *upload_seq_out);
int gpu_peano_walk_domain_task_current(uint64_t *upload_seq_out);

#ifdef __cplusplus
}
#endif


#endif /* GIZMO_GPU_PEANO_WALK_H */
