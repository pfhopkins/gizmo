/* gpu_domain_sort.h
 *
 * Device ordering of particles by Peano-Hilbert key, for the top-tree build (domain_determineTopTree) and the
 * Peano-Hilbert reorder of P[]/CellP[] (peano_hilbert_order).
 *
 * The order is total: ascending key, then ascending slot.  The host sorts use the same comparator, so the device and
 * the host produce the one permutation and a decomposition is bitwise the same whichever of them ran it.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef GIZMO_GPU_DOMAIN_SORT_H
#define GIZMO_GPU_DOMAIN_SORT_H

/* Same layout as the (key, index) records domain.cc and peano.cc sort on the host (checked there). */
struct gpu_domain_key_slot
{
    peanokey key;
    int index;
};

/* out_host[j] = {key of slot s_j, s_j} for slots [0, n) in ascending (key, slot) order.  The keys are the ones
 * gpu_domain_peano_keys() just left on the device when keys_on_device is set, else read from keys_host.
 * 1 = done; 0 = declined -- out_host is untouched, except after a failed staged copy back, which may have written
 * part of it (the caller then rebuilds all of out_host on the host). */
int gpu_domain_sort_key_slots(const peanokey *keys_host, int n, int keys_on_device, struct gpu_domain_key_slot *out_host);

/* Permute slots [lo, lo + n) of P[] (and CellP[] with with_cells) into ascending (keys_host[slot], slot) order,
 * where the records live.  *moved_out = number of slots whose occupant changed.
 *  1 = done;
 *  0 = declined with nothing changed -- including when two keys are equal, so that the host path, which owns the
 *      coincident-particle scan, sees them;
 * -1 = device failure, possibly after the records began to move (a controlled stop has been requested; do not
 *      replay on the host).  Peak device scratch is the larger of the radix sort (~48-64 B/slot plus temp)
 *      and the 4 B/slot permutation plus one record array, admitted only under the dynamic HBM ceiling. */
int gpu_domain_peano_reorder(const peanokey *keys_host, int lo, int n, int with_cells, long long *moved_out);
int gpu_domain_peano_reorder_ex(const peanokey *keys_host, int lo, int n, int with_cells, int skip_coinc_check, long long *moved_out);
/* First-ordering SSOT coincidence check on device after [0, n_gas) and [n_gas, n_tot) have been
 * reordered into ascending Peano-key order. Returns 1 if provably zero same-species and cross-species
 * coincident pairs exist under peano_positions_are_coincident(), 0 to fall back to host coincident_pass(). */
int gpu_domain_peano_check_first_ordering(int n_gas, int n_tot);

#endif
