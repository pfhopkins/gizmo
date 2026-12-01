#ifndef FORCE_NODE_DRIFT_SYNC_H
#define FORCE_NODE_DRIFT_SYNC_H

/* The lazy per-node drift inside the threaded host tree walks (the Mode-B neighbour walk and the gravity and
 * Ewald walks), where one thread may read a node's geometry while another drifts that same stale node.
 *
 * Publication: force_drift_node writes Nodes[no].Ti_current LAST (after every center/len/Extnodes update), with a
 * release store; every freshness test on these paths is an acquire load.  So a thread that observes the fresh
 * Ti_current also observes the fresh geometry, and the "Ti_current == time => geometry fresh" fast path is
 * race-free with no atomic node fields.  Other Ti_current writers (tree build / finalize, LET unpack, the serial
 * drift loops) run in phases that never overlap these walks.
 *
 * Mutual exclusion: two threads must not drift the same node at once.  tree_node_bring_current takes a lock
 * chosen by the node's index from a fixed table of cache-line-padded locks, re-checks under it, and drifts.
 * force_drift_node touches only node `no` (its Nodes / Extnodes entries) plus atomics, so threads drifting
 * different nodes need not wait for each other; one global lock made every drifting thread queue behind every
 * other.  All three walks share the one table, defined once in forcetree_update.cc.
 *
 * GCC/Clang atomic builtins (not std::atomic_ref) so one source compiles under c++17 and c++20.  Requires
 * allvars.h (Nodes, integertime) already in scope. */

static inline integertime tree_node_ti_current_acquire(int no)
{
    return __atomic_load_n(&Nodes[no].Ti_current, __ATOMIC_ACQUIRE);
}

static inline void force_drift_node_publish_current(int no, integertime time1)
{
    __atomic_store_n(&Nodes[no].Ti_current, time1, __ATOMIC_RELEASE);
}

/* Drift node `no` to time1 under its lock, unless another thread got there first (defined in forcetree_update.cc). */
void tree_node_bring_current_locked(int no, integertime time1);

/* For a threaded walk: make node `no` current at time1.  A node already current costs one acquire load. */
static inline void tree_node_bring_current(int no, integertime time1)
{
    if(tree_node_ti_current_acquire(no) != time1) {tree_node_bring_current_locked(no, time1);}
}

#endif
