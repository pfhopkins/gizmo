/* gpu_topology_build.cc
 *
 * GPU tree-build data path: per-particle Peano-walk to topleaf, 128-bit
 * Morton key, parallel histogram + scan + scatter to bucket particles
 * by topleaf, per-topleaf Morton sort.  See gpu_topology_build.h for the
 * API.
 *
 * Topology emission, collocation handling, and overflow retry are
 * handled elsewhere.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "../core/gizmo_fatal.h"
#include "../domain/domain_key_functions.h"
#include "gpu_morton.h"
#include "gpu_morton_functions.h"
#include "gpu_peano_walk.h"
#include "gpu_peano_walk_functions.h"
#include "gpu_gravity_tree.h"
#include "gpu_topology_build.h"
#include <climits>


namespace {

/* SharedSpace scratch -- reused across tree builds, grown on demand. */
static int *g_sorted_idx          = NULL;  /* [npart]              */
static int *g_particle_topleaf    = NULL;  /* [npart]              */
static int *g_topleaf_start       = NULL;  /* [NTopleaves + 1]     */
static int *g_topleaf_count       = NULL;  /* [NTopleaves]         */
static int  g_npart_cap           = 0;
static int  g_topleaf_cap         = 0;

/* The build's counters and cursors that device threads update with atomics live in DEVICE memory.
 * In SharedSpace they lost increments on PCIe H100s running several ranks per GPU under MPS
 * (pfhopkins/gizmo#83): these are small buffers on pages the host also reads and writes during every
 * build, and the bucket scatter handed two particles one slot, leaving one in two top-leaf ranges and
 * one in none.  Prefetching the cursors to the device removed the loss, but a prefetch is only a hint
 * the driver may undo; why the driver left those pages off the device was not established.
 * Arrays that are only written or read stay in SharedSpace, as do the error flags (a lost increment
 * only under-counts a reported error) and the node-length maximum in
 * gpu_topology_grow_retained_paths, where a check against a device-memory copy of every update found
 * none lost. */
static int *g_topleaf_count_dev   = NULL;  /* [NTopleaves] bucket counts, accumulated here, then copied */
static int *g_topleaf_cursor_dev  = NULL;  /* [NTopleaves] scatter cursors */
static int  g_topleaf_dev_cap     = 0;
static constexpr size_t TOPO_DEVICE_SCRATCH_RETENTION_CAP = 256ULL * 1024ULL * 1024ULL;
static void *g_topo_rangesort_keys = NULL;
static void *g_topo_rangesort_vals = NULL;
static size_t g_topo_rangesort_retained_bytes = 0;
static void *g_topo_bfs_wl_a = NULL;
static void *g_topo_bfs_wl_b = NULL;
static size_t g_topo_bfs_retained_bytes = 0;

static void topo_free_device_pair_unfenced(void *a, void *b)
{
    gizmo_gpu_free_device_unfenced(a);
    gizmo_gpu_free_device_unfenced(b);
}

static void topo_free_device_pair_with_fence(void *a, void *b, const char *label)
{
    if(a || b) {Kokkos::fence(label);}
    topo_free_device_pair_unfenced(a, b);
}

static bool topo_retention_allows(size_t bytes, size_t replacing_bytes)
{
    const size_t retained_other = g_topo_rangesort_retained_bytes + g_topo_bfs_retained_bytes - replacing_bytes;
    return bytes <= TOPO_DEVICE_SCRATCH_RETENTION_CAP && retained_other <= TOPO_DEVICE_SCRATCH_RETENTION_CAP - bytes;
}
enum {TOPO_CTR_BFS_A = 0, TOPO_CTR_BFS_B, TOPO_CTR_BFS_NODES, TOPO_CTR_BFS_FAIL, TOPO_CTR_LEAF_CHAIN,
      TOPO_CTR_PREP_CROSSED, TOPO_CTR_PREP_UNRECOVERED, TOPO_CTR_PREP_OUTSIDE, TOPO_CTR_UNREACHED,
      TOPO_CTR_LEAF_BAD, TOPO_CTR_BUCKET_BAD,
      TOPO_CTR_CLAMP_OUTSIDE, TOPO_CTR_CLAMP_BAD, TOPO_CTR_CLAMP_FIRST_LEAF, TOPO_CTR_CLAMP_FIRST_NODE,
      TOPO_CTR_LEAF_CHK_FIRST, TOPO_CTR_LEAF_CHK_COUNT,
      TOPO_CTR_BFS_CUR, TOPO_CTR_BFS_LEVEL_GUARD, TOPO_CTR_BFS_NLEVELS,
      TOPO_NCOUNTERS};
static int *g_counters_dev        = NULL;  /* [TOPO_NCOUNTERS] */
static int *g_counters_host_pin   = NULL;  /* [TOPO_NCOUNTERS] pinned host staging for truly async D2H counter readback */
static int  g_counters_host_fb[TOPO_NCOUNTERS]; /* fallback if pinned alloc fails */
static int *g_bfs_bounds_dev      = NULL;  /* [GIZMO_GPU_MORTON_MAX_DEPTH + 6] for fused tail-BFS level bounds */
static int *g_bfs_bounds_host_pin = NULL;  /* pinned host staging for g_bfs_bounds_dev */

static int *topo_counters_dev(void)
{
    if(!g_counters_dev) {g_counters_dev = (int *) gizmo_gpu_alloc_device(TOPO_NCOUNTERS * sizeof(int), "treescratch_build_counters");}
    if(g_counters_dev && !g_counters_host_pin) {
        g_counters_host_pin = (int *) gizmo_gpu_alloc_pinned_host(TOPO_NCOUNTERS * sizeof(int), "treescratch_build_counters_host");
    }
    if(g_counters_dev && !g_bfs_bounds_dev) {
        g_bfs_bounds_dev = (int *) gizmo_gpu_alloc_device((GIZMO_GPU_MORTON_MAX_DEPTH + 6) * sizeof(int), "treescratch_bfs_bounds");
    }
    if(g_bfs_bounds_dev && !g_bfs_bounds_host_pin) {
        g_bfs_bounds_host_pin = (int *) gizmo_gpu_alloc_pinned_host((GIZMO_GPU_MORTON_MAX_DEPTH + 6) * sizeof(int), "treescratch_bfs_bounds_host");
    }
    return g_counters_dev;
}
static int topo_counters_zero(Kokkos::DefaultExecutionSpace &ex, int first, int n)
{
    try {
        Kokkos::deep_copy(ex, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >(g_counters_dev + first, n), 0);
        return 0;
    } catch(...) {
        return 1;
    }
}
static void topo_drain_or_abort(Kokkos::DefaultExecutionSpace &ex, const std::string &fence_label, const char *op)
{
    try {
        ex.fence(fence_label);
    } catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "%s fence failed: %s", op ? op : "topo", e.what());
        gizmo_fatal_hard_exit_reviewed(90009004, msg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009004, op ? op : "topo fence failed", __FILE__, __LINE__, __FUNCTION__);
    }
}
static const std::string g_topo_counters_recover_lbl("topo_counters_recover");

static int topo_counters_get(Kokkos::DefaultExecutionSpace &ex, int first, int *vals, int n,
                             const std::string &fence_label,
                             const std::string *recover_label = nullptr)
{
    int *dst = g_counters_host_pin ? g_counters_host_pin : g_counters_host_fb;
    int copy_ok = 1;
    try {
        if(g_counters_host_pin) {
            Kokkos::deep_copy(ex,
                              Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >(dst, n),
                              Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >(g_counters_dev + first, n));
        } else {
            Kokkos::deep_copy(ex,
                              Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >(dst, n),
                              Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >(g_counters_dev + first, n));
        }
    } catch(const std::exception &e) {
        printf("topo_counters_get: copy failed: %s\n", e.what());
        copy_ok = 0;
    } catch(...) {
        printf("topo_counters_get: copy failed (unknown exception)\n");
        copy_ok = 0;
    }
    /* Always drain the execution space before callers inspect the error sentinel or free worklists.
     * On a recoverable first-fence exception, attempt the recovery fence and return failure so
     * callers route into the collective stop poll; hard-exit only if recovery itself fails. */
    int fence_ok = 1;
    try {
        ex.fence(fence_label);
    } catch(const std::exception &e) {
        printf("topo_counters_get: fence failed: %s\n", e.what());
        fence_ok = 0;
    } catch(...) {
        printf("topo_counters_get: fence failed (unknown exception)\n");
        fence_ok = 0;
    }
    if(!fence_ok) {
        const std::string &rlbl = recover_label ? *recover_label : g_topo_counters_recover_lbl;
        topo_drain_or_abort(ex, rlbl, "topo_counters_get_recover");
        return 1;
    }
    if(!copy_ok) {return 1;}
    memcpy(vals, dst, (size_t) n * sizeof(int));
    return 0;
}

/* Subset-build slot->particle map. force_treebuild(npart, mp) may request a
 * tree over an arbitrary subset of P[] (mp[i].index, e.g. SUBFIND per-species
 * density or collective unbinding). The build pipeline is slot-indexed (slot i
 * in 0..npart-1); g_slot_to_particle[slot] gives the real P[] index. Identity
 * (mp==NULL, full-tree builds) leaves g_slot_map_active=0 and the map unused.
 * Scratch-owned + reset per build: set definitively in gpu_topology_build_data_path
 * before it can be consumed, stays valid through gpu_topology_emit_bfs (incl.
 * overflow/retry), freed in gpu_topology_build_release. */
/* One record per tree leaf holding more than one particle, produced while the tree is emitted and
 * consumed by the three passes that finish the build: the members' Father[] entries, the capture of
 * the leaf's traversal successor, and the write of the member chain itself.  Holding the leaf's
 * range rather than its particles keeps this to four integers per leaf, and the head and tail are
 * recovered from the range when they are needed.
 *
 * Scratch, not tree state: it is reset at the start of every emit (a build that is retried must not
 * see the previous attempt's records) and kept alive across let_run_exchange() so the GPU LET packer
 * can pre-aggregate multi-particle leaves directly, then released by
 * gpu_topology_build_release_leaf_chain() at the end of let_run_exchange()/force_treebuild() before
 * anything can insert into the tree.  A leaf's membership is therefore never described anywhere that
 * could go stale, which is the same reason no member count is kept on the node.
 *
 * A leaf recorded here holds at least two particles, so there can be no more than half as many
 * records as there are particle slots. */
#if TREE_LEAF_BUCKET_SIZE > 1
static struct LeafChainRecord *g_leaf_chain = NULL;
static int   g_leaf_chain_count = 0;    /* records written by the last emit; counted on the device (TOPO_CTR_LEAF_CHAIN) */
static int   g_last_build_leaf_chain_count = 0; /* persists across gpu_leaf_chain_materialize() for LET pack gating */
static int   g_leaf_chain_cap = 0;
static bool  g_leaf_chain_in_use = false; /* guards g_leaf_chain against mid-BFS HBM-retry trim while count == 0 */
#endif

#if TREE_LEAF_BUCKET_SIZE > 1
static inline bool leaf_members_run_flat(void)
{
    /* Below this many members a team per leaf costs more in idle lanes than the division saves. */
    const int lanes_worth_dividing = 16;
    return gizmo_gpu_default_space_is_host() || (TREE_LEAF_BUCKET_SIZE < lanes_worth_dividing);
}
#endif

static int *g_slot_to_particle    = NULL;  /* [npart]; real index per build slot */
static int  g_slot_cap            = 0;     /* own capacity: lazily grown only for subset builds */
static int  g_slot_map_active     = 0;     /* 1 iff this build is a non-identity subset */

/* Retained attachment.  A particle whose CURRENT geometric topleaf belongs to another rank cannot be
 * bucketed there: the pseudo-particle exchange overwrites that node afterwards, and the subtree
 * holding the particle is left unreachable from the root, so its mass enters no rank's multipole
 * moments.  Such a particle is instead kept under the topleaf it hung from in the standing tree,
 * which this rank does own.  These record which slots needed that, so the two later stages -- clamping
 * the key into the retained leaf, and growing that leaf's path to cover the true position -- touch
 * only those particles rather than rescanning every particle. */
static int *g_retained_slots      = NULL;  /* [g_retained_n] re-attached particle slots */
static int  g_retained_cap        = 0;
static int  g_retained_n          = 0;
/* npart whose keys and leaves are already computed and whose retained attachments are already
 * applied, or -1.  Positions, TopNodes and the retained attachment do not change while a build
 * retries for a larger arena, so the work is done once and every attempt reuses it. */
static int  g_prepared_npart      = -1;
static int  g_topleaf_data_full_npart = -1;
#if TREE_LEAF_BUCKET_SIZE > 1
/* How many particles the sorted order above currently describes.  A build may cover an arbitrary
 * subset of the particles, so this is not the tree's capacity and not the scratch's capacity: it is
 * the extent that leaf records are checked against.  Only leaves holding several particles are
 * described by range, so this is not kept when they cannot occur. */
static int  g_sorted_npart        = 0;
#endif

/* Allocate/grow a SharedSpace int buffer. `label` is a stable string literal
   (the memory ledger classifies allocations by label; a stack buffer must not be
   relied on to survive into the free callback). */
static int *grow_int_buffer(int *buf, int old_cap, int new_cap, const char *label) {
    if(old_cap >= new_cap) {return buf;}
    if(buf) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(buf);}
    buf = (int *) gizmo_gpu_alloc_shared((long)new_cap * sizeof(int), label);
    if(!buf) {
        printf("gpu_topology_build: %s alloc failed (n=%d)\n", label, new_cap);
    }
    return buf;
}

static void topo_free_topleaf_pair(int *&first, int *&second, int &capacity, bool device)
{
    if(device) {
        topo_free_device_pair_with_fence(first, second, "topo_topleaf_scratch_grow");
    } else {
        if(first) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(first);}
        if(second) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(second);}
    }
    first = second = NULL;
    capacity = 0;
}

static int topo_grow_topleaf_pair(int *&first, int *&second, int &capacity, int need, bool device,
                                 const char *first_label, const char *second_label, bool allow_padding)
{
    topo_free_topleaf_pair(first, second, capacity, device);
    const int pad = MaxTopNodes > NTopnodes ? MaxTopNodes - NTopnodes : 0;
    int target = need;
    if(allow_padding && pad > 0 && need <= INT_MAX - pad && !gizmo_gpu_default_space_is_host()
       && gizmo_gpu_let_hbm_fits((size_t)(need + pad) * 2 * sizeof(int))) {target += pad;}

    auto alloc = device ? gizmo_gpu_alloc_device : gizmo_gpu_alloc_shared;
    while(true) {
        first = (int *) alloc((size_t)target * sizeof(int), first_label);
        second = first ? (int *) alloc((size_t)target * sizeof(int), second_label) : NULL;
        if(second) {capacity = target; return 0;}
        if(first) {
            if(device) {gizmo_gpu_free_device_unfenced(first);}
            else {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(first);}
            first = NULL;
        }
        if(target == need) {break;}
        target = need;
    }
    printf("gpu_topology_build: leaf scratch allocation failed for %s / %s (n=%d)\n",
           first_label, second_label, need);
    return 1;
}

/* The device's route from a position to a (Peano, Morton) key pair.  The position -> integer
 * coordinate mapping is the shared one in domain_key_functions.h, the same source the host
 * decomposition keys with; the bucketing kernel, the retained-attachment recovery and the clamp
 * all come through here. */
KOKKOS_INLINE_FUNCTION peanokey topo_key_of_position_(double x, double y, double z,
                                                      double dc0, double dc1, double dc2,
                                                      double dlen, int bits, Morton128 *morton_out)
{
    uint64_t c[3];
    domain_key_integer_coordinates(x, y, z, dc0, dc1, dc2, dlen, bits, c);
    Morton128 m;
    peanokey pkey = gpu_peano_and_morton_key(c[0], c[1], c[2], bits, &m);
    *morton_out = m;
    return pkey;
}

/* Everything the bucketing and the pre-build retained-attachment stage both need: the device mirrors,
 * the particle arena, the Morton key buffer, and the scratch sized to this build.  Factored out so the
 * two entry points acquire identically rather than by two copies of the same sequence. */
struct topo_build_ctx {
    Morton128                 *keys;
    struct particle_data      *P_dev;
    const struct topnode_data *tn;
    const int                 *dni;
};

static int topo_acquire_(int npart, const struct unbind_data *mp, const char *site, struct topo_build_ctx *ctx, int peano_already_acquired)
{
    /* Reset the subset map state first: any early-return failure below then
     * leaves an identity (safe) build, never a stale subset map from a prior
     * build that gpu_topology_emit_bfs could consume. */
    g_slot_map_active = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(const std::exception &e) {
        printf("gpu_topology_build: All-mirror sync failed in topo_acquire_: %s\n", e.what());
        Kokkos::DefaultExecutionSpace ex;
        topo_drain_or_abort(ex, g_topo_counters_recover_lbl, "topo_acquire_all_sync");
        return 2;
    } catch(...) {
        printf("gpu_topology_build: All-mirror sync failed in topo_acquire_\n");
        Kokkos::DefaultExecutionSpace ex;
        topo_drain_or_abort(ex, g_topo_counters_recover_lbl, "topo_acquire_all_sync");
        return 2;
    }

    /* Acquire dependencies. When called from gpu_topology_build_data_path(),
     * force_treebuild_single() just acquired the peano-walk mirrors 24 lines earlier
     * with no intervening mutation to TopNodes/DomainNodeIndex/DomainTask. */
    if(!peano_already_acquired || !gpu_peano_walk_topnodes() || !gpu_peano_walk_domain_node_index()) {
        int rc = gpu_peano_walk_acquire();
        if(rc) {printf("gpu_topology_build: gpu_peano_walk_acquire failed\n"); return rc;}
    }
    ctx->keys = gpu_morton_keys_acquire(npart);
    if(!ctx->keys) {return 1;}

    gpu_particles_arena_set_site(site);
    gpu_particles_arena_acquire(NumPart, P, CellP);
    ctx->P_dev = gpu_particles_arena_P();
    if(!ctx->P_dev) {printf("gpu_topology_build: P_dev null\n"); return 1;}

    ctx->tn  = gpu_peano_walk_topnodes();
    ctx->dni = gpu_peano_walk_domain_node_index();
    if(!ctx->tn || !ctx->dni) {printf("gpu_topology_build: peano-walk mirrors null\n"); return 1;}

    /* Grow per-particle scratch (at least one slot, so a rank holding no particles has storage). */
    const int npart_cap_needed = (npart > 1) ? npart : 1;
    if(g_npart_cap < npart_cap_needed) {
        g_sorted_idx       = grow_int_buffer(g_sorted_idx,       g_npart_cap, npart_cap_needed, "treescratch_build_sorted_idx");
        g_particle_topleaf = grow_int_buffer(g_particle_topleaf, g_npart_cap, npart_cap_needed, "treescratch_build_particle_topleaf");
        if(!g_sorted_idx || !g_particle_topleaf) {g_npart_cap = 0; return 1;}
        g_npart_cap = npart_cap_needed;
    }
#if TREE_LEAF_BUCKET_SIZE > 1
    /* The particle count THIS build sorts.  Set here, where the sorted order is established, so it
     * is right for a subset build too: the retained-attachment prepass runs only for a whole-tree
     * build, so a bound taken from there is absent exactly when a group or subset tree is built. */
    g_sorted_npart = npart;
#endif

    /* Subset build ONLY: lazily allocate (own capacity) + stage the real-particle
     * index per slot. Identity/full builds (mp==NULL) keep g_slot_to_particle NULL
     * and g_slot_map_active=0 (set at function entry) -> slot==real, zero extra cost.
     * SharedSpace is host-writable; consumed on device by Kernel 1 + emit_bfs. */
    if(mp) {
        if(g_slot_cap < npart) {
            g_slot_to_particle = grow_int_buffer(g_slot_to_particle, g_slot_cap, npart, "treescratch_build_slot_to_particle");
            if(!g_slot_to_particle) {g_slot_cap = 0; return 1;}
            g_slot_cap = npart;
        }
        for(int s = 0; s < npart; s++) {g_slot_to_particle[s] = mp[s].index;}
        g_slot_map_active = 1;
    }
    /* Reserve the mandatory counter block before attempting scratch padding. */
    if(!topo_counters_dev()) {printf("gpu_topology_build: device counter block alloc failed\n"); return 1;}
    /* Grow the backing storage, leaving logical leaf ranges and sentinels unchanged. */
    const int leaf_slots = NTopleaves + 1;
    const auto acquire_leaf_scratch = [&](bool allow_padding) {
        if(g_topleaf_cap < leaf_slots &&
           topo_grow_topleaf_pair(g_topleaf_start, g_topleaf_count, g_topleaf_cap, leaf_slots, false,
                                 "treescratch_build_topleaf_start", "treescratch_build_topleaf_count", allow_padding)) {return 1;}
        if(g_topleaf_dev_cap < leaf_slots &&
           topo_grow_topleaf_pair(g_topleaf_count_dev, g_topleaf_cursor_dev, g_topleaf_dev_cap, leaf_slots, true,
                                 "treescratch_build_topleaf_count_dev", "treescratch_build_topleaf_cursor_dev", allow_padding)) {return 1;}
        return 0;
    };
    if(!acquire_leaf_scratch(true)) {return 0;}
    if(g_topleaf_cap <= leaf_slots && g_topleaf_dev_cap <= leaf_slots) {return 1;}
    /* A padded pair can leave insufficient space even for an exact allocation
     * of the other pair. Drop the excess, then reacquire at exact size. */
    if(g_topleaf_cap > leaf_slots) {
        topo_free_topleaf_pair(g_topleaf_start, g_topleaf_count, g_topleaf_cap, false);
    }
    if(g_topleaf_dev_cap > leaf_slots) {
        topo_free_topleaf_pair(g_topleaf_count_dev, g_topleaf_cursor_dev, g_topleaf_dev_cap, true);
    }
    return acquire_leaf_scratch(false);
}

/* Morton order within each top-leaf range, one sort per range. */
static int g_topo_sort_fallback_ranges = 0;

static int topo_sort_ranges_one_by_one(int ntl, bool gpu_fallback = false)
{
    for(int t = 0; t < ntl; t++) {
        int start = g_topleaf_start[t];
        int count = g_topleaf_count[t];
        if(count > 1) {
            if(gpu_fallback) {++g_topo_sort_fallback_ranges;}
            int rc2 = gpu_morton_sort_indices(count, g_sorted_idx + start);
            if(rc2) {return rc2;}
        }
    }
    return 0;
}

/* On a GPU each per-range sort is a handful of launches and synchronizations, ~170 ranges per rank per build, so all
 * ranges are sorted in one pass there.  On host execution spaces there is nothing of that kind to save, and the ranges
 * keep being sorted one by one. */
constexpr bool topo_sort_ranges_in_one_pass = !std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value;

/* Key of the one-pass sort: the range, then the Morton key, then the position in the bucketed order. */
struct TopoRangeKey {
    Morton128 m;
    int range;
    int pos;
};
struct TopoRangeKeyLess {
    KOKKOS_INLINE_FUNCTION bool operator()(const TopoRangeKey &a, const TopoRangeKey &b) const {
        if(a.range != b.range) {return a.range < b.range;}
        if(a.m < b.m) {return true;}
        if(b.m < a.m) {return false;}
        return a.pos < b.pos;
    }
};
/* Device bytes per sorted element: the keys and values, and an equal allowance for the sort's own working space, which
 * Thrust / rocThrust allocate outside the Kokkos ledger.  All of it is taken for the one sort and given back after it. */
static constexpr size_t TOPO_RANGESORT_BYTES_PER_ELEMENT = 2 * (sizeof(TopoRangeKey) + sizeof(int));
/* Fraction of the device's free memory the one-pass sort may take; otherwise the ranges are sorted one by one. */
static constexpr double TOPO_RANGESORT_DEVICE_FREE_FRACTION = 0.8;

static int topo_rangesort_scratch_acquire(int total, TopoRangeKey **keys_out, int **vals_out, bool *temporary_out)
{
    const size_t key_bytes = (size_t) total * sizeof(TopoRangeKey);
    const size_t val_bytes = (size_t) total * sizeof(int);
    const size_t requested = key_bytes + val_bytes;
    if(g_topo_rangesort_keys && g_topo_rangesort_vals && g_topo_rangesort_retained_bytes >= requested) {
        *keys_out = (TopoRangeKey *) g_topo_rangesort_keys;
        *vals_out = (int *) g_topo_rangesort_vals;
        *temporary_out = false;
        return 0;
    }
    if(topo_retention_allows(requested, g_topo_rangesort_retained_bytes)) {
        TopoRangeKey *keys = (TopoRangeKey *) gizmo_gpu_alloc_device(key_bytes, "treescratch_build_rangesort_keys");
        int *vals = (int *) gizmo_gpu_alloc_device(val_bytes, "treescratch_build_rangesort_vals");
        if(keys && vals) {
            if(g_topo_rangesort_keys || g_topo_rangesort_vals) {
                Kokkos::fence("topo_rangesort_scratch_grow");
                topo_free_device_pair_unfenced(g_topo_rangesort_keys, g_topo_rangesort_vals);
            }
            g_topo_rangesort_keys = keys;
            g_topo_rangesort_vals = vals;
            g_topo_rangesort_retained_bytes = requested;
            *keys_out = keys;
            *vals_out = vals;
            *temporary_out = false;
            return 0;
        }
        topo_free_device_pair_unfenced(keys, vals);
    }
    TopoRangeKey *keys = (TopoRangeKey *) gizmo_gpu_alloc_device(key_bytes, "treescratch_build_rangesort_keys_tmp");
    int *vals = keys ? (int *) gizmo_gpu_alloc_device(val_bytes, "treescratch_build_rangesort_vals_tmp") : NULL;
    if(!keys || !vals) {
        topo_free_device_pair_unfenced(keys, vals);
        return 1;
    }
    *keys_out = keys;
    *vals_out = vals;
    *temporary_out = true;
    return 0;
}

static void topo_rangesort_scratch_release(TopoRangeKey *keys, int *vals, bool temporary)
{
    if(temporary) {topo_free_device_pair_with_fence(keys, vals, "topo_rangesort_scratch_release");}
}

/* All top-leaf ranges sorted at once.  The ranges are contiguous and in increasing leaf order, so sorting the whole
 * bucketed order by (range, key, position) leaves every particle in its own range, makes the Morton keys nondecreasing
 * within each range, and keeps particles with equal keys in the order this build's bucketing gave them -- the order a
 * stable per-range sort would keep, which can itself differ between runs, since the bucketing takes its slots with
 * atomics.
 * Returns 0 when sorted, 1 when the sort could not be had (no room, an allocation or the sort's working space refused)
 * before anything was written back, so the ranges can be sorted one by one instead, and 2 when the sort failed for any
 * other reason. */
static const std::string g_lbl_topo_dp_fence("topo_data_path_fence");
static const std::string g_lbl_topo_dp_recover("topo_data_path_recover");
static const std::string g_lbl_topo_rs_gather("topo_rangesort_gather");
static const std::string g_lbl_topo_rs_scatter("topo_rangesort_scatter");
static const std::string g_lbl_topo_keys_assign("topo_keys_and_assign");
static const std::string g_lbl_topo_retained_clamp("topo_retained_clamp");
static const std::string g_lbl_topo_zero_counts("topo_zero_counts");
static const std::string g_lbl_topo_count_buckets("topo_count_buckets");
static const std::string g_lbl_topo_publish_counts("topo_publish_counts");
static const std::string g_lbl_topo_scan("topo_scan");
static const std::string g_lbl_topo_scan_sentinel("topo_scan_sentinel");
static const std::string g_lbl_topo_scatter("topo_scatter");

static int topo_sort_ranges_one_pass(int ntl, int total)
{
    if(total <= 1 || ntl <= 0) {return 0;}
    const size_t scratch = (size_t)total * (TOPO_RANGESORT_BYTES_PER_ELEMENT / 2);
    /* Resident key/value buffers already reduce the free-byte count. Admission
     * must charge only the incremental sort workspace when they can be reused. */
    const bool retained = g_topo_rangesort_keys && g_topo_rangesort_vals && g_topo_rangesort_retained_bytes >= scratch;
    if(!gizmo_device_has_room(retained ? scratch : 2 * scratch, TOPO_RANGESORT_DEVICE_FREE_FRACTION)) {return 1;}
    TopoRangeKey *key_buf = NULL;
    int *val_buf = NULL;
    bool temporary_scratch = false;
    if(topo_rangesort_scratch_acquire(total, &key_buf, &val_buf, &temporary_scratch) != 0) {return 1;}
    using ExSpace  = Kokkos::DefaultExecutionSpace;
    using MemSpace = ExSpace::memory_space;
    using UM = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    ExSpace ex;
    Kokkos::View<TopoRangeKey*, MemSpace, UM> keys(key_buf, total);
    Kokkos::View<int*, MemSpace, UM> vals(val_buf, total);
    /* Every position holds one of this build's slots: the scatter above writes each position exactly once, with an
     * index below npart, and both the Morton keys and the leaf of each slot are held for npart slots. */
    const Morton128 *mk = gpu_morton_keys();
    const int *pt = g_particle_topleaf;
    int *sidx = g_sorted_idx;
    try {
        Kokkos::parallel_for(g_lbl_topo_rs_gather, Kokkos::RangePolicy<ExSpace>(ex, 0, total), KOKKOS_LAMBDA(int j) {
            const int idx = sidx[j];
            TopoRangeKey k;
            k.m = mk[idx];
            k.range = pt[idx];   /* the leaf the bucketing placed it under */
            k.pos = j;
            keys(j) = k;
            vals(j) = idx;
        });
    } catch(const std::exception &e) {
        printf("gpu_topology_build: topo_rangesort_gather failed: %s\n", e.what());
        topo_drain_or_abort(ex, g_lbl_topo_dp_recover, "topo_rangesort_gather");
        (void) gizmo_gpu_check_last_error("topo_rangesort_gather", total);
        topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
        return 2;
    } catch(...) {
        printf("gpu_topology_build: topo_rangesort_gather failed\n");
        topo_drain_or_abort(ex, g_lbl_topo_dp_recover, "topo_rangesort_gather");
        (void) gizmo_gpu_check_last_error("topo_rangesort_gather", total);
        topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
        return 2;
    }
    int rc = 0;
    try {
        Kokkos::Experimental::sort_by_key(ex, keys, vals, TopoRangeKeyLess{});
    } catch(const std::bad_alloc &e) {   /* an allocation refused in Thrust, rocThrust or Kokkos: g_sorted_idx is untouched */
        printf("gpu_topology_build: task %d had no room to sort %d particles in one pass (%s); sorting the top-leaf ranges one by one\n",
               ThisTask, total, e.what());
        fflush(stdout);
        rc = 1;
    } catch(const std::exception &e) {
        printf("gpu_topology_build: task %d failed to sort %d particles in one pass (%s)\n", ThisTask, total, e.what());
        fflush(stdout);
        rc = 2;
    } catch(...) {
        printf("gpu_topology_build: task %d failed to sort %d particles in one pass\n", ThisTask, total);
        fflush(stdout);
        rc = 2;
    }
    if(rc == 0) {
        try {
            Kokkos::parallel_for(g_lbl_topo_rs_scatter, Kokkos::RangePolicy<ExSpace>(ex, 0, total), KOKKOS_LAMBDA(int j) {
                sidx[j] = vals(j);
            });
            ex.fence(g_lbl_topo_dp_fence);
        } catch(const std::exception &e) {
            printf("gpu_topology_build: topo_rangesort_scatter failed: %s\n", e.what());
            topo_drain_or_abort(ex, g_lbl_topo_dp_recover, "topo_rangesort_scatter");
            (void) gizmo_gpu_check_last_error("topo_rangesort_scatter", total);
            topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
            return 2;
        } catch(...) {
            printf("gpu_topology_build: topo_rangesort_scatter failed\n");
            topo_drain_or_abort(ex, g_lbl_topo_dp_recover, "topo_rangesort_scatter");
            (void) gizmo_gpu_check_last_error("topo_rangesort_scatter", total);
            topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
            return 2;
        }
        if(gizmo_gpu_check_last_error("topo_rangesort_scatter", total) != 0) {rc = 2;}
        topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
    } else {
        topo_drain_or_abort(ex, g_lbl_topo_dp_recover, "topo_rangesort_sort");
        if(rc == 1) {gizmo_gpu_clear_oom_error();}
        if(gizmo_gpu_check_last_error("topo_rangesort_sort", total) != 0) {rc = 2;}
        topo_rangesort_scratch_release(key_buf, val_buf, temporary_scratch);
    }
    return rc;
}

}  /* anonymous namespace */

/* Device memory the one-pass top-leaf sort takes for a build over npart particles (both 0 where it is not used): the keys
 * and values it allocates, and the allowance it reserves for the sort's own working space, an estimate of memory the GPU
 * library allocates outside GIZMO's accounting. */
extern "C" void gpu_topology_build_optional_device_bytes(long long npart, long long *sort_buffers, long long *workspace_estimate)
{
    const long long buffers = topo_sort_ranges_in_one_pass ? npart * (long long) (TOPO_RANGESORT_BYTES_PER_ELEMENT / 2) : 0;
    *sort_buffers = buffers;
    *workspace_estimate = buffers;
}

extern "C" int gpu_topology_take_sort_fallback_ranges(void)
{
    const int count = g_topo_sort_fallback_ranges;
    g_topo_sort_fallback_ranges = 0;
    return count;
}

extern "C" int gpu_topology_build_data_path(int npart, const struct unbind_data *mp)
{
    /* A rank holding no particles runs this too, over zero particles: that leaves zero counts for the emit
     * instead of the previous build's. */
    struct topo_build_ctx ctx;
    int rc = topo_acquire_(npart, mp, "gpu_topology_build_data_path", &ctx, /*peano_already_acquired=*/1);
    if(rc) {return rc;}
    Morton128                 *keys  = ctx.keys;
    struct particle_data      *P_dev = ctx.P_dev;
    const struct topnode_data *tn    = ctx.tn;

    int  ntl  = NTopleaves;
    int *pt   = g_particle_topleaf;
    int *tcnt = g_topleaf_count;
    int *dcnt = g_topleaf_count_dev;
    int *tcur = g_topleaf_cursor_dev;
    int *tsta = g_topleaf_start;
    int *sidx = g_sorted_idx;

    /* Capture domain bounds for the encode kernel. */
    const double dc0 = DomainCorner[0];
    const double dc1 = DomainCorner[1];
    const double dc2 = DomainCorner[2];
    const double dlen = DomainLen;
    const int    bits = BITS_PER_DIMENSION;

    /* Kernel 1: per-particle Peano + Morton key compute, TopNodes walk to
     * topleaf id, write Morton key + topleaf id.  Geometry is read from the real
     * particle (slot->particle map for subset builds); keys[]/pt[] stay slot-indexed.
     * Skipped when the pre-build stage already computed these for the same particles:
     * it also applied the retained attachments, which cannot be recomputed here because
     * the standing tree they were recovered from no longer exists. */
    const int *stp = g_slot_map_active ? g_slot_to_particle : NULL;
    Kokkos::DefaultExecutionSpace dp_ex;
    if(!(mp == NULL && g_prepared_npart == npart)) {
        try {
            Kokkos::parallel_for(g_lbl_topo_keys_assign, Kokkos::RangePolicy<>(dp_ex, 0, npart), KOKKOS_LAMBDA(int i) {
                int real = stp ? stp[i] : i;
                Morton128 m;
                peanokey pkey = topo_key_of_position_(P_dev[real].Pos[0], P_dev[real].Pos[1], P_dev[real].Pos[2],
                                                      dc0, dc1, dc2, dlen, bits, &m);
                keys[i] = m;
                pt[i] = gpu_topleaf_for_key(tn, pkey);
            });
            dp_ex.fence(g_lbl_topo_dp_fence);
        } catch(const std::exception &e) {
            printf("gpu_topology_build: topo_keys_and_assign failed: %s\n", e.what());
            topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_keys_and_assign");
            (void) gizmo_gpu_check_last_error("topo_keys_and_assign", npart);
            return 2;
        } catch(...) {
            printf("gpu_topology_build: topo_keys_and_assign failed\n");
            topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_keys_and_assign");
            (void) gizmo_gpu_check_last_error("topo_keys_and_assign", npart);
            return 2;
        }
        if(gizmo_gpu_check_last_error("topo_keys_and_assign", npart) != 0) {return 2;}
    }

    /* Retained attachment: a particle kept under the topleaf it hung from in the standing tree takes
     * its key from the point where its true position is clamped into that leaf's cube.  The cube is
     * the nominal one here -- force_create_empty_nodes has just rebuilt the top tree and nothing has
     * grown it yet -- and clamping rather than regenerating keeps the whole Morton/BFS path untouched:
     * the particle sorts and descends exactly as one that really sat at that point would.  The true
     * position is what the moments and the node bounds use; only the key is taken from the clamped
     * point.  Idempotent, so a build that retries for a larger arena simply redoes it. */
    if(mp == NULL && g_prepared_npart == npart && g_retained_n > 0) {
        const int *dni = ctx.dni;
        const int *ret = g_retained_slots;
        const int  nret = g_retained_n;
        struct NODE *Nodes_uvm = Nodes;
        struct gpu_gravity_tree_soa_t *soa_clamp = gpu_gravity_tree_soa();
        const int use_soa_clamp = (soa_clamp && soa_clamp->center && soa_clamp->len
                                   && gpu_gravity_tree_capacity() >= MaxNodes) ? 1 : 0;
        const Vec3<MyFloat> *soa_c = use_soa_clamp ? soa_clamp->center : NULL;
        const MyFloat       *soa_l = use_soa_clamp ? soa_clamp->len    : NULL;
        /* How far inside the face the clamped point has to land.  A key keeps the top 42 bits of the
         * mantissa (domain_key_functions.h), so one cell of key space is DomainLen * 2^-42 of
         * position, and a point merely a rounding step below the upper face still encodes into the
         * NEXT cell -- i.e. into the neighbouring top-leaf.  Two cells of margin puts it clear of that
         * and of the rounding in forming the fraction, while being geometrically nothing: a top-leaf
         * is many orders of magnitude wider than a key cell. */
        const double clamp_backoff = 2.0 * dlen / 4398046511104.0;   /* 2^42 */
        /* Bounds for the leaf's node in THIS tree.  The attachment was checked against the standing
         * tree's DomainNodeIndex before the build; that array has since been refilled by
         * force_create_empty_nodes, and TreeNodeIndexBase and MaxNodes can both have moved with it,
         * so the earlier check says nothing about the index dereferenced here. */
        const int tbase = All.TreeNodeIndexBase, maxn = MaxNodes;
        /* [0] clamped outside their leaf, [1] leaf with no usable node here, [2]/[3] the first such
         * leaf and index, using persistent device counters (zero per-build shared alloc/free). */
        int *ctr_clamp = topo_counters_dev();
        if(!ctr_clamp) {printf("gpu_topology_build: retained clamp counter alloc failed\n"); return 1;}
        int *bad = ctr_clamp + TOPO_CTR_CLAMP_OUTSIDE;
        try {
            Kokkos::parallel_for("topo_retained_clamp_init", Kokkos::RangePolicy<>(dp_ex, 0, 1), KOKKOS_LAMBDA(int) {
                bad[0] = 0; bad[1] = 0; bad[2] = -1; bad[3] = -1;
            });
            Kokkos::parallel_for(g_lbl_topo_retained_clamp, Kokkos::RangePolicy<>(dp_ex, 0, nret), KOKKOS_LAMBDA(int j) {
            int i = ret[j];
            int leaf = pt[i];
            int nd = (leaf >= 0 && leaf < ntl) ? dni[leaf] : -1;
            if(nd < tbase || nd >= tbase + maxn) {
                if(Kokkos::atomic_fetch_add(&bad[1], 1) == 0) {bad[2] = leaf; bad[3] = nd;}
                return;
            }
            const Vec3<MyFloat> nctr = use_soa_clamp ? soa_c[nd - tbase] : Nodes_uvm[nd].center;
            const MyFloat       nlen = use_soa_clamp ? soa_l[nd - tbase] : Nodes_uvm[nd].len;
            Vec3<double> sep = {(double)P_dev[i].Pos[0] - (double)nctr[0],
                                (double)P_dev[i].Pos[1] - (double)nctr[1],
                                (double)P_dev[i].Pos[2] - (double)nctr[2]};
            nearest_xyz(sep, -1);
            double inner = 0.5 * (double)nlen - clamp_backoff;
            if(!(inner > 0.0)) {inner = 0.0;}   /* a leaf narrower than the margin: the centre is inside */
            /* Clamping each axis on its own sends every particle that lies outside ALL THREE faces
             * to the same interior corner (+-inner, +-inner, +-inner), so an arbitrary number of
             * them collapse onto one point and take an IDENTICAL key.  The range then looks
             * perfectly collocated to the builder when the particles are nowhere near each other:
             * the split finds one occupied child, the node cannot subdivide, and the chain descends
             * a level at a time burning a node per level until the softening floor hands it to the
             * randomized path.  Scaling the whole separation instead keeps the direction, so those
             * particles land on distinct points of the face and sort apart as they should.
             *
             * Two saturated axes collapse the same way whenever the third coordinate is shared --
             * the pair goes to (+-inner, +-inner) and only the unshared axis could have told them
             * apart.  So the projection runs whenever at least two axes saturate, over just those
             * axes: the saturated components are scaled by the largest of themselves, which lands
             * that one on the face and the rest inside, while every unsaturated component is left
             * exactly as it was.  With three saturated axes this is the same arithmetic as before.
             *
             * One saturated axis is NOT covered and cannot be by this means: with a single
             * component to scale, every particle on that side of the face still maps to +-inner,
             * and a population sharing the other two coordinates -- a line -- still collapses.
             * That case needs the other two coordinates to differ, which is what the common
             * crossing has. */
            const double ax = fabs(sep[0]), ay = fabs(sep[1]), az = fabs(sep[2]);
            const int sat0 = (ax > inner), sat1 = (ay > inner), sat2 = (az > inner);
            if(sat0 + sat1 + sat2 >= 2) {
                double mx = 0.0;
                if(sat0 && ax > mx) {mx = ax;}
                if(sat1 && ay > mx) {mx = ay;}
                if(sat2 && az > mx) {mx = az;}
                const double scale = (mx > 0.0) ? (inner / mx) : 0.0;
                if(sat0) {sep[0] *= scale;}
                if(sat1) {sep[1] *= scale;}
                if(sat2) {sep[2] *= scale;}
            } else {
                for(int d = 0; d < 3; d++) {
                    if(sep[d] >  inner) {sep[d] =  inner;}
                    if(sep[d] < -inner) {sep[d] = -inner;}
                }
            }
            Morton128 m;
            peanokey pkey = topo_key_of_position_((double)nctr[0] + sep[0],
                                                  (double)nctr[1] + sep[1],
                                                  (double)nctr[2] + sep[2],
                                                  dc0, dc1, dc2, dlen, bits, &m);
            keys[i] = m;
                if(gpu_topleaf_for_key(tn, pkey) != leaf) {Kokkos::atomic_fetch_add(&bad[0], 1);}
            });
        } catch(const std::exception &e) {
            printf("gpu_topology_build: topo_retained_clamp failed: %s\n", e.what());
            topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_retained_clamp");
            (void) gizmo_gpu_check_last_error("topo_retained_clamp", nret);
            return 2;
        } catch(...) {
            printf("gpu_topology_build: topo_retained_clamp failed\n");
            topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_retained_clamp");
            (void) gizmo_gpu_check_last_error("topo_retained_clamp", nret);
            return 2;
        }
        int clamp_h[4] = {0, 0, -1, -1};
        if(topo_counters_get(dp_ex, TOPO_CTR_CLAMP_OUTSIDE, clamp_h, 4, g_lbl_topo_dp_fence, &g_lbl_topo_dp_recover) != 0) {
            (void) gizmo_gpu_check_last_error("topo_retained_clamp", nret);
            return 2;
        }
        if(gizmo_gpu_check_last_error("topo_retained_clamp", nret) != 0) {return 2;}
        int nbad = clamp_h[0], nbadnode = clamp_h[1], badleaf = clamp_h[2], badnode = clamp_h[3];
        if(nbadnode) {
            printf("gpu_topology_build: task %d holds %d of %d retained particles whose top-leaf has no "
                   "node in the tree just built (first: leaf %d -> node %d, valid range [%d,%d)); the "
                   "attachment was checked against the standing tree, whose DomainNodeIndex this build "
                   "has already replaced.\n",
                   ThisTask, nbadnode, nret, badleaf, badnode, tbase, tbase + maxn);
            endrun(91570);
            return 1;
        }
        if(nbad) {
            printf("gpu_topology_build: task %d clamped %d of %d retained particles outside the top-leaf "
                   "they were clamped into; the key and the top-tree geometry disagree.\n",
                   ThisTask, nbad, nret);
            endrun(91563);
            return 1;
        }
    }

    /* Bucket counts, taken from the final topleaf assignment rather than fused into the
     * kernel above: a retained attachment changes which bucket a particle belongs to
     * after its key has been computed.  All six passes below run in-order on the default
     * execution space, so one fence after topo_scatter suffices before host reads tsta[ntl]. */
    if(ntl <= 0) {return 2;}
    int *bad = g_counters_dev + TOPO_CTR_BUCKET_BAD;
    try {
        Kokkos::parallel_for(g_lbl_topo_zero_counts, Kokkos::RangePolicy<>(dp_ex, 0, ntl), KOKKOS_LAMBDA(int t) {
            dcnt[t] = 0;
            tcur[t] = 0;
            if(t == 0) {*bad = 0;}
        });
        Kokkos::parallel_for(g_lbl_topo_count_buckets, Kokkos::RangePolicy<>(dp_ex, 0, npart), KOKKOS_LAMBDA(int i) {
            const int leaf = pt[i];
            if(leaf >= 0 && leaf < ntl) {Kokkos::atomic_fetch_add(&dcnt[leaf], 1);}
            else {Kokkos::atomic_exchange(bad, 1);}
        });
        /* The counts are read on the host (the range-by-range sort below) and by later device passes, so they are
         * published to the shared array with plain stores once accumulated. */
        Kokkos::parallel_for(g_lbl_topo_publish_counts, Kokkos::RangePolicy<>(dp_ex, 0, ntl), KOKKOS_LAMBDA(int t) {
            tcnt[t] = dcnt[t];
        });
        /* Kernel 2: exclusive prefix scan to compute topleaf_start[]. */
        Kokkos::parallel_scan(g_lbl_topo_scan, Kokkos::RangePolicy<>(dp_ex, 0, ntl),
            KOKKOS_LAMBDA(int t, int &acc, bool final_pass) {
                int c = tcnt[t];
                if(final_pass) {tsta[t] = acc;}
                acc += c;
            });
        /* Sentinel: tsta[NTopleaves] = total particle count (O(1) from last exclusive-scan element). */
        Kokkos::parallel_for(g_lbl_topo_scan_sentinel, Kokkos::RangePolicy<>(dp_ex, 0, 1), KOKKOS_LAMBDA(int /*unused*/) {
            tsta[ntl] = (ntl > 0) ? (tsta[ntl - 1] + tcnt[ntl - 1]) : 0;
        });
        /* Kernel 3: scatter -- each particle takes its slot in its topleaf's
         * range via atomic_fetch_add into tcur[]. */
        Kokkos::parallel_for(g_lbl_topo_scatter, Kokkos::RangePolicy<>(dp_ex, 0, npart), KOKKOS_LAMBDA(int i) {
            const int leaf = pt[i];
            if(leaf < 0 || leaf >= ntl) {return;}
            int slot = Kokkos::atomic_fetch_add(&tcur[leaf], 1);
            sidx[tsta[leaf] + slot] = i;
        });
        int invalid = 0;
        if(topo_counters_get(dp_ex, TOPO_CTR_BUCKET_BAD, &invalid, 1, g_lbl_topo_dp_fence) != 0) {return 2;}
        if(invalid) {
            printf("gpu_topology_build: rank %d found a particle assigned outside %d top leaves\n", ThisTask, ntl);
            return 2;
        }
    } catch(const std::exception &e) {
        printf("gpu_topology_build: topo_scatter pipeline failed: %s\n", e.what());
        topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_scatter");
        (void) gizmo_gpu_check_last_error("topo_scatter", npart);
        return 2;
    } catch(...) {
        printf("gpu_topology_build: topo_scatter pipeline failed\n");
        topo_drain_or_abort(dp_ex, g_lbl_topo_dp_recover, "topo_scatter");
        (void) gizmo_gpu_check_last_error("topo_scatter", npart);
        return 2;
    }
    if(gizmo_gpu_check_last_error("topo_scatter", npart) != 0) {return 2;}

    /* Kernel 4: Morton order within each top-leaf range -- in one pass on a GPU, else (or when the one pass
     * cannot be set up) one sort per range. */
    int sort_rc = 0;
    if(topo_sort_ranges_in_one_pass) {
        const int one_pass = topo_sort_ranges_one_pass(ntl, tsta[ntl]);
        sort_rc = (one_pass != 1) ? one_pass : topo_sort_ranges_one_by_one(ntl, true);
    } else {
        sort_rc = topo_sort_ranges_one_by_one(ntl);
    }
    if(sort_rc == 0) {
        g_topleaf_data_full_npart = (mp == NULL) ? npart : -1;
    } else {
        g_topleaf_data_full_npart = -1;
    }
    return sort_rc;
}

/* Pre-build stage, run while the standing tree is still intact.  For every particle it computes the
 * key and the topleaf its CURRENT position falls in; for those whose topleaf belongs to another rank
 * it recovers the topleaf they hung from in the standing tree and records them, so the rest of the
 * build keeps them local.
 *
 * topology_valid says whether the standing tree's Father[] links still describe these particles.  When
 * it is false the links are not consulted at all and the caller is told how many crossers there are, so
 * it can restore geometric ownership before building.
 *
 * The recovery needs no chain walk and no reverse map: node centres are fixed by the octree
 * subdivision and never move (only node lengths grow), so the node a particle hung under lies inside
 * its top leaf, and that leaf is simply the one the node's own centre keys into.
 *
 * Leaves the keys and leaves prepared for the following gpu_topology_build_data_path().  Returns 0 on
 * success; *n_crossed_out and *n_unrecovered_out are this rank's counts. */
extern "C" int gpu_topology_prepare_retained_attachment(int npart, int topology_valid,
                                                        long *n_crossed_out, long *n_unrecovered_out,
                                                        long *n_outside_extent_out)
{
    if(n_crossed_out)     {*n_crossed_out = 0;}
    if(n_unrecovered_out) {*n_unrecovered_out = 0;}
    if(n_outside_extent_out) {*n_outside_extent_out = 0;}
    g_prepared_npart = -1;
    g_retained_n     = 0;
    if(npart <= 0) {return 0;}

    struct topo_build_ctx ctx;
    int rc = topo_acquire_(npart, NULL, "gpu_topology_prepare_retained_attachment", &ctx, /*peano_already_acquired=*/0);
    if(rc) {return rc;}

    const int *dtask = gpu_peano_walk_domain_task();
    if(!dtask) {printf("gpu_topology_build: DomainTask mirror null\n"); return 1;}

    Morton128                 *keys  = ctx.keys;
    struct particle_data      *P_dev = ctx.P_dev;
    const struct topnode_data *tn    = ctx.tn;
    int *pt    = g_particle_topleaf;
    const int *dni = ctx.dni;
    int *stage = g_sorted_idx;   /* free until the bucket scatter runs, and large enough by construction */

    const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2];
    const double dlen = DomainLen;
    const int    bits = BITS_PER_DIMENSION;
    const int    ntl  = NTopleaves;
    const int    me   = ThisTask;
    const int    tbase = All.TreeNodeIndexBase, maxn = MaxNodes;
    const int    use_standing_tree = (topology_valid && Father && Nodes_base) ? 1 : 0;
    struct NODE *Nodes_uvm = Nodes;
    struct gpu_gravity_tree_soa_t *soa_prep = gpu_gravity_tree_soa();
    const int use_soa_prep = (soa_prep && soa_prep->center && gpu_gravity_tree_valid()
                              && gpu_gravity_tree_capacity() >= maxn) ? 1 : 0;
    const Vec3<MyFloat> *soa_prep_c = use_soa_prep ? soa_prep->center : NULL;
    const int   *father    = Father;

    using ExSpace = Kokkos::DefaultExecutionSpace;
    ExSpace ex;
    std::string prep_fence_label;
    try { prep_fence_label = "topo_keys_and_assign"; }
    catch(...) { printf("gpu_topology_build: fence label alloc failed\n"); return 1; }
    int *ctr = g_counters_dev + TOPO_CTR_PREP_CROSSED;   /* device memory: see g_counters_dev */
    if(topo_counters_zero(ex, TOPO_CTR_PREP_CROSSED, 3) != 0) {
        topo_drain_or_abort(ex, prep_fence_label, "topo_keys_and_assign_zero");
        (void) gizmo_gpu_check_last_error("topo_keys_and_assign_zero", 3);
        return 1;
    }

    int prep_launch_ok = 1;
    try {
    Kokkos::parallel_for("topo_keys_and_assign", Kokkos::RangePolicy<ExSpace>(ex, 0, npart), KOKKOS_LAMBDA(int i) {
        /* Tested before the key is formed: outside the extent the key would name another cell. */
        if(position_outside_domain_extent(P_dev[i].Pos[0], P_dev[i].Pos[1], P_dev[i].Pos[2], dc0, dc1, dc2, dlen))
            {Kokkos::atomic_fetch_add(&ctr[2], 1); return;}
        Morton128 m;
        peanokey pkey = topo_key_of_position_(P_dev[i].Pos[0], P_dev[i].Pos[1], P_dev[i].Pos[2],
                                              dc0, dc1, dc2, dlen, bits, &m);
        keys[i] = m;
        int leaf = gpu_topleaf_for_key(tn, pkey);
        pt[i] = leaf;
        if(leaf < 0 || leaf >= ntl || dtask[leaf] == me) {return;}   /* the fast path: this rank owns it */
        stage[Kokkos::atomic_fetch_add(&ctr[0], 1)] = i;
        if(!use_standing_tree) {return;}
        int f = father[i];
        if(f < tbase || f >= tbase + maxn) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        Morton128 mf;
        const Vec3<MyFloat> fctr = use_soa_prep ? soa_prep_c[f - tbase] : Nodes_uvm[f].center;
        peanokey fkey = topo_key_of_position_((double)fctr[0],
                                              (double)fctr[1],
                                              (double)fctr[2],
                                              dc0, dc1, dc2, dlen, bits, &mf);
        int retained = gpu_topleaf_for_key(tn, fkey);
        if(retained < 0 || retained >= ntl || dtask[retained] != me) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        /* The leaf has to have a node in this tree before anything is attached to it: the clamp that
         * follows, and the growth pass after the build, both index Nodes[] with exactly this value.
         * An attachment naming a leaf whose node lies outside the tree is not usable, so it is
         * reported with the others that cannot be recovered rather than retained. */
        const int retained_node = dni[retained];
        if(retained_node < tbase || retained_node >= tbase + maxn) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        pt[i] = retained;
    });
    } catch(const std::exception &e) {
        printf("gpu_topology_build: topo_keys_and_assign launch failed: %s\n", e.what());
        prep_launch_ok = 0;
    } catch(...) {
        printf("gpu_topology_build: topo_keys_and_assign launch failed (unknown exception)\n");
        prep_launch_ok = 0;
    }
    if(!prep_launch_ok) {
        topo_drain_or_abort(ex, prep_fence_label, "topo_keys_and_assign");
        (void) gizmo_gpu_check_last_error("topo_keys_and_assign", npart);
        return 1;
    }
    int prep[3];
    if(topo_counters_get(ex, TOPO_CTR_PREP_CROSSED, prep, 3, prep_fence_label) != 0) {
        (void) gizmo_gpu_check_last_error("topo_keys_and_assign", npart);
        return 1;
    }
    if(gizmo_gpu_check_last_error("topo_keys_and_assign", npart) != 0) {return 1;}
    int n_crossed = prep[0], n_unrecovered = prep[1], n_outside_extent = prep[2];
    if(n_crossed_out)     {*n_crossed_out = (long) n_crossed;}
    if(n_unrecovered_out) {*n_unrecovered_out = (long) n_unrecovered;}
    if(n_outside_extent_out) {*n_outside_extent_out = (long) n_outside_extent;}

    if(n_crossed > 0 && use_standing_tree && n_unrecovered == 0) {
        if(g_retained_cap < n_crossed) {
            g_retained_slots = grow_int_buffer(g_retained_slots, g_retained_cap, n_crossed, "treescratch_build_retained_slots");
            if(!g_retained_slots) {g_retained_cap = 0; return 1;}
            g_retained_cap = n_crossed;
        }
        memcpy(g_retained_slots, stage, (size_t) n_crossed * sizeof(int));
        g_retained_n = n_crossed;
    }
    g_prepared_npart = npart;
    return 0;
}

extern "C" int gpu_topology_check_retained_attachment(int npart, int topology_valid,
                                                      long *n_crossed_out, long *n_unrecovered_out,
                                                      long *n_outside_extent_out)
{
    if(n_crossed_out)     {*n_crossed_out = 0;}
    if(n_unrecovered_out) {*n_unrecovered_out = 0;}
    if(n_outside_extent_out) {*n_outside_extent_out = 0;}
    if(npart <= 0) {return 0;}

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(...) {
        Kokkos::DefaultExecutionSpace ex;
        topo_drain_or_abort(ex, g_topo_counters_recover_lbl, "topo_check_retained_all_sync");
        return 2;
    }
    if(gpu_peano_walk_acquire() != 0) {return 1;}
    const struct topnode_data *tn    = gpu_peano_walk_topnodes();
    const int                 *dtask = gpu_peano_walk_domain_task();
    const int                 *dni   = gpu_peano_walk_domain_node_index();
    if(!tn || !dtask || !dni) {return 1;}

    gpu_particles_arena_set_site("gpu_topology_check_retained_attachment");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    if(!P_dev) {return 1;}
    if(!topo_counters_dev()) {return 1;}

    const double dc0 = DomainCorner[0], dc1 = DomainCorner[1], dc2 = DomainCorner[2];
    const double dlen = DomainLen;
    const int    bits = BITS_PER_DIMENSION;
    const int    ntl  = NTopleaves;
    const int    me   = ThisTask;
    const int    tbase = All.TreeNodeIndexBase, maxn = MaxNodes;
    const int    use_standing_tree = (topology_valid && Father && Nodes_base) ? 1 : 0;
    struct NODE *Nodes_uvm = Nodes;
    struct gpu_gravity_tree_soa_t *soa_prep = gpu_gravity_tree_soa();
    const int use_soa_prep = (soa_prep && soa_prep->center && gpu_gravity_tree_valid()
                              && gpu_gravity_tree_capacity() >= maxn) ? 1 : 0;
    const Vec3<MyFloat> *soa_prep_c = use_soa_prep ? soa_prep->center : NULL;
    const int   *father = Father;

    using ExSpace = Kokkos::DefaultExecutionSpace;
    ExSpace ex;
    std::string check_lbl;
    try { check_lbl = "topo_check_retained"; } catch(...) { return 1; }
    int *ctr = g_counters_dev + TOPO_CTR_PREP_CROSSED;
    if(topo_counters_zero(ex, TOPO_CTR_PREP_CROSSED, 3) != 0) {
        topo_drain_or_abort(ex, check_lbl, "topo_check_retained_zero");
        (void) gizmo_gpu_check_last_error("topo_check_retained_zero", 3);
        return 1;
    }

    int launch_ok = 1;
    try {
    Kokkos::parallel_for("topo_check_retained", Kokkos::RangePolicy<ExSpace>(ex, 0, npart), KOKKOS_LAMBDA(int i) {
        if(position_outside_domain_extent(P_dev[i].Pos[0], P_dev[i].Pos[1], P_dev[i].Pos[2], dc0, dc1, dc2, dlen))
            {Kokkos::atomic_fetch_add(&ctr[2], 1); return;}
        Morton128 m;
        peanokey pkey = topo_key_of_position_(P_dev[i].Pos[0], P_dev[i].Pos[1], P_dev[i].Pos[2],
                                              dc0, dc1, dc2, dlen, bits, &m);
        int leaf = gpu_topleaf_for_key(tn, pkey);
        if(leaf < 0 || leaf >= ntl || dtask[leaf] == me) {return;}
        Kokkos::atomic_fetch_add(&ctr[0], 1);
        if(!use_standing_tree) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        int f = father[i];
        if(f < tbase || f >= tbase + maxn) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        Morton128 mf;
        const Vec3<MyFloat> fctr = use_soa_prep ? soa_prep_c[f - tbase] : Nodes_uvm[f].center;
        peanokey fkey = topo_key_of_position_((double)fctr[0], (double)fctr[1], (double)fctr[2],
                                              dc0, dc1, dc2, dlen, bits, &mf);
        int retained = gpu_topleaf_for_key(tn, fkey);
        if(retained < 0 || retained >= ntl || dtask[retained] != me) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
        const int retained_node = dni[retained];
        if(retained_node < tbase || retained_node >= tbase + maxn) {Kokkos::atomic_fetch_add(&ctr[1], 1); return;}
    });
    } catch(...) { launch_ok = 0; }
    if(!launch_ok) {
        topo_drain_or_abort(ex, check_lbl, "topo_check_retained");
        (void) gizmo_gpu_check_last_error("topo_check_retained", npart);
        return 1;
    }
    int prep[3];
    if(topo_counters_get(ex, TOPO_CTR_PREP_CROSSED, prep, 3, check_lbl) != 0) {
        (void) gizmo_gpu_check_last_error("topo_check_retained", npart);
        return 1;
    }
    if(gizmo_gpu_check_last_error("topo_check_retained", npart) != 0) {return 1;}
    if(n_crossed_out)     {*n_crossed_out = (long) prep[0];}
    if(n_unrecovered_out) {*n_unrecovered_out = (long) prep[1];}
    if(n_outside_extent_out) {*n_outside_extent_out = (long) prep[2];}
    return 0;
}

/* Drop a prepared plan.  Called for any build the pre-build stage does not cover, so a later build
 * cannot consume keys and attachments computed for a different particle set. */
extern "C" void gpu_topology_forget_prepared(void)
{
    g_prepared_npart = -1;
    g_retained_n     = 0;
}

/* Grow the nodes holding a retained particle so their cubes cover where it actually is.  A retained
 * particle sits outside the nominal cube of the leaf it was kept in, and a node whose stated length
 * does not bound its contents can be accepted by an opening test that should have opened it.  This is
 * the same tolerance the tree already carries between rebuilds, where force_drift_node grows len by
 * the distance the node's contents can have moved.
 *
 * Runs after gpu_topology_finalize_father, which is what establishes the particle Father[] links, and
 * before the moments and the pseudo-particle exchange, which is what carries the grown top-leaf length
 * to the other ranks.  Walks the node's own SoA father links, because the AoS union still holds the
 * build-time suns layout at this point. */
static const std::string g_lbl_topo_retained_grow("topo_retained_grow");
static const std::string g_lbl_topo_retained_grow_recover("topo_retained_grow_recover");

/* Device-resident snapshot of nominal build-time soa->len[0..Numnodestree) for
 * in-place tree refit. Invalidated on tree free/release, particle rearrange, or layout change. */
static MyFloat *g_nominal_len_dev = NULL;
static int      g_nominal_len_cap = 0;
static int      g_nominal_len_n   = 0;
static int      g_nominal_len_npart = -1;
static long     g_nominal_len_gen = -1;
static uint64_t g_nominal_len_layout_gen = 0;
static bool     g_particle_topleaf_stale_from_rearrange = false;

extern "C" void gpu_topology_forget_nominal_lens(void)
{
    g_nominal_len_n          = 0;
    g_nominal_len_npart      = -1;
    g_nominal_len_gen        = -1;
    g_nominal_len_layout_gen = 0;
}

extern "C" int gpu_topology_has_nominal_lens(int npart, int numnodes, long gen)
{
    return (g_nominal_len_dev && g_nominal_len_n == numnodes && numnodes > 0
            && g_nominal_len_npart == npart && g_nominal_len_gen == gen
            && g_nominal_len_layout_gen == particle_arena::layout_stamp().generation) ? 1 : 0;
}

extern "C" int gpu_topology_note_nominal_len_rearrange(int new_npart, long expected_gen)
{
    if(!g_nominal_len_dev || g_nominal_len_n <= 0 || g_nominal_len_gen != expected_gen || new_npart < 0) {
        return 0;
    }
    g_nominal_len_npart      = new_npart;
    g_nominal_len_layout_gen = particle_arena::layout_stamp().generation;
    g_particle_topleaf_stale_from_rearrange = true;
    return 1;
}

extern "C" int gpu_topology_retag_nominal_len_generation(long expected_gen, long new_gen)
{
    if(!g_nominal_len_dev || g_nominal_len_n <= 0 || g_nominal_len_gen != expected_gen) {
        return 0;
    }
    g_nominal_len_gen = new_gen;
    return 1;
}

extern "C" int gpu_topology_refresh_particle_topleaf_from_tree(int npart)
{
    if(npart < 0) {return 1;}
    if(!g_particle_topleaf_stale_from_rearrange
       && gpu_topology_build_particle_topleaf_full_npart() == npart && !g_slot_map_active) {
        return 0;
    }
    if(gizmo_gpu_default_space_is_host()) {return 1;}
    const int ntl = NTopleaves;
    if(ntl <= 0 || !g_topleaf_start || !g_topleaf_count || !g_topleaf_count_dev || !g_topleaf_cursor_dev
       || g_topleaf_cap < ntl + 1 || g_topleaf_dev_cap < ntl + 1) {return 1;}
    if(npart == 0) {
        Kokkos::DefaultExecutionSpace ex0;
        int *tcnt = g_topleaf_count;
        int *tsta = g_topleaf_start;
        try {
            Kokkos::parallel_for("topo_refresh_zero_empty", Kokkos::RangePolicy<>(ex0, 0, ntl + 1),
                KOKKOS_LAMBDA(int t) {
                    tsta[t] = 0;
                    if(t < ntl) {tcnt[t] = 0;}
                });
            ex0.fence("topo_refresh_zero_empty");
        } catch(...) {return 1;}
        g_topleaf_data_full_npart = 0;
        g_slot_map_active = 0;
        g_particle_topleaf_stale_from_rearrange = false;
        return 0;
    }
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->father || !Father || Numnodestree <= 0
       || !gpu_gravity_tree_valid() || gpu_gravity_tree_capacity() < Numnodestree) {return 1;}
    if(gpu_peano_walk_acquire() != 0) {return 1;}
    const int *dni = gpu_peano_walk_domain_node_index();
    if(!dni) {return 1;}

    const int npart_cap_needed = (npart > 1) ? npart : 1;
    if(g_npart_cap < npart_cap_needed) {
        g_sorted_idx       = grow_int_buffer(g_sorted_idx,       g_npart_cap, npart_cap_needed, "treescratch_build_sorted_idx");
        g_particle_topleaf = grow_int_buffer(g_particle_topleaf, g_npart_cap, npart_cap_needed, "treescratch_build_particle_topleaf");
        if(!g_sorted_idx || !g_particle_topleaf) {g_npart_cap = 0; return 1;}
        g_npart_cap = npart_cap_needed;
    }

    const int numnodes = Numnodestree;
    const int tbase = All.TreeNodeIndexBase;
    const int *father = Father;
    const int *soa_father = soa->father;
    int *pt   = g_particle_topleaf;
    int *sidx = g_sorted_idx;
    int *tcnt = g_topleaf_count;
    int *tsta = g_topleaf_start;
    int *dcnt = g_topleaf_count_dev;
    int *dcur = g_topleaf_cursor_dev;

    Kokkos::DefaultExecutionSpace ex;
    try {
        Kokkos::View<int *, Kokkos::DefaultExecutionSpace::memory_space> d_node_to_tl(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "topo_refresh_node_to_tl"), (size_t)numnodes);
        int *node_to_tl = d_node_to_tl.data();
        Kokkos::parallel_for("topo_refresh_ntl_init", Kokkos::RangePolicy<>(ex, 0, numnodes),
            KOKKOS_LAMBDA(int k) { node_to_tl[k] = -1; });
        Kokkos::parallel_for("topo_refresh_ntl_scatter", Kokkos::RangePolicy<>(ex, 0, ntl),
            KOKKOS_LAMBDA(int t) {
                dcnt[t] = 0;
                const int k = dni[t] - tbase;
                if(k >= 0 && k < numnodes) {node_to_tl[k] = t;}
            });
        int missing = 0;
        Kokkos::parallel_reduce("topo_refresh_part_topleaf", Kokkos::RangePolicy<>(ex, 0, npart),
            KOKKOS_LAMBDA(int i, int &miss) {
                int no = father[i];
                int tl = -1;
                for(int guard = 0; guard < GIZMO_GPU_MORTON_MAX_DEPTH + 16; ++guard) {
                    if(no < tbase || no >= tbase + numnodes) {break;}
                    const int k = no - tbase;
                    const int cand = node_to_tl[k];
                    if(cand >= 0) {tl = cand; break;}
                    no = soa_father[k];
                }
                pt[i] = tl;
                if(tl >= 0) {Kokkos::atomic_inc(&dcnt[tl]);}
                else {miss = 1;}
            }, Kokkos::Max<int>(missing));
        if(missing > 0) {
            ex.fence("topo_refresh_part_topleaf_miss");
            return 1;
        }
        /* Rebuild g_topleaf_count, g_topleaf_start, and g_sorted_idx on GPU (<0.4 ms) so
         * force_tree_published_gpu_view() / source_reach_map stay 100% GPU-resident after refit. */
        Kokkos::parallel_scan("topo_refresh_tl_scan", Kokkos::RangePolicy<>(ex, 0, ntl),
            KOKKOS_LAMBDA(int t, int &sum, bool final) {
                const int c = dcnt[t];
                if(final) {
                    tcnt[t] = c;
                    tsta[t] = sum;
                    dcur[t] = sum;
                    if(t == ntl - 1) {tsta[ntl] = sum + c;}
                }
                sum += c;
            });
        Kokkos::parallel_for("topo_refresh_tl_scatter", Kokkos::RangePolicy<>(ex, 0, npart),
            KOKKOS_LAMBDA(int i) {
                const int tl = pt[i];
                const int pos = Kokkos::atomic_fetch_add(&dcur[tl], 1);
                sidx[pos] = i;
            });
        ex.fence("topo_refresh_part_topleaf");
        if(gizmo_gpu_check_last_error("topo_refresh_part_topleaf", npart) != 0) {return 1;}
        g_topleaf_data_full_npart = npart;
        g_slot_map_active = 0;
        g_particle_topleaf_stale_from_rearrange = false;
        return 0;
    } catch(...) {
        topo_drain_or_abort(ex, g_lbl_topo_retained_grow_recover, "topo_refresh_part_topleaf");
        (void) gizmo_gpu_check_last_error("topo_refresh_part_topleaf", npart);
        return 1;
    }
}

extern "C" int gpu_topology_snapshot_nominal_lens(int npart, int numnodes, long gen)
{
    gpu_topology_forget_nominal_lens();
    g_particle_topleaf_stale_from_rearrange = false;
    if(npart < 0 || numnodes <= 0 || gizmo_gpu_default_space_is_host()) {return 0;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !gpu_gravity_tree_valid() || gpu_gravity_tree_capacity() < numnodes) {return 0;}
    const size_t bytes = (size_t) numnodes * sizeof(MyFloat);
    if(g_nominal_len_cap < numnodes) {
        if(!gizmo_device_has_room(bytes + (64ULL << 20), 0.1)) {return 0;}
        if(g_nominal_len_dev) {
            Kokkos::fence("topo_nominal_len_grow");
            gizmo_gpu_free_device_unfenced(g_nominal_len_dev);
            g_nominal_len_dev = NULL;
            g_nominal_len_cap = 0;
        }
        g_nominal_len_dev = (MyFloat *) gizmo_gpu_alloc_device(bytes, "treescratch_nominal_len");
        if(!g_nominal_len_dev) {return 0;}
        g_nominal_len_cap = numnodes;
    }
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::deep_copy(ex,
            Kokkos::View<MyFloat *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_nominal_len_dev, numnodes),
            Kokkos::View<const MyFloat *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(soa->len, numnodes));
        ex.fence("topo_nominal_len_snapshot");
        if(gizmo_gpu_check_last_error("topo_nominal_len_snapshot", numnodes) != 0) {return 0;}
        g_nominal_len_n          = numnodes;
        g_nominal_len_npart      = npart;
        g_nominal_len_gen        = gen;
        g_nominal_len_layout_gen = particle_arena::layout_stamp().generation;
        return 1;
    } catch(...) {
        return 0;
    }
}

struct TopoRefitBloatStats {
    double sum_ratio;
    double top_max_ratio;
    double max_ratio;
    long long count_gt2;
};

struct TopoRefitBloatReducer {
    using reducer = TopoRefitBloatReducer;
    using value_type = TopoRefitBloatStats;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    value_type *val_;
    explicit TopoRefitBloatReducer(value_type &v) : val_(&v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {
        dst.sum_ratio += src.sum_ratio;
        if(src.top_max_ratio > dst.top_max_ratio) {dst.top_max_ratio = src.top_max_ratio;}
        if(src.max_ratio > dst.max_ratio) {dst.max_ratio = src.max_ratio;}
        dst.count_gt2 += src.count_gt2;
    }
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {
        v.sum_ratio = 0.0;
        v.top_max_ratio = 1.0;
        v.max_ratio = 1.0;
        v.count_gt2 = 0;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return *val_;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(val_);}
};

extern "C" int gpu_topology_refit_node_lens(int npart, int numnodes, long expected_gen,
                                            double *mean_bloat_out, double *frac_gt2_out,
                                            double *top_max_bloat_out, double *max_bloat_out)
{
    if(mean_bloat_out)    {*mean_bloat_out = 999.0;}
    if(frac_gt2_out)      {*frac_gt2_out = 1.0;}
    if(top_max_bloat_out) {*top_max_bloat_out = 999.0;}
    if(max_bloat_out)     {*max_bloat_out = 999.0;}
    if(!gpu_topology_has_nominal_lens(npart, numnodes, expected_gen) || npart < 0) {return 1;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->father || !Father
       || !gpu_gravity_tree_valid() || gpu_gravity_tree_capacity() < numnodes) {return 1;}

    gpu_particles_arena_set_site("gpu_topology_refit_node_lens");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    if(npart > 0 && !P_dev) {return 1;}

    const int tbase = All.TreeNodeIndexBase;
    const int ntop  = NTopnodes;
    const int *father = Father;
    const Vec3<MyFloat> *soa_center = soa->center;
    MyFloat *soa_len = soa->len;
    const int *soa_father = soa->father;
    const MyFloat *nom_len = g_nominal_len_dev;

    Kokkos::DefaultExecutionSpace ex;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::deep_copy(ex,
            Kokkos::View<MyFloat *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(soa_len, numnodes),
            Kokkos::View<const MyFloat *, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(nom_len, numnodes));
        int depth_overflow = 0;
        if(npart > 0) {
            Kokkos::parallel_reduce("topo_refit_node_lens", Kokkos::RangePolicy<>(ex, 0, npart),
                KOKKOS_LAMBDA(int i, int &ovf) {
                int no = father[i];
                for(int guard = 0; guard < GIZMO_GPU_MORTON_MAX_DEPTH + 16; guard++) {
                    if(no < tbase || no >= tbase + numnodes) {break;}
                    const int k = no - tbase;
                    Vec3<double> sep = {(double)P_dev[i].Pos[0] - (double)soa_center[k][0],
                                        (double)P_dev[i].Pos[1] - (double)soa_center[k][1],
                                        (double)P_dev[i].Pos[2] - (double)soa_center[k][2]};
                    nearest_xyz(sep, -1);
                    double reach = fabs(sep[0]);
                    if(fabs(sep[1]) > reach) {reach = fabs(sep[1]);}
                    if(fabs(sep[2]) > reach) {reach = fabs(sep[2]);}
                    const MyFloat need = (MyFloat)(2.0 * reach);
                    if(need > nom_len[k]) {Kokkos::atomic_max(&soa_len[k], need);}
                    no = soa_father[k];
                }
                const int overflow = (no >= tbase && no < tbase + numnodes) ? 1 : 0;
                if(overflow > ovf) {ovf = overflow;}
            }, Kokkos::Max<int>(depth_overflow));
        }
        TopoRefitBloatStats stats = {0.0, 1.0, 1.0, 0};
        if(depth_overflow <= 0) {
            Kokkos::parallel_reduce("topo_refit_bloat_stats", Kokkos::RangePolicy<>(ex, 0, numnodes),
                KOKKOS_LAMBDA(int k, TopoRefitBloatStats &st) {
                    const double nl = (double) nom_len[k];
                    const double cl = (double) soa_len[k];
                    const double r = (nl > 0.0) ? (cl / nl) : 1.0;
                    st.sum_ratio += r;
                    if(r > st.max_ratio) {st.max_ratio = r;}
                    if(k < ntop && r > st.top_max_ratio) {st.top_max_ratio = r;}
                    if(r > 2.0) {st.count_gt2 += 1;}
                }, TopoRefitBloatReducer(stats));
        }
        ex.fence("topo_refit_node_lens");
        if(depth_overflow > 0 || gizmo_gpu_check_last_error("topo_refit_node_lens", npart) != 0) {return 1;}
        const double mean_b = (numnodes > 0) ? (stats.sum_ratio / (double) numnodes) : 1.0;
        const double frac_2 = (numnodes > 0) ? ((double) stats.count_gt2 / (double) numnodes) : 0.0;
        if(mean_bloat_out)    {*mean_bloat_out = mean_b;}
        if(frac_gt2_out)      {*frac_gt2_out = frac_2;}
        if(top_max_bloat_out) {*top_max_bloat_out = stats.top_max_ratio;}
        if(max_bloat_out)     {*max_bloat_out = stats.max_ratio;}
        return 0;
    } catch(...) {
        topo_drain_or_abort(ex, g_lbl_topo_retained_grow_recover, "topo_refit_node_lens");
        (void) gizmo_gpu_check_last_error("topo_refit_node_lens", npart);
        return 1;
    }
}

extern "C" int gpu_topology_grow_retained_paths(void)
{
    if(g_retained_n <= 0) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->father) {printf("gpu_topology_grow_retained_paths: SoA not ready\n"); return 1;}
    const int *dni = gpu_peano_walk_domain_node_index();
    if(!dni) {printf("gpu_topology_grow_retained_paths: peano-walk mirror null\n"); return 1;}

    gpu_particles_arena_set_site("gpu_topology_grow_retained_paths");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    if(!P_dev) {printf("gpu_topology_grow_retained_paths: P_dev null\n"); return 1;}

    const int *ret = g_retained_slots;
    const int  nret = g_retained_n;
    const int  tbase = All.TreeNodeIndexBase, maxn = MaxNodes;
    const int  ntl = NTopleaves;
    struct NODE *Nodes_uvm  = Nodes;
    const bool   write_aos_len = !gpu_gravity_tree_aos_canonical_retired() && !gpu_tree_uses_staged_aos_writeback();
    const int   *father     = Father;
    int         *pt         = g_particle_topleaf;
    const Vec3<MyFloat> *soa_center = soa->center;
    MyFloat     *soa_len    = soa->len;
    const int   *soa_father = soa->father;

    int *ctr_dev = topo_counters_dev();
    if(!ctr_dev) {printf("gpu_topology_grow_retained_paths: counter alloc failed\n"); return 1;}
    Kokkos::DefaultExecutionSpace ex;
    if(topo_counters_zero(ex, TOPO_CTR_UNREACHED, 1) != 0) {
        printf("gpu_topology_grow_retained_paths: counter zero failed\n");
        return 1;
    }

    int launch_ok = 1;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_for(g_lbl_topo_retained_grow, Kokkos::RangePolicy<>(ex, 0, nret), KOKKOS_LAMBDA(int j) {
            int i = ret[j];
            /* Same index, same reason as the clamp: bound the leaf before reading the map. */
            const int lf = pt[i];
            int leaf_node = (lf >= 0 && lf < ntl) ? dni[lf] : -1;
            int no = father[i];
            volatile int reached_leaf = 0;
            for(int guard = 0; guard < GIZMO_GPU_MORTON_MAX_DEPTH + 8; guard++) {
                if(no < tbase || no >= tbase + maxn) {break;}
                const int k = no - tbase;
                Vec3<double> sep = {(double)P_dev[i].Pos[0] - (double)soa_center[k][0],
                                    (double)P_dev[i].Pos[1] - (double)soa_center[k][1],
                                    (double)P_dev[i].Pos[2] - (double)soa_center[k][2]};
                nearest_xyz(sep, -1);
                double reach = fabs(sep[0]);
                if(fabs(sep[1]) > reach) {reach = fabs(sep[1]);}
                if(fabs(sep[2]) > reach) {reach = fabs(sep[2]);}
                /* Unconditional: several retained particles can share a node, so reading the length
                 * first to decide whether to raise it would be a plain load racing with their atomic
                 * writes.  The maximum is already a no-op when the node is wide enough, and this path
                 * only runs for particles that crossed a top-leaf boundary. */
                const MyFloat need = (MyFloat)(2.0 * reach);
                if(write_aos_len) {Kokkos::atomic_max(&Nodes_uvm[no].len, need);}
                Kokkos::atomic_max(&soa_len[k], need);
                if(no == leaf_node) {reached_leaf = 1; break;}
                no = soa_father[k];
            }
            /* The retained top-leaf is an ancestor of this particle's node by construction, so failing to
             * arrive at it means the node chain is not what the build just emitted.  It matters because
             * that leaf is the one whose length is exchanged: left ungrown, every other rank would bound
             * it by its nominal cube while it holds a particle outside. */
            if(!reached_leaf) {Kokkos::atomic_fetch_add(&ctr_dev[TOPO_CTR_UNREACHED], 1);}
        });
    } catch(const std::exception &e) {
        printf("gpu_topology_grow_retained_paths: launch failed: %s\n", e.what());
        launch_ok = 0;
    } catch(...) {
        printf("gpu_topology_grow_retained_paths: launch failed\n");
        launch_ok = 0;
    }
    if(!launch_ok) {
        topo_drain_or_abort(ex, g_lbl_topo_retained_grow_recover, "topo_retained_grow");
        (void) gizmo_gpu_check_last_error("topo_retained_grow", nret);
        return 1;
    }
    int n_unreached = 0;
    if(topo_counters_get(ex, TOPO_CTR_UNREACHED, &n_unreached, 1, g_lbl_topo_retained_grow, &g_lbl_topo_retained_grow_recover) != 0) {
        (void) gizmo_gpu_check_last_error("topo_retained_grow", nret);
        return 1;
    }
    if(gizmo_gpu_check_last_error("topo_retained_grow", nret) != 0) {return 1;}
    if(n_unreached) {
        printf("gpu_topology_grow_retained_paths: task %d failed to reach the retained top-leaf for %d of "
               "%d particles; their leaves would be published at a length that does not bound them.\n",
               ThisTask, n_unreached, nret);
        return 1;
    }
    return 0;
}

/* ---------------- 6.5c3 BFS topology emission ---------------------- */

namespace {

/* Per-internal-node BFS unit. */
struct BfsItem {
    int parent_soa;   /* parent's SoA index (= Nodes[] absolute - tree_base) */
    int range_first;  /* particle range [range_first, range_last) in sorted_idx */
    int range_last;
    int parent_depth; /* octree depth of parent (root = 0); split bits read at this level */
};

/* Single-source-of-truth per-item BFS expansion shared by wide multi-CU levels and
 * single-team post-peak tail fusion. File-scope POD functor so nvcc/CUDA and HIP both
 * compile nested invocation cleanly inside RangePolicy and TeamPolicy kernels. */
struct TopoBfsItemProcessor {
    Vec3<MyFloat> *soa_center;
    MyFloat       *soa_len;
    integertime   *soa_ti;
    int           *soa_father;
    int           *soa_suns;
    int           *sidx;
    const Morton128 *keys;
    const struct particle_data *P_dev;
    const int     *stp;
    int           *ncount;
    int           *fail;
#if TREE_LEAF_BUCKET_SIZE > 1
    struct LeafChainRecord *chain_out;
    int           *chain_n;
    int            chain_cap;
    int           *leaf_chk_bad;
    int            sorted_npart;
    int            tree_particle_slots;
#endif
    int            tree_base;
    int            max_nodes;
    integertime    ti_build;

    KOKKOS_INLINE_FUNCTION void operator()(const BfsItem w, BfsItem *wl_out, int *sz_out) const
    {
        Vec3<MyFloat> pc = soa_center[w.parent_soa];
        MyFloat       pl = soa_len[w.parent_soa];
        MyFloat       lh = (MyFloat)(0.25 * (double)pl);
        MyFloat       cl = (MyFloat)(0.5  * (double)pl);

        int child_starts[9];
        int range_count = w.range_last - w.range_first;
        int do_random = 0;
        if(range_count > 1) {
            int lo_idx = sidx[w.range_first];
            int hi_idx = sidx[w.range_last - 1];
            int lcp = gpu_morton_lcp_bits(keys[lo_idx], keys[hi_idx]);
            if(lcp >= 126) {
                double split_scale = 0;
                for(int j = w.range_first; j < w.range_last; j++) {
                    int sj = sidx[j];
                    double fs = (double)P_dev[stp ? stp[sj] : sj].ForceSoftening;
                    if(j == w.range_first || fs < split_scale) {split_scale = fs;}
                }
                if((double)cl < EPSILON_FOR_TREERND_SUBNODE_SPLITTING * split_scale
                   || w.parent_depth >= GIZMO_GPU_MORTON_MAX_DEPTH) {do_random = 1;}
            }
        }
        if(do_random) {
            auto id_of = [this] (int idx) -> uint64_t {
                return (uint64_t) P_dev[stp ? stp[idx] : idx].ID;
            };
            gpu_morton_split_8way_random_inplace(
                sidx + w.range_first, range_count, id_of,
                (uint64_t) w.parent_depth, child_starts);
        } else {
            gpu_morton_split_8way(sidx, keys, w.range_first, w.range_last,
                                  w.parent_depth, child_starts);
        }

        for(int k = 0; k < 8; k++) {
            int rf = w.range_first + child_starts[k];
            int rl = w.range_first + child_starts[k+1];
            int cnt = rl - rf;
            int slot_value = -1;

#if TREE_LEAF_BUCKET_SIZE == 1
            if(cnt == 1) {
#else
            if(cnt >= 1 && cnt <= TREE_LEAF_BUCKET_SIZE) {
#endif
                slot_value = stp ? stp[sidx[rf]] : sidx[rf];
#if TREE_LEAF_BUCKET_SIZE > 1
                if(cnt > 1) {
                    const int slot = Kokkos::atomic_fetch_add(chain_n, 1);
                    if(slot < chain_cap) {
                        const int pabs = tree_base + w.parent_soa;
                        chain_out[slot].range_first = rf;
                        chain_out[slot].count       = cnt;
                        chain_out[slot].parent_abs  = pabs;
                        chain_out[slot].successor   = -1;
                        int why = 0;
                        if(cnt < 2) {why = 1;}
                        else if(cnt > sorted_npart || rf < 0 || rf > sorted_npart - cnt) {why = 2;}
                        else if(pabs < tree_base || pabs >= tree_base + max_nodes) {why = 3;}
                        else {
                            for(int m = 0; m < cnt && !why; m++) {
                                const int s = sidx[rf + m];
                                if(s < 0 || s >= sorted_npart) {why = 4; break;}
                                const int pp = stp ? stp[s] : s;
                                if(pp < 0 || pp >= tree_particle_slots) {why = 5; break;}
                            }
                        }
                        if(why) {
                            if(Kokkos::atomic_fetch_add(&leaf_chk_bad[1], 1) == 0) {
                                leaf_chk_bad[0] = slot * 8 + why;
                            }
                        }
                    }
                }
#endif
            } else if(cnt > 1) {
                int new_soa = Kokkos::atomic_fetch_add(ncount, 1);
                if(new_soa >= max_nodes) {
                    Kokkos::atomic_fetch_max(fail, 1);
                    continue;
                }
                Vec3<MyFloat> cc;
                cc[0] = pc[0] + ((k & 1) ? lh : -lh);
                cc[1] = pc[1] + ((k & 2) ? lh : -lh);
                cc[2] = pc[2] + ((k & 4) ? lh : -lh);
                soa_center[new_soa] = cc;
                soa_len[new_soa]    = cl;
                if(soa_ti) {soa_ti[new_soa] = ti_build;}
                soa_father[new_soa] = w.parent_soa + tree_base;
                long sb = (long)new_soa * 8;
                for(int s = 0; s < 8; s++) {soa_suns[sb + s] = -1;}

                slot_value = tree_base + new_soa;

                BfsItem nw;
                nw.parent_soa   = new_soa;
                nw.range_first  = rf;
                nw.range_last   = rl;
                nw.parent_depth = w.parent_depth + 1;
                int slot = Kokkos::atomic_fetch_add(sz_out, 1);
                if(slot < max_nodes) {wl_out[slot] = nw;}
                else {Kokkos::atomic_fetch_max(fail, 1);}
            }
            long pb = (long)w.parent_soa * 8;
            soa_suns[pb + k] = slot_value;
        }
    }
};

static int topo_bfs_scratch_acquire(int max_nodes, BfsItem **a_out, BfsItem **b_out, bool *temporary_out)
{
    const size_t bytes = (size_t) max_nodes * sizeof(BfsItem);
    const size_t requested = 2 * bytes;
    if(g_topo_bfs_wl_a && g_topo_bfs_wl_b && g_topo_bfs_retained_bytes >= requested) {
        *a_out = (BfsItem *) g_topo_bfs_wl_a;
        *b_out = (BfsItem *) g_topo_bfs_wl_b;
        *temporary_out = false;
        return 0;
    }
    if(topo_retention_allows(requested, g_topo_bfs_retained_bytes)) {
        BfsItem *a = (BfsItem *) gizmo_gpu_alloc_device(bytes, "treescratch_build_bfs_wl_a");
        BfsItem *b = a ? (BfsItem *) gizmo_gpu_alloc_device(bytes, "treescratch_build_bfs_wl_b") : NULL;
        if(a && b) {
            if(g_topo_bfs_wl_a || g_topo_bfs_wl_b) {
                Kokkos::fence("topo_bfs_scratch_grow");
                topo_free_device_pair_unfenced(g_topo_bfs_wl_a, g_topo_bfs_wl_b);
            }
            g_topo_bfs_wl_a = a;
            g_topo_bfs_wl_b = b;
            g_topo_bfs_retained_bytes = requested;
            *a_out = a;
            *b_out = b;
            *temporary_out = false;
            return 0;
        }
        topo_free_device_pair_unfenced(a, b);
    }
    BfsItem *a = (BfsItem *) gizmo_gpu_alloc_device(bytes, "treescratch_build_bfs_wl_a_tmp");
    BfsItem *b = a ? (BfsItem *) gizmo_gpu_alloc_device(bytes, "treescratch_build_bfs_wl_b_tmp") : NULL;
    if(!a || !b) {
        topo_free_device_pair_unfenced(a, b);
        return 1;
    }
    *a_out = a;
    *b_out = b;
    *temporary_out = true;
    return 0;
}

static void topo_bfs_scratch_release(BfsItem *a, BfsItem *b, bool temporary)
{
    if(temporary) {topo_free_device_pair_with_fence(a, b, "topo_bfs_scratch_release");}
}

}  /* anonymous namespace */


/* BFS level boundaries [g_bfs_level_bounds[L], g_bfs_level_bounds[L+1]) in SoA node indices
 * for the most recent successful gpu_topology_emit_bfs() call. Every node emitted during level L
 * has its father strictly below g_bfs_level_bounds[L]. */
static int g_bfs_level_bounds[GIZMO_GPU_MORTON_MAX_DEPTH + 6];
static int g_bfs_num_levels = 0;

extern "C" int gpu_topology_bfs_level_bounds(const int **bounds_out)
{
    if(bounds_out) {*bounds_out = (g_bfs_num_levels > 0) ? g_bfs_level_bounds : NULL;}
    return g_bfs_num_levels;
}

extern "C" void gpu_topology_invalidate_bfs_levels(void)
{
    g_bfs_num_levels = 0;
    g_topleaf_data_full_npart = -1;
}

extern "C" int gpu_topology_emit_bfs(int start_node_index, int *new_node_count_out)
{
    g_bfs_num_levels = 0;
    if(new_node_count_out) {*new_node_count_out = start_node_index;}
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(const std::exception &e) {
        printf("gpu_topology_emit_bfs: All-mirror sync failed: %s\n", e.what());
        Kokkos::DefaultExecutionSpace ex;
        topo_drain_or_abort(ex, g_topo_counters_recover_lbl, "topo_bfs_all_sync");
        return 3;
    } catch(...) {
        printf("gpu_topology_emit_bfs: All-mirror sync failed\n");
        Kokkos::DefaultExecutionSpace ex;
        topo_drain_or_abort(ex, g_topo_counters_recover_lbl, "topo_bfs_all_sync");
        return 3;
    }

    /* Dependencies. */
    int             *sidx = (int *) gpu_topology_build_sorted_idx();  /* writable for collocation reshuffle */
    const int       *tsta = gpu_topology_build_topleaf_start();
    const int       *tcnt = gpu_topology_build_topleaf_count();
    const Morton128 *keys = gpu_morton_keys();
    const int       *dni  = gpu_peano_walk_domain_node_index();
    if(!sidx || !tsta || !tcnt || !keys || !dni) {
        printf("gpu_topology_emit_bfs: data-path / peano-walk scratch null\n");
        return 3;
    }

    /* For collocation RNG: need P_dev[].ID lookup inside the kernel. */
    gpu_particles_arena_set_site("gpu_topology_emit_bfs");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    if(!P_dev) {printf("gpu_topology_emit_bfs: P_dev null\n"); return 3;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {printf("gpu_topology_emit_bfs: SoA null\n"); return 3;}

    /* Subset slot->particle map (set by gpu_topology_build_data_path; NULL for
     * identity/full builds). Used to translate sidx slots to real P[] indices
     * at the two real-particle boundaries below: the collocation ID read and
     * the leaf emission into suns. keys[sidx[*]] + the split helpers stay slot-
     * indexed. Father[]/Nextnode[] inherit real indices via the leaf slots. */
    const int *stp = g_slot_map_active ? g_slot_to_particle : NULL;

    /* Capture SoA pointers for kernel use. */
    Vec3<MyFloat> *soa_center  = soa->center;
    integertime   *soa_ti      = soa->node_ti;
    const integertime ti_build = All.Ti_Current;   /* the build stamps every node here */
    MyFloat       *soa_len     = soa->len;
    int           *soa_father  = soa->father;
    int           *soa_suns    = soa->suns_backup;
    if(!soa_center || !soa_len || !soa_father || !soa_suns) {
        printf("gpu_topology_emit_bfs: SoA core fields not allocated\n");
        return 3;
    }
#if TREE_LEAF_BUCKET_SIZE > 1
    /* Records for the leaves that hold more than one particle.  A recorded leaf has at least two
     * members, so half the particle slots is an exact bound and the allocation never has to grow
     * mid-build.  The count is reset here rather than where the memory is taken, so that a build
     * which is retried after an overflow starts from an empty list instead of appending to the
     * abandoned attempt's records. */
    struct LeafChainUseGuard {
        LeafChainUseGuard()  { g_leaf_chain_in_use = true; }
        ~LeafChainUseGuard() { g_leaf_chain_in_use = false; }
    } leaf_chain_guard;
    {
        /* Sized to the particles THIS build covers, which for a subset build is far fewer than the
         * tree's capacity; a recorded leaf holds at least two of them, so half is an exact bound. */
        const int cap_needed = g_sorted_npart / 2 + 1;
        if(g_leaf_chain_cap < cap_needed) {
            if(g_leaf_chain) {
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_leaf_chain);
                g_leaf_chain = NULL;
                g_leaf_chain_cap = 0;
            }
            g_leaf_chain = (struct LeafChainRecord *) gizmo_gpu_alloc_shared(
                (long) cap_needed * sizeof(struct LeafChainRecord), "treescratch_build_leaf_chain");
            g_leaf_chain_cap = g_leaf_chain ? cap_needed : 0;
        }
        if(!g_leaf_chain) {
            printf("gpu_topology_emit_bfs: rank %d could not reserve %d leaf records; the tree is not\n"
                   "built rather than retried, because this is an allocation failure and not a shortage\n"
                   "of tree nodes.\n", ThisTask, cap_needed);
            fflush(stdout);
            return 3;
        }
        g_leaf_chain_count = 0;
        g_last_build_leaf_chain_count = 0;
    }
    struct LeafChainRecord *chain_out = g_leaf_chain;
    int *chain_n   = g_counters_dev + TOPO_CTR_LEAF_CHAIN;   /* device memory: see g_counters_dev */
    int  chain_cap = g_leaf_chain_cap;
#endif

    int ntl       = NTopleaves;
    int max_nodes = MaxNodes;
    int tree_base  = All.TreeNodeIndexBase;

    /* The worklist sizes, the node counter and the failure flag are taken by device atomics, so they
     * live in device memory (see g_counters_dev); the host reads them with an explicit copy, h[] below,
     * once per level.  Slots BFS_A and BFS_B alternate as the current and the next worklist size. */
    if(!topo_counters_dev()) {printf("gpu_topology_emit_bfs: counter alloc failed\n"); return 3;}
    using ExSpace = Kokkos::DefaultExecutionSpace;

    /* Worklists are retained only while the combined sort/BFS device scratch stays within the hard cap. */
    BfsItem *wl_a = NULL;
    BfsItem *wl_b = NULL;
    bool temporary_bfs_scratch = false;
    if(topo_bfs_scratch_acquire(max_nodes, &wl_a, &wl_b, &temporary_bfs_scratch) != 0) {
        printf("gpu_topology_emit_bfs: worklist alloc failed (max_nodes=%d)\n", max_nodes);
        return 3;
    }

    ExSpace ex;
    std::string bfs_fence_label;
    try { bfs_fence_label = "topo_bfs"; }
    catch(...) {
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        printf("gpu_topology_emit_bfs: fence label alloc failed\n");
        return 3;
    }
    int h[TOPO_NCOUNTERS] = {};
    h[TOPO_CTR_BFS_NODES]     = start_node_index;
    h[TOPO_CTR_LEAF_CHK_FIRST] = -1;
    h[TOPO_CTR_BFS_CUR]       = TOPO_CTR_BFS_A;
    int *ctr_dev = g_counters_dev;
    int init_ok = 1;
    try {
        Kokkos::parallel_for("topo_bfs_ctr_init", Kokkos::RangePolicy<ExSpace>(ex, 0, 1), KOKKOS_LAMBDA(int) {
            ctr_dev[TOPO_CTR_BFS_A]           = 0;
            ctr_dev[TOPO_CTR_BFS_B]           = 0;
            ctr_dev[TOPO_CTR_BFS_NODES]       = start_node_index;
            ctr_dev[TOPO_CTR_BFS_FAIL]        = 0;
            ctr_dev[TOPO_CTR_LEAF_CHAIN]      = 0;
            ctr_dev[TOPO_CTR_LEAF_CHK_FIRST]  = -1;
            ctr_dev[TOPO_CTR_LEAF_CHK_COUNT]  = 0;
            ctr_dev[TOPO_CTR_BFS_CUR]         = TOPO_CTR_BFS_A;
            ctr_dev[TOPO_CTR_BFS_LEVEL_GUARD] = 0;
            ctr_dev[TOPO_CTR_BFS_NLEVELS]     = 0;
        });
    } catch(const std::exception &e) {
        printf("gpu_topology_emit_bfs: topo_bfs_ctr_init launch failed: %s\n", e.what());
        init_ok = 0;
    } catch(...) {
        printf("gpu_topology_emit_bfs: topo_bfs_ctr_init launch failed\n");
        init_ok = 0;
    }
    if(!init_ok) {
        topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_ctr_init");
        (void) gizmo_gpu_check_last_error("topo_bfs_ctr_init", 1);
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        return 3;
    }
    int cur = TOPO_CTR_BFS_A;   /* which slot holds the current worklist's size */
    int *sz_curr = g_counters_dev + TOPO_CTR_BFS_A;
    int *sz_next = g_counters_dev + TOPO_CTR_BFS_B;
    int *ncount  = g_counters_dev + TOPO_CTR_BFS_NODES;
    int *fail    = g_counters_dev + TOPO_CTR_BFS_FAIL;

    /* Initial population: for each topleaf with >= 1 particle, push a
     * BfsItem.  Compute parent_depth from the topleaf's len. */
    const double dlen = DomainLen;
    try {
        Kokkos::parallel_for("topo_bfs_init", Kokkos::RangePolicy<ExSpace>(ex, 0, ntl), KOKKOS_LAMBDA(int t) {
            int count = tcnt[t];
            if(count < 1) {return;}
            int parent_abs = dni[t];
            int parent_soa = parent_abs - tree_base;
            if(parent_soa < 0 || parent_soa >= max_nodes) {return;}

            /* Topleaf depth = log2(DomainLen / topleaf_len), exact integer. */
            double len_d = (double)soa_len[parent_soa];
            int depth = 0;
            if(len_d > 0.0) {
                double r = dlen / len_d;
                while(r > 1.5 && depth < 64) {depth++; r *= 0.5;}
            }

            BfsItem w;
            w.parent_soa   = parent_soa;
            w.range_first  = tsta[t];
            w.range_last   = tsta[t] + count;
            w.parent_depth = depth;
            int slot = Kokkos::atomic_fetch_add(sz_curr, 1);
            if(slot < max_nodes) {wl_a[slot] = w;}
            else {Kokkos::atomic_fetch_max(fail, 1);}
        });
    } catch(const std::exception &e) {
        printf("gpu_topology_emit_bfs: topo_bfs_init launch failed: %s\n", e.what());
        init_ok = 0;
    } catch(...) {
        printf("gpu_topology_emit_bfs: topo_bfs_init launch failed\n");
        init_ok = 0;
    }
    if(!init_ok) {
        topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_init");
        (void) gizmo_gpu_check_last_error("topo_bfs_init", ntl);
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        return 3;
    }
    if(topo_counters_get(ex, TOPO_CTR_BFS_A, h, TOPO_NCOUNTERS, bfs_fence_label) != 0) {
        (void) gizmo_gpu_check_last_error("topo_bfs_init", ntl);
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        return 3;
    }
    if(gizmo_gpu_check_last_error("topo_bfs_init", ntl) != 0) {
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        return 3;
    }

    if(h[TOPO_CTR_BFS_FAIL]) {
        topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
        printf("gpu_topology_emit_bfs: worklist overflow at init\n");
        return h[TOPO_CTR_BFS_FAIL];
    }


    const TopoBfsItemProcessor process_bfs_item = {
        soa_center, soa_len, soa_ti, soa_father, soa_suns, sidx, keys, P_dev, stp, ncount, fail,
#if TREE_LEAF_BUCKET_SIZE > 1
        chain_out, chain_n, chain_cap, g_counters_dev + TOPO_CTR_LEAF_CHK_FIRST, g_sorted_npart, All.TreeParticleSlots,
#endif
        tree_base, max_nodes, ti_build
    };

    /* BFS loop: each iteration processes wl_curr, populates wl_next. On device spaces,
     * wide levels run in speculative 4-level batches per fence (with atomic fail-flag checks
     * and device-stamped bounds), and once past peak or depth >= 4 with curr_size <= 1024,
     * remaining tail levels fuse into one cooperative single-team launch. */
    BfsItem *wl_curr = wl_a;
    BfsItem *wl_next = wl_b;
    constexpr int b_count = GIZMO_GPU_MORTON_MAX_DEPTH + 6;
    constexpr int max_guard = GIZMO_GPU_MORTON_MAX_DEPTH + 4;
    int bfs_bounds_tmp[b_count];
    int bfs_nlevels_tmp = 0;
    bfs_bounds_tmp[0] = h[TOPO_CTR_BFS_NODES];
    int level_guard = 0;
    int peak_curr_size = 0;
    bool past_peak = false;
    constexpr int TOPO_BFS_TAIL_TEAM = 256;
    constexpr int TOPO_BFS_TAIL_CAP  = 1024;
    constexpr int TOPO_BFS_WIDE_BATCH = 4;
    constexpr long long TOPO_BFS_MAX_STRIDE = 65536LL;
    const bool allow_gpu_batch = !gizmo_gpu_default_space_is_host() && g_bfs_bounds_dev != NULL;

    auto read_bounds_and_counters = [&](const char *tag, int err_n, int start_nlevels) -> int {
        int bfs_bounds_fb[b_count];
        int bounds_copy_ok = 1;
        int *b_dst = g_bfs_bounds_host_pin ? g_bfs_bounds_host_pin : bfs_bounds_fb;
        try {
            if(g_bfs_bounds_host_pin) {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(b_dst, b_count),
                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_bfs_bounds_dev, b_count));
            } else {
                Kokkos::deep_copy(ex,
                    Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(b_dst, b_count),
                    Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_bfs_bounds_dev, b_count));
            }
        } catch(...) {bounds_copy_ok = 0;}
        if(topo_counters_get(ex, TOPO_CTR_BFS_A, h, TOPO_NCOUNTERS, bfs_fence_label) != 0 || !bounds_copy_ok) {
            (void) gizmo_gpu_check_last_error(tag, err_n);
            return 1;
        }
        if(gizmo_gpu_check_last_error(tag, err_n) != 0) {return 1;}
        cur = h[TOPO_CTR_BFS_CUR];
        level_guard = h[TOPO_CTR_BFS_LEVEL_GUARD];
        const int end_nlevels = h[TOPO_CTR_BFS_NLEVELS];
        if(end_nlevels > start_nlevels && end_nlevels < b_count) {
            for(int L = start_nlevels + 1; L <= end_nlevels; ++L) {bfs_bounds_tmp[L] = b_dst[L];}
            bfs_nlevels_tmp = end_nlevels;
        }
        wl_curr = (cur == TOPO_CTR_BFS_A) ? wl_a : wl_b;
        wl_next = (cur == TOPO_CTR_BFS_A) ? wl_b : wl_a;
        sz_curr = g_counters_dev + cur;
        sz_next = g_counters_dev + (TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - cur);
        return 0;
    };

    while(h[cur] > 0 && h[TOPO_CTR_BFS_FAIL] == 0 && level_guard < max_guard) {
        int curr_size = h[cur];
        if(curr_size >= peak_curr_size) {peak_curr_size = curr_size;}
        else {past_peak = true;}

        if(allow_gpu_batch && (past_peak || level_guard >= 4) && curr_size <= TOPO_BFS_TAIL_CAP) {
            const int start_cur = cur;
            const int start_guard = level_guard;
            const int start_nlevels = bfs_nlevels_tmp;
            int *bounds_dev = g_bfs_bounds_dev;
            int tail_ok = 1;
            using TailTeam = Kokkos::TeamPolicy<ExSpace>;
            using TailScratch = Kokkos::View<int[6], typename ExSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
            try {
                const auto tail_policy = TailTeam(ex, 1, TOPO_BFS_TAIL_TEAM)
                    .set_scratch_size(0, Kokkos::PerTeam(TailScratch::shmem_size()));
                Kokkos::parallel_for("topo_bfs_tail", tail_policy,
                                     KOKKOS_LAMBDA(const TailTeam::member_type &team) {
                    const TailScratch st(team.team_scratch(0));
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        st(0) = start_cur;
                        st(1) = ctr_dev[start_cur];
                        st(2) = start_guard;
                        st(3) = start_nlevels;
                        st(4) = ctr_dev[TOPO_CTR_BFS_FAIL];
                        st(5) = 0;
                    });
                    team.team_barrier();
                    while(st(1) > 0 && st(1) <= TOPO_BFS_TAIL_CAP && st(4) == 0 && st(2) < max_guard) {
                        const int c_slot = st(0);
                        const int n_slot = TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - c_slot;
                        const int n_items = st(1);
                        BfsItem *const w_in  = (c_slot == TOPO_CTR_BFS_A) ? wl_a : wl_b;
                        BfsItem *const w_out = (c_slot == TOPO_CTR_BFS_A) ? wl_b : wl_a;
                        int *const s_out = ctr_dev + n_slot;
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            *s_out = 0;
                        });
                        team.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_items), [&](const int i) {
                            process_bfs_item(w_in[i], w_out, s_out);
                        });
                        team.team_barrier();
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            st(0) = n_slot;
                            st(1) = *s_out;
                            st(2) = st(2) + 1;
                            st(3) = st(3) + 1;
                            bounds_dev[st(3)] = *ncount;
                            st(4) = *fail;
                        });
                        team.team_barrier();
                    }
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        ctr_dev[TOPO_CTR_BFS_CUR]         = st(0);
                        ctr_dev[TOPO_CTR_BFS_LEVEL_GUARD] = st(2);
                        ctr_dev[TOPO_CTR_BFS_NLEVELS]     = st(3);
                    });
                });
            } catch(const std::exception &e) {
                printf("gpu_topology_emit_bfs: topo_bfs_tail launch failed: %s\n", e.what());
                tail_ok = 0;
            } catch(...) {
                printf("gpu_topology_emit_bfs: topo_bfs_tail launch failed\n");
                tail_ok = 0;
            }
            if(!tail_ok) {
                topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_tail");
                (void) gizmo_gpu_check_last_error("topo_bfs_tail", curr_size);
                topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
                return 3;
            }
            if(read_bounds_and_counters("topo_bfs_tail", curr_size, start_nlevels) != 0) {
                topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
                return 3;
            }
            continue;
        }

        if(allow_gpu_batch) {
            const int start_cur = cur;
            const int start_guard = level_guard;
            const int start_nlevels = bfs_nlevels_tmp;
            const int rem_guard = max_guard - start_guard;
            const int rem_bounds = (b_count - 1) - start_nlevels;
            const int batch_k = std::min(TOPO_BFS_WIDE_BATCH, std::min(rem_guard, rem_bounds));
            if(batch_k >= 1) {
                int *bounds_dev = g_bfs_bounds_dev;
                long long est_width = (long long) curr_size;
                int batch_ok = 1;
                for(int s = 0; s < batch_k && batch_ok; ++s) {
                    const int c_slot = (s & 1) ? (TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - start_cur) : start_cur;
                    const int n_slot = TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - c_slot;
                    BfsItem *const w_in  = (c_slot == TOPO_CTR_BFS_A) ? wl_a : wl_b;
                    BfsItem *const w_out = (c_slot == TOPO_CTR_BFS_A) ? wl_b : wl_a;
                    int *const s_in  = ctr_dev + c_slot;
                    int *const s_out = ctr_dev + n_slot;
                    const int bound_idx  = start_nlevels + s + 1;
                    const int next_guard = start_guard + s + 1;
                    if(topo_counters_zero(ex, n_slot, 1) != 0) {
                        batch_ok = 0;
                        break;
                    }
                    const int stride = (int) std::min<long long>(TOPO_BFS_MAX_STRIDE, std::max<long long>(1LL, est_width));
                    try {
                        Kokkos::parallel_for("topo_bfs_level_batched", Kokkos::RangePolicy<ExSpace>(ex, 0, stride),
                            KOKKOS_LAMBDA(int tid) {
                                if(Kokkos::atomic_load(fail) != 0) {return;}
                                const int n_items = *s_in;
                                if(n_items <= 0) {return;}
                                for(int i = tid; i < n_items; i += stride) {
                                    if(Kokkos::atomic_load(fail) != 0) {return;}
                                    process_bfs_item(w_in[i], w_out, s_out);
                                }
                            });
                        Kokkos::parallel_for("topo_bfs_level_stamp", Kokkos::RangePolicy<ExSpace>(ex, 0, 1),
                            KOKKOS_LAMBDA(int) {
                                if(*s_in > 0 && Kokkos::atomic_load(fail) == 0) {
                                    bounds_dev[bound_idx]             = *ncount;
                                    ctr_dev[TOPO_CTR_BFS_NLEVELS]     = bound_idx;
                                    ctr_dev[TOPO_CTR_BFS_LEVEL_GUARD] = next_guard;
                                    ctr_dev[TOPO_CTR_BFS_CUR]         = n_slot;
                                }
                            });
                    } catch(const std::exception &e) {
                        printf("gpu_topology_emit_bfs: topo_bfs_level_batched launch failed: %s\n", e.what());
                        batch_ok = 0;
                    } catch(...) {
                        printf("gpu_topology_emit_bfs: topo_bfs_level_batched launch failed\n");
                        batch_ok = 0;
                    }
                    est_width = std::min<long long>(TOPO_BFS_MAX_STRIDE, est_width * 4LL);
                }
                if(!batch_ok) {
                    topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_level_batched");
                    (void) gizmo_gpu_check_last_error("topo_bfs_level_batched", curr_size);
                    topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
                    return 3;
                }
                if(read_bounds_and_counters("topo_bfs_level_batched", curr_size, start_nlevels) != 0) {
                    topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
                    return 3;
                }
                continue;
            }
        }

        if(topo_counters_zero(ex, TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - cur, 1) != 0) {
            topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_level_zero");
            (void) gizmo_gpu_check_last_error("topo_bfs_level_zero", 1);
            topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
            return 3;
        }

        int level_ok = 1;
        try {
        Kokkos::parallel_for("topo_bfs_level", Kokkos::RangePolicy<ExSpace>(ex, 0, curr_size), KOKKOS_LAMBDA(int i) {
            process_bfs_item(wl_curr[i], wl_next, sz_next);
        });
        } catch(const std::exception &e) {
            printf("gpu_topology_emit_bfs: topo_bfs_level launch failed: %s\n", e.what());
            level_ok = 0;
        } catch(...) {
            printf("gpu_topology_emit_bfs: topo_bfs_level launch failed\n");
            level_ok = 0;
        }
        if(!level_ok) {
            topo_drain_or_abort(ex, bfs_fence_label, "topo_bfs_level");
            (void) gizmo_gpu_check_last_error("topo_bfs_level", curr_size);
            topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
            return 3;
        }
        /* Swap worklists. */
        BfsItem *tmp = wl_curr; wl_curr = wl_next; wl_next = tmp;
        int *tmpp = sz_curr; sz_curr = sz_next; sz_next = tmpp;
        cur = TOPO_CTR_BFS_A + TOPO_CTR_BFS_B - cur;
        level_guard++;
        if(topo_counters_get(ex, TOPO_CTR_BFS_A, h, TOPO_NCOUNTERS, bfs_fence_label) != 0) {
            (void) gizmo_gpu_check_last_error("topo_bfs_level", curr_size);
            topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
            return 3;
        }
        if(gizmo_gpu_check_last_error("topo_bfs_level", curr_size) != 0) {
            topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
            return 3;
        }
        bfs_bounds_tmp[++bfs_nlevels_tmp] = h[TOPO_CTR_BFS_NODES];
    }
    topo_bfs_scratch_release(wl_a, wl_b, temporary_bfs_scratch);
#if TREE_LEAF_BUCKET_SIZE > 1
    g_leaf_chain_count = h[TOPO_CTR_LEAF_CHAIN];
    g_last_build_leaf_chain_count = g_leaf_chain_count;
#endif


#if TREE_LEAF_BUCKET_SIZE > 1
    /* Inline leaf-chain bounds check accumulated into TOPO_CTR_LEAF_CHK_{FIRST,COUNT} during
     * TopoBfsItemProcessor emission (zero extra kernels or fences). */
    if(g_leaf_chain_count >= 0 && g_leaf_chain_count <= g_leaf_chain_cap) {
        const int nbad = h[TOPO_CTR_LEAF_CHK_COUNT];
        /* Whichever thread won the counter writes this, so a nonzero count should always carry a
         * record; clamp anyway, because the alternative is indexing the reason table at -1. */
        const int first = (h[TOPO_CTR_LEAF_CHK_FIRST] >= 0) ? h[TOPO_CTR_LEAF_CHK_FIRST] : 0;
        if(nbad > 0) {
            static const char *why_text[6] = {"", "fewer than two members", "a range outside the particles this build covers",
                                              "a parent outside the local nodes", "a sorted-order entry out of range",
                                              "a member outside the tree's particle slots"};
            printf("gpu_topology_emit_bfs: rank %d wrote %d unusable leaf record(s); the first is record %d,\n"
                   "which has %s. Nothing is indexed through these, so the tree is not built.\n",
                   ThisTask, nbad, first / 8, why_text[first % 8]);
            fflush(stdout);
            return 3;
        }
    }
    if(g_leaf_chain_count > g_leaf_chain_cap) {
        printf("gpu_topology_emit_bfs: rank %d found %d multi-particle leaves but reserved room for %d.\n"
               "Each holds at least two particles, so this cannot happen for a well-formed tree; the\n"
               "build stops rather than leaving part of the tree unthreaded.\n",
               ThisTask, g_leaf_chain_count, g_leaf_chain_cap);
        fflush(stdout);
        return 3;
    }
#endif
    int rc = (h[TOPO_CTR_BFS_FAIL] == 0) ? 0 : h[TOPO_CTR_BFS_FAIL];
    int new_total = h[TOPO_CTR_BFS_NODES];
    int work_left = h[cur];
    if(new_node_count_out) {*new_node_count_out = new_total;}

    /* Ask whether work was LEFT, not whether the last allowed level was used: a breadth-first walk
     * that finishes exactly on that level leaves an empty worklist and has not exceeded anything.
     * Testing the level alone reported a completed build as a failure, which the caller now treats
     * as fatal rather than retrying, so the distinction has to be right. */
    if(work_left > 0 && level_guard >= GIZMO_GPU_MORTON_MAX_DEPTH + 4 && rc == 0) {
        printf("gpu_topology_emit_bfs: BFS exceeded depth guard (level=%d) with work still pending -- a node is not subdividing\n", level_guard);
        return 4;
    }
    if(rc == 0) {
        g_bfs_num_levels = bfs_nlevels_tmp;
        for(int L = 0; L <= bfs_nlevels_tmp; L++) {g_bfs_level_bounds[L] = bfs_bounds_tmp[L];}
    }
    return rc;
}
static const std::string g_lbl_topo_writeback_to_aos("topo_writeback_to_aos");
static const std::string g_lbl_topo_writeback_fence("topo_writeback_to_aos_fence");
static const std::string g_lbl_topo_writeback_recover("topo_writeback_to_aos_recover");

extern "C" int gpu_topology_writeback_to_aos(int first_soa_idx, int last_soa_idx)
{
    if(last_soa_idx <= first_soa_idx) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa) {return 1;}
    Vec3<MyFloat> *soa_center  = soa->center;
    MyFloat       *soa_len     = soa->len;
    if(!soa_center || !soa_len) {return 1;}

    /* GPU kernel writeback of geometry (len/center) for BFS-emitted nodes.
     * u.suns is no longer written because force_update_node_recursive is retired
     * and all finalize passes read soa->suns_backup directly. */
    struct NODE *Nodes_uvm = Nodes_base;
    int range = last_soa_idx - first_soa_idx;
    int base_k = first_soa_idx;
    Kokkos::DefaultExecutionSpace ex;
    try {
        Kokkos::parallel_for(g_lbl_topo_writeback_to_aos, Kokkos::RangePolicy<>(ex, 0, range), KOKKOS_LAMBDA(int j) {
            int k = base_k + j;
            Nodes_uvm[k].len       = soa_len[k];
            Nodes_uvm[k].center    = soa_center[k];
        });
        ex.fence(g_lbl_topo_writeback_fence);
    } catch(const std::exception &e) {
        printf("gpu_topology_writeback_to_aos: launch/fence failed: %s\n", e.what());
        topo_drain_or_abort(ex, g_lbl_topo_writeback_recover, "topo_writeback_to_aos");
        (void) gizmo_gpu_check_last_error("topo_writeback_to_aos", range);
        return 1;
    } catch(...) {
        printf("gpu_topology_writeback_to_aos: launch/fence failed\n");
        topo_drain_or_abort(ex, g_lbl_topo_writeback_recover, "topo_writeback_to_aos");
        (void) gizmo_gpu_check_last_error("topo_writeback_to_aos", range);
        return 1;
    }
    if(gizmo_gpu_check_last_error("topo_writeback_to_aos", range) != 0) {return 1;}
    return 0;
}

extern "C" const int *gpu_topology_build_sorted_idx(void)        { return g_sorted_idx;       }
extern "C" const int *gpu_topology_build_topleaf_start(void)     { return g_topleaf_start;    }
extern "C" const int *gpu_topology_build_topleaf_count(void)     { return g_topleaf_count;    }
extern "C" const int *gpu_topology_build_particle_topleaf(void)  { return g_particle_topleaf; }

extern "C" const int *gpu_topology_build_particle_topleaf_host_ptr(int npart)
{
    if(!gizmo_gpu_default_space_is_host() || npart <= 0) {return NULL;}
    if(g_bfs_num_levels <= 0 || g_topleaf_data_full_npart != npart || !g_particle_topleaf) {return NULL;}
    return g_particle_topleaf;
}

extern "C" int gpu_topology_build_particle_topleaf_full_npart(void)
{
    if(g_bfs_num_levels <= 0 || !g_particle_topleaf) {return -1;}
    return g_topleaf_data_full_npart;
}

extern "C" int gpu_topology_build_slot_map_active(void)
{
    return g_slot_map_active ? 1 : 0;
}

/* The two passes below finish a multi-particle leaf, and both divide a leaf across threads rather
 * than giving one thread the whole leaf.  That division is the point: a leaf may hold anything from
 * two particles to several thousand, and walking a long one in a single thread while its neighbours
 * handle one particle each reproduces, inside the build, the same imbalance the leaves exist to
 * remove.
 *
 * Whether that division is worth making depends on how long a leaf can be, which the leaf size fixes
 * at compile time.  At a small cap a leaf holds a handful of particles and a flat loop over the
 * leaves is both simpler and faster than giving each one a team of idle lanes; past that the team is
 * what keeps a long leaf off a single thread.  A host backend always takes the flat form: its leaves
 * are already spread across threads and there are no lanes to divide them among.
 *
 * Neither pass may run at a leaf size of one: there is nothing to divide, and the ordinary passes
 * already do the work. */

/* Give every particle in a multi-particle leaf the node it hangs from.  The moment pass reads
 * Father[] per particle, so a member left pointing at an older node would contribute its mass to the
 * wrong node with nothing visible in the output.  Runs after Father[] is cleared and before the
 * moments are accumulated. */
extern "C" int gpu_leaf_chain_assign_fathers(void)
{
#if TREE_LEAF_BUCKET_SIZE == 1
    return 0;
#else
    if(Numnodestree <= 0) {return 0;}
    if(!g_leaf_chain) {return 0;}
    const int nrec = g_leaf_chain_count;
    if(nrec <= 0) {return 0;}
    if(!Father)     {printf("gpu_leaf_chain_assign_fathers: Father[] null\n");     return 1;}
    if(!g_sorted_idx) {printf("gpu_leaf_chain_assign_fathers: sorted order gone\n"); return 1;}

    const struct LeafChainRecord *rec = g_leaf_chain;
    const int *sidx  = g_sorted_idx;
    const int *stp   = g_slot_map_active ? g_slot_to_particle : NULL;
    const int  n_sorted = (g_sorted_npart >= 0 && g_sorted_npart <= g_npart_cap) ? g_sorted_npart : 0;
    const int  slot_lim = stp ? ((g_slot_cap < n_sorted) ? g_slot_cap : n_sorted) : n_sorted;
    const int  slots = All.TreeParticleSlots;
    int *Father_uvm  = Father;
    int *ctr_dev = topo_counters_dev();
    if(!ctr_dev) {printf("gpu_leaf_chain_assign_fathers: counter alloc failed\n"); return 1;}
    /* Pre-construct fence labels before submitting work so no std::string allocation can throw
     * after a kernel is enqueued. */
    std::string fence_label, rollback_label;
    try {
        fence_label.assign("leaf_chain_fathers");
        rollback_label.assign("leaf_chain_fathers_rollback");
    } catch(...) {
        printf("gpu_leaf_chain_assign_fathers: fence label allocation failed\n");
        return 1;
    }
    Kokkos::DefaultExecutionSpace ex;
    if(topo_counters_zero(ex, TOPO_CTR_LEAF_BAD, 1) != 0) {
        topo_drain_or_abort(ex, rollback_label, "gpu_leaf_chain_assign_fathers");
        printf("gpu_leaf_chain_assign_fathers: counter zero failed\n");
        return 1;
    }
    int *bad = ctr_dev + TOPO_CTR_LEAF_BAD;

    try {
        if(leaf_members_run_flat()) {
            Kokkos::parallel_for("leaf_chain_fathers", Kokkos::RangePolicy<>(ex, 0, nrec), KOKKOS_LAMBDA(int r) {
                const struct LeafChainRecord d = rec[r];
                if(d.count <= 0 || d.count > n_sorted || d.range_first < 0 || d.range_first > n_sorted - d.count) {
                    Kokkos::atomic_fetch_max(bad, 1);
                    return;
                }
                for(int m = 0; m < d.count; m++) {
                    const int s = sidx[d.range_first + m];
                    if(s < 0 || s >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); continue;}
                    const int p = stp ? stp[s] : s;
                    if(p < 0 || p >= slots) {Kokkos::atomic_fetch_max(bad, 1);}
                    else {Father_uvm[p] = d.parent_abs;}
                }
            });
        } else {
            Kokkos::TeamPolicy<> policy(ex, nrec, Kokkos::AUTO, 1);
            Kokkos::parallel_for("leaf_chain_fathers", policy,
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    const struct LeafChainRecord d = rec[team.league_rank()];
                    if(d.count <= 0 || d.count > n_sorted || d.range_first < 0 || d.range_first > n_sorted - d.count) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {Kokkos::atomic_fetch_max(bad, 1);});
                        return;
                    }
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, d.count), [&](const int m) {
                        const int s = sidx[d.range_first + m];
                        if(s < 0 || s >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); return;}
                        const int p = stp ? stp[s] : s;
                        if(p < 0 || p >= slots) {Kokkos::atomic_fetch_max(bad, 1);}
                        else {Father_uvm[p] = d.parent_abs;}
                    });
                });
        }
    } catch(...) {
        topo_drain_or_abort(ex, rollback_label, "gpu_leaf_chain_assign_fathers");
        return 1;
    }
    int fault = 0;
    if(topo_counters_get(ex, TOPO_CTR_LEAF_BAD, &fault, 1, fence_label, &rollback_label) != 0) {return 1;}
    if(gizmo_gpu_check_last_error("leaf_chain_fathers", nrec) != 0) {return 1;}

    if(fault) {
        printf("gpu_leaf_chain_assign_fathers: rank %d recorded a leaf member outside the tree's\n"
               "particle slots (0..%d), so the range written for that leaf does not describe\n"
               "particles and the tree is not built.\n", ThisTask, slots - 1);
        fflush(stdout);
        return 1;
    }
    return 0;
#endif
}

/* Link the members of every multi-particle leaf, once each leaf's traversal successor is known.
 *
 * The threading pass treats a leaf as the single particle its slot names, and writes that leaf's
 * successor onto it, exactly as it did before leaves could hold more than one particle.  So the
 * successor is read back off the head here BEFORE any link is written, and only then are the members
 * joined and the successor moved to the last of them.  Doing both in one pass would race: the thread
 * writing the head's link destroys the value the thread handling the tail still has to read.
 *
 * This must run before the tree is exported.  The export routine enumerates a leaf by following
 * these same links, so exporting an unlinked leaf would ship its first particle and silently leave
 * out the rest. */
extern "C" int gpu_leaf_chain_materialize(void)
{
#if TREE_LEAF_BUCKET_SIZE == 1
    return 0;
#else
    if(Numnodestree <= 0) {return 0;}
    if(!g_leaf_chain) {return 0;}
    const int nrec = g_leaf_chain_count;
    if(nrec <= 0) {return 0;}
    if(!g_sorted_idx) {printf("gpu_leaf_chain_materialize: sorted order gone\n"); return 1;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int slots = All.TreeParticleSlots;
    if(!soa || !soa->nextnode_aux || soa->nextnode_aux_size < slots) {
        printf("gpu_leaf_chain_materialize: the particle successor array is missing or too small\n");
        return 1;
    }
    struct LeafChainRecord *rec = g_leaf_chain;
    int *aux = soa->nextnode_aux;
    const int *sidx = g_sorted_idx;
    const int *stp  = g_slot_map_active ? g_slot_to_particle : NULL;
    const int  n_sorted = (g_sorted_npart >= 0 && g_sorted_npart <= g_npart_cap) ? g_sorted_npart : 0;
    const int  slot_lim = stp ? ((g_slot_cap < n_sorted) ? g_slot_cap : n_sorted) : n_sorted;

    int *ctr_dev = topo_counters_dev();
    if(!ctr_dev) {printf("gpu_leaf_chain_materialize: counter alloc failed\n"); return 1;}
    /* Pre-construct fence labels before submitting work so no std::string allocation can throw
     * after a kernel is enqueued. */
    std::string fence_label, rollback_label;
    try {
        fence_label.assign("leaf_chain_link");
        rollback_label.assign("leaf_chain_link_rollback");
    } catch(...) {
        printf("gpu_leaf_chain_materialize: fence label allocation failed\n");
        return 1;
    }
    Kokkos::DefaultExecutionSpace ex;
    if(topo_counters_zero(ex, TOPO_CTR_LEAF_BAD, 1) != 0) {
        topo_drain_or_abort(ex, rollback_label, "gpu_leaf_chain_materialize");
        printf("gpu_leaf_chain_materialize: counter zero failed\n");
        return 1;
    }
    int *bad = ctr_dev + TOPO_CTR_LEAF_BAD;

    try {
        /* 1. take each leaf's successor off its head, before anything overwrites it (in-order on ex);
         *    error sentinel is checked after topo_counters_get()'s fence below for the combined batch. */
        Kokkos::parallel_for("leaf_chain_capture", Kokkos::RangePolicy<>(ex, 0, nrec), KOKKOS_LAMBDA(int r) {
            const struct LeafChainRecord d = rec[r];
            if(d.count <= 0 || d.count > n_sorted || d.range_first < 0 || d.range_first > n_sorted - d.count) {
                Kokkos::atomic_fetch_max(bad, 1);
                return;
            }
            const int s = sidx[d.range_first];
            if(s < 0 || s >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); return;}
            const int p = stp ? stp[s] : s;
            if(p < 0 || p >= slots) {Kokkos::atomic_fetch_max(bad, 1); return;}
            rec[r].successor = aux[p];
        });

        /* 2. join the members, successor onto the last */
        if(leaf_members_run_flat()) {
            Kokkos::parallel_for("leaf_chain_link", Kokkos::RangePolicy<>(ex, 0, nrec), KOKKOS_LAMBDA(int r) {
                const struct LeafChainRecord d = rec[r];
                if(d.count <= 0 || d.count > n_sorted || d.range_first < 0 || d.range_first > n_sorted - d.count) {
                    Kokkos::atomic_fetch_max(bad, 1);
                    return;
                }
                for(int m = 0; m < d.count; m++) {
                    const int s = sidx[d.range_first + m];
                    if(s < 0 || s >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); continue;}
                    const int p = stp ? stp[s] : s;
                    if(p < 0 || p >= slots) {Kokkos::atomic_fetch_max(bad, 1); continue;}
                    if(m + 1 < d.count) {
                        const int sn = sidx[d.range_first + m + 1];
                        if(sn < 0 || sn >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); continue;}
                        const int pn = stp ? stp[sn] : sn;
                        if(pn < 0 || pn >= slots) {Kokkos::atomic_fetch_max(bad, 1); continue;}
                        aux[p] = pn;
                    } else {
                        aux[p] = d.successor;
                    }
                }
            });
        } else {
            Kokkos::TeamPolicy<> policy(ex, nrec, Kokkos::AUTO, 1);
            Kokkos::parallel_for("leaf_chain_link", policy,
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                    const struct LeafChainRecord d = rec[team.league_rank()];
                    if(d.count <= 0 || d.count > n_sorted || d.range_first < 0 || d.range_first > n_sorted - d.count) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {Kokkos::atomic_fetch_max(bad, 1);});
                        return;
                    }
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, d.count), [&](const int m) {
                        const int s = sidx[d.range_first + m];
                        if(s < 0 || s >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); return;}
                        const int p = stp ? stp[s] : s;
                        if(p < 0 || p >= slots) {Kokkos::atomic_fetch_max(bad, 1); return;}
                        if(m + 1 < d.count) {
                            const int sn = sidx[d.range_first + m + 1];
                            if(sn < 0 || sn >= slot_lim) {Kokkos::atomic_fetch_max(bad, 1); return;}
                            const int pn = stp ? stp[sn] : sn;
                            if(pn < 0 || pn >= slots) {Kokkos::atomic_fetch_max(bad, 1); return;}
                            aux[p] = pn;
                        } else {
                            aux[p] = d.successor;
                        }
                    });
                });
        }
    } catch(...) {
        topo_drain_or_abort(ex, rollback_label, "gpu_leaf_chain_materialize");
        return 1;
    }
    int fault = 0;
    if(topo_counters_get(ex, TOPO_CTR_LEAF_BAD, &fault, 1, fence_label, &rollback_label) != 0) {return 1;}
    if(gizmo_gpu_check_last_error("leaf_chain_link", nrec) != 0) {return 1;}

    if(fault) {
        printf("gpu_leaf_chain_materialize: rank %d recorded a leaf member outside the tree's particle\n"
               "slots (0..%d); the tree is not built.\n", ThisTask, slots - 1);
        fflush(stdout);
        return 1;
    }

    /* Keep g_leaf_chain alive through let_run_exchange() so the GPU LET packer can pre-aggregate
     * multi-particle leaf buckets directly from g_leaf_chain + g_sorted_idx without walking Nextnode[]
     * chains; released at the end of let_run_exchange() / force_treebuild() via
     * gpu_topology_build_release_leaf_chain() (and on teardown via gpu_topology_build_release()). */
    return 0;
#endif
}

extern "C" const struct LeafChainRecord *gpu_topology_build_leaf_chain(int *count_out, int *sorted_npart_out)
{
#if TREE_LEAF_BUCKET_SIZE > 1
    if(!g_leaf_chain || g_leaf_chain_count <= 0 || g_slot_map_active || !g_sorted_idx) {
        if(count_out) {*count_out = 0;}
        if(sorted_npart_out) {*sorted_npart_out = 0;}
        return NULL;
    }
    if(count_out) {*count_out = g_leaf_chain_count;}
    if(sorted_npart_out) {*sorted_npart_out = g_sorted_npart;}
    return g_leaf_chain;
#else
    if(count_out) {*count_out = 0;}
    if(sorted_npart_out) {*sorted_npart_out = 0;}
    return NULL;
#endif
}

extern "C" void gpu_topology_build_release_leaf_chain(void)
{
#if TREE_LEAF_BUCKET_SIZE > 1
    /* Keep the SharedSpace leaf-chain allocation resident across builds to avoid
     * per-build kokkos_malloc/kokkos_free unnested fences; consumers gate on
     * count > 0, and OOM/shutdown trim via gpu_topology_build_trim_leaf_chain_if_idle()
     * or gpu_topology_build_release(). */
    g_leaf_chain_count = 0;
#endif
}

extern "C" int gpu_topology_build_trim_leaf_chain_if_idle(void)
{
#if TREE_LEAF_BUCKET_SIZE > 1
    if(!g_leaf_chain_in_use && g_leaf_chain && g_leaf_chain_count == 0) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_leaf_chain);
        g_leaf_chain = NULL;
        g_leaf_chain_cap = 0;
        return 1;
    }
#endif
    return 0;
}

extern "C" int gpu_topology_build_had_multi_particle_leaves(void)
{
#if TREE_LEAF_BUCKET_SIZE > 1
    return (g_last_build_leaf_chain_count > 0) ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" void gpu_topology_build_release(void)
{
    if(g_sorted_idx)       {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_sorted_idx);       g_sorted_idx       = NULL;}
    if(g_particle_topleaf) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_particle_topleaf); g_particle_topleaf = NULL;}
    if(g_topleaf_start)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_topleaf_start);    g_topleaf_start    = NULL;}
    if(g_topleaf_count)    {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_topleaf_count);    g_topleaf_count    = NULL;}
    if(g_topleaf_count_dev || g_topleaf_cursor_dev || g_counters_dev || g_bfs_bounds_dev ||
       g_topo_rangesort_keys || g_topo_rangesort_vals || g_nominal_len_dev ||
       g_topo_bfs_wl_a || g_topo_bfs_wl_b) {Kokkos::fence("topo_build_release_device_scratch");}
    gizmo_gpu_free_device_unfenced(g_nominal_len_dev);
    g_nominal_len_dev = NULL;
    g_nominal_len_cap = 0;
    g_nominal_len_n   = 0;
    g_nominal_len_gen = -1;
    topo_free_device_pair_unfenced(g_topleaf_count_dev, g_topleaf_cursor_dev);
    g_topleaf_count_dev  = NULL;
    g_topleaf_cursor_dev = NULL;
    g_topleaf_dev_cap = 0;
    gizmo_gpu_free_device_unfenced(g_counters_dev); g_counters_dev = NULL;
    gizmo_gpu_free_device_unfenced(g_bfs_bounds_dev); g_bfs_bounds_dev = NULL;
    topo_free_device_pair_unfenced(g_topo_rangesort_keys, g_topo_rangesort_vals);
    g_topo_rangesort_keys = NULL;
    g_topo_rangesort_vals = NULL;
    g_topo_rangesort_retained_bytes = 0;
    topo_free_device_pair_unfenced(g_topo_bfs_wl_a, g_topo_bfs_wl_b);
    g_topo_bfs_wl_a = NULL;
    g_topo_bfs_wl_b = NULL;
    g_topo_bfs_retained_bytes = 0;
    gizmo_gpu_free_pinned_host(g_counters_host_pin); g_counters_host_pin = NULL;
    gizmo_gpu_free_pinned_host(g_bfs_bounds_host_pin); g_bfs_bounds_host_pin = NULL;
    if(g_slot_to_particle) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_slot_to_particle); g_slot_to_particle = NULL;}
    if(g_retained_slots)   {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_retained_slots);   g_retained_slots   = NULL;}
#if TREE_LEAF_BUCKET_SIZE > 1
    if(g_leaf_chain)       {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_leaf_chain);       g_leaf_chain       = NULL;}
    g_leaf_chain_count = 0;
    g_last_build_leaf_chain_count = 0;
    g_leaf_chain_cap = 0;
#endif
    g_slot_map_active = 0;
    g_slot_cap = 0;
    g_retained_cap = 0;
    g_retained_n = 0;
    g_prepared_npart = -1;
    g_topleaf_data_full_npart = -1;
    g_npart_cap = 0;
    g_topleaf_cap = 0;
    g_bfs_num_levels = 0;
}


