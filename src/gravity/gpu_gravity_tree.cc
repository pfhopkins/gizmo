/* gpu_gravity_tree.cc
 *
 * See gpu_gravity_tree.h for design notes.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <Kokkos_Core.hpp>

/* GPU All mirror precedes allvars.h so nvc++ sees `All` (=All_dev) for
 * eagerly-parsed templates referencing it. Matches density_gpu.cc include order. */
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/gizmo_fatal.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "gpu_gravity_tree.h"
#include "gpu_topology_finalize.h"   /* gizmo_gpu_prepare_shared_for_free */
#include "forcetree.h"   /* force_treebuild_generation() — SoA-drift stamp invalidation key */


static struct gpu_gravity_tree_soa_t soa_ = {0};
static int soa_capacity_ = 0;
static int soa_valid_    = 0;

/* SoA node-geometry drift-freshness stamp.  The SoA node centers/len are
 * drift-refreshed to a given Ti by gpu_force_drift_nodes; this stamp records
 * WHEN that last succeeded, so a consumer can certify the device geometry is
 * current WITHOUT relying on "the gravity walk probably ran earlier".
 * Keyed on both the target Ti and the treebuild generation
 * (a rebuild repopulates node geometry even at unchanged capacity).  -1 = not
 * certified.  Invalidated on realloc/free/rebuild. */
static integertime g_soa_drift_ti  = -1;
static long        g_soa_drift_gen = -1;

/* Second, independent way for the node geometry to be current at a time: the
 * tree was BUILT at that time. A build sets every node's Ti_current to
 * All.Ti_Current and refills the whole SoA mirror from those nodes, so a
 * just-built tree is current by construction -- but the build also bumps the
 * treebuild generation, which invalidates the sweep stamp above. Without this
 * record a freshly built, fully current tree reads as uncertified, and every
 * device consumer of node geometry declines on it.
 * Kept SEPARATE from the drift stamp rather than folded into it: the two are
 * written by unrelated subsystems and mean different things.  Gravity's own
 * routing is left reading the sweep stamp by this change -- that is scope, not
 * endorsement; those consumers have the same blind-key problem and are a
 * scheduled follow-up. -1 = no record. */
static integertime g_soa_born_ti  = -1;
static long        g_soa_born_gen = -1;

static void gpu_gravity_soa_invalidate_drift_stamp_(void) { g_soa_drift_ti = -1; g_soa_drift_gen = -1; }
static void gpu_gravity_soa_invalidate_born_stamp_(void)  { g_soa_born_ti  = -1; g_soa_born_gen  = -1; }

/* Retire BOTH currency records.  Public so tree teardown can close the window
 * the moment the node arrays go away, instead of leaving a positive record
 * standing until some later build happens to bump the generation. */
extern "C" void gpu_gravity_tree_invalidate_currency(void)
{
    gpu_gravity_soa_invalidate_drift_stamp_();
    gpu_gravity_soa_invalidate_born_stamp_();
}

static inline void gizmo_gpu_tree_soa_release(void *ptr)
{
    gizmo_gpu_prepare_shared_for_free(ptr);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ptr);
}

/* 256-byte aligned contiguous slab layout for all per-node SoA arrays (and a second
 * contiguous slab for the 4 foreign_leaf_* sidecars).  Driven from ONE single field list
 * so alloc_arrays_, free_arrays_, gpu_gravity_tree_grow_foreign, and exact byte sizing
 * can never drift out of sync, while collapsing ~30 separate hipMalloc/hipFree barriers
 * into at most 2.  nextnode_aux stays borrowed outside the slab. */
static inline int soa_slab_add_field_(size_t *off_inout, size_t count, size_t elem_bytes,
                                      unsigned char *base, void **ptr_out)
{
    constexpr size_t kAlign = 256;
    size_t off = *off_inout;
    const size_t rem = off & (kAlign - 1);
    if(rem) {
        const size_t pad = kAlign - rem;
        if(off > SIZE_MAX - pad) {return 0;}
        off += pad;
    }
    if(elem_bytes > 0 && count > (SIZE_MAX - off) / elem_bytes) {return 0;}
    const size_t nbytes = count * elem_bytes;
    if(ptr_out) {*ptr_out = (base && nbytes > 0) ? (void *)(base + off) : NULL;}
    *off_inout = off + nbytes;
    return 1;
}

static int soa_layout_node_slab_(struct gpu_gravity_tree_soa_t *dst, int n,
                                 unsigned char *base, size_t *total_bytes_out)
{
    if(n <= 0) {
        if(total_bytes_out) {*total_bytes_out = 0;}
        return 0;
    }
    const size_t nn = (size_t) n;
    size_t off = 0;
#define BIND_NODE_FIELD(field, count_expr) \
    do { \
        void *p_tmp = NULL; \
        if(!soa_slab_add_field_(&off, (size_t)(count_expr), sizeof(*dst->field), base, dst ? &p_tmp : NULL)) {return 0;} \
        if(dst) {dst->field = (decltype(dst->field)) p_tmp;} \
    } while(0)
    BIND_NODE_FIELD(center,   nn);
    BIND_NODE_FIELD(len,      nn);
    BIND_NODE_FIELD(s,        nn);
    BIND_NODE_FIELD(mass,     nn);
    BIND_NODE_FIELD(sibling,  nn);
    BIND_NODE_FIELD(nextnode, nn);
    BIND_NODE_FIELD(father,   nn);
    BIND_NODE_FIELD(bitflags, nn);
    BIND_NODE_FIELD(maxsoft,  nn);
    BIND_NODE_FIELD(N_part,   nn);
    if(nn > SIZE_MAX / 8ULL) {return 0;}
    BIND_NODE_FIELD(suns_backup, nn * 8ULL);
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    BIND_NODE_FIELD(gasmass, nn);
#endif
#ifdef RT_USE_GRAVTREE
    if(nn > SIZE_MAX / (size_t) N_RT_FREQ_BINS) {return 0;}
    BIND_NODE_FIELD(stellar_lum, nn * (size_t) N_RT_FREQ_BINS);
#ifdef CHIMES_STELLAR_FLUXES
    if(nn > SIZE_MAX / (size_t) CHIMES_LOCAL_UV_NBINS) {return 0;}
    BIND_NODE_FIELD(chimes_stellar_lum_G0,  nn * (size_t) CHIMES_LOCAL_UV_NBINS);
    BIND_NODE_FIELD(chimes_stellar_lum_ion, nn * (size_t) CHIMES_LOCAL_UV_NBINS);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    BIND_NODE_FIELD(rt_source_lum_s,  nn);
    BIND_NODE_FIELD(rt_source_lum_vs, nn);
#endif
#ifdef SINK_PHOTONMOMENTUM
    BIND_NODE_FIELD(sink_lum,      nn);
    BIND_NODE_FIELD(sink_lum_grad, nn);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    BIND_NODE_FIELD(cr_injection, nn);
#endif
#ifdef SINK_CALC_DISTANCES
    BIND_NODE_FIELD(sink_mass, nn);
    BIND_NODE_FIELD(sink_pos,  nn);
#if defined(SINK_NODE_MOTION_TRACKED)
    BIND_NODE_FIELD(sink_vel, nn);
#endif
#if defined(SPECIAL_POINT_MOTION)
    BIND_NODE_FIELD(sink_acc, nn);
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    BIND_NODE_FIELD(N_SINK, nn);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    BIND_NODE_FIELD(MaxFeedbackVel, nn);
#endif
#endif
    BIND_NODE_FIELD(node_vs, nn);
    BIND_NODE_FIELD(hmax,    nn);
    BIND_NODE_FIELD(vmax,    nn);
    BIND_NODE_FIELD(divVmax, nn);
    BIND_NODE_FIELD(node_ti, nn);
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    if(nn > SIZE_MAX / 6ULL) {return 0;}
    BIND_NODE_FIELD(tidal_tensorps, nn * 6ULL);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    BIND_NODE_FIELD(mass_dm, nn);
    BIND_NODE_FIELD(s_dm,    nn);
    BIND_NODE_FIELD(vs_dm,   nn);
#endif
#undef BIND_NODE_FIELD
    if(total_bytes_out) {*total_bytes_out = off;}
    return 1;
}

static int soa_layout_foreign_slab_(struct gpu_gravity_tree_soa_t *dst, int foreign_cap,
                                    unsigned char *base, size_t *total_bytes_out)
{
    if(foreign_cap <= 0) {
        if(dst) {
            dst->foreign_leaf_tag  = NULL;
            dst->foreign_leaf_type = NULL;
            dst->foreign_leaf_zeta = NULL;
            dst->foreign_leaf_soft = NULL;
            dst->foreign_leaf_cap  = 0;
        }
        if(total_bytes_out) {*total_bytes_out = 0;}
        return 1;
    }
    const size_t nf = (size_t) foreign_cap;
    size_t off = 0;
#define BIND_FOR_FIELD(field) \
    do { \
        void *p_tmp = NULL; \
        if(!soa_slab_add_field_(&off, nf, sizeof(*dst->field), base, dst ? &p_tmp : NULL)) {return 0;} \
        if(dst) {dst->field = (decltype(dst->field)) p_tmp;} \
    } while(0)
    BIND_FOR_FIELD(foreign_leaf_tag);
    BIND_FOR_FIELD(foreign_leaf_type);
    BIND_FOR_FIELD(foreign_leaf_zeta);
    BIND_FOR_FIELD(foreign_leaf_soft);
#undef BIND_FOR_FIELD
    if(dst) {dst->foreign_leaf_cap = foreign_cap;}
    if(total_bytes_out) {*total_bytes_out = off;}
    return 1;
}

static void free_arrays_(bool invalidate_stamps = true)
{
    /* SSOT: freeing the live SoA buffer invalidates BOTH currency records —
     * covers every live free_arrays_ caller (acquire realloc, release,
     * gpu_nextnode_backup_suns, grow_foreign success).  grow_foreign rollback
     * paths pass invalidate_stamps=false when dropping an uncommitted new_soa
     * so the untouched old_soa keeps its valid drift/born currency stamps. */
    if(invalidate_stamps)
    {
        gpu_gravity_soa_invalidate_drift_stamp_();
        gpu_gravity_soa_invalidate_born_stamp_();
    }
    /* Free at most 2 contiguous slabs behind a single host-prefetch sync,
     * preserving the borrowed nextnode_aux alias untouched. */
    void *to_free[2];
    int n_free = 0;
    int any_prefetched = 0;
    if(soa_.node_slab) {
        any_prefetched |= gizmo_gpu_prepare_shared_for_free_async(soa_.node_slab);
        to_free[n_free++] = soa_.node_slab;
    }
    if(soa_.foreign_slab) {
        any_prefetched |= gizmo_gpu_prepare_shared_for_free_async(soa_.foreign_slab);
        to_free[n_free++] = soa_.foreign_slab;
    }
    if(any_prefetched) {gizmo_gpu_prepare_shared_for_free_sync();}
    for(int k = 0; k < n_free; k++) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(to_free[k]);}

    int *const saved_aux = soa_.nextnode_aux;
    const int saved_aux_size = soa_.nextnode_aux_size;
    memset(&soa_, 0, sizeof(soa_));
    soa_.nextnode_aux      = saved_aux;
    soa_.nextnode_aux_size = saved_aux_size;
}

/* Exhaustion is reported by returning NULL, which is what the failure branches
 * below -- returning 0 so the caller can request a controlled stop -- and the
 * transactional rollback in gpu_gravity_tree_grow_foreign are written against.
 * Kept local rather than delegating to the shared helper: this TU does not
 * include proto.h, and a GPU TU should not take that dependency for one call. */
/* Which side the tree mirror belongs to. 0 none / 1 host / 2 device, the same three values the
 * particle-storage knob uses.
 *
 * This mirror is the DEVICE's copy of the tree -- it exists because the device walk needs a layout
 * it can read, and the walk reads nothing else; the AoS is the host's structure and no device code
 * touches it. Left unhinted, though, a managed buffer settles where it is FIRST TOUCHED, and the
 * host builds the tree, so the device then chases pointers through it a page at a time across the
 * fabric. That is not a neutral default, it is a host-resident default for a device-only reader.
 *
 * It is a knob rather than a constant because the answer moves as the rest of the corridor moves:
 * the moment refresh and the node drift sweep are already device kernels writing this mirror, and
 * more is going the same way, while the build and the lazy per-node repair still write it from the
 * host. ⛔ The default below is TODAY'S BEHAVIOUR, and it is a placeholder, not a verdict -- no arm
 * has yet priced the alternative, and the first one that does should move it. */
#define GRAV_TREE_PLACEMENT_NONE   0
#define GRAV_TREE_PLACEMENT_HOST   1
#define GRAV_TREE_PLACEMENT_DEVICE 2
#ifndef GPU_TREE_STORAGE_PLACEMENT
#define GPU_TREE_STORAGE_PLACEMENT GRAV_TREE_PLACEMENT_NONE
#endif

static void *tree_soa_alloc(size_t bytes)
{
    /* The mirror is about half the shared-space bytes a tree build releases, so it takes
     * the same treatment as the node arrays: its length is recorded here and used to
     * migrate it home before it is released, and allocation routes through
     * gizmo_gpu_alloc_shared (via gpu_tree_alloc_bytes) so idle staging-pool memory is
     * reclaimed on OOM. */
    void *ptr = gpu_tree_alloc_bytes(bytes, "gravity_tree_soa");
    if(!ptr) {return NULL;}
    /* before anything touches it, so the first write already lands where the policy wants */
    gizmo_gpu_place_shared(ptr, bytes, GPU_TREE_STORAGE_PLACEMENT, "Gravity tree mirror");
    return ptr;
}

static int alloc_arrays_(int n, int quiet = 0)
{
#define SOA_ALLOC_FAIL(fmt, arg) do { if(!quiet) {printf(fmt, arg);} return 0; } while(0)
    size_t node_bytes = 0, foreign_bytes = 0;
    const int fcap = (AllocatedForeignNodes > 0) ? AllocatedForeignNodes : 0;
    if(!soa_layout_node_slab_(NULL, n, NULL, &node_bytes)
       || !soa_layout_foreign_slab_(NULL, fcap, NULL, &foreign_bytes)) {
        SOA_ALLOC_FAIL("gpu_gravity_tree: slab byte layout overflow for %d nodes\n", n);
    }
    void *nslab = tree_soa_alloc(node_bytes);
    if(!nslab) {
        SOA_ALLOC_FAIL("gpu_gravity_tree: node slab alloc failed for %d nodes\n", n);
    }
    void *fslab = NULL;
    if(fcap > 0) {
        fslab = tree_soa_alloc(foreign_bytes);
        if(!fslab) {
            gizmo_gpu_prepare_shared_for_free(nslab);
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(nslab);
            SOA_ALLOC_FAIL("gpu_gravity_tree: foreign_leaf sidecar slab alloc failed (%d)\n", fcap);
        }
    }
    soa_.node_slab          = nslab;
    soa_.node_slab_bytes    = node_bytes;
    soa_.foreign_slab       = fslab;
    soa_.foreign_slab_bytes = foreign_bytes;
    (void) soa_layout_node_slab_(&soa_, n, (unsigned char *) nslab, NULL);
    (void) soa_layout_foreign_slab_(&soa_, fcap, (unsigned char *) fslab, NULL);
#undef SOA_ALLOC_FAIL
    return 1;
}

extern "C" size_t gpu_gravity_tree_slab_bytes_for(int n, int foreign_cap)
{
    size_t nb = 0, fb = 0;
    if(!soa_layout_node_slab_(NULL, n, NULL, &nb)
       || !soa_layout_foreign_slab_(NULL, foreign_cap, NULL, &fb)
       || nb > SIZE_MAX - fb) {
        return SIZE_MAX;
    }
    return nb + fb;
}

/* Bytes this mirror needs per tree node, for the startup memory projection, which has to run
 * before any tree exists.  Only the fields present in EVERY build are counted, so the answer is
 * a deliberate under-estimate and the projection it feeds reports trouble only when the run
 * cannot fit whatever a configuration adds on top of them.  Kept next to alloc_arrays_ so the
 * two are read and edited together. */
extern "C" size_t gpu_gravity_tree_bytes_per_node(void)
{
    return sizeof(Vec3<MyFloat>)                 /* center   */
         + sizeof(MyFloat)                       /* len      */
         + sizeof(Vec3<MyGravFloat>)             /* s        */
         + sizeof(MyGravFloat)                   /* mass     */
         + 3 * sizeof(int)                       /* sibling, nextnode, father */
         + sizeof(unsigned int)                  /* bitflags */
         + sizeof(MyGravFloat)                   /* maxsoft  */
         + sizeof(long)                          /* N_part   */
         + 8 * sizeof(int)                       /* suns_backup */
         + sizeof(Vec3<MyGravFloat>)             /* node_vs  */
         + 3 * sizeof(MyGravFloat)               /* hmax, vmax, divVmax */
         + sizeof(integertime);                  /* node_ti  */
}

/* seed_node_ / seed_dirty_ / dirty_[] / mark_dirty / dirty_count_
 * are all gone.  The GPU build pipeline (gpu_nextnode_backup_suns ->
 * gpu_topology_emit_bfs -> gpu_topology_finalize_father ->
 * gpu_topology_finalize_sibling -> gpu_moment_refresh ->
 * gpu_nextnode_thread) populates the SoA end-to-end inside kernels; the GPU
 * drift kernel (gpu_force_drift_nodes in gpu_force_drift.cc) writes both
 * UVM AoS and SoA mirrors in one pass.  No host-side AoS->SoA reseed path
 * remains.  acquire() is now a pure capacity-grow / pointer-grab. */

extern "C" void gpu_gravity_tree_acquire(int min_nodes,
                                          struct NODE    * /*Nodes_host*/,
                                          struct extNODE * /*Extnodes_host*/)
{
    if(min_nodes <= 0) {min_nodes = 1;}

    /* Extend SoA capacity to cover the foreign-node storage that currently exists,
     * [MaxNodes, MaxNodes+AllocatedForeignNodes).  The foreign node in slot `slot`
     * has absolute index TreeNodeIndexBase + MaxNodes + slot, so its SoA index is
     * MaxNodes + slot (written by gpu_mirror_publish_imported_batch).  That is the storage force_treeallocate reserved, until the
     * exchange counts an import larger than it and gpu_gravity_tree_grow_foreign extends
     * the mirror -- deliberately NOT the index ceiling MaxForeignNodes, which every rank
     * shares and which would reserve the whole run the worst rank's import. */
    if(AllocatedForeignNodes > 0) {
        min_nodes += AllocatedForeignNodes;
    }

    if(soa_capacity_ >= min_nodes && soa_.center && soa_.foreign_leaf_cap >= AllocatedForeignNodes) {
        soa_valid_ = 1;
        return;   /* fast path: capacity already sufficient */
    }

    /* Capacity grew (or first call): allocate.  No seeding -- the build
     * pipeline will populate.  soa_valid_ stays 1 because callers downstream
     * of the build kernels expect a populated SoA; the kernels write before
     * any reader. */
    free_arrays_();   /* invalidates the drift stamp (SSOT inside free_arrays_) */
    /* Soft bad-stop, drained at the next poll.  Release what the failed attempt did allocate
     * rather than carrying it: an empty mirror is what the rest of this file reads as "nothing
     * here yet", so soa() gives NULL to the callers that check it and the foreign-grow path
     * takes its first-allocation branch instead of mistaking a stale pointer for a live mirror. */
    if(!alloc_arrays_(min_nodes)) {endrun(913101); free_arrays_(); soa_capacity_ = 0; soa_valid_ = 0; return;}
    soa_capacity_ = min_nodes;
    soa_valid_    = 1;
}

/* Extend the mirror to `min_nodes` slots WITHOUT losing what it already holds.
 *
 * acquire() above may throw the mirror away and reallocate, because it only ever runs before
 * the build kernels repopulate it.  This one runs after them: the local tree is finished and
 * lives in these arrays, and all that is being added is room for the foreign nodes about to be
 * installed.  So the existing contents are copied across.
 *
 * Transactional: the live arrays are replaced only once the new set is fully allocated and
 * copied.  If allocation fails the old set is still installed and intact, and the caller gets a
 * failure to report -- never a half-swapped mirror or a freed pointer.
 *
 * The field list below mirrors alloc_arrays_ entry for entry, including the #ifdef guards; the
 * two are kept adjacent so they can be read side by side.  Only the prefix already in use is
 * copied -- the foreign range is written by the install that follows (gpu_mirror_publish_imported_batch).
 * Returns 1 on success, 0 on failure. */
extern "C" int gpu_gravity_tree_grow_foreign(int min_nodes, int keep_nodes, int quiet)
{
    /* Enough node slots is not enough on its own: the sidecar mirror is sized separately, from
     * AllocatedForeignNodes, so it has to be checked on its own terms or a grow that only widened
     * the foreign range would leave the install's mirror copy silently dropping leaf identities. */
    if(min_nodes <= soa_capacity_ && soa_.center
       && soa_.foreign_leaf_cap >= AllocatedForeignNodes) {soa_valid_ = 1; return 1;}   /* already large enough */
    if(!soa_.center)
    {
        /* Nothing has been allocated yet, so there is nothing to preserve and this is simply the
         * first allocation.  Reached when the build pipeline had no nodes to seed. */
        if(!alloc_arrays_(min_nodes, quiet)) {return 0;}
        soa_capacity_ = min_nodes;
        soa_valid_    = 1;
        return 1;
    }

    const struct gpu_gravity_tree_soa_t old_soa = soa_;
    int n_old = (soa_capacity_ < min_nodes) ? soa_capacity_ : min_nodes;
    if(keep_nodes >= 0 && keep_nodes < n_old) {n_old = keep_nodes;}

    /* Hand alloc_arrays_ a BLANK set to fill.  It returns at the first field it cannot allocate,
     * leaving every later field as it found it -- so if it were given the live set, the rollback
     * below would free the arrays the tree is still using and then reinstall those freed pointers.
     * Starting blank means the rollback can only ever free what this call itself allocated.
     * The Nextnode alias is not owned here and is carried across untouched. */
    {
        struct gpu_gravity_tree_soa_t blank = {0};
        blank.nextnode_aux      = soa_.nextnode_aux;
        blank.nextnode_aux_size = soa_.nextnode_aux_size;
        soa_ = blank;
    }
    if(!alloc_arrays_(min_nodes, quiet))
    {
        free_arrays_(/*invalidate_stamps=*/false); /* drop the partially-allocated new set, and only that */
        soa_ = old_soa;                            /* the tree's mirror is untouched and still current */
        return 0;
    }
    const struct gpu_gravity_tree_soa_t new_soa = soa_;

    /* Pre-construct fence labels before submitting async D2D copies so no std::string
     * allocation can throw after work has been enqueued on grow_exec. */
    std::string fence_label, rollback_label;
    try {
        fence_label.assign("gpu_gravity_tree_grow_foreign");
        rollback_label.assign("gpu_gravity_tree_grow_foreign_rollback");
    } catch(...) {
        soa_ = new_soa;
        free_arrays_(/*invalidate_stamps=*/false);
        soa_ = old_soa;
        return 0;
    }

    /* Async device-to-device copy over HBM/SharedSpace so grow_foreign runs at GPU
     * memory bandwidth instead of serial CPU XGMI memcpy, with one fence before freeing old_soa.
     * Any copy/fence exception rolls back cleanly to old_soa so callers reach the collective
     * grow-status reduction; a failed recovery fence exits fail-fast per gizmo_fatal.h. */
    Kokkos::DefaultExecutionSpace grow_exec;
    int copy_ok = 1;
    try {
    auto copy_soa_bytes = [&](void *dst_p, const void *src_p, size_t nbytes) {
        if(!dst_p || !src_p || nbytes == 0) {return;}
        Kokkos::View<char *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dv((char *) dst_p, nbytes);
        Kokkos::View<const char *, GIZMO_KOKKOS_SHARED_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> sv((const char *) src_p, nbytes);
        Kokkos::deep_copy(grow_exec, dv, sv);
    };
#define GIZMO_SOA_COPY(field, count) \
    do { if(new_soa.field && old_soa.field && (count) > 0) {copy_soa_bytes(new_soa.field, old_soa.field, (size_t)(count) * sizeof(*new_soa.field));} } while(0)
    GIZMO_SOA_COPY(center,   n_old);
    GIZMO_SOA_COPY(len,      n_old);
    GIZMO_SOA_COPY(s,        n_old);
    GIZMO_SOA_COPY(mass,     n_old);
    GIZMO_SOA_COPY(sibling,  n_old);
    GIZMO_SOA_COPY(nextnode, n_old);
    GIZMO_SOA_COPY(father,   n_old);
    GIZMO_SOA_COPY(bitflags, n_old);
    GIZMO_SOA_COPY(maxsoft,  n_old);
    GIZMO_SOA_COPY(N_part,   n_old);
    GIZMO_SOA_COPY(suns_backup, (long)((MaxNodes < n_old) ? MaxNodes : n_old) * 8);
    /* foreign_leaf_* are deliberately NOT copied: they describe the previous import, which the
     * scatter overwrites for every slot it installs. */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    GIZMO_SOA_COPY(gasmass, n_old);
#endif
#ifdef RT_USE_GRAVTREE
    GIZMO_SOA_COPY(stellar_lum, (long) n_old * N_RT_FREQ_BINS);
#ifdef CHIMES_STELLAR_FLUXES
    GIZMO_SOA_COPY(chimes_stellar_lum_G0,  (long) n_old * CHIMES_LOCAL_UV_NBINS);
    GIZMO_SOA_COPY(chimes_stellar_lum_ion, (long) n_old * CHIMES_LOCAL_UV_NBINS);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    GIZMO_SOA_COPY(rt_source_lum_s,  n_old);
    GIZMO_SOA_COPY(rt_source_lum_vs, n_old);
#endif
#ifdef SINK_PHOTONMOMENTUM
    GIZMO_SOA_COPY(sink_lum,      n_old);
    GIZMO_SOA_COPY(sink_lum_grad, n_old);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    GIZMO_SOA_COPY(cr_injection, n_old);
#endif
#ifdef SINK_CALC_DISTANCES
    GIZMO_SOA_COPY(sink_mass, n_old);
    GIZMO_SOA_COPY(sink_pos,  n_old);
#if defined(SINK_NODE_MOTION_TRACKED)
    GIZMO_SOA_COPY(sink_vel, n_old);
#endif
#if defined(SPECIAL_POINT_MOTION)
    GIZMO_SOA_COPY(sink_acc, n_old);
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    GIZMO_SOA_COPY(N_SINK, n_old);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    GIZMO_SOA_COPY(MaxFeedbackVel, n_old);
#endif
#endif
    GIZMO_SOA_COPY(node_vs, n_old);
    GIZMO_SOA_COPY(hmax,    n_old);
    GIZMO_SOA_COPY(vmax,    n_old);
    GIZMO_SOA_COPY(divVmax, n_old);
    GIZMO_SOA_COPY(node_ti, n_old);   /* MUST pair with len across a grow: uninitialised
                                         garbage >= ti_now silently disables widening */
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    GIZMO_SOA_COPY(tidal_tensorps, (long) n_old * 6);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    GIZMO_SOA_COPY(mass_dm, n_old);
    GIZMO_SOA_COPY(s_dm,    n_old);
    GIZMO_SOA_COPY(vs_dm,   n_old);
#endif
#undef GIZMO_SOA_COPY

    /* Fence async D2D copies before releasing old_soa buffers. */
    grow_exec.fence(fence_label);
    } catch(const std::exception &e) {
        if(!quiet) {printf("gpu_gravity_tree_grow_foreign: D2D copy/fence failed: %s\n", e.what());}
        copy_ok = 0;
    } catch(...) {
        if(!quiet) {printf("gpu_gravity_tree_grow_foreign: D2D copy/fence failed (unknown exception)\n");}
        copy_ok = 0;
    }
    if(!copy_ok)
    {
        try {
            grow_exec.fence(rollback_label);
        } catch(const std::exception &e) {
            char msg[256];
            snprintf(msg, sizeof(msg), "gpu_gravity_tree_grow_foreign rollback fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009004, msg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "gpu_gravity_tree_grow_foreign rollback fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        soa_ = new_soa;
        free_arrays_(/*invalidate_stamps=*/false);
        soa_ = old_soa;
        return 0;
    }

    soa_ = old_soa;    /* release the superseded set through the one function that knows it */
    free_arrays_();
    soa_ = new_soa;
    soa_capacity_ = min_nodes;
    soa_valid_    = 1;
    return 1;
}

extern "C" void gpu_gravity_tree_release(void)
{
    free_arrays_();   /* invalidates the drift stamp (SSOT inside free_arrays_) */
    soa_capacity_ = 0;
    soa_valid_    = 0;
    gpu_force_drift_release();
    gpu_moment_refresh_release();
    gpu_gravtree_tables_release();
}

extern "C" void gpu_gravity_tree_retire(void)
{
    gpu_gravity_soa_invalidate_drift_stamp_();
    gpu_gravity_soa_invalidate_born_stamp_();
    soa_valid_  = 0;
    soa_.nnodes = 0;
}

/* Record node geometry drifted to `ti` (snapshot current treebuild gen). Set by
 * the drift sweep's success path; read by the read-only certification query
 * below, which is its only consumer. */
extern "C" void gpu_gravity_soa_mark_drift_certified(integertime ti)
{
    g_soa_drift_ti  = ti;
    g_soa_drift_gen = force_treebuild_generation();
}

/* Record that this tree was built current at `ti`. Sole writer of the born
 * record; called by force_treebuild after the mirror and the foreign range are
 * finalized and after the generation has been bumped, so it captures the
 * generation a consumer will compare against. */
extern "C" void gpu_gravity_tree_mark_born_current(integertime ti)
{
    g_soa_born_ti  = ti;
    g_soa_born_gen = force_treebuild_generation();
    /* The build rewrote both representations, so nothing is outstanding and the
       slot->index mapping has changed: retire the epoch rather than carry claims
       that now name different nodes. ⛔ It must NOT schedule a sweep -- the build
       has already certified itself, and forcing one here would put O(Nnodes) work
       immediately after every build, in the treebuild+1 regime that carries most
       of the sweep cost in the first place. */
    gpu_node_dirty_begin_epoch();
}

/* Is the device-visible node geometry current at `ti`? True if the drift sweep
 * certified it, OR if the tree was built current at `ti`. Two ways to satisfy
 * ONE question, so consumers ask about the geometry rather than about who
 * happened to touch it. Both keyed on the treebuild generation, so a rebuild
 * retires either answer.
 * A record is only meaningful while the mirror it describes exists, so the
 * mirror's validity is part of the answer rather than a separate obligation
 * left to each caller -- a predicate that can say `current` about a released
 * SoA is one mistake away from a device walk over freed geometry. */
extern "C" int gpu_gravity_tree_nodes_current_at(integertime ti)
{
    if(!soa_valid_ || !soa_.center || !soa_.len || !soa_.sibling || !soa_.nextnode ||
       !soa_.bitflags || !soa_.nextnode_aux) {return 0;}
    const long gen = force_treebuild_generation();
    if(g_soa_born_ti  == ti && g_soa_born_gen  == gen) {return 1;}
    if(g_soa_drift_ti == ti && g_soa_drift_gen == gen) {return 1;}
    return 0;
}

extern "C" void gpu_gravity_tree_alias_nextnode(int *Nextnode_host, int n)
{
    /* Alias soa->nextnode_aux to the SharedSpace Nextnode[] owned
     * by force_treeallocate.  No separate buffer, no per-walk memcpy.  Called
     * once per (allocate / free) cycle from forcetree.cc. */
    soa_.nextnode_aux      = Nextnode_host;
    soa_.nextnode_aux_size = n;
}

extern "C" struct gpu_gravity_tree_soa_t *gpu_gravity_tree_soa(void) {return soa_valid_ ? &soa_ : NULL;}
extern "C" int gpu_gravity_tree_capacity(void)                       {return soa_capacity_;}
extern "C" int gpu_gravity_tree_foreign_leaf_cap(void)               {return soa_.foreign_leaf_cap;}
extern "C" int gpu_gravity_tree_valid(void)                          {return soa_valid_;}
extern "C" int gpu_gravity_tree_mirror_slot(int no)
{
    const int k = no - All.TreeNodeIndexBase;
    return (k >= 0 && k < soa_capacity_) ? k : -1;
}

/* Snapshot Nodes_base[k].u.suns[0..7] for k in [0..n) into the
 * SoA's suns_backup buffer.  Called from force_treebuild_single right
 * before force_update_node_recursive overwrites the union with the d struct.
 * If the SoA hasn't been allocated yet (first acquire after a fresh
 * allocation), set up minimal scaffolding so the buffer exists.  Otherwise
 * just refresh the contents from current AoS. */
extern "C" void gpu_nextnode_backup_suns(int n)
{
    if(n <= 0) {return;}
    GIZMO_GPU_ENSURE_ALL_FRESH();

    /* Allocate at MaxNodes+1 (full-tree capacity), not just n (=Numnodestree).
     * If we only allocated at n, the subsequent gpu_gravity_tree_acquire(MaxNodes+1)
     * inside gpu_nextnode_thread would see soa_capacity_ < MaxNodes+1, call
     * free_arrays_(), and destroy the suns_backup we store below — corrupting
     * the nextnode kernel's input on the first treebuild. */
    int local_cap = (MaxNodes > 0) ? MaxNodes + 1 : n;
    int cap = local_cap;
    /* Include whatever foreign-node storage exists: what force_treeallocate reserved.  An import
     * larger than that is counted, and the mirror extended to fit it, only once the tree is built. */
    if(AllocatedForeignNodes > 0) {cap += AllocatedForeignNodes;}
    if(soa_capacity_ < cap || !soa_.suns_backup || soa_.foreign_leaf_cap < AllocatedForeignNodes) {
        free_arrays_();
        int ok = alloc_arrays_(cap, /*quiet=*/(AllocatedForeignNodes > 0) ? 1 : 0);
        if(!ok && AllocatedForeignNodes > 0) {
            /* Optional pre-reserved foreign slots must never turn a clean build into a
             * controlled stop: drop to local-only mirror now and let let_exchange grow on demand. */
            AllocatedForeignNodes = 0;
            cap = local_cap;
            ok = alloc_arrays_(cap, 0);
        }
        if(!ok) {endrun(913401); soa_capacity_ = 0; soa_valid_ = 0; return;}  /* soft bad-stop: leave SoA invalid before the suns_backup seed reads NULL; drains at next poll */
        soa_capacity_ = cap;
    }
    soa_valid_ = 1;   /* SoA is populated end-to-end by the build kernels;
                       * no AoS-seed needed.  Keep valid so acquire() fast-paths. */
    /* Seed the topnode range (centers / lengths / suns_backup)
     * directly from UVM AoS into the SoA.  Nodes_base / Extnodes_base are
     * SharedSpace; read/write happens inside the lambda.  emit_bfs
     * reads soa->center / soa->len for the topnode range to compute new
     * child centers — without this seed it would read garbage. */
    struct NODE             *Nodes_uvm   = Nodes_base;
    int                     *suns_soa    = soa_.suns_backup;
    Vec3<MyFloat>           *center_soa  = soa_.center;
    MyFloat                 *len_soa     = soa_.len;
    /* node_ti pairs with len wherever len is written, and this seeder is the
       fourth such site -- emit_bfs stamps only the nodes it emits, so without this
       the topnode range carries garbage node_ti through the first post-build walks
       and the widening reads a time that was never written. */
    integertime             *ti_soa      = soa_.node_ti;
    Kokkos::parallel_for("seed_topnode_geom", n, KOKKOS_LAMBDA(int k) {
        for(int j = 0; j < 8; j++) {
            suns_soa[(long)k * 8 + j] = Nodes_uvm[k].u.suns[j];
        }
        center_soa[k] = Nodes_uvm[k].center;
        len_soa[k]    = Nodes_uvm[k].len;
        if(ti_soa) {ti_soa[k] = Nodes_uvm[k].Ti_current;}
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("seed_topnode_geom", n);
}


/* ============================================================================
 * THE NODE DIRTY SET — see gpu_gravity_tree.h for why this shape and not a byte
 * array.  HOST ONLY: force_drift_node claims, from the threaded walks (each node
 * under its own lock, so threads drifting different nodes claim at once) and from
 * serial callers, and gpu_node_dirty_bring_gravity_current answers, between
 * phases.  No kernel reads any of it, so its pages stay on the host.  The claim is
 * a relaxed atomic rather than a plain store because several threads claim at once.
 * ========================================================================== */
static unsigned int *nd_seen_   = NULL;   /* [cap] generation stamps, never cleared */
static int          *nd_list_   = NULL;   /* [cap] compacted node indices */
static int           nd_cap_    = 0;
static int           nd_count_  = 0;      /* append cursor into nd_list_ */
static unsigned int  nd_gen_    = 0;      /* stamps equal to this are claimed in the current epoch */
static int           nd_unsafe_ = 0;      /* sticky for the epoch: out of range, overflow, or no storage */
static long long     nd_unsafe_events_ = 0;   /* how often the fail-safe fired, run-total */

static inline void nd_mark_unsafe_(void)
{
    __atomic_store_n(&nd_unsafe_, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&nd_unsafe_events_, 1, __ATOMIC_RELAXED);
}
static inline int nd_is_unsafe_(void) {return __atomic_load_n(&nd_unsafe_, __ATOMIC_RELAXED);}

static inline void nd_release_storage_(void)
{
    if(nd_seen_) {gizmo_gpu_tree_soa_release(nd_seen_); nd_seen_ = NULL;}
    if(nd_list_) {gizmo_gpu_tree_soa_release(nd_list_); nd_list_ = NULL;}
    nd_cap_ = 0;
}

/* Size to the LIVE installed range, and rebuild if it moved. Growing loses the
   epoch on purpose: the slot->index mapping itself changed, so held claims would
   describe different nodes. */
static int nd_ensure_(void)
{
    /* The answer writes the SoA, so the set can only be as large as the mirror it
       repairs: clamp to the ALLOCATION, not to the index range. Anything outside
       takes the fail-safe and the caller sweeps. */
    int cap = MaxNodes + AllocatedForeignNodes;
    const int soa_cap = gpu_gravity_tree_capacity();
    if(soa_cap > 0 && soa_cap < cap) {cap = soa_cap;}
    if(cap <= 0) {return 1;}
    if(cap != nd_cap_) {
        nd_release_storage_();
        nd_seen_ = (unsigned int *) tree_soa_alloc((size_t) cap * sizeof(unsigned int));
        nd_list_ = (int *)          tree_soa_alloc((size_t) cap * sizeof(int));
        if(!nd_seen_ || !nd_list_) {nd_release_storage_(); return 1;}
        for(int k = 0; k < cap; k++) {nd_seen_[k] = 0u;}
        nd_cap_ = cap; nd_gen_ = 0; nd_count_ = 0;
    }
    return 0;
}

/* Open a fresh epoch, discarding whatever the last one held.  Every caller has just made the
 * claims moot: the full-refresh sweep and the answer have brought them current, and a build
 * has rewritten both representations. */
void gpu_node_dirty_begin_epoch(void)
{
    if(nd_ensure_() != 0) {nd_mark_unsafe_(); return;}
    /* Zero is the never-claimed value, so a wrap must skip it AND clear, or a slot
       still holding the old maximum would read as claimed and its node would go
       unrepaired. */
    if(++nd_gen_ == 0u) {
        for(int k = 0; k < nd_cap_; k++) {nd_seen_[k] = 0u;}
        nd_gen_ = 1u;
    }
    nd_count_ = 0;
    __atomic_store_n(&nd_unsafe_, 0, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);   /* the epoch is open before any claim in it is visible */
}

void gpu_node_dirty_claim(int no)
{
    if(!nd_seen_ || !nd_list_) {nd_mark_unsafe_(); return;}
    const int k = no - All.TreeNodeIndexBase;
    if(k < 0 || k >= nd_cap_) {nd_mark_unsafe_(); return;}
    /* The geometry this claim refers to is published before the claim is; the answer fences
       before it reads the list, under the phase separation between claimers and the answer. */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const unsigned int gen = nd_gen_;   /* constant within an epoch */
    if(__atomic_exchange_n(&nd_seen_[k], gen, __ATOMIC_RELAXED) == gen) {return;}   /* one claim per node per epoch */
    const int slot = __atomic_fetch_add(&nd_count_, 1, __ATOMIC_RELAXED);
    if(slot < nd_cap_) {nd_list_[slot] = no;}
    else               {nd_mark_unsafe_();}
}

int gpu_node_dirty_count(void) {return __atomic_load_n(&nd_count_, __ATOMIC_RELAXED);}

/* A claimer that could not name every node it changed: the next repair sweeps the whole tree. */
void gpu_node_dirty_mark_unsafe(void) {nd_mark_unsafe_();}

struct gpu_node_dirty_view_t gpu_node_dirty_view(void)
{
    struct gpu_node_dirty_view_t v;
    v.list   = nd_list_;
    v.count  = gpu_node_dirty_count();
    v.cap    = nd_cap_;
    v.base   = All.TreeNodeIndexBase;
    v.usable = (nd_seen_ && nd_list_ && !nd_is_unsafe_()) ? 1 : 0;
    return v;
}

/* The foreign storage grows between phases whenever an import needs more room, and the
 * host walk then drifts -- and claims -- nodes in the new slots.  The set is sized when an
 * epoch begins, so without this those claims land past its end and trip the fail-safe, and
 * the fused walk that follows sweeps the whole tree to recover from a set that was merely
 * too short.  Growing keeps every claim: foreign slots are appended, so the indices already
 * recorded still name the same nodes.  Runs between phases, like the growth it follows. */
void gpu_node_dirty_grow_to(int cap)
{
    if(!nd_seen_ || !nd_list_ || cap <= nd_cap_) {return;}
    unsigned int *seen = (unsigned int *) tree_soa_alloc((size_t) cap * sizeof(unsigned int));
    int          *list = (int *)          tree_soa_alloc((size_t) cap * sizeof(int));
    if(!seen || !list) {
        if(seen) {gizmo_gpu_tree_soa_release(seen);}
        if(list) {gizmo_gpu_tree_soa_release(list);}
        nd_mark_unsafe_();   /* the next prepare sweeps, as before; nothing is lost silently */
        return;
    }
    for(int k = 0; k < nd_cap_; k++) {seen[k] = nd_seen_[k];}
    for(int k = nd_cap_; k < cap; k++) {seen[k] = 0u;}
    const int n = (nd_count_ < nd_cap_) ? nd_count_ : nd_cap_;
    for(int k = 0; k < n; k++) {list[k] = nd_list_[k];}
    gizmo_gpu_tree_soa_release(nd_seen_); gizmo_gpu_tree_soa_release(nd_list_);
    nd_seen_ = seen; nd_list_ = list; nd_cap_ = cap;
}

void gpu_node_dirty_release(void) {nd_release_storage_();}

/* How often the fail-safe fired. A permanent silent revert to full sweeping is
   otherwise indistinguishable from the optimisation working. */
long long gpu_node_dirty_unsafe_events(void) {return __atomic_load_n(&nd_unsafe_events_, __ATOMIC_RELAXED);}

/* ONEWAY-safe: the walk widens on open, so it does NOT need every mirror current.
 * It needs (a) the widening inputs present, and (b) every node that was advanced
 * behind the mirror's back to have had its mirror repaired this epoch. Strict
 * full-currency still qualifies, which is what keeps a freshly built or freshly
 * swept tree usable without any of this machinery. */
int gpu_gravity_tree_oneway_safe_at(integertime ti)
{
    if(gpu_gravity_tree_nodes_current_at(ti)) {return 1;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->node_ti || !soa->vmax || !soa->len) {return 0;}
    if(nd_is_unsafe_() || !nd_seen_ || !nd_list_) {return 0;}
    return (gpu_node_dirty_count() == 0) ? 1 : 0;   /* nothing outstanding => the mirror describes the tree */
}
