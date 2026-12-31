/* gpu_gravity_tree.cc
 *
 * See gpu_gravity_tree.h for design notes.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <atomic>
#include <mutex>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#include <Kokkos_Core.hpp>
#ifdef _OPENMP
#include <omp.h>   /* omp_in_parallel: the host AoS lease is never materialized inside a threaded region */
#endif
#if defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

/* GPU All mirror precedes allvars.h so nvc++ sees `All` (=All_dev) for
 * eagerly-parsed templates referencing it. Matches density_gpu.cc include order. */
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "../core/gizmo_fatal.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "gpu_gravity_tree.h"
#include "gpu_peano_walk.h"
#include "treebuild_reuse.h"
#include "gpu_let_pack.h"
#include "gpu_topology_finalize.h"   /* gizmo_gpu_prepare_shared_for_free */
#include "gpu_topology_build.h"      /* gpu_topology_writeback_to_aos: the lease's direct-writeback fallback */
#include "forcetree.h"   /* force_treebuild_generation() — SoA-drift stamp invalidation key */
#include "../mesh/mode_b_local_walker.h"   /* struct ModeBHostNode */


static struct gpu_gravity_tree_soa_t soa_ = {0};
static void  *soa_walk_slab_    = NULL;
static void  *soa_build_slab_   = NULL;
static void  *soa_foreign_slab_ = NULL;
static int   *soa_nextnode_slab_ = NULL;   /* SharedSpace int[n] kept host-readable for sparse Mode-B callers */
static size_t soa_build_bytes_  = 0;   /* byte length of soa_build_slab_: a foreign-only grow adopts the slab only at this exact layout */
static uint64_t soa_walk_ipc_gen_    = 0;
static uint64_t soa_build_ipc_gen_   = 0;
static uint64_t soa_foreign_ipc_gen_ = 0;
static int      soa_walk_ipc_exported_    = 0;
static int      soa_build_ipc_exported_   = 0;
static int      soa_foreign_ipc_exported_ = 0;
static std::atomic<uint64_t> g_tree_ipc_gen_seq{1};
static int soa_capacity_ = 0;
static int soa_capacity_unpadded_ = 0;
static int soa_suns_cap_ = 0;
static int soa_valid_    = 0;

static inline bool tree_slab_is_raw_ipc_(void)
{
#if (defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))
    return gizmo_gpu_default_space_is_host() == 0;
#else
    return false;
#endif
}

static inline void *tree_slab_alloc_raw_ipc_(size_t bytes)
{
    if(bytes == 0) {return NULL;}
#if (defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))
    return gizmo_gpu_alloc_mpi_direct(bytes, "gravity_tree_soa_ipc");
#else
    (void) bytes;
    return NULL;
#endif
}

static inline void tree_slab_free_raw_ipc_immediate_(void *ptr)
{
    if(!ptr) {return;}
#if (defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)) || (defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA))
    gizmo_gpu_free_mpi_direct(ptr);
#else
    (void) ptr;
#endif
}

extern "C" int gpu_gravity_tree_slabs_are_raw_ipc(void)
{
    return tree_slab_is_raw_ipc_() ? 1 : 0;
}

extern "C" void gpu_gravity_tree_mark_slab_ipc_exported(int slab_kind)
{
    if(slab_kind == 0 && soa_walk_slab_)    {soa_walk_ipc_exported_ = 1;}
    if(slab_kind == 1 && soa_build_slab_)   {soa_build_ipc_exported_ = 1;}
    if(slab_kind == 2 && soa_foreign_slab_) {soa_foreign_ipc_exported_ = 1;}
}

/* Host-only seed buffers for discrete, non-coherent devices.  Keeping the
 * AoS unpack on the host avoids an XNACK read of Nodes_base in the seed
 * kernel; all four fields then cross the PCIe/HBM boundary in one batch. */
static int *g_seed_suns_host_ = NULL;
static Vec3<MyFloat> *g_seed_center_host_ = NULL;
static MyFloat *g_seed_len_host_ = NULL;
static integertime *g_seed_ti_host_ = NULL;
static size_t g_seed_host_cap_ = 0;
static GpuTreeTopologySeed *g_seed_device;
static uint64_t g_seed_skeleton;
static int g_seed_topnodes, g_seed_leaves;

static void release_relative_seed()
{
    if(g_seed_device) {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(g_seed_device);}
    g_seed_device = nullptr;
    g_seed_skeleton = 0;
}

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

/* Release one mirror array, migrating it home first so the release is cheap.  Named so
 * the field list below reads the same as it always did. */
static inline void gizmo_gpu_tree_soa_release(void *ptr)
{
    gizmo_gpu_prepare_shared_for_free(ptr);
    Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ptr);
}

static void free_arrays_(bool invalidate_stamps = true)
{
    /* SSOT: freeing the live SoA buffer invalidates BOTH currency records and synchronizes
     * batched shared-memory host-prefetch releases — covers every live free_arrays_ caller
     * (acquire realloc, release, gpu_nextnode_backup_suns, grow_foreign success). grow_foreign
     * rollback paths pass invalidate_stamps=false when dropping an uncommitted new_soa
     * so the untouched old_soa keeps its valid drift/born currency stamps. */
    if(invalidate_stamps)
    {
        gpu_gravity_soa_invalidate_drift_stamp_();
        gpu_gravity_soa_invalidate_born_stamp_();
        gpu_tree_note_local_static_mutation();
        gpu_tree_note_nextnode_mutation();
    }
    /* Release raw IPC DeviceSpace slabs (retiring any S3-exported slab until all node peers
     * close their cached handles and ACK) and the tiny SharedSpace node_nextnode slab. */
    void *shared_free[4];
    int n_shared = 0;
    int any_prefetched = 0;
    auto queue_shared = [&](void *ptr) {
        if(ptr) {
            any_prefetched |= gizmo_gpu_prepare_shared_for_free_async(ptr);
            shared_free[n_shared++] = ptr;
        }
    };
    void *ipc_imm[3];
    int n_ipc_imm = 0;
    auto release_main_slab = [&](void *&slab, uint64_t &gen, int &exported) {
        if(!slab) {return;}
        void *p = slab;
        slab = NULL;
        gen = 0;
        const int was_exp = exported;
        exported = 0;
        if(tree_slab_is_raw_ipc_()) {
            if(was_exp) {
                gpu_gravtree_s3_retire_external_ipc_ptr(p);
            } else {
                ipc_imm[n_ipc_imm++] = p;
            }
        } else {
            queue_shared(p);
        }
    };
    release_main_slab(soa_walk_slab_, soa_walk_ipc_gen_, soa_walk_ipc_exported_);
    release_main_slab(soa_build_slab_, soa_build_ipc_gen_, soa_build_ipc_exported_);
    release_main_slab(soa_foreign_slab_, soa_foreign_ipc_gen_, soa_foreign_ipc_exported_);
    if(soa_nextnode_slab_) {
        queue_shared(soa_nextnode_slab_);
        soa_nextnode_slab_ = NULL;
    }
    if(n_ipc_imm > 0) {
        Kokkos::fence("tree_soa_raw_ipc_free");
        for(int k = 0; k < n_ipc_imm; k++) {tree_slab_free_raw_ipc_immediate_(ipc_imm[k]);}
    }
    if(any_prefetched) {gizmo_gpu_prepare_shared_for_free_sync();}
    for(int k = 0; k < n_shared; k++) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(shared_free[k]);}
    /* Clear all field pointers while preserving nextnode_aux / nextnode_aux_size (alias
     * owned by force_treeallocate that outlives SoA realloc cycles). */
    int *saved_nextnode_aux = soa_.nextnode_aux;
    int  saved_nextnode_aux_size = soa_.nextnode_aux_size;
    memset(&soa_, 0, sizeof(soa_));
    soa_.nextnode_aux      = saved_nextnode_aux;
    soa_.nextnode_aux_size = saved_nextnode_aux_size;
    if(invalidate_stamps) {soa_suns_cap_ = 0;}
}

static void gpu_gravity_tree_seed_host_release_()
{
    free(g_seed_suns_host_);   g_seed_suns_host_ = NULL;
    free(g_seed_center_host_); g_seed_center_host_ = NULL;
    free(g_seed_len_host_);    g_seed_len_host_ = NULL;
    free(g_seed_ti_host_);     g_seed_ti_host_ = NULL;
    g_seed_host_cap_ = 0;
}

static int gpu_gravity_tree_seed_host_ensure_(int n)
{
    if(n <= 0 || g_seed_host_cap_ >= (size_t)n) {return 1;}
    const size_t need = (size_t)n;
    int *suns = (int *) malloc(8 * need * sizeof(int));
    Vec3<MyFloat> *center = (Vec3<MyFloat> *) malloc(need * sizeof(Vec3<MyFloat>));
    MyFloat *len = (MyFloat *) malloc(need * sizeof(MyFloat));
    integertime *ti = (integertime *) malloc(need * sizeof(integertime));
    if(!suns || !center || !len || !ti) {
        free(suns); free(center); free(len); free(ti);
        return 0;
    }
    free(g_seed_suns_host_);   g_seed_suns_host_ = suns;
    free(g_seed_center_host_); g_seed_center_host_ = center;
    free(g_seed_len_host_);    g_seed_len_host_ = len;
    free(g_seed_ti_host_);     g_seed_ti_host_ = ti;
    g_seed_host_cap_ = need;
    return 1;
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
#if defined(KOKKOS_ENABLE_HIP)
#define GPU_TREE_STORAGE_PLACEMENT GRAV_TREE_PLACEMENT_DEVICE
#else
#define GPU_TREE_STORAGE_PLACEMENT GRAV_TREE_PLACEMENT_NONE
#endif
#endif

static void tree_soa_prefetch_sync(void)
{
#if GPU_TREE_STORAGE_PLACEMENT == GRAV_TREE_PLACEMENT_DEVICE
    Kokkos::DefaultExecutionSpace().fence("tree_soa_prefetch_sync");
#endif
}

static void *tree_soa_alloc(size_t bytes, bool sync_stream = true, bool *prefetched_ok_out = NULL)
{
    if(prefetched_ok_out) {*prefetched_ok_out = false;}
    /* The mirror is about half the shared-space bytes a tree build releases, so it takes
     * the same treatment as the node arrays: its length is recorded here and used to
     * migrate it home before it is released, and allocation routes through
     * gizmo_gpu_alloc_shared (via gpu_tree_alloc_bytes) so idle staging-pool memory is
     * reclaimed on OOM. */
    void *ptr = gpu_tree_alloc_bytes(bytes, "gravity_tree_soa");
    if(!ptr) {return NULL;}
    /* before anything touches it, so the first write already lands where the policy wants */
    gizmo_gpu_place_shared(ptr, bytes, GPU_TREE_STORAGE_PLACEMENT, "Gravity tree mirror");
#if GPU_TREE_STORAGE_PLACEMENT == GRAV_TREE_PLACEMENT_DEVICE
    /* Map the full allocation on the execution stream; callers allocating multiple slabs
     * pass sync_stream=false and call tree_soa_prefetch_sync() once after all slabs succeed. */
#if defined(__HIPCC__) && defined(KOKKOS_ENABLE_HIP)
    int device;
    const hipStream_t stream = Kokkos::DefaultExecutionSpace().hip_stream();
    if(hipGetDevice(&device) != hipSuccess ||
       hipMemPrefetchAsync(ptr, bytes, device, stream) != hipSuccess)
    {
        (void) hipGetLastError();
    }
    else
    {
        if(sync_stream) {tree_soa_prefetch_sync();}
        if(prefetched_ok_out) {*prefetched_ok_out = true;}
    }
#elif defined(__CUDACC__) && defined(KOKKOS_ENABLE_CUDA)
    int device;
    if(cudaGetDevice(&device) != cudaSuccess)
    {
        (void) cudaGetLastError();
    }
    else
    {
        const cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
#if CUDART_VERSION >= 13000
        const cudaMemLocation location{cudaMemLocationTypeDevice, device};
        const auto status = cudaMemPrefetchAsync(ptr, bytes, location, 0, stream);
#else
        const auto status = cudaMemPrefetchAsync(ptr, bytes, device, stream);
#endif
        if(status != cudaSuccess) {(void) cudaGetLastError();}
        else
        {
            if(sync_stream) {tree_soa_prefetch_sync();}
            if(prefetched_ok_out) {*prefetched_ok_out = true;}
        }
    }
#else
    (void) sync_stream;
#endif
#else
    (void) sync_stream;
#endif
    return ptr;
}

static int tree_soa_suns_cap_for(int n)
{
    /* Foreign nodes (>= MaxNodes) never have local build-time suns[8]; right-sizing
     * suns_backup to MaxNodes+1 saves AllocatedForeignNodes * 32 B (~105 MB/rank at 128N). */
    const int need = (MaxNodes > 0) ? (MaxNodes + 1) : n;
    return (need > 0 && need < n) ? need : n;
}

/* Role-pure 3-slab SSOT layout for TreeSoA (256-byte internal alignment per field array,
 * separate VMAs for walk-hot, build/drift-only, and foreign-leaf sidecar arrays so zero 2 MB
 * SVM page-straddling occurs between roles and alloc/free drop from ~26 driver calls to 3):
 *   - Slab A (walk_base):    every n-sized field (local + foreign slots): walk-hot fields incl. node_vs & vmax
 *                            + optional #ifdef walk payloads, then the n-sized build/drift fields (father, hmax, divVmax)
 *   - Slab B (build_base):   LOCAL-ONLY fields sized by suns_cap = MaxNodes+1 (suns_backup, hmax_per_type, pending kicks).
 *                            Its layout depends on suns_cap alone, so a foreign-only grow keeps it at a stable address.
 *   - Slab C (foreign_base): foreign_leaf_{tag,type,zeta,soft}[foreign_cap]
 * When out_soa != NULL, populates every field pointer from the provided slab bases.
 * Returns 1 on success, 0 on size_t overflow. */
static std::atomic<uint64_t> g_tree_foreign_mut_gen{0};
static std::atomic<uint64_t> g_tree_local_static_mut_gen{0};
static std::atomic<uint64_t> g_tree_nextnode_mut_gen{0};
static long                  g_tree_topleaf_patch_gen = -1;
static int                   g_tree_topleaf_patch_hi = -1;

static std::atomic<unsigned int> g_s3_slabs_host_touched{GIZMO_TREE_S3_PF_ALL};

extern "C" void gpu_gravity_tree_note_slabs_host_touched(unsigned int mask)
{
    g_s3_slabs_host_touched.fetch_or(mask & GIZMO_TREE_S3_PF_ALL, std::memory_order_relaxed);
}

extern "C" void gpu_gravity_tree_note_slabs_device_migrated(unsigned int mask)
{
    g_s3_slabs_host_touched.fetch_and(~(mask & GIZMO_TREE_S3_PF_ALL), std::memory_order_relaxed);
}

extern "C" uint64_t gpu_tree_foreign_mutation_generation(void) {return g_tree_foreign_mut_gen.load(std::memory_order_relaxed);}
extern "C" void gpu_tree_note_foreign_mutation(void) {g_tree_foreign_mut_gen.fetch_add(1, std::memory_order_relaxed);}
extern "C" uint64_t gpu_tree_local_static_mutation_generation(void) {return g_tree_local_static_mut_gen.load(std::memory_order_relaxed);}
extern "C" void gpu_tree_note_local_static_mutation(void) {g_tree_local_static_mut_gen.fetch_add(1, std::memory_order_relaxed);}
extern "C" uint64_t gpu_tree_nextnode_mutation_generation(void) {return g_tree_nextnode_mut_gen.load(std::memory_order_relaxed);}
extern "C" void gpu_tree_note_nextnode_mutation(void)
{
    g_tree_nextnode_mut_gen.fetch_add(1, std::memory_order_relaxed);
    gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_NEXTNODE);
}
extern "C" void gpu_tree_note_nextnode_mutation_device(void)
{
    g_tree_nextnode_mut_gen.fetch_add(1, std::memory_order_relaxed);
}
extern "C" void gpu_tree_note_topleaf_patch(int mirror_slot)
{
    const long gen = force_treebuild_generation();
    if(g_tree_topleaf_patch_gen != gen) {
        g_tree_topleaf_patch_gen = gen;
        g_tree_topleaf_patch_hi = -1;
    }
    if(mirror_slot > g_tree_topleaf_patch_hi) {g_tree_topleaf_patch_hi = mirror_slot;}
}
extern "C" int gpu_tree_topleaf_patch_hi_for_gen(long treebuild_gen)
{
    return (g_tree_topleaf_patch_gen == treebuild_gen) ? g_tree_topleaf_patch_hi : -1;
}

static int tree_soa_layout_ex_(int n, int suns_cap, int foreign_cap,
                               size_t *walk_bytes_out, size_t *build_bytes_out, size_t *foreign_bytes_out,
                               struct gpu_gravity_tree_soa_t *out_soa,
                               void *walk_base, void *build_base, void *foreign_base,
                               struct gpu_gravity_tree_walk_field_span_t *hot_spans,
                               int *hot_nspans_out, int hot_max_spans)
{
    if(n <= 0 || suns_cap <= 0 || foreign_cap < 0) {return 0;}
    constexpr size_t kAlign = 256ULL;
    size_t w_off = 0, b_off = 0, f_off = 0;
    int overflow = 0;
    int n_hot = 0;

    auto align_up = [&](size_t v) -> size_t {
        if(v > SIZE_MAX - (kAlign - 1ULL)) {overflow = 1; return 0;}
        return (v + (kAlign - 1ULL)) & ~(kAlign - 1ULL);
    };
    auto place = [&](size_t &off, void *base, size_t count, size_t elem_sz, size_t *aligned_out = nullptr) -> void * {
        if(overflow) {return NULL;}
        const size_t aligned = align_up(off);
        if(overflow) {return NULL;}
        if(elem_sz > 0 && count > (SIZE_MAX - aligned) / elem_sz) {overflow = 1; return NULL;}
        off = aligned + count * elem_sz;
        if(aligned_out) {*aligned_out = aligned;}
        return base ? (void *)((char *) base + aligned) : NULL;
    };

#define PLACE_WALK_HOT(field, T, mult, is_drift) do { \
    size_t aligned_ = 0; \
    void *p_ = place(w_off, walk_base, (size_t)(n) * (size_t)(mult), sizeof(T), &aligned_); \
    if(out_soa) {out_soa->field = (T *) p_;} \
    if(hot_spans && n_hot < hot_max_spans) { \
        hot_spans[n_hot].byte_offset = aligned_; \
        hot_spans[n_hot].elem_bytes = sizeof(T) * (size_t)(mult); \
        hot_spans[n_hot].is_drift_mutable = (is_drift); \
    } \
    ++n_hot; \
} while(0)
#define PLACE_WALK(field, T, cnt) do { \
    void *p_ = place(w_off, walk_base, (size_t)(cnt), sizeof(T)); \
    if(out_soa) {out_soa->field = (T *) p_;} \
} while(0)
#define PLACE_BUILD(field, T, cnt) do { \
    void *p_ = place(b_off, build_base, (size_t)(cnt), sizeof(T)); \
    if(out_soa) {out_soa->field = (T *) p_;} \
} while(0)
#define PLACE_FOREIGN(field, T, cnt) do { \
    void *p_ = (foreign_cap > 0) ? place(f_off, foreign_base, (size_t)(cnt), sizeof(T)) : NULL; \
    if(out_soa) {out_soa->field = (T *) p_;} \
} while(0)

    /* Slab A: Walk-hot fields (single source of truth for layout AND S3 segmented copy).
     * is_drift=1 iff gpu_foreign_node_drift_in_mirror OR gpu_node_mirror_scatter
     * (gpu_force_drift.cc) can mutate the foreign slot between treebuilds. */
    PLACE_WALK_HOT(center,   Vec3<MyFloat>,     1, 0);
    PLACE_WALK_HOT(len,      MyFloat,           1, 1);
    PLACE_WALK_HOT(s,        Vec3<MyGravFloat>, 1, 1);
    PLACE_WALK_HOT(mass,     MyGravFloat,       1, 0);
    PLACE_WALK_HOT(sibling,  int,               1, 0);
    /* nextnode lives in separate SharedSpace soa_nextnode_slab_ (host-readable by sparse Mode-B callers). */
    PLACE_WALK_HOT(bitflags, unsigned int,      1, 1);
    PLACE_WALK_HOT(maxsoft,  MyGravFloat,       1, 0);
    PLACE_WALK_HOT(N_part,   long,              1, 0);
    PLACE_WALK_HOT(node_vs,  Vec3<MyGravFloat>, 1, 1);
    PLACE_WALK_HOT(vmax,     MyGravFloat,       1, 1);
    PLACE_WALK_HOT(node_ti,  integertime,       1, 1);
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    PLACE_WALK_HOT(gasmass, MyGravFloat, 1, 0);
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    PLACE_WALK_HOT(dustmass, MyGravFloat, 1, 0);
#endif
#ifdef RT_USE_GRAVTREE
    PLACE_WALK_HOT(stellar_lum, MyGravFloat, N_RT_FREQ_BINS, 0);
#ifdef CHIMES_STELLAR_FLUXES
    PLACE_WALK_HOT(chimes_stellar_lum_G0,  double, CHIMES_LOCAL_UV_NBINS, 0);
    PLACE_WALK_HOT(chimes_stellar_lum_ion, double, CHIMES_LOCAL_UV_NBINS, 0);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    PLACE_WALK_HOT(rt_source_lum_s,  Vec3<MyGravFloat>, 1, 1);
    PLACE_WALK_HOT(rt_source_lum_vs, Vec3<MyGravFloat>, 1, 1);
#endif
#ifdef SINK_PHOTONMOMENTUM
    PLACE_WALK_HOT(sink_lum,      MyGravFloat,       1, 0);
    PLACE_WALK_HOT(sink_lum_grad, Vec3<MyGravFloat>, 1, 0);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    PLACE_WALK_HOT(cr_injection, MyGravFloat, 1, 0);
#endif
#ifdef SINK_CALC_DISTANCES
    PLACE_WALK_HOT(sink_mass, MyGravFloat,       1, 0);
    PLACE_WALK_HOT(sink_pos,  Vec3<MyGravFloat>, 1, 1);
#if defined(SINK_NODE_MOTION_TRACKED)
    PLACE_WALK_HOT(sink_vel, Vec3<MyGravFloat>, 1, 1);
#endif
#if defined(SPECIAL_POINT_MOTION)
    PLACE_WALK_HOT(sink_acc, Vec3<MyGravFloat>, 1, 0);
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    PLACE_WALK_HOT(N_SINK, int, 1, 0);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    PLACE_WALK_HOT(MaxFeedbackVel, MyGravFloat, 1, 0);
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    PLACE_WALK_HOT(tidal_tensorps, MyGravFloat, 6, 0);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    PLACE_WALK_HOT(mass_dm, MyGravFloat,       1, 0);
    PLACE_WALK_HOT(s_dm,    Vec3<MyGravFloat>, 1, 1);
    PLACE_WALK_HOT(vs_dm,   Vec3<MyGravFloat>, 1, 1);
#endif
    /* n-sized build/drift fields: they carry foreign slots too, so they move with the walk slab on a grow. */
    PLACE_WALK(father,  int,         n);
    PLACE_WALK(hmax,    MyGravFloat, n);
    PLACE_WALK(divVmax, MyGravFloat, n);

    /* Slab B: local-only build/drift fields (suns_backup & hmax_per_type right-sized to MaxNodes+1). */
    PLACE_BUILD(suns_backup,   int,         (size_t) suns_cap * 8ULL);
    PLACE_BUILD(hmax_per_type, MyFloat,     (size_t) suns_cap * 6ULL);
    if(out_soa) {
        out_soa->suns_backup_cap   = suns_cap;
        out_soa->hmax_per_type_cap = suns_cap;
    }
    /* Local pending-kick state (canonical while the host AoS is retired; same local bound).  Only a build that
     * can retire the AoS holds it: elsewhere the arrays stay NULL and every reader takes the AoS route. */
    {
        const size_t kick_cap = gpu_gravity_tree_aos_canonical_retired() ? (size_t) suns_cap : 0;
        if(kick_cap > 0) {
            PLACE_BUILD(dp,            Vec3<MyDouble>, kick_cap);
            PLACE_BUILD(ti_lastkicked, integertime,    kick_cap);
            PLACE_BUILD(flag,          int,            kick_cap);
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            PLACE_BUILD(rt_dp,         Vec3<MyDouble>, kick_cap);
#endif
#ifdef DM_SCALARFIELD_SCREENING
            PLACE_BUILD(dp_dm,         Vec3<MyDouble>, kick_cap);
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            PLACE_BUILD(sink_dp,       Vec3<MyDouble>, kick_cap);
#endif
        }
    }

    /* Slab C: Foreign-leaf identity sidecars (sized to AllocatedForeignNodes). */
    if(out_soa) {out_soa->foreign_leaf_cap = foreign_cap;}
    PLACE_FOREIGN(foreign_leaf_tag,  int,     foreign_cap);
    PLACE_FOREIGN(foreign_leaf_type, int,     foreign_cap);
    PLACE_FOREIGN(foreign_leaf_zeta, MyFloat, foreign_cap);
    PLACE_FOREIGN(foreign_leaf_soft, MyFloat, foreign_cap);

#undef PLACE_WALK_HOT
#undef PLACE_WALK
#undef PLACE_BUILD
#undef PLACE_FOREIGN

    if(overflow) {return 0;}
    if(walk_bytes_out)    {*walk_bytes_out    = w_off;}
    if(build_bytes_out)   {*build_bytes_out   = b_off;}
    if(foreign_bytes_out) {*foreign_bytes_out = f_off;}
    if(hot_nspans_out)    {*hot_nspans_out    = n_hot;}
    return 1;
}

static int tree_soa_layout_(int n, int suns_cap, int foreign_cap,
                            size_t *walk_bytes_out, size_t *build_bytes_out, size_t *foreign_bytes_out,
                            struct gpu_gravity_tree_soa_t *out_soa,
                            void *walk_base, void *build_base, void *foreign_base)
{
    return tree_soa_layout_ex_(n, suns_cap, foreign_cap,
                               walk_bytes_out, build_bytes_out, foreign_bytes_out,
                               out_soa, walk_base, build_base, foreign_base,
                               NULL, NULL, 0);
}

/* keep_build_slab: the live slab B (with the suns_cap and byte length it was laid out for) that a
 * foreign-only grow may adopt instead of allocating a new one.  Slab B's layout depends only on suns_cap
 * and on whether it holds the pending-kick arrays, so equal suns_cap and equal byte length mean equal
 * field offsets.  *adopted_out reports an adoption, so the caller never frees the slab twice. */
static int alloc_arrays_(int n, int quiet = 0, int *suns_cap_out = NULL,
                         void *keep_build_slab = NULL, int keep_suns_cap = 0, size_t keep_build_bytes = 0, int *adopted_out = NULL,
                         int backing_suns_cap = 0,
                         uint64_t keep_build_gen = 0, int keep_build_exported = 0)
{
    const int suns_cap = backing_suns_cap > 0 ? backing_suns_cap : tree_soa_suns_cap_for(n);
    if(adopted_out) {*adopted_out = 0;}
    const int foreign_cap = (AllocatedForeignNodes > 0) ? AllocatedForeignNodes : 0;
    if(suns_cap_out) {*suns_cap_out = suns_cap;}

    size_t w_bytes = 0, b_bytes = 0, f_bytes = 0;
    if(!tree_soa_layout_(n, suns_cap, foreign_cap, &w_bytes, &b_bytes, &f_bytes, NULL, NULL, NULL, NULL)) {
        if(!quiet) {printf("gpu_gravity_tree: slab byte-size overflow for n=%d foreign=%d\n", n, foreign_cap);}
        return 0;
    }

    const bool adopt_build = keep_build_slab && keep_suns_cap == suns_cap && keep_build_bytes == b_bytes;
    const size_t nn_bytes = (size_t) n * sizeof(int);
    bool nn_pf_ok = false;
    if(tree_slab_is_raw_ipc_()) {
        soa_walk_slab_    = tree_slab_alloc_raw_ipc_(w_bytes);
        soa_build_slab_   = soa_walk_slab_ ? (adopt_build ? keep_build_slab : tree_slab_alloc_raw_ipc_(b_bytes)) : NULL;
        if(soa_build_slab_) {soa_build_bytes_ = b_bytes;}
        if(adopted_out && soa_build_slab_ && adopt_build) {*adopted_out = 1;}
        soa_foreign_slab_ = (soa_walk_slab_ && soa_build_slab_ && f_bytes > 0) ? tree_slab_alloc_raw_ipc_(f_bytes) : NULL;
        soa_nextnode_slab_ = (soa_walk_slab_ && soa_build_slab_ && (f_bytes == 0 || soa_foreign_slab_))
                             ? (int *) tree_soa_alloc(nn_bytes, /*sync_stream=*/false, &nn_pf_ok) : NULL;
        if(!soa_walk_slab_ || !soa_build_slab_ || (f_bytes > 0 && !soa_foreign_slab_) || !soa_nextnode_slab_) {
            tree_soa_prefetch_sync();
            if(!quiet) {
                printf("gpu_gravity_tree: raw-IPC slab alloc failed for n=%d foreign=%d (walk=%zu build=%zu foreign=%zu nextnode=%zu)\n",
                       n, foreign_cap, w_bytes, b_bytes, f_bytes, nn_bytes);
            }
            return 0;
        }
        tree_soa_prefetch_sync();
        soa_walk_ipc_gen_    = g_tree_ipc_gen_seq.fetch_add(1, std::memory_order_relaxed);
        soa_walk_ipc_exported_ = 0;
        if(adopt_build) {
            soa_build_ipc_gen_ = keep_build_gen;
            soa_build_ipc_exported_ = keep_build_exported;
        } else {
            soa_build_ipc_gen_ = g_tree_ipc_gen_seq.fetch_add(1, std::memory_order_relaxed);
            soa_build_ipc_exported_ = 0;
        }
        soa_foreign_ipc_gen_ = (f_bytes > 0) ? g_tree_ipc_gen_seq.fetch_add(1, std::memory_order_relaxed) : 0;
        soa_foreign_ipc_exported_ = 0;
        gpu_gravity_tree_note_slabs_device_migrated(GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN);
        if(!nn_pf_ok) {gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_NEXTNODE);}
    } else {
        bool walk_pf_ok = false, foreign_pf_ok = false;
        soa_walk_slab_    = tree_soa_alloc(w_bytes, /*sync_stream=*/false, &walk_pf_ok);
        soa_build_slab_   = soa_walk_slab_ ? (adopt_build ? keep_build_slab : tree_soa_alloc(b_bytes, /*sync_stream=*/false)) : NULL;
        if(soa_build_slab_) {soa_build_bytes_ = b_bytes;}
        if(adopted_out && soa_build_slab_ && adopt_build) {*adopted_out = 1;}
        soa_foreign_slab_ = (soa_walk_slab_ && soa_build_slab_ && f_bytes > 0) ? tree_soa_alloc(f_bytes, /*sync_stream=*/false, &foreign_pf_ok) : NULL;
        soa_nextnode_slab_ = (soa_walk_slab_ && soa_build_slab_ && (f_bytes == 0 || soa_foreign_slab_))
                             ? (int *) tree_soa_alloc(nn_bytes, /*sync_stream=*/false, &nn_pf_ok) : NULL;
        if(!soa_walk_slab_ || !soa_build_slab_ || (f_bytes > 0 && !soa_foreign_slab_) || !soa_nextnode_slab_) {
            tree_soa_prefetch_sync();
            if(!quiet) {
                printf("gpu_gravity_tree: 3-slab kokkos_malloc failed for n=%d foreign=%d (walk=%zu build=%zu foreign=%zu nextnode=%zu)\n",
                       n, foreign_cap, w_bytes, b_bytes, f_bytes, nn_bytes);
            }
            return 0;
        }
        tree_soa_prefetch_sync();
        if(walk_pf_ok) {gpu_gravity_tree_note_slabs_device_migrated(GIZMO_TREE_S3_PF_WALK);}
        else {gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK);}
        if(f_bytes == 0 || foreign_pf_ok) {gpu_gravity_tree_note_slabs_device_migrated(GIZMO_TREE_S3_PF_FOREIGN);}
        else {gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_FOREIGN);}
        if(!nn_pf_ok) {gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_NEXTNODE);}
    }
    tree_soa_layout_(n, suns_cap, foreign_cap, NULL, NULL, NULL, &soa_, soa_walk_slab_, soa_build_slab_, soa_foreign_slab_);
    soa_.nextnode = soa_nextnode_slab_;
    return 1;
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
         + 6 * sizeof(MyFloat)                   /* hmax_per_type */
         + sizeof(Vec3<MyGravFloat>)             /* node_vs  */
         + 3 * sizeof(MyGravFloat)               /* hmax, vmax, divVmax */
         + sizeof(integertime);                  /* node_ti  */
         /* the pending-kick arrays exist only where the AoS can be retired, so they are not counted here */
}

extern "C" size_t gpu_gravity_tree_slab_bytes_for(int n, int foreign_cap)
{
    if(n <= 0 || foreign_cap < 0) {return SIZE_MAX;}
    const int suns_cap = tree_soa_suns_cap_for(n);
    size_t w_bytes = 0, b_bytes = 0, f_bytes = 0;
    if(!tree_soa_layout_(n, suns_cap, foreign_cap, &w_bytes, &b_bytes, &f_bytes, NULL, NULL, NULL, NULL)) {return SIZE_MAX;}
    const size_t nn_bytes = (size_t) n * sizeof(int);
    if(w_bytes > SIZE_MAX - b_bytes || w_bytes + b_bytes > SIZE_MAX - f_bytes || w_bytes + b_bytes + f_bytes > SIZE_MAX - nn_bytes) {return SIZE_MAX;}
    return w_bytes + b_bytes + f_bytes + nn_bytes;
}

/* Reserve only backing slots. Foreign ordinals still start at MaxNodes, and the
 * local build limit continues to come from the unpadded MaxNodes. */
static int tree_soa_toplevel_headroom(int cap, int local_cap,
                                       int kept_suns_cap = 0, size_t kept_build_bytes = 0)
{
    const int pad = MaxTopNodes > NTopnodes ? MaxTopNodes - NTopnodes : 0;
    if(pad == 0 || cap > INT_MAX - pad || gizmo_gpu_default_space_is_host()) {return 0;}
    size_t walk_bytes = 0, build_bytes = 0, foreign_bytes = 0;
    if(!tree_soa_layout_(cap + pad, local_cap + pad, AllocatedForeignNodes,
                         &walk_bytes, &build_bytes, &foreign_bytes, NULL, NULL, NULL, NULL)) {return 0;}
    if(kept_suns_cap == local_cap + pad && kept_build_bytes == build_bytes) {build_bytes = 0;}
    if(walk_bytes > SIZE_MAX - build_bytes || walk_bytes + build_bytes > SIZE_MAX - foreign_bytes) {return 0;}
    return gizmo_gpu_let_hbm_fits(walk_bytes + build_bytes + foreign_bytes) ? pad : 0;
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

    const int need_suns = tree_soa_suns_cap_for(min_nodes);
    if(soa_capacity_ >= min_nodes && soa_suns_cap_ >= need_suns && soa_.center && soa_.foreign_leaf_cap >= AllocatedForeignNodes) {
        soa_capacity_unpadded_ = IMAX(soa_capacity_unpadded_, min_nodes);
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
    int new_suns_cap = 0;
    if(!alloc_arrays_(min_nodes, 0, &new_suns_cap)) {endrun(913101); free_arrays_(); soa_capacity_ = soa_capacity_unpadded_ = 0; soa_suns_cap_ = 0; soa_valid_ = 0; return;}
    soa_capacity_ = soa_capacity_unpadded_ = min_nodes;
    soa_suns_cap_ = new_suns_cap;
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
 * two are kept adjacent so they can be read side by side.  Only the live ranges are copied: the
 * local tree [0, local_live) and the foreign slots already installed [MaxNodes, keep_nodes); the
 * rest of the foreign range is written by the install that follows (gpu_mirror_publish_imported_batch),
 * and local slots past the tree are never read.  The local-only slab B (suns_backup, hmax_per_type,
 * pending kicks) depends only on MaxNodes, so it is adopted in place -- no allocation, copy, migration
 * or release -- whenever the local capacity is unchanged.
 * Returns 1 on success, 0 on failure. */
struct TreeSoaGrowCopyDesc { char *dst; const char *src; size_t bytes; };
static constexpr int kTreeSoaMaxGrowCopies = 80;
static constexpr size_t kTreeSoaGrowChunkBytes = 65536ULL;
struct TreeSoaGrowCopyList {
    TreeSoaGrowCopyDesc d[kTreeSoaMaxGrowCopies];
    int chunk_prefix[kTreeSoaMaxGrowCopies + 1];
    int n;
};

extern "C" int gpu_gravity_tree_grow_foreign(int min_nodes, int keep_nodes, int local_live, int quiet)
{
    const int need_suns = tree_soa_suns_cap_for(min_nodes);
    /* Enough node slots is not enough on its own: the sidecar mirror is sized separately, from
     * AllocatedForeignNodes, so it has to be checked on its own terms or a grow that only widened
     * the foreign range would leave the install's mirror copy silently dropping leaf identities. */
    if(min_nodes <= soa_capacity_ && soa_suns_cap_ >= need_suns && soa_.center
       && soa_.foreign_leaf_cap >= AllocatedForeignNodes) {
        soa_capacity_unpadded_ = IMAX(soa_capacity_unpadded_, min_nodes);
        soa_valid_ = 1;
        return 1;
    }
    if(!soa_.center)
    {
        /* Nothing has been allocated yet, so there is nothing to preserve and this is simply the
         * first allocation.  Reached when the build pipeline had no nodes to seed. */
        int new_suns_cap = 0;
        if(!alloc_arrays_(min_nodes, quiet, &new_suns_cap)) {free_arrays_(/*invalidate_stamps=*/false); return 0;}
        soa_capacity_ = soa_capacity_unpadded_ = min_nodes;
        soa_suns_cap_ = new_suns_cap;
        soa_valid_    = 1;
        return 1;
    }

    const struct gpu_gravity_tree_soa_t old_soa = soa_;
    void *const old_walk_slab    = soa_walk_slab_;
    void *const old_build_slab   = soa_build_slab_;
    void *const old_foreign_slab = soa_foreign_slab_;
    int  *const old_nextnode_slab = soa_nextnode_slab_;
    const uint64_t old_walk_gen    = soa_walk_ipc_gen_;
    const uint64_t old_build_gen   = soa_build_ipc_gen_;
    const uint64_t old_foreign_gen = soa_foreign_ipc_gen_;
    const int old_walk_exp    = soa_walk_ipc_exported_;
    const int old_build_exp   = soa_build_ipc_exported_;
    const int old_foreign_exp = soa_foreign_ipc_exported_;
    const int old_suns_cap = soa_suns_cap_;
    const size_t old_build_bytes = soa_build_bytes_;
    int n_old = (soa_capacity_ < min_nodes) ? soa_capacity_ : min_nodes;
    if(keep_nodes >= 0 && keep_nodes < n_old) {n_old = keep_nodes;}
    /* Live ranges: [0, n_loc) and [n_fgn0, n_old).  An implausible local count copies the whole prefix. */
    const bool live_split = local_live > 0 && MaxNodes > 0 && local_live <= MaxNodes && MaxNodes < n_old;
    const int n_loc  = live_split ? local_live : n_old;
    const int n_fgn0 = live_split ? MaxNodes : n_old;

    /* Save host-touch residency bits before alloc_arrays_ so any rollback restores them. */
    const unsigned int old_s3_touched = g_s3_slabs_host_touched.load(std::memory_order_relaxed);
    /* Hand alloc_arrays_ a BLANK set and NULL slabs to fill so any rollback only frees
     * slabs newly allocated by this call, leaving old_soa and old slabs completely intact. */
    {
        struct gpu_gravity_tree_soa_t blank = {0};
        blank.nextnode_aux      = soa_.nextnode_aux;
        blank.nextnode_aux_size = soa_.nextnode_aux_size;
        soa_ = blank;
        soa_walk_slab_     = NULL;
        soa_build_slab_    = NULL;
        soa_foreign_slab_  = NULL;
        soa_nextnode_slab_ = NULL;
        soa_walk_ipc_gen_ = soa_build_ipc_gen_ = soa_foreign_ipc_gen_ = 0;
        soa_walk_ipc_exported_ = soa_build_ipc_exported_ = soa_foreign_ipc_exported_ = 0;
    }
    int new_suns_cap = 0;
    int build_adopted = 0;
    int backing_nodes = min_nodes;
    const int pad = tree_soa_toplevel_headroom(min_nodes, need_suns, old_suns_cap, old_build_bytes);
    int alloc_ok = 0;
    if(pad > 0) {
        backing_nodes += pad;
        alloc_ok = alloc_arrays_(backing_nodes, 1, &new_suns_cap, old_build_slab, old_suns_cap,
                                 old_build_bytes, &build_adopted, need_suns + pad, old_build_gen, old_build_exp);
        if(!alloc_ok) {
            if(build_adopted) {soa_build_slab_ = NULL; soa_build_ipc_gen_ = 0; soa_build_ipc_exported_ = 0;}
            free_arrays_(/*invalidate_stamps=*/false);
            backing_nodes = min_nodes;
        }
    }
    if(!alloc_ok) {
        /* The padded local slab is already paid for. Keep it even if admitting
         * a replacement walk slab with extra slots would exceed the budget. */
        const int reuse_suns = old_suns_cap >= need_suns ? old_suns_cap : need_suns;
        alloc_ok = alloc_arrays_(backing_nodes, quiet, &new_suns_cap, old_build_slab, old_suns_cap,
                                 old_build_bytes, &build_adopted, reuse_suns, old_build_gen, old_build_exp);
    }
    /* An adopted slab B is still the live tree's: no rollback or release below may free it. */
    auto restore_old_slabs = [&]() {
        soa_ = old_soa;
        soa_walk_slab_     = old_walk_slab;
        soa_build_slab_    = old_build_slab;
        soa_foreign_slab_  = old_foreign_slab;
        soa_nextnode_slab_ = old_nextnode_slab;
        soa_walk_ipc_gen_    = old_walk_gen;
        soa_build_ipc_gen_   = old_build_gen;
        soa_foreign_ipc_gen_ = old_foreign_gen;
        soa_walk_ipc_exported_    = old_walk_exp;
        soa_build_ipc_exported_   = old_build_exp;
        soa_foreign_ipc_exported_ = old_foreign_exp;
        soa_suns_cap_ = old_suns_cap;
    };
    auto drop_new_slabs = [&]() {
        if(build_adopted) {soa_build_slab_ = NULL; soa_build_ipc_gen_ = 0; soa_build_ipc_exported_ = 0;}
        free_arrays_(/*invalidate_stamps=*/false);
        soa_build_bytes_ = old_build_bytes;
        g_s3_slabs_host_touched.fetch_or(old_s3_touched, std::memory_order_relaxed);
    };
    if(!alloc_ok)
    {
        drop_new_slabs();                          /* drop the partially-allocated new slabs only */
        restore_old_slabs();                       /* the tree's mirror is untouched and still current */
        return 0;
    }
    const struct gpu_gravity_tree_soa_t new_soa = soa_;
    void *const new_walk_slab     = soa_walk_slab_;
    void *const new_build_slab    = soa_build_slab_;
    void *const new_foreign_slab  = soa_foreign_slab_;
    int  *const new_nextnode_slab = soa_nextnode_slab_;
    const uint64_t new_walk_gen    = soa_walk_ipc_gen_;
    const uint64_t new_build_gen   = soa_build_ipc_gen_;
    const uint64_t new_foreign_gen = soa_foreign_ipc_gen_;
    const int new_walk_exp    = soa_walk_ipc_exported_;
    const int new_build_exp   = soa_build_ipc_exported_;
    const int new_foreign_exp = soa_foreign_ipc_exported_;

    /* Pre-construct fence labels before submitting async D2D copies so no std::string
     * allocation can throw after work has been enqueued on grow_exec. */
    std::string fence_label, rollback_label;
    try {
        fence_label.assign("gpu_gravity_tree_grow_foreign");
        rollback_label.assign("gpu_gravity_tree_grow_foreign_rollback");
    } catch(...) {
        soa_ = new_soa;
        soa_walk_slab_     = new_walk_slab;
        soa_build_slab_    = new_build_slab;
        soa_foreign_slab_  = new_foreign_slab;
        soa_nextnode_slab_ = new_nextnode_slab;
        drop_new_slabs();
        restore_old_slabs();
        return 0;
    }

    /* Single fused alignment-safe device copy kernel replacing ~45 separate hipMemcpyAsync calls
     * across live SoA ranges, with one fence before freeing old_soa. Max live descriptors <= 67
     * (bounded by kTreeSoaMaxGrowCopies = 80; POD fits comfortably under 4 KiB CUDA/HIP kernarg limits). */
    Kokkos::DefaultExecutionSpace grow_exec;
    int copy_ok = 1;
    try {
    TreeSoaGrowCopyList copy_list{};
    copy_list.chunk_prefix[0] = 0;
    auto flush_copy_list = [&]() {
        const int total_chunks = copy_list.chunk_prefix[copy_list.n];
        if(!copy_ok || total_chunks <= 0) {
            copy_list.n = 0;
            copy_list.chunk_prefix[0] = 0;
            return;
        }
        const TreeSoaGrowCopyList batch = copy_list;
        copy_list.n = 0;
        copy_list.chunk_prefix[0] = 0;
        if(gizmo_gpu_default_space_is_host()) {
            Kokkos::parallel_for("gpu_gravity_tree_grow_copy",
                                 Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(grow_exec, 0, total_chunks),
                                 KOKKOS_LAMBDA(const int chunk_id) {
                int lo = 0, hi = batch.n;
                while(lo + 1 < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if(batch.chunk_prefix[mid] <= chunk_id) {lo = mid;} else {hi = mid;}
                }
                const auto &desc = batch.d[lo];
                const size_t off = (size_t)(chunk_id - batch.chunk_prefix[lo]) * kTreeSoaGrowChunkBytes;
                const size_t rem = (desc.bytes - off < kTreeSoaGrowChunkBytes) ? (desc.bytes - off) : kTreeSoaGrowChunkBytes;
                memcpy(desc.dst + off, desc.src + off, rem);
            });
        } else {
            using GrowTeam = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
            Kokkos::parallel_for("gpu_gravity_tree_grow_copy", GrowTeam(grow_exec, total_chunks, 256),
                                 KOKKOS_LAMBDA(const GrowTeam::member_type &team) {
                const int chunk_id = team.league_rank();
                int lo = 0, hi = batch.n;
                while(lo + 1 < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if(batch.chunk_prefix[mid] <= chunk_id) {lo = mid;} else {hi = mid;}
                }
                const auto &desc = batch.d[lo];
                const size_t off = (size_t)(chunk_id - batch.chunk_prefix[lo]) * kTreeSoaGrowChunkBytes;
                const size_t rem = (desc.bytes - off < kTreeSoaGrowChunkBytes) ? (desc.bytes - off) : kTreeSoaGrowChunkBytes;
                char *const dst = desc.dst + off;
                const char *const src = desc.src + off;
                const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
                if((align_bits & 7ULL) == 0ULL) {
                    const size_t n8 = rem >> 3;
                    uint64_t *const d8 = reinterpret_cast<uint64_t *>(dst);
                    const uint64_t *const s8 = reinterpret_cast<const uint64_t *>(src);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n8), [&](const size_t i) {d8[i] = s8[i];});
                    const size_t tail0 = n8 << 3;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rem - tail0),
                                         [&](const size_t t) {dst[tail0 + t] = src[tail0 + t];});
                } else if((align_bits & 3ULL) == 0ULL) {
                    const size_t n4 = rem >> 2;
                    uint32_t *const d4 = reinterpret_cast<uint32_t *>(dst);
                    const uint32_t *const s4 = reinterpret_cast<const uint32_t *>(src);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n4), [&](const size_t i) {d4[i] = s4[i];});
                    const size_t tail0 = n4 << 2;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rem - tail0),
                                         [&](const size_t t) {dst[tail0 + t] = src[tail0 + t];});
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rem), [&](const size_t i) {dst[i] = src[i];});
                }
            });
        }
    };
    auto copy_soa_bytes = [&](void *dst_p, const void *src_p, size_t nbytes) {
        if(!dst_p || !src_p || nbytes == 0 || !copy_ok) {return;}
        const size_t nchunks_sz = (nbytes + kTreeSoaGrowChunkBytes - 1ULL) / kTreeSoaGrowChunkBytes;
        if(nchunks_sz > (size_t) INT_MAX) {copy_ok = 0; return;}
        if(copy_list.n >= kTreeSoaMaxGrowCopies ||
           nchunks_sz > (size_t)(INT_MAX - copy_list.chunk_prefix[copy_list.n])) {
            flush_copy_list();
        }
        const int prev = copy_list.chunk_prefix[copy_list.n];
        copy_list.d[copy_list.n] = {(char *) dst_p, (const char *) src_p, nbytes};
        copy_list.n++;
        copy_list.chunk_prefix[copy_list.n] = prev + (int) nchunks_sz;
    };
    /* GIZMO_SOA_COPY copies the first `count` elements (local-only fields; an adopted slab B is skipped
     * since source and destination are the same memory); GIZMO_SOA_COPY_LIVE copies the two live node
     * ranges of an n-sized field with `w` elements per node. */
#define GIZMO_SOA_COPY(field, count) \
    do { if(new_soa.field && old_soa.field && (const void *) new_soa.field != (const void *) old_soa.field && (count) > 0) \
             {copy_soa_bytes(new_soa.field, old_soa.field, (size_t)(count) * sizeof(*new_soa.field));} } while(0)
#define GIZMO_SOA_COPY_LIVE_W(field, w) \
    do { if(new_soa.field && old_soa.field) { \
             if(n_loc > 0) {copy_soa_bytes(new_soa.field, old_soa.field, (size_t) n_loc * (size_t)(w) * sizeof(*new_soa.field));} \
             if(n_old > n_fgn0) {copy_soa_bytes(new_soa.field + (size_t) n_fgn0 * (size_t)(w), old_soa.field + (size_t) n_fgn0 * (size_t)(w), \
                                                (size_t)(n_old - n_fgn0) * (size_t)(w) * sizeof(*new_soa.field));} } } while(0)
#define GIZMO_SOA_COPY_LIVE(field) GIZMO_SOA_COPY_LIVE_W(field, 1)
    GIZMO_SOA_COPY_LIVE(center);
    GIZMO_SOA_COPY_LIVE(len);
    GIZMO_SOA_COPY_LIVE(s);
    GIZMO_SOA_COPY_LIVE(mass);
    GIZMO_SOA_COPY_LIVE(sibling);
    GIZMO_SOA_COPY_LIVE(nextnode);
    GIZMO_SOA_COPY_LIVE(father);
    GIZMO_SOA_COPY_LIVE(bitflags);
    GIZMO_SOA_COPY_LIVE(maxsoft);
    GIZMO_SOA_COPY_LIVE(N_part);
    {
        int suns_copy = (MaxNodes < n_old) ? MaxNodes : n_old;
        if(live_split && n_loc < suns_copy) {suns_copy = n_loc;}   /* local-only: the live tree */
        if(old_suns_cap > 0 && old_suns_cap < suns_copy) {suns_copy = old_suns_cap;}
        if(new_suns_cap < suns_copy) {suns_copy = new_suns_cap;}
        GIZMO_SOA_COPY(suns_backup, (long) suns_copy * 8);
        GIZMO_SOA_COPY(hmax_per_type, (long) suns_copy * 6);
        /* the local pending-kick state is canonical while the host AoS is retired */
        GIZMO_SOA_COPY(dp,            suns_copy);
        GIZMO_SOA_COPY(ti_lastkicked, suns_copy);
        GIZMO_SOA_COPY(flag,          suns_copy);
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        GIZMO_SOA_COPY(rt_dp,         suns_copy);
#endif
#ifdef DM_SCALARFIELD_SCREENING
        GIZMO_SOA_COPY(dp_dm,         suns_copy);
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        GIZMO_SOA_COPY(sink_dp,       suns_copy);
#endif
    }
    /* foreign_leaf_* are deliberately NOT copied: they describe the previous import, which the
     * scatter overwrites for every slot it installs. */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    GIZMO_SOA_COPY_LIVE(gasmass);
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    GIZMO_SOA_COPY(dustmass, n_old);
#endif
#ifdef RT_USE_GRAVTREE
    GIZMO_SOA_COPY_LIVE_W(stellar_lum, N_RT_FREQ_BINS);
#ifdef CHIMES_STELLAR_FLUXES
    GIZMO_SOA_COPY_LIVE_W(chimes_stellar_lum_G0, CHIMES_LOCAL_UV_NBINS);
    GIZMO_SOA_COPY_LIVE_W(chimes_stellar_lum_ion, CHIMES_LOCAL_UV_NBINS);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    GIZMO_SOA_COPY_LIVE(rt_source_lum_s);
    GIZMO_SOA_COPY_LIVE(rt_source_lum_vs);
#endif
#ifdef SINK_PHOTONMOMENTUM
    GIZMO_SOA_COPY_LIVE(sink_lum);
    GIZMO_SOA_COPY_LIVE(sink_lum_grad);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    GIZMO_SOA_COPY_LIVE(cr_injection);
#endif
#ifdef SINK_CALC_DISTANCES
    GIZMO_SOA_COPY_LIVE(sink_mass);
    GIZMO_SOA_COPY_LIVE(sink_pos);
#if defined(SINK_NODE_MOTION_TRACKED)
    GIZMO_SOA_COPY_LIVE(sink_vel);
#endif
#if defined(SPECIAL_POINT_MOTION)
    GIZMO_SOA_COPY_LIVE(sink_acc);
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    GIZMO_SOA_COPY_LIVE(N_SINK);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    GIZMO_SOA_COPY_LIVE(MaxFeedbackVel);
#endif
#endif
    GIZMO_SOA_COPY_LIVE(node_vs);
    GIZMO_SOA_COPY_LIVE(hmax);
    GIZMO_SOA_COPY_LIVE(vmax);
    GIZMO_SOA_COPY_LIVE(divVmax);
    GIZMO_SOA_COPY_LIVE(node_ti);   /* MUST pair with len across a grow: uninitialised
                                         garbage >= ti_now silently disables widening */
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    GIZMO_SOA_COPY_LIVE_W(tidal_tensorps, 6);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    GIZMO_SOA_COPY_LIVE(mass_dm);
    GIZMO_SOA_COPY_LIVE(s_dm);
    GIZMO_SOA_COPY_LIVE(vs_dm);
#endif
#undef GIZMO_SOA_COPY
#undef GIZMO_SOA_COPY_LIVE
#undef GIZMO_SOA_COPY_LIVE_W

    flush_copy_list();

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
        soa_walk_slab_     = new_walk_slab;
        soa_build_slab_    = new_build_slab;
        soa_foreign_slab_  = new_foreign_slab;
        soa_nextnode_slab_ = new_nextnode_slab;
        drop_new_slabs();
        restore_old_slabs();
        return 0;
    }

    soa_ = old_soa;    /* release the superseded slabs through the one function that knows them */
    soa_walk_slab_     = old_walk_slab;
    soa_build_slab_    = build_adopted ? NULL : old_build_slab;   /* an adopted slab B lives on in new_soa */
    soa_foreign_slab_  = old_foreign_slab;
    soa_nextnode_slab_ = old_nextnode_slab;
    soa_walk_ipc_gen_    = old_walk_gen;
    soa_build_ipc_gen_   = build_adopted ? 0 : old_build_gen;
    soa_foreign_ipc_gen_ = old_foreign_gen;
    soa_walk_ipc_exported_    = old_walk_exp;
    soa_build_ipc_exported_   = build_adopted ? 0 : old_build_exp;
    soa_foreign_ipc_exported_ = old_foreign_exp;
    free_arrays_();
    soa_ = new_soa;
    soa_walk_slab_     = new_walk_slab;
    soa_build_slab_    = new_build_slab;
    soa_foreign_slab_  = new_foreign_slab;
    soa_nextnode_slab_ = new_nextnode_slab;
    soa_walk_ipc_gen_    = new_walk_gen;
    soa_build_ipc_gen_   = new_build_gen;
    soa_foreign_ipc_gen_ = new_foreign_gen;
    soa_walk_ipc_exported_    = new_walk_exp;
    soa_build_ipc_exported_   = new_build_exp;
    soa_foreign_ipc_exported_ = new_foreign_exp;
    soa_capacity_ = backing_nodes;
    soa_capacity_unpadded_ = min_nodes;
    soa_suns_cap_ = new_suns_cap;
    soa_valid_    = 1;
    return 1;
}

extern "C" void gpu_gravity_tree_prefetch_foreign_soa(int foreign_start, int n_foreign)
{
    if(n_foreign <= 0 || foreign_start < 0 || !soa_.center || MaxNodes < 0) {return;}
    const long long start_slot = (long long) MaxNodes + (long long) foreign_start;
    if(start_slot >= (long long) soa_capacity_) {return;}
    long long count = (long long) n_foreign;
    if(start_slot + count > (long long) soa_capacity_) {count = (long long) soa_capacity_ - start_slot;}
    if(count <= 0) {return;}
    if(tree_slab_is_raw_ipc_()) {
        if(soa_.nextnode) {
            void *p = (void *)((char *) soa_.nextnode + (size_t) start_slot * sizeof(int));
            size_t l = (size_t) count * sizeof(int);
            gizmo_gpu_prefetch_shared_to_device(1, &p, &l, "foreign gravity tree nextnode");
        }
        return;
    }

    void *ptrs[40];
    size_t lens[40];
    int nr = 0;
    auto push_rng = [&](void *base, size_t elem_sz, long long elem_off, long long elem_cnt) {
        if(!base || elem_cnt <= 0 || nr >= 40) {return;}
        ptrs[nr] = (void *)((char *) base + (size_t) elem_off * elem_sz);
        lens[nr] = (size_t) elem_cnt * elem_sz;
        nr++;
    };

    push_rng(soa_.center,   sizeof(Vec3<MyFloat>),     start_slot, count);
    push_rng(soa_.len,      sizeof(MyFloat),           start_slot, count);
    push_rng(soa_.s,        sizeof(Vec3<MyGravFloat>), start_slot, count);
    push_rng(soa_.mass,     sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.sibling,  sizeof(int),               start_slot, count);
    push_rng(soa_.nextnode, sizeof(int),               start_slot, count);
    push_rng(soa_.bitflags, sizeof(unsigned int),      start_slot, count);
    push_rng(soa_.maxsoft,  sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.N_part,   sizeof(long),              start_slot, count);
    push_rng(soa_.node_vs,  sizeof(Vec3<MyGravFloat>), start_slot, count);
    push_rng(soa_.vmax,     sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.node_ti,  sizeof(integertime),       start_slot, count);

    if(soa_.foreign_leaf_cap > foreign_start) {
        long long fcnt = (long long) n_foreign;
        if(foreign_start + fcnt > (long long) soa_.foreign_leaf_cap) {
            fcnt = (long long) soa_.foreign_leaf_cap - foreign_start;
        }
        push_rng(soa_.foreign_leaf_tag,  sizeof(int),     foreign_start, fcnt);
        push_rng(soa_.foreign_leaf_type, sizeof(int),     foreign_start, fcnt);
        push_rng(soa_.foreign_leaf_zeta, sizeof(MyFloat), foreign_start, fcnt);
        push_rng(soa_.foreign_leaf_soft, sizeof(MyFloat), foreign_start, fcnt);
    }

#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    push_rng(soa_.gasmass, sizeof(MyGravFloat), start_slot, count);
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    push_rng(soa_.dustmass, sizeof(MyGravFloat), start_slot, count);
#endif
#ifdef RT_USE_GRAVTREE
    push_rng(soa_.stellar_lum, (size_t) N_RT_FREQ_BINS * sizeof(MyGravFloat), start_slot, count);
#ifdef CHIMES_STELLAR_FLUXES
    push_rng(soa_.chimes_stellar_lum_G0,  (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double), start_slot, count);
    push_rng(soa_.chimes_stellar_lum_ion, (size_t) CHIMES_LOCAL_UV_NBINS * sizeof(double), start_slot, count);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    push_rng(soa_.rt_source_lum_s,  sizeof(Vec3<MyGravFloat>), start_slot, count);
    push_rng(soa_.rt_source_lum_vs, sizeof(Vec3<MyGravFloat>), start_slot, count);
#endif
#ifdef SINK_PHOTONMOMENTUM
    push_rng(soa_.sink_lum,      sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.sink_lum_grad, sizeof(Vec3<MyGravFloat>), start_slot, count);
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    push_rng(soa_.cr_injection, sizeof(MyGravFloat), start_slot, count);
#endif
#ifdef SINK_CALC_DISTANCES
    push_rng(soa_.sink_mass, sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.sink_pos,  sizeof(Vec3<MyGravFloat>), start_slot, count);
#if defined(SINK_NODE_MOTION_TRACKED)
    push_rng(soa_.sink_vel, sizeof(Vec3<MyGravFloat>), start_slot, count);
    push_rng(soa_.N_SINK,   sizeof(int),               start_slot, count);
#endif
#if defined(SPECIAL_POINT_MOTION)
    push_rng(soa_.sink_acc, sizeof(Vec3<MyGravFloat>), start_slot, count);
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    push_rng(soa_.MaxFeedbackVel, sizeof(MyGravFloat), start_slot, count);
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    push_rng(soa_.tidal_tensorps, 6ULL * sizeof(MyGravFloat), start_slot, count);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    push_rng(soa_.mass_dm, sizeof(MyGravFloat),       start_slot, count);
    push_rng(soa_.s_dm,    sizeof(Vec3<MyGravFloat>), start_slot, count);
    push_rng(soa_.vs_dm,   sizeof(Vec3<MyGravFloat>), start_slot, count);
#endif

    if(nr > 0) {
        gizmo_gpu_prefetch_shared_to_device(nr, ptrs, lens, "foreign gravity tree SoA");
    }
}

extern "C" int gpu_tree_uses_staged_aos_writeback(void)
{
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    return 0;
#else
    return (gizmo_gpu_is_host_backend() == 0 && gizmo_gpu_memory_is_host_coherent() == 0) ? 1 : 0;
#endif
}

/* ============================================================================
 * HOST AoS LEASE (see gpu_gravity_tree.h).  One record: the tree generation whose AoS
 * the build left unwritten, keyed -- like the foreign-range lease in let_pack.cc -- on
 * the node arrays and the mirror it describes, so a rebuild, a reallocation or a mirror
 * grow can never leave a stale "unwritten" claim standing over a different tree.
 * ========================================================================== */
static int         g_host_aos_stale       = 0;
static long        g_host_aos_stale_gen   = -1;
static const void *g_host_aos_stale_nodes = NULL;
static int         g_host_aos_stale_n     = 0;

enum { HOST_AOS_SITE_MAX = 32 };
static struct {const char *site; long long materialized; double seconds;} g_host_aos_sites[HOST_AOS_SITE_MAX];
static int       g_host_aos_nsites = 0;
static long long g_host_aos_mat_total = 0;
static unsigned long long g_host_aos_retired_builds = 0;

extern "C" unsigned long long gpu_gravity_tree_aos_retired_builds(void)
{
    return g_host_aos_retired_builds;
}

extern "C" int gpu_gravity_tree_aos_canonical_retired(void)
{
#if defined(GRAVITY_MIXED_PRECISION)
    return 0;   /* a single-precision mirror cannot hold the double-precision tree losslessly */
#else
    static_assert(std::is_same<MyGravFloat, MyFloat>::value, "the canonical mirror must carry the AoS precision");
    return !gizmo_gpu_default_space_is_host();
#endif
}

extern "C" unsigned int gpu_gravity_tree_slabs_need_s3_prefetch(void)
{
    if(tree_slab_is_raw_ipc_()) {
        /* walk/build/foreign slabs live in raw DeviceSpace (zero XNACK migration).
         * Only the tiny SharedSpace Nextnode + node_nextnode slabs can ever need prefetch. */
        return g_s3_slabs_host_touched.load(std::memory_order_relaxed) & GIZMO_TREE_S3_PF_NEXTNODE;
    }
#if GPU_TREE_STORAGE_PLACEMENT == GRAV_TREE_PLACEMENT_DEVICE
    if(!gpu_gravity_tree_host_aos_stale()) {return GIZMO_TREE_S3_PF_ALL;}
    return g_s3_slabs_host_touched.load(std::memory_order_relaxed) & GIZMO_TREE_S3_PF_ALL;
#else
    return GIZMO_TREE_S3_PF_ALL;
#endif
}

/* The record is live while it describes the tree in hand: the same node arrays, a held mirror, and the
 * generation it was made for -- which force_treebuild publishes only at its end, so while the build
 * that made it is still running the published generation is one behind.  Every build clears the record
 * as it starts (gpu_nextnode_backup_suns), so the one-behind case can only be that build.  The mirror
 * is reallocated only before a build (acquire) or grown with its local prefix copied (grow_foreign);
 * neither changes what the record means. */
static int host_aos_record_live_(void)   /* pure: it is asked from threaded walkers too */
{
    if(!g_host_aos_stale) {return 0;}
    const long gen = force_treebuild_generation();
    return (g_host_aos_stale_gen == gen || g_host_aos_stale_gen == gen + 1) && g_host_aos_stale_nodes == (const void *) Nodes_base
           && soa_valid_ && soa_.center;
}

extern "C" int gpu_gravity_tree_host_aos_stale(void) {return host_aos_record_live_();}

extern "C" int gpu_gravity_tree_mirror_canonical(void)
{
    return host_aos_record_live_() && soa_.dp && soa_.ti_lastkicked && soa_.flag && soa_.mass && soa_.divVmax
           && soa_.hmax_per_type && Numnodestree <= soa_.hmax_per_type_cap;
}

/* A build begins: whatever the previous tree's record said, the node arrays are being rewritten. */
static void host_aos_forget_(void) {g_host_aos_stale = 0;}

extern "C" void gpu_gravity_tree_mark_host_aos_stale(void)
{
    if(!gpu_gravity_tree_aos_canonical_retired()) {return;}
    /* The build's deferred (complete=0) kernels finish here on the default stream, as they did inside the writeback this replaces. */
    try {Kokkos::DefaultExecutionSpace{}.fence("gpu_gravity_tree_mark_host_aos_stale");} catch(...) {
        gizmo_request_controlled_stop(913122, "tree build kernels failed before retiring the host AoS", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(gizmo_gpu_check_last_error("gpu_gravity_tree_mark_host_aos_stale", 0) != 0) {
        gizmo_request_controlled_stop(913122, "tree build kernels failed before retiring the host AoS", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    /* Called inside force_treebuild, before the build publishes its generation (forcetree.cc bumps it
     * after the LET and pseudo exchanges), so the record names the generation about to be published. */
    g_host_aos_stale       = 1;
    g_host_aos_stale_gen   = force_treebuild_generation() + 1;
    g_host_aos_stale_nodes = (const void *) Nodes_base;
    g_host_aos_stale_n     = Numnodestree;
    g_host_aos_retired_builds++;
}

extern "C" void gpu_gravity_tree_mark_host_aos_stale_same_gen(void)
{
    if(!gpu_gravity_tree_aos_canonical_retired()) {return;}
    try {Kokkos::DefaultExecutionSpace{}.fence("gpu_gravity_tree_mark_host_aos_stale_same_gen");} catch(...) {
        gizmo_request_controlled_stop(913122, "tree refit kernels failed before retiring the host AoS", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(gizmo_gpu_check_last_error("gpu_gravity_tree_mark_host_aos_stale_same_gen", 0) != 0) {
        gizmo_request_controlled_stop(913122, "tree refit kernels failed before retiring the host AoS", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    g_host_aos_stale       = 1;
    g_host_aos_stale_gen   = force_treebuild_generation();
    g_host_aos_stale_nodes = (const void *) Nodes_base;
    g_host_aos_stale_n     = Numnodestree;
}

extern "C" void gpu_gravity_tree_retag_host_aos_stale_generation(long expected_gen, long new_gen)
{
    if(g_host_aos_stale && g_host_aos_stale_gen == expected_gen
       && g_host_aos_stale_nodes == (const void *) Nodes_base) {
        g_host_aos_stale_gen = new_gen;
    }
}

/* A foreign-slot grow preserves the canonical local SoA prefix. */
extern "C" void gpu_gravity_tree_rebind_stale_aos(void)
{
    g_host_aos_stale_nodes = Nodes_base;
}

static void host_aos_count_site_(const char *site, double seconds)
{
    g_host_aos_mat_total++;
    for(int s = 0; s < g_host_aos_nsites; s++) {
        if(g_host_aos_sites[s].site == site || (site && g_host_aos_sites[s].site && !strcmp(g_host_aos_sites[s].site, site))) {
            g_host_aos_sites[s].materialized++; g_host_aos_sites[s].seconds += seconds; return;
        }
    }
    if(g_host_aos_nsites < HOST_AOS_SITE_MAX) {
        g_host_aos_sites[g_host_aos_nsites].site = site ? site : "(unnamed)";
        g_host_aos_sites[g_host_aos_nsites].materialized = 1;
        g_host_aos_sites[g_host_aos_nsites].seconds = seconds;
        g_host_aos_nsites++;
    }
}

extern "C" int gpu_gravity_tree_ensure_host_aos(const char *site)
{
    /* Drain any pending async top-bounds raise before host AoS materialization or host reads. */
    gpu_top_bounds_drain_async();
    /* LOCAL range only: the foreign range keeps its own lease (let_ensure_foreign_aos_materialized), taken by
     * the readers that descend imported nodes, so a local reader never pays for the foreign copy. */
    if(!host_aos_record_live_()) {return 1;}
#ifdef _OPENMP
    if(omp_in_parallel()) {
        /* The region's other threads would read the unwritten AoS before any deferred stop is seen, so a
         * caller that did not take the lease before its region is a hard bug, not a recoverable state. */
        printf("Task=%d gpu_gravity_tree_ensure_host_aos(%s): called inside a threaded region while the host tree is unwritten; "
               "the lease must be taken before the region\n", ThisTask, site ? site : "?");
        fflush(stdout);
        gizmo_fatal_hard_exit_reviewed(913120, "host AoS lease taken inside a threaded region", __FILE__, __LINE__, __FUNCTION__);
    }
#endif
    const double t0 = my_second();
    const int n = g_host_aos_stale_n;
    /* Every node the mirror holds for this tree, with its canonical drift/kick state. */
    if(gpu_tree_writeback_all_to_aos_staged(n, /*include_hmax_per_type=*/1, /*complete=*/1) != 0 &&
       (gizmo_controlled_stop_local_reason() || gpu_tree_materialize_aos_direct(n) != 0)) {
        printf("Task=%d gpu_gravity_tree_ensure_host_aos(%s): materializing %d nodes from the mirror failed\n",
               ThisTask, site ? site : "?", n);
        fflush(stdout);
        gizmo_request_controlled_stop(913121, "host AoS materialization from the tree mirror failed", __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    g_host_aos_stale = 0;   /* from here to the next build the AoS is canonical and the legacy paths own it */
    gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_WALK | GIZMO_TREE_S3_PF_FOREIGN);
    host_aos_count_site_(site, timediff(t0, my_second()));
    return 1;
}

extern "C" void gpu_gravity_tree_host_aos_diag(void)
{
#ifdef OTH_P0_SCOREBOARD   /* a scoreboard diagnostic: silent in production builds (the counters still run) */
    static long long g_host_aos_mat_reported = 0;
    if(ThisTask != 0 || !gpu_gravity_tree_aos_canonical_retired() || g_host_aos_mat_total == g_host_aos_mat_reported) {return;}
#ifndef OUTPUT_TIMING_BREAKDOWN
    if(g_host_aos_mat_total - g_host_aos_mat_reported < 100) {return;}   /* as the tree-update diagnostic: every 100 */
#endif
    g_host_aos_mat_reported = g_host_aos_mat_total;
    printf(" ..host AoS lease rank0: %llu retired builds, %lld materializations:", g_host_aos_retired_builds, g_host_aos_mat_total);
    for(int s = 0; s < g_host_aos_nsites; s++) {
        printf(" %s=%lld(%.3fs)", g_host_aos_sites[s].site, g_host_aos_sites[s].materialized, g_host_aos_sites[s].seconds);
    }
    printf("\n");
#endif
}

/* O(1) mirror read: one pack kernel into a device record, one D2H copy.  The record lives as long as the
 * mirror (released with it). */
static struct gpu_tree_node_view_t *g_node_view_dev = NULL;

extern "C" int gpu_gravity_tree_read_node_soa(int no, struct gpu_tree_node_view_t *out)
{
    const int k = gpu_gravity_tree_mirror_slot(no);
    if(k < 0 || !out || !soa_valid_ || !soa_.center || !soa_.len || !soa_.s || !soa_.mass || !soa_.bitflags
       || !soa_.sibling || !soa_.nextnode || !soa_.father || !soa_.maxsoft || !soa_.N_part || !soa_.hmax || !soa_.vmax
       || !soa_.node_ti) {return 1;}
    if(!g_node_view_dev) {
        g_node_view_dev = (struct gpu_tree_node_view_t *) gizmo_gpu_alloc_device(sizeof(struct gpu_tree_node_view_t), "tree_node_view");
        if(!g_node_view_dev) {return 1;}
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    struct gpu_tree_node_view_t *r = g_node_view_dev;
    try {
        Kokkos::parallel_for("gpu_tree_read_node_soa", 1, KOKKOS_LAMBDA(int) {
            r->center = m.center[k]; r->len = m.len[k];
            r->s = Vec3<MyFloat>{(MyFloat) m.s[k][0], (MyFloat) m.s[k][1], (MyFloat) m.s[k][2]};
            r->mass = (MyFloat) m.mass[k]; r->maxsoft = (MyFloat) m.maxsoft[k];
            r->hmax = (MyFloat) m.hmax[k]; r->vmax = (MyFloat) m.vmax[k];
            r->N_part = m.N_part[k]; r->bitflags = m.bitflags[k];
            r->sibling = m.sibling[k]; r->nextnode = m.nextnode[k]; r->father = m.father[k];
            r->ti_current = m.node_ti[k];
        });
        Kokkos::fence("gpu_tree_read_node_soa");
    } catch(...) {return 1;}
    if(gizmo_gpu_check_last_error("gpu_tree_read_node_soa", 1) != 0) {return 1;}
    gizmo_gpu_copy_to_host(out, r, sizeof(*out));
    return 0;
}

void gpu_force_kick_trim_children(int n);

extern "C" int gpu_gravity_tree_trim_top_seed()
{
    if(!g_seed_device) {return 0;}
    release_relative_seed();
    return 1;
}

extern "C" int gpu_gravity_tree_read_root_count(long *count)
{
    return !soa_.N_part || !gizmo_gpu_copy_from_device_staged(count, soa_.N_part, sizeof(*count));
}

static void tree_dev_helpers_release_(void);

extern "C" void gpu_gravity_tree_release(void)
{
    gpu_force_kick_trim_children(0);
    (void) gpu_let_install_soa_async_drain_all();
    host_aos_forget_();   /* the mirror that held the canonical tree is going away with the node arrays */
    if(g_node_view_dev) {gizmo_gpu_free_device(g_node_view_dev); g_node_view_dev = NULL;}
    tree_dev_helpers_release_();
    free_arrays_();   /* invalidates the drift stamp (SSOT inside free_arrays_) */
    gpu_gravity_tree_seed_host_release_();
    release_relative_seed();
    soa_capacity_ = soa_capacity_unpadded_ = 0;
    soa_valid_    = 0;
    gpu_force_drift_release();
    gpu_moment_refresh_release();
    gpu_gravtree_tables_release();
}

extern "C" void gpu_gravity_tree_retire(void)
{
    gpu_force_kick_trim_children(0);
    gpu_gravity_soa_invalidate_drift_stamp_();
    gpu_gravity_soa_invalidate_born_stamp_();
    host_aos_forget_();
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
    gpu_force_kick_trim_children(Numnodestree);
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
    if(Nextnode_host != NULL && Nextnode_host != soa_.nextnode_aux) {
        gpu_gravity_tree_note_slabs_host_touched(GIZMO_TREE_S3_PF_NEXTNODE);
    }
    soa_.nextnode_aux      = Nextnode_host;
    soa_.nextnode_aux_size = n;
}

extern "C" struct gpu_gravity_tree_soa_t *gpu_gravity_tree_soa(void) {return soa_valid_ ? &soa_ : NULL;}
extern "C" int gpu_gravity_tree_capacity(void)                       {return soa_capacity_;}
extern "C" int gpu_gravity_tree_capacity_unpadded(void)              {return soa_capacity_unpadded_;}
extern "C" int gpu_gravity_tree_foreign_leaf_cap(void)               {return soa_.foreign_leaf_cap;}
extern "C" int gpu_gravity_tree_valid(void)                          {return soa_valid_;}

extern "C" int gpu_gravity_tree_get_slab_desc(struct gpu_gravity_tree_slab_desc_t *out)
{
    if(!out) {return 0;}
    memset(out, 0, sizeof(*out));
    if(!soa_valid_ || !soa_walk_slab_ || !soa_build_slab_ || !soa_nextnode_slab_ || soa_capacity_ <= 0 || soa_suns_cap_ <= 0) {return 0;}
    size_t w_bytes = 0, b_bytes = 0, f_bytes = 0;
    const int fcap = soa_.foreign_leaf_cap;
    if(!tree_soa_layout_(soa_capacity_, soa_suns_cap_, fcap, &w_bytes, &b_bytes, &f_bytes, NULL, NULL, NULL, NULL)) {return 0;}
    if(f_bytes > 0 && !soa_foreign_slab_) {return 0;}
    out->walk_slab      = soa_walk_slab_;
    out->walk_bytes     = w_bytes;
    out->walk_hot_bytes = (soa_.father && (const char *) soa_.father >= (const char *) soa_walk_slab_)
                              ? (size_t) ((const char *) soa_.father - (const char *) soa_walk_slab_)
                              : w_bytes;
    out->build_slab     = soa_build_slab_;
    out->build_bytes   = b_bytes;
    out->foreign_slab  = soa_foreign_slab_;
    out->foreign_bytes = f_bytes;
    out->node_nextnode_slab  = soa_nextnode_slab_;
    out->node_nextnode_bytes = (size_t) soa_capacity_ * sizeof(int);
    out->walk_ipc_gen        = soa_walk_ipc_gen_;
    out->build_ipc_gen       = soa_build_ipc_gen_;
    out->foreign_ipc_gen     = soa_foreign_ipc_gen_;
    out->slabs_are_raw_ipc   = tree_slab_is_raw_ipc_() ? 1 : 0;
    out->nnodes        = soa_capacity_;
    out->suns_cap      = soa_suns_cap_;
    out->foreign_cap   = fcap;
    return 1;
}

extern "C" int gpu_gravity_tree_walk_hot_field_spans(int n, int suns_cap, int foreign_cap,
                                                     struct gpu_gravity_tree_walk_field_span_t *out, int max_out)
{
    if(n <= 0 || suns_cap <= 0 || foreign_cap < 0) {return -1;}
    int n_hot = 0;
    if(!tree_soa_layout_ex_(n, suns_cap, foreign_cap, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                            out, &n_hot, max_out)) {return -1;}
    return n_hot;
}

extern "C" int gpu_gravity_tree_rebind_soa(int n, int suns_cap, int foreign_cap,
                                           void *walk_base, void *build_base, void *foreign_base,
                                           int *node_nextnode_base, int *nextnode_aux,
                                           struct gpu_gravity_tree_soa_t *out_soa)
{
    if(!out_soa || !walk_base || !build_base || !node_nextnode_base || !nextnode_aux || n <= 0 || suns_cap <= 0 || foreign_cap < 0) {return 0;}
    if(foreign_cap > 0 && !foreign_base) {return 0;}
    memset(out_soa, 0, sizeof(*out_soa));
    if(!tree_soa_layout_(n, suns_cap, foreign_cap, NULL, NULL, NULL, out_soa, walk_base, build_base, foreign_base)) {return 0;}
    out_soa->nnodes       = n;
    out_soa->nextnode     = node_nextnode_base;
    out_soa->nextnode_aux = nextnode_aux;
    return 1;
}

/* ============================================================================
 * Device-safe O(1)/O(depth) single-node and ancestor-chain helpers for raw
 * DeviceSpace TreeSoA (zero host derefs, zero XNACK prefetch storms).
 * ========================================================================== */
static std::mutex g_tree_dev_helper_mutex;
static struct GpuTreeChainNode *g_tree_chain_dev_ = NULL;
static int                      g_tree_chain_cap_ = 0;
static int                     *g_tree_chain_cnt_dev_ = NULL;
static struct ModeBHostNode    *g_tree_modeb_node_dev_ = NULL;
static MyFloat                 *g_tree_scalar_mf_dev_ = NULL;

static void tree_dev_helpers_release_(void)
{
    if(g_tree_chain_dev_)      {gizmo_gpu_free_device(g_tree_chain_dev_);      g_tree_chain_dev_ = NULL; g_tree_chain_cap_ = 0;}
    if(g_tree_chain_cnt_dev_)  {gizmo_gpu_free_device(g_tree_chain_cnt_dev_);  g_tree_chain_cnt_dev_ = NULL;}
    if(g_tree_modeb_node_dev_) {gizmo_gpu_free_device(g_tree_modeb_node_dev_); g_tree_modeb_node_dev_ = NULL;}
    if(g_tree_scalar_mf_dev_)  {gizmo_gpu_free_device(g_tree_scalar_mf_dev_);  g_tree_scalar_mf_dev_ = NULL;}
}

extern "C" int gpu_tree_walk_chain_read_dev(int start_no, struct GpuTreeChainNode *out, int max_depth, int *n_out)
{
    if(n_out) {*n_out = 0;}
    if(!out || max_depth <= 0 || !soa_valid_ || !soa_.father || !soa_.bitflags || !soa_.center
       || !soa_.len || !soa_.vmax || !soa_.hmax || !soa_.hmax_per_type) {return 1;}
    const int base = All.TreeNodeIndexBase;
    const int nloc = Numnodestree;
    if(start_no < base || start_no - base >= nloc) {return 0;}
    if(!tree_slab_is_raw_ipc_()) {
        int n = 0;
        for(int no = start_no; no >= base && no - base < nloc && n < max_depth; ) {
            const int k = no - base;
            auto &d = out[n++];
            d.no = no;
            d.father = soa_.father[k];
            d.bitflags = soa_.bitflags[k];
            d.center = soa_.center[k];
            d.len = soa_.len[k];
            d.vmax = soa_.vmax[k];
            d.hmax = soa_.hmax[k];
            for(int t = 0; t < 6; ++t) {d.hmax_per_type[t] = (k < soa_.hmax_per_type_cap) ? soa_.hmax_per_type[(size_t)k * 6ULL + t] : (MyFloat)0;}
            no = d.father;
        }
        if(n_out) {*n_out = n;}
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_tree_dev_helper_mutex);
    if(max_depth > g_tree_chain_cap_) {
        if(g_tree_chain_dev_) {gizmo_gpu_free_device(g_tree_chain_dev_); g_tree_chain_dev_ = NULL; g_tree_chain_cap_ = 0;}
        g_tree_chain_dev_ = (struct GpuTreeChainNode *) gizmo_gpu_alloc_device((size_t) max_depth * sizeof(struct GpuTreeChainNode), "tree_chain_read");
        if(!g_tree_chain_dev_) {return 1;}
        g_tree_chain_cap_ = max_depth;
    }
    if(!g_tree_chain_cnt_dev_) {
        g_tree_chain_cnt_dev_ = (int *) gizmo_gpu_alloc_device(sizeof(int), "tree_chain_cnt");
        if(!g_tree_chain_cnt_dev_) {return 1;}
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    struct GpuTreeChainNode *d_out = g_tree_chain_dev_;
    int *d_cnt = g_tree_chain_cnt_dev_;
    try {
        Kokkos::parallel_for("gpu_tree_walk_chain_read", 1, KOKKOS_LAMBDA(int) {
            int n = 0;
            int no = start_no;
            for(; no >= base && no - base < nloc && n < max_depth; ) {
                const int k = no - base;
                GpuTreeChainNode rec{};
                rec.no = no;
                rec.father = m.father[k];
                rec.bitflags = m.bitflags[k];
                rec.center = m.center[k];
                rec.len = m.len[k];
                rec.vmax = m.vmax[k];
                rec.hmax = m.hmax[k];
                for(int t = 0; t < 6; ++t) {rec.hmax_per_type[t] = (k < m.hmax_per_type_cap) ? m.hmax_per_type[(size_t)k * 6ULL + t] : (MyFloat)0;}
                d_out[n++] = rec;
                if(rec.father == no) {no = -1; break;}
                no = rec.father;
            }
            *d_cnt = (no >= base && no - base < nloc) ? -1 : n;
        });
        Kokkos::fence("gpu_tree_walk_chain_read");
    } catch(...) {return 1;}
    if(gizmo_gpu_check_last_error("gpu_tree_walk_chain_read", 1) != 0) {return 1;}
    int n_host = 0;
    gizmo_gpu_copy_to_host(&n_host, d_cnt, sizeof(int));
    if(n_host < 0) {return 1;}
    if(n_host > 0) {
        if(n_host > max_depth) {return 1;}
        gizmo_gpu_copy_to_host(out, d_out, (size_t) n_host * sizeof(struct GpuTreeChainNode));
    }
    if(n_out) {*n_out = n_host;}
    return 0;
}

extern "C" void gpu_tree_note_type_presence_dev(int start_no, unsigned int type_bit)
{
    if(!soa_valid_ || !soa_.bitflags || !soa_.father) {return;}
    const int base = All.TreeNodeIndexBase;
    const int cap = soa_capacity_;
    if(start_no < base || start_no - base >= cap) {return;}
    if(!tree_slab_is_raw_ipc_()) {
        for(int no = start_no; no >= base && no - base < cap; ) {
            const int k = no - base;
            if(!(soa_.bitflags[k] & type_bit)) {soa_.bitflags[k] |= type_bit;}
            no = soa_.father[k];
        }
        return;
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    try {
        Kokkos::parallel_for("gpu_tree_note_type_presence", 1, KOKKOS_LAMBDA(int) {
            for(int guard = 0, no = start_no; guard < 128 && no >= base && no - base < cap; ++guard) {
                const int k = no - base;
                if(!(m.bitflags[k] & type_bit)) {m.bitflags[k] |= type_bit;}
                no = m.father[k];
            }
        });
        Kokkos::fence("gpu_tree_note_type_presence");
    } catch(...) {}
}

extern "C" int gpu_tree_raise_node_hmax_dev(int father_no, MyFloat parent_hmax, int ptype, MyFloat htmp, MyFloat *new_hmax_out)
{
    if(!soa_valid_ || !soa_.hmax) {return 1;}
    const int k = gpu_gravity_tree_mirror_slot(father_no);
    if(k < 0) {return 1;}
    const int want_typed = (ptype >= 0 && ptype < 6) ? 1 : 0;
    const int can_typed = (want_typed && soa_.hmax_per_type && k < soa_.hmax_per_type_cap) ? 1 : 0;
    if(want_typed && !can_typed) {return 1;}
    if(!tree_slab_is_raw_ipc_()) {
        const MyFloat cur = (MyFloat) soa_.hmax[k];
        const MyFloat nh = (parent_hmax > cur) ? parent_hmax : cur;
        soa_.hmax[k] = (MyGravFloat) nh;
        if(can_typed) {
            MyFloat &hpt = soa_.hmax_per_type[(size_t)k * 6ULL + (size_t)ptype];
            if(htmp > hpt) {hpt = htmp;}
        }
        if(new_hmax_out) {*new_hmax_out = nh;}
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_tree_dev_helper_mutex);
    if(!g_tree_scalar_mf_dev_) {
        g_tree_scalar_mf_dev_ = (MyFloat *) gizmo_gpu_alloc_device(sizeof(MyFloat), "tree_scalar_mf");
        if(!g_tree_scalar_mf_dev_) {return 1;}
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    MyFloat *d_out = g_tree_scalar_mf_dev_;
    try {
        Kokkos::parallel_for("gpu_tree_raise_node_hmax", 1, KOKKOS_LAMBDA(int) {
            const MyFloat cur = (MyFloat) m.hmax[k];
            const MyFloat nh = (parent_hmax > cur) ? parent_hmax : cur;
            m.hmax[k] = (MyGravFloat) nh;
            if(can_typed) {
                MyFloat &hpt = m.hmax_per_type[(size_t)k * 6ULL + (size_t)ptype];
                if(htmp > hpt) {hpt = htmp;}
            }
            *d_out = nh;
        });
        Kokkos::fence("gpu_tree_raise_node_hmax");
    } catch(...) {return 1;}
    if(new_hmax_out) {gizmo_gpu_copy_to_host(new_hmax_out, d_out, sizeof(MyFloat));}
    return 0;
}

extern "C" void gpu_tree_soa_raise_vmax_dev(int no, MyFloat vmax_aos)
{
    if(!soa_valid_ || !soa_.vmax) {return;}
    const int k = gpu_gravity_tree_mirror_slot(no);
    if(k < 0) {return;}
    const MyGravFloat v = (MyGravFloat) vmax_aos;
    if(!tree_slab_is_raw_ipc_()) {
        if(soa_.vmax[k] < v) {soa_.vmax[k] = v;}
        return;
    }
    MyGravFloat *vm = soa_.vmax;
    try {
        Kokkos::parallel_for("gpu_tree_soa_raise_vmax", 1, KOKKOS_LAMBDA(int) {
            if(vm[k] < v) {vm[k] = v;}
        });
        Kokkos::fence("gpu_tree_soa_raise_vmax");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_raise_len_dev(int no, MyFloat len_aos)
{
    if(!soa_valid_ || !soa_.len) {return;}
    const int k = gpu_gravity_tree_mirror_slot(no);
    if(k < 0) {return;}
    if(!tree_slab_is_raw_ipc_()) {
        if(soa_.len[k] < len_aos) {soa_.len[k] = len_aos;}
        return;
    }
    MyFloat *ln = soa_.len;
    try {
        Kokkos::parallel_for("gpu_tree_soa_raise_len", 1, KOKKOS_LAMBDA(int) {
            if(ln[k] < len_aos) {ln[k] = len_aos;}
        });
        Kokkos::fence("gpu_tree_soa_raise_len");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_mark_kick_dev(int no, MyFloat vmax_aos)
{
    if(!soa_valid_ || !soa_.vmax || !soa_.bitflags) {return;}
    const int k = gpu_gravity_tree_mirror_slot(no);
    if(k < 0) {return;}
    const MyGravFloat v = (MyGravFloat) vmax_aos;
    const unsigned int bit = (1u << BITFLAG_NODEHASBEENKICKED);
    if(!tree_slab_is_raw_ipc_()) {
        if(soa_.vmax[k] < v) {soa_.vmax[k] = v;}
        if((soa_.bitflags[k] & bit) == 0u) {soa_.bitflags[k] |= bit;}
        return;
    }
    MyGravFloat *vm = soa_.vmax;
    unsigned int *bf = soa_.bitflags;
    try {
        Kokkos::parallel_for("gpu_tree_soa_mark_kick", 1, KOKKOS_LAMBDA(int) {
            if(vm[k] < v) {vm[k] = v;}
            if((bf[k] & bit) == 0u) {bf[k] |= bit;}
        });
        Kokkos::fence("gpu_tree_soa_mark_kick");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_raise_hmax_typed_dev(int no, int type, MyFloat rad, int scalar_eligible, MyFloat scalar_rad)
{
    if(!soa_valid_ || !soa_.hmax || !soa_.hmax_per_type || type < 0 || type >= 6) {return;}
    const int k = gpu_gravity_tree_mirror_slot(no);
    if(k < 0 || k >= soa_.hmax_per_type_cap) {return;}
    if(!tree_slab_is_raw_ipc_()) {
        auto &typed = soa_.hmax_per_type[(size_t)k * 6ULL + (size_t)type];
        if(typed < rad) {typed = rad;}
        if(scalar_eligible && soa_.hmax[k] < (MyGravFloat) scalar_rad) {soa_.hmax[k] = (MyGravFloat) scalar_rad;}
        return;
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    try {
        Kokkos::parallel_for("gpu_tree_soa_raise_hmax_typed", 1, KOKKOS_LAMBDA(int) {
            auto &typed = m.hmax_per_type[(size_t)k * 6ULL + (size_t)type];
            if(typed < rad) {typed = rad;}
            if(scalar_eligible && m.hmax[k] < (MyGravFloat) scalar_rad) {m.hmax[k] = (MyGravFloat) scalar_rad;}
        });
        Kokkos::fence("gpu_tree_soa_raise_hmax_typed");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_set_sibling_dev(int slot, int val)
{
    if(!soa_valid_ || !soa_.sibling || slot < 0 || slot >= soa_capacity_) {return;}
    if(!tree_slab_is_raw_ipc_()) {soa_.sibling[slot] = val; return;}
    int *sib = soa_.sibling;
    try {
        Kokkos::parallel_for("gpu_tree_set_sibling", 1, KOKKOS_LAMBDA(int) {sib[slot] = val;});
        Kokkos::fence("gpu_tree_set_sibling");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_set_bitflags_dev(int slot, unsigned int val)
{
    if(!soa_valid_ || !soa_.bitflags || slot < 0 || slot >= soa_capacity_) {return;}
    if(!tree_slab_is_raw_ipc_()) {soa_.bitflags[slot] = val; return;}
    unsigned int *bf = soa_.bitflags;
    try {
        Kokkos::parallel_for("gpu_tree_set_bitflags", 1, KOKKOS_LAMBDA(int) {bf[slot] = val;});
        Kokkos::fence("gpu_tree_set_bitflags");
    } catch(...) {}
}

extern "C" void gpu_tree_soa_set_foreign_leaf_tag_dev(int fslot, int val)
{
    if(!soa_valid_ || !soa_.foreign_leaf_tag || fslot < 0 || fslot >= soa_.foreign_leaf_cap) {return;}
    if(!tree_slab_is_raw_ipc_()) {soa_.foreign_leaf_tag[fslot] = val; return;}
    int *tag = soa_.foreign_leaf_tag;
    try {
        Kokkos::parallel_for("gpu_tree_set_fltag", 1, KOKKOS_LAMBDA(int) {tag[fslot] = val;});
        Kokkos::fence("gpu_tree_set_fltag");
    } catch(...) {}
}

extern "C" void gpu_tree_sync_sparse_kicks_to_soa_dev(const int *slots, const MyFloat *vmaxs, int n_kicked)
{
    if(!soa_valid_ || !soa_.vmax || !soa_.bitflags || !slots || !vmaxs || n_kicked <= 0) {return;}
    const int cap = soa_capacity_;
    const unsigned int bit = (1u << BITFLAG_NODEHASBEENKICKED);
    if(!tree_slab_is_raw_ipc_()) {
        for(int i = 0; i < n_kicked; ++i) {
            const int k = slots[i];
            if(k < 0 || k >= cap) {continue;}
            const MyGravFloat v = (MyGravFloat) vmaxs[i];
            if(soa_.vmax[k] < v) {soa_.vmax[k] = v;}
            if((soa_.bitflags[k] & bit) == 0u) {soa_.bitflags[k] |= bit;}
        }
        return;
    }
    const size_t s_bytes = (size_t) n_kicked * sizeof(int);
    const size_t v_bytes = (size_t) n_kicked * sizeof(MyFloat);
    int *d_slots = (int *) gizmo_gpu_alloc_device(s_bytes, "tree_sparse_kick_slots");
    MyFloat *d_vmaxs = d_slots ? (MyFloat *) gizmo_gpu_alloc_device(v_bytes, "tree_sparse_kick_vmax") : NULL;
    if(!d_slots || !d_vmaxs) {
        if(d_vmaxs) {gizmo_gpu_free_device(d_vmaxs);}
        if(d_slots) {gizmo_gpu_free_device(d_slots);}
        endrun(90009023);
        return;
    }
    const struct gizmo_gpu_copy_region regions[2] = {
        {d_slots, slots, s_bytes},
        {d_vmaxs, vmaxs, v_bytes}
    };
    if(!gizmo_gpu_copy_to_device_staged_batch(regions, 2)) {
        gizmo_gpu_free_device(d_vmaxs);
        gizmo_gpu_free_device(d_slots);
        endrun(90009023);
        return;
    }
    MyGravFloat *vm = soa_.vmax;
    unsigned int *bf = soa_.bitflags;
    try {
        Kokkos::parallel_for("gpu_tree_sync_sparse_kicks", n_kicked, KOKKOS_LAMBDA(int i) {
            const int k = d_slots[i];
            if(k < 0 || k >= cap) {return;}
            const MyGravFloat v = (MyGravFloat) d_vmaxs[i];
            if(vm[k] < v) {Kokkos::atomic_max(&vm[k], v);}
            if((bf[k] & bit) == 0u) {Kokkos::atomic_fetch_or(&bf[k], bit);}
        });
        Kokkos::fence("gpu_tree_sync_sparse_kicks");
    } catch(...) {
        gizmo_gpu_free_device(d_vmaxs);
        gizmo_gpu_free_device(d_slots);
        endrun(90009023);
        return;
    }
    gizmo_gpu_free_device(d_vmaxs);
    gizmo_gpu_free_device(d_slots);
}

extern "C" int gpu_tree_read_suns_backup_dev(int no, int suns_out[8])
{
    if(!suns_out || !soa_valid_ || !soa_.suns_backup) {return 1;}
    const int k = no - All.TreeNodeIndexBase;
    if(k < 0 || k >= soa_suns_cap_) {return 1;}
    const int *src = soa_.suns_backup + (long) k * 8L;
    if(!tree_slab_is_raw_ipc_()) {
        memcpy(suns_out, src, 8 * sizeof(int));
        return 0;
    }
    return gizmo_gpu_copy_from_device_staged(suns_out, src, 8 * sizeof(int)) ? 0 : 1;
}

extern "C" int gpu_gravity_tree_read_mode_b_node_dev(struct ModeBHostNode *out, int slot)
{
    if(!out || !soa_valid_ || slot < 0 || slot >= soa_capacity_ || !soa_.center || !soa_.len
       || !soa_.vmax || !soa_.node_ti || !soa_.nextnode || !soa_.sibling || !soa_.bitflags
       || !soa_.father || !soa_.divVmax || !soa_.hmax || !soa_.hmax_per_type
       || slot >= soa_.hmax_per_type_cap) {return 1;}
    if(!tree_slab_is_raw_ipc_()) {
        for(int d = 0; d < 3; d++) {out->center[d] = (double) soa_.center[slot][d];}
        out->len        = (double) soa_.len[slot];
        out->vmax       = (double) soa_.vmax[slot];
        out->ti_current = (long long) soa_.node_ti[slot];
        out->nextnode   = soa_.nextnode[slot];
        out->sibling    = soa_.sibling[slot];
        out->bitflags   = soa_.bitflags[slot];
        out->father     = soa_.father[slot];
        out->divVmax    = (double) soa_.divVmax[slot];
        const size_t hb = (size_t) slot * 6ULL;
        for(int t = 0; t < 6; t++) {out->hmax_per_type[t] = (double) soa_.hmax_per_type[hb + (size_t) t];}
        out->hmax       = (double) soa_.hmax[slot];
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_tree_dev_helper_mutex);
    if(!g_tree_modeb_node_dev_) {
        g_tree_modeb_node_dev_ = (struct ModeBHostNode *) gizmo_gpu_alloc_device(sizeof(struct ModeBHostNode), "tree_modeb_node");
        if(!g_tree_modeb_node_dev_) {return 1;}
    }
    const struct gpu_gravity_tree_soa_t m = soa_;
    struct ModeBHostNode *d_out = g_tree_modeb_node_dev_;
    try {
        Kokkos::parallel_for("gpu_tree_read_mode_b_node", 1, KOKKOS_LAMBDA(int) {
            ModeBHostNode dst{};
            for(int d = 0; d < 3; d++) {dst.center[d] = (double) m.center[slot][d];}
            dst.len        = (double) m.len[slot];
            dst.vmax       = (double) m.vmax[slot];
            dst.ti_current = (long long) m.node_ti[slot];
            dst.nextnode   = m.nextnode[slot];
            dst.sibling    = m.sibling[slot];
            dst.bitflags   = m.bitflags[slot];
            dst.father     = m.father[slot];
            dst.divVmax    = (double) m.divVmax[slot];
            const size_t hb = (size_t) slot * 6ULL;
            for(int t = 0; t < 6; t++) {dst.hmax_per_type[t] = (double) m.hmax_per_type[hb + (size_t) t];}
            dst.hmax       = (double) m.hmax[slot];
            *d_out = dst;
        });
        Kokkos::fence("gpu_tree_read_mode_b_node");
    } catch(...) {return 1;}
    gizmo_gpu_copy_to_host(out, d_out, sizeof(*out));
    return 0;
}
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
extern "C" int gpu_nextnode_backup_suns(int n, const GpuTreeTopologySeed *seed, uint64_t skeleton)
{
    if(n <= 0) {return 0;}
    host_aos_forget_();   /* a new tree: the previous tree's unwritten-AoS record no longer describes anything */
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
    const int need_suns = tree_soa_suns_cap_for(cap);
    if(soa_capacity_ < cap || soa_suns_cap_ < need_suns || !soa_.suns_backup || soa_.foreign_leaf_cap < AllocatedForeignNodes) {
        release_relative_seed();
        free_arrays_();
        int new_suns_cap = 0;
        int backing_cap = cap;
        const int pad = tree_soa_toplevel_headroom(cap, need_suns);
        int ok = 0;
        if(pad > 0) {
            backing_cap += pad;
            ok = alloc_arrays_(backing_cap, 1, &new_suns_cap, NULL, 0, 0, NULL, need_suns + pad);
            if(!ok) {
                free_arrays_();
                backing_cap = cap;
            }
        }
        if(!ok) {ok = alloc_arrays_(cap, AllocatedForeignNodes > 0, &new_suns_cap);}
        if(!ok && AllocatedForeignNodes > 0) {
            /* Optional pre-reserved foreign slots must never turn a clean build into a
             * controlled stop: free any partial allocations, drop to local-only mirror now,
             * and let let_exchange grow on demand. */
            free_arrays_();
            AllocatedForeignNodes = 0;
            backing_cap = local_cap;
            ok = alloc_arrays_(backing_cap, 0, &new_suns_cap);
        }
        if(!ok) {free_arrays_(); endrun(913401); soa_capacity_ = soa_capacity_unpadded_ = 0; soa_suns_cap_ = 0; soa_valid_ = 0; return 0;}  /* soft bad-stop: leave SoA invalid before the suns_backup seed reads NULL; drains at next poll */
        soa_capacity_ = backing_cap;
        soa_capacity_unpadded_ = local_cap + AllocatedForeignNodes;
        soa_suns_cap_ = new_suns_cap;
    }
    soa_capacity_unpadded_ = IMAX(soa_capacity_unpadded_, local_cap + AllocatedForeignNodes);
    soa_valid_ = 1;   /* SoA is populated end-to-end by the build kernels;
                       * no AoS-seed needed.  Keep valid so acquire() fast-paths. */
    /* Seed the topnode range.  On a discrete non-coherent GPU, keep the
     * host-built AoS out of device code: an AoS read there can trigger XNACK
     * migration.  Pack once on the host and upload all four fields together;
     * allocation/copy failure falls through to the established kernel path. */
    const int use_host_seed = !gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_default_space_is_host();
    const bool seed_cache_allowed = seed && skeleton && n >= 2048 && GizmoRanksPerGpu > 0 &&
                                    !gizmo_gpu_default_space_is_host();
    const bool hit = seed_cache_allowed && g_seed_skeleton == skeleton &&
                     g_seed_topnodes == NTopnodes && g_seed_leaves == NTopleaves;
    if(g_seed_device && !hit) {release_relative_seed();}
    if(seed_cache_allowed) {
        if(!hit) {
            const size_t bytes = size_t(n) * sizeof(*seed);
            // Include allocation overhead. Free the old seed before reserving its replacement.
            const size_t reserved = bytes + 4096;
            if(reserved <= (128ULL << 20) / size_t(GizmoRanksPerGpu) && gizmo_gpu_let_hbm_fits(reserved)) {
                try {
                    g_seed_device = static_cast<GpuTreeTopologySeed *>(
                        Kokkos::kokkos_malloc<GIZMO_KOKKOS_DEVICE_SPACE>("relative_top_tree_seed", bytes));
                } catch(const std::exception &) {}
                if(g_seed_device && gizmo_gpu_copy_to_device_staged(g_seed_device, seed, bytes)) {
                    g_seed_skeleton = skeleton;
                    g_seed_topnodes = NTopnodes;
                    g_seed_leaves = NTopleaves;
                } else {
                    release_relative_seed();
                    if(gizmo_controlled_stop_local_reason()) {soa_valid_ = 0; return 0;}
                }
            }
        }
        if(g_seed_device) {
            const auto *rows = g_seed_device;
            const auto *owners = gpu_peano_walk_domain_task();
            const int base = All.TreeNodeIndexBase, pseudo_base = base + MaxNodes + MaxForeignNodes;
            const int rank = ThisTask;
            const integertime ti = All.Ti_Current;
            const auto tree = soa_;
            try {
                Kokkos::parallel_for("seed_relative_top_tree", n, KOKKOS_LAMBDA(int k) {
                    treebuild_apply_seed(rows[k], tree, k, ti, owners, rank, base, pseudo_base);
                });
                Kokkos::fence("seed_relative_top_tree");
            } catch(const std::exception &) {
                try {Kokkos::fence("seed_relative_top_tree_recover");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(913401, "seed_relative_top_tree: recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
                release_relative_seed();
                soa_valid_ = 0;
                endrun(913401);
                return 0;
            }
            if(gizmo_gpu_check_last_error("seed_relative_top_tree", n)) {soa_valid_ = 0; endrun(913401); return 0;}
            return hit;
        }
    }
    if(seed || use_host_seed) {
        if(!gpu_gravity_tree_seed_host_ensure_(n)) {
            if(seed) {soa_valid_ = 0; endrun(913401); return 0;}
        } else {
            const int base = All.TreeNodeIndexBase;
            const integertime ti = All.Ti_Current;
            if(seed) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n))
#endif
                for(int k = 0; k < n; ++k) {
                    const auto &row = seed[k];
                    for(int j = 0; j < 8; ++j) {
                        const int rel = row.suns_rel[j];
                        g_seed_suns_host_[size_t(k) * 8 + j] = rel >= 0 ? base + rel : -1;
                    }
                    g_seed_center_host_[k] = {row.center[0], row.center[1], row.center[2]};
                    g_seed_len_host_[k] = row.len;
                    g_seed_ti_host_[k] = ti;
                }
                for(int i = 0; i < NTopleaves; ++i) {
                    if(DomainTask[i] != ThisTask) {
                        g_seed_suns_host_[size_t(DomainNodeIndex[i] - base) * 8] =
                            base + MaxNodes + MaxForeignNodes + i;
                    }
                }
            } else {
                const struct NODE *nodes = Nodes_base;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n))
#endif
                for(int k = 0; k < n; ++k) {
                    for(int j = 0; j < 8; ++j) {g_seed_suns_host_[size_t(k) * 8 + j] = nodes[k].u.suns[j];}
                    g_seed_center_host_[k] = nodes[k].center;
                    g_seed_len_host_[k] = nodes[k].len;
                    g_seed_ti_host_[k] = nodes[k].Ti_current;
                }
            }
            const struct gizmo_gpu_copy_region regions[4] = {
                {soa_.suns_backup, g_seed_suns_host_, (size_t)n * 8 * sizeof(int)},
                {soa_.center, g_seed_center_host_, (size_t)n * sizeof(Vec3<MyFloat>)},
                {soa_.len, g_seed_len_host_, (size_t)n * sizeof(MyFloat)},
                {soa_.node_ti, g_seed_ti_host_, (size_t)n * sizeof(integertime)}
            };
            if(gizmo_gpu_copy_to_device_staged_batch(regions, 4)) {return 0;}
            if(seed) {soa_valid_ = 0; endrun(913401); return 0;}
        }
    }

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
    return 0;
}


/* ============================================================================
 * THE NODE DIRTY SET — see gpu_gravity_tree.h for why this shape and not a byte
 * array.  HOST ONLY: force_drift_node claims, from the threaded walks (each node
 * under its own lock, so threads drifting different nodes claim at once) and from
 * serial callers, and gpu_node_dirty_bring_gravity_current answers, between
 * phases.  No kernel reads any of it, so its pages stay on the host.  The claim is
 * a relaxed atomic rather than a plain store because several threads claim at once.
 * ========================================================================== */
static unsigned int *nd_seen_   = NULL;   /* [alloc_cap] generation stamps, never cleared */
static int          *nd_list_   = NULL;   /* [alloc_cap] compacted node indices */
static int           nd_cap_    = 0;      /* logical live range [0, nd_cap_) */
static int           nd_alloc_cap_ = 0;   /* allocated backing slots in nd_seen_/nd_list_ */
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
    if(nd_seen_) {free(nd_seen_); nd_seen_ = NULL;}
    if(nd_list_) {free(nd_list_); nd_list_ = NULL;}
    nd_cap_ = 0;
    nd_alloc_cap_ = 0;
}

/* Size to the LIVE installed range, reusing retained backing unless it grew or shrank by >2x.
   Host-only allocation: no kernel ever reads nd_seen_/nd_list_, so keeping them in plain host
   DRAM prevents C2C atomics under GPU_TREE_STORAGE_PLACEMENT=2. */
static int nd_ensure_(void)
{
    /* The answer writes the SoA, so the set can only be as large as the mirror it
       repairs: clamp to the ALLOCATION, not to the index range. Anything outside
       takes the fail-safe and the caller sweeps. */
    int cap = MaxNodes + AllocatedForeignNodes;
    const int soa_cap = gpu_gravity_tree_capacity();
    if(soa_cap > 0 && soa_cap < cap) {cap = soa_cap;}
    if(cap <= 0) {return 1;}
    if(!nd_seen_ || !nd_list_ || cap > nd_alloc_cap_ || cap < nd_alloc_cap_ / 2) {
        nd_release_storage_();
        nd_seen_ = (unsigned int *) calloc((size_t) cap, sizeof(unsigned int));
        nd_list_ = (int *)          malloc((size_t) cap * sizeof(int));
        if(!nd_seen_ || !nd_list_) {nd_release_storage_(); return 1;}
        nd_alloc_cap_ = cap; nd_gen_ = 0; nd_count_ = 0;
    }
    nd_cap_ = cap;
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
        for(int k = 0; k < nd_alloc_cap_; k++) {nd_seen_[k] = 0u;}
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
    const int soa_cap = gpu_gravity_tree_capacity();
    if(soa_cap > 0 && cap > soa_cap) {cap = soa_cap;}
    if(cap <= nd_cap_) {return;}
    if(cap <= nd_alloc_cap_) {
        nd_cap_ = cap;
        return;
    }
    unsigned int *seen = (unsigned int *) calloc((size_t) cap, sizeof(unsigned int));
    int          *list = (int *)          malloc((size_t) cap * sizeof(int));
    if(!seen || !list) {
        free(seen);
        free(list);
        nd_mark_unsafe_();   /* the next prepare sweeps, as before; nothing is lost silently */
        return;
    }
    memcpy(seen, nd_seen_, (size_t) nd_cap_ * sizeof(unsigned int));
    const int n = (nd_count_ < nd_cap_) ? nd_count_ : nd_cap_;
    if(n > 0) {memcpy(list, nd_list_, (size_t) n * sizeof(int));}
    free(nd_seen_); free(nd_list_);
    nd_seen_ = seen; nd_list_ = list; nd_cap_ = cap; nd_alloc_cap_ = cap;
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
