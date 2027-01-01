/* gpu_let_pack.cc
 *
 * GPU-native Locally Essential Tree (LET) cover classification.
 *
 * Compiled as a GPU_OBJS translation unit (hipcc / nvcc_wrapper / OpenMP host).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../core/gizmo_fatal.h"
#include "../system/gpu_particles_arena.h"
#include "../core/timestep_functions.h"
#include "forcetree.h"
#include "gravtree_opening.h"
#include "gpu_gravity_tree.h"
#include "gpu_peano_walk.h"
#include "gpu_topology_build.h"
#include "gpu_topology_finalize.h"
#include "let_data.h"
#include "gpu_let_pack.h"

namespace {

using LetExSpace   = Kokkos::DefaultExecutionSpace;
using LetDevSpace  = GIZMO_KOKKOS_DEVICE_SPACE;
using LetUnmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

/* Pre-allocated fence labels so exception recovery never allocates std::string. */
static const std::string g_lbl_let_cover_fence("gpu_let_cover_fence");
static const std::string g_lbl_let_cover_recover("gpu_let_cover_recover");

// Called by the MPI-owning producer thread at existing device completion points.
static void let_device_wait(LetExSpace &ex)
{
    int status = GIZMO_GPU_EVENT_COMPLETE;
    if(force_exchange_pseudodata_in_flight() && !GizmoGpuEvent::error_pending()) {
        GizmoGpuEvent event;
        if(!event.create()) {
            if(event.record(ex)) {status = GIZMO_GPU_EVENT_ERROR;}
            else {
                unsigned int polls = 0;
                while(force_exchange_pseudodata_in_flight() &&
                      (status = event.query()) == GIZMO_GPU_EVENT_NOT_READY) {
                    if((polls++ & 15u) == 0u) {force_exchange_pseudodata_progress();}
                }
            }
        }
        event.destroy();
    }
    ex.fence(g_lbl_let_cover_fence);
    if(status == GIZMO_GPU_EVENT_ERROR) {
        gizmo_request_controlled_stop(90009011, "LET device completion query failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        throw std::runtime_error("LET device completion query failed");
    }
}

static void let_dev_fence_recover(LetExSpace &ex, const std::string &lbl)
{
    try {
        ex.fence(lbl);
    } catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "gpu_let_pack: recovery fence failed: %s", e.what());
        gizmo_fatal_hard_exit_reviewed(90009011, msg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009011, "gpu_let_pack: recovery fence failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
}

/* ===================================================================== */
/* Wave 1: Cover classification reducers & key helpers                   */
/* ===================================================================== */

enum : uint64_t {
    LET_KEY_ORPHAN = UINT64_MAX - 1ULL,
    LET_KEY_NONE   = UINT64_MAX
};

KOKKOS_INLINE_FUNCTION uint64_t let_encode_octave_12b(int oct)
{
    if(oct <= -2000000000) {return 0ULL;}
    if(oct >=  2000000000) {return 2047ULL;}
    const int shifted = oct + 1023;
    if(shifted < 1) {return 1ULL;}
    if(shifted > 2046) {return 2046ULL;}
    return (uint64_t) shifted;
}

KOKKOS_INLINE_FUNCTION uint64_t let_pack_cluster_key(int tl, int oct, int doct)
{
    return ((uint64_t)(uint32_t) tl << 24)
         | (let_encode_octave_12b(oct) << 12)
         |  let_encode_octave_12b(doct);
}

struct LetBboxAccum {
    double bmin[3];
    double bmax[3];
    int    found_any;
    int    _pad;
};
static_assert(sizeof(LetBboxAccum) % 8 == 0, "LetBboxAccum must be a multiple of 8 bytes");

template<class Space = Kokkos::HostSpace>
struct LetBboxReducer {
    using reducer          = LetBboxReducer<Space>;
    using value_type       = LetBboxAccum;
    using result_view_type = Kokkos::View<value_type, Space, LetUnmanaged>;
    result_view_type value;
    bool refs_scalar;

    KOKKOS_INLINE_FUNCTION explicit LetBboxReducer(value_type &v) : value(&v), refs_scalar(true) {}
    KOKKOS_INLINE_FUNCTION explicit LetBboxReducer(const result_view_type &v) : value(v), refs_scalar(false) {}
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const
    {
        v.bmin[0] = v.bmin[1] = v.bmin[2] =  DBL_MAX;
        v.bmax[0] = v.bmax[1] = v.bmax[2] = -DBL_MAX;
        v.found_any = 0;
        v._pad = 0;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {
        if(!src.found_any) {return;}
        for(int d = 0; d < 3; d++) {
            if(src.bmin[d] < dst.bmin[d]) {dst.bmin[d] = src.bmin[d];}
            if(src.bmax[d] > dst.bmax[d]) {dst.bmax[d] = src.bmax[d];}
        }
        dst.found_any = 1;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return *value.data();}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return value;}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return refs_scalar;}
};

struct LetRankScalarAccum {
    double    min_oa;
    double    min_soft;
    double    max_soft_t[6];
    long long n_unbucketable;
    int       first_unbucketable;
    int       has_sink;
    int       n_owned_targets;
    int       n_orphans;
};
static_assert(sizeof(LetRankScalarAccum) % 8 == 0, "LetRankScalarAccum must be a multiple of 8 bytes");

template<class Space = Kokkos::HostSpace>
struct LetRankScalarReducer {
    using reducer          = LetRankScalarReducer<Space>;
    using value_type       = LetRankScalarAccum;
    using result_view_type = Kokkos::View<value_type, Space, LetUnmanaged>;
    result_view_type value;
    bool refs_scalar;

    KOKKOS_INLINE_FUNCTION explicit LetRankScalarReducer(value_type &v) : value(&v), refs_scalar(true) {}
    KOKKOS_INLINE_FUNCTION explicit LetRankScalarReducer(const result_view_type &v) : value(v), refs_scalar(false) {}
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const
    {
        v.min_oa   = DBL_MAX;
        v.min_soft = DBL_MAX;
        for(int t = 0; t < 6; t++) {v.max_soft_t[t] = 0.0;}
        v.n_unbucketable     = 0;
        v.first_unbucketable = INT_MAX;
        v.has_sink           = 0;
        v.n_owned_targets    = 0;
        v.n_orphans          = 0;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {
        if(src.min_oa < dst.min_oa) {dst.min_oa = src.min_oa;}
        if(src.min_soft < dst.min_soft) {dst.min_soft = src.min_soft;}
        for(int t = 0; t < 6; t++) {
            if(src.max_soft_t[t] > dst.max_soft_t[t]) {dst.max_soft_t[t] = src.max_soft_t[t];}
        }
        dst.n_unbucketable += src.n_unbucketable;
        if(src.first_unbucketable < dst.first_unbucketable) {dst.first_unbucketable = src.first_unbucketable;}
        if(src.has_sink) {dst.has_sink = 1;}
        dst.n_owned_targets += src.n_owned_targets;
        dst.n_orphans       += src.n_orphans;
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return *value.data();}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return value;}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return refs_scalar;}
};

struct LetClusterAccum {
    double bmin[3];
    double bmax[3];
    double min_oa;
    double min_soft;
    double max_soft;
    double max_disp;
    int    has_sink;
    int    _pad;
};
static_assert(sizeof(LetClusterAccum) % 8 == 0, "LetClusterAccum must be a multiple of 8 bytes");

struct LetClusterReducer {
    using reducer          = LetClusterReducer;
    using value_type       = LetClusterAccum;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace, LetUnmanaged>;
    value_type &value;

    KOKKOS_INLINE_FUNCTION explicit LetClusterReducer(value_type &v) : value(v) {}
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const
    {
        v.bmin[0] = v.bmin[1] = v.bmin[2] =  DBL_MAX;
        v.bmax[0] = v.bmax[1] = v.bmax[2] = -DBL_MAX;
        v.min_oa   = DBL_MAX;
        v.min_soft = DBL_MAX;
        v.max_soft = 0.0;
        v.max_disp = 0.0;
        v.has_sink = 0;
        v._pad     = 0;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const
    {
        for(int d = 0; d < 3; d++) {
            if(src.bmin[d] < dst.bmin[d]) {dst.bmin[d] = src.bmin[d];}
            if(src.bmax[d] > dst.bmax[d]) {dst.bmax[d] = src.bmax[d];}
        }
        if(src.min_oa   < dst.min_oa)   {dst.min_oa   = src.min_oa;}
        if(src.min_soft < dst.min_soft) {dst.min_soft = src.min_soft;}
        if(src.max_soft > dst.max_soft) {dst.max_soft = src.max_soft;}
        if(src.max_disp > dst.max_disp) {dst.max_disp = src.max_disp;}
        if(src.has_sink) {dst.has_sink = 1;}
    }
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(&value);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
};

KOKKOS_INLINE_FUNCTION struct LETClusterWire let_cluster_pack_wire_dev(const LetClusterAccum &c)
{
    struct LETClusterWire w;
    const double d = let_canon_zero(c.max_disp);
    for(int dim = 0; dim < 3; dim++) {
        w.bmin[dim] = let_canon_zero(let_canon_zero(c.bmin[dim]) - d);
        w.bmax[dim] = let_canon_zero(let_canon_zero(c.bmax[dim]) + d);
    }
    w.min_OldAcc = (c.min_oa   == DBL_MAX) ? 0.0 : let_canon_zero(c.min_oa);
    w.min_soft   = (c.min_soft == DBL_MAX) ? 0.0 : let_canon_zero(c.min_soft);
    double ms = c.max_soft;
    if(!(ms > 0.0)) {ms = 0.0;}
    uint64_t bits = 0;
    memcpy(&bits, &ms, sizeof(bits));
    bits &= ~(1ULL << 63);
    if(c.has_sink) {bits |= (1ULL << 63);}
    w.max_soft_and_sink = bits;
    return w;
}

KOKKOS_INLINE_FUNCTION double let_particle_disp_dev(int i, const struct particle_data *Pp,
                                                    const struct gas_cell_data *Cp,
                                                    double lifetime_drift)
{
    double d = 0.5 * TREE_NODE_WIDENING_DELTA(particle_motion_speed_bound(i, Pp, Cp), lifetime_drift);
    if(!let_isfinite_ieee754(d)) {d = DBL_MAX;}
    return let_canon_zero(d);
}

static constexpr double LET_GPU_HBM_FRACTION = 0.5;

/* Grow-only device + pinned pool for gpu_let_compute_local_payload (compiled outside
 * GIZMO_GPU_LET_NATIVE_ENABLED so builds without GIZMO_GPU_LET_NATIVE_SOURCE also
 * trim and release cleanly before Kokkos::finalize()). */
struct LetPayloadDevPool {
    uint64_t *d_part_key = nullptr; size_t part_key_cap = 0;
    int      *d_part_tl  = nullptr; size_t part_tl_cap  = 0;
    int      *d_cnt      = nullptr;
    uint64_t *d_keys     = nullptr; size_t keys_cap     = 0;
    int      *d_pidx     = nullptr; size_t pidx_cap     = 0;
    int      *d_seg_id   = nullptr; size_t seg_id_cap   = 0;
    int      *d_seg_start= nullptr; size_t seg_start_cap= 0;
    struct LETClusterWire *d_clusters = nullptr; size_t clusters_cap = 0;
    LetBboxAccum *d_bbox = nullptr;
    LetRankScalarAccum *d_rsc = nullptr;
    LetBboxAccum *h_bbox_pin = nullptr;
    LetRankScalarAccum *h_rsc_pin = nullptr;
    struct LETClusterWire *h_clusters_pin = nullptr; size_t h_clusters_pin_cap = 0;
    size_t device_bytes = 0;
    bool busy = false;

    template<class T>
    bool reserve_dev(T *&ptr, size_t &cap, size_t want, const char *label)
    {
        if(want == 0) {return true;}
        if(cap >= want && ptr) {return true;}
        const size_t bytes = want * sizeof(T);
        T *fresh = (T *) gizmo_gpu_alloc_device(bytes, label);
        if(!fresh || gizmo_controlled_stop_local_reason() != NULL) {
            if(fresh) {gizmo_gpu_free_device_unfenced(fresh);}
            return false;
        }
        if(ptr) {
            device_bytes -= cap * sizeof(T);
            gizmo_gpu_free_device_unfenced(ptr);
        }
        ptr = fresh;
        cap = want;
        device_bytes += bytes;
        return true;
    }

    int release_all()
    {
        if(busy) {return 0;}
        const bool any_dev = d_part_key || d_part_tl || d_cnt || d_keys || d_pidx
                          || d_seg_id || d_seg_start || d_clusters || d_bbox || d_rsc;
        const bool any_pin = h_bbox_pin || h_rsc_pin || h_clusters_pin;
        if(!any_dev && !any_pin) {return 0;}
        auto free_dev = [&](auto *&p, size_t &cap) {
            if(p) {
                gizmo_gpu_free_device_unfenced(p);
                p = nullptr;
            }
            cap = 0;
        };
        free_dev(d_part_key, part_key_cap);
        free_dev(d_part_tl, part_tl_cap);
        if(d_cnt)  {gizmo_gpu_free_device_unfenced(d_cnt);  d_cnt  = nullptr;}
        free_dev(d_keys, keys_cap);
        free_dev(d_pidx, pidx_cap);
        free_dev(d_seg_id, seg_id_cap);
        free_dev(d_seg_start, seg_start_cap);
        free_dev(d_clusters, clusters_cap);
        if(d_bbox) {gizmo_gpu_free_device_unfenced(d_bbox); d_bbox = nullptr;}
        if(d_rsc)  {gizmo_gpu_free_device_unfenced(d_rsc);  d_rsc  = nullptr;}
        device_bytes = 0;
        if(h_bbox_pin)     {gizmo_gpu_free_pinned_host(h_bbox_pin);     h_bbox_pin     = nullptr;}
        if(h_rsc_pin)      {gizmo_gpu_free_pinned_host(h_rsc_pin);      h_rsc_pin      = nullptr;}
        if(h_clusters_pin) {gizmo_gpu_free_pinned_host(h_clusters_pin); h_clusters_pin = nullptr; h_clusters_pin_cap = 0;}
        return 1;
    }
};
static LetPayloadDevPool let_payload_dev_pool;

} /* anonymous namespace */

extern "C" int gpu_let_compute_local_payload(struct LETPerRankPayload *out,
                                             struct LETClusterWire **clusters_out,
                                             int *clusters_n_out,
                                             struct GpuLetOrphanRaw **orphans_out,
                                             int *orphans_n_out,
                                             long long *unbucketable_out,
                                             long long *unbucketable_first_id_out)
{
    if(clusters_out) {*clusters_out = NULL;}
    if(clusters_n_out) {*clusters_n_out = 0;}
    if(orphans_out) {*orphans_out = NULL;}
    if(orphans_n_out) {*orphans_n_out = 0;}
    if(unbucketable_out) {*unbucketable_out = 0;}
    if(unbucketable_first_id_out) {*unbucketable_first_id_out = -1;}

    /* Run on GPU device backends only; host OpenMP builds use host let_compute_local_payload(). */
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(!out) {return 0;}

    const int n   = NumPart;
    const int ntl = NTopleaves;
    if(n < 0 || ntl <= 0) {return 0;}

    /* Require a full-tree (mp == NULL, !g_slot_map_active) GPU topology build matching NumPart. */
    if(gpu_topology_build_slot_map_active() || (n > 0 && gpu_topology_build_particle_topleaf_full_npart() != n)) {return 0;}
    const int *part_tl = gpu_topology_build_particle_topleaf();
    if(n > 0 && !part_tl) {return 0;}

    /* Father[] must be device-accessible SharedSpace (excludes host mymalloc Subfind Father[]). */
    if(n > 0 && (!Father || !gpu_father_is_shared_ptr(Father) || n > All.TreeParticleSlots)) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->father ||
       Numnodestree <= 0 || gpu_gravity_tree_capacity() < Numnodestree) {return 0;}

    if(gpu_peano_walk_acquire() != 0) {return 0;}
    const int *dni   = gpu_peano_walk_domain_node_index();
    const int *dtask = gpu_peano_walk_domain_task();
    if(!dni || !dtask) {return 0;}

    /* Preflight incremental HBM room (subtracting already-retained pool bytes so the
     * pool never triggers spurious CPU fallbacks). */
    const size_t est_cover_hbm = (size_t) n * (sizeof(uint64_t) + sizeof(int))
                               + (size_t) n * (sizeof(uint64_t) + sizeof(int)) * 3ULL;
    const size_t need_extra_hbm = (est_cover_hbm > let_payload_dev_pool.device_bytes)
                                ? (est_cover_hbm - let_payload_dev_pool.device_bytes) : 0ULL;
    if(need_extra_hbm > 0 && !gizmo_device_has_room(need_extra_hbm, LET_GPU_HBM_FRACTION)) {return 0;}

    if(n > 0) {
        gpu_particles_arena_set_site("gpu_let_compute_local_payload");
        gpu_particles_arena_acquire(n, P, CellP);
    }
    const auto *Pp = gpu_particles_arena_P();
    const auto *Cp = gpu_particles_arena_CellP();
    if(n > 0 && (!Pp || (N_gas > 0 && !Cp))) {return 0;}

    const int me         = ThisTask;
    const int tree_base  = All.TreeNodeIndexBase;
    const int max_nodes  = MaxNodes;
    const int n_nodes    = Numnodestree;
    const double lifetime_drift = tree_lifetime_drift();
    const uint64_t horizon_mask = tree_horizon_bin_mask();

    const Vec3<MyFloat> *soa_center = soa->center;
    const MyFloat       *soa_len    = soa->len;
    const int           *soa_father = soa->father;
    const int           *Fa         = Father;

    struct LetPayloadPoolBusyGuard {
        bool &flag;
        explicit LetPayloadPoolBusyGuard(bool &f) : flag(f) {flag = true;}
        ~LetPayloadPoolBusyGuard() {flag = false;}
    } pool_busy_guard(let_payload_dev_pool.busy);

    uint64_t *d_part_key = NULL;
    int      *d_part_tl  = NULL;
    uint64_t *d_keys     = NULL;
    int      *d_pidx     = NULL;
    int      *d_seg_id   = NULL;
    int      *d_seg_start= NULL;
    int      *d_cnt      = NULL;
    struct LETClusterWire  *d_clusters = NULL;
    struct GpuLetOrphanRaw *d_orphans  = NULL;

    struct LETClusterWire  *h_clusters = NULL;
    struct GpuLetOrphanRaw *h_orphans  = NULL;

    auto free_dev_all = [&]() {
        if(d_orphans) {
            auto *q = d_orphans; d_orphans = NULL;
            gizmo_gpu_free_device_unfenced(q);
        }
    };

    LetExSpace ex;
    int rc = 0;

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();

        auto &pool = let_payload_dev_pool;
        if(!pool.d_bbox) {
            pool.d_bbox = (LetBboxAccum *) gizmo_gpu_alloc_device(sizeof(LetBboxAccum), "let_cover_bbox_dev");
            if(pool.d_bbox) {pool.device_bytes += sizeof(LetBboxAccum);}
        }
        if(!pool.d_rsc) {
            pool.d_rsc = (LetRankScalarAccum *) gizmo_gpu_alloc_device(sizeof(LetRankScalarAccum), "let_cover_rsc_dev");
            if(pool.d_rsc) {pool.device_bytes += sizeof(LetRankScalarAccum);}
        }
        if(!pool.h_bbox_pin) {
            pool.h_bbox_pin = (LetBboxAccum *) gizmo_gpu_alloc_pinned_host(sizeof(LetBboxAccum), "let_cover_bbox_pin");
        }
        if(!pool.h_rsc_pin) {
            pool.h_rsc_pin = (LetRankScalarAccum *) gizmo_gpu_alloc_pinned_host(sizeof(LetRankScalarAccum), "let_cover_rsc_pin");
        }
        if(!pool.d_bbox || !pool.d_rsc || !pool.h_bbox_pin || !pool.h_rsc_pin || gizmo_controlled_stop_local_reason() != NULL) {
            return 0;
        }

        if(n > 0) {
            if(!pool.d_cnt) {
                pool.d_cnt = (int *) gizmo_gpu_alloc_device(sizeof(int), "let_cover_cnt");
                if(pool.d_cnt) {pool.device_bytes += sizeof(int);}
            }
            if(!pool.d_cnt || !pool.reserve_dev(pool.d_part_key, pool.part_key_cap, (size_t) n, "let_cover_part_key")
               || !pool.reserve_dev(pool.d_part_tl, pool.part_tl_cap, (size_t) n, "let_cover_part_tl")) {
                return 0;
            }
            d_part_key = pool.d_part_key;
            d_part_tl  = pool.d_part_tl;
            d_cnt      = pool.d_cnt;
        }

        /* 1. Owned topleaf union AABB reduction (into device view so bbox + classify share 1 fence). */
        Kokkos::View<LetBboxAccum, LetDevSpace, LetUnmanaged> d_bbox_v(pool.d_bbox);
        Kokkos::parallel_reduce("gpu_let_cover_bbox",
                                Kokkos::RangePolicy<LetExSpace>(ex, 0, ntl),
                                KOKKOS_LAMBDA(const int t, LetBboxAccum &acc) {
            if(dtask[t] != me) {return;}
            const int no = dni[t];
            if(no < tree_base || no >= tree_base + max_nodes) {return;}
            const int k = no - tree_base;
            if(k < 0 || k >= n_nodes) {return;}
            const double cx   = (double) soa_center[k][0];
            const double cy   = (double) soa_center[k][1];
            const double cz   = (double) soa_center[k][2];
            const double half = 0.5 * (double) soa_len[k];
            if(cx - half < acc.bmin[0]) {acc.bmin[0] = cx - half;}
            if(cy - half < acc.bmin[1]) {acc.bmin[1] = cy - half;}
            if(cz - half < acc.bmin[2]) {acc.bmin[2] = cz - half;}
            if(cx + half > acc.bmax[0]) {acc.bmax[0] = cx + half;}
            if(cy + half > acc.bmax[1]) {acc.bmax[1] = cy + half;}
            if(cz + half > acc.bmax[2]) {acc.bmax[2] = cz + half;}
            acc.found_any = 1;
        }, LetBboxReducer<LetDevSpace>(d_bbox_v));

        if(n == 0) {
            Kokkos::deep_copy(ex,
                Kokkos::View<LetBboxAccum, GIZMO_KOKKOS_PINNED_HOST_SPACE, LetUnmanaged>(pool.h_bbox_pin),
                Kokkos::View<const LetBboxAccum, LetDevSpace, LetUnmanaged>(pool.d_bbox));
            let_device_wait(ex);
            if(gizmo_gpu_check_last_error("gpu_let_cover_bbox", ntl)) {return 0;}
            const LetBboxAccum bbox_res = *pool.h_bbox_pin;
            memset(out, 0, sizeof(*out));
            if(bbox_res.found_any) {
                out->has_cover = 1;
                for(int d = 0; d < 3; ++d) {
                    out->bbox_min[d] = let_canon_zero(bbox_res.bmin[d]);
                    out->bbox_max[d] = let_canon_zero(bbox_res.bmax[d]);
                }
            }
            return 1;
        }

        /* 2. Fused particle classification + whole-rank scalar reduction (shares single fence with bbox). */
        Kokkos::View<LetRankScalarAccum, LetDevSpace, LetUnmanaged> d_rsc_v(pool.d_rsc);
        Kokkos::parallel_reduce("gpu_let_cover_classify",
                                Kokkos::RangePolicy<LetExSpace>(ex, 0, n),
                                KOKKOS_LAMBDA(const int i, LetRankScalarAccum &acc) {
            if(Pp[i].Mass <= 0) {
                d_part_key[i] = LET_KEY_NONE;
                d_part_tl[i]  = -1;
                return;
            }
            const int ptype = (int) Pp[i].Type;
            if(ptype < 0 || ptype > 5) {
                d_part_key[i] = LET_KEY_NONE;
                d_part_tl[i]  = -1;
                return;
            }
            const int fa0 = Fa[i];
            if(fa0 < 0) {
                d_part_key[i] = LET_KEY_NONE;
                d_part_tl[i]  = -1;
                return;
            }
            int tl = -1;
            const int pre_tl = part_tl[i];
            if(pre_tl >= 0 && pre_tl < ntl) {
                const int target_node = dni[pre_tl];
                if(target_node >= tree_base && target_node < tree_base + max_nodes) {
                    int no = fa0;
                    int guard = 0;
                    while(no >= tree_base && no < tree_base + n_nodes && guard++ < 1024) {
                        if(no == target_node) {tl = pre_tl; break;}
                        no = soa_father[no - tree_base];
                    }
                }
            }
            if(tl < 0) {
                d_part_key[i] = LET_KEY_NONE;
                d_part_tl[i]  = -2;
                acc.n_unbucketable++;
                if(i < acc.first_unbucketable) {acc.first_unbucketable = i;}
                return;
            }
            if(horizon_mask != ~0ULL && ptype != 5) {
                const int tb = (int) Pp[i].TimeBin;
                if(tb >= 0 && tb < 64 && (((horizon_mask >> tb) & 1ULL) == 0ULL)) {
                    d_part_key[i] = LET_KEY_NONE;
                    d_part_tl[i]  = -1;
                    return;
                }
            }

            const double oa   = let_canon_zero((double) Pp[i].OldAcc);
            const double soft = let_canon_zero((double) ForceSoftening_KernelRadius_P(i, Pp));
            const double disp = let_particle_disp_dev(i, Pp, Cp, lifetime_drift);

            if(oa   < acc.min_oa)             {acc.min_oa             = oa;}
            if(soft > acc.max_soft_t[ptype])  {acc.max_soft_t[ptype]  = soft;}
            if(soft < acc.min_soft)           {acc.min_soft           = soft;}
            if(ptype == 5)                    {acc.has_sink           = 1;}

            d_part_tl[i] = tl;
            if(dtask[tl] == me) {
                acc.n_owned_targets++;
                d_part_key[i] = let_pack_cluster_key(tl, let_octave_ieee754(soft), let_octave_ieee754(disp));
            } else {
                acc.n_orphans++;
                d_part_key[i] = LET_KEY_ORPHAN;
            }
        }, LetRankScalarReducer<LetDevSpace>(d_rsc_v));
        Kokkos::deep_copy(ex,
            Kokkos::View<LetBboxAccum, GIZMO_KOKKOS_PINNED_HOST_SPACE, LetUnmanaged>(pool.h_bbox_pin),
            Kokkos::View<const LetBboxAccum, LetDevSpace, LetUnmanaged>(pool.d_bbox));
        Kokkos::deep_copy(ex,
            Kokkos::View<LetRankScalarAccum, GIZMO_KOKKOS_PINNED_HOST_SPACE, LetUnmanaged>(pool.h_rsc_pin),
            Kokkos::View<const LetRankScalarAccum, LetDevSpace, LetUnmanaged>(pool.d_rsc));
        let_device_wait(ex);
        if(gizmo_gpu_check_last_error("gpu_let_cover_classify", n) != 0) {
            free_dev_all();
            return 0;
        }
        const LetBboxAccum bbox_res = *pool.h_bbox_pin;
        const LetRankScalarAccum rsc = *pool.h_rsc_pin;

        /* 3. Compact rare drift orphans (if any) and copy D2H in ascending particle_idx order. */
        const int n_orphans = rsc.n_orphans;
        if(n_orphans > 0) {
            d_orphans = (struct GpuLetOrphanRaw *) gizmo_gpu_alloc_device(
                (size_t) n_orphans * sizeof(struct GpuLetOrphanRaw), "let_cover_orphans");
            if(!d_orphans || gizmo_controlled_stop_local_reason() != NULL) {
                free_dev_all();
                return 0;
            }
            Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_cnt, 1), 0);
            Kokkos::parallel_for("gpu_let_cover_compact_orphans",
                                 Kokkos::RangePolicy<LetExSpace>(ex, 0, n),
                                 KOKKOS_LAMBDA(const int i) {
                if(d_part_key[i] != LET_KEY_ORPHAN) {return;}
                const int slot = Kokkos::atomic_fetch_add(d_cnt, 1);
                if(slot >= 0 && slot < n_orphans) {
                    struct GpuLetOrphanRaw r;
                    r.particle_idx = i;
                    r.topleaf      = d_part_tl[i];
                    r.type         = (int) Pp[i].Type;
                    r._pad         = 0;
                    r.oa           = let_canon_zero((double) Pp[i].OldAcc);
                    r.soft         = let_canon_zero((double) ForceSoftening_KernelRadius_P(i, Pp));
                    r.disp         = let_particle_disp_dev(i, Pp, Cp, lifetime_drift);
                    d_orphans[slot] = r;
                }
            });
            h_orphans = (struct GpuLetOrphanRaw *) malloc((size_t) n_orphans * sizeof(struct GpuLetOrphanRaw));
            if(!h_orphans) {
                let_device_wait(ex);
                free_dev_all();
                return -1;
            }
            Kokkos::deep_copy(ex,
                              Kokkos::View<struct GpuLetOrphanRaw *, Kokkos::HostSpace, LetUnmanaged>(h_orphans, (size_t) n_orphans),
                              Kokkos::View<const struct GpuLetOrphanRaw *, LetDevSpace, LetUnmanaged>(d_orphans, (size_t) n_orphans));
            let_device_wait(ex);
            if(gizmo_gpu_check_last_error("gpu_let_cover_compact_orphans", n) != 0) {
                free(h_orphans); h_orphans = NULL;
                free_dev_all();
                return 0;
            }
            gizmo_gpu_free_device_unfenced(d_orphans);
            d_orphans = NULL;
            std::sort(h_orphans, h_orphans + n_orphans,
                      [](const struct GpuLetOrphanRaw &a, const struct GpuLetOrphanRaw &b) {
                          return a.particle_idx < b.particle_idx;
                      });
        }

        /* 4. Compact owned targets -> 64-bit radix sort -> segmented run fold into LETClusterWire. */
        const int n_owned = rsc.n_owned_targets;
        int n_clusters = 0;
        if(n_owned > 0) {
            if(!pool.reserve_dev(pool.d_keys, pool.keys_cap, (size_t) n_owned, "let_cover_keys")
               || !pool.reserve_dev(pool.d_pidx, pool.pidx_cap, (size_t) n_owned, "let_cover_pidx")
               || !pool.reserve_dev(pool.d_seg_id, pool.seg_id_cap, (size_t) n_owned, "let_cover_seg_id")) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }
            d_keys   = pool.d_keys;
            d_pidx   = pool.d_pidx;
            d_seg_id = pool.d_seg_id;
            Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_cnt, 1), 0);
            Kokkos::parallel_for("gpu_let_cover_compact_owned",
                                 Kokkos::RangePolicy<LetExSpace>(ex, 0, n),
                                 KOKKOS_LAMBDA(const int i) {
                const uint64_t k = d_part_key[i];
                if(k >= LET_KEY_ORPHAN) {return;}
                const int slot = Kokkos::atomic_fetch_add(d_cnt, 1);
                if(slot >= 0 && slot < n_owned) {
                    d_keys[slot] = k;
                    d_pidx[slot] = i;
                }
            });

            if(gizmo_gpu_check_last_error("gpu_let_cover_compact_owned", n_owned) != 0) {
                let_device_wait(ex);
                free(h_orphans);
                free_dev_all();
                return 0;
            }

            Kokkos::View<uint64_t *, LetDevSpace, LetUnmanaged> keys_v(d_keys, (size_t) n_owned);
            Kokkos::View<int *,      LetDevSpace, LetUnmanaged> pidx_v(d_pidx, (size_t) n_owned);
            Kokkos::Experimental::sort_by_key(ex, keys_v, pidx_v);

            Kokkos::parallel_scan("gpu_let_cover_seg_scan",
                                  Kokkos::RangePolicy<LetExSpace>(ex, 0, n_owned),
                                  KOKKOS_LAMBDA(const int j, int &running, const bool is_final) {
                const int is_head = (j == 0 || d_keys[j] != d_keys[j - 1]) ? 1 : 0;
                running += is_head;
                if(is_final) {
                    d_seg_id[j] = running - 1;
                }
            }, n_clusters);
            const int scan_err = gizmo_gpu_check_last_error("gpu_let_cover_seg_scan", n_owned);
            if(scan_err != 0 || n_clusters <= 0) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }

            if(!pool.reserve_dev(pool.d_seg_start, pool.seg_start_cap, (size_t)(n_clusters + 1), "let_cover_seg_start")
               || !pool.reserve_dev(pool.d_clusters, pool.clusters_cap, (size_t) n_clusters, "let_cover_clusters")) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }
            d_seg_start = pool.d_seg_start;
            d_clusters  = pool.d_clusters;

            Kokkos::parallel_for("gpu_let_cover_seg_starts",
                                 Kokkos::RangePolicy<LetExSpace>(ex, 0, n_owned),
                                 KOKKOS_LAMBDA(const int j) {
                if(j == 0 || d_keys[j] != d_keys[j - 1]) {
                    d_seg_start[d_seg_id[j]] = j;
                }
                if(j == n_owned - 1) {
                    d_seg_start[n_clusters] = n_owned;
                }
            });

            Kokkos::parallel_for("gpu_let_cover_fold",
                                 Kokkos::TeamPolicy<LetExSpace>(ex, n_clusters, Kokkos::AUTO),
                                 KOKKOS_LAMBDA(const Kokkos::TeamPolicy<LetExSpace>::member_type &team) {
                const int c  = team.league_rank();
                const int j0 = d_seg_start[c];
                const int j1 = d_seg_start[c + 1];
                LetClusterAccum cl;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, j0, (j1 > j0) ? j1 : j0),
                                        [&](const int j, LetClusterAccum &a) {
                    const int i     = d_pidx[j];
                    const int ptype = (int) Pp[i].Type;
                    const double x  = let_canon_zero((double) Pp[i].Pos[0]);
                    const double y  = let_canon_zero((double) Pp[i].Pos[1]);
                    const double z  = let_canon_zero((double) Pp[i].Pos[2]);
                    const double oa   = let_canon_zero((double) Pp[i].OldAcc);
                    const double soft = let_canon_zero((double) ForceSoftening_KernelRadius_P(i, Pp));
                    const double disp = let_particle_disp_dev(i, Pp, Cp, lifetime_drift);
                    if(x < a.bmin[0]) {a.bmin[0] = x;}
                    if(y < a.bmin[1]) {a.bmin[1] = y;}
                    if(z < a.bmin[2]) {a.bmin[2] = z;}
                    if(x > a.bmax[0]) {a.bmax[0] = x;}
                    if(y > a.bmax[1]) {a.bmax[1] = y;}
                    if(z > a.bmax[2]) {a.bmax[2] = z;}
                    if(oa   < a.min_oa)   {a.min_oa   = oa;}
                    if(soft < a.min_soft) {a.min_soft = soft;}
                    if(soft > a.max_soft) {a.max_soft = soft;}
                    if(disp > a.max_disp) {a.max_disp = disp;}
                    if(ptype == 5)        {a.has_sink = 1;}
                }, LetClusterReducer(cl));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    d_clusters[c] = let_cluster_pack_wire_dev(cl);
                });
            });

            h_clusters = (struct LETClusterWire *) malloc((size_t) n_clusters * sizeof(struct LETClusterWire));
            if(!h_clusters) {
                let_device_wait(ex);
                free(h_orphans); h_orphans = NULL;
                free_dev_all();
                return -1;
            }
            if((size_t) n_clusters > pool.h_clusters_pin_cap) {
                const size_t pin_bytes = (size_t) n_clusters * sizeof(struct LETClusterWire);
                auto *pin_fresh = (struct LETClusterWire *) gizmo_gpu_alloc_pinned_host(pin_bytes, "let_cover_clusters_pin");
                if(pin_fresh) {
                    if(pool.h_clusters_pin) {gizmo_gpu_free_pinned_host(pool.h_clusters_pin);}
                    pool.h_clusters_pin = pin_fresh;
                    pool.h_clusters_pin_cap = (size_t) n_clusters;
                }
            }
            if(pool.h_clusters_pin && (size_t) n_clusters <= pool.h_clusters_pin_cap) {
                Kokkos::deep_copy(ex,
                                  Kokkos::View<struct LETClusterWire *, GIZMO_KOKKOS_PINNED_HOST_SPACE, LetUnmanaged>(pool.h_clusters_pin, (size_t) n_clusters),
                                  Kokkos::View<const struct LETClusterWire *, LetDevSpace, LetUnmanaged>(d_clusters, (size_t) n_clusters));
                let_device_wait(ex);
                memcpy(h_clusters, pool.h_clusters_pin, (size_t) n_clusters * sizeof(struct LETClusterWire));
            } else {
                Kokkos::deep_copy(ex,
                                  Kokkos::View<struct LETClusterWire *, Kokkos::HostSpace, LetUnmanaged>(h_clusters, (size_t) n_clusters),
                                  Kokkos::View<const struct LETClusterWire *, LetDevSpace, LetUnmanaged>(d_clusters, (size_t) n_clusters));
                let_device_wait(ex);
            }
            if(gizmo_gpu_check_last_error("gpu_let_cover_fold", n_clusters) != 0) {
                free(h_clusters); h_clusters = NULL;
                free(h_orphans);  h_orphans  = NULL;
                free_dev_all();
                return 0;
            }
        }

        free_dev_all();

        memset(out, 0, sizeof(*out));
        if(bbox_res.found_any) {
            for(int d = 0; d < 3; d++) {
                out->bbox_min[d] = let_canon_zero(bbox_res.bmin[d]);
                out->bbox_max[d] = let_canon_zero(bbox_res.bmax[d]);
            }
        }
        out->has_cover  = bbox_res.found_any;
        out->min_OldAcc = (rsc.min_oa   == DBL_MAX) ? 0.0 : let_canon_zero(rsc.min_oa);
        out->min_soft   = (rsc.min_soft == DBL_MAX) ? 0.0 : let_canon_zero(rsc.min_soft);
        for(int t = 0; t < 6; t++) {out->max_soft_by_type[t] = let_canon_zero(rsc.max_soft_t[t]);}
        out->has_sink   = rsc.has_sink;
        out->n_clusters = n_clusters;
        out->n_orphans  = 0;

        if(clusters_out) {*clusters_out = h_clusters;} else {free(h_clusters);}
        if(clusters_n_out) {*clusters_n_out = n_clusters;}
        if(orphans_out) {*orphans_out = h_orphans;} else {free(h_orphans);}
        if(orphans_n_out) {*orphans_n_out = n_orphans;}
        if(unbucketable_out) {*unbucketable_out = rsc.n_unbucketable;}
        if(unbucketable_first_id_out) {
            *unbucketable_first_id_out = (rsc.n_unbucketable > 0 && rsc.first_unbucketable < n)
                ? (long long) P[rsc.first_unbucketable].ID : -1LL;
        }
        rc = 1;
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        free(h_clusters); h_clusters = NULL;
        free(h_orphans);  h_orphans  = NULL;
        free_dev_all();
        rc = 0;
    }
    return rc;
}


#if !defined(SELFGRAVITY_OFF) && !defined(SUBFIND) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#include "let_wire_codec.h"
#include "gpu_let_source.h"
#ifdef GIZMO_GPU_LET_NATIVE_SOURCE
#include "gpu_let_select.h"
#endif
#endif

namespace {
static unsigned char *let_send_stage = nullptr;
static size_t let_send_stage_cap = 0;
static uint64_t let_send_lease = 0;
static bool let_send_lease_direct = false;
[[maybe_unused]] static uint64_t let_send_next_lease = 0;
}

extern "C" size_t gpu_let_pack_pinned_bytes(void) {return let_send_stage_cap;}

extern "C" int gpu_let_pack_trim_if_idle(void)
{
    if(let_send_lease || !let_send_stage) {return 0;}
    /* Staging is fenced before publishing a lease. */
    gizmo_gpu_free_pinned_host(let_send_stage);
    let_send_stage = nullptr;
    let_send_stage_cap = 0;
    return 1;
}

extern "C" void gpu_let_pack_release(void) {(void) gpu_let_pack_trim_if_idle();}

static int let_native_trim_above_budget_if_idle(void);
static void let_native_clear_leased_flags(void);

extern "C" void gpu_let_pack_native_release(uint64_t lease)
{
    if(lease && lease == let_send_lease) {
        let_send_lease = 0;
        let_native_clear_leased_flags();
        if(let_send_lease_direct) {let_native_trim_above_budget_if_idle();}
        let_send_lease_direct = false;
    }
}

#if !defined(SELFGRAVITY_OFF) && !defined(SUBFIND) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)) && defined(GIZMO_GPU_LET_NATIVE_SOURCE)
#define GIZMO_GPU_LET_NATIVE_ENABLED 1
#else
#define GIZMO_GPU_LET_NATIVE_ENABLED 0
#endif

extern "C" int gpu_let_pack_native_available(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    /* Native materialization uses the full tree's threaded particle indices
     * directly against the live particle and cell arenas. */
    if(gizmo_gpu_default_space_is_host() || NumPart <= 0 || let_send_lease ||
       gpu_topology_build_slot_map_active() || gpu_topology_build_particle_topleaf_full_npart() != NumPart) {return 0;}
    const auto *soa = gpu_gravity_tree_soa();
    return soa && soa->center && soa->nextnode_aux && soa->suns_backup &&
        Numnodestree > 0 && Numnodestree <= gpu_gravity_tree_capacity();
#else
    return 0;
#endif
}

#if GIZMO_GPU_LET_NATIVE_ENABLED
namespace {
static_assert(sizeof(LETSubtreeHeader) == 16, "LET header wire ABI");
constexpr size_t let_producer_hbm_cap = 1280ULL * 1024 * 1024;
constexpr size_t let_wire_bytes_cap = 384ULL * 1024 * 1024;
constexpr int let_task_cap = 1 << 23;
constexpr int let_level_cap = let_task_cap;
constexpr int let_record_cap = 1 << 24;
constexpr double let_producer_hbm_fraction = 0.40;
using LetPinned = GIZMO_KOKKOS_PINNED_HOST_SPACE;
using LetNativeRange = Kokkos::RangePolicy<LetExSpace, Kokkos::LaunchBounds<256, 4>>;
/* Optional RT/CR/sink fields increase projection register pressure. */
using LetProjectionRange = Kokkos::RangePolicy<LetExSpace, Kokkos::LaunchBounds<256, 0>>;

struct LetFrontierLevel {
    uint32_t count;  /* Reservation cursor written by the preceding launch. */
    int next_begin, failed;
};

struct LetNativeRunLayout {
    int root_begin, root_end;
    int peer_record_bias;
};
struct LetNativePeerLayout {
    uint64_t payload_prefix;
    int global_record;
    GpuLetPeerStream stream;
};

/* Use the same source values as the current moment build. All other particle
 * inputs retain the LET codec's source conventions and accumulation order. */
struct LetNativeProjection {
    GpuLetSource source;
    gpu_moment_refresh_precomputed_view_t precomputed;

#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    KOKKOS_INLINE_FUNCTION void particle(int p, moment_particle_src<MyFloat> &s) const
    {
        const auto &pa = source.particles[p];
        s = {};
        s.mass = pa.GravitatingMass();
        for(int d = 0; d < 3; ++d) {s.pos[d] = pa.Pos[d]; s.vel[d] = pa.Vel[d];}
        s.motion_bound = particle_motion_speed_bound(p, source.particles, source.cells);
        s.type = pa.Type;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
        s.dustmass = treecol_pixels_dust_mass(p, pa.Mass, source.particles, source.cells);
#endif
        s.force_softening = ForceSoftening_KernelRadius_P(p, source.particles);
#ifdef SINGLE_STAR_SINK_DYNAMICS
        if(pa.Type == 5) {s.kernel_radius = pa.KernelRadius;}
#endif
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
        s.sink_mass_reservoir = pa.Sink_Mass_Reservoir;
#endif
#if defined(SPECIAL_POINT_MOTION)
        for(int d = 0; d < 3; ++d) {s.acc_prevstep[d] = pa.Acc_Total_PrevStep[d];}
#endif
#if defined(SINK_CALC_DISTANCES) && defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
        s.max_feedback_vel = pa.MaxFeedbackVel;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
        for(int d = 0; d < 6; ++d) {s.tidal_prevstep[d] = pa.tidal_tensorps_prevstep.data[d];}
#endif
#ifdef RT_USE_GRAVTREE
        for(int b = 0; b < N_RT_FREQ_BINS; ++b) {s.src_lum[b] = precomputed.src_lum[size_t(p) * N_RT_FREQ_BINS + b];}
#ifdef CHIMES_STELLAR_FLUXES
        for(int b = 0; b < CHIMES_LOCAL_UV_NBINS; ++b) {
            s.src_lum_G0[b] = precomputed.src_lum_G0[size_t(p) * CHIMES_LOCAL_UV_NBINS + b];
            s.src_lum_ion[b] = precomputed.src_lum_ion[size_t(p) * CHIMES_LOCAL_UV_NBINS + b];
        }
#endif
#endif
#ifdef SINK_PHOTONMOMENTUM
        s.bh_lum = precomputed.bh_lum[p];
        for(int d = 0; d < 3; ++d) {s.bh_angle[d] = precomputed.bh_angle[p][d];}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        s.cr_inject = precomputed.cr_inject[p];
#endif
    }
#endif

    KOKKOS_INLINE_FUNCTION bool materialize(const GpuLetSelection &sel, LETNodeWire &wire) const
    {
        if(sel.source == INT_MIN && sel.aux < 0) {return source.materialize(sel, wire);}
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
        if(precomputed.valid && sel.source < 0) {
            const int p = ~sel.source;
            if(!source.is_particle(p)) {return false;}
            if(sel.aux <= -2) {
                const int q = -(sel.aux + 2);
                if(!source.is_particle(q)) {return false;}
                memset(&wire, 0, sizeof(wire));
                wire.remote_id = INT_MIN;
                moment_node_ref<MyFloat> ref;
                let_wire_moment_ref(&wire, &ref);
                moment_particle_src<MyFloat> sp, sq;
                particle(p, sp);
                particle(q, sq);
                moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, sp);
                moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, sq);
                source.fill_split_pair_geometry(p, q, wire);
                moment_finalize<MyFloat>(ref, wire.node.center);
            } else if(sel.aux < 0) {
                moment_particle_src<MyFloat> input;
                particle(p, input);
                let_emit_particle_leaf_from_src(p, source.particles[p], &input, source.ti_build, LET_WIRE_EXIT, &wire);
            } else {
#if TREE_LEAF_BUCKET_SIZE > 1
                if(!source.is_node(sel.aux)) {return false;}
                int boundary = source.tree.sibling[sel.aux - source.node_base];
                const int slot = source.bucket_slot(sel.aux, p, boundary);
                if(slot < 0) {return false;}
                memset(&wire, 0, sizeof(wire));
                wire.remote_id = sel.source;
                moment_node_ref<MyFloat> ref;
                let_wire_moment_ref(&wire, &ref);
                int n = 0;
                bool parent_cube = false;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                bool all_type4 = true;
#endif
                for(int q = p; q != boundary; q = source.tree.nextnode_aux[q]) {
                    if(!source.is_particle(q) || q >= source.tree.nextnode_aux_size || ++n > LET_BUCKET_MAX_REFIT_MEMBERS)
                        {return false;}
                    if(!parent_cube) {parent_cube = source.bucket_member_outside(sel.aux, slot, q);}
                    moment_particle_src<MyFloat> input;
                    particle(q, input);
                    moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, input);
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    all_type4 = all_type4 && source.particles[q].Type == 4;
#endif
                }
                if(n == 0) {
                    source.emit_zero_tombstone(wire);
                } else {
                    double center[3], len;
                    source.bucket_geometry(sel.aux, slot, parent_cube, center, len);
                    wire.node.center = Vec3<MyFloat>{(MyFloat) center[0], (MyFloat) center[1], (MyFloat) center[2]};
                    moment_finalize<MyFloat>(ref, wire.node.center);
                    wire.node.len = (MyFloat) len;
                    wire.node.u.d.bitflags = 1u << BITFLAG_MULTIPLEPARTICLES;
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    if(all_type4) {wire.node.u.d.bitflags |= 1u << BITFLAG_PURE_TYPE4_NODE;}
#endif
                    wire.node.Ti_current = source.ti_build;
                    wire.leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
                }
#else
                return false;
#endif
            }
            wire.node.u.d.father = -1;
            wire.node.u.d.sibling = sel.sibling;
            wire.node.u.d.nextnode = sel.nextnode;
            return true;
        }
#endif
        return source.materialize(sel, wire);
    }

    KOKKOS_INLINE_FUNCTION int classify_leaf_selection(const GpuLetSelection &sel) const
    {
        /* Precomputed source tables (gpu_moment_refresh.cc) are populated by the same
         * gravtree_fill_particle_source_inputs() gates and explicitly zero non-emitters,
         * so classify_plain_leaf_fast() is exact for both live and precomputed inputs. */
        return source.classify_plain_leaf_fast(sel);
    }
};

/* Device-resident leaf-kind accumulator for zero-host-fence parallel_reduce. */
struct LetLeafKindCounts {
    int plain, rt, compact, full;
    KOKKOS_INLINE_FUNCTION void operator+=(const LetLeafKindCounts &o)
    {
        plain += o.plain;
        rt += o.rt;
        compact += o.compact;
        full += o.full;
    }
};

/* The lease protects these exact device selections until the last MPI round. */
struct LetNativeDirectPack {
    LetNativeProjection projection;
    let_wire_kind_sizes sizes;
    GpuLetSelection *selections;
    unsigned char *kinds;
    uint64_t *offsets;
    int *failed;
    LetEncodeSlice *device_slices;
    std::vector<LetEncodeSlice> slices;
    std::vector<int> record_prefix;
    const LETSubtreeHeader *device_headers;
    std::vector<LETSubtreeHeader> headers;
    std::vector<int> chunk_prefix;
    std::vector<int> chunks;  /* pairs of exclusive peer record end and padded bytes */
};
static LetNativeDirectPack let_direct_pack;

/* Persistent direct-LET refresh descriptor (OTH-04 Option A1): remembers the
 * shipped per-peer selections & peer layout from the last full direct LET build
 * so an in-place tree refit can re-classify & re-encode refreshed moments without
 * re-running cover build, BVH walk, BFS selection, or header/link placement.
 * Automatically invalidated whenever let_native_device evicts any kept pointer. */
struct LetDirectRefreshState {
    bool valid = false;
    int nranks = 0;
    int npart = 0;
    int live_nodes = 0;
    int total_records = 0;
    int total_headers = 0;
    int min_chunk_records = 0;
    GpuLetSelection *selections = nullptr;
    unsigned char *kinds = nullptr;
    uint64_t *offsets = nullptr;
    int *failed = nullptr;
    LetEncodeSlice *device_slices = nullptr;
    std::vector<LetNativePeerLayout> peer;
};
static LetDirectRefreshState let_direct_refresh;

static inline bool let_direct_refresh_holds(const void *ptr)
{
    if(!let_direct_refresh.valid || !ptr) {return false;}
    return ptr == let_direct_refresh.selections || ptr == let_direct_refresh.kinds ||
           ptr == let_direct_refresh.offsets || ptr == let_direct_refresh.failed ||
           ptr == let_direct_refresh.device_slices;
}

static inline void let_direct_refresh_note_freed(const void *ptr)
{
    if(let_direct_refresh_holds(ptr)) {
        let_direct_refresh.valid = false;
    }
}

/* Header prefixes fit in the low 23 bits. The remaining bits hold a sum
 * over disjoint subtrees, including saturated counts from oversized packs. */
constexpr int let_header_bits = 23;
constexpr uint64_t let_header_mask = (uint64_t(1) << let_header_bits) - 1;

KOKKOS_INLINE_FUNCTION int let_native_subtree_records(const GpuLetTask *tasks, int first, int count)
{
    int n = 0;
    for(int j = 0; j < count; ++j) {
        n += tasks[first + j].records;
        if(n > let_record_cap) {return let_record_cap + 1;}
    }
    return n;
}

/* Convert global packed positions to peer-relative links as each consecutive
 * child group receives its bases. The source parent and opener are dead here. */
KOKKOS_INLINE_FUNCTION void let_native_place_children(GpuLetTask *tasks, int first, int count,
                                                     int base, int bias, int continuation)
{
    for(int j = 0; j < count; ++j) {
        auto &child = tasks[first + j];
        child.base_record = base;
        base += child.records;
        child.sibling = j + 1 < count ? base - bias : continuation;
    }
}

KOKKOS_INLINE_FUNCTION int let_native_record_peer(const LetNativePeerLayout *peers, int nranks, int i)
{
    int lo = 0, hi = nranks;
    while(hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        if(peers[mid].global_record <= i) {lo = mid;}
        else {hi = mid;}
    }
    return lo;
}

struct LetNativeDeviceBuffers {
    struct Slot {void *ptr = nullptr; size_t bytes = 0; bool leased = false;};
    std::vector<Slot> slots;
    size_t resident = 0;

    void release(Slot &slot)
    {
        if(slot.ptr) {
            let_direct_refresh_note_freed(slot.ptr);
            Kokkos::kokkos_free<LetDevSpace>(slot.ptr);
        }
        resident -= slot.bytes;
        slot = {};
    }
    void clear_leased_flags()
    {
        for(auto &slot : slots) {slot.leased = false;}
    }
    template<class... Ptrs> void keep(Ptrs... ptrs)
    {
        /* Keep slot indices stable. An emptied slot has zero capacity, so
         * the next nonempty allocation at that index must allocate again. */
        for(auto &slot : slots) {
            if(slot.ptr && !((slot.ptr == ptrs) || ...)) {release(slot);}
            else if(slot.ptr) {slot.leased = true;}
        }
    }
    /* Retain leased slots plus non-leased slots up to retain_cap (evicting largest
     * non-leased slots first so ~18 small metadata slots stay warm across direct builds).
     * Non-leased slots remain reclaimable by trim_unleased() during an active lease. */
    template<class... Ptrs> void trim_unkept_to(size_t retain_cap, Ptrs... ptrs)
    {
        for(auto &slot : slots) {
            slot.leased = (slot.ptr && ((slot.ptr == ptrs) || ...));
        }
        while(resident > retain_cap) {
            size_t best_idx = slots.size();
            size_t best_bytes = 0;
            for(size_t i = 0; i < slots.size(); ++i) {
                if(slots[i].ptr && !slots[i].leased && slots[i].bytes > best_bytes) {
                    best_bytes = slots[i].bytes;
                    best_idx = i;
                }
            }
            if(best_idx == slots.size()) {break;}
            release(slots[best_idx]);
        }
    }
    int release_unleased()
    {
        int trimmed = 0;
        for(auto &slot : slots) {
            if(slot.ptr && !slot.leased) {
                release(slot);
                trimmed = 1;
            }
        }
        return trimmed;
    }
    int trim_to_cap_preserving_refresh(size_t cap)
    {
        int trimmed = 0;
        for(int pass = 0; pass < 2 && resident > cap; ++pass) {
            while(resident > cap) {
                size_t best_idx = slots.size();
                size_t best_bytes = 0;
                for(size_t i = 0; i < slots.size(); ++i) {
                    if(!slots[i].ptr || slots[i].leased) {continue;}
                    if(pass == 0 && let_direct_refresh_holds(slots[i].ptr)) {continue;}
                    if(slots[i].bytes > best_bytes) {
                        best_bytes = slots[i].bytes;
                        best_idx = i;
                    }
                }
                if(best_idx == slots.size()) {break;}
                release(slots[best_idx]);
                trimmed = 1;
            }
        }
        return trimmed;
    }
    void clear()
    {
        for(auto &slot : slots) {
            if(slot.ptr) {release(slot);}
        }
    }
};
static LetNativeDeviceBuffers let_native_device;
static bool let_native_active;

static size_t let_native_retain_cap(void)
{
    if(!gizmo_gpu_let_hbm_fits(0)) {return 0ULL;}
    return gizmo_device_has_room(1024ULL << 20, 0.5) ? (384ULL << 20)
         : gizmo_device_has_room(512ULL << 20, 0.5) ? (128ULL << 20) : 0ULL;
}

/* Pack calls are rank-local and serialized. Protect in-flight storage from
 * the idle-memory reclamation hook, including allocations made by this pack. */
struct LetNativeScratch {
    GpuLetPackOutput &out;
    size_t limit, used = 0;
    size_t next = 0;
    bool direct;

    LetNativeScratch(GpuLetPackOutput &out_, size_t limit_, bool direct_) : out(out_), limit(limit_), direct(direct_)
    {
        let_native_active = true;
        if(let_native_device.resident > limit) {
            for(size_t i = let_native_device.slots.size(); i > 0 && let_native_device.resident > limit; --i) {
                let_native_device.release(let_native_device.slots[i - 1]);
            }
        }
    }
    ~LetNativeScratch()
    {
        if(!let_send_lease) {
            if(out.decline == GpuLetDeclineHbmCap || out.decline == GpuLetDeclineAlloc) {
                let_native_device.clear();
            } else {
                const size_t retain_cap = let_native_retain_cap();
                for(size_t i = let_native_device.slots.size(); i > 0 && let_native_device.resident > retain_cap; --i) {
                    let_native_device.release(let_native_device.slots[i - 1]);
                }
            }
        }
        let_native_active = false;
    }
    bool make_room(size_t bytes, size_t idle_begin)
    {
        auto &pool = let_native_device;
        for(size_t i = idle_begin; i < pool.slots.size() && bytes > limit - pool.resident; ++i) {
            pool.release(pool.slots[i]);
        }
        if(bytes > limit - pool.resident || (direct && !gizmo_gpu_let_hbm_fits(bytes))) {return false;}
        if(gizmo_device_has_room(bytes, let_producer_hbm_fraction)) {return true;}
        for(size_t i = idle_begin; i < pool.slots.size(); ++i) {pool.release(pool.slots[i]);}
        return gizmo_device_has_room(bytes, let_producer_hbm_fraction);
    }
    template<class... Ptrs> void keep(Ptrs... ptrs)
    {
        let_native_device.keep(ptrs...);
        used = let_native_device.resident;
    }
    template<class... Ptrs> void trim_unkept_to(size_t retain_cap, Ptrs... ptrs)
    {
        let_native_device.trim_unkept_to(retain_cap, ptrs...);
        used = let_native_device.resident;
    }
    void release_last()
    {
        auto &slot = let_native_device.slots[--next];
        used -= slot.bytes;
        let_native_device.release(slot);
    }
    bool can_fit(size_t bytes)
    {
        const auto &slots = let_native_device.slots;
        return (next < slots.size() && bytes <= slots[next].bytes) || make_room(bytes, next);
    }
    template<class T> T *alloc(size_t n, const char *label)
    {
        auto &pool = let_native_device;
        if(next == pool.slots.size()) {pool.slots.emplace_back();}
        auto &slot = pool.slots[next++];
        if(n == 0) {return nullptr;}
        if(n > (limit - used) / sizeof(T)) {
            out.decline = GpuLetDeclineHbmCap;
            throw std::bad_alloc();
        }
        const size_t bytes = n * sizeof(T);
        if(bytes > slot.bytes || slot.bytes > limit - used ||
           (slot.bytes > (64ULL << 20) && bytes < slot.bytes / 4)) {
            pool.release(slot);
            /* Later slots contain only data from previous builds. */
            if(!make_room(bytes, next)) {
                out.decline = GpuLetDeclineHbmCap;
                throw std::bad_alloc();
            }
            /* Exact allocations keep the producer and installer accounting in bytes. */
            auto allocate = [=]() -> void * {
                return Kokkos::kokkos_malloc<LetDevSpace>(label, bytes);
            };
            try {slot.ptr = allocate();}
            catch(const std::exception &) {
                out.decline = GpuLetDeclineAlloc;
                for(size_t i = next; i < pool.slots.size(); ++i) {pool.release(pool.slots[i]);}
                gizmo_gpu_device_cache_drain();
                slot.ptr = allocate();
                out.decline = GpuLetDeclineFrontier;
            }
            if(!slot.ptr) {throw std::bad_alloc();}
            slot.bytes = bytes;
            pool.resident += bytes;
        }
        used += slot.bytes;
        return static_cast<T *>(slot.ptr);
    }
};

static unsigned char *let_meta_pin = nullptr;
static size_t let_meta_pin_cap = 0;
static constexpr size_t let_meta_pin_max = 32ULL << 20;

static int let_trim_meta_pin()
{
    if(!let_native_active && let_meta_pin) {
        gizmo_gpu_free_pinned_host(let_meta_pin);
        let_meta_pin = nullptr;
        let_meta_pin_cap = 0;
        return 1;
    }
    return 0;
}

struct LetMetaPinCursor {
    size_t off = 0;
    bool enabled = !gizmo_gpu_is_host_backend();

    void reset() { off = 0; }

    template<class T>
    T *alloc(size_t n)
    {
        if(!enabled || n == 0) {return nullptr;}
        const size_t align = std::max(alignof(T), size_t(16));
        const size_t start = (off + align - 1) & ~(align - 1);
        if(n > (SIZE_MAX - start) / sizeof(T)) {return nullptr;}
        const size_t end = start + n * sizeof(T);
        if(end > let_meta_pin_max) {return nullptr;}
        if(end > let_meta_pin_cap) {
            if(off != 0) {return nullptr;} /* never reallocate while earlier async DMAs are in flight */
            const size_t grow = std::min(let_meta_pin_max, std::max(end, std::max(size_t(4ULL << 20), let_meta_pin_cap * 2)));
            unsigned char *next = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(grow, "let_native_meta_pin"));
            if(!next) {enabled = false; return nullptr;}
            if(let_meta_pin) {gizmo_gpu_free_pinned_host(let_meta_pin);}
            let_meta_pin = next;
            let_meta_pin_cap = grow;
        }
        off = end;
        return reinterpret_cast<T *>(let_meta_pin + start);
    }

    bool reserve_total(size_t total_bytes)
    {
        if(!enabled || total_bytes == 0 || total_bytes > let_meta_pin_max) {return false;}
        if(total_bytes <= let_meta_pin_cap) {return true;}
        if(off != 0) {return false;}
        const size_t grow = std::min(let_meta_pin_max, std::max(total_bytes, std::max(size_t(4ULL << 20), let_meta_pin_cap * 2)));
        unsigned char *next = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(grow, "let_native_meta_pin"));
        if(!next) {enabled = false; return false;}
        if(let_meta_pin) {gizmo_gpu_free_pinned_host(let_meta_pin);}
        let_meta_pin = next;
        let_meta_pin_cap = grow;
        return true;
    }
};

template<class HostSpace = Kokkos::HostSpace, class T>
static void let_native_upload(const LetExSpace &ex, T *to, const T *from, size_t n)
{
    if(!n) {return;}
    Kokkos::deep_copy(ex, Kokkos::View<T *, LetDevSpace, LetUnmanaged>(to, n),
        Kokkos::View<const T *, HostSpace, LetUnmanaged>(from, n));
}
template<class T>
static bool let_native_upload_staged(const LetExSpace &ex, LetMetaPinCursor &pin, T *to, const T *from, size_t n)
{
    if(!n) {return true;}
    T *buf = pin.alloc<T>(n);
    if(buf) {
        memcpy(buf, from, n * sizeof(T));
        let_native_upload<LetPinned>(ex, to, buf, n);
        return true;
    }
    let_native_upload(ex, to, from, n);
    return false;
}
template<class T> static void let_native_read(const LetExSpace &ex, T *to, const T *from, size_t n)
{
    if(!n) {return;}
    Kokkos::deep_copy(ex, Kokkos::View<T *, Kokkos::HostSpace, LetUnmanaged>(to, n),
        Kokkos::View<const T *, LetDevSpace, LetUnmanaged>(from, n));
}
template<class T>
static T *let_native_read_staged(const LetExSpace &ex, LetMetaPinCursor &pin, T *fallback_dst, const T *from, size_t n)
{
    if(!n) {return nullptr;}
    T *buf = pin.alloc<T>(n);
    if(buf) {
        Kokkos::deep_copy(ex, Kokkos::View<T *, LetPinned, LetUnmanaged>(buf, n),
            Kokkos::View<const T *, LetDevSpace, LetUnmanaged>(from, n));
        return buf;
    }
    let_native_read(ex, fallback_dst, from, n);
    return nullptr;
}

static void let_build_device_source_ranges(const LetExSpace &ex, const GpuLetPackInput &in,
    LETSourceRange *ranges, const LETSourceRange *host_ranges, const GpuLetSource &source)
{
    if(ranges && host_ranges) {
        let_native_upload(ex, ranges, host_ranges, size_t(2) * in.ntop - 1);
    } else if(ranges) {
        /* Each interval has its reference pre-order index. Build leaves first,
         * then merge each level in child order. */
        int depth = 0;
        while((1 << depth) < in.ntop) {++depth;}
        auto build_node = KOKKOS_LAMBDA(int level, int path) {
            int lo = 0, hi = in.ntop, index = 0;
            for(int bit = level - 1; bit >= 0; --bit) {
                if(hi - lo == 1) {return;}
                const int mid = lo + (hi - lo) / 2;
                if(path & (1 << bit)) {index += 2 * (mid - lo); lo = mid;}
                else {++index; hi = mid;}
            }
            LETSourceRange result = {};
            result.end = hi;
            auto &b = result.bounds;
            if(hi - lo == 1) {
                const int node = in.top[lo].node;
                if(source.is_node(node)) {
                    const int k = node - in.node_base;
                    const auto &t = source.tree;
                    result.can_prune = (t.bitflags[k] & (1u << BITFLAG_MULTIPLEPARTICLES)) && t.mass[k] > 0;
                    if(!result.can_prune) {ranges[index] = result; return;}
                    b.max_len = t.len[k];
                    if(in.lifetime_dti > 0) {b.max_len += TREE_NODE_WIDENING_DELTA((double) t.vmax[k], in.lifetime_drift);}
                    b.max_mass = t.mass[k]; b.max_soft = t.maxsoft[k];
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
                    b.has_sink = t.N_SINK[k] > 0;
#endif
                    for(int d = 0; d < 3; ++d) {
                        b.cen[d] = t.center[k][d];
                        const double distance = fabs((double) t.s[k][d] - b.cen[d]);
                        if(!Kokkos::isfinite(distance)) {
                            result.can_prune = false;
                            ranges[index] = result;
                            return;
                        }
                        b.half = gpu_let_max(b.half, distance);
                    }
                    result.can_prune &= b.max_len >= 0 && b.max_soft >= 0;
                }
            } else {
                const auto &left = ranges[index + 1], &right = ranges[index + 2 * ((hi - lo) / 2)];
                result.can_prune = left.can_prune && right.can_prune;
                if(result.can_prune) {
                    const auto &l = left.bounds, &r = right.bounds;
                    b.max_len = gpu_let_max(l.max_len, r.max_len);
                    b.max_mass = gpu_let_max(l.max_mass, r.max_mass);
                    b.max_soft = gpu_let_max(l.max_soft, r.max_soft);
                    b.has_sink = l.has_sink || r.has_sink;
                    for(int d = 0; d < 3; ++d) {
                        const double min_l = l.cen[d] - l.half, min_r = r.cen[d] - r.half;
                        const double low = min_r < min_l ? min_r : min_l;
                        b.cen[d] = 0.5 * (low + gpu_let_max(l.cen[d] + l.half, r.cen[d] + r.half));
                        b.half = gpu_let_max(b.half, gpu_let_max(fabs(l.cen[d] - b.cen[d]) + l.half,
                                                               fabs(r.cen[d] - b.cen[d]) + r.half));
                    }
                    b.half = nextafter(b.half, DBL_MAX);
                }
            }
            ranges[index] = result;
        };
        if(in.ntop <= 4096 && depth <= 12) {
            /* Single-workgroup fused tree reduction across all depth+1 levels
             * (portable Kokkos::AUTO team size across HIP, CUDA, and CPU OpenMP). */
            Kokkos::TeamPolicy<LetExSpace> team_pol(ex, 1, Kokkos::AUTO);
            Kokkos::parallel_for("let_source_ranges_fused", team_pol,
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<LetExSpace>::member_type &team) {
                    for(int level = depth; level >= 0; --level) {
                        const int n_level = 1 << level;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 0, n_level),
                            [&](int path) { build_node(level, path); });
                        team.team_barrier();
                    }
                });
        } else {
            for(int level = depth; level >= 0; --level) {
                Kokkos::parallel_for("let_source_ranges", LetNativeRange(ex, 0, 1 << level),
                    KOKKOS_LAMBDA(int path) { build_node(level, path); });
            }
        }
    }
}

/* Keep the rank-wide prefilter with the GPU source bounds. The host-built
 * peer root is the raw aggregate, before the spatial tree's invalid-box handling. */
static void let_prefilter_device_covers(const LetExSpace &ex, const GpuLetPackInput &in,
    GpuLetRun *runs, const LETSourceRange *ranges)
{
    if(!ranges) {return;}
    Kokkos::parallel_for("let_cover_prefilter", LetNativeRange(ex, 0, in.nruns), KOKKOS_LAMBDA(int i) {
        auto &run = runs[i];
        const auto &peer = in.peers[run.peer];
        if(!(run.flags & GpuLetRunRange) || !peer.spatial_count || !ranges[0].can_prune) {return;}
        const bool lazy = run.flags & GpuLetRunLazy;
        if(!lazy && (peer.spatial_count + 1) / 2 > 62) {return;}
        GpuLetBoundDistances distances;
        GpuLetQueryStats stats;
        const auto &b = ranges[0].bounds;
        if(gpu_let_bound_distances(in, b, peer.root, distances, !lazy && peer.spatial_count > 1) &&
           !gpu_let_bound_opens(in, stats, peer.root, distances.lower, b.max_len, b.max_mass, b.max_soft, b.has_sink))
            {run.flags |= GpuLetRunRootClosed;}
    });
}

/* Called after a successful fence. An explicit device endrun still requests
 * a collective stop. Runtime errors in this speculative path can fall back. */
static bool let_native_check_error(const char *stage)
{
    int code = 0, line = 0;
    const bool device_endrun = gizmo_gpu_consume_device_error(&code, &line) != 0;
#ifdef KOKKOS_ENABLE_HIP
    const auto status = hipGetLastError();
    const bool runtime_error = status != hipSuccess;
#else
    const auto status = cudaGetLastError();
    const bool runtime_error = status != cudaSuccess;
#endif
    if(device_endrun) {
        char reason[256];
        snprintf(reason, sizeof(reason), "%s: device endrun code=%d line=%d", stage, code, line);
        gizmo_request_controlled_stop(code, reason, __FILE__, __LINE__, __FUNCTION__);
    }
    return device_endrun || runtime_error;
}

/* The forward pass places children from subtree leaf counts. While the
 * team reduces by depth, the geometry lanes hold unclamped extrema. */
struct LetCompactAssembly {
    using Cover = GpuLetCoverLayout;
    double *real;
    int *integer;
    size_t stride;
    int offset;

    KOKKOS_INLINE_FUNCTION double &value(int field, int node) const {return real[field * stride + offset + node];}
    KOKKOS_INLINE_FUNCTION int &link(int field, int node) const {return integer[field * stride + offset + node];}

    KOKKOS_INLINE_FUNCTION void span(int node, int first, int leaves, int escape, int depth) const
    {
        link(Cover::Left, node) = first;
        link(Cover::Right, node) = leaves;
        link(Cover::Escape, node) = escape;
        link(Cover::HasSink, node) = depth;
    }

    KOKKOS_INLINE_FUNCTION static uint64_t bits(double x)
    {
        uint64_t u;
        memcpy(&u, &x, sizeof(u));
        return u;
    }

    KOKKOS_INLINE_FUNCTION static int invalid_axes(const GpuLetCoverLeaf &leaf)
    {
        int invalid = 0;
        for(int d = 0; d < 3; ++d) {
            if(!(let_isfinite_ieee754(leaf.bmin[d]) && let_isfinite_ieee754(leaf.bmax[d]) &&
                 leaf.bmin[d] <= leaf.bmax[d])) {invalid |= 1 << d;}
        }
        return invalid;
    }

    KOKKOS_INLINE_FUNCTION int build_links(int nodes, const GpuLetCoverTopology *topology, int *ends) const
    {
        int max_depth = 0;
        const int nleaf = (nodes + 1) / 2;
        int split_index = 0;
        span(0, 0, nleaf, -1, 0);
        for(int node = 0; node < nodes; ++node) {
            const int first = link(Cover::Left, node), count = link(Cover::Right, node);
            const int depth = link(Cover::HasSink, node);
            if(depth > GpuLetCompactCover::DepthLimit) {return -1;}
            if(depth > max_depth) {max_depth = depth;}
            ++ends[depth];
            int left = -1, right = -1;
            if(count > 1) {
                if(split_index >= nleaf - 1) {return -1;}
                const int delta = topology[split_index++].left_leaves;
                if(delta <= 0 || delta >= count) {return -1;}
                left = node + 1;
                right = node + 2 * delta;
                span(left, first, delta, right, depth + 1);
                span(right, first + delta, count - delta, link(Cover::Escape, node), depth + 1);
            } else {
                /* Encode the leaf index until the final link store. */
                left = ~topology[first].leaf;
            }
            link(Cover::Left, node) = left;
            link(Cover::Right, node) = right;
        }
        if(split_index != nleaf - 1) {return -1;}
        int offset = 0;
        for(int depth = 0; depth <= max_depth; ++depth) {
            const int count = ends[depth];
            ends[depth] = offset;
            offset += count;
        }
        return max_depth;
    }

    KOKKOS_INLINE_FUNCTION bool reduce_node(int node, const GpuLetCoverLeaf *leaf) const
    {
        const int l = link(Cover::Left, node), r = link(Cover::Right, node);
        if(l < 0) {
            const auto &in = leaf[~l];
            for(int d = 0; d < 3; ++d) {
                value(Cover::Center + d, node) = in.bmin[d] < DBL_MAX ? in.bmin[d] : DBL_MAX;
                value(Cover::Half + d, node) = in.bmax[d] > -DBL_MAX ? in.bmax[d] : -DBL_MAX;
            }
            value(Cover::MaxSoft, node) = in.opening.max_soft;
            value(Cover::MinSoft, node) = in.opening.min_soft;
            value(Cover::OldAcc, node) = in.opening.aold_min;
            if(in.opening.has_sink & ~1) {return false;}
            link(Cover::HasSink, node) = in.opening.has_sink | (invalid_axes(in) << 1);
        } else {
            for(int d = 0; d < 3; ++d) {
                const double lmin = value(Cover::Center + d, l), rmin = value(Cover::Center + d, r);
                const double lmax = value(Cover::Half + d, l), rmax = value(Cover::Half + d, r);
                if(((rmin == lmin) && ((bits(rmin) ^ bits(lmin)) >> 63)) ||
                   ((rmax == lmax) && ((bits(rmax) ^ bits(lmax)) >> 63))) {return false;}
                value(Cover::Center + d, node) = rmin < lmin ? rmin : lmin;
                value(Cover::Half + d, node) = rmax > lmax ? rmax : lmax;
            }
            const double lmax = value(Cover::MaxSoft, l), rmax = value(Cover::MaxSoft, r);
            const double lmin = value(Cover::MinSoft, l), rmin = value(Cover::MinSoft, r);
            const double lold = value(Cover::OldAcc, l), rold = value(Cover::OldAcc, r);
            value(Cover::MaxSoft, node) = lmax > rmax ? lmax : rmax;
            value(Cover::MinSoft, node) = lmin < rmin ? lmin : rmin;
            value(Cover::OldAcc, node) = lold < rold ? lold : rold;
            link(Cover::HasSink, node) = link(Cover::HasSink, l) | link(Cover::HasSink, r);
        }
        return true;
    }

    KOKKOS_INLINE_FUNCTION bool check_root(GpuLetPeerCover &peer, const GpuLetCoverLeaf *leaf, bool direct) const
    {
        const int nleaf = (peer.spatial_count + 1) / 2;
        /* The direct root stub uses the canonical (unpermuted) leaf order
         * and its initial extrema. It is distinct from the BVH root slot. */
        LETCoverNode root = peer.root;
        root.c0 = nleaf > 1 ? -2 : -1;
        double lo[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, hi[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        int invalid = 0;
        for(int k = 0; k < nleaf; ++k) {
            const auto &in = leaf[k];
            const auto &o = in.opening;
            if(o.max_soft > root.max_soft) {root.max_soft = o.max_soft;}
            if(o.min_soft < root.min_soft) {root.min_soft = o.min_soft;}
            if(o.aold_min < root.aold_min) {root.aold_min = o.aold_min;}
            root.has_sink |= o.has_sink;
            invalid |= invalid_axes(in);
            for(int d = 0; d < 3; ++d) {
                if(in.bmin[d] < lo[d]) {lo[d] = in.bmin[d];}
                if(in.bmax[d] > hi[d]) {hi[d] = in.bmax[d];}
            }
        }
        if(invalid != (link(Cover::HasSink, 0) >> 1)) {return false;}
        for(int d = 0; d < 3; ++d) {
            if(bits(lo[d]) != bits(value(Cover::Center + d, 0)) ||
               bits(hi[d]) != bits(value(Cover::Half + d, 0))) {return false;}
            root.cen[d] = 0.5 * (lo[d] + hi[d]);
            root.half[d] = 0.5 * (hi[d] - lo[d]);
        }
        if(direct) {peer.root = root;}
        return true;
    }

    KOKKOS_INLINE_FUNCTION void finish_node(int node) const
    {
        const int flags = link(Cover::HasSink, node);
        const int invalid = link(Cover::Left, node) >= 0 ? flags >> 1 : 0;
        for(int d = 0; d < 3; ++d) {
            const bool clamp = (invalid & (1 << d)) != 0;
            const double lo = clamp ? -DBL_MAX : value(Cover::Center + d, node);
            const double hi = clamp ? DBL_MAX : value(Cover::Half + d, node);
            const double extent = hi - lo;
            value(Cover::Center + d, node) = 0.5 * (lo + hi);
            value(Cover::Half + d, node) = 0.5 * extent;
        }
        if(link(Cover::Left, node) < -1) {link(Cover::Left, node) = -1;}
        link(Cover::HasSink, node) = flags & 1;
    }
};

/* Each peer has 2*nleaf-1 nodes and 2*nleaf topology integers. After
 * linking, reuse those integers for the nodes grouped by depth. */
KOKKOS_INLINE_FUNCTION static int &let_cover_depth_node(GpuLetCoverTopology *topology, int i)
{
    auto &slot = topology[i / 2];
    return i % 2 ? slot.left_leaves : slot.leaf;
}

static bool let_assemble_compact_covers(const LetExSpace &ex, GpuLetCompactCover layout, unsigned char *compact,
                                        GpuLetPeerCover *peers, double *real, int *integer, size_t stride, bool direct)
{
    using Policy = Kokkos::TeamPolicy<LetExSpace>;
    constexpr int depth_slots = GpuLetCompactCover::DepthLimit + 1;
    int invalid = 0;
    Kokkos::parallel_reduce("gpu_let_assemble_covers",
        Policy(ex, layout.nranks, 64).set_scratch_size(0, Kokkos::PerTeam((depth_slots + 1) * sizeof(int))),
        KOKKOS_LAMBDA(const Policy::member_type &team, int &failures) {
            const int rank = team.league_rank();
            const auto &desc = layout.peers(compact)[rank];
            const int nodes = desc.cover.spatial_count;
            if(!nodes) {
                if(team.team_rank() == 0) {peers[rank] = desc.cover;}
                return;
            }
            const LetCompactAssembly assembly = {real, integer, stride, desc.cover.offset};
            const auto *leaf = layout.leaves(compact) + desc.leaf_offset;
            auto *topology = layout.topology(compact) + desc.leaf_offset;
            auto *ends = static_cast<int *>(team.team_shmem().get_shmem((depth_slots + 1) * sizeof(int)));
            if(team.team_rank() == 0) {
                for(int d = 0; d < depth_slots; ++d) {ends[d] = 0;}
                ends[depth_slots] = assembly.build_links(nodes, topology, ends);
            }
            team.team_barrier();
            const int max_depth = ends[depth_slots];
            if(max_depth < 0) {
                if(team.team_rank() == 0) {++failures;}
                return;
            }
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nodes), [&](int node) {
                const int depth = assembly.link(GpuLetCoverLayout::HasSink, node);
                const int slot = Kokkos::atomic_fetch_add(&ends[depth], 1);
                let_cover_depth_node(topology, slot) = node;
            });
            team.team_barrier();
            for(int depth = max_depth; depth >= 0; --depth) {
                const int begin = depth ? ends[depth - 1] : 0;
                int bad_nodes = 0;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, begin, ends[depth]), [&](int i, int &bad) {
                    if(!assembly.reduce_node(let_cover_depth_node(topology, i), leaf)) {++bad;}
                }, bad_nodes);
                if(bad_nodes) {
                    if(team.team_rank() == 0) {++failures;}
                    return;
                }
                team.team_barrier();
            }
            if(team.team_rank() == 0) {
                GpuLetPeerCover peer = desc.cover;
                if(max_depth > peer.max_depth) {peer.max_depth = max_depth;}
                if(!assembly.check_root(peer, leaf, direct)) {peer.max_depth = -1; ++failures;}
                peers[rank] = peer;
            }
            team.team_barrier();
            if(peers[rank].max_depth >= 0) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nodes),
                    [&](int node) {assembly.finish_node(node);});
            }
        }, invalid);
    return invalid == 0;
}

#ifdef LET_GPU_VERIFY_BITWISE
static bool let_verify_compact_covers(LetExSpace &ex, const GpuLetPackInput &in,
                                      const GpuLetPeerCover *peers, const double *real, const int *integer)
{
    using Cover = GpuLetCoverLayout;
    std::vector<GpuLetPeerCover> host_peers(in.nranks);
    std::vector<double> host_real(Cover::RealFields * size_t(in.ncover));
    std::vector<int> host_int(Cover::IntFields * size_t(in.ncover));
    try {
        let_native_read(ex, host_peers.data(), peers, host_peers.size());
        let_native_read(ex, host_real.data(), real, host_real.size());
        let_native_read(ex, host_int.data(), integer, host_int.size());
        let_device_wait(ex);
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        throw;
    }
    for(int r = 0; r < in.nranks; ++r) {
        const auto &a = host_peers[r], &b = in.peers[r];
        const auto &x = a.root, &y = b.spatial_count ? in.compact_verify_roots[r] : b.root;
        bool same = a.offset == b.offset && a.spatial_count == b.spatial_count && a.max_depth == b.max_depth &&
                    x.c0 == y.c0 && x.c1 == y.c1 && x.has_sink == y.has_sink &&
                    memcmp(x.cen, y.cen, sizeof(x.cen)) == 0 && memcmp(x.half, y.half, sizeof(x.half)) == 0 &&
                    memcmp(&x.max_soft, &y.max_soft, sizeof(double)) == 0 &&
                    memcmp(&x.min_soft, &y.min_soft, sizeof(double)) == 0 &&
                    memcmp(&x.aold_min, &y.aold_min, sizeof(double)) == 0;
        for(int f = 0; same && f < Cover::RealFields; ++f) {
            const size_t i = f * size_t(in.ncover) + b.offset;
            same = memcmp(host_real.data() + i, in.cover_real + i, b.spatial_count * sizeof(double)) == 0;
        }
        for(int f = 0; same && f < Cover::IntFields; ++f) {
            const size_t i = f * size_t(in.ncover) + b.offset;
            same = memcmp(host_int.data() + i, in.cover_int + i, b.spatial_count * sizeof(int)) == 0;
        }
        if(!same) {
            printf("LET_GPU_VERIFY_BITWISE MISMATCH [device cover] rank=%d peer=%d nodes=%d depth=%d/%d\n",
                   ThisTask, r, b.spatial_count, a.max_depth, b.max_depth);
            fflush(stdout);
            return false;
        }
    }
    return true;
}
#endif

static std::vector<GpuLetPeerStream> let_send_peers;
static std::vector<uint64_t> let_send_open_tests;
/* This pool serves H2D only and has its own cap outside the wire staging
 * budget. Both growth attempts are checked against shared node RAM. */
struct LetNativeHostCover {
    double *real = nullptr;
    int *integer = nullptr;
    size_t capacity = 0;
    bool borrowed = false;

    void clear()
    {
        gizmo_gpu_free_pinned_host(real);
        gizmo_gpu_free_pinned_host(integer);
        real = nullptr;
        integer = nullptr;
        capacity = 0;
    }
    bool allocate(size_t n)
    {
        using Cover = GpuLetCoverLayout;
        if(!gizmo_tree_speculative_grow_fits(n * Cover::BytesPerNode, 0)) {return false;}
        real = static_cast<double *>(gizmo_gpu_alloc_pinned_host(n * Cover::RealFields * sizeof(double),
                                                               "let_native_host_cover_real"));
        if(!real) {return false;}
        integer = static_cast<int *>(gizmo_gpu_alloc_pinned_host(n * Cover::IntFields * sizeof(int),
                                                               "let_native_host_cover_int"));
        if(!integer) {clear(); return false;}
        capacity = n;
        return true;
    }
};
static LetNativeHostCover let_native_host_cover;
/* Direct exchanges retain the compact staging high-water mark between leases. */
static unsigned char *let_compact_host = nullptr;
static size_t let_compact_host_capacity = 0;
static bool let_compact_host_borrowed = false;

static int let_trim_compact_host()
{
    if(let_compact_host_borrowed || !let_compact_host) {return 0;}
    gizmo_gpu_free_pinned_host(let_compact_host);
    let_compact_host = nullptr;
    let_compact_host_capacity = 0;
    return 1;
}
}
#endif

extern "C" size_t gpu_let_pack_native_device_bytes(void)
{
    size_t total = let_payload_dev_pool.device_bytes;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    total += let_native_device.resident;
#endif
    return total;
}

extern "C" int gpu_let_pack_cover_acquire(size_t ncover, double **real, int **integer)
{
    *real = nullptr;
    *integer = nullptr;
    if(!ncover) {return 1;}
#if GIZMO_GPU_LET_NATIVE_ENABLED
    constexpr size_t node_bytes = GpuLetCoverLayout::BytesPerNode;
    size_t max_nodes = GIZMO_LET_HOST_COVER_CAP / node_bytes;
    auto &cover = let_native_host_cover;
    if(cover.borrowed || ncover > max_nodes) {return 0;}
    if(ncover > cover.capacity) {
        if(ncover > (GIZMO_LET_HOST_COVER_CAP - let_compact_host_capacity) / node_bytes) {
            let_trim_compact_host();
        }
        max_nodes = (GIZMO_LET_HOST_COVER_CAP - let_compact_host_capacity) / node_bytes;
        if(ncover > max_nodes) {return 0;}
        cover.clear();
        const size_t want = std::min(max_nodes, ncover + ncover / 4);
        if(!cover.allocate(want) && (want == ncover || !cover.allocate(ncover))) {return 0;}
    }
    cover.borrowed = true;
    *real = cover.real;
    *integer = cover.integer;
    return 1;
#else
    return 0;
#endif
}

extern "C" void gpu_let_pack_cover_release(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_native_host_cover.borrowed = false;
#endif
}

extern "C" unsigned char *gpu_let_compact_cover_acquire(size_t bytes, size_t ncover)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(let_compact_host_borrowed || !bytes) {return nullptr;}
    /* Leave room for an expanded fallback and the simultaneous VERIFY reference. */
    const size_t cover_bytes = std::max(ncover, let_native_host_cover.capacity) * GpuLetCoverLayout::BytesPerNode;
    if(cover_bytes > GIZMO_LET_HOST_COVER_CAP) {return nullptr;}
    const size_t limit = GIZMO_LET_HOST_COVER_CAP - cover_bytes;
    if(bytes > limit) {return nullptr;}
    if(bytes > let_compact_host_capacity || let_compact_host_capacity > limit) {
        let_trim_compact_host();
        const size_t want = std::min(limit, bytes + bytes / 4);
        for(size_t capacity : {want, bytes}) {
            if(gizmo_tree_speculative_grow_fits(capacity, 0)) {
                let_compact_host = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(capacity, "let_compact_cover_host"));
                if(let_compact_host) {let_compact_host_capacity = capacity; break;}
            }
            if(capacity == bytes) {return nullptr;}
        }
    }
    let_compact_host_borrowed = true;
    return let_compact_host;
#else
    (void) bytes;
    (void) ncover;
    return nullptr;
#endif
}

extern "C" void gpu_let_compact_cover_release(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_compact_host_borrowed = false;
#endif
}

static void let_native_clear_leased_flags(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_native_device.clear_leased_flags();
#endif
}

static int let_native_trim_above_budget_if_idle(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_native_active && !let_send_lease && let_native_device.resident) {
        const size_t retain_cap = let_native_retain_cap();
        if(let_native_device.resident > retain_cap) {
            return let_native_device.trim_to_cap_preserving_refresh(retain_cap);
        }
    }
#endif
    return 0;
}

extern "C" int gpu_let_pack_native_trim_to_fit_if_idle(size_t target_max_bytes)
{
    int trimmed = let_payload_dev_pool.release_all();
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_native_active && let_native_device.resident > target_max_bytes) {
        if(!let_send_lease) {
            trimmed |= let_native_device.trim_to_cap_preserving_refresh(target_max_bytes);
        } else {
            trimmed |= let_native_device.release_unleased();
        }
    }
#else
    (void) target_max_bytes;
#endif
    return trimmed;
}

extern "C" int gpu_let_pack_native_trim_device_if_idle(void)
{
    int trimmed = let_payload_dev_pool.release_all();
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_native_active && let_native_device.resident) {
        if(!let_send_lease) {
            let_native_device.clear();
            trimmed = 1;
        } else {
            /* Even while a direct-mode lease is held, release all non-leased warm slots
             * so they never block OOM reclamation. */
            trimmed |= let_native_device.release_unleased();
        }
    }
#endif
    return trimmed;
}

#if GIZMO_GPU_LET_NATIVE_ENABLED
static int let_trim_encode_pipeline();
#endif

extern "C" int gpu_let_pack_native_trim_if_idle(void)
{
    int trimmed = gpu_let_pack_native_trim_device_if_idle();
#if GIZMO_GPU_LET_NATIVE_ENABLED
    trimmed |= let_trim_compact_host();
    trimmed |= let_trim_encode_pipeline();
    trimmed |= let_trim_meta_pin();
    if(!let_native_host_cover.borrowed && let_native_host_cover.capacity) {
        let_native_host_cover.clear();
        trimmed = 1;
    }
#endif
    return trimmed;
}

extern "C" void gpu_let_pack_native_shutdown(void)
{
    gpu_let_pack_native_trim_if_idle();
}

extern "C" size_t gpu_let_install_pinned_bytes(void);
extern "C" size_t gpu_let_install_device_bytes(void);

static int let_pack_native(const GpuLetPackInput *in, GpuLetPackOutput *out, bool direct,
                           bool refreshed = false)
{
    /* A host retry reuses the output object, including its cover timing and flags. */
    *out = {};
    out->malformed = out->invalid = out->kicked = INT_MAX;
    out->decline = GpuLetDeclineAvail;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_direct_refresh.valid = false;
    if(!gpu_let_pack_native_available() || in->nruns <= 0 || in->ntop <= 0 || in->nranks <= 0) {return 0;}
    const double t_select = my_second();
    LetExSpace ex;
    std::vector<LetNativeRunLayout> layout;
    std::vector<int> replay;
    std::vector<uint64_t> run_tests, run_prefix;
    std::vector<LetNativePeerLayout> peer;
    constexpr int max_batch_levels = 16;
    static int s_let_last_levels = 4;
    const int first_batch_levels = std::max(4, std::min(max_batch_levels, s_let_last_levels + 1));
    /* Leave room for a guarded batch even if an exhausted-depth cursor
     * unexpectedly contains work. */
    constexpr int frontier_slots = gpu_let_source_depth + max_batch_levels + 2;
    LetFrontierLevel batch[max_batch_levels + 1];
    LetMetaPinCursor meta_pin;
    int projection_failed = 0;
    GpuLetDiagnostics diag = {INT_MAX, INT_MAX, INT_MAX, 0, 0, 0};
    const size_t installer_bytes = gpu_let_install_device_bytes();
    out->decline = GpuLetDeclineHbmCap;
    if(installer_bytes >= GIZMO_LET_TOTAL_DEV_CAP) {
        gpu_let_pack_native_trim_device_if_idle();
        return 0;
    }
    const size_t producer_cap = std::min(let_producer_hbm_cap, GIZMO_LET_TOTAL_DEV_CAP - installer_bytes);
    const bool compact = in->compact_cover != nullptr;
    LetNativeScratch buffers(*out, compact ? std::min(producer_cap, GpuLetCompactCover::DeviceCap) : producer_cap, direct);
    unsigned char *d_compact = nullptr;
    double t_cover = 0;
    out->decline = GpuLetDeclineFrontier;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        gpu_particles_arena_set_site("gpu_let_pack_native");
        gpu_particles_arena_acquire(NumPart, P, CellP);
        auto *particles = gpu_particles_arena_P();
        auto *cells = gpu_particles_arena_CellP();
        if(!particles || (N_gas > 0 && !cells) || gizmo_controlled_stop_local_reason()) {return 0;}
        GpuLetPackInput input = *in;
        input.particle_slots = All.TreeParticleSlots;
        input.node_base = All.TreeNodeIndexBase;
        input.max_nodes = MaxNodes;
        input.max_foreign = MaxForeignNodes;
        input.live_nodes = Numnodestree;
        input.npart = NumPart;
        input.ngas = N_gas;
        const GpuLetSource source = {*gpu_gravity_tree_soa(), particles, cells, (integertime) input.ti_build,
            input.node_base, input.live_nodes, input.particle_slots, input.npart};

        auto precomputed = refreshed ? gpu_moment_refresh_precomputed_view() : gpu_moment_refresh_precomputed_view_t{};
        if(precomputed.npart != input.npart) {precomputed.valid = 0;}
        const LetNativeProjection projection = {source, precomputed};

        int roots = 0;
        bool ranges_used = false;
        layout.resize(input.nruns);
        const size_t test_slots = size_t(input.nruns) * gpu_let_test_stripes;
        run_tests.resize(2 * test_slots);
        run_prefix.resize(size_t(input.nruns) + 1);
        replay.resize(input.nranks);

        let_send_peers.assign(input.nranks, GpuLetPeerStream{});
        let_send_open_tests.assign(input.nruns, 0);
        for(int r = 0; r < input.nruns; ++r) {
            const auto &run = in->runs[r];
            if(run.peer < 0 || run.peer >= input.nranks || run.begin < 0 || run.end <= run.begin ||
               run.end > input.ntop || (r && run.peer < in->runs[r-1].peer)) {return 0;}
            layout[r].root_begin = roots;
            if(run.flags & GpuLetRunRootClosed) {let_send_open_tests[r] = 1;}
            else {
                if(run.end - run.begin > int(let_header_mask) - roots) {return 0;}
                roots += run.end - run.begin;
                ranges_used |= (run.flags & GpuLetRunRange) != 0;
            }
            layout[r].root_end = roots;
        }
        if(!roots) {
            out->h2d_s = timediff(t_select, my_second());
            out->select_s = out->h2d_s;
            out->decline = GpuLetDeclineNone;
            out->peers = let_send_peers.data();
            out->open_tests = let_send_open_tests.data();
            return 1;
        }

        const size_t ncover = input.ncover;  /* packed spatial trees, one per materialized peer */
        const size_t real_count = GpuLetCoverLayout::RealFields * ncover;
        const size_t int_count = GpuLetCoverLayout::IntFields * ncover;
        const GpuLetCompactCover compact_layout = {input.nranks, input.compact_cover_leaves};
        if(compact) {
            t_cover = my_second();
            out->cover_retry_host = true;
            const size_t bytes = compact_layout.device_bytes(ncover);
            if(bytes > buffers.limit || !gizmo_device_has_room(bytes, 0.5)) {
                out->decline = GpuLetDeclineHbmCap;
                out->cover_gpu_s = timediff(t_cover, my_second());
                return 0;
            }
        }
        auto *d_peers = buffers.alloc<GpuLetPeerCover>(input.nranks, "let_native_covers");
        auto *d_cover_real = buffers.alloc<double>(real_count, "let_native_cover_real");
        auto *d_cover_int = buffers.alloc<int>(int_count, "let_native_cover_int");
        if(compact) {
            const size_t bytes = compact_layout.bytes();
            d_compact = buffers.alloc<unsigned char>(bytes, "let_compact_cover_device");
            let_native_upload<LetPinned>(ex, d_compact, input.compact_cover, bytes);
#ifdef LET_GPU_VERIFY_BITWISE
            /* Verify the production root stub even when selection uses staged mode. */
            constexpr bool assemble_direct = true;
#else
            const bool assemble_direct = direct;
#endif
            const bool valid = let_assemble_compact_covers(ex, compact_layout, d_compact, d_peers,
                                                           d_cover_real, d_cover_int, ncover, assemble_direct);
            const bool error = let_native_check_error("gpu_let_assemble_covers");
            buffers.release_last();
            d_compact = nullptr;
            out->cover_gpu_s = timediff(t_cover, my_second());
            if(error || !valid) {return 0;}
            out->cover_retry_host = false;
            buffers.limit = producer_cap;
#ifdef LET_GPU_VERIFY_BITWISE
            if(!let_verify_compact_covers(ex, *in, d_peers, d_cover_real, d_cover_int)) {return -1;}
            if(!direct) {let_native_upload(ex, d_peers, in->peers, input.nranks);}
#endif
            out->cover_gpu_ok = true;
        }
        auto *d_cover_aos = buffers.alloc<GpuLetCoverNode>(ncover, "let_native_cover_aos");
        auto *d_top = buffers.alloc<GpuLetTopLeaf>(input.ntop, "let_native_top");
        auto *d_runs = buffers.alloc<GpuLetRun>(input.nruns, "let_native_runs");
        const size_t nrange = ranges_used ? 2 * size_t(input.ntop) - 1 : 0;
        auto *d_ranges = buffers.alloc<LETSourceRange>(nrange, "let_native_ranges");
        auto *d_layout = buffers.alloc<LetNativeRunLayout>(layout.size(), "let_native_run_layout");
        auto *d_run_prefix = buffers.alloc<uint64_t>(run_prefix.size(), "let_native_run_prefix");
        auto *d_roots = buffers.alloc<GpuLetRoot>(roots, "let_native_roots");
        auto *d_prefix = buffers.alloc<uint64_t>(size_t(roots) + 1, "let_native_root_prefix");
        auto *d_replay = buffers.alloc<int>(replay.size(), "let_native_replay");
        auto *d_tests = buffers.alloc<uint64_t>(run_tests.size(), "let_native_tests");
        auto *d_frontier = buffers.alloc<LetFrontierLevel>(frontier_slots, "let_native_frontier");
        auto *d_failed = buffers.alloc<int>(1, "let_native_projection_failed");
        auto *d_diag = buffers.alloc<GpuLetDiagnostics>(1, "let_native_diagnostics");
        /* The arena is uninitialized. Its capacity does not add per-build
         * memory traffic, and the first build has the same ceiling as later ones.
         * Admit d_tasks BEFORE optional top-range prepass scratch so the prepass
         * can never crowd out task capacity. */
        size_t task_cap = let_task_cap;
        if(direct) {
            int active_peers = 0;
            for(int r = 0; r < in->nruns; ++r) {
                const auto &run = in->runs[r];
                if((!r || run.peer != in->runs[r - 1].peer) && !(run.flags & GpuLetRunRootClosed)) {++active_peers;}
            }
            task_cap = std::min(task_cap, size_t(active_peers) * (size_t(input.live_nodes) + 2 * size_t(input.npart)));
        }
        int capacity = int(std::min(task_cap, (buffers.limit - buffers.used) / sizeof(GpuLetTask)));
        /* Round task allocation granularity to 262144 tasks (8 MiB) within the budget so
         * small per-build live_nodes/npart fluctuations reuse the persistent device slot
         * without hipFree/hipMalloc churn. */
        constexpr int task_gran = 1 << 18;
        if(capacity > task_gran) {
            const int rounded = ((capacity + task_gran - 1) / task_gran) * task_gran;
            const size_t max_cap_fit = std::min(task_cap, (buffers.limit - buffers.used) / sizeof(GpuLetTask));
            if(size_t(rounded) <= max_cap_fit) {capacity = rounded;}
            /* Otherwise keep exact capacity unchanged (never round below exact need bound). */
        }
        while(capacity && !buffers.can_fit(size_t(capacity) * sizeof(GpuLetTask))) {
            /* Step down by exact task_gran (8 MiB) above task_gran, then halve below
             * task_gran so tight-memory builds still find a sub-granularity fit. */
            capacity = (capacity > task_gran) ? (((capacity - 1) / task_gran) * task_gran) : (capacity / 2);
        }
        if(!capacity) {out->decline = GpuLetDeclineHbmCap; return 0;}
        auto *d_tasks = buffers.alloc<GpuLetTask>(capacity, "let_native_tasks");
        const size_t range_closed_bytes = (ranges_used && nrange > 0) ? size_t(input.nruns) * nrange : 0;
        const bool use_top_range_prepass = ranges_used && nrange > 0 &&
            buffers.can_fit(size_t(roots) + range_closed_bytes);
        uint8_t *d_top_pruned = use_top_range_prepass
            ? buffers.alloc<uint8_t>(roots, "let_native_top_pruned") : nullptr;
        uint8_t *d_range_closed = use_top_range_prepass
            ? buffers.alloc<uint8_t>(range_closed_bytes, "let_native_range_closed") : nullptr;
        input.top = d_top;
        input.runs = d_runs;
        input.peers = d_peers;
        input.cover_real = nullptr;
        input.cover_int = nullptr;
        input.compact_cover = nullptr;
        input.ranges = d_ranges;
        diag = {INT_MAX, INT_MAX, INT_MAX, 0, 0, 0};
        const size_t setup_pin_need = sizeof(GpuLetDiagnostics) + 64
            + size_t(input.ntop) * sizeof(GpuLetTopLeaf) + 64
            + size_t(input.nruns) * sizeof(GpuLetRun) + 64
            + size_t(input.nranks) * sizeof(GpuLetPeerCover) + 64
            + layout.size() * sizeof(LetNativeRunLayout) + 64
            + size_t(max_batch_levels + 1) * sizeof(LetFrontierLevel) + 64;
        meta_pin.reserve_total(setup_pin_need);
        bool setup_all_pinned = true;
        setup_all_pinned &= let_native_upload_staged(ex, meta_pin, d_diag, &diag, 1);
        setup_all_pinned &= let_native_upload_staged(ex, meta_pin, d_top, in->top, input.ntop);
        setup_all_pinned &= let_native_upload_staged(ex, meta_pin, d_runs, in->runs, input.nruns);
        if(!compact) {
            setup_all_pinned &= let_native_upload_staged(ex, meta_pin, d_peers, in->peers, input.nranks);
            if(in->cover_host_pageable) {
                let_native_upload(ex, d_cover_real, in->cover_real, real_count);
                let_native_upload(ex, d_cover_int, in->cover_int, int_count);
                setup_all_pinned = false;
            } else {
                let_native_upload<LetPinned>(ex, d_cover_real, in->cover_real, real_count);
                let_native_upload<LetPinned>(ex, d_cover_int, in->cover_int, int_count);
            }
        }
        /* Pack field-major cover arrays into 96-byte aligned AoS nodes on device (1.5 cache lines
         * per divergent BVH visit instead of 12+ strided arrays; bit-identical to field-major). */
        if(ncover > 0) {
            if((reinterpret_cast<uintptr_t>(d_cover_aos) & 15ULL) != 0ULL) {return 0;}
            const size_t stride_c = ncover;
            Kokkos::parallel_for("gpu_let_pack_cover_aos", LetNativeRange(ex, 0, (int)ncover),
                KOKKOS_LAMBDA(int i) {
                    using C = GpuLetCoverLayout;
                    GpuLetCoverNode node{};
                    for(int d = 0; d < 3; ++d) {
                        node.cen[d] = d_cover_real[size_t(C::Center + d) * stride_c + i];
                        node.half[d] = d_cover_real[size_t(C::Half + d) * stride_c + i];
                    }
                    node.max_soft = d_cover_real[size_t(C::MaxSoft) * stride_c + i];
                    node.min_soft = d_cover_real[size_t(C::MinSoft) * stride_c + i];
                    node.aold_min = d_cover_real[size_t(C::OldAcc) * stride_c + i];
                    node.c0 = d_cover_int[size_t(C::Left) * stride_c + i];
                    node.escape = d_cover_int[size_t(C::Escape) * stride_c + i];
                    node.has_sink = d_cover_int[size_t(C::HasSink) * stride_c + i];
                    node._pad = 0;
                    d_cover_aos[i] = node;
                });
        }
        let_build_device_source_ranges(ex, input, d_ranges, in->ranges, source);
        if(direct) {let_prefilter_device_covers(ex, input, d_runs, d_ranges);}
        setup_all_pinned &= let_native_upload_staged(ex, meta_pin, d_layout, layout.data(), layout.size());
        Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_replay, replay.size()), 0);
        Kokkos::deep_copy(ex, Kokkos::View<uint64_t *, LetDevSpace, LetUnmanaged>(d_tests, run_tests.size()), uint64_t(0));
        Kokkos::deep_copy(ex, Kokkos::View<LetFrontierLevel *, LetDevSpace, LetUnmanaged>(
            d_frontier, frontier_slots), LetFrontierLevel{});
        /* Only fence here if any pageable host upload still needs completion before reuse;
         * pinned staged inputs remain live in meta_pin until the BFS batch fence below. */
        if(!setup_all_pinned || (ranges_used && in->ranges != nullptr)) {
            let_device_wait(ex);
            meta_pin.reset();
        }

        /* Even the worst permitted child group for every contributor must
         * fit in the 32-bit reservation cursor before capacity checks. */
        constexpr uint32_t max_contributors = UINT32_MAX / gpu_let_child_visits;
        if(uint32_t(roots) > max_contributors) {return 0;}
        GpuLetFrontierSelect select = {input, source, d_tasks, {d_cover_aos},
                                      d_replay, d_tests, d_diag, &d_frontier[0].count, capacity};
        const int nruns = input.nruns;
        const double t_seed = my_second();
        out->h2d_s = timediff(t_select, t_seed) - out->cover_gpu_s;
        if(use_top_range_prepass) {
            Kokkos::deep_copy(ex, Kokkos::View<uint8_t *, LetDevSpace, LetUnmanaged>(d_top_pruned, roots), uint8_t(0));
            Kokkos::deep_copy(ex, Kokkos::View<uint8_t *, LetDevSpace, LetUnmanaged>(d_range_closed, range_closed_bytes), uint8_t(0));
            int range_depth = 0;
            while((1 << range_depth) < input.ntop) {++range_depth;}
            const int ntop_l = input.ntop;
            const size_t nrange_l = nrange;
            Kokkos::parallel_for("gpu_let_eval_ranges",
                Kokkos::TeamPolicy<LetExSpace>(ex, nruns, 128),
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<LetExSpace>::member_type &team) {
                    const int r = team.league_rank();
                    const auto &run = d_runs[r];
                    if(!(run.flags & GpuLetRunRange) || (run.flags & GpuLetRunRootClosed)) {return;}
                    const auto &peer = input.peers[run.peer];
                    if(peer.max_depth >= 62) {return;}
                    const bool stub = (run.flags & GpuLetRunLazy) && peer.spatial_count == 1;
                    uint8_t *rclosed = d_range_closed + size_t(r) * nrange_l;
                    for(int level = 0; level < range_depth; ++level) {
                        const int n_level = 1 << level;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 0, n_level), [&](int path) {
                            int lo = 0, hi = ntop_l, index = 0, parent_idx = -1;
                            for(int bit = level - 1; bit >= 0; --bit) {
                                if(hi - lo <= 1 || hi <= run.begin || lo >= run.end) {return;}
                                parent_idx = index;
                                const int mid = lo + (hi - lo) / 2;
                                if(path & (1 << bit)) {index += 2 * (mid - lo); lo = mid;}
                                else {++index; hi = mid;}
                            }
                            if(hi - lo <= 1 || hi <= run.begin || lo >= run.end) {return;}
                            if(parent_idx >= 0 && rclosed[parent_idx]) {rclosed[index] = 1; return;}
                            GpuLetQueryStats stats;
                            if(d_ranges[index].can_prune && select.range_closed(peer, d_ranges[index].bounds, stats, stub)) {
                                rclosed[index] = 1;
                            }
                            select.tally(r, path, stats);
                        });
                        team.team_barrier();
                    }
                    const int rbeg = d_layout[r].root_begin;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, run.begin, run.end), [&](int top) {
                        int lo = 0, hi = ntop_l, index = 0;
                        uint8_t pruned = 0;
                        while(hi - lo > 1) {
                            if(rclosed[index]) {pruned = 1; break;}
                            const int mid = lo + (hi - lo) / 2;
                            if(top < mid) {hi = mid; ++index;}
                            else {index += 2 * (mid - lo); lo = mid;}
                        }
                        d_top_pruned[rbeg + (top - run.begin)] = pruned;
                    });
                });
        }
        Kokkos::parallel_for("gpu_let_seed", LetNativeRange(ex, 0, roots), KOKKOS_LAMBDA(int i) {
            int lo = 0, hi = nruns;
            while(lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if(d_layout[mid].root_end <= i) {lo = mid + 1;}
                else {hi = mid;}
            }
            if(d_runs[lo].flags & GpuLetRunRootClosed) {
                d_roots[i] = {lo, 0, 0, 0};
                if(i == d_layout[lo].root_begin) {
                    GpuLetQueryStats stats;
                    stats.opening();
                    select.tally(lo, i, stats);
                }
                return;
            }
            select.seed(i, lo, d_runs[lo].begin + i - d_layout[lo].root_begin, d_roots[i], d_top_pruned);
        });
        const double t_bfs = my_second();
        int level_start[gpu_let_source_depth + 1] = {};
        int levels = 0, end = 0;
        constexpr size_t max_stride = 128 * 1024;
        size_t launch_bound = size_t(roots) * gpu_let_child_visits;
        for(int base = 0, cur_batch = first_batch_levels;; base += cur_batch, cur_batch = 8) {
            for(int level = base; level < base + cur_batch; ++level) {
                select.cursor = &d_frontier[level + 1].count;
                const int stride = int(std::max(size_t(1), std::min(launch_bound, max_stride)));
                Kokkos::parallel_for("gpu_let_classify_level", LetNativeRange(ex, 0, stride),
                    KOKKOS_LAMBDA(int i) {
                        const uint32_t count = d_frontier[level].count;
                        const int begin = level ? d_frontier[level - 1].next_begin : 0;
                        const bool failed = (level && d_frontier[level - 1].failed) ||
                            begin < 0 || begin > capacity || count > uint32_t(capacity - begin) ||
                            count > let_level_cap || count > max_contributors ||
                            (count && level >= gpu_let_source_depth);
                        const int next = failed ? begin : begin + int(count);
                        if(i == 0) {
                            d_frontier[level].next_begin = next;
                            d_frontier[level].failed = failed;
                        }
                        if(failed) {return;}
                        for(int j = begin + i; j < next; j += stride) {
                            select.classify(j, level, next);
                        }
                    });
                /* Only needed to size the next launch. The device cursor
                 * supplies the actual range, including an empty tail. */
                launch_bound = size_t(stride) * gpu_let_child_visits;
            }
            LetFrontierLevel *pin_batch = let_native_read_staged(ex, meta_pin, batch, d_frontier + base, size_t(cur_batch + 1));
            let_device_wait(ex);
            if(pin_batch) {memcpy(batch, pin_batch, size_t(cur_batch + 1) * sizeof(LetFrontierLevel));}
            meta_pin.reset();
            if(let_native_check_error("gpu_let_classify_batch") || batch[cur_batch - 1].failed) {
                return 0;
            }
            for(int k = 0; k < cur_batch && batch[k].count; ++k) {
                end = level_start[++levels] = batch[k].next_begin;
            }
            launch_bound = batch[cur_batch].count;
            if(!launch_bound) {break;}
        }
        s_let_last_levels = levels;
        /* Seed and the first classify batch share a completion point. */
        out->seed_s = timediff(t_seed, t_bfs);
        out->levels = levels;
        out->tasks = end;
        const double t_order = my_second();
        out->bfs_s = timediff(t_bfs, t_order);
        /* With sound internal cover envelopes (gpu_let_cover_may_open on internal BVH nodes),
         * opener() == -1 already certifies that no cover leaf opens q; certify_close is only
         * retained under existing LET_GPU_VERIFY_BITWISE verification builds. */
#ifdef LET_GPU_VERIFY_BITWISE
        select.tests = d_tests + test_slots;
        Kokkos::parallel_for("gpu_let_certify_closes", LetNativeRange(ex, 0, end),
            KOKKOS_LAMBDA(int i) {select.certify_close(i);});
#endif

        for(int level = levels - 1; level >= 0; --level) {
            Kokkos::parallel_for("gpu_let_count_level", LetNativeRange(ex, level_start[level], level_start[level + 1]),
                KOKKOS_LAMBDA(int i) {
                    auto &task = d_tasks[i];
                    task.records = task.own + let_native_subtree_records(d_tasks, task.first_child, task.children);
                });
        }
        Kokkos::parallel_for("gpu_let_count_roots", LetNativeRange(ex, 0, roots), KOKKOS_LAMBDA(int i) {
            auto &root = d_roots[i];
            if(!d_replay[d_runs[root.run].peer]) {
                root.records = let_native_subtree_records(d_tasks, root.first_child, root.children);
            }
        });
        Kokkos::parallel_scan("gpu_let_root_offsets", LetNativeRange(ex, 0, roots + 1),
            KOKKOS_LAMBDA(int i, uint64_t &sum, bool final) {
                if(final) {d_prefix[i] = sum;}
                if(i < roots) {
                    const int n = d_roots[i].records;
                    sum += (uint64_t(n) << let_header_bits) + (n != 0);
                }
            });
        Kokkos::parallel_for("gpu_let_run_offsets", LetNativeRange(ex, 0, nruns + 1), KOKKOS_LAMBDA(int r) {
            d_run_prefix[r] = d_prefix[r < nruns ? d_layout[r].root_begin : roots];
        });
        const size_t count_read_need = run_prefix.size() * sizeof(uint64_t) + 64
            + replay.size() * sizeof(int) + 64
            + run_tests.size() * sizeof(uint64_t) + 64
            + sizeof(GpuLetDiagnostics) + 64;
        meta_pin.reserve_total(count_read_need);
        uint64_t *pin_rp = let_native_read_staged(ex, meta_pin, run_prefix.data(), d_run_prefix, run_prefix.size());
        int *pin_rep = let_native_read_staged(ex, meta_pin, replay.data(), d_replay, replay.size());
        uint64_t *pin_rt = let_native_read_staged(ex, meta_pin, run_tests.data(), d_tests, run_tests.size());
        GpuLetDiagnostics *pin_dg = let_native_read_staged(ex, meta_pin, &diag, d_diag, 1);
        let_device_wait(ex);
        if(pin_rp) {memcpy(run_prefix.data(), pin_rp, run_prefix.size() * sizeof(uint64_t));}
        if(pin_rep) {memcpy(replay.data(), pin_rep, replay.size() * sizeof(int));}
        if(pin_rt) {memcpy(run_tests.data(), pin_rt, run_tests.size() * sizeof(uint64_t));}
        if(pin_dg) {diag = *pin_dg;}
        meta_pin.reset();
        if(let_native_check_error("gpu_let_certify_and_root_offsets")) {return 0;}
        for(int r = 0; r < nruns; ++r) {
            for(int lane = 0; lane < gpu_let_test_stripes; ++lane) {
                const size_t i = size_t(r) * gpu_let_test_stripes + lane;
                const uint64_t cert_tests = run_tests[test_slots + i];
                let_send_open_tests[r] += run_tests[i] + cert_tests;
                out->cert_tests += cert_tests;
            }
            out->tests += let_send_open_tests[r];
        }
        for(int reason : replay) {
            out->replayed += reason != 0;
            out->replay_hint += (reason & GpuLetReplayHint) != 0;
            out->replay_lazy += (reason & GpuLetReplayLazy) != 0;
            out->replay_depth += (reason & GpuLetReplayDepth) != 0;
            out->replay_topology += (reason & GpuLetReplayTopology) != 0;
        }
        if(diag.malformed_count || diag.invalid_count || diag.kicked_count) {
            /* Speculative queries on a replayed peer can visit a subtree the
             * CPU prunes. Let the CPU verify the failure in that case. */
            if(out->replayed) {return 0;}
            out->malformed = diag.malformed;
            out->invalid = diag.invalid;
            out->kicked = diag.kicked;
            out->malformed_count = diag.malformed_count;
            out->invalid_count = diag.invalid_count;
            out->kicked_count = diag.kicked_count;
            out->decline = GpuLetDeclineNone;
            return -1;
        }

        const uint64_t total = run_prefix.back();
        if((total >> let_header_bits) > let_record_cap) {return 0;}
        const int records = int(total >> let_header_bits), headers = int(total & let_header_mask);
        peer.resize(size_t(input.nranks) + 1);
        int r = 0;
        for(int p = 0; p <= input.nranks; ++p) {
            auto &where = peer[p];
            where.global_record = int(run_prefix[r] >> let_header_bits);
            where.stream.header_offset = run_prefix[r] & let_header_mask;
            while(r < nruns && in->runs[r].peer == p) {
                layout[r++].peer_record_bias = where.global_record;
            }
            where.stream.records = int(run_prefix[r] >> let_header_bits) - where.global_record;
            where.stream.headers = int((run_prefix[r] & let_header_mask) - where.stream.header_offset);
            if(p < input.nranks) {
                where.stream.replay = replay[p];
                let_send_peers[p] = where.stream;
            }
        }
        if(records == 0) {
            out->order_s = timediff(t_order, my_second());
            out->select_s = timediff(t_select, my_second()) - out->cover_gpu_s;
            out->peers = let_send_peers.data();
            out->open_tests = let_send_open_tests.data();
            out->decline = GpuLetDeclineNone;
            return 1;
        }
        auto *d_selections = buffers.alloc<GpuLetSelection>(records, "let_native_selections");
        auto *d_packed_headers = buffers.alloc<LETSubtreeHeader>(headers, "let_native_packed_headers");
        let_wire_kind_sizes sizes = {};
        int max_record = 1;
        for(int kind = LET_WIRE_KIND_FULL; kind < LET_WIRE_KIND_COUNT; kind++) {
            sizes.bytes[kind] = (int)let_wire_record_bytes(kind);
            max_record = std::max(max_record, 1 + sizes.bytes[kind]);
        }
        static_assert(GIZMO_LET_WINDOW_BYTES % LET_WIRE_UNIT_BYTES == 0);
        const int min_chunk_records = GIZMO_LET_WINDOW_BYTES / max_record;
        if(direct && (!min_chunk_records || out->replayed)) {return 0;}
        auto &plan = let_direct_pack;
        if(direct) {
            /* Chunk descriptor capacities depend only on peer[p].stream.records (host-known
             * before placement). Pre-sizing them here fuses place -> classify -> offsets ->
             * peer_sizes -> let_chunk_ranges behind ONE single host-device fence. */
            plan.chunk_prefix.assign(size_t(input.nranks) + 1, 0);
            for(int p = 0; p < input.nranks; ++p) {
                plan.chunk_prefix[p + 1] = plan.chunk_prefix[p] +
                    (peer[p].stream.records + min_chunk_records - 1) / min_chunk_records;
            }
            plan.chunks.resize(2 * size_t(plan.chunk_prefix.back()));
            plan.headers.resize(headers);
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
            plan.device_headers = d_packed_headers;
#endif
            plan.record_prefix.resize(peer.size());
            for(size_t p = 0; p < peer.size(); ++p) {plan.record_prefix[p] = peer[p].global_record;}
            plan.slices.resize(peer.size());
        }
        const size_t place_pin_need = layout.size() * sizeof(LetNativeRunLayout) + 64
            + peer.size() * sizeof(LetNativePeerLayout) * 2 + 128
            + (direct ? (plan.chunk_prefix.size() * sizeof(int) + plan.chunks.size() * sizeof(int)
                         + size_t(headers) * sizeof(LETSubtreeHeader) + 256) : 0)
            + sizeof(LetLeafKindCounts) + sizeof(int) + 128;
        meta_pin.reserve_total(place_pin_need);
        let_native_upload_staged(ex, meta_pin, d_layout, layout.data(), layout.size());
        Kokkos::deep_copy(ex, Kokkos::View<int, LetDevSpace, LetUnmanaged>(d_failed), 0);
        Kokkos::parallel_for("gpu_let_native_headers", LetNativeRange(ex, 0, roots), KOKKOS_LAMBDA(int i) {
            const auto &root = d_roots[i];
            if(!root.records) {return;}
            const auto &where = d_layout[root.run];
            const int base = int(d_prefix[i] >> let_header_bits);
            const int top = d_runs[root.run].begin + i - where.root_begin;
            d_packed_headers[d_prefix[i] & let_header_mask] =
                {d_top[top].topleaf_idx, base - where.peer_record_bias, root.records, 0};
            let_native_place_children(d_tasks, root.first_child, root.children, base, where.peer_record_bias, LET_WIRE_EXIT);
        });
        for(int level = 0; level < levels; ++level) {
            Kokkos::parallel_for("gpu_let_place_level", LetNativeRange(ex, level_start[level], level_start[level + 1]),
                KOKKOS_LAMBDA(int i) {
                    const auto &task = d_tasks[i];
                    if(d_replay[d_runs[task.run].peer]) {return;}
                    const int base = task.base_record, bias = d_layout[task.run].peer_record_bias;
                    if(base < 0 || task.own <= 0 || base > records - task.own ||
                       (task.children && !source.is_node(task.source))) {
                        Kokkos::atomic_exchange(d_failed, 1);
                        for(int j = 0; j < task.children; ++j) {d_tasks[task.first_child + j].base_record = -1;}
                        return;
                    }
                    const int continuation = task.sibling;
                    const int next = task.children ? base + task.own - bias : LET_WIRE_EXIT;
                    int id = task.source;
                    for(int j = 0; j < task.own; ++j) {
                        const int sibling = j + 1 < task.own ? base + j + 1 - bias : continuation;
                        d_selections[base + j] = {id, task.aux, sibling, next};
                        if(j + 1 < task.own) {
                            const int p = ~id;
                            if(!source.is_particle(p) || p >= source.tree.nextnode_aux_size) {
                                Kokkos::atomic_exchange(d_failed, 1);
                                break;
                            }
                            const int member = source.tree.nextnode_aux[p];
                            if(!source.is_particle(member)) {Kokkos::atomic_exchange(d_failed, 1); break;}
                            id = ~member;
                        }
                    }
                    const int exit = task.children && source.tree.sibling[task.source - input.node_base] < 0
                        ? LET_WIRE_EXIT : continuation;
                    let_native_place_children(d_tasks, task.first_child, task.children, base + task.own, bias, exit);
                });
        }
        if(direct) {
            const size_t encode_need = peer.size() * (sizeof(LetNativePeerLayout) + sizeof(LetEncodeSlice))
                + (size_t)records + ((size_t)records + 1) * sizeof(uint64_t)
                + (plan.chunk_prefix.size() + plan.chunks.size()) * sizeof(int)
                + sizeof(LetLeafKindCounts) + (16ULL << 20);
            if(buffers.used > buffers.limit ||
               buffers.limit - buffers.used < encode_need ||
               let_native_device.resident > buffers.limit ||
               buffers.limit - let_native_device.resident < encode_need ||
               !gizmo_device_has_room(encode_need, let_producer_hbm_fraction)) {
                /* Must fence before releasing temporary placement buffers if keep() frees slots. */
                let_device_wait(ex);
                meta_pin.reset();
                buffers.keep(d_selections, d_packed_headers, d_failed);
            }
        }
        const double t_encode = my_second();
        out->order_s = timediff(t_order, t_encode);
        out->select_s = timediff(t_select, t_encode) - out->cover_gpu_s;
        auto *d_peer = buffers.alloc<LetNativePeerLayout>(peer.size(), "let_native_peer_layout");
        auto *d_kinds = buffers.alloc<unsigned char>((size_t)records, "let_native_kinds");
        auto *d_offsets = buffers.alloc<uint64_t>((size_t)records + 1, "let_native_offsets");
        auto *d_leaf_counts = buffers.alloc<LetLeafKindCounts>(1, "let_native_leaf_counts");
        let_native_upload_staged(ex, meta_pin, d_peer, peer.data(), peer.size());
        Kokkos::View<LetLeafKindCounts, LetDevSpace, LetUnmanaged> d_leaf_counts_view(d_leaf_counts);
        /* Propagate *d_failed through every post-placement kernel so removing the
         * placement fence never reads uninitialized d_selections/d_kinds or skips scan participation. */
        Kokkos::parallel_reduce("gpu_let_native_classify", LetProjectionRange(ex, 0, records),
            KOKKOS_LAMBDA(int i, LetLeafKindCounts &acc) {
            if(*d_failed) {
                d_kinds[i] = 0;
                return;
            }
            const GpuLetSelection s = d_selections[i];
            if((s.source < 0 && s.aux >= 0) || (s.source >= 0 && s.aux != LET_LEAF_TAG_REAL_LEAF)) {
                d_kinds[i] = (unsigned char) source.classify_node_selection(s);
                return;
            }
            const int fast_kind = projection.classify_leaf_selection(s);
            if(fast_kind >= 0) {
                d_kinds[i] = (unsigned char) fast_kind;
                acc.plain += (fast_kind == LET_WIRE_KIND_LEAF_PLAIN);
                return;
            }
            LETNodeWire wire;
            if(!projection.materialize(s, wire)) {
                Kokkos::atomic_exchange(d_failed, 1);
                d_kinds[i] = 0;
                return;
            }
            const int kind = source.classify(wire);
            d_kinds[i] = (unsigned char) kind;
            if(wire.leaf_tag == LET_LEAF_TAG_REAL_LEAF) {
                acc.plain += kind == LET_WIRE_KIND_LEAF_PLAIN;
                acc.rt += kind == LET_WIRE_KIND_LEAF_RT;
                acc.compact += kind == LET_WIRE_KIND_LEAF;
                acc.full += kind == LET_WIRE_KIND_FULL;
            }
        }, d_leaf_counts_view);
        Kokkos::parallel_scan("gpu_let_native_offsets", LetNativeRange(ex, 0, records + 1),
            KOKKOS_LAMBDA(int i, uint64_t &sum, bool final) {
                if(final) {d_offsets[i] = sum;}
                if(i < records) {sum += (*d_failed) ? 0ULL : (uint64_t)sizes.bytes[d_kinds[i]];}
            });
        Kokkos::parallel_for("gpu_let_native_peer_sizes", LetNativeRange(ex, 0, input.nranks + 1), KOKKOS_LAMBDA(int p) {
            d_peer[p].payload_prefix = (*d_failed) ? 0ULL : d_offsets[d_peer[p].global_record];
        });
        LetLeafKindCounts h_leaf_counts = {};
        if(direct) {
            plan.device_slices = buffers.alloc<LetEncodeSlice>(peer.size(), "let_encode_slices");
            auto *d_chunk_prefix = buffers.alloc<int>(plan.chunk_prefix.size(), "let_chunk_prefix");
            auto *d_chunks = buffers.alloc<int>(plan.chunks.size(), "let_chunk_ranges");
            let_native_upload_staged(ex, meta_pin, d_chunk_prefix, plan.chunk_prefix.data(), plan.chunk_prefix.size());
            Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_chunks, plan.chunks.size()), 0);
            Kokkos::parallel_for("let_chunk_ranges", LetNativeRange(ex, 0, input.nranks), KOKKOS_LAMBDA(int p) {
                if(*d_failed) {return;}
                const int base = d_peer[p].global_record, end = d_peer[p + 1].global_record;
                int chunk = d_chunk_prefix[p];
                const int chunk_end = d_chunk_prefix[p + 1];
                for(int first = base; first < end;) {
                    if(chunk >= chunk_end) {Kokkos::atomic_exchange(d_failed, 1); return;}
                    int lo = end, hi = end;
                    if(d_offsets[end] - d_offsets[first] + uint64_t(end - first) > GIZMO_LET_WINDOW_BYTES) {
                        lo = end - first < min_chunk_records ? end : first + min_chunk_records;
                    }
                    while(lo < hi) {
                        const int mid = lo + (hi - lo + 1) / 2;
                        if(d_offsets[mid] - d_offsets[first] + uint64_t(mid - first) <= GIZMO_LET_WINDOW_BYTES)
                            {lo = mid;}
                        else {hi = mid - 1;}
                    }
                    const uint64_t bytes = d_offsets[lo] - d_offsets[first] + uint64_t(lo - first);
                    if(bytes > GIZMO_LET_WINDOW_BYTES) {Kokkos::atomic_exchange(d_failed, 1); return;}
                    d_chunks[2 * chunk] = lo - base;
                    d_chunks[2 * chunk + 1] = int((bytes + LET_WIRE_UNIT_BYTES - 1) /
                                                  LET_WIRE_UNIT_BYTES * LET_WIRE_UNIT_BYTES);
                    ++chunk;
                    first = lo;
                }
            });
            LetNativePeerLayout *pin_peer = let_native_read_staged(ex, meta_pin, peer.data(), d_peer, peer.size());
            LetLeafKindCounts *pin_lc = let_native_read_staged(ex, meta_pin, &h_leaf_counts, d_leaf_counts, 1);
            int *pin_chunks = let_native_read_staged(ex, meta_pin, plan.chunks.data(), d_chunks, plan.chunks.size());
            LETSubtreeHeader *pin_hdrs = let_native_read_staged(ex, meta_pin, plan.headers.data(), d_packed_headers, headers);
            int *pin_fail = let_native_read_staged(ex, meta_pin, &projection_failed, d_failed, 1);
            let_device_wait(ex);
            if(pin_peer) {memcpy(peer.data(), pin_peer, peer.size() * sizeof(LetNativePeerLayout));}
            if(pin_lc) {h_leaf_counts = *pin_lc;}
            if(pin_chunks) {memcpy(plan.chunks.data(), pin_chunks, plan.chunks.size() * sizeof(int));}
            if(pin_hdrs) {memcpy(plan.headers.data(), pin_hdrs, size_t(headers) * sizeof(LETSubtreeHeader));}
            if(pin_fail) {projection_failed = *pin_fail;}
            meta_pin.reset();
            if(let_native_check_error("let_chunk_ranges") || projection_failed) {return 0;}
        } else {
            LetNativePeerLayout *pin_peer = let_native_read_staged(ex, meta_pin, peer.data(), d_peer, peer.size());
            LetLeafKindCounts *pin_lc = let_native_read_staged(ex, meta_pin, &h_leaf_counts, d_leaf_counts, 1);
            int *pin_fail = let_native_read_staged(ex, meta_pin, &projection_failed, d_failed, 1);
            let_device_wait(ex);
            if(pin_peer) {memcpy(peer.data(), pin_peer, peer.size() * sizeof(LetNativePeerLayout));}
            if(pin_lc) {h_leaf_counts = *pin_lc;}
            if(pin_fail) {projection_failed = *pin_fail;}
            meta_pin.reset();
            if(let_native_check_error("gpu_let_native_classify") || projection_failed) {return 0;}
        }
        out->leaves_plain = h_leaf_counts.plain;
        out->leaves_rt = h_leaf_counts.rt;
        out->leaves_compact = h_leaf_counts.compact;
        out->leaves_full = h_leaf_counts.full;

        size_t stream_bytes = 0;
        for(int p = 0; p < input.nranks; p++) {
            auto &s = peer[p].stream;
            const uint64_t bytes = (uint64_t)s.records + peer[p+1].payload_prefix - peer[p].payload_prefix;
            const uint64_t units = (bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
            if(units > INT_MAX || (uint64_t)s.headers * sizeof(LETSubtreeHeader) > INT_MAX) {return 0;}
            s.units = (int)units;
            s.stream_offset = stream_bytes;
            stream_bytes += (size_t)units * LET_WIRE_UNIT_BYTES;
            let_send_peers[p] = s;
        }
        const size_t header_bytes = (size_t)headers * sizeof(LETSubtreeHeader);
        if(direct) {
            plan.projection = projection;
            plan.sizes = sizes;
            plan.selections = d_selections;
            plan.kinds = d_kinds;
            plan.offsets = d_offsets;
            plan.failed = d_failed;
            const size_t retain_cap = let_native_retain_cap();
            buffers.trim_unkept_to(retain_cap, plan.selections, plan.kinds, plan.offsets, plan.failed, plan.device_slices
#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
                                   , plan.device_headers
#endif
                                   );
            out->headers = plan.headers.data();
            out->peers = let_send_peers.data();
            out->open_tests = let_send_open_tests.data();
            if(++let_send_next_lease == 0) {++let_send_next_lease;}
            out->lease = let_send_lease = let_send_next_lease;
            let_send_lease_direct = true;
            let_direct_refresh.valid = true;
            let_direct_refresh.nranks = input.nranks;
            let_direct_refresh.npart = NumPart;
            let_direct_refresh.live_nodes = Numnodestree;
            let_direct_refresh.total_records = records;
            let_direct_refresh.total_headers = headers;
            let_direct_refresh.min_chunk_records = min_chunk_records;
            let_direct_refresh.selections = plan.selections;
            let_direct_refresh.kinds = plan.kinds;
            let_direct_refresh.offsets = plan.offsets;
            let_direct_refresh.failed = plan.failed;
            let_direct_refresh.device_slices = plan.device_slices;
            let_direct_refresh.peer = peer;
            out->encode_s = timediff(t_encode, my_second());
            out->decline = GpuLetDeclineNone;
            return 1;
        }
        const size_t receive_pinned = gpu_let_install_pinned_bytes() + let_mpi_recv_pinned_bytes();
        if(receive_pinned > GIZMO_LET_TOTAL_PIN_CAP || stream_bytes > GIZMO_LET_TOTAL_PIN_CAP - receive_pinned ||
           header_bytes > GIZMO_LET_TOTAL_PIN_CAP - receive_pinned - stream_bytes) {
            out->decline = GpuLetDeclineAlloc;
            return 0;
        }
        const size_t stage_bytes = stream_bytes + header_bytes;
        if(stream_bytes > let_wire_bytes_cap || stage_bytes > 400ULL * 1024 * 1024) {
            out->decline = GpuLetDeclineHbmCap;
            return 0;
        }
        auto *d_stream = buffers.alloc<unsigned char>(stream_bytes, "let_native_wire");
        let_native_upload(ex, d_peer, peer.data(), peer.size());
        Kokkos::parallel_for("gpu_let_native_encode", LetProjectionRange(ex, 0, records), KOKKOS_LAMBDA(int i) {
            const GpuLetSelection s = d_selections[i];
            const auto &dst = d_peer[let_native_record_peer(d_peer, input.nranks, i)];
            unsigned char *stream = d_stream + dst.stream.stream_offset;
            const int kind = d_kinds[i];
            LETNodeWire wire;
            if(!projection.materialize(s, wire)) {Kokkos::atomic_exchange(d_failed, 1); return;}
            stream[i - dst.global_record] = (unsigned char)kind;
            source.encode(wire, kind, stream + dst.stream.records + (d_offsets[i] - dst.payload_prefix));
        });
        Kokkos::parallel_for("gpu_let_native_padding", LetNativeRange(ex, 0, input.nranks), KOKKOS_LAMBDA(int p) {
            const auto &dst = d_peer[p];
            const uint64_t bytes = (uint64_t)dst.stream.records + d_peer[p+1].payload_prefix - dst.payload_prefix;
            unsigned char *stream = d_stream + dst.stream.stream_offset;
            for(uint64_t i = bytes; i < (uint64_t)dst.stream.units * LET_WIRE_UNIT_BYTES; i++) {stream[i] = 0;}
        });
        let_native_read(ex, &projection_failed, d_failed, 1);
        let_device_wait(ex);
        if(let_native_check_error("gpu_let_native_encode") || projection_failed) {return 0;}
        out->encode_s = timediff(t_encode, my_second());

        const double t_stage = my_second();
        const size_t allowed_pin = GIZMO_LET_TOTAL_PIN_CAP - receive_pinned;
        if(let_send_stage_cap > allowed_pin) {gpu_let_pack_release();}
        if(stage_bytes > let_send_stage_cap) {
            gpu_let_pack_release();
            const size_t want = std::min(allowed_pin, stage_bytes + stage_bytes / 4);
            if(want > stage_bytes && gizmo_tree_speculative_grow_fits(want, 0)) {
                let_send_stage = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(want, "let_native_send"));
                if(let_send_stage) {let_send_stage_cap = want;}
            }
            if(!let_send_stage) {
                if(gizmo_tree_speculative_grow_fits(stage_bytes, 0)) {
                    let_send_stage = static_cast<unsigned char *>(gizmo_gpu_alloc_pinned_host(stage_bytes, "let_native_send"));
                }
                if(!let_send_stage) {out->decline = GpuLetDeclineAlloc; return 0;}
                let_send_stage_cap = stage_bytes;
            }
        }
        auto *h_headers = reinterpret_cast<LETSubtreeHeader *>(let_send_stage + stream_bytes);
        Kokkos::deep_copy(ex, Kokkos::View<unsigned char *, LetPinned, LetUnmanaged>(let_send_stage, stream_bytes),
            Kokkos::View<const unsigned char *, LetDevSpace, LetUnmanaged>(d_stream, stream_bytes));
        Kokkos::deep_copy(ex, Kokkos::View<LETSubtreeHeader *, LetPinned, LetUnmanaged>(h_headers, headers),
            Kokkos::View<const LETSubtreeHeader *, LetDevSpace, LetUnmanaged>(d_packed_headers, headers));
        let_device_wait(ex);
        if(let_native_check_error("gpu_let_native_stage")) {return 0;}
        out->stream = let_send_stage;
        out->headers = h_headers;
        out->peers = let_send_peers.data();
        out->open_tests = let_send_open_tests.data();
        if(++let_send_next_lease == 0) {++let_send_next_lease;}
        out->lease = let_send_lease = let_send_next_lease;
        out->stage_s = timediff(t_stage, my_second());
        out->decline = GpuLetDeclineNone;
        return 1;
    } catch(...) {
        /* Settle asynchronous uploads, kernels and downloads before their
         * host and device owners unwind. A wedged recovery fence is fatal. */
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        if(d_compact) {buffers.release_last();}
        if(out->cover_retry_host) {out->cover_gpu_s = timediff(t_cover, my_second());}
        (void) let_native_check_error("gpu_let_native_recover");
        if(out->decline == GpuLetDeclineFrontier) {
            try {throw;}
            catch(const std::bad_alloc &) {out->decline = GpuLetDeclineAlloc;}
            catch(...) {}
        }
        return 0;
    }
#else
    (void)in;
    (void)direct;
    (void)refreshed;
    return 0;
#endif
}

extern "C" int gpu_let_pack_native(const GpuLetPackInput *in, GpuLetPackOutput *out)
{
    return let_pack_native(in, out, false);
}

int gpu_let_pack_direct(const GpuLetPackInput *in, GpuLetPackOutput *out, bool refreshed)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_direct_refresh.valid = false;
#endif
    return let_pack_native(in, out, true, refreshed);
}

extern "C" void gpu_let_refresh_direct_invalidate(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    let_direct_refresh.valid = false;
#endif
}

extern "C" int gpu_let_refresh_direct_available(int npart, int live_nodes)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_direct_refresh.valid || let_send_lease || gizmo_gpu_default_space_is_host()) {return 0;}
    if(let_direct_refresh.nranks != NTask || let_direct_refresh.npart != npart ||
       let_direct_refresh.live_nodes != live_nodes) {return 0;}
    if(let_direct_refresh.total_records == 0) {return 1;}
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->center || live_nodes > gpu_gravity_tree_capacity() ||
       let_direct_pack.projection.source.particles != gpu_particles_arena_P() ||
       let_direct_pack.projection.source.cells != gpu_particles_arena_CellP()) {return 0;}
    auto has_slot = [](const void *p) {
        if(!p) {return false;}
        for(const auto &s : let_native_device.slots) {if(s.ptr == p) {return true;}}
        return false;
    };
    if(!has_slot(let_direct_refresh.selections) || !has_slot(let_direct_refresh.kinds) ||
       !has_slot(let_direct_refresh.offsets) || !has_slot(let_direct_refresh.failed) ||
       !has_slot(let_direct_refresh.device_slices)) {
        let_direct_refresh.valid = false;
        return 0;
    }
    return 1;
#else
    (void)npart; (void)live_nodes;
    return 0;
#endif
}

extern "C" int gpu_let_refresh_direct_verify_rearrange(const int *orig_keys, const int *final_vals, int n_map,
                                                       const int *split_parents, int n_split_parents,
                                                       const int *split_parent_nodes, int n_split_parent_nodes,
                                                       const int *dirty_parents, int n_dirty_parents,
                                                       const int *elim_head_keys, const int *elim_head_vals, int n_elim_heads,
                                                       int *leaf_dirty_out)
{
    if(leaf_dirty_out) {*leaf_dirty_out = 1;}
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_direct_refresh.valid || let_send_lease || gizmo_gpu_default_space_is_host()) {return 0;}
    if(let_direct_refresh.nranks != NTask || let_direct_refresh.live_nodes != Numnodestree) {return 0;}
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->nextnode || !tree->sibling || Numnodestree > gpu_gravity_tree_capacity()) {return 0;}
    const int records = let_direct_refresh.total_records;
    if(records == 0 || (n_map <= 0 && n_split_parents <= 0 && n_split_parent_nodes <= 0 && n_dirty_parents <= 0 && n_elim_heads <= 0)) {
        if(leaf_dirty_out) {*leaf_dirty_out = 0;}
        return 1;
    }
    auto has_slot = [](const void *p) {
        if(!p) {return false;}
        for(const auto &s : let_native_device.slots) {if(s.ptr == p) {return true;}}
        return false;
    };
    if(!has_slot(let_direct_refresh.selections)) {
        let_direct_refresh.valid = false;
        return 0;
    }
    const size_t total_ints = (size_t)(n_map > 0 ? 2 * n_map : 0)
                            + (size_t)(n_split_parents > 0 ? n_split_parents : 0)
                            + (size_t)(n_split_parent_nodes > 0 ? n_split_parent_nodes : 0)
                            + (size_t)(n_dirty_parents > 0 ? n_dirty_parents : 0)
                            + (size_t)(n_elim_heads > 0 ? 2 * n_elim_heads : 0);
    LetExSpace ex;
    try {
        Kokkos::View<int *, LetDevSpace> v_buf(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_verify_buf"),
            total_ints > 0 ? total_ints : 1);
        int *d_base = v_buf.data();
        const int *d_ok = nullptr, *d_fv = nullptr, *d_sp = nullptr, *d_spn = nullptr, *d_dp = nullptr;
        const int *d_ehk = nullptr, *d_ehv = nullptr;
        size_t off = 0;
        if(n_map > 0) {
            let_native_upload(ex, d_base + off, orig_keys, (size_t)n_map);
            d_ok = d_base + off; off += (size_t)n_map;
            let_native_upload(ex, d_base + off, final_vals, (size_t)n_map);
            d_fv = d_base + off; off += (size_t)n_map;
        }
        if(n_split_parents > 0) {
            let_native_upload(ex, d_base + off, split_parents, (size_t)n_split_parents);
            d_sp = d_base + off; off += (size_t)n_split_parents;
        }
        if(n_split_parent_nodes > 0) {
            let_native_upload(ex, d_base + off, split_parent_nodes, (size_t)n_split_parent_nodes);
            d_spn = d_base + off; off += (size_t)n_split_parent_nodes;
        }
        if(n_dirty_parents > 0) {
            let_native_upload(ex, d_base + off, dirty_parents, (size_t)n_dirty_parents);
            d_dp = d_base + off; off += (size_t)n_dirty_parents;
        }
        if(n_elim_heads > 0) {
            let_native_upload(ex, d_base + off, elim_head_keys, (size_t)n_elim_heads);
            d_ehk = d_base + off; off += (size_t)n_elim_heads;
            let_native_upload(ex, d_base + off, elim_head_vals, (size_t)n_elim_heads);
            d_ehv = d_base + off; off += (size_t)n_elim_heads;
        }
        (void)d_dp;
        const GpuLetSelection *d_sel = let_direct_refresh.selections;
        const int *d_tree_next = tree->nextnode;
        const int *d_tree_sib = tree->sibling;
        const int *d_tree_next_aux = tree->nextnode_aux;
        const int  d_tree_next_aux_size = tree->nextnode_aux_size;
        const int *d_tree_suns = tree->suns_backup;
        const int  d_tree_suns_cap = tree->suns_backup_cap;
        const int node_base = All.TreeNodeIndexBase;
        const int live_nodes = Numnodestree;
        const int cur_npart = NumPart;
        int dirty = 0;
        Kokkos::parallel_reduce("gpu_let_refresh_verify_rearrange", LetNativeRange(ex, 0, records),
            KOKKOS_LAMBDA(int i, int &any_dirty) {
            auto bsearch_set = [](const int *arr, int n, int key) -> bool {
                if(n <= 0 || !arr || key < arr[0] || key > arr[n - 1]) {return false;}
                int lo = 0, hi = n - 1;
                while(lo <= hi) {
                    const int mid = lo + ((hi - lo) >> 1);
                    const int v = arr[mid];
                    if(v == key) {return true;}
                    if(v < key) {lo = mid + 1;} else {hi = mid - 1;}
                }
                return false;
            };
            auto bsearch_map = [](const int *keys, const int *vals, int n, int key, int &val_out) -> bool {
                if(n <= 0 || !keys || key < keys[0] || key > keys[n - 1]) {return false;}
                int lo = 0, hi = n - 1;
                while(lo <= hi) {
                    const int mid = lo + ((hi - lo) >> 1);
                    const int v = keys[mid];
                    if(v == key) {val_out = vals[mid]; return true;}
                    if(v < key) {lo = mid + 1;} else {hi = mid - 1;}
                }
                return false;
            };
            const GpuLetSelection s = d_sel[i];
            if(s.source == INT_MIN && s.aux < 0) {return;}
            if(s.source < 0) {
                const int p = ~s.source;
                if(s.aux == -1) {
                    /* Single-particle bare leaf: moved -> ~fv, eliminated -> INT_MIN tombstone,
                     * split -> exact 2-particle split-pair aggregate (aux = -2 - final_daughter). */
                    return;
                } else if(s.aux <= -2) {
                    /* Existing split-pair aggregate (p, q): reject only if either member splits again. */
                    const int q = -(s.aux + 2);
                    if(bsearch_set(d_sp, n_split_parents, p) || bsearch_set(d_sp, n_split_parents, q)) {
                        any_dirty |= (1 << 1); return;
                    }
                } else {
                    /* Multi-particle bucket aggregate: suns_backup was remapped in place, so
                     * moved heads remap to ~fv, eliminated heads resolve via exact per-octant
                     * (elim_head_keys -> elim_head_vals) to the surviving octant head or -1 tombstone,
                     * and splits spliced inside the bucket are accepted whenever the post-compaction
                     * bucket chain still closes on its octant boundary within LET_BUCKET_MAX_REFIT_MEMBERS. */
                    int cur_head = p;
                    int fv = -1;
                    if(bsearch_map(d_ok, d_fv, n_map, p, fv)) {
                        if(fv >= 0) {
                            cur_head = fv;
                        } else {
                            int nh = -2;
                            if(!bsearch_map(d_ehk, d_ehv, n_elim_heads, p, nh)) {
                                any_dirty |= (1 << 2); return;
                            }
                            cur_head = nh;
                        }
                    }
                    if(cur_head >= 0 && (bsearch_set(d_spn, n_split_parent_nodes, s.aux)
                                         || bsearch_set(d_sp, n_split_parents, p))) {
                        const int pk = s.aux - node_base;
                        if(pk < 0 || pk >= live_nodes || !d_tree_suns || pk >= d_tree_suns_cap || !d_tree_next_aux) {
                            any_dirty |= (1 << 2); return;
                        }
                        const int *suns = d_tree_suns + (long)pk * 8;
                        int slot = 0;
                        while(slot < 8 && suns[slot] != cur_head) {++slot;}
                        if(slot == 8) {any_dirty |= (1 << 2); return;}
                        int boundary = d_tree_sib[pk];
                        for(int k = slot + 1; k < 8; ++k) {
                            if(suns[k] >= 0) {boundary = suns[k]; break;}
                        }
                        int n_mem = 0;
                        for(int q = cur_head; q != boundary; q = d_tree_next_aux[q]) {
                            if(q < 0 || q >= cur_npart || q >= d_tree_next_aux_size
                               || ++n_mem > LET_BUCKET_MAX_REFIT_MEMBERS) {
                                any_dirty |= (1 << 2); return;
                            }
                        }
                    }
                }
            } else if(s.aux == LET_LEAF_TAG_REAL_LEAF) {
                /* Single-particle internal node exported as real leaf: if parent received a split,
                 * accept when its post-compaction link is still a valid live particle, local
                 * internal node, or emptied (apply_remap promotes it to LET_LEAF_TAG_TRUNCATED_AGGREGATE);
                 * otherwise verify the single-particle link is still a live particle or emptied. */
                const int k = s.source - node_base;
                if(k < 0 || k >= live_nodes) {any_dirty |= (1 << 3); return;}
                const int nn = d_tree_next[k];
                const int sb = d_tree_sib[k];
                if(bsearch_set(d_spn, n_split_parent_nodes, s.source)) {
                    if(nn != sb && (nn < 0 || (nn >= cur_npart && (nn < node_base || nn >= node_base + live_nodes)))) {
                        any_dirty |= (1 << 3); return;
                    }
                } else {
                    if(nn != sb && (nn < 0 || nn >= cur_npart)) {any_dirty |= (1 << 3); return;}
                }
            }
        }, Kokkos::BOr<int>(dirty));
        let_device_wait(ex);
        if(let_native_check_error("gpu_let_refresh_verify_rearrange")) {
            if(leaf_dirty_out) {*leaf_dirty_out = (1 << 4);}
            return 0;
        }
        if(leaf_dirty_out) {*leaf_dirty_out = dirty;}
        return 1;
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("gpu_let_refresh_verify_rearrange_recover");
        if(leaf_dirty_out) {*leaf_dirty_out = (1 << 4);}
        return 0;
    }
#else
    (void)orig_keys; (void)final_vals; (void)n_map;
    (void)split_parents; (void)n_split_parents;
    (void)split_parent_nodes; (void)n_split_parent_nodes;
    (void)dirty_parents; (void)n_dirty_parents;
    (void)elim_head_keys; (void)elim_head_vals; (void)n_elim_heads;
    return 0;
#endif
}

extern "C" int gpu_let_refresh_direct_apply_remap(const int *orig_keys, const int *final_vals, int n_map,
                                                  const int *split_parents, const int *split_daughters,
                                                  int n_split_parents,
                                                  const int *split_parent_nodes, int n_split_parent_nodes,
                                                  const int *elim_head_keys, const int *elim_head_vals,
                                                  int n_elim_heads, int new_npart)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_direct_refresh.valid || let_send_lease || gizmo_gpu_default_space_is_host()) {return 0;}
    if(let_direct_refresh.nranks != NTask || let_direct_refresh.live_nodes != Numnodestree || new_npart < 0) {return 0;}
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->nextnode || !tree->sibling || Numnodestree > gpu_gravity_tree_capacity()) {return 0;}
    const int records = let_direct_refresh.total_records;
    if(records > 0 && (n_map > 0 || n_split_parents > 0 || n_split_parent_nodes > 0 || n_elim_heads > 0)) {
        auto has_slot = [](const void *p) {
            if(!p) {return false;}
            for(const auto &s : let_native_device.slots) {if(s.ptr == p) {return true;}}
            return false;
        };
        if(!has_slot(let_direct_refresh.selections)) {
            let_direct_refresh.valid = false;
            return 0;
        }
        const size_t total_ints = (size_t)(n_map > 0 ? 2 * n_map : 0)
                                + (size_t)(n_split_parents > 0 ? 2 * n_split_parents : 0)
                                + (size_t)(n_split_parent_nodes > 0 ? n_split_parent_nodes : 0)
                                + (size_t)(n_elim_heads > 0 ? 2 * n_elim_heads : 0);
        LetExSpace ex;
        try {
            Kokkos::View<int *, LetDevSpace> v_buf(
                Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_remap_buf"),
                total_ints > 0 ? total_ints : 1);
            int *d_base = v_buf.data();
            const int *d_ok = nullptr, *d_fv = nullptr, *d_sp = nullptr, *d_sd = nullptr, *d_spn = nullptr;
            const int *d_ehk = nullptr, *d_ehv = nullptr;
            size_t off = 0;
            if(n_map > 0) {
                let_native_upload(ex, d_base + off, orig_keys, (size_t)n_map);
                d_ok = d_base + off; off += (size_t)n_map;
                let_native_upload(ex, d_base + off, final_vals, (size_t)n_map);
                d_fv = d_base + off; off += (size_t)n_map;
            }
            if(n_split_parents > 0) {
                let_native_upload(ex, d_base + off, split_parents, (size_t)n_split_parents);
                d_sp = d_base + off; off += (size_t)n_split_parents;
                let_native_upload(ex, d_base + off, split_daughters, (size_t)n_split_parents);
                d_sd = d_base + off; off += (size_t)n_split_parents;
            }
            if(n_split_parent_nodes > 0) {
                let_native_upload(ex, d_base + off, split_parent_nodes, (size_t)n_split_parent_nodes);
                d_spn = d_base + off; off += (size_t)n_split_parent_nodes;
            }
            if(n_elim_heads > 0) {
                let_native_upload(ex, d_base + off, elim_head_keys, (size_t)n_elim_heads);
                d_ehk = d_base + off; off += (size_t)n_elim_heads;
                let_native_upload(ex, d_base + off, elim_head_vals, (size_t)n_elim_heads);
                d_ehv = d_base + off; off += (size_t)n_elim_heads;
            }
            GpuLetSelection *d_sel = let_direct_refresh.selections;
            const int *d_tree_next = tree->nextnode;
            const int *d_tree_sib = tree->sibling;
            const int node_base = All.TreeNodeIndexBase;
            const int live_nodes = Numnodestree;
            Kokkos::parallel_for("gpu_let_refresh_apply_remap", LetNativeRange(ex, 0, records),
                KOKKOS_LAMBDA(int i) {
                auto lookup_map = [](const int *keys, const int *vals, int n, int key, int def_val) -> int {
                    if(n <= 0 || !keys || key < keys[0] || key > keys[n - 1]) {return def_val;}
                    int lo = 0, hi = n - 1;
                    while(lo <= hi) {
                        const int mid = lo + ((hi - lo) >> 1);
                        const int k = keys[mid];
                        if(k == key) {return vals[mid];}
                        if(k < key) {lo = mid + 1;} else {hi = mid - 1;}
                    }
                    return def_val;
                };
                auto bsearch_set = [](const int *arr, int n, int key) -> bool {
                    if(n <= 0 || !arr || key < arr[0] || key > arr[n - 1]) {return false;}
                    int lo = 0, hi = n - 1;
                    while(lo <= hi) {
                        const int mid = lo + ((hi - lo) >> 1);
                        const int v = arr[mid];
                        if(v == key) {return true;}
                        if(v < key) {lo = mid + 1;} else {hi = mid - 1;}
                    }
                    return false;
                };
                GpuLetSelection s = d_sel[i];
                if(s.source == INT_MIN && s.aux < 0) {return;}
                if(s.source < 0) {
                    const int p = ~s.source;
                    const int fp = lookup_map(d_ok, d_fv, n_map, p, p);
                    if(s.aux == -1) {
                        const int fd = lookup_map(d_sp, d_sd, n_split_parents, p, -1);
                        if(fd >= 0 && fp >= 0) {
                            d_sel[i].source = ~fp;
                            d_sel[i].aux = -2 - fd;
                        } else if(fp >= 0) {
                            if(fp != p) {d_sel[i].source = ~fp;}
                        } else {
                            d_sel[i].source = INT_MIN;
                        }
                    } else if(s.aux <= -2) {
                        const int q = -(s.aux + 2);
                        const int fq = lookup_map(d_ok, d_fv, n_map, q, q);
                        if(fp >= 0 && fq >= 0) {
                            d_sel[i].source = ~fp;
                            d_sel[i].aux = -2 - fq;
                        } else if(fp >= 0) {
                            d_sel[i].source = ~fp;
                            d_sel[i].aux = -1;
                        } else if(fq >= 0) {
                            d_sel[i].source = ~fq;
                            d_sel[i].aux = -1;
                        } else {
                            d_sel[i].source = INT_MIN;
                            d_sel[i].aux = -1;
                        }
                    } else {
                        if(fp >= 0) {
                            if(fp != p) {d_sel[i].source = ~fp;}
                        } else {
                            const int nh = lookup_map(d_ehk, d_ehv, n_elim_heads, p, -1);
                            if(nh >= 0) {
                                d_sel[i].source = ~nh;
                            } else {
                                d_sel[i].source = INT_MIN;
                                d_sel[i].aux = -1;
                            }
                        }
                    }
                } else if(s.aux == LET_LEAF_TAG_REAL_LEAF) {
                    const int k = s.source - node_base;
                    if(k >= 0 && k < live_nodes) {
                        if(d_tree_next[k] == d_tree_sib[k]) {
                            d_sel[i].source = INT_MIN;
                            d_sel[i].aux = -1;
                        } else if(bsearch_set(d_spn, n_split_parent_nodes, s.source)) {
                            d_sel[i].aux = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
                        }
                    }
                }
            });
            let_device_wait(ex);
            if(let_native_check_error("gpu_let_refresh_apply_remap")) {
                let_direct_refresh.valid = false;
                return 0;
            }
        } catch(...) {
            let_dev_fence_recover(ex, g_lbl_let_cover_recover);
            (void) let_native_check_error("gpu_let_refresh_apply_remap_recover");
            let_direct_refresh.valid = false;
            return 0;
        }
    }
    let_direct_refresh.npart = new_npart;
    let_direct_pack.projection.source.npart = new_npart;
    return 1;
#else
    (void)orig_keys; (void)final_vals; (void)n_map;
    (void)split_parents; (void)split_daughters; (void)n_split_parents;
    (void)split_parent_nodes; (void)n_split_parent_nodes;
    (void)elim_head_keys; (void)elim_head_vals; (void)n_elim_heads; (void)new_npart;
    return 0;
#endif
}

extern "C" int gpu_let_refresh_direct(integertime ti_build, double lifetime_drift, integertime lifetime_dti,
                                      GpuLetPackOutput *out)
{
    *out = {};
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!gpu_let_refresh_direct_available(NumPart, Numnodestree)) {return 0;}
    auto &ref = let_direct_refresh;
    auto &plan = let_direct_pack;
    const int nranks = ref.nranks;
    const int records = ref.total_records;
    if(records == 0) {
        let_send_peers.assign((size_t) nranks, {});
        out->headers = plan.headers.data();
        out->peers = let_send_peers.data();
        out->lease = 0;
        out->decline = GpuLetDeclineNone;
        return 1;
    }
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->center || ref.live_nodes > gpu_gravity_tree_capacity()) {return 0;}
    auto projection = plan.projection;
    projection.source.tree = *tree;
    projection.source.ti_build = ti_build;
    (void)lifetime_drift;
    (void)lifetime_dti;
    if(projection.precomputed.valid) {
        projection.precomputed = gpu_moment_refresh_precomputed_view();
        if(!projection.precomputed.valid || projection.precomputed.npart != projection.source.npart) {return 0;}
    }

    struct ActiveGuard {
        bool prev;
        ActiveGuard() : prev(let_native_active) {let_native_active = true;}
        ~ActiveGuard() {let_native_active = prev;}
    } active_guard;

    for(auto &s : let_native_device.slots) {
        s.leased = (s.ptr && (s.ptr == ref.selections || s.ptr == ref.kinds ||
                              s.ptr == ref.offsets || s.ptr == ref.failed ||
                              s.ptr == ref.device_slices));
    }

    LetExSpace ex;
    const double t_encode = my_second();
    /* Keep host upload staging alive across catch() so recovery fencing finishes before destruction. */
    std::vector<LetNativePeerLayout> peer;
    LetMetaPinCursor meta_pin;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        peer = ref.peer;
        const size_t n_peer = peer.size();
        const size_t n_cp = plan.chunk_prefix.size();
        const size_t n_ch = plan.chunks.size();
        Kokkos::View<LetNativePeerLayout *, LetDevSpace> v_peer(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_peer"), n_peer);
        Kokkos::View<LetLeafKindCounts *, LetDevSpace> v_lc(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_lc"), 1);
        Kokkos::View<int *, LetDevSpace> v_cp(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_cp"), n_cp);
        Kokkos::View<int *, LetDevSpace> v_ch(
            Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_ref_ch"), n_ch);
        auto *d_peer = v_peer.data();
        auto *d_chunk_prefix = v_cp.data();
        auto *d_chunks = v_ch.data();
        auto *d_selections = ref.selections;
        auto *d_kinds = ref.kinds;
        auto *d_offsets = ref.offsets;
        auto *d_failed = ref.failed;
        const auto sizes = plan.sizes;
        const auto source = projection.source;
        const int min_chunk_records = ref.min_chunk_records;

        const size_t pin_need = 2ULL * n_peer * sizeof(LetNativePeerLayout) + 128ULL
                              + n_cp * sizeof(int) + 64ULL
                              + n_ch * sizeof(int) + 64ULL
                              + sizeof(int) + 64ULL;
        meta_pin.reserve_total(pin_need);
        Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_failed, 1), 0);
        (void) let_native_upload_staged(ex, meta_pin, d_peer, peer.data(), n_peer);
        (void) let_native_upload_staged(ex, meta_pin, d_chunk_prefix, plan.chunk_prefix.data(), n_cp);
        Kokkos::deep_copy(ex, v_ch, 0);

        Kokkos::View<LetLeafKindCounts, LetDevSpace, LetUnmanaged> d_leaf_counts_view(v_lc.data());
        Kokkos::parallel_reduce("gpu_let_refresh_classify", LetProjectionRange(ex, 0, records),
            KOKKOS_LAMBDA(int i, LetLeafKindCounts &acc) {
            if(*d_failed) {d_kinds[i] = 0; return;}
            const GpuLetSelection s = d_selections[i];
            if((s.source < 0 && s.aux >= 0) || (s.source >= 0 && s.aux != LET_LEAF_TAG_REAL_LEAF)) {
                d_kinds[i] = (unsigned char) source.classify_node_selection(s);
                return;
            }
            const int fast_kind = projection.classify_leaf_selection(s);
            if(fast_kind >= 0) {
                d_kinds[i] = (unsigned char) fast_kind;
                acc.plain += (fast_kind == LET_WIRE_KIND_LEAF_PLAIN);
                return;
            }
            LETNodeWire wire;
            if(!projection.materialize(s, wire)) {
                Kokkos::atomic_exchange(d_failed, 1);
                d_kinds[i] = 0;
                return;
            }
            const int kind = source.classify(wire);
            d_kinds[i] = (unsigned char) kind;
            if(wire.leaf_tag == LET_LEAF_TAG_REAL_LEAF) {
                acc.plain += kind == LET_WIRE_KIND_LEAF_PLAIN;
                acc.rt += kind == LET_WIRE_KIND_LEAF_RT;
                acc.compact += kind == LET_WIRE_KIND_LEAF;
                acc.full += kind == LET_WIRE_KIND_FULL;
            }
        }, d_leaf_counts_view);
        Kokkos::parallel_scan("gpu_let_refresh_offsets", LetNativeRange(ex, 0, records + 1),
            KOKKOS_LAMBDA(int i, uint64_t &sum, bool final) {
                if(final) {d_offsets[i] = sum;}
                if(i < records) {sum += (*d_failed) ? 0ULL : (uint64_t)sizes.bytes[d_kinds[i]];}
            });
        Kokkos::parallel_for("gpu_let_refresh_peer_sizes", LetNativeRange(ex, 0, nranks + 1), KOKKOS_LAMBDA(int p) {
            d_peer[p].payload_prefix = (*d_failed) ? 0ULL : d_offsets[d_peer[p].global_record];
        });
        Kokkos::parallel_for("gpu_let_refresh_chunks", LetNativeRange(ex, 0, nranks), KOKKOS_LAMBDA(int p) {
            if(*d_failed) {return;}
            const int base = d_peer[p].global_record, end = d_peer[p + 1].global_record;
            int chunk = d_chunk_prefix[p];
            const int chunk_end = d_chunk_prefix[p + 1];
            for(int first = base; first < end;) {
                if(chunk >= chunk_end) {Kokkos::atomic_exchange(d_failed, 1); return;}
                int lo = end, hi = end;
                if(d_offsets[end] - d_offsets[first] + uint64_t(end - first) > GIZMO_LET_WINDOW_BYTES) {
                    lo = end - first < min_chunk_records ? end : first + min_chunk_records;
                }
                while(lo < hi) {
                    const int mid = lo + (hi - lo + 1) / 2;
                    if(d_offsets[mid] - d_offsets[first] + uint64_t(mid - first) <= GIZMO_LET_WINDOW_BYTES)
                        {lo = mid;}
                    else {hi = mid - 1;}
                }
                const uint64_t bytes = d_offsets[lo] - d_offsets[first] + uint64_t(lo - first);
                if(bytes > GIZMO_LET_WINDOW_BYTES) {Kokkos::atomic_exchange(d_failed, 1); return;}
                d_chunks[2 * chunk] = lo - base;
                d_chunks[2 * chunk + 1] = int((bytes + LET_WIRE_UNIT_BYTES - 1) /
                                              LET_WIRE_UNIT_BYTES * LET_WIRE_UNIT_BYTES);
                ++chunk;
                first = lo;
            }
        });
        int projection_failed = 0;
        LetNativePeerLayout *pin_peer = let_native_read_staged(ex, meta_pin, peer.data(), d_peer, n_peer);
        int *pin_chunks = let_native_read_staged(ex, meta_pin, plan.chunks.data(), d_chunks, n_ch);
        int *pin_failed = let_native_read_staged(ex, meta_pin, &projection_failed, d_failed, 1);
        let_device_wait(ex);
        if(pin_peer) {memcpy(peer.data(), pin_peer, n_peer * sizeof(LetNativePeerLayout));}
        if(pin_chunks) {memcpy(plan.chunks.data(), pin_chunks, n_ch * sizeof(int));}
        if(pin_failed) {projection_failed = *pin_failed;}
        meta_pin.reset();
        if(let_native_check_error("gpu_let_refresh_direct") || projection_failed) {
            let_native_device.clear_leased_flags();
            return 0;
        }
        size_t stream_bytes = 0;
        for(int p = 0; p < nranks; ++p) {
            auto &s = peer[p].stream;
            const uint64_t bytes = (uint64_t)s.records + peer[p + 1].payload_prefix - peer[p].payload_prefix;
            const uint64_t units = (bytes + LET_WIRE_UNIT_BYTES - 1) / LET_WIRE_UNIT_BYTES;
            if(units > INT_MAX) {let_native_device.clear_leased_flags(); return 0;}
            s.units = (int)units;
            s.stream_offset = stream_bytes;
            stream_bytes += (size_t)units * LET_WIRE_UNIT_BYTES;
            let_send_peers[p] = s;
        }
        plan.projection = projection;
        if(++let_send_next_lease == 0) {++let_send_next_lease;}
        out->lease = let_send_lease = let_send_next_lease;
        let_send_lease_direct = true;
        out->headers = plan.headers.data();
        out->peers = let_send_peers.data();
        out->encode_s = timediff(t_encode, my_second());
        out->decline = GpuLetDeclineNone;
        return 1;
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("gpu_let_refresh_direct_recover");
        let_native_device.clear_leased_flags();
        return 0;
    }
#else
    (void)ti_build; (void)lifetime_drift; (void)lifetime_dti;
    return 0;
#endif
}

int gpu_let_direct_chunks(int peer, const int **chunks)
{
    *chunks = nullptr;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(let_send_lease && let_send_lease_direct && peer >= 0 && size_t(peer) < let_send_peers.size() &&
       let_send_peers[peer].records) {
        const auto &p = let_direct_pack;
        const int first = p.chunk_prefix[peer], end = p.chunk_prefix[peer + 1];
        int count = 0;
        while(first + count < end && p.chunks[2 * (first + count)] > 0) {++count;}
        *chunks = p.chunks.data() + 2 * first;
        return count;
    }
#else
    (void)peer;
#endif
    return 0;
}

struct GpuLetEncodePipeline {
    LetExSpace ex;
    LetEncodeSlice *slices;
    int *failure;
    size_t slice_bytes_cap;
    bool in_use;
    GizmoGpuEvent completion{};
    bool event_created = false;
    bool event_recorded = false;

    ~GpuLetEncodePipeline() {completion.destroy();}
};

#if GIZMO_GPU_LET_NATIVE_ENABLED
static GpuLetEncodePipeline *let_encode_pipeline_cache = nullptr;

static int let_trim_encode_pipeline()
{
    auto *p = let_encode_pipeline_cache;
    if(!p || p->in_use) {return 0;}
    let_encode_pipeline_cache = nullptr;
    auto *slices = p->slices;
#ifdef KOKKOS_ENABLE_HIP
    const auto stream = p->ex.hip_stream();
    gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(stream));
    delete p;
    (void) hipStreamDestroy(stream);
#else
    const auto stream = p->ex.cuda_stream();
    gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(stream));
    delete p;
    (void) cudaStreamDestroy(stream);
#endif
    gizmo_gpu_free_pinned_host(slices);
    return 1;
}
#endif

bool gpu_let_encode_pipeline_open(GpuLetEncodePipeline **pipeline)
{
    *pipeline = nullptr;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    /* An idle rank still participates in the MPI schedule. Only encoders
     * need a stream and pinned space. The device slices are already leased. */
    if(!let_send_lease) {return true;}
    const size_t bytes = let_direct_pack.slices.size() * sizeof(LetEncodeSlice);
    if(bytes > 2 * 1024 * 1024 - sizeof(int)) {return false;}
    if(let_encode_pipeline_cache && !let_encode_pipeline_cache->in_use) {
        if(bytes <= let_encode_pipeline_cache->slice_bytes_cap) {
            let_encode_pipeline_cache->failure = reinterpret_cast<int *>(
                reinterpret_cast<unsigned char *>(let_encode_pipeline_cache->slices) + bytes);
            let_encode_pipeline_cache->in_use = true;
            *pipeline = let_encode_pipeline_cache;
            return true;
        }
        auto *grown = static_cast<LetEncodeSlice *>(gizmo_gpu_alloc_pinned_host(bytes + sizeof(int), "let_encode_pipeline"));
        if(!grown) {
            (void) let_native_check_error("let_encode_pipeline_grow");
            return false;
        }
        gizmo_gpu_free_pinned_host(let_encode_pipeline_cache->slices);
        let_encode_pipeline_cache->slices = grown;
        let_encode_pipeline_cache->slice_bytes_cap = bytes;
        let_encode_pipeline_cache->failure = reinterpret_cast<int *>(
            reinterpret_cast<unsigned char *>(grown) + bytes);
        let_encode_pipeline_cache->in_use = true;
        *pipeline = let_encode_pipeline_cache;
        return true;
    }
    auto *host = static_cast<LetEncodeSlice *>(gizmo_gpu_alloc_pinned_host(bytes + sizeof(int), "let_encode_pipeline"));
    if(!host) {return false;}
#ifdef KOKKOS_ENABLE_HIP
    hipStream_t stream;
    const bool created = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess;
#else
    cudaStream_t stream;
    const bool created = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess;
#endif
    if(created) {
        try {
            auto *p = new GpuLetEncodePipeline{LetExSpace(stream), host,
                reinterpret_cast<int *>(reinterpret_cast<unsigned char *>(host) + bytes), bytes, true};
            if(!GizmoGpuEvent::error_pending()) {
                p->event_created = !p->completion.create();
                if(!p->event_created) {
                    /* Event setup is optional. The encoder can still fence. */
#ifdef KOKKOS_ENABLE_HIP
                    (void) hipGetLastError();
#else
                    (void) cudaGetLastError();
#endif
                }
            }
            if(!let_encode_pipeline_cache) {let_encode_pipeline_cache = p;}
            gizmo_gpu_all_mirror_register_raw_stream(reinterpret_cast<void *>(stream));
            *pipeline = p;
            return true;
        } catch(...) {
#ifdef KOKKOS_ENABLE_HIP
            (void) hipStreamDestroy(stream);
#else
            (void) cudaStreamDestroy(stream);
#endif
        }
    }
    gizmo_gpu_free_pinned_host(host);
    (void) let_native_check_error("let_encode_pipeline_open");
    return false;
#else
    return false;
#endif
}

void gpu_let_encode_pipeline_close(GpuLetEncodePipeline *pipeline)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!pipeline) {return;}
    if(pipeline == let_encode_pipeline_cache) {
        pipeline->in_use = false;
        return;
    }
    auto *slices = pipeline->slices;
#ifdef KOKKOS_ENABLE_HIP
    const auto stream = pipeline->ex.hip_stream();
    gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(stream));
    delete pipeline;
    (void) hipStreamDestroy(stream);
#else
    const auto stream = pipeline->ex.cuda_stream();
    gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(stream));
    delete pipeline;
    (void) cudaStreamDestroy(stream);
#endif
    gizmo_gpu_free_pinned_host(slices);
#else
    (void) pipeline;
#endif
}

int gpu_let_encode_window_finish(GpuLetEncodePipeline *pipeline)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    try {
        let_device_wait(pipeline->ex);
        return !let_native_check_error("let_encode_window") && !*pipeline->failure;
    } catch(...) {
        let_dev_fence_recover(pipeline->ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("let_encode_window_recover");
    }
#else
    (void) pipeline;
#endif
    return 0;
}

bool gpu_let_encode_window_query(GpuLetEncodePipeline *pipeline, int &ok)
{
    ok = 0;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    const int result = pipeline->event_recorded ? pipeline->completion.query() : GIZMO_GPU_EVENT_ERROR;
    if(result == GIZMO_GPU_EVENT_NOT_READY) {return false;}
    try {
        /* A missing event or query error does not relinquish buffer ownership. */
        if(result != GIZMO_GPU_EVENT_COMPLETE) {pipeline->ex.fence(g_lbl_let_cover_fence);}
        const bool failed = let_native_check_error("let_encode_window");
        ok = !(pipeline->event_recorded && result == GIZMO_GPU_EVENT_ERROR) &&
             !failed && !*pipeline->failure;
    } catch(...) {
        let_dev_fence_recover(pipeline->ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("let_encode_window_recover");
    }
#else
    (void) pipeline;
#endif
    return true;
}

int gpu_let_map_pinned_windows(const GizmoLetMpiWindows &host, GizmoLetMpiWindows &device)
{
    device = {};
    if(!host.send[0] || !host.recv[0]) {return 0;}
    void *send = nullptr, *recv = nullptr;
#if GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_HIP)
    if(hipHostGetDevicePointer(&send, host.send[0], 0) != hipSuccess ||
       hipHostGetDevicePointer(&recv, host.recv[0], 0) != hipSuccess) {
        (void)hipGetLastError();
        return 0;
    }
#elif GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_CUDA)
    if(cudaHostGetDevicePointer(&send, host.send[0], 0) != cudaSuccess ||
       cudaHostGetDevicePointer(&recv, host.recv[0], 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
#endif
    device.send[0] = static_cast<unsigned char *>(send);
    device.recv[0] = static_cast<unsigned char *>(recv);
    return send && recv;
}

int gpu_let_host_register(void *ptr, size_t bytes)
{
    if(!ptr || !bytes) {return 0;}
#if GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_HIP)
    if(gizmo_gpu_memory_is_host_coherent()) {return 0;}
    if(hipHostRegister(ptr, bytes, hipHostRegisterDefault) == hipSuccess) {return 1;}
    (void)hipGetLastError();
    return 0;
#elif GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_CUDA)
    if(gizmo_gpu_memory_is_host_coherent()) {return 0;}
    if(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess) {return 1;}
    (void)cudaGetLastError();
    return 0;
#else
    return 0;
#endif
}

void gpu_let_host_unregister(void *ptr)
{
    if(!ptr) {return;}
#if GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_HIP)
    if(hipHostUnregister(ptr) != hipSuccess) {(void)hipGetLastError();}
#elif GIZMO_GPU_LET_NATIVE_ENABLED && defined(KOKKOS_ENABLE_CUDA)
    if(cudaHostUnregister(ptr) != cudaSuccess) {(void)cudaGetLastError();}
#endif
}

int gpu_let_encode_window(const GizmoLetWindowSlice *slices, int nslice, unsigned char *window,
                          GpuLetEncodePipeline *pipeline)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!nslice) {return 1;}
    auto &plan = let_direct_pack;
    if(!let_send_lease || !let_send_lease_direct || !window || !slices || nslice < 0 ||
       size_t(nslice) >= plan.slices.size()) {return 0;}
    auto *host_slices = pipeline ? pipeline->slices : plan.slices.data();
    int records = 0, window_end = 0;
    for(int s = 0; s < nslice; ++s) {
        const auto &x = slices[s];
        if(x.peer < 0 || size_t(x.peer) >= let_send_peers.size() || x.first < 0 || x.first >= x.end ||
           x.end > let_send_peers[x.peer].records || x.offset < window_end ||
           x.bytes < x.end - x.first || x.offset > GIZMO_LET_WINDOW_BYTES - x.bytes) {return 0;}
        window_end = x.offset + x.bytes;
        host_slices[s] = {plan.record_prefix[x.peer] + x.first, records, x.bytes, x.offset};
        records += x.end - x.first;
    }
    host_slices[nslice] = {0, records, 0, 0};
    const auto *device_slices = plan.device_slices;
    auto projection = plan.projection;
    /* Receive-count admission can grow and replace the tree's SoA slabs
     * between selection and the first encode. Record indices are stable. */
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->center || projection.source.live_nodes > gpu_gravity_tree_capacity() ||
       projection.source.particles != gpu_particles_arena_P() ||
       projection.source.cells != gpu_particles_arena_CellP() ||
       projection.source.npart != NumPart) {return 0;}
    projection.source.tree = *tree;
    /* Resolve borrowed physics inputs after any intervening tree storage grow. */
    if(projection.precomputed.valid) {
        projection.precomputed = gpu_moment_refresh_precomputed_view();
        if(!projection.precomputed.valid || projection.precomputed.npart != projection.source.npart) {return 0;}
    }
    const auto sizes = plan.sizes;
    const auto *selections = plan.selections;
    const auto *kinds = plan.kinds;
    const auto *offsets = plan.offsets;
    auto *failed = plan.failed;
    auto ex = pipeline ? pipeline->ex : LetExSpace{};
    int failure = 0;
    try {
        if(pipeline) {let_native_upload<LetPinned>(ex, plan.device_slices, host_slices, size_t(nslice) + 1);}
        else {let_native_upload(ex, plan.device_slices, host_slices, size_t(nslice) + 1);}
        Kokkos::parallel_for("let_encode_window", LetProjectionRange(ex, 0, records), KOKKOS_LAMBDA(int r) {
            int lo = 0, hi = nslice;
            while(hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                if(device_slices[mid].prefix <= r) {lo = mid;}
                else {hi = mid;}
            }
            const auto &slice = device_slices[lo];
            const int j = r - slice.prefix, i = slice.record + j;
            const int count = device_slices[lo + 1].prefix - slice.prefix;
            const int kind = kinds[i];
            auto *buf = window + slice.offset;
            LETNodeWire wire;
            if(!projection.materialize(selections[i], wire)) {Kokkos::atomic_exchange(failed, 1); return;}
            buf[j] = (unsigned char) kind;
            const uint64_t begin = count + (offsets[i] - offsets[slice.record]);
            const uint64_t end = count + (offsets[i + 1] - offsets[slice.record]);
            if(kind < LET_WIRE_KIND_FULL || kind >= LET_WIRE_KIND_COUNT ||
               end > uint64_t(slice.bytes) || end - begin != uint64_t(sizes.bytes[kind])) {Kokkos::atomic_exchange(failed, 1); return;}
            projection.source.encode(wire, kind, buf + begin);
            if(j == count - 1) {
                for(uint64_t p = end; p < uint64_t(slice.bytes); ++p) {buf[p] = 0;}
            }
        });
        if(pipeline) {
            Kokkos::deep_copy(ex, Kokkos::View<int *, LetPinned, LetUnmanaged>(pipeline->failure, 1),
                Kokkos::View<const int *, LetDevSpace, LetUnmanaged>(failed, 1));
            pipeline->event_recorded = false;
            if(pipeline->event_created && !GizmoGpuEvent::error_pending()) {
                if(!pipeline->completion.record(ex)) {
                    pipeline->event_recorded = true;
                } else {
                    /* Event-only record failure (no error was pending before record):
                     * clear the event error so the stream-fence fallback does not
                     * misclassify an event failure as an encode kernel failure. */
#ifdef KOKKOS_ENABLE_HIP
                    (void) hipGetLastError();
#elif defined(KOKKOS_ENABLE_CUDA)
                    (void) cudaGetLastError();
#endif
                }
            }
            return 1;
        }
        let_native_read(ex, &failure, failed, 1);
        let_device_wait(ex);
        return !let_native_check_error("let_encode_window") && !failure;
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("let_encode_window_recover");
        return 0;
    }
#else
    (void)slices; (void)nslice; (void)window; (void)pipeline;
    return 0;
#endif
}

#if defined(OTH_P0_SCOREBOARD) && defined(OTH_B0_CENSUS)
int gpu_let_direct_census(int peer, uint64_t *header_bytes, int *topology)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    const auto &plan = let_direct_pack;
    const auto &stream = let_send_peers[peer];
    const auto *headers = plan.device_headers + stream.header_offset;
    const auto *offsets = plan.offsets;
    const auto *selected = plan.selections;
    const auto *kinds = plan.kinds;
    const int base = plan.record_prefix[peer];
    const int n = topology ? stream.records : 0;
    if(!gizmo_gpu_let_hbm_fits(sizeof(uint64_t) * stream.headers + 5ULL * sizeof(int) * n)) {return 0;}
    LetExSpace ex;
    Kokkos::View<uint64_t *, LetDevSpace> widths;
    Kokkos::View<int *, LetDevSpace> records;
    try {
        widths = decltype(widths)(Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_census_header_bytes"), stream.headers);
        records = decltype(records)(Kokkos::view_alloc(ex, Kokkos::WithoutInitializing, "let_census_topology"), 5ULL * n);
        Kokkos::parallel_for("let_census_header_bytes", LetNativeRange(ex, 0, stream.headers), KOKKOS_LAMBDA(int i) {
            const auto &h = headers[i];
            const int start = base + h.wire_offset;
            widths(i) = sizeof(LETSubtreeHeader) + h.count + offsets[start + h.count] - offsets[start];
        });
        Kokkos::parallel_for("let_census_topology", LetNativeRange(ex, 0, n), KOKKOS_LAMBDA(int i) {
            const auto &item = selected[base + i];
            const int row = 5 * i;
            records(row) = kinds[base + i];
            records(row + 1) = item.sibling;
            records(row + 2) = item.nextnode;
            records(row + 3) = item.source >= 0 ? item.aux :
                (item.aux < 0 ? LET_LEAF_TAG_REAL_LEAF : LET_LEAF_TAG_TRUNCATED_AGGREGATE);
            records(row + 4) = item.source;
        });
        let_native_read(ex, header_bytes, widths.data(), stream.headers);
        let_native_read(ex, topology, records.data(), 5ULL * n);
        let_device_wait(ex);
        return !let_native_check_error("let_direct_census");
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("let_direct_census_recover");
        return 0;
    }
#else
    (void)peer; (void)header_bytes; (void)topology;
    return 0;
#endif
}
#endif
