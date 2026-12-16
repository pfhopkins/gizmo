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

struct LetBboxReducer {
    using reducer          = LetBboxReducer;
    using value_type       = LetBboxAccum;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace, LetUnmanaged>;
    value_type &value;

    KOKKOS_INLINE_FUNCTION explicit LetBboxReducer(value_type &v) : value(v) {}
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
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(&value);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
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

struct LetRankScalarReducer {
    using reducer          = LetRankScalarReducer;
    using value_type       = LetRankScalarAccum;
    using result_view_type = Kokkos::View<value_type, Kokkos::AnonymousSpace, LetUnmanaged>;
    value_type &value;

    KOKKOS_INLINE_FUNCTION explicit LetRankScalarReducer(value_type &v) : value(v) {}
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
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return value;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(&value);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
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
    if(n <= 0 || ntl <= 0) {return 0;}
#ifndef LET_GPU_VERIFY_BITWISE
    /* Tiny-N guard: avoid GPU launch + radix-sort overhead on very small ranks (under
     * LET_GPU_VERIFY_BITWISE we always run GPU so small test problems are verified too). */
    if(n < 4096) {return 0;}
#endif

    /* Require a full-tree (mp == NULL, !g_slot_map_active) GPU topology build matching NumPart. */
    if(gpu_topology_build_slot_map_active() || gpu_topology_build_particle_topleaf_full_npart() != n) {return 0;}
    const int *part_tl = gpu_topology_build_particle_topleaf();
    if(!part_tl) {return 0;}

    /* Father[] must be device-accessible SharedSpace (excludes host mymalloc Subfind Father[]). */
    if(!Father || !gpu_father_is_shared_ptr(Father) || n > All.TreeParticleSlots) {return 0;}

    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->center || !soa->len || !soa->father ||
       Numnodestree <= 0 || gpu_gravity_tree_capacity() < Numnodestree) {return 0;}

    if(gpu_peano_walk_acquire() != 0) {return 0;}
    const int *dni   = gpu_peano_walk_domain_node_index();
    const int *dtask = gpu_peano_walk_domain_task();
    if(!dni || !dtask) {return 0;}

    /* Preflight HBM room for local payload scratch + sort workspace before launching. */
    const size_t est_cover_hbm = (size_t) n * (sizeof(uint64_t) + sizeof(int))
                               + (size_t) n * (sizeof(uint64_t) + sizeof(int)) * 3ULL;
    if(!gizmo_device_has_room(est_cover_hbm, LET_GPU_HBM_FRACTION)) {return 0;}

    gpu_particles_arena_set_site("gpu_let_compute_local_payload");
    gpu_particles_arena_acquire(n, P, CellP);
    struct particle_data *Pp = gpu_particles_arena_P();
    struct gas_cell_data *Cp = gpu_particles_arena_CellP();
    if(!Pp) {return 0;}

    const int me         = ThisTask;
    const int tree_base  = All.TreeNodeIndexBase;
    const int max_nodes  = MaxNodes;
    const int n_nodes    = Numnodestree;
    const double lifetime_drift = tree_lifetime_drift();

    const Vec3<MyFloat> *soa_center = soa->center;
    const MyFloat       *soa_len    = soa->len;
    const int           *soa_father = soa->father;
    const int           *Fa         = Father;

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
        auto rel = [](auto *&p) {
            if(p) { auto *q = p; p = NULL; gizmo_gpu_free_device_unfenced(q); }
        };
        rel(d_orphans);
        rel(d_clusters);
        rel(d_seg_start);
        rel(d_seg_id);
        rel(d_pidx);
        rel(d_keys);
        rel(d_cnt);
        rel(d_part_tl);
        rel(d_part_key);
    };

    LetExSpace ex;
    int rc = 0;

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();

        /* 1. Owned topleaf union AABB reduction. */
        LetBboxAccum bbox_res;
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
        }, LetBboxReducer(bbox_res));

        d_part_key = (uint64_t *) gizmo_gpu_alloc_device((size_t) n * sizeof(uint64_t), "let_cover_part_key");
        if(gizmo_controlled_stop_local_reason() != NULL) {ex.fence(g_lbl_let_cover_fence); free_dev_all(); return 0;}
        d_part_tl  = (int *) gizmo_gpu_alloc_device((size_t) n * sizeof(int), "let_cover_part_tl");
        if(gizmo_controlled_stop_local_reason() != NULL) {ex.fence(g_lbl_let_cover_fence); free_dev_all(); return 0;}
        d_cnt      = (int *) gizmo_gpu_alloc_device(sizeof(int), "let_cover_cnt");
        if(gizmo_controlled_stop_local_reason() != NULL) {ex.fence(g_lbl_let_cover_fence); free_dev_all(); return 0;}
        if(!d_part_key || !d_part_tl || !d_cnt) {
            ex.fence(g_lbl_let_cover_fence);
            free_dev_all();
            return 0;
        }

        /* 2. Fused particle classification + whole-rank scalar reduction. */
        LetRankScalarAccum rsc;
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
        }, LetRankScalarReducer(rsc));
        ex.fence(g_lbl_let_cover_fence);
        if(gizmo_gpu_check_last_error("gpu_let_cover_classify", n) != 0) {
            free_dev_all();
            return 0;
        }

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
                ex.fence(g_lbl_let_cover_fence);
                free_dev_all();
                return -1;
            }
            Kokkos::deep_copy(ex,
                              Kokkos::View<struct GpuLetOrphanRaw *, Kokkos::HostSpace, LetUnmanaged>(h_orphans, (size_t) n_orphans),
                              Kokkos::View<const struct GpuLetOrphanRaw *, LetDevSpace, LetUnmanaged>(d_orphans, (size_t) n_orphans));
            ex.fence(g_lbl_let_cover_fence);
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
            d_keys = (uint64_t *) gizmo_gpu_alloc_device((size_t) n_owned * sizeof(uint64_t), "let_cover_keys");
            if(gizmo_controlled_stop_local_reason() != NULL) {free(h_orphans); free_dev_all(); return 0;}
            d_pidx = (int *) gizmo_gpu_alloc_device((size_t) n_owned * sizeof(int), "let_cover_pidx");
            if(gizmo_controlled_stop_local_reason() != NULL) {free(h_orphans); free_dev_all(); return 0;}
            if(!d_keys || !d_pidx) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }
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
            ex.fence(g_lbl_let_cover_fence);
            if(gizmo_gpu_check_last_error("gpu_let_cover_compact_owned", n) != 0) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }

            gizmo_gpu_free_device_unfenced(d_part_key); d_part_key = NULL;
            gizmo_gpu_free_device_unfenced(d_part_tl);  d_part_tl  = NULL;
            gizmo_gpu_free_device_unfenced(d_cnt);      d_cnt      = NULL;

            Kokkos::View<uint64_t *, LetDevSpace, LetUnmanaged> keys_v(d_keys, (size_t) n_owned);
            Kokkos::View<int *,      LetDevSpace, LetUnmanaged> pidx_v(d_pidx, (size_t) n_owned);
            Kokkos::Experimental::sort_by_key(ex, keys_v, pidx_v);

            d_seg_id = (int *) gizmo_gpu_alloc_device((size_t) n_owned * sizeof(int), "let_cover_seg_id");
            if(!d_seg_id || gizmo_controlled_stop_local_reason() != NULL) {
                ex.fence(g_lbl_let_cover_fence);
                free(h_orphans);
                free_dev_all();
                return 0;
            }

            Kokkos::parallel_scan("gpu_let_cover_seg_scan",
                                  Kokkos::RangePolicy<LetExSpace>(ex, 0, n_owned),
                                  KOKKOS_LAMBDA(const int j, int &running, const bool is_final) {
                const int is_head = (j == 0 || d_keys[j] != d_keys[j - 1]) ? 1 : 0;
                running += is_head;
                if(is_final) {
                    d_seg_id[j] = running - 1;
                }
            }, n_clusters);
            ex.fence(g_lbl_let_cover_fence);
            const int scan_err = gizmo_gpu_check_last_error("gpu_let_cover_seg_scan", n_owned);
            if(scan_err != 0 || n_clusters <= 0) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }

            d_seg_start = (int *) gizmo_gpu_alloc_device((size_t)(n_clusters + 1) * sizeof(int), "let_cover_seg_start");
            if(gizmo_controlled_stop_local_reason() != NULL) {free(h_orphans); free_dev_all(); return 0;}
            d_clusters  = (struct LETClusterWire *) gizmo_gpu_alloc_device(
                (size_t) n_clusters * sizeof(struct LETClusterWire), "let_cover_clusters");
            if(gizmo_controlled_stop_local_reason() != NULL) {free(h_orphans); free_dev_all(); return 0;}
            if(!d_seg_start || !d_clusters) {
                free(h_orphans);
                free_dev_all();
                return 0;
            }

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
                ex.fence(g_lbl_let_cover_fence);
                free(h_orphans); h_orphans = NULL;
                free_dev_all();
                return -1;
            }
            Kokkos::deep_copy(ex,
                              Kokkos::View<struct LETClusterWire *, Kokkos::HostSpace, LetUnmanaged>(h_clusters, (size_t) n_clusters),
                              Kokkos::View<const struct LETClusterWire *, LetDevSpace, LetUnmanaged>(d_clusters, (size_t) n_clusters));
            ex.fence(g_lbl_let_cover_fence);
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

extern "C" void gpu_let_pack_native_release(uint64_t lease)
{
    if(lease && lease == let_send_lease) {
        let_send_lease = 0;
        if(let_send_lease_direct) {gpu_let_pack_native_trim_if_idle();}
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
    if(gizmo_gpu_default_space_is_host() || NumPart < 2048 || let_send_lease ||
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
constexpr int let_level_cap = 1 << 21;
constexpr int let_record_cap = 1 << 24;
constexpr double let_producer_hbm_fraction = 0.40;
using LetPinned = GIZMO_KOKKOS_PINNED_HOST_SPACE;
using LetNativeRange = Kokkos::RangePolicy<LetExSpace, Kokkos::LaunchBounds<256, 4>>;
/* Optional RT/CR/sink fields increase projection register pressure. */
using LetProjectionRange = Kokkos::RangePolicy<LetExSpace, Kokkos::LaunchBounds<256, 0>>;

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
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
        if(precomputed.valid && sel.source < 0) {
            const int p = ~sel.source;
            if(!source.is_particle(p)) {return false;}
            if(sel.aux < 0) {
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
                    if(!source.is_particle(q) || q >= source.tree.nextnode_aux_size || ++n > TREE_LEAF_BUCKET_SIZE)
                        {return false;}
                    if(!parent_cube) {parent_cube = source.bucket_member_outside(sel.aux, slot, q);}
                    moment_particle_src<MyFloat> input;
                    particle(q, input);
                    moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, input);
#ifdef STELLAR_DILATION_LOCAL_FRAME
                    all_type4 = all_type4 && source.particles[q].Type == 4;
#endif
                }
                if(n < 2) {return false;}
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
};

/* The lease protects these exact device selections until the last MPI round. */
struct LetEncodeSlice {
    int record, prefix, bytes, offset;
};
struct LetNativeDirectPack {
    LetNativeProjection projection;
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
    struct Slot {void *ptr = nullptr; size_t bytes = 0;};
    std::vector<Slot> slots;
    size_t resident = 0;

    void release(Slot &slot)
    {
        if(slot.ptr) {Kokkos::kokkos_free<LetDevSpace>(slot.ptr);}
        resident -= slot.bytes;
        slot = {};
    }
    template<class... Ptrs> void keep(Ptrs... ptrs)
    {
        for(auto &slot : slots) {
            if(slot.ptr && !((slot.ptr == ptrs) || ...)) {release(slot);}
        }
    }
    void clear()
    {
        keep();
    }
};
static LetNativeDeviceBuffers let_native_device;
static bool let_native_active;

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
        if(let_native_device.resident > limit) {let_native_device.clear();}
    }
    ~LetNativeScratch()
    {
        if(direct && !let_send_lease) {let_native_device.clear();}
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
           (slot.bytes > (16ULL << 20) && bytes < slot.bytes / 2)) {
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

template<class HostSpace = Kokkos::HostSpace, class T>
static void let_native_upload(const LetExSpace &ex, T *to, const T *from, size_t n)
{
    if(!n) {return;}
    Kokkos::deep_copy(ex, Kokkos::View<T *, LetDevSpace, LetUnmanaged>(to, n),
        Kokkos::View<const T *, HostSpace, LetUnmanaged>(from, n));
}
template<class T> static void let_native_read(const LetExSpace &ex, T *to, const T *from, size_t n)
{
    if(!n) {return;}
    Kokkos::deep_copy(ex, Kokkos::View<T *, Kokkos::HostSpace, LetUnmanaged>(to, n),
        Kokkos::View<const T *, LetDevSpace, LetUnmanaged>(from, n));
}

/* Cover leaves arrive as bounds and opening scalars. For an orphan, c0 is
 * its local top-node index and half[0] is its displacement bound. */
struct LetCoverInterval {int first, last, depth, exit;};

static void let_build_device_covers(const LetExSpace &ex, const GpuLetPackInput &in,
    GpuLetPeerCover *peers, LETCoverNode *leaves, GpuLetRun *runs, LETSourceRange *ranges,
    const LETSourceRange *host_ranges, const GpuLetSource &source, int *order,
    LetCoverInterval *intervals, double *real, int *integer)
{
    using L = GpuLetCoverLayout;
    const int stride = in.ncover;
    if(ranges && host_ranges) {
        let_native_upload(ex, ranges, host_ranges, size_t(2) * in.ntop - 1);
    } else if(ranges) {
        /* Each interval has its reference pre-order index. Build leaves first,
         * then merge each level in child order. */
        int depth = 0;
        while((1 << depth) < in.ntop) {++depth;}
        for(int level = depth; level >= 0; --level) {
            Kokkos::parallel_for("let_source_ranges", LetNativeRange(ex, 0, 1 << level), KOKKOS_LAMBDA(int path) {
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
            });
        }
    }
    Kokkos::parallel_for("let_spatial_cover", LetNativeRange(ex, 0, in.nranks), KOKKOS_LAMBDA(int p) {
        auto &peer = peers[p];
        if(!peer.spatial_count) {return;}
        const int offset = peer.offset, leaf_offset = peer.root.c1, count = (peer.spatial_count + 1) / 2;
        LETCoverNode root = {};
        root.c0 = count > 1 ? -2 : -1; root.c1 = -1;
        root.aold_min = root.min_soft = DBL_MAX;
        double lower[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, upper[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        for(int j = leaf_offset; j < leaf_offset + count; ++j) {
            order[j] = j;
            auto &leaf = leaves[j];
            if(leaf.c0 >= 0) {
                const int k = leaf.c0 - in.node_base;
                const double half = 0.5 * (double) source.tree.len[k], displacement = leaf.half[0];
                for(int d = 0; d < 3; ++d) {
                    const double center = source.tree.center[k][d];
                    leaf.cen[d] = (center - half) - displacement;
                    leaf.half[d] = (center + half) + displacement;
                }
            }
            for(int d = 0; d < 3; ++d) {
                if(leaf.cen[d] < lower[d]) {lower[d] = leaf.cen[d];}
                if(leaf.half[d] > upper[d]) {upper[d] = leaf.half[d];}
            }
            if(leaf.max_soft > root.max_soft) {root.max_soft = leaf.max_soft;}
            if(leaf.min_soft < root.min_soft) {root.min_soft = leaf.min_soft;}
            if(leaf.aold_min < root.aold_min) {root.aold_min = leaf.aold_min;}
            root.has_sink |= leaf.has_sink;
        }
        for(int d = 0; d < 3; ++d) {
            root.cen[d] = 0.5 * (lower[d] + upper[d]);
            root.half[d] = 0.5 * (upper[d] - lower[d]);
        }
        const bool lazy = peer.root.c0 != 0;
        peer.root = root;
        if(ranges && ranges[0].can_prune && (lazy || count <= 62)) {
            /* Preserve the rank-wide prefilter and avoid partitioning a cover
             * that no source can open. c1 is unused in the rank-root stub. */
            GpuLetBoundDistances distances;
            GpuLetQueryStats stats;
            const auto &b = ranges[0].bounds;
            if(gpu_let_bound_distances(in, b, root, distances, !lazy && count > 1) &&
               !gpu_let_bound_opens(in, stats, root, distances.lower, b.max_len, b.max_mass, b.max_soft, b.has_sink))
                {peer.root.c1 = -2; return;}
        }
        intervals[offset] = {leaf_offset, leaf_offset + count, 0, -1};
        for(int node = 0; node < peer.spatial_count; ++node) {
            const int k = offset + node;
            const auto region = intervals[k];
            peer.max_depth = gpu_let_max(peer.max_depth, region.depth);
            if(peer.max_depth >= 62) {return;}
            const bool internal = region.last - region.first > 1;
            double extent[3], center[3];
            for(int d = 0; d < 3; ++d) {
                double lo = DBL_MAX, hi = -DBL_MAX;
                bool invalid = false;
                for(int j = region.first; j < region.last; ++j) {
                    const auto &leaf = leaves[order[j]];
                    const double a = leaf.cen[d], b = leaf.half[d];
                    invalid |= !(Kokkos::isfinite(a) && Kokkos::isfinite(b) && a <= b);
                    if(a < lo) {lo = a;}
                    if(b > hi) {hi = b;}
                }
                if(internal && invalid) {lo = -DBL_MAX; hi = DBL_MAX;}
                extent[d] = hi - lo;
                center[d] = 0.5 * (lo + hi);
                real[size_t(L::Center + d) * stride + k] = center[d];
                real[size_t(L::Half + d) * stride + k] = 0.5 * extent[d];
            }
            int left = -1, right = -1;
            if(internal) {
                int axis = extent[1] > extent[0] ? 1 : 0;
                if(extent[2] > extent[axis]) {axis = 2;}
                const double split = center[axis];
                int i = region.first, j = region.last - 1;
                while(i <= j) {
                    while(i <= j && 0.5 * (leaves[order[i]].cen[axis] + leaves[order[i]].half[axis]) < split) {++i;}
                    while(i <= j && 0.5 * (leaves[order[j]].cen[axis] + leaves[order[j]].half[axis]) >= split) {--j;}
                    if(i >= j) {break;}
                    const int tmp = order[i]; order[i++] = order[j]; order[j--] = tmp;
                }
                const int mid = i == j || i == region.first || i == region.last ?
                    region.first + (region.last - region.first) / 2 : i;
                left = node + 1; right = node + 2 * (mid - region.first);
                intervals[offset + left] = {region.first, mid, region.depth + 1, right};
                intervals[offset + right] = {mid, region.last, region.depth + 1, region.exit};
            }
            integer[size_t(L::Left) * stride + k] = left;
            integer[size_t(L::Right) * stride + k] = right;
            integer[size_t(L::Escape) * stride + k] = region.exit;
        }
        for(int k = offset + peer.spatial_count - 1; k >= offset; --k) {
            const int left = integer[size_t(L::Left) * stride + k], right = integer[size_t(L::Right) * stride + k];
            GpuLetCoverViews cover = {{}, real, integer, stride};
            LETCoverNode v = left < 0 ? leaves[order[intervals[k].first]] : cover.node(offset + left);
            if(left >= 0) {
                const auto r = cover.node(offset + right);
                v.max_soft = v.max_soft > r.max_soft ? v.max_soft : r.max_soft;
                v.min_soft = v.min_soft < r.min_soft ? v.min_soft : r.min_soft;
                v.aold_min = v.aold_min < r.aold_min ? v.aold_min : r.aold_min;
                v.has_sink |= r.has_sink;
            }
            real[size_t(L::MaxSoft) * stride + k] = v.max_soft;
            real[size_t(L::MinSoft) * stride + k] = v.min_soft;
            real[size_t(L::OldAcc) * stride + k] = v.aold_min;
            integer[size_t(L::HasSink) * stride + k] = v.has_sink;
        }
    });
    Kokkos::parallel_for("let_cover_prefilter", LetNativeRange(ex, 0, in.nruns), KOKKOS_LAMBDA(int i) {
        auto &run = runs[i];
        if(peers[run.peer].root.c1 == -2) {run.flags |= GpuLetRunRootClosed;}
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
}
#endif

extern "C" size_t gpu_let_pack_native_device_bytes(void)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    return let_native_device.resident;
#else
    return 0;
#endif
}

extern "C" int gpu_let_pack_cover_acquire(size_t ncover, double **real, int **integer)
{
    *real = nullptr;
    *integer = nullptr;
    if(!ncover) {return 1;}
#if GIZMO_GPU_LET_NATIVE_ENABLED
    constexpr size_t max_nodes = GIZMO_LET_HOST_COVER_CAP / GpuLetCoverLayout::BytesPerNode;
    auto &cover = let_native_host_cover;
    if(cover.borrowed || ncover > max_nodes) {return 0;}
    if(ncover > cover.capacity) {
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

extern "C" int gpu_let_pack_native_trim_if_idle(void)
{
    int trimmed = 0;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!let_native_active && !let_send_lease && let_native_device.resident) {
        let_native_device.clear();
        trimmed = 1;
    }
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
                           const LETCoverNode *cover_leaves = nullptr, size_t nleaves = 0, bool refreshed = false)
{
    *out = {};
    out->malformed = out->invalid = out->kicked = INT_MAX;
    out->decline = GpuLetDeclineAvail;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!gpu_let_pack_native_available() || in->nruns <= 0 || in->ntop <= 0 || in->nranks <= 0) {return 0;}
    const double t_select = my_second();
    LetExSpace ex;
    std::vector<LetNativeRunLayout> layout;
    std::vector<int> replay;
    std::vector<uint64_t> run_tests, run_prefix;
    std::vector<LetNativePeerLayout> peer;
    int projection_failed = 0;
    GpuLetDiagnostics diag = {INT_MAX, INT_MAX, INT_MAX, 0, 0, 0};
    uint32_t count = 0;
    const size_t installer_bytes = gpu_let_install_device_bytes();
    out->decline = GpuLetDeclineHbmCap;
    if(installer_bytes >= GIZMO_LET_TOTAL_DEV_CAP) {
        gpu_let_pack_native_trim_if_idle();
        return 0;
    }
    LetNativeScratch buffers(*out, std::min(let_producer_hbm_cap, GIZMO_LET_TOTAL_DEV_CAP - installer_bytes), direct);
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
        auto *d_top = buffers.alloc<GpuLetTopLeaf>(input.ntop, "let_native_top");
        auto *d_runs = buffers.alloc<GpuLetRun>(input.nruns, "let_native_runs");
        auto *d_peers = buffers.alloc<GpuLetPeerCover>(input.nranks, "let_native_covers");
        auto *d_cover_real = buffers.alloc<double>(real_count, "let_native_cover_real");
        auto *d_cover_int = buffers.alloc<int>(int_count, "let_native_cover_int");
        const size_t nrange = ranges_used ? 2 * size_t(input.ntop) - 1 : 0;
        auto *d_ranges = buffers.alloc<LETSourceRange>(nrange, "let_native_ranges");
        auto *d_cover_leaves = buffers.alloc<LETCoverNode>(nleaves, "let_device_cover_leaves");
        auto *d_cover_order = buffers.alloc<int>(nleaves, "let_device_cover_order");
        auto *d_cover_intervals = buffers.alloc<LetCoverInterval>(direct ? ncover : 0, "let_device_cover_intervals");
        auto *d_layout = buffers.alloc<LetNativeRunLayout>(layout.size(), "let_native_run_layout");
        auto *d_run_prefix = buffers.alloc<uint64_t>(run_prefix.size(), "let_native_run_prefix");
        auto *d_roots = buffers.alloc<GpuLetRoot>(roots, "let_native_roots");
        auto *d_prefix = buffers.alloc<uint64_t>(size_t(roots) + 1, "let_native_root_prefix");
        auto *d_replay = buffers.alloc<int>(replay.size(), "let_native_replay");
        auto *d_tests = buffers.alloc<uint64_t>(run_tests.size(), "let_native_tests");
        auto *d_cursor = buffers.alloc<uint32_t>(gpu_let_source_depth + 1, "let_native_cursors");
        auto *d_failed = buffers.alloc<int>(1, "let_native_projection_failed");
        auto *d_diag = buffers.alloc<GpuLetDiagnostics>(1, "let_native_diagnostics");
        /* The arena is uninitialized. Its capacity does not add per-build
         * memory traffic, and the first build has the same ceiling as later ones. */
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
        while(capacity && !buffers.can_fit(size_t(capacity) * sizeof(GpuLetTask))) {
            capacity /= 2;
        }
        if(!capacity) {out->decline = GpuLetDeclineHbmCap; return 0;}
        auto *d_tasks = buffers.alloc<GpuLetTask>(capacity, "let_native_tasks");
        input.top = d_top;
        input.runs = d_runs;
        input.peers = d_peers;
        input.cover_real = nullptr;
        input.cover_int = nullptr;
        input.ranges = d_ranges;
        diag = {INT_MAX, INT_MAX, INT_MAX, 0, 0, 0};
        let_native_upload(ex, d_diag, &diag, 1);
        let_native_upload(ex, d_top, in->top, input.ntop);
        let_native_upload(ex, d_runs, in->runs, input.nruns);
        let_native_upload(ex, d_peers, in->peers, input.nranks);
        if(direct) {
            let_native_upload(ex, d_cover_leaves, cover_leaves, nleaves);
            let_build_device_covers(ex, input, d_peers, d_cover_leaves, d_runs, d_ranges, in->ranges, source,
                                    d_cover_order, d_cover_intervals, d_cover_real, d_cover_int);
        } else {
            let_native_upload<LetPinned>(ex, d_cover_real, in->cover_real, real_count);
            let_native_upload<LetPinned>(ex, d_cover_int, in->cover_int, int_count);
            let_native_upload(ex, d_ranges, in->ranges, nrange);
        }
        let_native_upload(ex, d_layout, layout.data(), layout.size());
        Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_replay, replay.size()), 0);
        Kokkos::deep_copy(ex, Kokkos::View<uint64_t *, LetDevSpace, LetUnmanaged>(d_tests, run_tests.size()), uint64_t(0));
        Kokkos::deep_copy(ex, Kokkos::View<uint32_t *, LetDevSpace, LetUnmanaged>(d_cursor, gpu_let_source_depth + 1), uint32_t(0));
        ex.fence(g_lbl_let_cover_fence);

        /* Even the worst permitted child group for every contributor must
         * fit in the 32-bit reservation cursor before capacity checks. */
        constexpr uint32_t max_contributors = UINT32_MAX / gpu_let_child_visits;
        if(uint32_t(roots) > max_contributors) {return 0;}
        GpuLetFrontierSelect select = {input, source, d_tasks, {{}, d_cover_real, d_cover_int, input.ncover},
                                      d_replay, d_tests, d_diag, d_cursor, capacity};
        const int nruns = input.nruns;
        const double t_seed = my_second();
        out->h2d_s = timediff(t_select, t_seed);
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
            select.seed(i, lo, d_runs[lo].begin + i - d_layout[lo].root_begin, d_roots[i]);
        });
        count = 0;
        let_native_read(ex, &count, d_cursor, 1);
        ex.fence(g_lbl_let_cover_fence);
        if(let_native_check_error("gpu_let_seed")) {return 0;}
        const double t_bfs = my_second();
        out->seed_s = timediff(t_seed, t_bfs);

        int level_start[gpu_let_source_depth + 1] = {};
        int levels = 0, end = 0;
        while(count) {
            if(count > uint32_t(capacity - end) || count > let_level_cap || count > max_contributors) {
                return 0;
            }
            const int begin = end;
            end += int(count);
            level_start[++levels] = end;
            select.cursor = d_cursor + levels;
            Kokkos::parallel_for("gpu_let_classify_level", LetNativeRange(ex, begin, end),
                KOKKOS_LAMBDA(int i) {select.classify(i, levels - 1, end);});
            let_native_read(ex, &count, select.cursor, 1);
            ex.fence(g_lbl_let_cover_fence);
            if(let_native_check_error("gpu_let_classify_level")) {return 0;}
        }
        out->levels = levels;
        out->tasks = end;
        const double t_cert = my_second();
        out->bfs_s = timediff(t_bfs, t_cert);
        select.tests = d_tests + test_slots;
        Kokkos::parallel_for("gpu_let_certify_closes", LetNativeRange(ex, 0, end),
            KOKKOS_LAMBDA(int i) {select.certify_close(i);});
        ex.fence(g_lbl_let_cover_fence);
        if(let_native_check_error("gpu_let_certify_closes")) {return 0;}
        const double t_order = my_second();
        out->cert_s = timediff(t_cert, t_order);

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
        let_native_read(ex, run_prefix.data(), d_run_prefix, run_prefix.size());
        let_native_read(ex, replay.data(), d_replay, replay.size());
        let_native_read(ex, run_tests.data(), d_tests, run_tests.size());
        let_native_read(ex, &diag, d_diag, 1);
        ex.fence(g_lbl_let_cover_fence);
        if(let_native_check_error("gpu_let_root_offsets")) {return 0;}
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
            out->select_s = timediff(t_select, my_second());
            out->peers = let_send_peers.data();
            out->open_tests = let_send_open_tests.data();
            out->decline = GpuLetDeclineNone;
            return 1;
        }
        auto *d_selections = buffers.alloc<GpuLetSelection>(records, "let_native_selections");
        auto *d_packed_headers = buffers.alloc<LETSubtreeHeader>(headers, "let_native_packed_headers");
        let_native_upload(ex, d_layout, layout.data(), layout.size());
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
                    const int continuation = task.sibling;
                    const int next = task.children ? base + task.own - bias : LET_WIRE_EXIT;
                    int id = task.source;
                    for(int j = 0; j < task.own; ++j) {
                        const int sibling = j + 1 < task.own ? base + j + 1 - bias : continuation;
                        d_selections[base + j] = {id, task.aux, sibling, next};
                        if(j + 1 < task.own) {id = ~source.tree.nextnode_aux[~id];}
                    }
                    const int exit = task.children && source.tree.sibling[task.source - input.node_base] < 0
                        ? LET_WIRE_EXIT : continuation;
                    let_native_place_children(d_tasks, task.first_child, task.children, base + task.own, bias, exit);
                });
        }
        ex.fence(g_lbl_let_cover_fence);
        if(let_native_check_error("gpu_let_place_level")) {return 0;}
        if(direct) {buffers.keep(d_selections, d_packed_headers, d_failed);}
        const double t_encode = my_second();
        out->order_s = timediff(t_order, t_encode);
        out->select_s = timediff(t_select, t_encode);
        auto *d_peer = buffers.alloc<LetNativePeerLayout>(peer.size(), "let_native_peer_layout");
        auto *d_kinds = buffers.alloc<unsigned char>((size_t)records, "let_native_kinds");
        auto *d_offsets = buffers.alloc<uint64_t>((size_t)records + 1, "let_native_offsets");
        let_wire_kind_sizes sizes = {};
        for(int kind = LET_WIRE_KIND_FULL; kind < LET_WIRE_KIND_COUNT; kind++) {
            sizes.bytes[kind] = (int)let_wire_record_bytes(kind);
        }
        let_native_upload(ex, d_peer, peer.data(), peer.size());
        Kokkos::deep_copy(ex, Kokkos::View<int, LetDevSpace, LetUnmanaged>(d_failed), 0);
        Kokkos::parallel_reduce("gpu_let_native_classify", LetProjectionRange(ex, 0, records),
            KOKKOS_LAMBDA(int i, int &plain, int &rt, int &compact, int &full) {
            const GpuLetSelection s = d_selections[i];
            if((s.source < 0 && s.aux >= 0) || (s.source >= 0 && s.aux != LET_LEAF_TAG_REAL_LEAF)) {
                d_kinds[i] = LET_WIRE_KIND_FULL;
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
                plain += kind == LET_WIRE_KIND_LEAF_PLAIN;
                rt += kind == LET_WIRE_KIND_LEAF_RT;
                compact += kind == LET_WIRE_KIND_LEAF;
                full += kind == LET_WIRE_KIND_FULL;
            }
        }, Kokkos::Sum<int>(out->leaves_plain), Kokkos::Sum<int>(out->leaves_rt),
           Kokkos::Sum<int>(out->leaves_compact), Kokkos::Sum<int>(out->leaves_full));
        Kokkos::parallel_scan("gpu_let_native_offsets", LetNativeRange(ex, 0, records + 1),
            KOKKOS_LAMBDA(int i, uint64_t &sum, bool final) {
                if(final) {d_offsets[i] = sum;}
                if(i < records) {sum += (uint64_t)sizes.bytes[d_kinds[i]];}
            });
        Kokkos::parallel_for("gpu_let_native_peer_sizes", LetNativeRange(ex, 0, input.nranks + 1), KOKKOS_LAMBDA(int p) {
            d_peer[p].payload_prefix = d_offsets[d_peer[p].global_record];
        });
        let_native_read(ex, peer.data(), d_peer, peer.size());
        let_native_read(ex, &projection_failed, d_failed, 1);
        ex.fence(g_lbl_let_cover_fence);
        if(let_native_check_error("gpu_let_native_classify") || projection_failed) {return 0;}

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
            /* A peer gets enough descriptors for the pessimistic fixed-record split.
             * The device fills them greedily using the actual 64-bit byte offsets. */
            auto &plan = let_direct_pack;
            int max_record = 1;
            for(int k = LET_WIRE_KIND_FULL; k < LET_WIRE_KIND_COUNT; ++k) {
                max_record = std::max(max_record, 1 + sizes.bytes[k]);
            }
            const int min_chunk_records = GIZMO_LET_WINDOW_BYTES / max_record;
            if(!min_chunk_records || out->replayed) {return 0;}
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
            plan.device_slices = buffers.alloc<LetEncodeSlice>(peer.size(), "let_encode_slices");
            auto *d_chunk_prefix = buffers.alloc<int>(plan.chunk_prefix.size(), "let_chunk_prefix");
            auto *d_chunks = buffers.alloc<int>(plan.chunks.size(), "let_chunk_ranges");
            let_native_upload(ex, d_chunk_prefix, plan.chunk_prefix.data(), plan.chunk_prefix.size());
            Kokkos::deep_copy(ex, Kokkos::View<int *, LetDevSpace, LetUnmanaged>(d_chunks, plan.chunks.size()), 0);
            Kokkos::parallel_for("let_chunk_ranges", LetNativeRange(ex, 0, input.nranks), KOKKOS_LAMBDA(int p) {
                const int base = d_peer[p].global_record, end = d_peer[p + 1].global_record;
                int chunk = d_chunk_prefix[p];
                for(int first = base; first < end;) {
                    int lo = first + 1, hi = end;
                    while(lo < hi) {
                        const int mid = lo + (hi - lo + 1) / 2;
                        if(d_offsets[mid] - d_offsets[first] + uint64_t(mid - first) <= GIZMO_LET_WINDOW_BYTES)
                            {lo = mid;}
                        else {hi = mid - 1;}
                    }
                    const uint64_t bytes = d_offsets[lo] - d_offsets[first] + uint64_t(lo - first);
                    d_chunks[2 * chunk] = lo - base;
                    d_chunks[2 * chunk + 1] = int((bytes + LET_WIRE_UNIT_BYTES - 1) /
                                                  LET_WIRE_UNIT_BYTES * LET_WIRE_UNIT_BYTES);
                    ++chunk;
                    first = lo;
                }
            });
            let_native_read(ex, plan.chunks.data(), d_chunks, plan.chunks.size());
            let_native_read(ex, plan.headers.data(), d_packed_headers, headers);
            ex.fence(g_lbl_let_cover_fence);
            if(let_native_check_error("let_chunk_ranges")) {return 0;}
            plan.projection = projection;
            plan.selections = d_selections;
            plan.kinds = d_kinds;
            plan.offsets = d_offsets;
            plan.failed = d_failed;
            buffers.keep(plan.selections, plan.kinds, plan.offsets, plan.failed, plan.device_slices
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
        ex.fence(g_lbl_let_cover_fence);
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
        ex.fence(g_lbl_let_cover_fence);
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
    (void)cover_leaves;
    (void)nleaves; (void)refreshed;
    return 0;
#endif
}

extern "C" int gpu_let_pack_native(const GpuLetPackInput *in, GpuLetPackOutput *out)
{
    return let_pack_native(in, out, false);
}

int gpu_let_pack_direct(const GpuLetPackInput *in, GpuLetPackOutput *out, const LETCoverNode *leaves, size_t nleaves, bool refreshed)
{
    return let_pack_native(in, out, true, leaves, nleaves, refreshed);
}

int gpu_let_direct_chunks(int peer, const int **chunks)
{
    *chunks = nullptr;
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(let_send_lease && let_send_peers[peer].records) {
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

int gpu_let_encode_window(const GizmoLetWindowSlice *slices, int nslice, unsigned char *window)
{
#if GIZMO_GPU_LET_NATIVE_ENABLED
    if(!nslice) {return 1;}
    auto &plan = let_direct_pack;
    int records = 0;
    for(int s = 0; s < nslice; ++s) {
        const auto &x = slices[s];
        plan.slices[s] = {plan.record_prefix[x.peer] + x.first, records, x.bytes, x.offset};
        records += x.end - x.first;
    }
    plan.slices[nslice].prefix = records;
    const auto *device_slices = plan.device_slices;
    auto projection = plan.projection;
    /* Receive-count admission can grow and replace the tree's SoA slabs
     * between selection and the first encode. Record indices are stable. */
    const auto *tree = gpu_gravity_tree_soa();
    if(!tree || !tree->center) {return 0;}
    projection.source.tree = *tree;
    const auto *selections = plan.selections;
    const auto *kinds = plan.kinds;
    const auto *offsets = plan.offsets;
    auto *failed = plan.failed;
    LetExSpace ex;
    int failure = 0;
    try {
        let_native_upload(ex, plan.device_slices, plan.slices.data(), size_t(nslice) + 1);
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
            projection.source.encode(wire, kind, buf + count + offsets[i] - offsets[slice.record]);
            if(j == count - 1) {
                for(uint64_t p = count + offsets[i + 1] - offsets[slice.record]; p < uint64_t(slice.bytes); ++p) {buf[p] = 0;}
            }
        });
        let_native_read(ex, &failure, failed, 1);
        ex.fence(g_lbl_let_cover_fence);
        return !let_native_check_error("let_encode_window") && !failure;
    } catch(...) {
        let_dev_fence_recover(ex, g_lbl_let_cover_recover);
        (void) let_native_check_error("let_encode_window_recover");
        return 0;
    }
#else
    (void)slices; (void)nslice; (void)window;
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
        ex.fence(g_lbl_let_cover_fence);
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
