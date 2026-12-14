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
#include "let_wire_codec.h"
#include "gpu_let_pack.h"

static char g_gpu_let_last_reason[128] = "none";

static void gpu_let_set_reason(const char *reason)
{
    if(!reason) {reason = "unknown";}
    snprintf(g_gpu_let_last_reason, sizeof(g_gpu_let_last_reason), "%s", reason);
}

extern "C" const char *gpu_let_pack_last_reason(void)
{
    return g_gpu_let_last_reason;
}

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

/* ===================================================================== */
/* Wave 35A, Part 2: two-pass destination packer.                       */
/*                                                                       */
/* The implementation below deliberately keeps the GPU representation of a
 * subtree separate from the host LETNodeWire representation.  The links in
 * the encoded stream are offsets in the destination stream (not offsets in
 * an individual subtree); the receiver validates them against the header's
 * [wire_offset,wire_offset+count) interval and then adds its slot base. */

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)

namespace {

struct GpuLetDfsFrame {
    int child, stop, parent_no, parent_out;
    int first_child, tail;
    size_t parent_pay, tail_pay;
};

struct GpuLetPackPool {
    unsigned char *p_kind_d, *n_kind_d;
    uint64_t *p_off_d, *n_off_d;
    unsigned char *p_bytes_d, *n_bytes_d;
    GpuLetOpenNode *open_nodes_d;
    int *own_topleaves_d, *domain_node_index_d, *nextnode_d;
    LETCoverNode *cover_d;
    int *cover_off_d, *cover_cnt_d;
    double *rcut_d, *rcut2_d, *err_tol_force_acc_d, *periodic_half_d, *cover_half_limit_d;
    int *is_first_step_d;
    unsigned char *cover_bounds_enabled_d;
    int *pair_rec_cnt_d;
    uint64_t *pair_pay_bytes_d;
    long long *pair_open_evals_d, *pair_leaf_counts_d;
    int *error_flags_d;
    int *active_d_idx_d, *active_k_idx_d, *active_tl_d, *active_hdr_d;
    int *active_rec_off_d;
    int *active_rec_cnt_d;
    size_t *active_pay_off_d;
    unsigned char *out_kinds_d, *out_payload_d;
    LETSubtreeHeader *out_hdrs_d;
    unsigned char *stage_kinds_h, *stage_payload_h;
    LETSubtreeHeader *stage_hdrs_h;
#if TREE_LEAF_BUCKET_SIZE > 1
    int *p_bucket_idx_d;
    GpuLetBucketNode *buckets_d;
    unsigned char *b_kind_d, *b_bytes_d;
    uint64_t *b_off_d;
#endif
    size_t cap_p_kind, cap_n_kind, cap_p_off, cap_n_off, cap_p_bytes, cap_n_bytes;
    size_t cap_open, cap_own, cap_domain, cap_next, cap_cover;
    size_t cap_cover_off, cap_cover_cnt, cap_rcut, cap_rcut2, cap_errtol;
    size_t cap_periodic_half, cap_half_limit, cap_first_step, cap_cover_bounds;
    size_t cap_pair_rec_cnt, cap_pair_pay_bytes, cap_pair_open_evals, cap_pair_leaf_counts, cap_errors;
    size_t cap_active_d_idx, cap_active_k_idx, cap_active_tl, cap_active_hdr;
    size_t cap_active_rec_off, cap_active_rec_base, cap_active_pay_off;
    size_t cap_active_rec_cnt;
    size_t cap_out_kinds, cap_out_payload, cap_out_hdrs;
    size_t cap_stage_kinds, cap_stage_payload, cap_stage_hdrs;
#if TREE_LEAF_BUCKET_SIZE > 1
    size_t cap_p_bucket_idx, cap_buckets, cap_b_kind, cap_b_off, cap_b_bytes;
#endif
    int *active_rec_base_d;
};

static GpuLetPackPool g_gpu_let_pack_pool = {};

static bool gpu_let_pool_grow(void **ptr, size_t *cap, size_t need, size_t item, const char *label)
{
    if(*ptr != NULL && need <= *cap) {return true;}
    size_t want = *cap ? *cap : 1;
    while(want < need) {
        const size_t next = (want <= SIZE_MAX / 5 * 4) ? (want * 5) / 4 + 1 : need;
        if(next <= want) {want = need; break;}
        want = next;
    }
    if(want > SIZE_MAX / item || !gizmo_device_has_room(want * item, 0.5)) {return false;}
    void *fresh = gizmo_gpu_alloc_device(want * item, label);
    if(!fresh) {return false;}
    if(*ptr) {gizmo_gpu_free_device_unfenced(*ptr);}
    *ptr = fresh; *cap = want;
    return true;
}

static bool gpu_let_stage_grow(void **ptr, size_t *cap, size_t need, size_t item, const char *label)
{
    if(*ptr != NULL && need <= *cap) {return true;}
    if(*ptr) {gizmo_gpu_free_pinned_host(*ptr); *ptr = NULL; *cap = 0;}
    if(need == 0) {return true;}
    if(need > SIZE_MAX / item) {return false;}
    void *p = gizmo_gpu_alloc_pinned_host(need * item, label);
    if(!p) {return false;}
    *ptr = p; *cap = need; return true;
}

static void gpu_let_pool_release_ptr(void **p)
{
    if(*p) {gizmo_gpu_free_device_unfenced(*p); *p = NULL;}
}

static void gpu_let_pool_release_all(void)
{
    GpuLetPackPool &p = g_gpu_let_pack_pool;
#define LET_FREE_POOL(x) gpu_let_pool_release_ptr((void **) &p.x)
    LET_FREE_POOL(p_kind_d); LET_FREE_POOL(n_kind_d); LET_FREE_POOL(p_off_d); LET_FREE_POOL(n_off_d);
    LET_FREE_POOL(p_bytes_d); LET_FREE_POOL(n_bytes_d); LET_FREE_POOL(open_nodes_d);
    LET_FREE_POOL(own_topleaves_d); LET_FREE_POOL(domain_node_index_d); LET_FREE_POOL(nextnode_d);
    LET_FREE_POOL(cover_d); LET_FREE_POOL(cover_off_d); LET_FREE_POOL(cover_cnt_d);
    LET_FREE_POOL(rcut_d); LET_FREE_POOL(rcut2_d); LET_FREE_POOL(err_tol_force_acc_d);
    LET_FREE_POOL(periodic_half_d); LET_FREE_POOL(cover_half_limit_d); LET_FREE_POOL(is_first_step_d);
    LET_FREE_POOL(cover_bounds_enabled_d); LET_FREE_POOL(pair_rec_cnt_d); LET_FREE_POOL(pair_pay_bytes_d);
    LET_FREE_POOL(pair_open_evals_d); LET_FREE_POOL(pair_leaf_counts_d); LET_FREE_POOL(error_flags_d);
    LET_FREE_POOL(active_d_idx_d); LET_FREE_POOL(active_k_idx_d); LET_FREE_POOL(active_tl_d);
    LET_FREE_POOL(active_hdr_d); LET_FREE_POOL(active_rec_off_d); LET_FREE_POOL(active_pay_off_d);
    LET_FREE_POOL(active_rec_cnt_d);
    LET_FREE_POOL(active_rec_base_d);
    LET_FREE_POOL(out_kinds_d); LET_FREE_POOL(out_payload_d); LET_FREE_POOL(out_hdrs_d);
    if(p.stage_kinds_h) gizmo_gpu_free_pinned_host(p.stage_kinds_h);
    if(p.stage_payload_h) gizmo_gpu_free_pinned_host(p.stage_payload_h);
    if(p.stage_hdrs_h) gizmo_gpu_free_pinned_host(p.stage_hdrs_h);
#if TREE_LEAF_BUCKET_SIZE > 1
    LET_FREE_POOL(p_bucket_idx_d); LET_FREE_POOL(buckets_d); LET_FREE_POOL(b_kind_d);
    LET_FREE_POOL(b_off_d); LET_FREE_POOL(b_bytes_d);
#endif
#undef LET_FREE_POOL
    memset(&p, 0, sizeof(p));
}

KOKKOS_INLINE_FUNCTION
static int gpu_let_node_essential(const GpuLetOpenNode &q, int rank,
                                  const LETCoverNode *cover, const int *cover_off,
                                  const int *cover_cnt, const double *rcut,
                                  const double *rcut2, const double *errtol,
                                  const double *periodic_half, const double *half_limit,
                                  const int *first_step, const unsigned char *bounds_enabled,
                                  long long *evals, int *errors)
{
    (void) periodic_half; (void) half_limit; (void) bounds_enabled;
    const int begin = cover_off[rank], cnt = cover_cnt[rank];
    if(cnt <= 0) {return 0;}
    int cstack[64], sp = 1;
    cstack[0] = 0;
    while(sp > 0) {
        const int ci = cstack[--sp];
        if(ci < 0 || ci >= cnt) {Kokkos::atomic_fetch_or(errors, 1 << 0); return 0;}
        const LETCoverNode &c = cover[begin + ci];
        ++(*evals);
        const gravtree_open_t d = gravtree_open_decision_cell_ch(
            q.cen[0], q.cen[1], q.cen[2], q.com[0], q.com[1], q.com[2],
            q.len, q.mass, q.soft, q.n_sink, c.cen, c.half,
            c.max_soft, c.min_soft, c.aold_min, c.has_sink,
            rcut[rank], rcut2[rank], first_step[rank]);
        if(d != GRAV_OPEN_NODE) {continue;}
        if(c.c0 < 0) {return 1;}
        if(sp + 2 > 64) {Kokkos::atomic_fetch_or(errors, 1 << 1); return 1;}
        cstack[sp++] = c.c1; cstack[sp++] = c.c0;
    }
    return 0;
}

KOKKOS_INLINE_FUNCTION
static void gpu_let_add_leaf(long long *leaves, int kind)
{
    if(kind == LET_WIRE_KIND_LEAF_PLAIN) {++leaves[0];}
    else if(kind == LET_WIRE_KIND_LEAF_RT) {++leaves[1];}
    else if(kind == LET_WIRE_KIND_LEAF) {++leaves[2];}
    else if(kind == LET_WIRE_KIND_FULL) {++leaves[3];}
}

KOKKOS_INLINE_FUNCTION
static void gpu_let_count_pair(const GpuLetPreEncodedTable &l, const GpuLetDestCover &d,
                               int r, int tl, int *rec_count, uint64_t *pay_bytes,
                               long long *evals, long long *leaves, int *errors)
{
    *rec_count = 0; *pay_bytes = 0; *evals = 0;
    for(int x = 0; x < 4; ++x) {leaves[x] = 0;}
    if(tl < 0 || tl >= l.n_topleaves) {Kokkos::atomic_fetch_or(errors + 1, 1 << 0); return;}
    const int top_no = l.domain_node_index[tl];
    const int u = top_no - l.node_base;
    if(u < 0 || u >= l.num_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 1); return;}
    const GpuLetOpenNode &top = l.open_nodes[u];
    if((top.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) && top.mass > 0.0 &&
       !gpu_let_node_essential(top, r, d.cover, d.cover_off, d.cover_cnt, d.rcut, d.rcut2,
                               d.err_tol_force_acc, d.periodic_half, d.cover_half_limit,
                               d.is_first_step, d.cover_bounds_enabled, evals, errors)) {return;}
    GpuLetDfsFrame stack[96]; int sp = 1;
    stack[0] = {top.nextnode, top.sibling, top_no, -1, -1, 0, 0, 0};
    while(sp > 0) {
        GpuLetDfsFrame &f = stack[sp - 1];
        int child = f.child;
        if(child == f.stop || child < 0) {--sp; continue;}
        if(child < l.particle_slots) {
#if TREE_LEAF_BUCKET_SIZE > 1
            const int bidx = (l.num_buckets > 0 && child >= 0 && child < l.num_part) ? l.p_bucket_idx[child] : -1;
            if(bidx >= 0 && bidx < l.num_buckets && l.buckets[bidx].parent_no == f.parent_no &&
               l.buckets[bidx].sib_terminator == f.stop) {
                const GpuLetBucketNode &b = l.buckets[bidx];
                if(l.b_off[bidx + 1] < l.b_off[bidx] || l.b_kind[bidx] <= 0 ||
                   l.b_kind[bidx] >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 0); return;}
                GpuLetOpenNode q = {};
                for(int z = 0; z < 3; ++z) {q.cen[z] = b.cen[z]; q.com[z] = b.com[z];}
                q.len=b.len; q.mass=b.mass; q.soft=b.soft; q.n_sink=b.n_sink;
                const int ess = gpu_let_node_essential(q, r, d.cover, d.cover_off, d.cover_cnt, d.rcut, d.rcut2,
                    d.err_tol_force_acc, d.periodic_half, d.cover_half_limit, d.is_first_step,
                    d.cover_bounds_enabled, evals, errors);
                if(!ess) {
                    ++(*rec_count); *pay_bytes += l.b_off[bidx + 1] - l.b_off[bidx];
                } else {
                    for(int m = 0; m < b.n_members; ++m) {
                        const int member = b.members[m];
                        if(member < 0 || member >= l.num_part) {Kokkos::atomic_fetch_or(errors + 1, 1 << 2); return;}
                        const int kind = (int) l.p_kind[member];
                        if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 2); return;}
                        ++(*rec_count); *pay_bytes += (uint64_t) l.kind_size[kind]; gpu_let_add_leaf(leaves, kind);
                    }
                }
                f.child = b.boundary; continue;
            }
#endif
            if(child < 0 || child >= l.num_part) {Kokkos::atomic_fetch_or(errors + 1, 1 << 2); return;}
            const int kind = (int) l.p_kind[child];
            if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 0); return;}
            ++(*rec_count); *pay_bytes += (uint64_t) l.kind_size[kind]; gpu_let_add_leaf(leaves, kind);
            if(child >= l.nextnode_len) {Kokkos::atomic_fetch_or(errors + 1, 1 << 0); return;}
            f.child = l.nextnode[child]; continue;
        }
        if(child < l.node_base) {Kokkos::atomic_fetch_or(errors + 1, 1 << 3); return;}
        if(child < l.node_base + l.max_nodes) {
            const int cu = child - l.node_base;
            if(cu < 0 || cu >= l.num_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 4); return;}
            const GpuLetOpenNode &n = l.open_nodes[cu];
            const int kind = (int) l.n_kind[cu];
            if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 3); return;}
            ++(*rec_count); *pay_bytes += (uint64_t) l.kind_size[kind];
            if(n.leaf_tag == l.leaf_tag_real_leaf) {gpu_let_add_leaf(leaves, kind);}
            f.child = n.sibling;
            if((n.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES)) &&
               gpu_let_node_essential(n, r, d.cover, d.cover_off, d.cover_cnt, d.rcut, d.rcut2,
                                      d.err_tol_force_acc, d.periodic_half, d.cover_half_limit,
                                      d.is_first_step, d.cover_bounds_enabled, evals, errors)) {
                if(sp >= 96) {Kokkos::atomic_fetch_or(errors, 1 << 1); return;}
                stack[sp++] = {n.nextnode, n.sibling, child, -1, -1, -1, 0, 0};
            }
            continue;
        }
        if(child < l.node_base + l.max_nodes + l.max_foreign_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 5); return;}
        const int pseudo = l.particle_slots + (child - l.node_base - l.max_nodes - l.max_foreign_nodes);
        if(pseudo < 0 || pseudo >= l.nextnode_len) {Kokkos::atomic_fetch_or(errors + 1, 1 << 6); return;}
        f.child = l.nextnode[pseudo];
    }
}

KOKKOS_INLINE_FUNCTION
static void gpu_let_patch(unsigned char *payload, int kind, size_t off, int value, int is_next,
                          const GpuLetPreEncodedTable &l)
{
    const int at = is_next ? l.kind_next_off[kind] : l.kind_sib_off[kind];
    if(at >= 0) {memcpy(payload + off + (size_t) at, &value, sizeof(int));}
}

KOKKOS_INLINE_FUNCTION
static int gpu_let_link_emitted(GpuLetDfsFrame &fr, int out_idx, size_t out_pay,
                                int rec_base, int wire_base,
                                const unsigned char *out_kinds, unsigned char *out_payload,
                                int *pend_out, size_t *pend_pay, int *n_pend,
                                const GpuLetPreEncodedTable &l)
{
    if(fr.first_child < 0) {fr.first_child = out_idx;}
    for(int q = fr.tail; q < *n_pend; ++q) {
        gpu_let_patch(out_payload, (int)out_kinds[rec_base + pend_out[q]], pend_pay[q], wire_base + out_idx, 0, l);
    }
    *n_pend = fr.tail;
    if(*n_pend >= 96) {return 0;}
    pend_out[*n_pend] = out_idx;
    pend_pay[*n_pend] = out_pay;
    ++(*n_pend);
    return 1;
}

/* Pass 2 uses the same traversal as pass 1.  A bounded right-spine stack
 * (pend_out/pend_pay, depth <= 96) holds all emitted nodes whose sibling link
 * resolves to the next emitted sibling at their enclosing level, reproducing
 * let_relabel_subtree() in O(1) amortized time with destination-local wire indices. */
KOKKOS_INLINE_FUNCTION
static void gpu_let_emit_pair(const GpuLetPreEncodedTable &l, const GpuLetDestCover &d,
                              int r, int tl, int rec_base, int dest_rec_base,
                              int max_rec, size_t pay_base, int hdr_idx,
                              unsigned char *out_kinds, unsigned char *out_payload,
                              LETSubtreeHeader *out_hdrs, int *errors)
{
    if(tl < 0 || tl >= l.n_topleaves) {Kokkos::atomic_fetch_or(errors + 1, 1 << 0); return;}
    const int top_no = l.domain_node_index[tl];
    const int u = top_no - l.node_base;
    if(u < 0 || u >= l.num_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 1); return;}
    const int wire_base = rec_base - dest_rec_base;
    const GpuLetOpenNode &top = l.open_nodes[u];
    int sp = 1, w = 0, n_pend = 0; int bad = 0; long long ignored_evals = 0;
    int pend_out[96]; size_t pend_pay[96];
    GpuLetDfsFrame fs[96]; fs[0] = {top.nextnode, top.sibling, top_no, -1, -1, 0, 0, 0};
    while(sp > 0) {
        GpuLetDfsFrame &f = fs[sp - 1];
        if(f.child == f.stop || f.child < 0) {
            if(f.parent_out >= 0) {
                const int pkind = (int)out_kinds[rec_base + f.parent_out];
                if(f.first_child >= 0) {
                    gpu_let_patch(out_payload, pkind, f.parent_pay, wire_base + f.first_child, 1, l);
                } else {
                    gpu_let_patch(out_payload, pkind, f.parent_pay, LET_WIRE_EXIT, 1, l);
                    if(pkind == LET_WIRE_KIND_FULL && l.full_tag_off >= 0) {
                        const int tag = l.leaf_tag_unshippable;
                        memcpy(out_payload + f.parent_pay + (size_t)l.full_tag_off, &tag, sizeof(int));
                    }
                }
            }
            --sp;
            if(sp == 0) {
                for(int q = 0; q < n_pend; ++q) {
                    gpu_let_patch(out_payload, (int)out_kinds[rec_base + pend_out[q]], pend_pay[q], LET_WIRE_EXIT, 0, l);
                }
                if(w != max_rec) {Kokkos::atomic_fetch_or(errors, 1 << 3); return;}
                out_hdrs[hdr_idx] = {tl, wire_base, w, 0};
                return;
            }
            continue;
        }
        const int child = f.child;
        if(child < l.particle_slots) {
#if TREE_LEAF_BUCKET_SIZE > 1
            const int bidx = (l.num_buckets > 0 && child < l.num_part) ? l.p_bucket_idx[child] : -1;
            if(bidx >= 0 && bidx < l.num_buckets && l.buckets[bidx].parent_no == f.parent_no &&
               l.buckets[bidx].sib_terminator == f.stop) {
                const GpuLetBucketNode &b = l.buckets[bidx];
                if(l.b_off[bidx + 1] < l.b_off[bidx] || l.b_kind[bidx] <= 0 ||
                   l.b_kind[bidx] >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 0); bad = 1; break;}
                GpuLetOpenNode q = {};
                for(int z = 0; z < 3; ++z) {q.cen[z] = b.cen[z]; q.com[z] = b.com[z];}
                q.len=b.len; q.mass=b.mass; q.soft=b.soft; q.n_sink=b.n_sink;
                if(!gpu_let_node_essential(q, r, d.cover, d.cover_off, d.cover_cnt, d.rcut, d.rcut2,
                    d.err_tol_force_acc, d.periodic_half, d.cover_half_limit, d.is_first_step,
                    d.cover_bounds_enabled, &ignored_evals, errors)) {
                    const int kind = (int) l.b_kind[bidx]; const size_t this_pay = pay_base;
                    if(w >= max_rec) {Kokkos::atomic_fetch_or(errors, 1 << 3); bad = 1; break;}
                    const int out = w++; out_kinds[rec_base + out] = (unsigned char) kind;
                    memcpy(out_payload + this_pay, l.b_bytes + l.b_off[bidx], (size_t)(l.b_off[bidx + 1] - l.b_off[bidx]));
                    gpu_let_patch(out_payload, kind, this_pay, LET_WIRE_EXIT, 1, l);
                    if(!gpu_let_link_emitted(f, out, this_pay, rec_base, wire_base, out_kinds, out_payload, pend_out, pend_pay, &n_pend, l)) {bad = 1; break;}
                    pay_base += (size_t)(l.b_off[bidx + 1] - l.b_off[bidx]);
                } else {
                    for(int m = 0; m < b.n_members; ++m) {
                        const int member = b.members[m];
                        if(member < 0 || member >= l.num_part) {Kokkos::atomic_fetch_or(errors + 1, 1 << 2); bad = 1; break;}
                        const int kind = (int) l.p_kind[member];
                        if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 2); bad = 1; break;}
                        if(w >= max_rec) {Kokkos::atomic_fetch_or(errors, 1 << 3); bad = 1; break;}
                        const int out = w++; out_kinds[rec_base + out] = (unsigned char) kind;
                        const size_t this_pay = pay_base;
                        memcpy(out_payload + this_pay, l.p_bytes + l.p_off[member], (size_t)l.kind_size[kind]);
                        gpu_let_patch(out_payload, kind, this_pay, LET_WIRE_EXIT, 1, l);
                        if(!gpu_let_link_emitted(f, out, this_pay, rec_base, wire_base, out_kinds, out_payload, pend_out, pend_pay, &n_pend, l)) {bad = 1; break;}
                        pay_base += (size_t)l.kind_size[kind];
                    }
                }
                if(bad) {break;} f.child = b.boundary; continue;
            }
#endif
            if(child < 0 || child >= l.num_part) {Kokkos::atomic_fetch_or(errors + 1, 1 << 2); bad = 1; break;}
            const int kind = (int) l.p_kind[child];
            if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 0); bad = 1; break;}
            if(w >= max_rec) {Kokkos::atomic_fetch_or(errors, 1 << 3); bad = 1; break;}
            const int out = w++; out_kinds[rec_base + out] = (unsigned char) kind;
            const size_t this_pay = pay_base;
            memcpy(out_payload + this_pay, l.p_bytes + l.p_off[child], (size_t) l.kind_size[kind]);
            gpu_let_patch(out_payload, kind, this_pay, LET_WIRE_EXIT, 1, l);
            if(!gpu_let_link_emitted(f, out, this_pay, rec_base, wire_base, out_kinds, out_payload, pend_out, pend_pay, &n_pend, l)) {bad = 1; break;}
            pay_base += (size_t) l.kind_size[kind];
            if(child >= l.nextnode_len) {Kokkos::atomic_fetch_or(errors + 1, 1 << 0); bad = 1; break;}
            f.child = l.nextnode[child]; continue;
        }
        if(child < l.node_base) {Kokkos::atomic_fetch_or(errors + 1, 1 << 3); bad = 1; break;}
        if(child < l.node_base + l.max_nodes) {
            const int cu = child - l.node_base;
            if(cu < 0 || cu >= l.num_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 4); bad = 1; break;}
            const GpuLetOpenNode &n = l.open_nodes[cu]; const int kind = (int) l.n_kind[cu];
            if(kind <= 0 || kind >= LET_WIRE_KIND_COUNT) {Kokkos::atomic_fetch_or(errors + 2, 1 << 3); bad = 1; break;}
            if(w >= max_rec) {Kokkos::atomic_fetch_or(errors, 1 << 3); bad = 1; break;}
            const int out = w++; out_kinds[rec_base + out] = (unsigned char) kind;
            const size_t this_pay = pay_base;
            memcpy(out_payload + this_pay, l.n_bytes + l.n_off[cu], (size_t) l.kind_size[kind]);
            if(!gpu_let_link_emitted(f, out, this_pay, rec_base, wire_base, out_kinds, out_payload, pend_out, pend_pay, &n_pend, l)) {bad = 1; break;}
            pay_base += (size_t) l.kind_size[kind]; f.child = n.sibling;
            if(!(n.bitflags & (1u << BITFLAG_MULTIPLEPARTICLES))) {gpu_let_patch(out_payload, kind, this_pay, LET_WIRE_EXIT, 1, l); continue;}
            if(!gpu_let_node_essential(n, r, d.cover, d.cover_off, d.cover_cnt, d.rcut, d.rcut2,
                                       d.err_tol_force_acc, d.periodic_half, d.cover_half_limit,
                                       d.is_first_step, d.cover_bounds_enabled, &ignored_evals, errors)) {
                gpu_let_patch(out_payload, kind, this_pay, LET_WIRE_EXIT, 1, l);
                if(kind == LET_WIRE_KIND_FULL && l.full_tag_off >= 0) {const int tag = l.leaf_tag_truncated; memcpy(out_payload + this_pay + l.full_tag_off, &tag, sizeof(int));}
                continue;
            }
            if(sp >= 96) {Kokkos::atomic_fetch_or(errors, 1 << 1); bad = 1; break;}
            fs[sp++] = {n.nextnode, n.sibling, child, out, -1, n_pend, this_pay, 0};
            continue;
        }
        if(child < l.node_base + l.max_nodes + l.max_foreign_nodes) {Kokkos::atomic_fetch_or(errors + 1, 1 << 5); bad = 1; break;}
        const int pseudo = l.particle_slots + (child - l.node_base - l.max_nodes - l.max_foreign_nodes);
        if(pseudo < 0 || pseudo >= l.nextnode_len) {Kokkos::atomic_fetch_or(errors + 1, 1 << 6); bad = 1; break;}
        f.child = l.nextnode[pseudo];
    }
    if(bad) {Kokkos::atomic_fetch_or(errors, 1 << 3);}
}

} /* anonymous namespace */

extern "C" void gpu_let_pack_release(void)
{
    gpu_let_pool_release_all();
}

extern "C" int gpu_let_pack_all_destinations(
    const GpuLetPreEncodedTable *local, const GpuLetDestCover *dest,
    unsigned char **send_per_rank, unsigned char **send_kinds_per_rank,
    size_t *send_payload_bytes, int *send_count, int *send_units,
    LETSubtreeHeader **send_hdr_per_rank, int *send_hdr_count,
    long long *open_evals, long long leaf_counts[4])
{
    if(gizmo_gpu_is_host_backend() != 0) {gpu_let_set_reason("arg_backend"); return 0;}
    if(!local || !dest) {gpu_let_set_reason("arg_null"); return 0;}
    gpu_let_set_reason("none");
    if(dest->ntask <= 1 || local->n_own <= 0 || local->num_nodes <= 0 || dest->total_cover_nodes <= 0)
        {gpu_let_set_reason("arg_counts"); return 0;}
    if(!send_per_rank || !send_kinds_per_rank || !send_payload_bytes || !send_count || !send_units ||
       !send_hdr_per_rank || !send_hdr_count || !open_evals || !leaf_counts || !local->p_kind ||
       !local->p_off || !local->p_bytes || !local->n_kind || !local->n_off || !local->n_bytes ||
       !local->open_nodes || !local->own_topleaves || !local->domain_node_index || !local->nextnode ||
       !dest->cover || !dest->cover_off || !dest->cover_cnt || !dest->rcut || !dest->rcut2 ||
       !dest->err_tol_force_acc || !dest->periodic_half || !dest->cover_half_limit || !dest->is_first_step ||
       !dest->cover_bounds_enabled)
        {gpu_let_set_reason("arg_null"); return 0;}
#if TREE_LEAF_BUCKET_SIZE > 1
    if(!local->p_bucket_idx || (local->num_buckets > 0 && (!local->buckets || !local->b_kind || !local->b_off || !local->b_bytes)))
        {gpu_let_set_reason("arg_bkt"); return 0;}
#endif
    for(int r = 0; r < dest->ntask; ++r) {send_per_rank[r] = NULL; send_kinds_per_rank[r] = NULL; send_hdr_per_rank[r] = NULL; send_payload_bytes[r] = 0; send_count[r] = send_units[r] = send_hdr_count[r] = 0;}
    *open_evals = 0; for(int q = 0; q < 4; ++q) leaf_counts[q] = 0;
    auto clean_decline = [&]() -> int {
        for(int r = 0; r < dest->ntask; ++r) {
            free(send_per_rank[r]); free(send_kinds_per_rank[r]); free(send_hdr_per_rank[r]);
            send_per_rank[r] = NULL; send_kinds_per_rank[r] = NULL; send_hdr_per_rank[r] = NULL;
            send_payload_bytes[r] = 0; send_count[r] = 0; send_units[r] = 0; send_hdr_count[r] = 0;
        }
        *open_evals = 0; for(int q = 0; q < 4; ++q) leaf_counts[q] = 0;
        if(strcmp(g_gpu_let_last_reason, "none") == 0) {gpu_let_set_reason("internal");}
        return 0;
    };
    GpuLetPackPool &p = g_gpu_let_pack_pool; const size_t np = (size_t) local->num_part, nn = (size_t) local->num_nodes;
    const size_t pairs = (size_t) dest->ntask * (size_t) local->n_own;
#define LET_ENSURE(field, cap, n, item, label) if((n) > 0 && !gpu_let_pool_grow((void **) &p.field, &p.cap, (n), (item), (label))) {gpu_let_set_reason("pool1:" label); return clean_decline();}
    LET_ENSURE(p_kind_d, cap_p_kind, np, sizeof(unsigned char), "let_p_kind"); LET_ENSURE(p_off_d, cap_p_off, np + 1, sizeof(uint64_t), "let_p_off"); LET_ENSURE(p_bytes_d, cap_p_bytes, local->total_particle_bytes, sizeof(unsigned char), "let_p_bytes");
    LET_ENSURE(n_kind_d, cap_n_kind, nn, sizeof(unsigned char), "let_n_kind"); LET_ENSURE(n_off_d, cap_n_off, nn + 1, sizeof(uint64_t), "let_n_off"); LET_ENSURE(n_bytes_d, cap_n_bytes, local->total_node_bytes, sizeof(unsigned char), "let_n_bytes"); LET_ENSURE(open_nodes_d, cap_open, nn, sizeof(GpuLetOpenNode), "let_open_nodes");
    LET_ENSURE(own_topleaves_d, cap_own, local->n_own, sizeof(int), "let_own_topleaves"); LET_ENSURE(domain_node_index_d, cap_domain, local->n_topleaves, sizeof(int), "let_domain_index"); LET_ENSURE(nextnode_d, cap_next, local->nextnode_len, sizeof(int), "let_nextnode"); LET_ENSURE(cover_d, cap_cover, dest->total_cover_nodes, sizeof(LETCoverNode), "let_cover"); LET_ENSURE(cover_off_d, cap_cover_off, dest->ntask + 1, sizeof(int), "let_cover_off"); LET_ENSURE(cover_cnt_d, cap_cover_cnt, dest->ntask, sizeof(int), "let_cover_cnt");
    LET_ENSURE(rcut_d, cap_rcut, dest->ntask, sizeof(double), "let_rcut"); LET_ENSURE(rcut2_d, cap_rcut2, dest->ntask, sizeof(double), "let_rcut2"); LET_ENSURE(err_tol_force_acc_d, cap_errtol, dest->ntask, sizeof(double), "let_errtol"); LET_ENSURE(periodic_half_d, cap_periodic_half, (size_t)3 * dest->ntask, sizeof(double), "let_periodic_half"); LET_ENSURE(cover_half_limit_d, cap_half_limit, dest->ntask, sizeof(double), "let_half_limit"); LET_ENSURE(is_first_step_d, cap_first_step, dest->ntask, sizeof(int), "let_first_step"); LET_ENSURE(cover_bounds_enabled_d, cap_cover_bounds, dest->ntask, sizeof(unsigned char), "let_cover_bounds");
    LET_ENSURE(pair_rec_cnt_d, cap_pair_rec_cnt, pairs, sizeof(int), "let_pair_counts"); LET_ENSURE(pair_pay_bytes_d, cap_pair_pay_bytes, pairs, sizeof(uint64_t), "let_pair_bytes"); LET_ENSURE(pair_open_evals_d, cap_pair_open_evals, pairs, sizeof(long long), "let_pair_evals"); LET_ENSURE(pair_leaf_counts_d, cap_pair_leaf_counts, 4 * pairs, sizeof(long long), "let_pair_leaves"); LET_ENSURE(error_flags_d, cap_errors, 4, sizeof(int), "let_error_flags");
#if TREE_LEAF_BUCKET_SIZE > 1
    LET_ENSURE(p_bucket_idx_d, cap_p_bucket_idx, np, sizeof(int), "let_bucket_idx");
    LET_ENSURE(buckets_d, cap_buckets, local->num_buckets, sizeof(GpuLetBucketNode), "let_buckets");
    LET_ENSURE(b_kind_d, cap_b_kind, local->num_buckets, sizeof(unsigned char), "let_bucket_kind");
    LET_ENSURE(b_off_d, cap_b_off, (size_t)local->num_buckets + 1, sizeof(uint64_t), "let_bucket_off");
    LET_ENSURE(b_bytes_d, cap_b_bytes, local->total_bucket_bytes, sizeof(unsigned char), "let_bucket_bytes");
#endif
#undef LET_ENSURE
    auto copy_h2d = [](void *dd, const void *hh, size_t bytes) {if(bytes) Kokkos::deep_copy(LetExSpace(), Kokkos::View<unsigned char *, LetDevSpace, LetUnmanaged>((unsigned char *)dd, bytes), Kokkos::View<const unsigned char *, Kokkos::HostSpace, LetUnmanaged>((const unsigned char *)hh, bytes));};
    copy_h2d(p.p_kind_d, local->p_kind, np);
    copy_h2d(p.p_off_d, local->p_off, (np + 1) * sizeof(uint64_t));
    copy_h2d(p.p_bytes_d, local->p_bytes, local->total_particle_bytes);
    copy_h2d(p.n_kind_d, local->n_kind, nn);
    copy_h2d(p.n_off_d, local->n_off, (nn + 1) * sizeof(uint64_t));
    copy_h2d(p.n_bytes_d, local->n_bytes, local->total_node_bytes);
    copy_h2d(p.open_nodes_d, local->open_nodes, nn * sizeof(GpuLetOpenNode));
    copy_h2d(p.own_topleaves_d, local->own_topleaves, local->n_own * sizeof(int));
    copy_h2d(p.domain_node_index_d, local->domain_node_index, local->n_topleaves * sizeof(int));
    copy_h2d(p.nextnode_d, local->nextnode, (size_t)local->nextnode_len * sizeof(int));
    copy_h2d(p.cover_d, dest->cover, (size_t)dest->total_cover_nodes * sizeof(LETCoverNode));
    copy_h2d(p.cover_off_d, dest->cover_off, (size_t)(dest->ntask + 1) * sizeof(int));
    copy_h2d(p.cover_cnt_d, dest->cover_cnt, (size_t)dest->ntask * sizeof(int));
    copy_h2d(p.rcut_d, dest->rcut, (size_t)dest->ntask * sizeof(double));
    copy_h2d(p.rcut2_d, dest->rcut2, (size_t)dest->ntask * sizeof(double));
    copy_h2d(p.err_tol_force_acc_d, dest->err_tol_force_acc, (size_t)dest->ntask * sizeof(double));
    copy_h2d(p.periodic_half_d, dest->periodic_half, (size_t)3 * dest->ntask * sizeof(double));
    copy_h2d(p.cover_half_limit_d, dest->cover_half_limit, (size_t)dest->ntask * sizeof(double));
    copy_h2d(p.is_first_step_d, dest->is_first_step, (size_t)dest->ntask * sizeof(int));
    copy_h2d(p.cover_bounds_enabled_d, dest->cover_bounds_enabled, (size_t)dest->ntask);
#if TREE_LEAF_BUCKET_SIZE > 1
    copy_h2d(p.p_bucket_idx_d, local->p_bucket_idx, np * sizeof(int));
    copy_h2d(p.buckets_d, local->buckets, (size_t)local->num_buckets * sizeof(GpuLetBucketNode));
    copy_h2d(p.b_kind_d, local->b_kind, (size_t)local->num_buckets);
    copy_h2d(p.b_off_d, local->b_off, ((size_t)local->num_buckets + 1) * sizeof(uint64_t));
    copy_h2d(p.b_bytes_d, local->b_bytes, local->total_bucket_bytes);
#endif
    Kokkos::deep_copy(LetExSpace(), Kokkos::View<int *, LetDevSpace, LetUnmanaged>(p.error_flags_d, 4), 0);
    GpuLetPreEncodedTable ld = *local;
    ld.p_kind=p.p_kind_d; ld.p_off=p.p_off_d; ld.p_bytes=p.p_bytes_d; ld.n_kind=p.n_kind_d; ld.n_off=p.n_off_d; ld.n_bytes=p.n_bytes_d;
    ld.open_nodes=p.open_nodes_d; ld.own_topleaves=p.own_topleaves_d; ld.domain_node_index=p.domain_node_index_d; ld.nextnode=p.nextnode_d;
#if TREE_LEAF_BUCKET_SIZE > 1
    ld.p_bucket_idx=p.p_bucket_idx_d; ld.buckets=p.buckets_d; ld.b_kind=p.b_kind_d; ld.b_off=p.b_off_d; ld.b_bytes=p.b_bytes_d;
#endif
    GpuLetDestCover dd = *dest;
    dd.cover=p.cover_d; dd.cover_off=p.cover_off_d; dd.cover_cnt=p.cover_cnt_d; dd.rcut=p.rcut_d; dd.rcut2=p.rcut2_d;
    dd.err_tol_force_acc=p.err_tol_force_acc_d; dd.periodic_half=p.periodic_half_d; dd.cover_half_limit=p.cover_half_limit_d;
    dd.is_first_step=p.is_first_step_d; dd.cover_bounds_enabled=p.cover_bounds_enabled_d;
    const LetExSpace ex;
    Kokkos::parallel_for("gpu_let_pack_count", Kokkos::RangePolicy<LetExSpace>(ex, 0, pairs), KOKKOS_LAMBDA(const size_t ix) {
        const int di = (int)(ix / (size_t)ld.n_own), k = (int)(ix % (size_t)ld.n_own);
        const int r = (di < ld.this_task) ? di : di + 1;
        if(r >= dd.ntask || dd.cover_cnt[r] <= 0) {
            p.pair_rec_cnt_d[ix] = 0; p.pair_pay_bytes_d[ix] = 0; p.pair_open_evals_d[ix] = 0;
            for(int q = 0; q < 4; ++q) {p.pair_leaf_counts_d[4 * ix + q] = 0;}
            return;
        }
        const int tl = ld.own_topleaves[k];
        gpu_let_count_pair(ld, dd, r, tl, &p.pair_rec_cnt_d[ix], &p.pair_pay_bytes_d[ix],
                           &p.pair_open_evals_d[ix], &p.pair_leaf_counts_d[4 * ix], p.error_flags_d);
    });
    ex.fence();
    int hflags[4] = {0,0,0,0}; std::vector<int> hrec(pairs); std::vector<uint64_t> hpay(pairs);
    std::vector<long long> heval(pairs), hleaf(4 * pairs);
    Kokkos::deep_copy(ex, Kokkos::View<int *, Kokkos::HostSpace, LetUnmanaged>(hrec.data(), pairs), Kokkos::View<int *, LetDevSpace, LetUnmanaged>(p.pair_rec_cnt_d, pairs));
    Kokkos::deep_copy(ex, Kokkos::View<uint64_t *, Kokkos::HostSpace, LetUnmanaged>(hpay.data(), pairs), Kokkos::View<uint64_t *, LetDevSpace, LetUnmanaged>(p.pair_pay_bytes_d, pairs));
    Kokkos::deep_copy(ex, Kokkos::View<long long *, Kokkos::HostSpace, LetUnmanaged>(heval.data(), pairs), Kokkos::View<long long *, LetDevSpace, LetUnmanaged>(p.pair_open_evals_d, pairs));
    Kokkos::deep_copy(ex, Kokkos::View<long long *, Kokkos::HostSpace, LetUnmanaged>(hleaf.data(), 4 * pairs), Kokkos::View<long long *, LetDevSpace, LetUnmanaged>(p.pair_leaf_counts_d, 4 * pairs));
    Kokkos::deep_copy(ex, Kokkos::View<int *, Kokkos::HostSpace, LetUnmanaged>(hflags, 4), Kokkos::View<int *, LetDevSpace, LetUnmanaged>(p.error_flags_d, 4)); ex.fence();
    if(hflags[0] || hflags[1] || hflags[2] || hflags[3]) {char why[128]; snprintf(why, sizeof(why), "p1_err:%x/%x/%x/%x", (unsigned)hflags[0], (unsigned)hflags[1], (unsigned)hflags[2], (unsigned)hflags[3]); gpu_let_set_reason(why); return clean_decline();}
    std::vector<int> hrec_off(pairs), hhdr_off(pairs), active_di, active_ki, active_tl, active_hdr, active_roff, active_rbase, active_rec;
    std::vector<size_t> hpay_off(pairs), active_pay, rank_pay((size_t)dest->ntask), rank_pad((size_t)dest->ntask);
    std::vector<int> rank_rec((size_t)dest->ntask), rank_hdr((size_t)dest->ntask);
    std::vector<size_t> rank_rec_base((size_t)dest->ntask), rank_pay_base((size_t)dest->ntask), rank_hdr_base((size_t)dest->ntask);
    size_t total_rec=0,total_pay=0,total_hdr=0;
    for(int di=0; di<dest->ntask-1; ++di) {
        const int r=(di<local->this_task)?di:di+1;
        size_t ro=0,po=0; int ho=0;
        rank_rec_base[r]=total_rec; rank_pay_base[r]=total_pay; rank_hdr_base[r]=total_hdr;
        for(int k=0;k<local->n_own;++k) {const size_t ix=(size_t)di*local->n_own+k; if(hrec[ix] < 0 || ro > (size_t)INT_MAX || (uint64_t)hrec[ix] > (uint64_t)INT_MAX - ro || hpay[ix] > SIZE_MAX - po || po > SIZE_MAX - 63 || ro > SIZE_MAX - po - 63 || total_rec > (size_t)INT_MAX - ro || total_pay > SIZE_MAX - po || total_hdr > (size_t)INT_MAX - (size_t)ho || (hrec[ix] > 0 && ho >= INT_MAX)) {gpu_let_set_reason("p1_guard"); return clean_decline();} hrec_off[ix]=(int)ro; hpay_off[ix]=po; hhdr_off[ix]=ho; if(hrec[ix]>0){active_di.push_back(di);active_ki.push_back(k);active_tl.push_back(local->own_topleaves[k]);active_hdr.push_back((int)total_hdr+ho);active_roff.push_back((int)total_rec+ro);active_rbase.push_back((int)rank_rec_base[r]);active_rec.push_back(hrec[ix]);active_pay.push_back(total_pay+po); ++ho;} ro += (size_t)hrec[ix]; po += hpay[ix]; *open_evals += heval[ix]; for(int q=0;q<4;++q) leaf_counts[q]+=hleaf[4*ix+q];}
        if(po > SIZE_MAX - 63 || ro > SIZE_MAX - po - 63) return clean_decline(); const size_t units=(ro+po+63)/64; if(units>(size_t)INT_MAX || units > SIZE_MAX/64) return clean_decline(); rank_rec[r]=(int)ro; rank_hdr[r]=ho; rank_pay[r]=po; rank_pad[r]=units*64-ro-po; if((size_t)INT_MAX-total_rec<ro || SIZE_MAX-total_pay<po || INT_MAX-total_hdr<ho) return clean_decline(); total_rec+=ro; total_pay+=po; total_hdr+=(size_t)ho; send_count[r]=(int)ro; send_hdr_count[r]=ho; send_units[r]=(int)units; send_payload_bytes[r]=po+rank_pad[r];
    }
    const size_t na=active_di.size();
#define LET_ENSURE2(field, cap, n, item, label) if((n)>0 && !gpu_let_pool_grow((void **)&p.field,&p.cap,(n),(item),(label))) {gpu_let_set_reason("pool2:" label); return clean_decline();}
    LET_ENSURE2(active_d_idx_d,cap_active_d_idx,na,sizeof(int),"let_active_d"); LET_ENSURE2(active_k_idx_d,cap_active_k_idx,na,sizeof(int),"let_active_k"); LET_ENSURE2(active_tl_d,cap_active_tl,na,sizeof(int),"let_active_tl"); LET_ENSURE2(active_hdr_d,cap_active_hdr,na,sizeof(int),"let_active_hdr"); LET_ENSURE2(active_rec_off_d,cap_active_rec_off,na,sizeof(int),"let_active_rec"); LET_ENSURE2(active_rec_base_d,cap_active_rec_base,na,sizeof(int),"let_active_rec_base"); LET_ENSURE2(active_rec_cnt_d,cap_active_rec_cnt,na,sizeof(int),"let_active_rec_cnt"); LET_ENSURE2(active_pay_off_d,cap_active_pay_off,na,sizeof(size_t),"let_active_pay");
    LET_ENSURE2(out_kinds_d,cap_out_kinds,total_rec,sizeof(unsigned char),"let_out_kinds"); LET_ENSURE2(out_payload_d,cap_out_payload,total_pay,sizeof(unsigned char),"let_out_payload"); LET_ENSURE2(out_hdrs_d,cap_out_hdrs,total_hdr,sizeof(LETSubtreeHeader),"let_out_hdrs");
#undef LET_ENSURE2
    if(!gpu_let_stage_grow((void **)&p.stage_kinds_h, &p.cap_stage_kinds, total_rec, sizeof(unsigned char), "let_stage_kinds")) {gpu_let_set_reason("stage:let_stage_kinds"); return clean_decline();}
    if(!gpu_let_stage_grow((void **)&p.stage_payload_h, &p.cap_stage_payload, total_pay, sizeof(unsigned char), "let_stage_payload")) {gpu_let_set_reason("stage:let_stage_payload"); return clean_decline();}
    if(!gpu_let_stage_grow((void **)&p.stage_hdrs_h, &p.cap_stage_hdrs, total_hdr, sizeof(LETSubtreeHeader), "let_stage_hdrs")) {gpu_let_set_reason("stage:let_stage_hdrs"); return clean_decline();}
    if(na){copy_h2d(p.active_d_idx_d,active_di.data(),na*sizeof(int));copy_h2d(p.active_k_idx_d,active_ki.data(),na*sizeof(int));copy_h2d(p.active_tl_d,active_tl.data(),na*sizeof(int));copy_h2d(p.active_hdr_d,active_hdr.data(),na*sizeof(int));copy_h2d(p.active_rec_off_d,active_roff.data(),na*sizeof(int));copy_h2d(p.active_rec_base_d,active_rbase.data(),na*sizeof(int));copy_h2d(p.active_rec_cnt_d,active_rec.data(),na*sizeof(int));copy_h2d(p.active_pay_off_d,active_pay.data(),na*sizeof(size_t));}
    Kokkos::parallel_for("gpu_let_pack_emit", Kokkos::RangePolicy<LetExSpace>(ex, 0, na), KOKKOS_LAMBDA(const size_t ai){const int di=p.active_d_idx_d[ai];const int r=(di<ld.this_task)?di:di+1;gpu_let_emit_pair(ld,dd,r,p.active_tl_d[ai],p.active_rec_off_d[ai],p.active_rec_base_d[ai],p.active_rec_cnt_d[ai],p.active_pay_off_d[ai],p.active_hdr_d[ai],p.out_kinds_d,p.out_payload_d,p.out_hdrs_d,p.error_flags_d);}); ex.fence();
    Kokkos::deep_copy(ex,Kokkos::View<int *,Kokkos::HostSpace,LetUnmanaged>(hflags,4),Kokkos::View<int *,LetDevSpace,LetUnmanaged>(p.error_flags_d,4)); ex.fence(); if(hflags[0]||hflags[1]||hflags[2]||hflags[3]) {char why[128]; snprintf(why, sizeof(why), "p2_err:%x/%x/%x/%x", (unsigned)hflags[0], (unsigned)hflags[1], (unsigned)hflags[2], (unsigned)hflags[3]); gpu_let_set_reason(why); return clean_decline();}
    for(int r=0;r<dest->ntask;++r) if(send_count[r]>0){send_kinds_per_rank[r]=(unsigned char*)malloc((size_t)send_count[r]); send_per_rank[r]=(unsigned char*)malloc(send_payload_bytes[r]); send_hdr_per_rank[r]=(LETSubtreeHeader*)malloc((size_t)send_hdr_count[r]*sizeof(LETSubtreeHeader)); if(!send_kinds_per_rank[r]||!send_per_rank[r]||!send_hdr_per_rank[r]) {gpu_let_set_reason("host_malloc"); return clean_decline();}}
    if(total_rec) Kokkos::deep_copy(ex,Kokkos::View<unsigned char *,Kokkos::HostSpace,LetUnmanaged>(p.stage_kinds_h,total_rec),Kokkos::View<unsigned char *,LetDevSpace,LetUnmanaged>(p.out_kinds_d,total_rec));
    if(total_pay) Kokkos::deep_copy(ex,Kokkos::View<unsigned char *,Kokkos::HostSpace,LetUnmanaged>(p.stage_payload_h,total_pay),Kokkos::View<unsigned char *,LetDevSpace,LetUnmanaged>(p.out_payload_d,total_pay));
    if(total_hdr) Kokkos::deep_copy(ex,Kokkos::View<LETSubtreeHeader *,Kokkos::HostSpace,LetUnmanaged>(p.stage_hdrs_h,total_hdr),Kokkos::View<LETSubtreeHeader *,LetDevSpace,LetUnmanaged>(p.out_hdrs_d,total_hdr));
    ex.fence();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int r=0;r<dest->ntask;++r) if(send_count[r]>0) {
        memcpy(send_kinds_per_rank[r], p.stage_kinds_h + rank_rec_base[r], (size_t)send_count[r]);
        memcpy(send_per_rank[r], p.stage_payload_h + rank_pay_base[r], rank_pay[r]);
        memcpy(send_hdr_per_rank[r], p.stage_hdrs_h + rank_hdr_base[r], (size_t)send_hdr_count[r] * sizeof(LETSubtreeHeader));
        memset(send_per_rank[r]+rank_pay[r],0,rank_pad[r]);
    }
    return 1;
}

#else

extern "C" void gpu_let_pack_release(void) {}
extern "C" int gpu_let_pack_all_destinations(
    const GpuLetPreEncodedTable *, const GpuLetDestCover *, unsigned char **, unsigned char **,
    size_t *, int *, int *, LETSubtreeHeader **, int *, long long *, long long[4])
    {gpu_let_set_reason("host_backend"); return 0;}

#endif

